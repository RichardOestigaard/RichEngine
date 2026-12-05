#pragma once
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged.h"

#include <metal_stdlib>
using namespace metal;

// The column tile of kernels/shared/moe_gguf.metal: a GEMV of few rows in registers. Lane l of a simdgroup owns
// output column `column`, decodes its column's groups of 32 into registers (dequant32_chunks) and multiplies each
// weight into the fp32 sums of its rows: no stage, no barrier, Rows FMAs per weight. The staged tile runs a
// dequantize, barrier and matmul chain per 32-input step on padded 8-row MPP tiles, which bounds it at few rows, not
// DRAM, so the column tile runs the MoE expert tiles of one or two live rows (moe_column_tile). Includers set
// `#pragma clang fp reassociate(off)` first.

// Each row's sum over groups [g_begin, g_end) of K, of its first `rows` rows (at most Rows): per group one fp32 chain
// of its 32 products in element order, then added to the row's sum. Every row sums alone, so a row's result does not
// depend on the other rows, on its place among them or on Rows. The chain is written as multiplies and adds, whose
// order `reassociate(off)` keeps: Metal's fma() is emitted with every fast-math flag, reassociation among them, which
// the pragma does not clear. Each product of a half weight and a bf16 input is exact in fp32, so fused or not, every
// step rounds once (and as fast as the fma() chain). Each thread loads the next group's payload while the group's FMAs
// run, and its meta unit when the next group enters a new one, and reads the activations 16 bytes at a time (their
// rows of K, a multiple of 64, start 16-byte aligned in page-aligned buffers).
// CompactRows selects the compact expert plane traversal (gguf_staged_tile.h):
// the final partial row tile packs its valid rows at a rows-in-tile unit
// stride, `trows` the plane's valid rows per expert (0 padded). Compact=false
// keeps the padded layout's compile-time stride, bit for bit.
template <class F, ushort Rows, bool CompactRows = false, class RowBase, ushort Lookahead = 3>
inline void column_dot_rows(uint rows, uint input_size, device uchar *w0, device uchar *w1,
                            device uchar *meta, uint column, uint g_begin, uint g_end, RowBase row_base,
                            threadgroup half2 *tl, thread float (&sums)[Rows], uint trows = 0) {
  const uint groups = input_size / 32, units = groups / F::MetaGroups;
  const uint plane_tile = column / QUANT_TILE_ROWS, plane_row = column % QUANT_TILE_ROWS;
  const uint unit_rows = CompactRows && trows
                             ? min(uint(QUANT_TILE_ROWS), trows - plane_tile * QUANT_TILE_ROWS)
                             : uint(QUANT_TILE_ROWS);
  device uchar *tw0 = w0 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P0;
  device uchar *tw1 = w1 + (ulong(plane_tile) * groups * QUANT_TILE_ROWS + plane_row) * F::P1;
  device uchar *tmeta = meta + (ulong(plane_tile) * units * QUANT_TILE_ROWS + plane_row) * F::MetaBytes;
  device const bfloat *row[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    sums[r] = 0.0f;
    row[r] = r < rows ? row_base(r) : row_base(0);
  }
  // Experimental three-slot lookahead: payloads are loaded three groups
  // ahead so their DRAM round trips overlap three dequantize-multiply
  // iterations. Only memory timing changes; each group's arithmetic still
  // enters the same fp32 chain in the same order.
  typename F::Payload wa =
      F::load(tw0 + ulong(g_begin) * unit_rows * F::P0, tw1 + ulong(g_begin) * unit_rows * F::P1);
  typename F::Meta ma = F::loadMeta(tmeta + ulong(g_begin / F::MetaGroups) * unit_rows * F::MetaBytes);
  typename F::Payload wb = wa;
  typename F::Meta mb = ma;
  if (g_begin + 1 < g_end) {
    wb = F::load(tw0 + ulong(g_begin + 1) * unit_rows * F::P0, tw1 + ulong(g_begin + 1) * unit_rows * F::P1);
    mb = F::loadMeta(tmeta + ulong((g_begin + 1) / F::MetaGroups) * unit_rows * F::MetaBytes);
  }
  typename F::Payload wc = wb;
  typename F::Meta mc = mb;
  if (g_begin + 2 < g_end) {
    wc = F::load(tw0 + ulong(g_begin + 2) * unit_rows * F::P0, tw1 + ulong(g_begin + 2) * unit_rows * F::P1);
    mc = F::loadMeta(tmeta + ulong((g_begin + 2) / F::MetaGroups) * unit_rows * F::MetaBytes);
  }
  typename F::Payload wd = wc;
  typename F::Meta md = mc;
  typename F::Payload we = wc;
  typename F::Meta me = mc;
  typename F::Payload wf = wc;
  typename F::Meta mf = mc;
  if constexpr (Lookahead == 6) {
    if (g_begin + 3 < g_end) {
      wd = F::load(tw0 + ulong(g_begin + 3) * unit_rows * F::P0, tw1 + ulong(g_begin + 3) * unit_rows * F::P1);
      md = F::loadMeta(tmeta + ulong((g_begin + 3) / F::MetaGroups) * unit_rows * F::MetaBytes);
    }
    if (g_begin + 4 < g_end) {
      we = F::load(tw0 + ulong(g_begin + 4) * unit_rows * F::P0, tw1 + ulong(g_begin + 4) * unit_rows * F::P1);
      me = F::loadMeta(tmeta + ulong((g_begin + 4) / F::MetaGroups) * unit_rows * F::MetaBytes);
    }
    if (g_begin + 5 < g_end) {
      wf = F::load(tw0 + ulong(g_begin + 5) * unit_rows * F::P0, tw1 + ulong(g_begin + 5) * unit_rows * F::P1);
      mf = F::loadMeta(tmeta + ulong((g_begin + 5) / F::MetaGroups) * unit_rows * F::MetaBytes);
    }
  }
  // One group: decode its slot to v, load the group Lookahead ahead into the slot just freed, multiply the rows.
  const auto run_group = [&](typename F::Payload &w, typename F::Meta &m, uint g) __attribute__((always_inline)) {
    half4 v[8];   // v[i]: elements 4i..4i+3 of the group
    dequant32_chunks<F>(w, m, ushort(g % F::MetaGroups), tl,
                        [&](ushort c, half4 lo, half4 hi) __attribute__((always_inline)) {
                          v[c] = lo;
                          v[4 + c] = hi;
                        });
    if (g + Lookahead < g_end) {
      w = F::load(tw0 + ulong(g + Lookahead) * unit_rows * F::P0, tw1 + ulong(g + Lookahead) * unit_rows * F::P1);
      if ((g + Lookahead) / F::MetaGroups != g / F::MetaGroups)
        m = F::loadMeta(tmeta + ulong((g + Lookahead) / F::MetaGroups) * unit_rows * F::MetaBytes);
    }
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      if (r >= rows) break;
      device const uint4 *xr = reinterpret_cast<device const uint4 *>(row[r] + g * 32);
      float sum = 0.0f;
#pragma unroll
      for (ushort i = 0; i < 8; ++i) {
        const uint4 q = xr[i / 2];
        const float4 xv = float4(as_type<bfloat4>(i % 2 ? q.zw : q.xy)), wv = float4(v[i]);
        sum = sum + wv.x * xv.x;
        sum = sum + wv.y * xv.y;
        sum = sum + wv.z * xv.z;
        sum = sum + wv.w * xv.w;
      }
      sums[r] += sum;
    }
  };
  uint g = g_begin;
  if constexpr (Lookahead == 6) {
    for (; g + 6 <= g_end; g += 6) {
      run_group(wa, ma, g);
      run_group(wb, mb, g + 1);
      run_group(wc, mc, g + 2);
      run_group(wd, md, g + 3);
      run_group(we, me, g + 4);
      run_group(wf, mf, g + 5);
    }
    if (g < g_end) run_group(wa, ma, g);
    if (g + 1 < g_end) run_group(wb, mb, g + 1);
    if (g + 2 < g_end) run_group(wc, mc, g + 2);
    if (g + 3 < g_end) run_group(wd, md, g + 3);
    if (g + 4 < g_end) run_group(we, me, g + 4);
    return;
  }
  for (; g + 3 <= g_end; g += 3) {
    run_group(wa, ma, g);
    run_group(wb, mb, g + 1);
    run_group(wc, mc, g + 2);
  }
  if (g < g_end) run_group(wa, ma, g);
  if (g + 1 < g_end) run_group(wb, mb, g + 1);
}

template <class F, ushort Rows, bool CompactRows = false>
inline void column_dot(device const bfloat *x, uint rows, uint input_size, device uchar *w0, device uchar *w1,
                       device uchar *meta, uint column, uint g_begin, uint g_end, threadgroup half2 *tl,
                       thread float (&sums)[Rows], uint trows = 0) {
  column_dot_rows<F, Rows, CompactRows>(rows, input_size, w0, w1, meta, column, g_begin, g_end,
                           [&](uint r) { return x + ulong(r) * input_size; }, tl, sums, trows);
}

// column_dot over rows resolved through grouped_routes: route values are the
// source row times routes_per_row plus the route slot, exactly as the gather
// resolves them. Only live rows are resolved, so padding's ~0u is never read.
template <class F, ushort Rows, bool CompactRows = false>
inline void column_dot_indirect(device const bfloat *x, device const uint *routes, uint route_base,
                                uint routes_per_row, uint rows, uint input_size, device uchar *w0,
                                device uchar *w1, device uchar *meta, uint column, uint g_begin,
                                uint g_end, threadgroup half2 *tl, thread float (&sums)[Rows], uint trows = 0) {
  column_dot_rows<F, Rows, CompactRows>(rows, input_size, w0, w1, meta, column, g_begin, g_end,
                           [&](uint r) {
                             const uint route = routes[route_base + r];
                             return x + ulong(route / routes_per_row) * input_size;
                           },
                           tl, sums, trows);
}

// column_dot in the run-time format `format` (uniform per threadgroup), after its pair table, which every thread of
// the threadgroup fills.
template <ushort Rows, bool CompactRows = false>
inline void column_dot_any(uint format, device const bfloat *x, uint rows, uint input_size, device uchar *w0,
                           device uchar *w1, device uchar *meta, uint column, uint g_begin, uint g_end,
                           threadgroup half2 *tl, uint thread_index, uint threads, thread float (&sums)[Rows],
                           uint trows = 0) {
  quant_format_switch(format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, thread_index, threads);
    column_dot<F, Rows, CompactRows>(x, rows, input_size, w0, w1, meta, column, g_begin, g_end, tl, sums, trows);
  });
}

// column_dot_indirect in the run-time format `format` (uniform per
// threadgroup), after its pair table as column_dot_any fills it.
template <ushort Rows, bool CompactRows = false>
inline void column_dot_any_indirect(uint format, device const bfloat *x, device const uint *routes,
                                    uint route_base, uint routes_per_row, uint rows, uint input_size,
                                    device uchar *w0, device uchar *w1, device uchar *meta, uint column,
                                    uint g_begin, uint g_end, threadgroup half2 *tl, uint thread_index,
                                    uint threads, thread float (&sums)[Rows], uint trows = 0) {
  quant_format_switch(format, [&](auto f) {
    typedef decltype(f) F;
    quant_pair_table<F>(tl, thread_index, threads);
    column_dot_indirect<F, Rows, CompactRows>(x, routes, route_base, routes_per_row, rows, input_size, w0, w1, meta,
                                 column, g_begin, g_end, tl, sums, trows);
  });
}
