// GGUF MoE experts on the staged decode tile (kernels/common/gguf_staged_tile.h); the Apple9 register form is in
// kernels/decode/linear_gguf_sgmatrix.metal.
#pragma clang fp reassociate(off)
#include "metal/abi/ExecutionGeometry.h"
#include "metal/kernels/common/gguf_column_tile.h"
#include "metal/kernels/common/gguf_staged_tile.h"
#include "metal/kernels/common/gguf_mxfp4_tile.h"
#include "metal/kernels/common/gguf_mxfp4p_tile.h"
#include "metal/kernels/common/moe_expert_slab.h"

// Per-dispatch GGUF format specialization (MetalEncode.mm's `fc` pipeline
// option): the host passes each pass's distinct routed/shared format ids at
// indices 1..4. Specialized pipelines instantiate only those dequant loops;
// plain pipeline names keep the original run-time-format switch for tests
// and diagnostics. As upstream, ids repeat past the distinct ones so one
// format set shares a pipeline independent of which projection supplied it.
constant uint kMoeFormat0 [[function_constant(RICHENGINE_GGUF_FORMAT_FUNCTION_CONSTANT_BASE)]];
constant uint kMoeFormat1 [[function_constant(RICHENGINE_GGUF_FORMAT_FUNCTION_CONSTANT_BASE + 1)]];
constant uint kMoeFormat2 [[function_constant(RICHENGINE_GGUF_FORMAT_FUNCTION_CONSTANT_BASE + 2)]];
constant uint kMoeFormat3 [[function_constant(RICHENGINE_GGUF_FORMAT_FUNCTION_CONSTANT_BASE + 3)]];
template <uint Count> struct moe_formats {
  template <class Body> void operator()(uint format, Body body) const {
    if (is_function_constant_defined(kMoeFormat0)) {
      if constexpr (Count > 3)
        if (kMoeFormat3 != kMoeFormat2 && format == kMoeFormat3)
          return quant_format_switch(kMoeFormat3, body);
      if constexpr (Count > 2)
        if (kMoeFormat2 != kMoeFormat1 && format == kMoeFormat2)
          return quant_format_switch(kMoeFormat2, body);
      if (kMoeFormat1 != kMoeFormat0 && format == kMoeFormat1)
        return quant_format_switch(kMoeFormat1, body);
      return quant_format_switch(kMoeFormat0, body);
    }
    quant_format_switch(format, body);
  }
};

// MoE experts (ops/MoE.cpp; kernels/shared/moe.metal groups the rows): threadgroup (x, y) computes
// 64 columns of grouped tile y with the weights of the tile's expert (moe_gguf_segment), in the format the tile picks
// at run time: on a 16-core M5 Pro one run-time-format dispatch over two segments is within -11..+8% of a dispatch
// per format (time-sg at 23040x2048 Q4_K and 92160x512 Q5_K, one to four lanes). aux is the gate of the up pass.
// Two simdgroups each stream their own 32 columns through the decode tile, grid (N / 64, tiles), on 8-row tiles
// (decode steps, short prefill chunks) or 32-row tiles (longer chunks, ops::moeGgufPrefillTile), where a tile runs the
// 8-, 16- or 32-row matmul that holds its live rows (moe_live_rows): an expert's last tile is mostly partial. On the
// 35B's real prefill routes (wikitext, chat, code; the three passes of a layer on a 16-core M5 Pro) 32-row tiles take
// 2.42-2.78 ms at 512 rows and 6.70-6.83 ms at 2048 rows against 3.44-3.86 and 8.20-8.23 for 64-row tiles sharing one
// 64-column stage over four 16-row simdgroups, and 1.29-1.71 ms against 1.59-2.60 for 8-row tiles at 128-256 rows,
// all with a 16-row matmul for up to 16 live rows; the 8-row matmul for up to 8 takes another 4-6% off 64- to
// 256-row chunks of gguf-moe-benchmark's uniform routes (40-core M5 Max). An expert's only tile of at most
// MOE_GGUF_COLUMN_ROWS live rows runs the column tile instead (kernels/common/gguf_column_tile.h, moe_column_tile),
// each lane one of the simdgroup's columns over the live rows: routes spread over many experts leave most decode
// tiles at one or two rows, where the staged tile's padded matmul steps bound it.
template <ushort Rows, GgufEpilogue Ep, bool NativeMxfp4, bool Relaxed = false>
inline void moe_gguf_expert_tile(device bfloat *input, device const MoeTileDescriptor *tiles, device const uint *tile_count,
                                 device uchar *w0, device uchar *w1, device uchar *meta, device uchar *sw0, device uchar *sw1,
                                 device uchar *smeta, device bfloat *output, device bfloat *aux,
                                 constant MoeGgufExpertParams &p, uint2 group, uint simd_lane, uint simd_group,
                                 threadgroup half *stage, threadgroup half2 *tl) {
  // Tile-major dispatches (RICHENGINE_MOE_TILE_MAJOR) swap the grid axes:
  // the row index arrives on group.x, the column block on group.y.
  const bool tmaj = p.tile_major != 0;
  const uint tile_row = tmaj ? group.x : group.y;
  const uint colb = tmaj ? group.y : group.x;
  if (tile_row >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[tile_row];
  const MoeGgufSegment s = moe_gguf_segment(tile.expert, p, w0, w1, meta, sw0, sw1, smeta);
  device bfloat *x = input + ulong(tile_row) * Rows * p.input_size;
  const ulong out = ulong(tile_row) * Rows * p.output_size;
  const uint origin = colb * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  if (!p.force_staged && moe_column_tile(tiles, tile_row)) {
    float sums[MOE_GGUF_COLUMN_ROWS];
    column_dot_any<MOE_GGUF_COLUMN_ROWS>(s.format, x, tile.rows, p.input_size, s.w0, s.w1, s.meta,
                                         s.row0 + origin + simd_lane, 0, p.input_size / 32, tl,
                                         simd_group * 32 + simd_lane, GGUF_STAGED_THREADS,
                                         sums);
    for (uint row = 0; row < tile.rows; ++row) {
      const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
      output[o] = gguf_epilogue<Ep>(sums[row], aux, o);
    }
    return;
  }
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
#if defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
    // MXFP4 experts take the multiplane tile (kernels/common/
    // gguf_mxfp4_tile.h): 8 rows live, like the fused kernels; the tile
    // never splits K, so its partials, counter and arrival go unused.
    if constexpr (NativeMxfp4) {
      if (R <= 8 && s.format == GGUF_FMT_MXFP4) {
        gguf_decode_mxfp4_tile<R, Ep>(x, s.w0, s.meta, output + out, (device coherent(device) float *)nullptr,
                                      nullptr, aux + out, p.input_size, 1, p.output_size, s.row0 + origin,
                                      origin, 0, simd_lane, simd_group, stage, (threadgroup uchar *)tl, nullptr);
        return;
      }
    }
#endif
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, Relaxed>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate_any_native<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, NativeMxfp4, Relaxed>(s.format, x, s.w0, s.w1, s.meta, p.input_size,
                                            s.row0 + origin, my, tl,
                                            simd_group * 32 + simd_lane, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, 0, acc);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      output[o] = gguf_epilogue<Ep>(v, aux, o);
    });
  };
  moe_live_rows<Rows>(tile.rows, run);
}
template <ushort Rows, GgufEpilogue Ep, bool NativeMxfp4, bool Relaxed = false>
[[max_total_threads_per_threadgroup(GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                            device const uint *tile_count [[buffer(2)]], device uchar *w0 [[buffer(3)]],
                            device uchar *w1 [[buffer(4)]], device uchar *meta [[buffer(5)]], device uchar *sw0 [[buffer(6)]],
                            device uchar *sw1 [[buffer(7)]], device uchar *smeta [[buffer(8)]],
                            device bfloat *output [[buffer(9)]], device bfloat *aux [[buffer(10)]],
                            constant MoeGgufExpertParams &p [[buffer(11)]], uint2 group [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile<Rows, Ep, NativeMxfp4, Relaxed>(input, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta, output, aux, p, group,
                                 simd_lane, simd_group, stage, tl);
}
using MoeExpertGgufKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *, device uchar *,
                                 device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                 device bfloat *, device bfloat *, constant MoeGgufExpertParams &, uint2, uint, uint);
template [[host_name("moe_expert_gguf_m8_a")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpNone, false>;
template [[host_name("moe_expert_gguf_m8_g")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpUpWithGate, false>;
template [[host_name("moe_expert_gguf_m32_a")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone, false>;
template [[host_name("moe_expert_gguf_m32_g")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate, false>;
// The `_n` experts an Apple GPU family 10 host dispatches, whose MXFP4
// segments decode on the native FP4 path.
template [[host_name("moe_expert_gguf_m8_a_n")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpNone, true>;
template [[host_name("moe_expert_gguf_m8_g_n")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpUpWithGate, true>;
template [[host_name("moe_expert_gguf_m32_a_n")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone, true>;
template [[host_name("moe_expert_gguf_m32_g_n")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate, true>;
// The `_r` experts of an ungated block (ops::MoE's ungatedExperts, NVIDIA
// Nemotron): up with EpReluSquared — relu(up)^2 of the bf16-rounded sum,
// aux unread — beside the plain `_a` down; the gate slab does not exist.
template [[host_name("moe_expert_gguf_m8_r")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpReluSquared, false>;
template [[host_name("moe_expert_gguf_m32_r")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpReluSquared, false>;
template [[host_name("moe_expert_gguf_m8_r_n")]] kernel MoeExpertGgufKernel moe_expert_gguf<8, EpReluSquared, true>;
template [[host_name("moe_expert_gguf_m32_r_n")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpReluSquared, true>;
// Prefill-only relaxed-precision variants. Decode keeps the unsuffixed kernels strict.
template [[host_name("moe_expert_gguf_m32_a_relaxed")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone, false, true>;
template [[host_name("moe_expert_gguf_m32_g_relaxed")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate, false, true>;
template [[host_name("moe_expert_gguf_m32_r_relaxed")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpReluSquared, false, true>;
template [[host_name("moe_expert_gguf_m32_a_n_relaxed")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpNone, true, true>;
template [[host_name("moe_expert_gguf_m32_g_n_relaxed")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpUpWithGate, true, true>;
template [[host_name("moe_expert_gguf_m32_r_n_relaxed")]] kernel MoeExpertGgufKernel moe_expert_gguf<32, EpReluSquared, true, true>;

// A streamed tile's K partitions, the same split as upstream's resident
// expert tile: simdgroup pairs cover the two 32-column halves, and partition
// p covers [steps*p/P, steps*(p+1)/P). Partition zero adds the parked partial
// sums in partition order.
inline uint moe_stream_partition_first(uint steps, uint partition, uint partitions) {
  return steps * partition / partitions;
}
template <ushort Partitions>
inline float moe_stream_partition_total(threadgroup half *stage, uint half_index, uint row, uint lane) {
  float total = 0.0f;
  for (uint partition = 0; partition < Partitions; ++partition)
    total += reinterpret_cast<threadgroup const float *>(
        stage + (partition * 2 + half_index) * kStagedSimdgroupStage)[row * GGUF_STAGED_COLUMNS + lane];
  return total;
}

// The streamed variant of moe_gguf_expert_tile (ops/MoE.cpp's streamed
// prefill passes): the routed experts' planes are not bound — moe_gguf_stream_segment resolves the tile's expert
// through the arena's slot and chunk-address tables, and a tile whose expert
// holds no slot this round writes nothing (its expert's earlier round's
// output stands). Everything past the segment is the staged tile's own.
template <ushort Rows, GgufEpilogue Ep, ushort Partitions, bool NativeMxfp4, bool Relaxed = false, bool ColumnAll = false>
inline void moe_gguf_expert_tile_streamed(
    device bfloat *input, device const MoeTileDescriptor *tiles, device const uint *tile_count,
    device const uint *slots, device const ulong *chunks, device uchar *sw0, device uchar *sw1,
    device uchar *smeta, device bfloat *output, device bfloat *aux, constant MoeGgufStreamParams &p, uint2 group,
    uint simd_lane, uint simd_group, threadgroup half *stage, threadgroup half2 *tl,
    device const uint *tile_indices = nullptr) {
  const bool tmaj = p.reserved != 0;
  const uint compact_row = tmaj ? group.x : group.y;
  const uint colb = tmaj ? group.y : group.x;
  if (compact_row >= *tile_count) return;
  // The split hit/miss passes launch only their live tiles. `tile_indices`
  // maps that compact launch row back to the grouping's tile row, whose
  // grouped input/output rows must keep their original positions.
  const uint tile_row = tile_indices ? tile_indices[compact_row] : compact_row;
  const MoeTileDescriptor tile = tiles[tile_row];
  bool resident;
  const MoeGgufSegment s =
      moe_gguf_stream_segment(tile.expert, p, slots, chunks, sw0, sw1, smeta, resident);
  if (!resident) return;
  device bfloat *x = input + ulong(tile_row) * Rows * p.input_size;
  const ulong out = ulong(tile_row) * Rows * p.output_size;
  const uint half_index = simd_group % 2, partition = simd_group / 2;
  const uint origin = colb * GGUF_TILE_COLUMNS + half_index * GGUF_STAGED_COLUMNS;
  const uint steps = p.input_size / GGUF_STAGED_STEP;
  const uint first = moe_stream_partition_first(steps, partition, Partitions);
  const uint last = moe_stream_partition_first(steps, partition + 1, Partitions);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup float *parked = reinterpret_cast<threadgroup float *>(my);
  if constexpr (ColumnAll) {
    static_assert(Partitions == 1);
    for (uint row0 = 0; row0 < tile.rows; row0 += MOE_GGUF_COLUMN_ROWS) {
      const uint rows = min(tile.rows - row0, MOE_GGUF_COLUMN_ROWS);
      float sums[MOE_GGUF_COLUMN_ROWS];
      moe_formats<2>()(s.format, [&](auto f) {
        typedef decltype(f) F;
        quant_pair_table<F>(tl, simd_group * 32 + simd_lane,
                            Partitions * GGUF_STAGED_THREADS);
        column_dot<F, MOE_GGUF_COLUMN_ROWS, true>(
            x + ulong(row0) * p.input_size, rows, p.input_size, s.w0,
            s.w1, s.meta, s.row0 + origin + simd_lane, first,
            last, tl, sums, p.valid_rows);
      });
      for (uint row = 0; row < rows; ++row) {
        const ulong o = out + ulong(row0 + row) * p.output_size + origin + simd_lane;
        output[o] = gguf_epilogue<Ep>(sums[row], aux, o);
      }
    }
    return;
  }
  if (!p.force_staged && moe_column_tile(tiles, tile_row)) {
    float sums[MOE_GGUF_COLUMN_ROWS];
    moe_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      quant_pair_table<F>(tl, simd_group * 32 + simd_lane,
                          Partitions * GGUF_STAGED_THREADS);
      column_dot<F, MOE_GGUF_COLUMN_ROWS, true>(x, tile.rows, p.input_size, s.w0,
                                                s.w1, s.meta,
                                                s.row0 + origin + simd_lane, first,
                                                last, tl, sums, p.valid_rows);
    });
    if constexpr (Partitions > 1) {
      for (uint row = 0; row < tile.rows; ++row)
        parked[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (partition == 0) {
        for (uint row = 0; row < tile.rows; ++row) {
          const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
          output[o] = gguf_epilogue<Ep>(moe_stream_partition_total<Partitions>(stage, half_index, row, simd_lane), aux, o);
        }
      }
      return;
    }
    for (uint row = 0; row < tile.rows; ++row) {
      const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
      output[o] = gguf_epilogue<Ep>(sums[row], aux, o);
    }
    return;
  }
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
#if defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
    // MXFP4 experts take the multiplane tile (kernels/common/
    // gguf_mxfp4_tile.h): 8 rows live, like the fused kernels; the tile
    // never splits K, so its partials, counter and arrival go unused.
    if constexpr (NativeMxfp4) {
      if (R <= 8 && s.format == GGUF_FMT_MXFP4) {
        gguf_decode_mxfp4_tile<R, Ep>(x, s.w0, s.meta, output + out, (device coherent(device) float *)nullptr,
                                      nullptr, aux + out, p.input_size, 1, p.output_size, s.row0 + origin,
                                      origin, 0, simd_lane, simd_group, stage, (threadgroup uchar *)tl, nullptr);
        return;
      }
    }
#endif
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, Relaxed>(x, p.input_size, my);
    gguf_zero(acc);
    moe_formats<2>()(s.format, [&](auto f) {
      typedef decltype(f) F;
      quant_pair_table<F>(tl, simd_group * 32 + simd_lane,
                          Partitions * GGUF_STAGED_THREADS);
      staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, Relaxed, true>(
          x, s.w0, s.w1, s.meta, p.input_size, s.row0 + origin, my, tl,
          simd_lane, first, last, first, acc, p.valid_rows);
    });
    if constexpr (Partitions > 1) {
      static_assert(R * GGUF_STAGED_COLUMNS * sizeof(float) <= kStagedSimdgroupStage * sizeof(half),
                    "a partition's sums fit its stage");
      gguf_elements(acc, [&](uint row, uint column, float v) {
        parked[row * GGUF_STAGED_COLUMNS + column] = v;
      });
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (partition == 0) {
        for (uint row = 0; row < tile.rows; ++row) {
          const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
          output[o] = gguf_epilogue<Ep>(moe_stream_partition_total<Partitions>(stage, half_index, row, simd_lane), aux, o);
        }
      }
      return;
    }
    gguf_elements(acc, [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      output[o] = gguf_epilogue<Ep>(v, aux, o);
    });
  };
  moe_live_rows<Rows>(tile.rows, run);
}
template <ushort Rows, GgufEpilogue Ep, ushort Partitions = 1>
[[max_total_threads_per_threadgroup(Partitions * GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_streamed(device bfloat *input [[buffer(0)]],
                                     device const MoeTileDescriptor *tiles [[buffer(1)]],
                                     device const uint *tile_count [[buffer(2)]],
                                     device const uint *slots [[buffer(3)]],
                                     device const ulong *chunks [[buffer(4)]],
                                     device uchar *sw0 [[buffer(5)]], device uchar *sw1 [[buffer(6)]],
                                     device uchar *smeta [[buffer(7)]], device bfloat *output [[buffer(8)]],
                                     device bfloat *aux [[buffer(9)]],
                                     constant MoeGgufStreamParams &p [[buffer(10)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint simd_lane [[thread_index_in_simdgroup]],
                                     uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[Partitions * kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile_streamed<Rows, Ep, Partitions, false>(input, tiles, tile_count, slots, chunks, sw0, sw1, smeta, output,
                                     aux, p, group, simd_lane, simd_group, stage, tl);
}
using MoeExpertGgufStreamedKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                         device const uint *, device const ulong *, device uchar *, device uchar *,
                                         device uchar *, device bfloat *, device bfloat *,
                                         constant MoeGgufStreamParams &, uint2, uint, uint);
template [[host_name("moe_expert_gguf_streamed_m8_a")]] kernel MoeExpertGgufStreamedKernel
    moe_expert_gguf_streamed<8, EpNone>;
template [[host_name("moe_expert_gguf_streamed_m8_g")]] kernel MoeExpertGgufStreamedKernel
    moe_expert_gguf_streamed<8, EpUpWithGate>;
template [[host_name("moe_expert_gguf_streamed_m32_a")]] kernel MoeExpertGgufStreamedKernel
    moe_expert_gguf_streamed<32, EpNone>;
template [[host_name("moe_expert_gguf_streamed_m32_g")]] kernel MoeExpertGgufStreamedKernel
    moe_expert_gguf_streamed<32, EpUpWithGate>;
// The `_r` streamed experts of an ungated latent block (NVIDIA Nemotron Bolt):
// up with squared ReLU, down with no epilogue, and no gate projection at all.
template [[host_name("moe_expert_gguf_streamed_m8_r")]] kernel MoeExpertGgufStreamedKernel
    moe_expert_gguf_streamed<8, EpReluSquared>;
template [[host_name("moe_expert_gguf_streamed_m32_r")]] kernel MoeExpertGgufStreamedKernel
    moe_expert_gguf_streamed<32, EpReluSquared>;

// GPU compaction of one split hit/miss repetition. Running this after the
// repetition's slot-table event makes both the table and the grouping visible
// in ordinary GPU dispatch order; the following indirect expert dispatches
// then fetch grids written on device rather than relying on CPU writes racing
// a compute pass that has already begun.
kernel void moe_compact_streamed_tiles(
    device const MoeTileDescriptor *tiles [[buffer(0)]],
    device const uint *grouped_tile_count [[buffer(1)]],
    device const uint *slots [[buffer(2)]],
    device uint *tile_indices [[buffer(3)]],
    device uint *compact_tile_count [[buffer(4)]],
    device uint *gate_up_grid [[buffer(5)]],
    device uint *down_grid [[buffer(6)]],
    device const uint *stream_control [[buffer(7)]],
    constant MoeCompactStreamParams &p [[buffer(8)]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint grouped = min(*grouped_tile_count, p.capacity);
  // control[0] means every routed tile already ran in the unified resident
  // pass. control[1] means that pass owns the resident hits even when misses
  // remain. Hit repetitions therefore yield to control[1], while miss
  // repetitions yield only to control[0].
  const bool suppress = p.reserved == 1
      ? stream_control[1] != 0
      : p.reserved == 2 && stream_control[0] != 0;
  // Thirty-two ordered contiguous spans scan in parallel. The per-lane
  // exclusive prefix preserves the original grouping order exactly.
  const uint chunk = (grouped + 31u) / 32u;
  const uint begin = lane * chunk;
  const uint end = min(grouped, begin + chunk);
  const bool maskable = chunk <= 32;
  uint includeMask = 0;
  uint mine = 0;
  for (uint tile_row = begin; tile_row < end; ++tile_row) {
    const uint expert = tiles[tile_row].expert;
    bool include = false;
    if (expert == p.experts) {
      include = p.includeShared != 0;
    } else if (expert < p.experts) {
      include = slots[expert] != 0xffffffffu;
    }
    if (include && !suppress) {
      ++mine;
      if (maskable) includeMask |= 1u << (tile_row - begin);
    }
  }
  const uint base = simd_prefix_exclusive_sum(mine);
  const uint live = simd_sum(mine);
  uint written = 0;
  if (maskable) {
    for (uint tile_row = begin; tile_row < end; ++tile_row)
      if (includeMask & (1u << (tile_row - begin)))
        tile_indices[base + written++] = tile_row;
  } else {
    for (uint tile_row = begin; tile_row < end; ++tile_row) {
      const uint expert = tiles[tile_row].expert;
      bool include = false;
      if (expert == p.experts) {
        include = p.includeShared != 0;
      } else if (expert < p.experts) {
        include = slots[expert] != 0xffffffffu;
      }
      if (include && !suppress)
        tile_indices[base + written++] = tile_row;
    }
  }
  if (lane == 0) {
    *compact_tile_count = live;
    // Empty repetitions still need a valid nonzero indirect grid. Collapse
    // them to one trivial group instead of scanning every output column.
    const bool empty = live == 0;
    gate_up_grid[0] = empty ? 1u : p.gateUpColumns;
    gate_up_grid[1] = empty ? 1u : live;
    gate_up_grid[2] = 1;
    down_grid[0] = empty ? 1u : p.downColumns;
    down_grid[1] = empty ? 1u : live;
    down_grid[2] = 1;
  }
}

// Snapshots the arena residency table at grouping time and classifies the
// step's routed tiles without any host round-trip. control[1] marks a union
// small enough for the host to pin across every asynchronous batch; its
// resident tiles then run immediately in one unified hit pass, even when
// other tiles still wait for exact staging. control[0] additionally marks
// the all-resident case, in which every miss repetition is empty. The
// snapshot, not the mutable arena table, is what the resident pass reads
// while exact staging proceeds on the CPU.
kernel void moe_snapshot_resident_streamed_tiles(
    device const MoeTileDescriptor *tiles [[buffer(0)]],
    device const uint *grouped_tile_count [[buffer(1)]],
    device const uint *source_slots [[buffer(2)]],
    device uint *snapshot_slots [[buffer(3)]],
    device uint *tile_indices [[buffer(4)]],
    device uint *compact_tile_count [[buffer(5)]],
    device uint *gate_up_grid [[buffer(6)]],
    device uint *down_grid [[buffer(7)]],
    device uint *stream_control [[buffer(8)]],
    constant MoeCompactStreamParams &p [[buffer(9)]],
    uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint local_slots[1024];
  const bool local = p.experts <= 1024;
  for (uint expert = lane; expert < p.experts; expert += 32) {
    const uint slot = source_slots[expert];
    snapshot_slots[expert] = slot;
    if (local) local_slots[expert] = slot;
  }
  threadgroup_barrier(local ? mem_flags::mem_threadgroup
                            : mem_flags::mem_device,
                      memory_order_acq_rel);
  const auto slot_at = [&](uint expert) -> uint {
    return local ? local_slots[expert] : snapshot_slots[expert];
  };
  const uint grouped = min(*grouped_tile_count, p.capacity);
  // Tiles are sorted by expert. Contiguous lane spans count a distinct expert
  // only at its global first tile, preserving the exact union cardinality.
  const uint chunk = (grouped + 31u) / 32u;
  const uint begin = lane * chunk;
  const uint end = min(grouped, begin + chunk);
  uint distinctMine = 0;
  uint missingMine = 0;
  for (uint tile_row = begin; tile_row < end; ++tile_row) {
    const uint expert = tiles[tile_row].expert;
    if (expert >= p.experts) continue;
    if (tile_row == 0 || tiles[tile_row - 1].expert != expert)
      ++distinctMine;
    if (slot_at(expert) == 0xffffffffu)
      missingMine = 1;
  }
  const uint distinct = simd_sum(distinctMine);
  const uint missingVotes = simd_sum(missingMine);
  const bool missing = missingVotes != 0;
  // An all-resident union needs no victim margin: exact staging makes no
  // claims, so nothing can overwrite the snapshot's hits. Only a mixed
  // union needs the capacity proof that lets the host pin every hit.
  const bool unifiedHits = !missing || distinct <= p.unionCapacity;
  const bool maskable = chunk <= 32;
  uint includeMask = 0;
  uint mine = 0;
  if (unifiedHits) {
    for (uint tile_row = begin; tile_row < end; ++tile_row) {
      const uint expert = tiles[tile_row].expert;
      const bool include = expert == p.experts
          ? p.includeShared != 0
          : expert < p.experts && slot_at(expert) != 0xffffffffu;
      if (include) {
        ++mine;
        if (maskable) includeMask |= 1u << (tile_row - begin);
      }
    }
  }
  const uint base = simd_prefix_exclusive_sum(mine);
  const uint live = simd_sum(mine);
  uint written = 0;
  if (unifiedHits) {
    if (maskable) {
      for (uint tile_row = begin; tile_row < end; ++tile_row)
        if (includeMask & (1u << (tile_row - begin)))
          tile_indices[base + written++] = tile_row;
    } else {
      for (uint tile_row = begin; tile_row < end; ++tile_row) {
        const uint expert = tiles[tile_row].expert;
        const bool include = expert == p.experts
            ? p.includeShared != 0
            : expert < p.experts && slot_at(expert) != 0xffffffffu;
        if (include) tile_indices[base + written++] = tile_row;
      }
    }
  }
  if (lane == 0) {
    stream_control[0] = !missing ? 1u : 0u;
    stream_control[1] = unifiedHits ? 1u : 0u;
    stream_control[2] = distinct;
    stream_control[3] = missing ? 1u : 0u;
    *compact_tile_count = live;
    const bool empty = live == 0;
    gate_up_grid[0] = empty ? 1u : p.gateUpColumns;
    gate_up_grid[1] = empty ? 1u : live;
    gate_up_grid[2] = 1;
    down_grid[0] = empty ? 1u : p.downColumns;
    down_grid[1] = empty ? 1u : live;
    down_grid[2] = 1;
  }
}

// Compactly indexed streamed passes. The split hit/miss pipeline writes one
// list of original grouping-tile rows per pass and sizes the launch
// indirectly from that list's count. The kernel still resolves descriptors,
// grouped input rows and output rows through the original tile index; only
// the launch scan is compacted. Buffer 10 is the index list and buffer 11
// the constant parameters, so ordinary streamed kernels keep their ABI.
template <ushort Rows, GgufEpilogue Ep, ushort Partitions = 1, bool ColumnAll = false>
[[max_total_threads_per_threadgroup(Partitions * GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_streamed_indexed(
    device bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device const uint *slots [[buffer(3)]],
    device const ulong *chunks [[buffer(4)]],
    device uchar *sw0 [[buffer(5)]], device uchar *sw1 [[buffer(6)]],
    device uchar *smeta [[buffer(7)]], device bfloat *output [[buffer(8)]],
    device bfloat *aux [[buffer(9)]],
    device const uint *tile_indices [[buffer(10)]],
    constant MoeGgufStreamParams &p [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[ColumnAll ? 1 : Partitions * kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_expert_tile_streamed<Rows, Ep, Partitions, false, false, ColumnAll>(
      input, tiles, tile_count, slots, chunks, sw0, sw1, smeta, output,
      aux, p, group, simd_lane, simd_group, stage, tl, tile_indices);
}
using MoeExpertGgufStreamedIndexedKernel = void(
    device bfloat *, device const MoeTileDescriptor *, device const uint *,
    device const uint *, device const ulong *, device uchar *, device uchar *,
    device uchar *, device bfloat *, device bfloat *, device const uint *,
    constant MoeGgufStreamParams &, uint2, uint, uint);
template [[host_name("moe_expert_gguf_streamed_indexed_m8_a")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpNone>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_g")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpUpWithGate>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_ac")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpNone, 1, true>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_gc")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpUpWithGate, 1, true>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8k2_a")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpNone, 2>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8k2_g")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpUpWithGate, 2>;
template [[host_name("moe_expert_gguf_streamed_indexed_m32_a")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<32, EpNone>;
template [[host_name("moe_expert_gguf_streamed_indexed_m32_g")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<32, EpUpWithGate>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_r")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<8, EpReluSquared>;
template [[host_name("moe_expert_gguf_streamed_indexed_m32_r")]] kernel MoeExpertGgufStreamedIndexedKernel
    moe_expert_gguf_streamed_indexed<32, EpReluSquared>;

// The streamed fused gate+up tile, upstream's parallel gate/up layout
// adapted to the arena chunk tables. A threadgroup covers 32 output columns;
// even simdgroups compute gate, odd simdgroups up, each pair of simdgroups
// over one K partition. Every simdgroup parks fp32 sums in its own stage;
// partition zero then reduces partitions in order, parks bf16 gate values,
// and the up simdgroup writes bf16(up) * silu(bf16(gate)), bitwise the split
// passes' epilogue association.
// Upstream's outlined fused column tile, adapted to compact-native streamed
// planes. Outlining keeps the column walk out of the staged kernel's register
// pressure; one cross-simdgroup barrier publishes gate before up writes.
template <ushort ColumnRows>
__attribute__((noinline)) void moe_gguf_fused_column_p1(
    device bfloat *x, uint rows, uint input_size, uint output_size,
    MoeGgufSegment s, uint origin, uint simd_lane,
    threadgroup half2 *table, bool up_half, threadgroup bfloat *gate_values,
    device bfloat *output, ulong out, uint valid_rows) {
  for (uint row0 = 0; row0 < rows; row0 += ColumnRows) {
    const uint chunk_rows = min(rows - row0, uint(ColumnRows));
    float sums[ColumnRows];
    moe_formats<4>()(s.format, [&](auto f) {
      column_dot<decltype(f), ColumnRows, true>(
          x + ulong(row0) * input_size, chunk_rows, input_size, s.w0, s.w1,
          s.meta, s.row0 + origin + simd_lane, 0,
          input_size / GGUF_STAGED_STEP, table, sums, valid_rows);
    });
    if (!up_half) {
      for (uint row = 0; row < chunk_rows; ++row)
        gate_values[(row0 + row) * GGUF_STAGED_COLUMNS + simd_lane] =
            bfloat(sums[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    if (up_half) {
      for (uint row = 0; row < chunk_rows; ++row) {
        const ulong o = out + ulong(row0 + row) * output_size + origin + simd_lane;
        const float gate_sum =
            float(gate_values[(row0 + row) * GGUF_STAGED_COLUMNS + simd_lane]);
        output[o] = bfloat(float(bfloat(sums[row])) * richengine_silu(gate_sum));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  }
}

// Upstream's outlined fused staged tile. The accumulator's stage is reusable
// once gguf_elements has the fp32 sums; parking their final bf16 rounding in
// place halves the cross-simdgroup traffic without changing one-partition
// bits.
template <class F, ushort R>
__attribute__((noinline)) void moe_gguf_fused_staged_p1(
    device bfloat *x, MoeGgufSegment s, uint input_size, uint origin,
    threadgroup half *my, threadgroup half2 *table, uint simd_lane,
    threadgroup bfloat *parked16, uint valid_rows) {
  auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
      x, input_size, my);
  gguf_zero(acc);
  staged_accumulate<F, R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false, true>(
      x, s.w0, s.w1, s.meta, input_size, s.row0 + origin, my, table,
      simd_lane, 0, input_size / GGUF_STAGED_STEP, 0, acc, valid_rows);
  gguf_elements(acc, [&](uint row, uint column, float v) {
    parked16[row * GGUF_STAGED_COLUMNS + column] = bfloat(v);
  });
}

template <ushort Rows, ushort Partitions, ushort Tables = 2, ushort ColumnBlocks = 1, bool ColumnAll = false>
inline void moe_gguf_fused_stream_tile(
    device bfloat *input, device const MoeTileDescriptor *tiles,
    device const uint *tile_count, device const uint *slots,
    device const ulong *chunks, device uchar *gsw0, device uchar *gsw1,
    device uchar *gsmeta, device uchar *usw0, device uchar *usw1,
    device uchar *usmeta, device bfloat *output,
    constant MoeGgufStreamFusedParams &p, uint2 group, uint simd_lane,
    uint simd_group, threadgroup half *stage, threadgroup half2 *tl,
    threadgroup bfloat *gate_values, device const uint *tile_indices = nullptr) {
  const uint compact_row = group.y;
  if (compact_row >= *tile_count) return;
  const uint tile_row = tile_indices ? tile_indices[compact_row] : compact_row;
  const MoeTileDescriptor tile = tiles[tile_row];
  bool gate_resident, up_resident;
  const MoeGgufSegment gate = moe_gguf_stream_segment_fmt(
      tile.expert, p.experts, p.output_size, p.gate_plane0_stride,
      p.gate_plane1_stride, p.gate_meta_stride, p.gate_routed_format,
      p.gate_shared_format, p.floor_slots, p.chunk_slots, 0, p.skip_shared,
      slots, chunks, gsw0, gsw1, gsmeta, gate_resident);
  const MoeGgufSegment up = moe_gguf_stream_segment_fmt(
      tile.expert, p.experts, p.output_size, p.up_plane0_stride,
      p.up_plane1_stride, p.up_meta_stride, p.up_routed_format,
      p.up_shared_format, p.floor_slots, p.chunk_slots, 1, p.skip_shared,
      slots, chunks, usw0, usw1, usmeta, up_resident);
  if (!gate_resident || !up_resident) return;

  device bfloat *x = input + ulong(tile_row) * Rows * p.input_size;
  const ulong out = ulong(tile_row) * Rows * p.output_size;
  static_assert(ColumnBlocks == 1 || Partitions == 1,
                "wide fused gate/up currently supports one K partition");
  const bool up_half = (simd_group & 1) != 0;
  const uint partition = ColumnBlocks == 1 ? simd_group / 2 : 0;
  const uint column_block = ColumnBlocks == 1 ? 0 : simd_group / 2;
  const uint origin = group.x * (GGUF_STAGED_COLUMNS * ColumnBlocks) +
                      column_block * GGUF_STAGED_COLUMNS;
  const uint steps = p.input_size / GGUF_STAGED_STEP;
  const uint first = moe_stream_partition_first(steps, partition, Partitions);
  const uint last = moe_stream_partition_first(steps, partition + 1, Partitions);
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  threadgroup float *parked = reinterpret_cast<threadgroup float *>(my);
  const MoeGgufSegment s = up_half ? up : gate;
  threadgroup half2 *table =
      tl + (up_half && Tables == 2 ? kQuantPairTableEntries : 0);
  const uint thread_index = simd_group * 32 + simd_lane;
  const uint threads = Partitions * ColumnBlocks * GGUF_STAGED_THREADS;

  bool tables = false;
  moe_formats<4>()(gate.format, [&](auto f) {
    tables |= quant_pair_entries<decltype(f)>(tl, thread_index, threads);
  });
  if constexpr (Tables == 2)
    moe_formats<4>()(up.format, [&](auto f) {
      tables |= quant_pair_entries<decltype(f)>(tl + kQuantPairTableEntries,
                                                thread_index, threads);
    });
  if (tables) threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  const uint gate_stride = Partitions == 1
      ? ColumnBlocks * kStagedSimdgroupStage
      : 32 * GGUF_STAGED_COLUMNS;
  threadgroup bfloat *half_gate_values = gate_values + column_block * gate_stride;
  const auto finish = [&](uint rows) {
    const auto total = [&](uint row, bool want_up) {
      if constexpr (Partitions == 1) {
        const uint stage_half = ColumnBlocks == 1
                              ? (want_up ? 1u : 0u)
                              : (simd_group & ~1u) + (want_up ? 1u : 0u);
        threadgroup const bfloat *at = reinterpret_cast<threadgroup const bfloat *>(
            stage + stage_half * kStagedSimdgroupStage);
        return float(at[row * GGUF_STAGED_COLUMNS + simd_lane]);
      } else {
        float sum = 0.0f;
        for (uint part = 0; part < Partitions; ++part) {
          threadgroup const float *at = reinterpret_cast<threadgroup const float *>(
              stage + (part * 2 + (want_up ? 1 : 0)) * kStagedSimdgroupStage);
          sum += at[row * GGUF_STAGED_COLUMNS + simd_lane];
        }
        return sum;
      }
    };
    if (partition == 0 && !up_half) {
      for (uint row = 0; row < rows; ++row)
        half_gate_values[row * GGUF_STAGED_COLUMNS + simd_lane] =
            bfloat(total(row, false));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    if (partition == 0 && up_half) {
      for (uint row = 0; row < rows; ++row) {
        const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
        const float up_sum = total(row, true);
        const float gate_sum =
            float(half_gate_values[row * GGUF_STAGED_COLUMNS + simd_lane]);
        output[o] = bfloat(float(bfloat(up_sum)) * richengine_silu(gate_sum));
      }
    }
  };

  if constexpr (ColumnAll) {
    static_assert(Partitions == 1);
    moe_gguf_fused_column_p1<MOE_GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, p.output_size, s,
                                   origin, simd_lane, table, up_half, half_gate_values,
                                   output, out, p.valid_rows);
    return;
  }
  if (!p.force_staged && moe_column_tile(tiles, tile_row)) {
    if constexpr (Partitions == 1) {
      moe_gguf_fused_column_p1<MOE_GGUF_COLUMN_ROWS>(x, tile.rows, p.input_size, p.output_size, s,
                               origin, simd_lane, table, up_half, half_gate_values,
                               output, out, p.valid_rows);
    } else {
      float sums[MOE_GGUF_COLUMN_ROWS];
      moe_formats<4>()(s.format, [&](auto f) {
        column_dot<decltype(f), MOE_GGUF_COLUMN_ROWS, true>(
            x, tile.rows, p.input_size, s.w0, s.w1, s.meta,
            s.row0 + origin + simd_lane, first, last, table, sums,
            p.valid_rows);
      });
      for (uint row = 0; row < tile.rows; ++row)
        parked[row * GGUF_STAGED_COLUMNS + simd_lane] = sums[row];
      threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      finish(tile.rows);
    }
    return;
  }

  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    static_assert(R * GGUF_STAGED_COLUMNS * sizeof(float) <=
                      kStagedSimdgroupStage * sizeof(half),
                  "a fused partition's sums fit its stage");
    if constexpr (Partitions == 1) {
      threadgroup bfloat *parked16 = reinterpret_cast<threadgroup bfloat *>(my);
      moe_formats<4>()(s.format, [&](auto f) {
        moe_gguf_fused_staged_p1<decltype(f), R>(
            x, s, p.input_size, origin, my, table, simd_lane, parked16,
            p.valid_rows);
      });
    } else {
      auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(
          x, p.input_size, my);
      gguf_zero(acc);
      moe_formats<4>()(s.format, [&](auto f) {
        staged_accumulate<decltype(f), R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false, true>(
            x, s.w0, s.w1, s.meta, p.input_size, s.row0 + origin, my, table,
            simd_lane, first, last, first, acc, p.valid_rows);
      });
      gguf_elements(acc, [&](uint row, uint column, float v) {
        parked[row * GGUF_STAGED_COLUMNS + column] = v;
      });
    }
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    finish(tile.rows);
  };
  moe_live_rows<Rows>(tile.rows, run);
}

template <ushort Rows, ushort Partitions, ushort Tables = 2, ushort ColumnBlocks = 1, bool ColumnAll = false>
[[max_total_threads_per_threadgroup(Partitions * ColumnBlocks * GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_streamed_fused(
    device bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device const uint *slots [[buffer(3)]],
    device const ulong *chunks [[buffer(4)]],
    device uchar *gsw0 [[buffer(5)]], device uchar *gsw1 [[buffer(6)]],
    device uchar *gsmeta [[buffer(7)]], device uchar *usw0 [[buffer(8)]],
    device uchar *usw1 [[buffer(9)]], device uchar *usmeta [[buffer(10)]],
    device bfloat *output [[buffer(11)]],
    constant MoeGgufStreamFusedParams &p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[ColumnAll ? 1 : Partitions * ColumnBlocks * kStagedStages];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  // One partition parks gate in simdgroup zero's stage at exactly the fused
  // epilogue's indexing. Alias the cross-half gate array there instead of
  // costing every column-tile threadgroup another 2 KiB of threadgroup
  // memory; the column path does not use the stage at all. Two partitions
  // still hold fp32 partials in that memory and need a separate epilogue array.
  threadgroup bfloat gate_values[ColumnAll ? Rows * GGUF_STAGED_COLUMNS : (Partitions == 1 ? 1 : 32 * GGUF_STAGED_COLUMNS)];
  threadgroup bfloat *gate_values_ptr = gate_values;
  if constexpr (!ColumnAll && Partitions == 1)
    gate_values_ptr = reinterpret_cast<threadgroup bfloat *>(stage);
  moe_gguf_fused_stream_tile<Rows, Partitions, Tables, ColumnBlocks, ColumnAll>(
      input, tiles, tile_count, slots, chunks, gsw0, gsw1, gsmeta, usw0,
      usw1, usmeta, output, p, group, simd_lane, simd_group, stage, tl,
      gate_values_ptr);
}

template <ushort Rows, ushort Partitions, ushort Tables = 2, ushort ColumnBlocks = 1, bool ColumnAll = false>
[[max_total_threads_per_threadgroup(Partitions * ColumnBlocks * GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_streamed_fused_indexed(
    device bfloat *input [[buffer(0)]],
    device const MoeTileDescriptor *tiles [[buffer(1)]],
    device const uint *tile_count [[buffer(2)]],
    device const uint *slots [[buffer(3)]],
    device const ulong *chunks [[buffer(4)]],
    device uchar *gsw0 [[buffer(5)]], device uchar *gsw1 [[buffer(6)]],
    device uchar *gsmeta [[buffer(7)]], device uchar *usw0 [[buffer(8)]],
    device uchar *usw1 [[buffer(9)]], device uchar *usmeta [[buffer(10)]],
    device bfloat *output [[buffer(11)]],
    device const uint *tile_indices [[buffer(12)]],
    constant MoeGgufStreamFusedParams &p [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[ColumnAll ? 1 : Partitions * ColumnBlocks * kStagedStages];
  threadgroup half2 tl[Tables * kQuantPairTableEntries];
  // One partition parks gate in simdgroup zero's stage at exactly the fused
  // epilogue's indexing. Alias the cross-half gate array there instead of
  // costing every column-tile threadgroup another 2 KiB of threadgroup
  // memory; the column path does not use the stage at all. Two partitions
  // still hold fp32 partials in that memory and need a separate epilogue array.
  threadgroup bfloat gate_values[ColumnAll ? Rows * GGUF_STAGED_COLUMNS : (Partitions == 1 ? 1 : 32 * GGUF_STAGED_COLUMNS)];
  threadgroup bfloat *gate_values_ptr = gate_values;
  if constexpr (!ColumnAll && Partitions == 1)
    gate_values_ptr = reinterpret_cast<threadgroup bfloat *>(stage);
  moe_gguf_fused_stream_tile<Rows, Partitions, Tables, ColumnBlocks, ColumnAll>(
      input, tiles, tile_count, slots, chunks, gsw0, gsw1, gsmeta, usw0,
      usw1, usmeta, output, p, group, simd_lane, simd_group, stage, tl,
      gate_values_ptr, tile_indices);
}

using MoeExpertGgufStreamedFusedKernel = void(
    device bfloat *, device const MoeTileDescriptor *, device const uint *,
    device const uint *, device const ulong *, device uchar *, device uchar *,
    device uchar *, device uchar *, device uchar *, device uchar *,
    device bfloat *, constant MoeGgufStreamFusedParams &, uint2, uint, uint);
template [[host_name("moe_expert_gguf_streamed_m8_gu")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 1>;
template [[host_name("moe_expert_gguf_streamed_m8_gu1")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 1, 1>;
template [[host_name("moe_expert_gguf_streamed_m8_guc")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 1, 2, 1, true>;
template [[host_name("moe_expert_gguf_streamed_m8_guc1")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 1, 1, 1, true>;
template [[host_name("moe_expert_gguf_streamed_m8_gu64")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 1, 2, 2>;
template [[host_name("moe_expert_gguf_streamed_m8_gu641")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 1, 1, 2>;
template [[host_name("moe_expert_gguf_streamed_m8k2_gu")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 2>;
template [[host_name("moe_expert_gguf_streamed_m8k2_gu1")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<8, 2, 1>;
template [[host_name("moe_expert_gguf_streamed_m32_gu")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<32, 1>;
template [[host_name("moe_expert_gguf_streamed_m32_gu1")]] kernel MoeExpertGgufStreamedFusedKernel
    moe_expert_gguf_streamed_fused<32, 1, 1>;

using MoeExpertGgufStreamedFusedIndexedKernel = void(
    device bfloat *, device const MoeTileDescriptor *, device const uint *,
    device const uint *, device const ulong *, device uchar *, device uchar *,
    device uchar *, device uchar *, device uchar *, device uchar *,
    device bfloat *, device const uint *, constant MoeGgufStreamFusedParams &,
    uint2, uint, uint);
template [[host_name("moe_expert_gguf_streamed_indexed_m8_gu")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 1>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_gu1")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 1, 1>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_guc")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 1, 2, 1, true>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_guc1")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 1, 1, 1, true>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_gu64")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 1, 2, 2>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8_gu641")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 1, 1, 2>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8k2_gu")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 2>;
template [[host_name("moe_expert_gguf_streamed_indexed_m8k2_gu1")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<8, 2, 1>;
template [[host_name("moe_expert_gguf_streamed_indexed_m32_gu")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<32, 1>;
template [[host_name("moe_expert_gguf_streamed_indexed_m32_gu1")]] kernel MoeExpertGgufStreamedFusedIndexedKernel
    moe_expert_gguf_streamed_fused_indexed<32, 1, 1>;

// The fused gate+up staged tile (ops::MoE's addGgufExperts, unpaced
// non-register plans): each simdgroup accumulates the tile's gate columns
// and up columns back to back on the same staged weights loop, and stores
// silu(gate) * up straight to the intermediate — the split passes'
// EpUpWithGate association (bf16-rounded up times silu of the bf16-rounded
// gate) without the expertOutput round trip or a second dispatch. The
// threadgroup barrier between the two accumulates keeps a format change's
// pair-table refill off the other simdgroup's in-flight dequant reads.
template <ushort Rows, bool Indirect>
inline void moe_gguf_fused_tile_impl(device bfloat *input, device const MoeTileDescriptor *tiles, device const uint *tile_count,
                                     device uchar *gw0, device uchar *gw1, device uchar *gmeta, device uchar *gsw0,
                                     device uchar *gsw1, device uchar *gsmeta, device uchar *uw0, device uchar *uw1,
                                     device uchar *umeta, device uchar *usw0, device uchar *usw1, device uchar *usmeta,
                                     device bfloat *output, constant MoeGgufFusedParams &p, uint2 group, uint simd_lane,
                                     uint simd_group, threadgroup half *stage, threadgroup half2 *tl,
                                     device const bfloat *source, device const uint *grouped_routes) {
  const bool tmaj = p.reserved != 0;
  const uint tile_row = tmaj ? group.x : group.y;
  const uint colb = tmaj ? group.y : group.x;
  if (tile_row >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[tile_row];
  const MoeGgufSegment gate = moe_gguf_segment_fmt(tile.expert, p.experts, p.input_size, p.output_size,
                                                 p.gate_routed_format, p.gate_shared_format, gw0, gw1, gmeta,
                                                 gsw0, gsw1, gsmeta);
  const MoeGgufSegment up = moe_gguf_segment_fmt(tile.expert, p.experts, p.input_size, p.output_size,
                                               p.up_routed_format, p.up_shared_format, uw0, uw1, umeta,
                                               usw0, usw1, usmeta);
  device bfloat *x = input + ulong(tile_row) * Rows * p.input_size;
  const ulong out = ulong(tile_row) * Rows * p.output_size;
  const uint origin = colb * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  if (!p.force_staged && moe_column_tile(tiles, tile_row)) {
    float gs[MOE_GGUF_COLUMN_ROWS], us[MOE_GGUF_COLUMN_ROWS];
    if constexpr (Indirect) {
      column_dot_any_indirect<MOE_GGUF_COLUMN_ROWS>(gate.format, source, grouped_routes, tile_row * Rows,
                                                    p.routes_per_row, tile.rows, p.input_size, gate.w0, gate.w1,
                                                    gate.meta, gate.row0 + origin + simd_lane, 0,
                                                    p.input_size / 32, tl, simd_group * 32 + simd_lane,
                                                    GGUF_STAGED_THREADS, gs);
      column_dot_any_indirect<MOE_GGUF_COLUMN_ROWS>(up.format, source, grouped_routes, tile_row * Rows,
                                                    p.routes_per_row, tile.rows, p.input_size, up.w0, up.w1,
                                                    up.meta, up.row0 + origin + simd_lane, 0,
                                                    p.input_size / 32, tl, simd_group * 32 + simd_lane,
                                                    GGUF_STAGED_THREADS, us);
    } else {
      column_dot_any<MOE_GGUF_COLUMN_ROWS>(gate.format, x, tile.rows, p.input_size, gate.w0, gate.w1, gate.meta,
                                           gate.row0 + origin + simd_lane, 0, p.input_size / 32, tl,
                                           simd_group * 32 + simd_lane, GGUF_STAGED_THREADS, gs);
      column_dot_any<MOE_GGUF_COLUMN_ROWS>(up.format, x, tile.rows, p.input_size, up.w0, up.w1, up.meta,
                                           up.row0 + origin + simd_lane, 0, p.input_size / 32, tl,
                                           simd_group * 32 + simd_lane, GGUF_STAGED_THREADS, us);
    }
    for (uint row = 0; row < tile.rows; ++row) {
      const ulong o = out + ulong(row) * p.output_size + origin + simd_lane;
      output[o] = bfloat(float(bfloat(us[row])) *
                         richengine_silu(float(bfloat(gs[row]))));
    }
    return;
  }
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
    auto acc_g = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    auto acc_u = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc_g);
    gguf_zero(acc_u);
    staged_accumulate_any_native<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false>(gate.format, x, gate.w0, gate.w1, gate.meta,
                                            p.input_size, gate.row0 + origin, my, tl, simd_group * 32 + simd_lane, simd_lane, 0,
                                            p.input_size / GGUF_STAGED_STEP, 0, acc_g);
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
    staged_accumulate_any_native<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false>(up.format, x, up.w0, up.w1, up.meta,
                                            p.input_size, up.row0 + origin, my, tl, simd_group * 32 + simd_lane, simd_lane, 0,
                                            p.input_size / GGUF_STAGED_STEP, 0, acc_u);
#pragma unroll
    for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
      if (!acc_g.is_valid_element(i)) continue;
      const auto index = acc_g.get_multidimensional_index(i);
      const ulong o = out + ulong(index[1]) * p.output_size + origin + uint(index[0]);
      output[o] = bfloat(float(bfloat(float(acc_u[i]))) *
                         richengine_silu(float(bfloat(float(acc_g[i])))));
    }
  };
  moe_live_rows<Rows>(tile.rows, run);
}

template <ushort Rows>
inline void moe_gguf_fused_tile(device bfloat *input, device const MoeTileDescriptor *tiles, device const uint *tile_count,
                                device uchar *gw0, device uchar *gw1, device uchar *gmeta, device uchar *gsw0,
                                device uchar *gsw1, device uchar *gsmeta, device uchar *uw0, device uchar *uw1,
                                device uchar *umeta, device uchar *usw0, device uchar *usw1, device uchar *usmeta,
                                device bfloat *output, constant MoeGgufFusedParams &p, uint2 group, uint simd_lane,
                                uint simd_group, threadgroup half *stage, threadgroup half2 *tl) {
  moe_gguf_fused_tile_impl<Rows, false>(input, tiles, tile_count, gw0, gw1, gmeta, gsw0, gsw1, gsmeta,
                                        uw0, uw1, umeta, usw0, usw1, usmeta, output, p, group, simd_lane,
                                        simd_group, stage, tl, nullptr, nullptr);
}

template <ushort Rows>
[[max_total_threads_per_threadgroup(GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_fused(device bfloat *input [[buffer(0)]], device const MoeTileDescriptor *tiles [[buffer(1)]],
                                  device const uint *tile_count [[buffer(2)]], device uchar *gw0 [[buffer(3)]],
                                  device uchar *gw1 [[buffer(4)]], device uchar *gmeta [[buffer(5)]],
                                  device uchar *gsw0 [[buffer(6)]], device uchar *gsw1 [[buffer(7)]],
                                  device uchar *gsmeta [[buffer(8)]], device uchar *uw0 [[buffer(9)]],
                                  device uchar *uw1 [[buffer(10)]], device uchar *umeta [[buffer(11)]],
                                  device uchar *usw0 [[buffer(12)]], device uchar *usw1 [[buffer(13)]],
                                  device uchar *usmeta [[buffer(14)]], device bfloat *output [[buffer(15)]],
                                  constant MoeGgufFusedParams &p [[buffer(16)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint simd_lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_fused_tile<Rows>(input, tiles, tile_count, gw0, gw1, gmeta, gsw0, gsw1, gsmeta, uw0, uw1, umeta, usw0,
                            usw1, usmeta, output, p, group, simd_lane, simd_group, stage, tl);
}
using MoeExpertGgufFusedKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                      device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                      device uchar *, device uchar *, device uchar *, device uchar *, device uchar *,
                                      device uchar *, device uchar *, device bfloat *, constant MoeGgufFusedParams &,
                                      uint2, uint, uint);
template [[host_name("moe_expert_gguf_m8_gu")]] kernel MoeExpertGgufFusedKernel moe_expert_gguf_fused<8>;
template [[host_name("moe_expert_gguf_m32_gu")]] kernel MoeExpertGgufFusedKernel moe_expert_gguf_fused<32>;

// The indirect fused gate/up tile (ops::MoE's sparse GGUF gather): staged
// tiles still read the gathered dense rows, while column tiles resolve their
// one or two live rows through grouped_routes and read the step input in
// place. The column tile's scalar accumulation order is unchanged, so its
// live-row outputs keep the gathered tile's bits. The extra buffers trail
// the fused kernel's parameter payload at indices 17 and 18.
template <ushort Rows>
[[max_total_threads_per_threadgroup(GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_fused_indirect(device bfloat *input [[buffer(0)]],
                                           device const MoeTileDescriptor *tiles [[buffer(1)]],
                                           device const uint *tile_count [[buffer(2)]],
                                           device uchar *gw0 [[buffer(3)]], device uchar *gw1 [[buffer(4)]],
                                           device uchar *gmeta [[buffer(5)]], device uchar *gsw0 [[buffer(6)]],
                                           device uchar *gsw1 [[buffer(7)]], device uchar *gsmeta [[buffer(8)]],
                                           device uchar *uw0 [[buffer(9)]], device uchar *uw1 [[buffer(10)]],
                                           device uchar *umeta [[buffer(11)]], device uchar *usw0 [[buffer(12)]],
                                           device uchar *usw1 [[buffer(13)]], device uchar *usmeta [[buffer(14)]],
                                           device bfloat *output [[buffer(15)]],
                                           constant MoeGgufFusedParams &p [[buffer(16)]],
                                           device const bfloat *source [[buffer(17)]],
                                           device const uint *grouped_routes [[buffer(18)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint simd_lane [[thread_index_in_simdgroup]],
                                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_gguf_fused_tile_impl<Rows, true>(input, tiles, tile_count, gw0, gw1, gmeta, gsw0, gsw1, gsmeta,
                                       uw0, uw1, umeta, usw0, usw1, usmeta, output, p, group, simd_lane,
                                       simd_group, stage, tl, source, grouped_routes);
}
using MoeExpertGgufFusedIndirectKernel = void(device bfloat *, device const MoeTileDescriptor *, device const uint *,
                                              device uchar *, device uchar *, device uchar *, device uchar *,
                                              device uchar *, device uchar *, device uchar *, device uchar *,
                                              device uchar *, device uchar *, device uchar *, device uchar *,
                                              device bfloat *, constant MoeGgufFusedParams &,
                                              device const bfloat *, device const uint *, uint2, uint, uint);
template [[host_name("moe_expert_gguf_m8_gu_i")]] kernel MoeExpertGgufFusedIndirectKernel
    moe_expert_gguf_fused_indirect<8>;
template [[host_name("moe_expert_gguf_m32_gu_i")]] kernel MoeExpertGgufFusedIndirectKernel
    moe_expert_gguf_fused_indirect<32>;

// The pre-packed decode variant (ops::MoE's packed decode, Apple GPU family
// 10): the gather's slot-permuted fp16 plane and per-(row, group) exponent
// bytes (moe_gather_packed, kernels/shared/moe.metal) let an MXFP4 segment's
// tile read A straight from device memory — gguf_decode_mxfp4p_tile, no
// threadgroup stage, no barriers — while segments in other formats take the
// staged tile of moe_gguf_expert_tile on the bf16 rows the same gather
// still writes. The pass picks per segment, so a model mixing MXFP4
// experts with, say, a Q8_0 shared expert gets the packed path only where
// it applies. The same kernels serve the down pass, whose packed input a
// gguf_pack_half dispatch writes from the bf16 intermediates.
template <ushort Rows, GgufEpilogue Ep>
inline void moe_gguf_packed_tile(device bfloat *input, device half *packed, device uchar *exponents,
                                 device const MoeTileDescriptor *tiles, device const uint *tile_count,
                                 device uchar *w0, device uchar *w1, device uchar *meta, device uchar *sw0,
                                 device uchar *sw1, device uchar *smeta, device bfloat *output, device bfloat *aux,
                                 device float *partials, device atomic_uint *counters,
                                 constant MoeGgufExpertParams &p, uint2 group, uint simd_lane, uint simd_group,
                                 threadgroup half *stage, threadgroup half2 *tl, threadgroup uint *arrival) {
  const bool tmaj = p.tile_major != 0;
  const uint tile_row = tmaj ? group.x : group.y;
  const uint colb = tmaj ? group.y : group.x;
  const uint tile_index = tile_row / p.splits, split = tile_row % p.splits;
  if (tile_index >= *tile_count) return;
  const MoeTileDescriptor tile = tiles[tile_index];
  const MoeGgufSegment s = moe_gguf_segment(tile.expert, p, w0, w1, meta, sw0, sw1, smeta);
  device bfloat *x = input + ulong(tile_index) * Rows * p.input_size;
  device half *xp = packed + ulong(tile_index) * Rows * p.input_size;
  device uchar *xe = exponents + ulong(tile_index) * Rows * (p.input_size / 32);
  const ulong out = ulong(tile_index) * Rows * p.output_size;
  const uint origin = colb * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  const auto run = [&](auto rows) {
    constexpr ushort R = decltype(rows)::value;
#if defined(__HAVE_TENSOR_MULTIPLANE__) && defined(__HAVE_METAL_FP4_E2M1_FORMAT_TYPE__)
    // The MXFP4 segments the host packed for: the packed plane's rows are
    // the tile's grouped rows and its exponent bytes the same (row, group)
    // index, so the tile is the dense kernels' with per-tile offsets. The
    // K split reuses the dense store: partials stride out_stride per tile,
    // one counter per 64-column segment of it.
    if (s.format == GGUF_FMT_MXFP4) {
      gguf_decode_mxfp4p_tile<R, Ep>(xp, xe, s.w0, s.meta, output + out,
                                     (device coherent(device) float *)(partials + ulong(tile_index) * p.splits * Rows * p.output_size),
                                     counters + tile_index * (p.output_size / GGUF_TILE_COLUMNS) + colb,
                                     aux + out, p.input_size,
                                     p.splits, p.output_size, s.row0 + origin, origin, split, simd_lane, simd_group, arrival);
      return;
    }
#endif
    // A segment the packed tile does not serve runs its whole K on one
    // partition; the rest exit early.
    if (split) return;
    auto acc = staged_accumulator<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP>(x, p.input_size, my);
    gguf_zero(acc);
    staged_accumulate_any_native<R, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, true>(s.format, x, s.w0, s.w1, s.meta, p.input_size,
                                            s.row0 + origin, my, tl, simd_group * 32 + simd_lane, simd_lane, 0,
                                            p.input_size / GGUF_STAGED_STEP, 0, acc);
    gguf_elements(acc, [&](uint row, uint column, float v) {
      const ulong o = out + ulong(row) * p.output_size + origin + column;
      output[o] = gguf_epilogue<Ep>(v, aux, o);
    });
  };
  moe_live_rows<Rows>(tile.rows, run);
}

template <ushort Rows, GgufEpilogue Ep>
[[max_total_threads_per_threadgroup(GGUF_STAGED_THREADS)]]
kernel void moe_expert_gguf_packed(device bfloat *input [[buffer(0)]], device half *packed [[buffer(1)]],
                                   device uchar *exponents [[buffer(2)]],
                                   device const MoeTileDescriptor *tiles [[buffer(3)]],
                                   device const uint *tile_count [[buffer(4)]], device uchar *w0 [[buffer(5)]],
                                   device uchar *w1 [[buffer(6)]], device uchar *meta [[buffer(7)]],
                                   device uchar *sw0 [[buffer(8)]], device uchar *sw1 [[buffer(9)]],
                                   device uchar *smeta [[buffer(10)]], device bfloat *output [[buffer(11)]],
                                   device bfloat *aux [[buffer(12)]],
                                   device float *partials [[buffer(13)]],
                                   device atomic_uint *counters [[buffer(14)]],
                                   constant MoeGgufExpertParams &p [[buffer(15)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  threadgroup uint arrival;
  moe_gguf_packed_tile<Rows, Ep>(input, packed, exponents, tiles, tile_count, w0, w1, meta, sw0, sw1, smeta,
                                 output, aux, partials, counters, p, group, simd_lane, simd_group, stage, tl,
                                 &arrival);
}
using MoeExpertGgufPackedKernel = void(device bfloat *, device half *, device uchar *,
                                       device const MoeTileDescriptor *, device const uint *, device uchar *,
                                       device uchar *, device uchar *, device uchar *, device uchar *,
                                       device uchar *, device bfloat *, device bfloat *,
                                       device float *, device atomic_uint *,
                                       constant MoeGgufExpertParams &, uint2, uint, uint);
template [[host_name("moe_expert_gguf_m8_a_p")]] kernel MoeExpertGgufPackedKernel moe_expert_gguf_packed<8, EpNone>;
template [[host_name("moe_expert_gguf_m8_g_p")]] kernel MoeExpertGgufPackedKernel moe_expert_gguf_packed<8, EpUpWithGate>;
// The prefill chunks' 32-row tiles on the same packed path.
template [[host_name("moe_expert_gguf_m32_a_p")]] kernel MoeExpertGgufPackedKernel moe_expert_gguf_packed<32, EpNone>;
template [[host_name("moe_expert_gguf_m32_g_p")]] kernel MoeExpertGgufPackedKernel moe_expert_gguf_packed<32, EpUpWithGate>;

// The dense shared-expert passes of an ungated unit-weight block
// (ops::MoE's sharedExpertUnitWeight; the affine moe_shared_*_q4's GGUF
// analog, run unconditionally since the shared width may differ from the
// routed experts'). No tile descriptors are involved: the grouping's
// shared == 2 aims each row's shared route at the grouped row
// *tile_count * tile_rows + row — the up pass reads the step's input rows
// verbatim (input_region 0) and parks relu(up)^2 at that row of the
// intermediate's private region (past tile_count * tile_rows * input_region
// elements of routed intermediates), the down pass reads them back the same
// way and writes the expertOutput rows the combine's shared routes read.
// Grid (output_size / 64, ceil(rows / tile_rows)); a ragged last row block
// takes the column tile, which reads the live rows alone.
template <ushort Rows, bool Relaxed = false>
inline void moe_shared_gguf_tile(device bfloat *input, device bfloat *padded,
                                 device const uint *tile_count,
                                 device uchar *w0, device uchar *w1, device uchar *meta,
                                 device bfloat *output, constant MoeGgufSharedParams &p, uint2 group,
                                 uint simd_lane, uint simd_group, threadgroup half *stage,
                                 threadgroup half2 *tl) {
  const uint row_base = group.y * Rows;
  if (row_base >= p.rows) return;
  const uint live = min(uint(Rows), p.rows - row_base);
  const ulong tiles = ulong(*tile_count) * p.tile_rows;
  device bfloat *x = input + (p.input_region ? tiles * p.input_region : 0ul) +
                     ulong(row_base) * p.input_size;
  if (p.force_staged && live != Rows)
    x = padded;
  const ulong out = tiles * p.output_region + ulong(row_base) * p.output_size;
  const uint origin = group.x * GGUF_TILE_COLUMNS + simd_group * GGUF_STAGED_COLUMNS;
  const auto store = [&](uint row, uint column, float v) {
    output[out + ulong(row) * p.output_size + column] =
        bfloat(p.relu2 ? richengine_relu2(float(bfloat(v))) : v);
  };
  if (!p.force_staged && live != Rows) {
    float sums[Rows];
    column_dot_any<Rows>(p.format, x, live, p.input_size, w0, w1, meta, origin + simd_lane,
                         0, p.input_size / 32, tl, simd_group * 32 + simd_lane, GGUF_STAGED_THREADS,
                         sums);
    for (uint row = 0; row < live; ++row) store(row, origin + simd_lane, sums[row]);
    return;
  }
  threadgroup half *my = stage + simd_group * kStagedSimdgroupStage;
  auto acc = staged_accumulator<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, Relaxed>(x, p.input_size, my);
  gguf_zero(acc);
  staged_accumulate_any_native<Rows, GGUF_STAGED_COLUMNS, GGUF_STAGED_STEP, false, Relaxed>(
      p.format, x, w0, w1, meta, p.input_size, origin, my, tl,
      simd_group * 32 + simd_lane, simd_lane, 0, p.input_size / GGUF_STAGED_STEP, 0, acc);
  gguf_elements(acc, [&](uint row, uint column, float v) { store(row, origin + column, v); });
}

template <ushort Rows, bool Relaxed = false>
[[max_total_threads_per_threadgroup(GGUF_STAGED_THREADS)]]
kernel void moe_shared_gguf(device bfloat *input [[buffer(0)]],
                            device bfloat *padded [[buffer(1)]],
                            device const uint *tile_count [[buffer(2)]],
                            device uchar *w0 [[buffer(3)]], device uchar *w1 [[buffer(4)]],
                            device uchar *meta [[buffer(5)]], device bfloat *output [[buffer(6)]],
                            constant MoeGgufSharedParams &p [[buffer(7)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[kStagedStages]; threadgroup half2 tl[kQuantPairTableEntries];
  moe_shared_gguf_tile<Rows, Relaxed>(input, padded, tile_count, w0, w1, meta, output, p, group, simd_lane,
                                      simd_group, stage, tl);
}
using MoeSharedGgufKernel = void(device bfloat *, device bfloat *, device const uint *, device uchar *, device uchar *,
                                 device uchar *, device bfloat *, constant MoeGgufSharedParams &,
                                 uint2, uint, uint);
template [[host_name("moe_shared_gguf_m8")]] kernel MoeSharedGgufKernel moe_shared_gguf<8>;
template [[host_name("moe_shared_gguf_m32")]] kernel MoeSharedGgufKernel moe_shared_gguf<32>;
template [[host_name("moe_shared_gguf_m32_relaxed")]] kernel MoeSharedGgufKernel moe_shared_gguf<32, true>;
