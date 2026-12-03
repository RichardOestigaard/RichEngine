// Direct packed-int4 Q4_0 GEMMs for RICHENGINE_DECODE_I4B.
// Weights enter matmul2d as signed int4 without a dequantized fp16 stage:
// plane0 is [K][padded N] nibbles (adjacent output columns in each byte) and
// meta is one fp16 scale per (32-input group, output row), applied in the
// register epilogue of that group. Activations stay bf16 rows.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_tile.h"
#include "metal/kernels/common/split_reduce.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

#if defined(__HAVE_INT4B_FORMAT_TYPE__)

constant constexpr ushort I4B_ROWS_PREFILL = 16;
constant constexpr ushort I4B_COLUMNS = 64;
constant constexpr ushort I4B_KSTEP = 32;
constant constexpr ushort I4B_SIMDGROUPS = 4;
constant constexpr uint I4B_THREADS = I4B_SIMDGROUPS * 32;

template <class Acc> inline void i4b_zero(thread Acc &acc) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;
}
template <class Acc, class Fn> inline void i4b_elements(thread Acc &acc, Fn fn) {
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto index = acc.get_multidimensional_index(i);
    fn(uint(index[1]), uint(index[0]), float(acc[i]));
  }
}
// The staged tiles' split-K publication/reduction, repeated here so this
// translation unit does not include the fp16 staging machinery.
template <ushort Rows, class Acc, class Store>
inline void i4b_store_sums(thread Acc &acc, uint splits, uint split,
                           device coherent(device) float *partials,
                           device atomic_uint *counter, uint stride, uint column0,
                           uint thread_index, threadgroup uint *arrival, Store store) {
  if (splits == 1) { i4b_elements(acc, store); return; }
  const auto at = [&](uint s, uint row, uint column) {
    return (ulong(s) * Rows + row) * stride + column0 + column;
  };
  i4b_elements(acc, [&](uint row, uint column, float v) { partials[at(split, row, column)] = v; });
  if (!split_arrive_last(counter, splits, thread_index, arrival)) return;
  i4b_elements(acc, [&](uint row, uint column, float v) {
    store(row, column, split_sum(v, split, splits, [&](uint s) { return partials[at(s, row, column)]; }));
  });
  split_release(counter, thread_index);
}

// Declares A, B, the operation and the partial/final accumulators of one
// direct tile. B is K-major: logical [K,N], N contiguous, transpose_right
// false; each byte's low nibble is the even output column.
#define I4B_TENSORS(Rows)                                                                                          \
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});                \
  tensor<device metal::int4b_format, dextents<int, 2>, tensor_inline> b(                                            \
      w0, dextents<int, 2>{int(weight_rows), int(input_size)}, array<int, 2>{1, int(weight_rows)});                  \
  constexpr auto descriptor = matmul2d_descriptor(                                                                 \
      Rows, I4B_COLUMNS, I4B_KSTEP, false, false, false,                                                           \
      matmul2d_descriptor::mode::multiply_accumulate);                                                             \
  matmul2d<descriptor, execution_simdgroups<I4B_SIMDGROUPS>> operation;                                             \
  auto a0 = a.template slice<I4B_KSTEP, Rows>(0, 0);                                                                \
  auto b0 = b.template slice<I4B_COLUMNS, I4B_KSTEP>(0, 0);                                                         \
  auto part = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();            \
  auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>()

#define I4B_ACCUMULATE(Rows)                                                                                       \
  for (uint g = g0; g < g1; ++g) {                                                                                  \
    _Pragma("unroll")                                                                                               \
    for (ushort i = 0; i < part.get_capacity(); ++i) part[i] = 0.0f;                                                \
    auto as = a.template slice<I4B_KSTEP, Rows>(int(g * I4B_KSTEP), 0);                                             \
    auto bs = b.template slice<I4B_COLUMNS, I4B_KSTEP>(int(n0), int(g * I4B_KSTEP));                                \
    operation.run(as, bs, part);                                                                                    \
    _Pragma("unroll")                                                                                               \
    for (ushort i = 0; i < part.get_capacity(); ++i) {                                                              \
      if (!part.is_valid_element(i)) continue;                                                                      \
      const auto xy = part.get_multidimensional_index(i);                                                           \
      const float scale = float(scales[ulong(g) * weight_rows + n0 + uint(xy[0])]);                                 \
      acc[i] += part[i] * scale;                                                                                    \
    }                                                                                                               \
  }

// One tensor's decode tile: the staged path's grid, split-K partials and
// epilogues, but no weight staging or activation permutation. Each 32-input
// group multiplies in the integer lane and scales once in fp32 registers.
template <ushort Rows, GgufEpilogue Ep, class Out>
inline void gguf_decode_i4b_tile(device bfloat *input, device uchar *w0, device uchar *meta,
                                 device Out *output, device coherent(device) float *partials,
                                 device atomic_uint *counters, device bfloat *aux,
                                 constant GgufI4bDecodeParams &p, uint2 group, uint2 grid,
                                 uint thread_index, threadgroup uint *arrival) {
  uint split = group.y;
  if constexpr (Rows == 64) {
    const uint chunks = grid.y / p.splits;
    split = group.y / chunks;
    const uint chunk = group.y % chunks;
    const ulong row_offset = ulong(chunk) * Rows;
    input += row_offset * p.input_size;
    output += row_offset * p.out_stride;
    aux += row_offset * p.out_stride;
    partials += row_offset * p.splits * p.out_stride;
    counters += chunk * (p.out_stride / GGUF_TILE_COLUMNS);
  }
  const uint n0 = group.x * I4B_COLUMNS;
  const uint input_size = p.input_size, weight_rows = p.weight_rows;
  I4B_TENSORS(Rows);
  i4b_zero(acc);
  device const half *scales = (device const half *)meta;
  const uint groups = p.input_size / I4B_KSTEP, per = groups / p.splits;
  const uint g0 = split * per, g1 = (split + 1) * per;
  I4B_ACCUMULATE(Rows);
  const uint column0 = p.out_offset + n0;
  i4b_store_sums<Rows>(acc, p.splits, split, partials,
                       counters + p.out_offset / GGUF_TILE_COLUMNS + group.x,
                       p.out_stride, column0, thread_index, arrival,
                       [&](uint row, uint column, float v) {
                         const ulong o = ulong(row) * p.out_stride + column0 + column;
                         output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
                       });
}

template <ushort Rows, GgufEpilogue Ep, class Out>
[[max_total_threads_per_threadgroup(I4B_THREADS)]]
kernel void gguf_decode_i4b(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                            device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                            device Out *output [[buffer(4)]],
                            device coherent(device) float *partials [[buffer(5)]],
                            device atomic_uint *counters [[buffer(6)]], device bfloat *aux [[buffer(7)]],
                            constant GgufI4bDecodeParams &p [[buffer(8)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  static_cast<void>(w1);
  threadgroup uint arrival;
  gguf_decode_i4b_tile<Rows, Ep, Out>(input, w0, meta, output, partials, counters, aux, p, group, grid,
                                      simd_group * 32 + simd_lane, &arrival);
}

using GgufI4bDecodeKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *,
                                 device bfloat *, device coherent(device) float *, device atomic_uint *,
                                 device bfloat *, constant GgufI4bDecodeParams &, uint2, uint2, uint, uint);
using GgufI4bDecodeKernelF32 = void(device bfloat *, device uchar *, device uchar *, device uchar *,
                                    device float *, device coherent(device) float *, device atomic_uint *,
                                    device bfloat *, constant GgufI4bDecodeParams &, uint2, uint2, uint, uint);
#define GGUF_I4B_DECODE(R, ep, Ep) \
  template [[host_name("gguf_decode_q40i4_m" #R "_" #ep)]] kernel GgufI4bDecodeKernel \
      gguf_decode_i4b<R, Ep, bfloat>;
#define GGUF_I4B_DECODE_F32(R) \
  template [[host_name("gguf_decode_q40i4_m" #R "_a_f32")]] kernel GgufI4bDecodeKernelF32 \
      gguf_decode_i4b<R, EpNone, float>;
#define GGUF_I4B_DECODE_ROWS(ep, Ep) \
  GGUF_I4B_DECODE(8, ep, Ep) GGUF_I4B_DECODE(16, ep, Ep) GGUF_I4B_DECODE(32, ep, Ep) \
  GGUF_I4B_DECODE(64, ep, Ep)
GGUF_I4B_DECODE_ROWS(a, EpNone)
GGUF_I4B_DECODE_F32(8) GGUF_I4B_DECODE_F32(16) GGUF_I4B_DECODE_F32(32) GGUF_I4B_DECODE_F32(64)
GGUF_I4B_DECODE_ROWS(r, EpResidual)
GGUF_I4B_DECODE_ROWS(g, EpUpWithGate)
GGUF_I4B_DECODE_ROWS(q, EpReluSquared)
#undef GGUF_I4B_DECODE_ROWS
#undef GGUF_I4B_DECODE_F32
#undef GGUF_I4B_DECODE

// Long prefill chunks: one threadgroup per 16-row by 64-column output tile.
// Padding rows of the final row tile compute but do not store, matching the
// staged prefill tile's unwritten padding rows.
template <GgufEpilogue Ep>
[[max_total_threads_per_threadgroup(I4B_THREADS)]]
kernel void gguf_prefill_i4b(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                             device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                             device bfloat *output [[buffer(4)]], device bfloat *aux [[buffer(5)]],
                             constant GgufI4bPrefillParams &p [[buffer(6)]],
                             uint2 group [[threadgroup_position_in_grid]]) {
  static_cast<void>(w1);
  constexpr ushort Rows = I4B_ROWS_PREFILL;
  const uint row0 = group.x * Rows, n0 = group.y * I4B_COLUMNS;
  if (row0 >= p.rows) return;
  input += ulong(row0) * p.input_size;
  const uint input_size = p.input_size, weight_rows = p.weight_rows;
  I4B_TENSORS(Rows);
  i4b_zero(acc);
  device const half *scales = (device const half *)meta;
  const uint g0 = 0, g1 = p.input_size / I4B_KSTEP;
  I4B_ACCUMULATE(Rows);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto xy = acc.get_multidimensional_index(i);
    const uint row = row0 + uint(xy[1]);
    if (row >= p.rows) continue;
    const ulong o = ulong(row) * p.out_stride + p.out_offset + n0 + uint(xy[0]);
    output[o] = gguf_epilogue<Ep>(acc[i], aux, o);
  }
}
using GgufI4bPrefillKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *,
                                  device bfloat *, device bfloat *, constant GgufI4bPrefillParams &, uint2);
#define GGUF_I4B_PREFILL(ep, Ep) \
  template [[host_name("gguf_prefill_q40i4_" #ep)]] kernel GgufI4bPrefillKernel gguf_prefill_i4b<Ep>;
GGUF_I4B_PREFILL(a, EpNone)
GGUF_I4B_PREFILL(r, EpResidual)
GGUF_I4B_PREFILL(g, EpUpWithGate)
GGUF_I4B_PREFILL(q, EpReluSquared)
#undef GGUF_I4B_PREFILL

#undef I4B_ACCUMULATE
#undef I4B_TENSORS

#endif
