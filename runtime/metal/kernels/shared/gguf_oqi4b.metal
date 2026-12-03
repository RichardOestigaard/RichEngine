// Direct packed-int4 oQ-i4 GEMMs for RICHENGINE_OQ_I4B.
// Weights enter matmul2d as signed int4 without a dequantized fp16 stage:
// plane0 is [K][padded N] nibbles (adjacent output columns in each byte) and
// meta is one bf16 scale and bias pair per (64-input group, output row),
// whose fp32 affine correction the register epilogue forms. Activations stay
// bf16 rows; a tiny kernel first forms their per-group fp32 sums.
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
constant constexpr ushort I4B_COLUMNS_N64 = 64;
constant constexpr ushort I4B_COLUMNS_N128 = 128;
constant constexpr ushort I4B_KSTEP = 64;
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
#define I4B_TENSORS(Rows, Columns)                                                                                  \
  auto a = tensor(input, dextents<int, 2>{int(input_size), Rows}, array<int, 2>{1, int(input_size)});                \
  tensor<device metal::int4b_format, dextents<int, 2>, tensor_inline> b(                                            \
      w0, dextents<int, 2>{int(weight_rows), int(input_size)}, array<int, 2>{1, int(weight_rows)});                  \
  constexpr auto descriptor = matmul2d_descriptor(                                                                 \
      Rows, Columns, I4B_KSTEP, false, false, false,                                                               \
      matmul2d_descriptor::mode::multiply);                                                             \
  matmul2d<descriptor, execution_simdgroups<I4B_SIMDGROUPS>> operation;                                             \
  auto a0 = a.template slice<I4B_KSTEP, Rows>(0, 0);                                                                \
  auto b0 = b.template slice<Columns, I4B_KSTEP>(0, 0);                                                             \
  auto part = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();            \
  auto acc = operation.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>()

#define I4B_ACCUMULATE(Rows, Columns)                                                                               \
  for (uint g = g0; g < g1; ++g) {                                                                                  \
    auto as = a.template slice<I4B_KSTEP, Rows>(int(g * I4B_KSTEP), 0);                                             \
    auto bs = b.template slice<Columns, I4B_KSTEP>(int(n0), int(g * I4B_KSTEP));                                    \
    operation.run(as, bs, part);                                                                                    \
    _Pragma("unroll")                                                                                               \
    for (ushort i = 0; i < part.get_capacity(); ++i) {                                                              \
      if (!part.is_valid_element(i)) continue;                                                                      \
      const auto xy = part.get_multidimensional_index(i);                                                           \
      const ulong coefficient = 2 * (ulong(g) * weight_rows + n0 + uint(xy[0]));                                    \
      const float scale = float(coefficients[coefficient]);                                                         \
      const float correction = float(coefficients[coefficient + 1]) + 8.0f * scale;                                 \
      const float xsum = xsums[ulong(g) * sum_rows + uint(xy[1])];                                                \
      acc[i] += part[i] * scale + correction * xsum;                                                                \
    }                                                                                                               \
  }

// fp32 sums of every 64-input activation group. Output is [group][storage row],
// the same leading-index order as the weight coefficients. Padding rows write
// zero so padded tensor rows contribute no correction.
[[max_total_threads_per_threadgroup(128)]]
kernel void gguf_oqi4_sums(device bfloat *input [[buffer(0)]], device float *sums [[buffer(1)]],
                           constant GgufOqi4SumParams &p [[buffer(2)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]]) {
  const uint index = group * 128 + thread_index;
  const uint groups = p.input_size / 64;
  const uint total = groups * p.storage_rows;
  if (index >= total) return;
  const uint row = index / groups, g = index % groups;
  float sum = 0.0f;
  if (row < p.rows) {
    device const bfloat *x = input + ulong(row) * p.input_size + g * 64;
    for (uint e = 0; e < 64; ++e) sum += float(x[e]);
  }
  sums[ulong(g) * p.storage_rows + row] = sum;
}

// One tensor's decode tile: the staged path's grid, split-K partials and
// epilogues, but no weight staging or activation permutation. Each 32-input
// group multiplies in the integer lane and scales once in fp32 registers.
template <ushort Rows, ushort Columns, GgufEpilogue Ep, class Out>
inline void gguf_decode_oqi4b_tile(device bfloat *input, device uchar *w0, device uchar *meta,
                                 device float *xsums, device Out *output, device coherent(device) float *partials,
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
    xsums += row_offset;
    counters += chunk * (p.out_stride / GGUF_TILE_COLUMNS);
  }
  const uint n0 = group.x * Columns;
  const uint input_size = p.input_size, weight_rows = p.weight_rows, sum_rows = p.sum_rows;
  I4B_TENSORS(Rows, Columns);
  i4b_zero(acc);
  device const bfloat *coefficients = (device const bfloat *)meta;
  const uint groups = p.input_size / I4B_KSTEP, per = groups / p.splits;
  const uint g0 = split * per, g1 = (split + 1) * per;
  I4B_ACCUMULATE(Rows, Columns);
  const uint column0 = p.out_offset + n0;
  i4b_store_sums<Rows>(acc, p.splits, split, partials,
                       counters + p.out_offset / GGUF_TILE_COLUMNS + group.x,
                       p.out_stride, column0, thread_index, arrival,
                       [&](uint row, uint column, float v) {
                         const ulong o = ulong(row) * p.out_stride + column0 + column;
                         output[o] = gguf_epilogue<Ep, Out>(v, aux, o);
                       });
}

template <ushort Rows, ushort Columns, GgufEpilogue Ep, class Out>
[[max_total_threads_per_threadgroup(I4B_THREADS)]]
kernel void gguf_decode_oqi4b(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                            device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                            device Out *output [[buffer(4)]],
                            device coherent(device) float *partials [[buffer(5)]],
                            device atomic_uint *counters [[buffer(6)]], device bfloat *aux [[buffer(7)]],
                            device float *xsums [[buffer(8)]],
                            constant GgufI4bDecodeParams &p [[buffer(9)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint2 grid [[threadgroups_per_grid]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
  static_cast<void>(w1);
  threadgroup uint arrival;
  gguf_decode_oqi4b_tile<Rows, Columns, Ep, Out>(input, w0, meta, xsums, output, partials, counters, aux, p, group,
                                                grid, simd_group * 32 + simd_lane, &arrival);
}

using GgufI4bDecodeKernel = void(device bfloat *, device uchar *, device uchar *, device uchar *,
                                 device bfloat *, device coherent(device) float *, device atomic_uint *,
                                 device bfloat *, device float *, constant GgufI4bDecodeParams &, uint2, uint2, uint, uint);
using GgufI4bDecodeKernelF32 = void(device bfloat *, device uchar *, device uchar *, device uchar *,
                                    device float *, device coherent(device) float *, device atomic_uint *,
                                    device bfloat *, device float *, constant GgufI4bDecodeParams &, uint2, uint2, uint, uint);
#define GGUF_I4B_DECODE_WIDTH(R, C, token, ep, Ep) \
  template [[host_name("gguf_decode_" #token "_m" #R "_" #ep)]] kernel GgufI4bDecodeKernel \
      gguf_decode_oqi4b<R, C, Ep, bfloat>;
#define GGUF_I4B_DECODE_F32_WIDTH(R, C, token) \
  template [[host_name("gguf_decode_" #token "_m" #R "_a_f32")]] kernel GgufI4bDecodeKernelF32 \
      gguf_decode_oqi4b<R, C, EpNone, float>;
#define GGUF_I4B_DECODE(R, ep, Ep) \
  GGUF_I4B_DECODE_WIDTH(R, I4B_COLUMNS_N64, oqi4, ep, Ep) \
  GGUF_I4B_DECODE_WIDTH(R, I4B_COLUMNS_N128, oqi4n128, ep, Ep)
#define GGUF_I4B_DECODE_F32(R) \
  GGUF_I4B_DECODE_F32_WIDTH(R, I4B_COLUMNS_N64, oqi4) \
  GGUF_I4B_DECODE_F32_WIDTH(R, I4B_COLUMNS_N128, oqi4n128)
#define GGUF_I4B_DECODE_ROWS(ep, Ep) \
  GGUF_I4B_DECODE(8, ep, Ep) GGUF_I4B_DECODE(16, ep, Ep) GGUF_I4B_DECODE(32, ep, Ep) \
  GGUF_I4B_DECODE(64, ep, Ep)
GGUF_I4B_DECODE_ROWS(a, EpNone)
GGUF_I4B_DECODE_F32(8) GGUF_I4B_DECODE_F32(16) GGUF_I4B_DECODE_F32(32) GGUF_I4B_DECODE_F32(64)
GGUF_I4B_DECODE_ROWS(r, EpResidual)
GGUF_I4B_DECODE_ROWS(g, EpUpWithGate)
GGUF_I4B_DECODE_ROWS(q, EpReluSquared)
#undef GGUF_I4B_DECODE_ROWS
#undef GGUF_I4B_DECODE_F32_WIDTH
#undef GGUF_I4B_DECODE_F32
#undef GGUF_I4B_DECODE_WIDTH
#undef GGUF_I4B_DECODE


// Fused greedy-head variant: the same exact affine K64 accumulation, then
// one per-(row, 64-column tile) winner in the layout reduced by
// decode_head_argmax_reduce_tiles_gguf. It never materializes logits.
template <ushort Rows>
[[max_total_threads_per_threadgroup(I4B_THREADS)]]
kernel void gguf_decode_oqi4b_amax(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                                   device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                                   device float *argmax_values [[buffer(4)]], device uint *argmax_indices [[buffer(5)]],
                                   device coherent(device) float *partials [[buffer(6)]],
                                   device atomic_uint *counters [[buffer(7)]],
                                   device float *xsums [[buffer(8)]],
                                   constant GgufOqi4HeadParams &op [[buffer(9)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint simd_lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  static_cast<void>(w1);
  threadgroup uint arrival;
  threadgroup float amax_v[I4B_SIMDGROUPS * Rows];
  threadgroup uint amax_i[I4B_SIMDGROUPS * Rows];
  const uint n0 = group.x * I4B_COLUMNS_N64;
  const uint input_size = op.head.decode.input_size, weight_rows = op.weight_rows, sum_rows = op.sum_rows;
  I4B_TENSORS(Rows, I4B_COLUMNS_N64);
  i4b_zero(acc);
  device const bfloat *coefficients = (device const bfloat *)meta;
  const uint groups = input_size / I4B_KSTEP, per = groups / op.head.decode.splits;
  const uint g0 = group.y * per, g1 = (group.y + 1) * per;
  I4B_ACCUMULATE(Rows, I4B_COLUMNS_N64);

  float best[Rows];
  uint besti[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    best[r] = -INFINITY;
    besti[r] = 0xffffffffu;
  }
  const uint column0 = op.head.decode.out_offset + n0;
  const uint tiles = op.head.decode.out_stride / GGUF_TILE_COLUMNS;
  const uint ptile = op.head.decode.out_offset / GGUF_TILE_COLUMNS + group.x;
  static_assert(Rows <= 64);
  ulong row_pass = 0, row_masked = 0;
#pragma unroll
  for (ushort row = 0; row < Rows; ++row) {
    const uint lane_index = row / op.head.head.rows;
    if (row % op.head.head.rows < op.head.head.live_rows[lane_index])
      row_pass |= 1ull << row;
    if (op.head.head.exclude_stop_mask & (1u << lane_index))
      row_masked |= 1ull << row;
  }
  i4b_store_sums<Rows>(
      acc, op.head.decode.splits, group.y, partials,
      counters + op.head.decode.out_offset / GGUF_TILE_COLUMNS + group.x,
      op.head.decode.out_stride, column0, simd_group * 32 + simd_lane, &arrival,
      [&](uint row, uint column, float v) {
        const uint token = column0 + column;
        if (token >= op.head.head.output_size) return;
        if (!((row_pass >> row) & 1)) return;
        if (((row_masked >> row) & 1) &&
            (token == op.head.head.stop_token_0 || token == op.head.head.stop_token_1))
          return;
        if (v > best[row] || (v == best[row] && token < besti[row])) {
          best[row] = v;
          besti[row] = token;
        }
      });
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    float v = best[r];
    uint ix = besti[r];
#pragma unroll
    for (ushort step = 16; step; step >>= 1) {
      const float ov = simd_shuffle_xor(v, step);
      const uint oi = simd_shuffle_xor(ix, step);
      if (ov > v || (ov == v && oi < ix)) {
        v = ov;
        ix = oi;
      }
    }
    if (simd_lane == 0) {
      amax_v[simd_group * Rows + r] = v;
      amax_i[simd_group * Rows + r] = ix;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (tid < Rows) {
    float v = -INFINITY;
    uint ix = 0xffffffffu;
    for (uint t = 0; t < I4B_SIMDGROUPS; ++t) {
      const float cv = amax_v[t * Rows + tid];
      const uint ci = amax_i[t * Rows + tid];
      if (cv > v || (cv == v && ci < ix)) {
        v = cv;
        ix = ci;
      }
    }
    argmax_values[tid * tiles + ptile] = v;
    argmax_indices[tid * tiles + ptile] = ix;
  }
}
using GgufOqi4ArgmaxKernel =
    void(device bfloat *, device uchar *, device uchar *, device uchar *, device float *, device uint *,
         device coherent(device) float *, device atomic_uint *, device float *, constant GgufOqi4HeadParams &,
         uint2, uint, uint, uint);
#define GGUF_OQI4_AMAX(R) \
  template [[host_name("gguf_decode_oqi4_m" #R "_amax")]] kernel GgufOqi4ArgmaxKernel gguf_decode_oqi4b_amax<R>;
GGUF_OQI4_AMAX(8) GGUF_OQI4_AMAX(16) GGUF_OQI4_AMAX(32)
#undef GGUF_OQI4_AMAX

// Long prefill chunks: one threadgroup per 16-row by 64-column output tile.
// Padding rows of the final row tile compute but do not store, matching the
// staged prefill tile's unwritten padding rows.
template <ushort Columns, GgufEpilogue Ep>
[[max_total_threads_per_threadgroup(I4B_THREADS)]]
kernel void gguf_prefill_oqi4b(device bfloat *input [[buffer(0)]], device uchar *w0 [[buffer(1)]],
                             device uchar *w1 [[buffer(2)]], device uchar *meta [[buffer(3)]],
                             device bfloat *output [[buffer(4)]], device bfloat *aux [[buffer(5)]],
                             device float *xsums [[buffer(6)]], constant GgufI4bPrefillParams &p [[buffer(7)]],
                             uint2 group [[threadgroup_position_in_grid]]) {
  static_cast<void>(w1);
  constexpr ushort Rows = I4B_ROWS_PREFILL;
  const uint row0 = group.x * Rows, n0 = group.y * Columns;
  if (row0 >= p.rows) return;
  input += ulong(row0) * p.input_size;
  xsums += row0;
  const uint input_size = p.input_size, weight_rows = p.weight_rows, sum_rows = p.sum_rows;
  I4B_TENSORS(Rows, Columns);
  i4b_zero(acc);
  device const bfloat *coefficients = (device const bfloat *)meta;
  const uint g0 = 0, g1 = p.input_size / I4B_KSTEP;
  I4B_ACCUMULATE(Rows, Columns);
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
                                  device bfloat *, device bfloat *, device float *, constant GgufI4bPrefillParams &, uint2);
#define GGUF_I4B_PREFILL_WIDTH(C, token, ep, Ep) \
  template [[host_name("gguf_prefill_" #token "_" #ep)]] kernel GgufI4bPrefillKernel gguf_prefill_oqi4b<C, Ep>;
#define GGUF_I4B_PREFILL(ep, Ep) \
  GGUF_I4B_PREFILL_WIDTH(I4B_COLUMNS_N64, oqi4, ep, Ep) \
  GGUF_I4B_PREFILL_WIDTH(I4B_COLUMNS_N128, oqi4n128, ep, Ep)
GGUF_I4B_PREFILL(a, EpNone)
GGUF_I4B_PREFILL(r, EpResidual)
GGUF_I4B_PREFILL(g, EpUpWithGate)
GGUF_I4B_PREFILL(q, EpReluSquared)
#undef GGUF_I4B_PREFILL
#undef GGUF_I4B_PREFILL_WIDTH

#undef I4B_ACCUMULATE
#undef I4B_TENSORS

#endif
