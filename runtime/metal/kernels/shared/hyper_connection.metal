#include "metal/abi/HyperConnection.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// Hyper-connections (metal/abi/HyperConnection.h). The residual streams are
// fp32 [rows][streams][hidden]; the projections between these kernels read
// and write bf16 rows.

// The per-row kernels over a row's hyper-connected streams: a threadgroup of
// kRowThreads threads per row, of rows of up to kStreams streams.
constant constexpr uint kRowThreads = RICHENGINE_HYPER_CONNECTION_ROW_THREADS;
constant constexpr uint kSimdgroups = kRowThreads / 32;
constant constexpr uint kStreams = RICHENGINE_HYPER_CONNECTION_MAXIMUM_STREAMS;

// The sums of `values` (one per stream) over the threadgroup, in every
// thread.
inline void reduce_streams(thread float (&values)[kStreams], uint streams,
                           threadgroup float *scratch, uint lane, uint sg) {
  for (uint s = 0; s < streams; ++s) {
    const float sum = simd_sum(values[s]);
    if (lane == 0)
      scratch[sg * kStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  for (uint s = 0; s < streams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g)
      total += scratch[g * kStreams + s];
    values[s] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
}

// Writes the lane's two values of span `span` of absolute row `row` into the
// row's eight-row tile of the Table16 table the register-tile projection
// reading the rows takes (gguf_sg::Table16::write_row, as
// decode_linear_gguf_prepare writes it).
inline void hyper_table16_write(device bfloat *table, device float *sums,
                                uint width, uint span, uint row, uint lane,
                                bfloat a, bfloat b) {
  gguf_sg::Table16::write_row(table, sums, width, span, row, lane, a, b);
}

// The first mix step of a row: each stream's RMS norm times the mix's norm
// weights (the GGUF stores 1 + w) into bf16 rows of streams * hidden, and,
// when it injects, the injection weights 2 sigmoid(inject(normalized) /
// streams) of the block's output into each stream. Its kernels are compiled
// for the Qwen4Exp shape, kStreams streams of kNormHidden values. Each takes
// every load of a pass before the pass's arithmetic: at decode's few rows, a
// threadgroup per row that waits on each load in turn runs latency-bound.
// The two sum alike, so a row's output and weights are bit for bit the same
// whichever of them runs it. They write no table: a register-tile down
// projection prepares its own (decode_linear_gguf_prepare, a simdgroup per
// span and row over the whole GPU). A threadgroup per row writing its row's
// table stores two bytes at a time into a lane's eight-row tiles from one
// core.
static_assert(RICHENGINE_HYPER_CONNECTION_NORM_HIDDEN % kRowThreads == 0,
              "a thread's values per stream are whole");
static_assert(2048 % kRowThreads == 0,
              "the h2048 variant's values per stream are whole");

// Prefill's rows, and a mix that injects nothing: a threadgroup of
// kRowThreads threads per row; each thread holds its values of every stream.
template <uint NormHidden>
inline void hyper_norm_loaded_row(device const float *streams,
                                  device const float *norm,
                                  device const float *inject,
                                  device bfloat *normalized,
                                  device float *weights,
                                  constant HyperConnectionParams &p, uint row,
                                  uint tid, uint lane, uint sg,
                                  threadgroup float *scratch) {
  if (row >= p.rows)
    return;
  constexpr uint NormValues = NormHidden / kRowThreads;
  const uint width = kStreams * NormHidden;
  device const float *x = streams + ulong(row) * width;
  float xs[kStreams][NormValues];
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < NormValues; ++i)
      xs[s][i] = x[s * NormHidden + tid + i * kRowThreads];
  float sums[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < kStreams; ++s)
    for (uint i = 0; i < NormValues; ++i)
      sums[s] += xs[s][i] * xs[s][i];
  reduce_streams(sums, kStreams, scratch, lane, sg);
  float scale[kStreams];
  for (uint s = 0; s < kStreams; ++s)
    scale[s] = rsqrt(sums[s] / NormHidden + kRmsEpsilon);
  float dots[kStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  device bfloat *out = normalized + ulong(row) * width;
  for (uint s = 0; s < kStreams; ++s) {
    float ns[NormValues];
    for (uint i = 0; i < NormValues; ++i)
      ns[i] = norm[s * NormHidden + tid + i * kRowThreads];
    for (uint i = 0; i < NormValues; ++i) {
      const uint c = s * NormHidden + tid + i * kRowThreads;
      const float v = xs[s][i] * scale[s] * ns[i];
      out[c] = bfloat(v);
      if (p.inject)
        for (uint j = 0; j < kStreams; ++j)
          dots[j] += inject[ulong(j) * width + c] * v;
    }
  }
  if (!p.inject)
    return;
  reduce_streams(dots, kStreams, scratch, lane, sg);
  if (tid < kStreams)
    weights[row * kStreams + tid] =
        2.0f * richengine_sigmoid(dots[tid] / kStreams);
}

// Decode's rows of an injecting mix: a threadgroup of
// RICHENGINE_HYPER_CONNECTION_NORM_QUARTER_THREADS threads per row, whose
// quarter q stands for the loaded row's threadgroup in stream q's sum and in
// injection weight q's dot: each of its threads sums its values of stream q,
// then runs injection dot q over every stream's values in order, and writes
// stream q's normalized values.
template <uint NormHidden>
inline void hyper_norm_quarter_row(device const float *streams,
                                   device const float *norm,
                                   device const float *inject,
                                   device bfloat *normalized,
                                   device float *weights,
                                   constant HyperConnectionParams &p, uint row,
                                   uint thread_id, uint lane, uint simdgroup,
                                   threadgroup float *scratch,
                                   threadgroup float *scales) {
  if (row >= p.rows)
    return;
  constexpr uint NormValues = NormHidden / kRowThreads;
  const uint q = thread_id / kRowThreads, tid = thread_id % kRowThreads;
  const uint width = kStreams * NormHidden;
  device const float *x = streams + ulong(row) * width;
  float mine[NormValues];
  for (uint i = 0; i < NormValues; ++i)
    mine[i] = x[q * NormHidden + tid + i * kRowThreads];
  float sum = 0.0f;
  for (uint i = 0; i < NormValues; ++i)
    sum += mine[i] * mine[i];
  // The threadgroup's simdgroup `simdgroup` is quarter q's simdgroup
  // simdgroup % kSimdgroups.
  sum = simd_sum(sum);
  if (lane == 0)
    scratch[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (tid == 0) {
    float total = 0.0f;
    for (uint g = 0; g < kSimdgroups; ++g)
      total += scratch[q * kSimdgroups + g];
    scales[q] = rsqrt(total / NormHidden + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  device bfloat *out = normalized + ulong(row) * width;
  float dot = 0.0f;
  if (!p.inject) {
    for (uint i = 0; i < NormValues; ++i) {
      const uint c = q * NormHidden + tid + i * kRowThreads;
      out[c] = bfloat(mine[i] * scales[q] * norm[c]);
    }
  } else {
    device const float *w = inject + ulong(q) * width;
    for (uint s = 0; s < kStreams; ++s) {
      const float scale = scales[s];
      float xv[NormValues], ns[NormValues], ws[NormValues];
      for (uint i = 0; i < NormValues; ++i) {
        const uint c = s * NormHidden + tid + i * kRowThreads;
        xv[i] = x[c];
        ns[i] = norm[c];
        ws[i] = w[c];
      }
      for (uint i = 0; i < NormValues; ++i) {
        const uint c = s * NormHidden + tid + i * kRowThreads;
        const float v = xv[i] * scale * ns[i];
        if (s == q)
          out[c] = bfloat(v);
        dot += ws[i] * v;
      }
    }
  }
  if (!p.inject)
    return;
  dot = simd_sum(dot);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (lane == 0)
    scratch[simdgroup] = dot;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (tid != 0)
    return;
  float total = 0.0f;
  for (uint g = 0; g < kSimdgroups; ++g)
    total += scratch[q * kSimdgroups + g];
  weights[row * kStreams + q] =
      2.0f * richengine_sigmoid(total / kStreams);
}

#define HYPER_NORM_ARGUMENTS                                                 \
  device const float *streams [[buffer(0)]],                                 \
      device const float *norm [[buffer(1)]],                                \
      device const float *inject [[buffer(2)]],                              \
      device bfloat *normalized [[buffer(3)]],                               \
      device float *weights [[buffer(4)]]

kernel void hyper_connection_norm_loaded(
    HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  hyper_norm_loaded_row<RICHENGINE_HYPER_CONNECTION_NORM_HIDDEN>(
      streams, norm, inject, normalized, weights, p, row, tid, lane, sg,
      scratch);
}

kernel void hyper_connection_norm_loaded_h2048(
    HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kSimdgroups * kStreams];
  hyper_norm_loaded_row<2048>(streams, norm, inject, normalized, weights, p,
                              row, tid, lane, sg, scratch);
}

kernel void hyper_connection_norm_quarters(
    HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kStreams * kSimdgroups];
  threadgroup float scales[kStreams];
  hyper_norm_quarter_row<RICHENGINE_HYPER_CONNECTION_NORM_HIDDEN>(
      streams, norm, inject, normalized, weights, p, row, thread_id, lane,
      simdgroup, scratch, scales);
}

kernel void hyper_connection_norm_quarters_h2048(
    HYPER_NORM_ARGUMENTS, constant HyperConnectionParams &p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kStreams * kSimdgroups];
  threadgroup float scales[kStreams];
  hyper_norm_quarter_row<2048>(streams, norm, inject, normalized, weights, p,
                               row, thread_id, lane, simdgroup, scratch,
                               scales);
}

#undef HYPER_NORM_ARGUMENTS

// silu(low / streams) of the mix's low-rank projection, in place.
kernel void hyper_connection_low(device bfloat *low [[buffer(0)]],
                                 constant HyperConnectionParams &p
                                 [[buffer(1)]],
                                 uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.rank)
    return;
  low[index] = bfloat(richengine_silu(float(low[index]) / p.streams));
}

// The same values into the up projection's table alone (a decode step's
// rows): a threadgroup per row, a simdgroup per 64-value span.
kernel void hyper_connection_low_table16(
    device const bfloat *low [[buffer(0)]],
    device bfloat *table [[buffer(1)]], device float *sums [[buffer(2)]],
    constant HyperConnectionParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  device const bfloat *x = low + ulong(row) * p.rank;
  for (uint g = sg; g < p.rank / 64; g += kSimdgroups) {
    const uint k = g * 64 + 2 * lane;
    hyper_table16_write(table, sums, p.rank, g, row, lane,
                        bfloat(richengine_silu(float(x[k]) / p.streams)),
                        bfloat(richengine_silu(float(x[k + 1]) / p.streams)));
  }
}

// The block's input: the mean over the streams of the normalized streams
// gated by sigmoid of the mix's up projection.
kernel void hyper_connection_mix(device const bfloat *normalized
                                 [[buffer(0)]],
                                 device const bfloat *gate [[buffer(1)]],
                                 device bfloat *mixed [[buffer(2)]],
                                 constant HyperConnectionParams &p
                                 [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden)
    return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) *
           richengine_sigmoid(float(gate[base + s * p.hidden]));
  mixed[ulong(row) * p.hidden + d] = bfloat(sum / p.streams);
}

// The mix with the next projection's table (a decode step's rows, hidden a
// multiple of the threadgroup): the threadgroup's 256 values are four
// 64-value spans, which its first four simdgroups write.
kernel void hyper_connection_mix_table16(
    device const bfloat *normalized [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device bfloat *mixed [[buffer(2)]], device bfloat *table [[buffer(3)]],
    device float *sums [[buffer(4)]],
    constant HyperConnectionParams &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat values[kRowThreads];
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows)
    return;
  const ulong base = ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += float(normalized[base + s * p.hidden]) *
           richengine_sigmoid(float(gate[base + s * p.hidden]));
  const bfloat value = bfloat(sum / p.streams);
  mixed[ulong(row) * p.hidden + d] = value;
  values[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  if (sg >= kRowThreads / 64)
    return;
  const uint k = sg * 64 + 2 * lane;
  hyper_table16_write(table, sums, p.hidden, group.y * (kRowThreads / 64) + sg,
                      row, lane, values[k], values[k + 1]);
}

// Every stream plus the block's output scaled by the stream's injection
// weight.
kernel void hyper_connection_combine(
    device float *streams [[buffer(0)]],
    device const bfloat *branch [[buffer(1)]],
    device const float *weights [[buffer(2)]],
    constant HyperConnectionParams &p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden)
    return;
  const float b = float(branch[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] += b * weights[row * p.streams + s];
}

// The streams' start: every stream a copy of the token's embedding.
kernel void hyper_connection_init(device const bfloat *embedding
                                  [[buffer(0)]],
                                  device float *streams [[buffer(1)]],
                                  constant HyperConnectionParams &p
                                  [[buffer(2)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden)
    return;
  const float e = float(embedding[ulong(row) * p.hidden + d]);
  device float *x = streams + ulong(row) * p.streams * p.hidden + d;
  for (uint s = 0; s < p.streams; ++s)
    x[s * p.hidden] = e;
}

// The mean of each row's streams (bf16), at column p.column of row p.row + r
// of a destination of p.stride values: the capture of a layer's output,
// which a draft reads.
kernel void hyper_connection_stream_mean(
    device const float *streams [[buffer(0)]],
    device bfloat *destination [[buffer(1)]],
    constant HyperStreamMeanParams &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  if (row >= p.rows || d >= p.hidden)
    return;
  device const float *x = streams + ulong(row) * p.streams * p.hidden + d;
  float sum = 0.0f;
  for (uint s = 0; s < p.streams; ++s)
    sum += x[s * p.hidden];
  destination[ulong(p.row + row) * p.stride + p.column + d] =
      bfloat(sum / float(p.streams));
}

// The full stream state of each row (bf16, streams * hidden wide), at
// column p.column of row p.row + r of the destination: the MTP draft's
// capture, which needs every stream, not their mean.
kernel void hyper_connection_stream_capture(
    device const float *streams [[buffer(0)]],
    device bfloat *destination [[buffer(1)]],
    constant HyperStreamMeanParams &p [[buffer(2)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x, d = group.y * kRowThreads + tid;
  const uint width = p.streams * p.hidden;
  if (row >= p.rows || d >= width)
    return;
  destination[ulong(p.row + row) * p.stride + p.column + d] =
      bfloat(streams[ulong(row) * width + d]);
}
