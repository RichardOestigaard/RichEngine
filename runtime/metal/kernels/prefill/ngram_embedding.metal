#include "metal/abi/KernelABI.h"
#include "metal/abi/NgramEmbedding.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// The n-gram embedding (metal/abi/NgramEmbedding.h), Qwen3.8-Flash-Next's PLE
// (model/Qwen4Exp.hpp), over a row's fp32 hyper-connected streams
// [rows][streams][hidden]. This file holds the sequence-level kernels —
// the gate, the dilated convolution and the in-command history capture —
// which a prefill chunk encodes per sequence and a verify step encodes per
// lane; the decode file's hash and commit are the verify step's own.
// Ported from the vendored runtime/qwen4/metal/kernels/shared/
// ngram_embedding.metal.

// The per-row kernels' threadgroup: one of kNgramRowThreads per row, of rows
// of up to kNgramStreams streams (upstream kernels/common/hyper_streams.h).
constant constexpr uint kNgramRowThreads = RICHENGINE_HYPER_CONNECTION_ROW_THREADS;
constant constexpr uint kNgramSimdgroups = kNgramRowThreads / 32;
constant constexpr uint kNgramStreams = RICHENGINE_HYPER_CONNECTION_MAXIMUM_STREAMS;

// The sums of `values` (one per stream) over the threadgroup, in every thread.
inline void ngram_reduce_streams(thread float (&values)[kNgramStreams],
                                 uint streams,
                                 threadgroup float *scratch, uint lane,
                                 uint sg) {
  for (uint s = 0; s < streams; ++s) {
    const float sum = simd_sum(values[s]);
    if (lane == 0) scratch[sg * kNgramStreams + s] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  for (uint s = 0; s < streams; ++s) {
    float total = 0.0f;
    for (uint g = 0; g < kNgramSimdgroups; ++g)
      total += scratch[g * kNgramStreams + s];
    values[s] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
}

// The gate of a row: per stream the scaled dot product of the normalized
// key (the gathered n-gram rows' key projection) and the normalized stream,
// through a signed square root (of at least kNgramScoreFloor) and a sigmoid,
// gates the value projection. Writes the gated values (fp32, added to the
// streams) and their per-stream normalization (bf16), which the dilated
// convolution reads.
constant constexpr float kNgramScoreFloor = 1e-6f;
kernel void ngram_embedding_gate(device const bfloat *key [[buffer(0)]],
                                 device const bfloat *value [[buffer(1)]],
                                 device const float *streams [[buffer(2)]],
                                 device const float *key_norm [[buffer(3)]],
                                 device const float *query_norm [[buffer(4)]],
                                 device const float *convolution_norm
                                 [[buffer(5)]],
                                 device float *gated [[buffer(6)]],
                                 device bfloat *convolution_input
                                 [[buffer(7)]],
                                 constant NgramEmbeddingParams &p
                                 [[buffer(8)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kNgramSimdgroups * kNgramStreams];
  if (row >= p.rows) return;
  const uint width = p.streams * p.hidden;
  device const bfloat *k = key + ulong(row) * width;
  device const float *x = streams + ulong(row) * width;
  device const bfloat *v = value + ulong(row) * p.hidden;
  float key_sums[kNgramStreams] = {0.0f, 0.0f, 0.0f, 0.0f},
        query_sums[kNgramStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < p.streams; ++s)
    for (uint d = tid; d < p.hidden; d += kNgramRowThreads) {
      const float kv = float(k[s * p.hidden + d]), qv = x[s * p.hidden + d];
      key_sums[s] += kv * kv;
      query_sums[s] += qv * qv;
    }
  ngram_reduce_streams(key_sums, p.streams, scratch, lane, sg);
  ngram_reduce_streams(query_sums, p.streams, scratch, lane, sg);
  float dots[kNgramStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint s = 0; s < p.streams; ++s) {
    const float ks = rsqrt(key_sums[s] / p.hidden + kRmsEpsilon);
    const float qs = rsqrt(query_sums[s] / p.hidden + kRmsEpsilon);
    for (uint d = tid; d < p.hidden; d += kNgramRowThreads) {
      const uint c = s * p.hidden + d;
      dots[s] += (float(k[c]) * ks * key_norm[c]) * (x[c] * qs * query_norm[c]);
    }
  }
  ngram_reduce_streams(dots, p.streams, scratch, lane, sg);
  float gate[kNgramStreams];
  for (uint s = 0; s < p.streams; ++s) {
    const float score = dots[s] / sqrt(float(p.hidden));
    gate[s] =
        richengine_sigmoid(sign(score) * sqrt(max(abs(score), kNgramScoreFloor)));
  }
  // The gated values' norms: every stream holds the value times one gate.
  float value_sum = 0.0f;
  for (uint d = tid; d < p.hidden; d += kNgramRowThreads) {
    const float vv = float(v[d]);
    value_sum += vv * vv;
  }
  float value_sums[kNgramStreams] = {value_sum, 0.0f, 0.0f, 0.0f};
  ngram_reduce_streams(value_sums, 1, scratch, lane, sg);
  device float *g = gated + ulong(row) * width;
  device bfloat *out = convolution_input + ulong(row) * width;
  for (uint s = 0; s < p.streams; ++s) {
    const float cs = rsqrt(gate[s] * gate[s] * value_sums[0] / p.hidden + kRmsEpsilon);
    for (uint d = tid; d < p.hidden; d += kNgramRowThreads) {
      const uint c = s * p.hidden + d;
      const float gv = float(v[d]) * gate[s];
      g[c] = gv;
      out[c] = bfloat(gv * cs * convolution_norm[c]);
    }
  }
}

// The depthwise convolution over one sequence's rows: tap k of channel
// c (taps[c][k]) reads the input (taps - 1 - k) * dilation rows back, before
// the first row from the history; silu of the sum and the gated values are
// added to the streams. With write_history, the history after the rows.
kernel void ngram_embedding_conv(device const bfloat *input [[buffer(0)]],
                                 device const bfloat *history_in [[buffer(1)]],
                                 device bfloat *history_out [[buffer(2)]],
                                 device const float *taps [[buffer(3)]],
                                 device const float *gated [[buffer(4)]],
                                 device float *streams [[buffer(5)]],
                                 constant NgramEmbeddingParams &p
                                 [[buffer(6)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  const uint width = p.streams * p.hidden;
  const uint c = group.y * kNgramRowThreads + tid, row = group.x;
  if (c >= width) return;
  const int history = int((p.taps - 1) * p.dilation);
  const auto at = [&](int t) -> float {
    return t >= 0 ? float(input[ulong(t) * width + c])
                  : float(history_in[ulong(history + t) * width + c]);
  };
  if (row < p.rows) {
    float sum = 0.0f;
    for (uint k = 0; k < p.taps; ++k)
      sum += taps[ulong(c) * p.taps + k] *
             at(int(row) - int((p.taps - 1 - k) * p.dilation));
    const ulong i = ulong(row) * width + c;
    streams[i] += gated[i] + richengine_silu(sum);
  } else if (p.write_history && row - p.rows < uint(history)) {
    // Rows past the sequence write the history: row p.rows + j holds row
    // rows - history + j.
    const int j = int(row - p.rows);
    history_out[ulong(j) * width + c] = bfloat(at(int(p.rows) - history + j));
  }
}

// The history after a sequence's first `rows` rows: its history before,
// then the convolution inputs; threadgroup (j, y) writes row j's channels
// from y x kNgramRowThreads on. The decode file's commit kernel shares this
// body.
inline void ngram_history_rows(device const bfloat *input,
                               device const bfloat *history_in,
                               device bfloat *history_out,
                               constant NgramEmbeddingParams &p, uint rows,
                               uint2 group, uint tid) {
  const uint width = p.streams * p.hidden;
  const uint history = (p.taps - 1) * p.dilation;
  const uint c = group.y * kNgramRowThreads + tid, j = group.x;
  if (c >= width || j >= history) return;
  const int source = int(rows) - int(history) + int(j);
  history_out[ulong(j) * width + c] =
      source >= 0 ? input[ulong(source) * width + c]
                  : history_in[ulong(int(history) + source) * width + c];
}

// The history after a prefill sequence's first p.rows rows (a state captured
// inside its command).
kernel void ngram_embedding_history(device const bfloat *input [[buffer(0)]],
                                    device const bfloat *history_in
                                    [[buffer(1)]],
                                    device bfloat *history_out [[buffer(2)]],
                                    constant NgramEmbeddingParams &p
                                    [[buffer(3)]],
                                    uint2 group
                                    [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]]) {
  ngram_history_rows(input, history_in, history_out, p, p.rows, group, tid);
}


// Depth `depth`'s row on a tree node's ancestor path, or UINT_MAX when the
// depth precedes the lane anchor. Nodes are at most one 32-bit mask.
inline uint ngram_tree_row_at_depth(device const uint *nodes, uint path,
                                    uint depth) {
  for (uint rest = path; rest; rest &= rest - 1) {
    const uint row = ctz(rest);
    if (((nodes[row] >> 8) & 0xffu) == depth) return row;
  }
  return UINT_MAX;
}

// Tree verify's dilated convolution. A row's logical depth is its distance
// from the lane anchor; dependencies at depth - k*dilation follow the row's
// ancestor path rather than the physical DFS row order. Negative depths read
// the persistent PLE history, whose rows are ordered exactly as the chain
// convolution's tail window.
kernel void ngram_embedding_conv_tree(device const bfloat *input [[buffer(0)]],
                                      device const bfloat *history_in [[buffer(1)]],
                                      device const float *taps [[buffer(2)]],
                                      device const float *gated [[buffer(3)]],
                                      device float *streams [[buffer(4)]],
                                      device const uint *tree_nodes [[buffer(5)]],
                                      device const uint *tree_masks [[buffer(6)]],
                                      constant NgramEmbeddingParams &p [[buffer(7)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]]) {
  const uint width = p.streams * p.hidden;
  const uint c = group.y * kNgramRowThreads + tid, row = group.x;
  if (c >= width || row >= p.rows) return;
  const uint depth = (tree_nodes[row] >> 8) & 0xffu;
  const uint path = tree_masks[row];
  const int history = int((p.taps - 1) * p.dilation);
  float sum = 0.0f;
  for (uint k = 0; k < p.taps; ++k) {
    const uint back = (p.taps - 1 - k) * p.dilation;
    float value = 0.0f;
    if (back <= depth) {
      const uint source = ngram_tree_row_at_depth(tree_nodes, path, depth - back);
      if (source != UINT_MAX) value = float(input[ulong(source) * width + c]);
    } else {
      const int before = int(depth) - int(back);
      value = float(history_in[ulong(history + before) * width + c]);
    }
    sum += taps[ulong(c) * p.taps + k] * value;
  }
  const ulong i = ulong(row) * width + c;
  streams[i] += gated[i] + richengine_silu(sum);
}
