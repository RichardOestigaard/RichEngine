// Qwen4-35B-A3B's embedded MTP draft kernels: the stream-wise eh operand,
// the partial-rotary 256-wide K/V ring stores and the dense gated GQA of
// the block's decode passes. The hyper-connection mixes themselves reuse
// kernels/shared/hyper_connection.metal.

#include "metal/abi/KernelABI.h"
#include "metal/abi/Mtp.h"
#include "metal/kernels/common/lane_bindings.h"

inline float qmtp_group_sum(float value, uint lane,
                            uint simdgroup, threadgroup float *partials) {
  const float sum = simd_sum(value);
  if (!lane) partials[simdgroup] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float total = 0.0f;
  for (uint i = 0; i < 8; ++i) total += partials[i];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  return total;
}

// eh[row][stream] = [enorm(embedding[row]) | hnorm(stream)] for Qwen4's
// fused eh projection. hnorm is the GGUF's stream-major [streams][hidden]
// plane (llama.cpp's [n_embd, hc] GGML layout), so stream s's multipliers
// occupy the contiguous row s * hidden.
kernel void qwen4_mtp_ehtoken(device const bfloat *captured [[buffer(0)]],
                              device const bfloat *embed [[buffer(1)]],
                              device const float *hnorm [[buffer(2)]],
                              RICHENGINE_LANE_BUFFER_ARGS(device const bfloat *, a, 3),
                              device bfloat *eh
                                  [[buffer(3 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                              constant MtpEhTokenParams &p
                                  [[buffer(4 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[8];
  const uint row = group.x, streamIndex = group.y;
  if (row >= p.rows) return;
  const uint width = p.streams * p.hidden;
  device const bfloat *anchor = RICHENGINE_LANE_SELECT(row, a);
  device const bfloat *stream =
      (p.source ? anchor : captured) +
      ulong(p.source ? 0 : p.sourceBase + row) * width +
      streamIndex * p.hidden;
  float acc = 0.0f;
  for (uint i = tid; i < p.hidden; i += 256) {
    const float value = float(stream[i]);
    acc += value * value;
  }
  const float total = qmtp_group_sum(acc, lane, sg, partials);
  const float inverse = fast::rsqrt(total / float(p.hidden) + 1e-6f);
  device bfloat *out = eh + (ulong(row) * p.streams + streamIndex) * 2 * p.hidden;
  for (uint i = tid; i < p.hidden; i += 256) {
    out[i] = embed[ulong(row) * p.hidden + i];
    out[p.hidden + i] =
        bfloat(float(stream[i]) * inverse * hnorm[streamIndex * p.hidden + i]);
  }
}

kernel void qwen4_mtp_ehtoken_chain(
    device const float *streams [[buffer(0)]],
    device const bfloat *embed [[buffer(1)]],
    device const float *hnorm [[buffer(2)]],
    device bfloat *eh [[buffer(3)]],
    constant MtpEhTokenParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[8];
  const uint row = group.x, streamIndex = group.y;
  device const float *stream =
      streams + ulong(row) * p.streams * p.hidden + streamIndex * p.hidden;
  float acc = 0.0f;
  for (uint i = tid; i < p.hidden; i += 256) acc += stream[i] * stream[i];
  const float total = qmtp_group_sum(acc, lane, sg, partials);
  const float inverse = fast::rsqrt(total / float(p.hidden) + 1e-6f);
  device bfloat *out = eh + (ulong(row) * p.streams + streamIndex) * 2 * p.hidden;
  for (uint i = tid; i < p.hidden; i += 256) {
    out[i] = embed[ulong(row) * p.hidden + i];
    out[p.hidden + i] =
        bfloat(stream[i] * inverse * hnorm[streamIndex * p.hidden + i]);
  }
}

// RICHENGINE_MTP_HNORM_GLOBAL measurement variant: one threadgroup reduces
// the row's whole hyper width before writing every stream's eh block.
kernel void qwen4_mtp_ehtoken_global(
    device const bfloat *captured [[buffer(0)]],
    device const bfloat *embed [[buffer(1)]],
    device const float *hnorm [[buffer(2)]],
    RICHENGINE_LANE_BUFFER_ARGS(device const bfloat *, a, 3),
    device bfloat *eh
        [[buffer(3 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    constant MtpEhTokenParams &p
        [[buffer(4 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[8];
  if (row >= p.rows) return;
  const uint width = p.streams * p.hidden;
  device const bfloat *anchor = RICHENGINE_LANE_SELECT(row, a);
  device const bfloat *hyper =
      (p.source ? anchor : captured) +
      ulong(p.source ? 0 : p.sourceBase + row) * width;
  float acc = 0.0f;
  for (uint i = tid; i < width; i += 256) {
    const float value = float(hyper[i]);
    acc += value * value;
  }
  const float total = qmtp_group_sum(acc, lane, sg, partials);
  const float inverse = fast::rsqrt(total / float(width) + 1e-6f);
  for (uint i = tid; i < width; i += 256) {
    const uint streamIndex = i / p.hidden;
    const uint dimension = i - streamIndex * p.hidden;
    device bfloat *out =
        eh + (ulong(row) * p.streams + streamIndex) * 2 * p.hidden;
    out[dimension] = embed[ulong(row) * p.hidden + dimension];
    out[p.hidden + dimension] =
        bfloat(float(hyper[i]) * inverse * hnorm[i]);
  }
}

kernel void qwen4_mtp_ehtoken_chain_global(
    device const float *streams [[buffer(0)]],
    device const bfloat *embed [[buffer(1)]],
    device const float *hnorm [[buffer(2)]],
    device bfloat *eh [[buffer(3)]],
    constant MtpEhTokenParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[8];
  if (row >= p.rows) return;
  const uint width = p.streams * p.hidden;
  device const float *hyper = streams + ulong(row) * width;
  float acc = 0.0f;
  for (uint i = tid; i < width; i += 256) acc += hyper[i] * hyper[i];
  const float total = qmtp_group_sum(acc, lane, sg, partials);
  const float inverse = fast::rsqrt(total / float(width) + 1e-6f);
  for (uint i = tid; i < width; i += 256) {
    const uint streamIndex = i / p.hidden;
    const uint dimension = i - streamIndex * p.hidden;
    device bfloat *out =
        eh + (ulong(row) * p.streams + streamIndex) * 2 * p.hidden;
    out[dimension] = embed[ulong(row) * p.hidden + dimension];
    out[p.hidden + dimension] = bfloat(hyper[i] * inverse * hnorm[i]);
  }
}

// One 256-thread group per row/head. Q rows are the first half of each
// [query|gate] head block; keys rotate their first rotaryPairs contiguous
// section as pairs (i, i + rotaryPairs), the qwen partial-rotary layout.
kernel void qwen4_mtp_kv_store(device const bfloat *queries [[buffer(0)]],
                               device const bfloat *keys [[buffer(1)]],
                               device const bfloat *values [[buffer(2)]],
                               device const float *queryNorm [[buffer(3)]],
                               device const float *keyNorm [[buffer(4)]],
                               device const uint *positions [[buffer(5)]],
                               device const uint *retained [[buffer(6)]],
                               device bfloat *outQueries [[buffer(7)]],
                               RICHENGINE_LANE_BUFFER_ARGS(device bfloat *, ringKeys, 8),
                               RICHENGINE_LANE_BUFFER_ARGS(device bfloat *, ringValues,
                                                           8 + RICHENGINE_MAXIMUM_BATCH_WIDTH),
                               constant MtpKvStoreParams &p
                                   [[buffer(8 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[8];
  threadgroup float normalized[256];
  const uint row = group.x, head = group.y;
  if (row >= p.rows) return;
  uint batch = row, position = 0;
  if (p.mode == 0) {
    position = positions[batch * p.posStride] - 1 + p.pass;
  } else {
    batch = row / p.stride;
    const uint pos = row % p.stride;
    if (pos >= retained[batch]) return;
    position = p.startPositions[batch] + pos;
  }
  const uint slot = position % p.ring;
  const bool query = p.mode == 0 && head < p.heads;
  const uint kv = p.mode == 0 ? head - p.heads : head;
  if (p.mode == 0 && !query && head >= p.heads + p.kvHeads) return;
  device const bfloat *source;
  device const float *norm;
  if (query) {
    source = queries + ulong(row) * p.heads * 2 * p.headDim + head * 2 * p.headDim;
    norm = queryNorm;
  } else {
    source = keys + ulong(row) * p.kvHeads * p.headDim + kv * p.headDim;
    norm = keyNorm;
  }
  const float element = float(source[tid]);
  const float inverse = fast::rsqrt(
      qmtp_group_sum(element * element, lane, sg, partials) /
          float(p.headDim) +
      p.rmsEps);
  normalized[tid] = element * inverse * norm[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float result = normalized[tid];
  if (tid < p.rotaryPairs) {
    const float first = normalized[tid];
    const float second = normalized[tid + p.rotaryPairs];
    const float angle = float(position) *
        pow(p.ropeTheta, -float(tid) / float(p.rotaryPairs));
    const float c = cos(angle), s = sin(angle);
    if (query) {
      device bfloat *out = outQueries + ulong(row) * p.heads * p.headDim + head * p.headDim;
      out[tid] = bfloat(first * c - second * s);
      out[tid + p.rotaryPairs] = bfloat(second * c + first * s);
    } else {
      device bfloat *out = RICHENGINE_LANE_SELECT(batch, ringKeys) +
          (ulong(kv) * p.ring + slot) * p.headDim;
      out[tid] = bfloat(first * c - second * s);
      out[tid + p.rotaryPairs] = bfloat(second * c + first * s);
    }
  } else if (tid >= 2 * p.rotaryPairs) {
    if (query) {
      device bfloat *out = outQueries + ulong(row) * p.heads * p.headDim + head * p.headDim;
      out[tid] = bfloat(result);
    } else {
      device bfloat *out = RICHENGINE_LANE_SELECT(batch, ringKeys) +
          (ulong(kv) * p.ring + slot) * p.headDim;
      out[tid] = bfloat(result);
    }
  }
  if (!query) {
    device const bfloat *vsrc = values + ulong(row) * p.kvHeads * p.headDim +
        kv * p.headDim + tid;
    device bfloat *vout = RICHENGINE_LANE_SELECT(batch, ringValues) +
        (ulong(kv) * p.headDim + tid) * p.ring + slot;
    vout[0] = vsrc[0];
  }
}

kernel void qwen4_mtp_kv_store_prefill(device const bfloat *keys [[buffer(0)]],
                                       device const bfloat *values [[buffer(1)]],
                                       device const float *keyNorm [[buffer(2)]],
                                       device bfloat *ringKeys [[buffer(3)]],
                                       device bfloat *ringValues [[buffer(4)]],
                                       constant MtpPrefillKvParams &p [[buffer(5)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partials[8];
  threadgroup float normalized[256];
  const uint row = group.x, kv = group.y;
  if (row >= p.rows) return;
  const uint position = p.base + row;
  if (position >= p.end) return;
  const uint slot = position % p.ring;
  device const bfloat *source =
      keys + ulong(row) * p.kvHeads * p.headDim + kv * p.headDim;
  const float element = float(source[tid]);
  const float inverse = fast::rsqrt(
      qmtp_group_sum(element * element, lane, sg, partials) /
          float(p.headDim) +
      p.rmsEps);
  normalized[tid] = element * inverse * keyNorm[tid];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  device bfloat *out = ringKeys + (ulong(kv) * p.ring + slot) * p.headDim;
  if (tid < p.rotaryPairs) {
    const float first = normalized[tid];
    const float second = normalized[tid + p.rotaryPairs];
    const float angle = float(position) *
        pow(p.ropeTheta, -float(tid) / float(p.rotaryPairs));
    const float c = cos(angle), s = sin(angle);
    out[tid] = bfloat(first * c - second * s);
    out[tid + p.rotaryPairs] = bfloat(second * c + first * s);
  } else if (tid >= 2 * p.rotaryPairs) {
    out[tid] = bfloat(normalized[tid]);
  }
  device const bfloat *vsrc = values + ulong(row) * p.kvHeads * p.headDim +
      kv * p.headDim + tid;
  ringValues[(ulong(kv) * p.headDim + tid) * p.ring + slot] = vsrc[0];
}

// Dense GQA over the draft ring, with Qwen4's sigmoid output gate folded in
// before the attention output projection. `queries` is the normed/rotated
// dense query row qwen4_mtp_kv_store wrote; `qgate` is the raw projection
// whose second half of each head block carries the gate.
kernel void qwen4_mtp_attention(device const bfloat *queries [[buffer(0)]],
                                device const bfloat *qgate [[buffer(1)]],
                                RICHENGINE_LANE_BUFFER_ARGS(device bfloat *, keys, 2),
                                RICHENGINE_LANE_BUFFER_ARGS(device bfloat *, values,
                                                            2 + RICHENGINE_MAXIMUM_BATCH_WIDTH),
                                device const uint *positions
                                    [[buffer(2 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                                device bfloat *out
                                    [[buffer(3 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                                constant MtpAttentionParams &p
                                    [[buffer(4 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float q[256];
  const uint batch = group.x, head = group.y;
  const uint kv = head / (p.heads / p.kvHeads);
  device const bfloat *rk = RICHENGINE_LANE_SELECT(batch, keys);
  device const bfloat *rv = RICHENGINE_LANE_SELECT(batch, values);
  const uint length = positions[batch * p.posStride] + p.pass;
  // The ring holds only the trailing window. Older logical positions alias
  // newer slots once length passes ring, so they contribute no score.
  const uint first = length > p.ring ? length - p.ring : 0;
  for (uint d = lane; d < p.headDim; d += 32)
    q[d] = float(queries[ulong(batch) * p.heads * p.headDim + head * p.headDim + d]);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  device const bfloat *khead = rk + ulong(kv) * p.ring * p.headDim;
  device const bfloat *vhead = rv + ulong(kv) * p.ring * p.headDim;
  const float scale = fast::rsqrt(float(p.headDim));
  float m = -INFINITY, sum = 0.0f;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint tile = first / 32 * 32; tile < length; tile += 32) {
    const uint position = tile + lane;
    const bool active = position >= first && position < length;
    float score = -INFINITY;
    if (active) {
      device const bfloat *key = khead + (position % p.ring) * p.headDim;
      float dot = 0.0f;
      for (uint d = 0; d < p.headDim; ++d) dot += q[d] * float(key[d]);
      score = dot * scale;
    }
    const float tileMax = simd_max(score);
    const float next = max(m, tileMax);
    const float rescale = next == m && m != INFINITY && m != -INFINITY ? 1.0f : exp(m - next);
    const float weight = active ? exp(score - next) : 0.0f;
    sum = sum * rescale + simd_sum(weight);
    for (uint d = 0; d < 8; ++d) acc[d] *= rescale;
    const uint count = min(32u, length - tile);
    const uint begin = first > tile ? min(first - tile, count) : 0;
    for (uint i = begin; i < count; ++i) {
      const float wi = simd_shuffle(weight, i);
      const uint pos = tile + i;
      device const bfloat *value = vhead + (lane * 8) * p.ring + pos % p.ring;
      for (uint d = 0; d < 8; ++d) acc[d] += wi * float(value[d * p.ring]);
    }
    m = next;
  }
  const float inverse = sum > 0.0f ? 1.0f / sum : 0.0f;
  device const bfloat *gate =
      qgate + ulong(batch) * p.heads * 2 * p.headDim + head * 2 * p.headDim + p.headDim;
  device bfloat *dst = out + ulong(batch) * p.heads * p.headDim + head * p.headDim;
  for (uint d = 0; d < 8; ++d) {
    const uint dimension = lane * 8 + d;
    const float gated = acc[d] * inverse / (1.0f + exp(-float(gate[dimension])));
    dst[dimension] = bfloat(gated);
  }
}
