#include "metal/abi/MtpForward.h"
#include "metal/kernels/common/sgmatrix.h"

#include <metal_stdlib>

using namespace metal;

// Correctness kernels for short contiguous Qwen4exp native-MTP chunks and
// their dense continuation proof caches. They intentionally favor simple
// dataflow over throughput: fp32 activations, exact bf16 weight widening,
// serial per-output reductions, and attention over the real QSA ordinal list.

constant constexpr float kRmsEpsilon = 1e-6f;
constant constexpr float kRopeTheta = 10000000.0f;
constant constexpr uint kMaxProofBlocks = RICHENGINE_MTP_PROOF_MAX_CONTEXT /
    RICHENGINE_MTP_INDEXER_BLOCK;

inline float mtp_sigmoid(float x) {
  if (x >= 0.0f)
    return 1.0f / (1.0f + exp(-x));
  const float ex = exp(x);
  return ex / (1.0f + ex);
}

inline float mtp_silu(float x) { return x * mtp_sigmoid(x); }

// Reduction across one power-of-two threadgroup. Every thread must call this;
// the trailing barrier also makes the scratch reusable by the next call.
inline float mtp_reduce(float value, threadgroup float *scratch, uint tid,
                        uint simdgroups) {
  const float partial = simd_sum(value);
  if ((tid & 31u) == 0)
    scratch[tid >> 5] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float total = 0.0f;
  for (uint group = 0; group < simdgroups; ++group)
    total += scratch[group];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  return total;
}

// y[row,out] = sum_in x[row,in] * weight[out,in], for checkpoint BF16 rows
// exactly widened to fp32. One thread per output element.
kernel void mtp_linear_bf16(device const float *input [[buffer(0)]],
                            device const bfloat *weight [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant MtpForwardParams &p [[buffer(3)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.outputSize)
    return;
  const uint row = index / p.outputSize;
  const uint out = index - row * p.outputSize;
  device const float *x = input + ulong(row) * p.inputSize;
  device const bfloat *w = weight + ulong(out) * p.inputSize;
  float sum = 0.0f;
  for (uint in = 0; in < p.inputSize; ++in)
    sum += x[in] * float(w[in]);
  output[index] = sum;
}

kernel void mtp_linear_fp32(device const float *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant MtpForwardParams &p [[buffer(3)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.outputSize)
    return;
  const uint row = index / p.outputSize;
  const uint out = index - row * p.outputSize;
  device const float *x = input + ulong(row) * p.inputSize;
  device const float *w = weight + ulong(out) * p.inputSize;
  float sum = 0.0f;
  for (uint in = 0; in < p.inputSize; ++in)
    sum += x[in] * w[in];
  output[index] = sum;
}


// Small FP32 projections (one or four outputs per row) still cannot fill an
// output-element grid. Give every output one 256-thread reduction group; the
// weight stream is tiny, but the serial form left only a handful of threads
// alive for K=2560/10240 reductions.
kernel void mtp_linear_fp32_reduce(device const float *input [[buffer(0)]],
                                   device const float *weight [[buffer(1)]],
                                   device float *output [[buffer(2)]],
                                   constant MtpForwardParams &p [[buffer(3)]],
                                   uint group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  const uint row = group / p.outputSize;
  const uint out = group - row * p.outputSize;
  device const float *x = input + ulong(row) * p.inputSize;
  device const float *w = weight + ulong(out) * p.inputSize;
  float partial = 0.0f;
  for (uint in = tid; in < p.inputSize; in += 256)
    partial += x[in] * w[in];
  const float total = mtp_reduce(partial, scratch, tid, 8u);
  if (!tid)
    output[group] = total;
}

// Exact-input simdgroup projection tiles. Unlike gguf_float's production
// operand contract, these read fp32 activations directly and widen checkpoint
// BF16/FP32 weights in fp32, preserving the proof algebra while replacing the
// one-thread-per-output serial reduction with ordered 8x8 matrix tiles.
// ColumnTiles=2 covers rows<=8 projections sixteen columns per threadgroup;
// the four-fragment form covers the 32-row fusion hidden projection.
template <typename W, uint Fragments, uint ColumnTiles>
inline void mtp_project_sg(device const float *input, device const W *weights,
                           device float *output, constant MtpForwardParams &p,
                           uint2 tg, uint sg, uint lane,
                           threadgroup float2 *parts) {
  constexpr uint splits = 16;
  static_assert(Fragments == 1 || ColumnTiles == 1,
                "only the one-fragment tile groups columns");
  const sgmatrix::Lane l = sgmatrix::lane_map(lane);
  const uint K = p.inputSize;
  const uint column0 = tg.x * 8 * ColumnTiles;
  const uint live = min(8u * Fragments, p.rows);
  const uint steps = K / 8;
  const uint first = sg * steps / splits;
  const uint last = (sg + 1) * steps / splits;
  float2 acc[Fragments * ColumnTiles];
#pragma unroll
  for (uint item = 0; item < Fragments * ColumnTiles; ++item)
    acc[item] = float2(0);
  const uint rowLane = l.fm;
#pragma unroll(4)
  for (uint step = first; step < last; ++step) {
    const uint k = step * 8;
#pragma unroll
    for (uint tile = 0; tile < ColumnTiles; ++tile) {
      const uint column = column0 + tile * 8 + l.fn;
      device const W *w = weights + ulong(column) * K + l.fm;
      const float2 b = float2(w[k], w[K + k]);
#pragma unroll
      for (uint frag = 0; frag < Fragments; ++frag) {
        const uint row = frag * 8 + rowLane;
        float2 a = float2(0);
        if (row < live)
          a = *reinterpret_cast<device const float2 *>(
              input + ulong(row) * K + k + l.fn);
        sgmatrix::mma_acc<float>(acc[frag * ColumnTiles + tile], a, b);
      }
    }
  }
#pragma unroll
  for (uint item = 0; item < Fragments * ColumnTiles; ++item)
    parts[(sg * Fragments * ColumnTiles + item) * 32 + lane] = acc[item];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  const uint frag = sg % Fragments;
  const uint row = frag * 8 + rowLane;
  if (sg >= Fragments || row >= live)
    return;
  for (uint tile = 0; tile < ColumnTiles; ++tile) {
    float2 total = float2(0);
#pragma unroll
    for (uint split = 0; split < splits; ++split)
      total += parts[(split * Fragments * ColumnTiles +
                      frag * ColumnTiles + tile) * 32 + lane];
    device float *out = output + ulong(row) * p.outputSize +
        column0 + tile * 8 + l.fn;
    out[0] = total.x;
    out[1] = total.y;
  }
}

#define MTP_PROJECT_KERNEL(name, W, fragments, columnTiles)                  kernel void name(device const float *input [[buffer(0)]],                                     device const W *weight [[buffer(1)]],                                        device float *output [[buffer(2)]],                                          constant MtpForwardParams &p [[buffer(3)]],                                  uint2 tg [[threadgroup_position_in_grid]],                                   uint lane [[thread_index_in_simdgroup]],                                     uint sg [[simdgroup_index_in_threadgroup]]) {                 threadgroup float2 parts[16 * fragments * columnTiles * 32];                 mtp_project_sg<W, fragments, columnTiles>(input, weight, output, p, tg,                                                sg, lane, parts);                }

MTP_PROJECT_KERNEL(mtp_linear_bf16_sg_w16m8, bfloat, 1, 2)
MTP_PROJECT_KERNEL(mtp_linear_bf16_sg_m32, bfloat, 4, 1)
MTP_PROJECT_KERNEL(mtp_linear_fp32_sg_w16m8, float, 1, 2)
MTP_PROJECT_KERNEL(mtp_linear_fp32_sg_m32, float, 4, 1)
#undef MTP_PROJECT_KERNEL

// Full-width Gemma RMSNorm of one fp32 row. Checkpoint norm weights are
// zero-centered, so the multiplier is 1+w.
kernel void mtp_rms_norm(device const float *input [[buffer(0)]],
                         device const bfloat *norm [[buffer(1)]],
                         device float *output [[buffer(2)]],
                         constant MtpForwardParams &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  device const float *x = input + ulong(row) * p.inputSize;
  float squares = 0.0f;
  for (uint i = tid; i < p.inputSize; i += 256u) {
    const float value = x[i];
    squares += value * value;
  }
  const float total = mtp_reduce(squares, scratch, tid, 8u);
  const float scale = rsqrt(total / float(p.inputSize) + kRmsEpsilon);
  device float *out = output + ulong(row) * p.inputSize;
  for (uint i = tid; i < p.inputSize; i += 256u)
    out[i] = x[i] * scale * (1.0f + float(norm[i]));
}

// Grouped hyper-connection RMSNorm: logical rows are token*stream, while the
// affine vector is stream-major inside one 10240-wide checkpoint tensor.
kernel void mtp_grouped_rms_norm(device const float *input [[buffer(0)]],
                                 device const bfloat *norm [[buffer(1)]],
                                 device float *output [[buffer(2)]],
                                 constant MtpForwardParams &p [[buffer(3)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  const uint stream = row % RICHENGINE_MTP_STREAMS;
  device const float *x = input + ulong(row) * p.inputSize;
  float squares = 0.0f;
  for (uint i = tid; i < p.inputSize; i += 256u) {
    const float value = x[i];
    squares += value * value;
  }
  const float total = mtp_reduce(squares, scratch, tid, 8u);
  const float scale = rsqrt(total / float(p.inputSize) + kRmsEpsilon);
  device const bfloat *w = norm + ulong(stream) * p.inputSize;
  device float *out = output + ulong(row) * p.inputSize;
  for (uint i = tid; i < p.inputSize; i += 256u)
    out[i] = x[i] * scale * (1.0f + float(w[i]));
}

// Post-fusion stream construction: every projected hidden stream receives the
// token's broadcast projected embedding.
kernel void mtp_fusion_combine(device const float *embedding [[buffer(0)]],
                               device const float *hidden [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant MtpForwardParams &p [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
  const uint width = RICHENGINE_MTP_WIDE_HIDDEN;
  if (index >= p.rows * width)
    return;
  const uint row = index / width;
  const uint column = index - row * width;
  output[index] = hidden[index] +
      embedding[ulong(row) * RICHENGINE_MTP_HIDDEN +
                column % RICHENGINE_MTP_HIDDEN];
}

kernel void mtp_hc_low(device float *low [[buffer(0)]],
                       constant MtpForwardParams &p [[buffer(1)]],
                       uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.inputSize)
    return;
  low[index] = mtp_silu(low[index] / float(RICHENGINE_MTP_STREAMS));
}

kernel void mtp_sigmoid_copy(device const float *input [[buffer(0)]],
                             device float *output [[buffer(1)]],
                             constant MtpForwardParams &p [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.inputSize)
    return;
  output[index] = mtp_sigmoid(input[index]);
}

kernel void mtp_hc_inject(device const float *logits [[buffer(0)]],
                          device float *output [[buffer(1)]],
                          constant MtpForwardParams &p [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * RICHENGINE_MTP_STREAMS)
    return;
  output[index] = 2.0f * mtp_sigmoid(logits[index] /
                                     float(RICHENGINE_MTP_STREAMS));
}

// Gated stream mean: mixed[row,h] = mean_s sigmoid(up_s[h]) * normed_s[h].
// `input` is the already activated gate.
kernel void mtp_hc_mix(device const float *normed [[buffer(0)]],
                       device const float *gate [[buffer(1)]],
                       device float *mixed [[buffer(2)]],
                       constant MtpForwardParams &p [[buffer(3)]],
                       uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * RICHENGINE_MTP_HIDDEN)
    return;
  const uint row = index / RICHENGINE_MTP_HIDDEN;
  const uint column = index - row * RICHENGINE_MTP_HIDDEN;
  float sum = 0.0f;
  for (uint stream = 0; stream < RICHENGINE_MTP_STREAMS; ++stream) {
    const ulong at = (ulong(row) * RICHENGINE_MTP_STREAMS + stream) *
                         RICHENGINE_MTP_HIDDEN +
                     column;
    sum += gate[at] * normed[at];
  }
  mixed[index] = sum / float(RICHENGINE_MTP_STREAMS);
}

// stream' = stream + injection_s * branch, elementwise over the wide state.
kernel void mtp_hc_combine(device const float *streams [[buffer(0)]],
                           device const float *branch [[buffer(1)]],
                           device const float *injection [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant MtpForwardParams &p [[buffer(4)]],
                           uint index [[thread_position_in_grid]]) {
  const uint width = RICHENGINE_MTP_WIDE_HIDDEN;
  if (index >= p.rows * width)
    return;
  const uint row = index / width;
  const uint within = index - row * width;
  const uint stream = within / RICHENGINE_MTP_HIDDEN;
  const uint column = within - stream * RICHENGINE_MTP_HIDDEN;
  output[index] = streams[index] +
      injection[row * RICHENGINE_MTP_STREAMS + stream] *
          branch[ulong(row) * RICHENGINE_MTP_HIDDEN + column];
}

inline float mtp_rope_angle(int position, uint pair) {
  const float inverse = pow(kRopeTheta, -float(pair) / 32.0f);
  return float(position) * inverse;
}

inline float mtp_rope_normed(float value, device const bfloat *norm,
                             float scale, uint dim) {
  return value * scale * (1.0f + float(norm[dim]));
}

// Split the per-head q/gate projection, RMS-normalize and partially rotate Q,
// and copy the unnormalized output gate. One 256-thread group per row/head.
kernel void mtp_attention_q(device const float *qgate [[buffer(0)]],
                            device const bfloat *norm [[buffer(1)]],
                            device const int *positions [[buffer(2)]],
                            device float *query [[buffer(3)]],
                            device float *gate [[buffer(4)]],
                            constant MtpForwardParams &p [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  static_cast<void>(p);
  threadgroup float scratch[8];
  threadgroup float staged[RICHENGINE_MTP_HEAD_DIM];
  const uint row = group.x;
  const uint head = group.y;
  const ulong base = ulong(row) * RICHENGINE_MTP_HEADS *
                         RICHENGINE_MTP_QGATE_DIM +
                     ulong(head) * RICHENGINE_MTP_QGATE_DIM;
  const float value = qgate[base + tid];
  const float total = mtp_reduce(value * value, scratch, tid, 8u);
  const float scale = rsqrt(total / float(RICHENGINE_MTP_HEAD_DIM) +
                            kRmsEpsilon);
  staged[tid] = mtp_rope_normed(value, norm, scale, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float result = staged[tid];
  if (tid < 32u) {
    const float angle = mtp_rope_angle(positions[row], tid);
    result = staged[tid] * cos(angle) - staged[tid + 32u] * sin(angle);
  } else if (tid < 64u) {
    const uint pair = tid - 32u;
    const float angle = mtp_rope_angle(positions[row], pair);
    result = staged[tid] * cos(angle) + staged[tid - 32u] * sin(angle);
  }
  const ulong out = (ulong(row) * RICHENGINE_MTP_HEADS + head) *
                        RICHENGINE_MTP_HEAD_DIM +
                    tid;
  query[out] = result;
  gate[out] = qgate[base + RICHENGINE_MTP_HEAD_DIM + tid];
}

// Per-head K RMSNorm and partial RoPE. The row is written both to the current
// debug plane and to the persistent dense proof cache at its logical ordinal.
// V has no such processing and is copied by mtp_store_values.
kernel void mtp_attention_k(device const float *keysIn [[buffer(0)]],
                            device const bfloat *norm [[buffer(1)]],
                            device const int *positions [[buffer(2)]],
                            device float *keysOut [[buffer(3)]],
                            device float *keyCache [[buffer(4)]],
                            device const uint *writeRows [[buffer(5)]],
                            constant MtpForwardContinuationParams &p [[buffer(6)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  threadgroup float staged[RICHENGINE_MTP_HEAD_DIM];
  const uint row = group.x;
  const uint head = group.y;
  const ulong inBase = (ulong(row) * RICHENGINE_MTP_KV_HEADS + head) *
                           RICHENGINE_MTP_HEAD_DIM;
  const float value = keysIn[inBase + tid];
  const float total = mtp_reduce(value * value, scratch, tid, 8u);
  const float scale = rsqrt(total / float(RICHENGINE_MTP_HEAD_DIM) +
                            kRmsEpsilon);
  staged[tid] = mtp_rope_normed(value, norm, scale, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float result = staged[tid];
  if (tid < 32u) {
    const float angle = mtp_rope_angle(positions[row], tid);
    result = staged[tid] * cos(angle) - staged[tid + 32u] * sin(angle);
  } else if (tid < 64u) {
    const uint pair = tid - 32u;
    const float angle = mtp_rope_angle(positions[row], pair);
    result = staged[tid] * cos(angle) + staged[tid - 32u] * sin(angle);
  }
  keysOut[inBase + tid] = result;
  const ulong cacheBase =
      (ulong(p.logicalStart + row) * RICHENGINE_MTP_KV_HEADS + head) *
      RICHENGINE_MTP_HEAD_DIM;
  if (row < writeRows[0])
    keyCache[cacheBase + tid] = result;
}

// Store direct V projection rows in the persistent cache at logical ordinals.
// Rows at or beyond writeRows[0] are padding/rejected continuation rows: they
// may be evaluated for a fixed-width batch shape, but must not advance KV.
kernel void mtp_store_values(device const float *valuesIn [[buffer(0)]],
                             device float *valueCache [[buffer(1)]],
                             device const uint *writeRows [[buffer(2)]],
                             constant MtpForwardContinuationParams &p [[buffer(3)]],
                             uint index [[thread_position_in_grid]]) {
  constexpr uint width = RICHENGINE_MTP_KV_HEADS * RICHENGINE_MTP_HEAD_DIM;
  if (index >= p.rows * width)
    return;
  const uint row = index / width;
  if (row >= writeRows[0])
    return;
  const uint column = index - row * width;
  valueCache[ulong(p.logicalStart + row) * width + column] = valuesIn[index];
}

// Split the fused indexer projection. Query heads are normalized and rotated;
// the final key head is copied raw and bypasses both norm and RoPE.
kernel void mtp_indexer_project(device const float *projection [[buffer(0)]],
                                device const bfloat *queryNorm [[buffer(1)]],
                                device const int *positions [[buffer(2)]],
                                device float *queries [[buffer(3)]],
                                device float *rawKeys [[buffer(4)]],
                                device float *rawKeyCache [[buffer(5)]],
                                device int *ropePositionCache [[buffer(6)]],
                                device const uint *writeRows [[buffer(7)]],
                                constant MtpForwardContinuationParams &p [[buffer(8)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  const uint head = group.y;
  const ulong inputBase = ulong(row) * RICHENGINE_MTP_INDEXER_PROJECTION +
                          ulong(head) * RICHENGINE_MTP_INDEXER_DIM;
  if (head == RICHENGINE_MTP_INDEXER_HEADS) {
    const float raw = projection[inputBase + tid];
    rawKeys[ulong(row) * RICHENGINE_MTP_INDEXER_DIM + tid] = raw;
    if (row < writeRows[0]) {
      rawKeyCache[ulong(p.logicalStart + row) * RICHENGINE_MTP_INDEXER_DIM + tid] = raw;
      if (tid == 0)
        ropePositionCache[p.logicalStart + row] = positions[row];
    }
    return;
  }
  threadgroup float scratch[4];
  threadgroup float staged[RICHENGINE_MTP_INDEXER_DIM];
  const float value = projection[inputBase + tid];
  const float total = mtp_reduce(value * value, scratch, tid, 4u);
  const float scale = rsqrt(total / float(RICHENGINE_MTP_INDEXER_DIM) +
                            kRmsEpsilon);
  staged[tid] = mtp_rope_normed(value, queryNorm, scale, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float result = staged[tid];
  if (tid < 32u) {
    const float angle = mtp_rope_angle(positions[row], tid);
    result = staged[tid] * cos(angle) - staged[tid + 32u] * sin(angle);
  } else if (tid < 64u) {
    const uint pair = tid - 32u;
    const float angle = mtp_rope_angle(positions[row], pair);
    result = staged[tid] * cos(angle) + staged[tid - 32u] * sin(angle);
  }
  queries[(ulong(row) * RICHENGINE_MTP_INDEXER_HEADS + head) *
              RICHENGINE_MTP_INDEXER_DIM +
          tid] = result;
}

// Mean-pool every causally complete aligned four-token block from persistent
// raw keys, then apply the indexer key norm and rotate at the block-start
// checkpoint position. Recomputing completed blocks is equivalent to
// incremental compression because their raw members are immutable; incomplete
// trailing storage is zeroed to match the oracle boundary layout.
kernel void mtp_indexer_pool(device const float *rawKeyCache [[buffer(0)]],
                             device const bfloat *keyNorm [[buffer(1)]],
                             device const int *ropePositionCache [[buffer(2)]],
                             device float *blockKeyCache [[buffer(3)]],
                             device int *blockPositionCache [[buffer(4)]],
                             device float *debugBlockKeys [[buffer(5)]],
                             device int *debugBlockPositions [[buffer(6)]],
                             constant MtpForwardContinuationParams &p [[buffer(7)]],
                             uint block [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  const uint contextEnd = p.logicalStart + p.rows;
  const uint complete = contextEnd / RICHENGINE_MTP_INDEXER_BLOCK;
  if (block >= complete || block >= p.maxBlocks) {
    blockKeyCache[ulong(block) * RICHENGINE_MTP_INDEXER_DIM + tid] = 0.0f;
    debugBlockKeys[ulong(block) * RICHENGINE_MTP_INDEXER_DIM + tid] = 0.0f;
    if (tid == 0) {
      blockPositionCache[block] = 0;
      debugBlockPositions[block] = 0;
    }
    return;
  }
  threadgroup float scratch[4];
  threadgroup float staged[RICHENGINE_MTP_INDEXER_DIM];
  const uint firstToken = block * RICHENGINE_MTP_INDEXER_BLOCK;
  float mean = 0.0f;
  for (uint token = firstToken;
       token < firstToken + RICHENGINE_MTP_INDEXER_BLOCK; ++token)
    mean += rawKeyCache[ulong(token) * RICHENGINE_MTP_INDEXER_DIM + tid];
  mean /= float(RICHENGINE_MTP_INDEXER_BLOCK);
  const float total = mtp_reduce(mean * mean, scratch, tid, 4u);
  const float scale = rsqrt(total / float(RICHENGINE_MTP_INDEXER_DIM) +
                            kRmsEpsilon);
  staged[tid] = mtp_rope_normed(mean, keyNorm, scale, tid);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float result = staged[tid];
  const int firstPosition = ropePositionCache[firstToken];
  if (tid < 32u) {
    const float angle = mtp_rope_angle(firstPosition, tid);
    result = staged[tid] * cos(angle) - staged[tid + 32u] * sin(angle);
  } else if (tid < 64u) {
    const uint pair = tid - 32u;
    const float angle = mtp_rope_angle(firstPosition, pair);
    result = staged[tid] * cos(angle) + staged[tid - 32u] * sin(angle);
  }
  blockKeyCache[ulong(block) * RICHENGINE_MTP_INDEXER_DIM + tid] = result;
  debugBlockKeys[ulong(block) * RICHENGINE_MTP_INDEXER_DIM + tid] = result;
  if (tid == 0) {
    blockPositionCache[block] = firstPosition;
    debugBlockPositions[block] = firstPosition;
  }
}

// Exact QSA ordinal selection. One thread per query row is sufficient for the
// proof: score complete causal aligned blocks, stable-sort them descending,
// expand in score-ranked order, then append the causal incomplete aligned tail.
kernel void mtp_indexer_select(device const float *queries [[buffer(0)]],
                               device const float *blockKeys [[buffer(1)]],
                               device float *scores [[buffer(2)]],
                               device int *completeCounts [[buffer(3)]],
                               device int *selection [[buffer(4)]],
                               device int *validCounts [[buffer(5)]],
                               constant MtpForwardContinuationParams &p [[buffer(6)]],
                               uint row [[thread_position_in_grid]]) {
  if (row >= p.rows)
    return;
  const uint maxBlocks = p.maxBlocks;
  const uint logicalToken = p.logicalStart + row;
  const uint visible = logicalToken + 1u;
  const uint complete = visible / RICHENGINE_MTP_INDEXER_BLOCK;
  completeCounts[row] = int(complete);
  device float *rowScores = scores + ulong(row) * maxBlocks;
  for (uint block = 0; block < maxBlocks; ++block)
    rowScores[block] = 0.0f;

  float localScores[kMaxProofBlocks];
  uint order[kMaxProofBlocks];
  for (uint block = 0; block < complete; ++block) {
    float score = 0.0f;
    for (uint head = 0; head < RICHENGINE_MTP_INDEXER_HEADS; ++head) {
      device const float *query = queries +
          (ulong(row) * RICHENGINE_MTP_INDEXER_HEADS + head) *
              RICHENGINE_MTP_INDEXER_DIM;
      device const float *key = blockKeys +
          ulong(block) * RICHENGINE_MTP_INDEXER_DIM;
      float dot = 0.0f;
      for (uint dim = 0; dim < RICHENGINE_MTP_INDEXER_DIM; ++dim)
        dot += query[dim] * key[dim];
      score += max(dot, 0.0f);
    }
    score *= rsqrt(float(RICHENGINE_MTP_INDEXER_DIM));
    localScores[block] = score;
    rowScores[block] = score;
    order[block] = block;
  }
  // Stable insertion sort: strict greater-than preserves earlier blocks on
  // ties, matching the oracle's stable descending sort.
  for (uint i = 1; i < complete; ++i) {
    const uint value = order[i];
    uint at = i;
    while (at > 0 && localScores[value] > localScores[order[at - 1u]]) {
      order[at] = order[at - 1u];
      --at;
    }
    order[at] = value;
  }

  device int *selected = selection + ulong(row) * RICHENGINE_MTP_INDEXER_SELECTION;
  for (uint i = 0; i < RICHENGINE_MTP_INDEXER_SELECTION; ++i)
    selected[i] = -1;
  uint count = 0;
  for (uint slot = 0; slot < complete; ++slot) {
    const uint first = order[slot] * RICHENGINE_MTP_INDEXER_BLOCK;
    for (uint offset = 0; offset < RICHENGINE_MTP_INDEXER_BLOCK; ++offset)
      selected[count++] = int(first + offset);
  }
  const uint tailStart = complete * RICHENGINE_MTP_INDEXER_BLOCK;
  for (uint token = tailStart; token < visible; ++token)
    selected[count++] = int(token);
  validCounts[row] = int(count);
}

// Dense attention over exactly the indexer's selected causal ordinal list,
// reading persistent K/V cache rows. One 256-thread group computes one
// row/head; the proof context is at most 16 ordinals, so logits and
// probabilities fit in threadgroup memory. p.extra is the debug probability
// matrix's column stride.
kernel void mtp_attention_selected(device const float *queries [[buffer(0)]],
                                   device const float *keys [[buffer(1)]],
                                   device const float *values [[buffer(2)]],
                                   device const float *gates [[buffer(3)]],
                                   device const int *selection [[buffer(4)]],
                                   device const int *validCounts [[buffer(5)]],
                                   device float *probabilities [[buffer(6)]],
                                   device float *preO [[buffer(7)]],
                                   constant MtpForwardParams &p [[buffer(8)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float scratch[8];
  threadgroup float logits[RICHENGINE_MTP_PROOF_MAX_CONTEXT];
  threadgroup float probs[RICHENGINE_MTP_PROOF_MAX_CONTEXT];
  const uint row = group.x;
  const uint head = group.y;
  const uint contextStride = p.extra;
  for (uint token = tid; token < contextStride; token += RICHENGINE_MTP_HEAD_DIM) {
    probabilities[(ulong(row) * RICHENGINE_MTP_HEADS + head) * contextStride +
                  token] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  const ulong qbase = (ulong(row) * RICHENGINE_MTP_HEADS + head) *
                          RICHENGINE_MTP_HEAD_DIM +
                      tid;
  const float q = queries[qbase];
  const uint kvHead = head / (RICHENGINE_MTP_HEADS / RICHENGINE_MTP_KV_HEADS);
  const int valid = validCounts[row];
  device const int *selected = selection + ulong(row) *
      RICHENGINE_MTP_INDEXER_SELECTION;
  for (int slot = 0; slot < valid; ++slot) {
    const uint token = uint(selected[slot]);
    const float key = keys[(ulong(token) * RICHENGINE_MTP_KV_HEADS + kvHead) *
                               RICHENGINE_MTP_HEAD_DIM +
                           tid];
    const float dot = mtp_reduce(q * key, scratch, tid, 8u);
    if (tid == 0)
      logits[slot] = dot * rsqrt(float(RICHENGINE_MTP_HEAD_DIM));
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  }
  if (tid == 0) {
    float maximum = logits[0];
    for (int slot = 1; slot < valid; ++slot)
      maximum = max(maximum, logits[slot]);
    float denominator = 0.0f;
    for (int slot = 0; slot < valid; ++slot) {
      probs[slot] = exp(logits[slot] - maximum);
      denominator += probs[slot];
    }
    for (int slot = 0; slot < valid; ++slot) {
      probs[slot] /= denominator;
      const uint token = uint(selected[slot]);
      probabilities[(ulong(row) * RICHENGINE_MTP_HEADS + head) * contextStride +
                    token] = probs[slot];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  float attended = 0.0f;
  for (int slot = 0; slot < valid; ++slot) {
    const uint token = uint(selected[slot]);
    attended += probs[slot] *
        values[(ulong(token) * RICHENGINE_MTP_KV_HEADS + kvHead) *
                   RICHENGINE_MTP_HEAD_DIM +
               tid];
  }
  preO[qbase] = attended * mtp_sigmoid(gates[qbase]);
}

// Router softmax, stable descending top-10 selection and top-k
// renormalization. One fp32 serial pass per row matches the oracle contract.
kernel void mtp_router_select(device const float *logits [[buffer(0)]],
                              device float *probs [[buffer(1)]],
                              device uint *experts [[buffer(2)]],
                              device float *weights [[buffer(3)]],
                              device const uint *writeRows [[buffer(4)]],
                              constant MtpForwardParams &p [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_threadgroup]]) {
  if (row >= p.rows)
    return;
  // Rejected fixed-width rows must not grow the routed-expert working set.
  // Sentinel routes carry zero weight and the expert kernels skip them.
  if (row >= writeRows[0]) {
    for (uint expert = lane; expert < RICHENGINE_MTP_EXPERTS; expert += 32)
      probs[ulong(row) * RICHENGINE_MTP_EXPERTS + expert] = 0.0f;
    if (!lane) {
      for (uint slot = 0; slot < RICHENGINE_MTP_ROUTES; ++slot) {
        const uint index = row * RICHENGINE_MTP_ROUTES + slot;
        experts[index] = RICHENGINE_MTP_EXPERTS;
        weights[index] = 0.0f;
      }
    }
    return;
  }
  threadgroup float values[RICHENGINE_MTP_EXPERTS];
  device const float *rowLogits = logits + ulong(row) * RICHENGINE_MTP_EXPERTS;
  device float *rowProbs = probs + ulong(row) * RICHENGINE_MTP_EXPERTS;
  float localMaximum = -INFINITY;
  for (uint expert = lane; expert < RICHENGINE_MTP_EXPERTS; expert += 32)
    localMaximum = max(localMaximum, rowLogits[expert]);
  const float maximum = simd_max(localMaximum);
  float localDenominator = 0.0f;
  for (uint expert = lane; expert < RICHENGINE_MTP_EXPERTS; expert += 32) {
    const float probability = exp(rowLogits[expert] - maximum);
    values[expert] = probability;
    localDenominator += probability;
  }
  const float denominator = simd_sum(localDenominator);
  for (uint expert = lane; expert < RICHENGINE_MTP_EXPERTS; expert += 32) {
    const float probability = values[expert] / denominator;
    values[expert] = probability;
    rowProbs[expert] = probability;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  threadgroup uint order[RICHENGINE_MTP_ROUTES];
  float selectedSum = 0.0f;
  for (uint slot = 0; slot < RICHENGINE_MTP_ROUTES; ++slot) {
    float bestValue = -INFINITY;
    uint best = RICHENGINE_MTP_EXPERTS;
    for (uint expert = lane; expert < RICHENGINE_MTP_EXPERTS; expert += 32) {
      const float value = values[expert];
      if (value > bestValue) {
        bestValue = value;
        best = expert;
      }
    }
#pragma unroll
    for (uint offset = 16; offset; offset >>= 1) {
      const float otherValue = simd_shuffle_xor(bestValue, offset);
      const uint other = simd_shuffle_xor(best, offset);
      if (otherValue > bestValue ||
          (otherValue == bestValue && other < best)) {
        bestValue = otherValue;
        best = other;
      }
    }
    if (!lane) {
      order[slot] = best;
      selectedSum += bestValue;
    }
    if (lane == (best & 31u))
      values[best] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  }
  if (!lane) {
    for (uint slot = 0; slot < RICHENGINE_MTP_ROUTES; ++slot) {
      const uint index = row * RICHENGINE_MTP_ROUTES + slot;
      experts[index] = order[slot];
      weights[index] = rowProbs[order[slot]] / selectedSum;
    }
  }
}

inline uint mtp_expert_slot(device const uint *expertIds, uint slots,
                            uint expert, device uint *status) {
  // slots == 0 is the full-resident dense ablation contract: every one of
  // the 512 checkpoint experts is resident in checkpoint-id order, so the
  // slot is the routed expert id itself and no lookup scan or status
  // failure can occur. The small proof unions pass their real slot count
  // and scan the id table as before.
  if (!slots)
    return expert;
  for (uint slot = 0; slot < slots; ++slot)
    if (expertIds[slot] == expert)
      return slot;
  status[0] = 1u;
  return 0u;
}

// For each routed row/slot and intermediate channel, compute gate and up in
// one pass over the resident dense BF16 proof expert slice, then store
// silu(gate)*up. This is a correctness kernel, not a production MoE tile.
kernel void mtp_expert_gateup(device const float *hidden [[buffer(0)]],
                              device const bfloat *gateUp [[buffer(1)]],
                              device const uint *expertIds [[buffer(2)]],
                              device const uint *selected [[buffer(3)]],
                              device float *activated [[buffer(4)]],
                              device uint *status [[buffer(5)]],
                              constant MtpForwardParams &p [[buffer(6)]],
                              uint index [[thread_position_in_grid]]) {
  constexpr uint intermediate = RICHENGINE_MTP_EXPERT_INTERMEDIATE;
  const uint routes = p.rows * RICHENGINE_MTP_ROUTES;
  if (index >= routes * intermediate)
    return;
  const uint route = index / intermediate;
  const uint dim = index - route * intermediate;
  const uint row = route / RICHENGINE_MTP_ROUTES;
  const uint expert = selected[route];
  if (expert >= RICHENGINE_MTP_EXPERTS) {
    activated[index] = 0.0f;
    return;
  }
  const uint slot = mtp_expert_slot(expertIds, p.extra, expert, status);
  device const float *x = hidden + ulong(row) * RICHENGINE_MTP_HIDDEN;
  device const bfloat *base = gateUp +
      ulong(slot) * RICHENGINE_MTP_EXPERT_FUSED_INTERMEDIATE *
          RICHENGINE_MTP_HIDDEN;
  device const bfloat *gate = base + ulong(dim) * RICHENGINE_MTP_HIDDEN;
  device const bfloat *up = base +
      ulong(intermediate + dim) * RICHENGINE_MTP_HIDDEN;
  float gateSum = 0.0f;
  float upSum = 0.0f;
  for (uint in = 0; in < RICHENGINE_MTP_HIDDEN; ++in) {
    const float value = x[in];
    gateSum += value * float(gate[in]);
    upSum += value * float(up[in]);
  }
  activated[index] = mtp_silu(gateSum) * upSum;
}

// Routed expert down projection and top-k weighted accumulation. Accumulating
// in route-slot order is a documented proof reduction order; the tolerance in
// the harness absorbs this order difference.
kernel void mtp_expert_down(device const float *activated [[buffer(0)]],
                            device const bfloat *down [[buffer(1)]],
                            device const uint *expertIds [[buffer(2)]],
                            device const uint *selected [[buffer(3)]],
                            device const float *routeWeights [[buffer(4)]],
                            device float *routed [[buffer(5)]],
                            device uint *status [[buffer(6)]],
                            constant MtpForwardParams &p [[buffer(7)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * RICHENGINE_MTP_HIDDEN)
    return;
  const uint row = index / RICHENGINE_MTP_HIDDEN;
  const uint dim = index - row * RICHENGINE_MTP_HIDDEN;
  float total = 0.0f;
  for (uint routeSlot = 0; routeSlot < RICHENGINE_MTP_ROUTES; ++routeSlot) {
    const uint route = row * RICHENGINE_MTP_ROUTES + routeSlot;
    const uint expert = selected[route];
    if (expert >= RICHENGINE_MTP_EXPERTS)
      continue;
    const uint slot = mtp_expert_slot(expertIds, p.extra, expert, status);
    device const float *x = activated + ulong(route) *
        RICHENGINE_MTP_EXPERT_INTERMEDIATE;
    device const bfloat *w = down +
        (ulong(slot) * RICHENGINE_MTP_HIDDEN + dim) *
            RICHENGINE_MTP_EXPERT_INTERMEDIATE;
    float sum = 0.0f;
    for (uint in = 0; in < RICHENGINE_MTP_EXPERT_INTERMEDIATE; ++in)
      sum += x[in] * float(w[in]);
    total += routeWeights[route] * sum;
  }
  routed[index] = total;
}

kernel void mtp_shared_activate(device const float *gate [[buffer(0)]],
                                device const float *up [[buffer(1)]],
                                device float *activated [[buffer(2)]],
                                constant MtpForwardParams &p [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * RICHENGINE_MTP_EXPERT_INTERMEDIATE)
    return;
  activated[index] = mtp_silu(gate[index]) * up[index];
}

// output = routed + sigmoid(scalar logits) * shared down. The scaled shared
// branch is also written because the oracle exposes it as a stage boundary.
kernel void mtp_moe_combine(device const float *routed [[buffer(0)]],
                            device const float *sharedDown [[buffer(1)]],
                            device const float *scalarLogits [[buffer(2)]],
                            device float *sharedOutput [[buffer(3)]],
                            device float *scalarOutput [[buffer(4)]],
                            device float *output [[buffer(5)]],
                            constant MtpForwardParams &p [[buffer(6)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * RICHENGINE_MTP_HIDDEN)
    return;
  const uint row = index / RICHENGINE_MTP_HIDDEN;
  const float scale = mtp_sigmoid(scalarLogits[row]);
  if (index % RICHENGINE_MTP_HIDDEN == 0)
    scalarOutput[row] = scale;
  const float shared = sharedDown[index] * scale;
  sharedOutput[index] = shared;
  output[index] = routed[index] + shared;
}

// Convert one contiguous plane of bf16 rows to fp32. DMTP capture rows and
// target embedding gathers are bf16 in production; the continuation kernels
// deliberately retain fp32 activations in this correctness slice.
kernel void mtp_bf16_to_fp32(device const bfloat *input [[buffer(0)]],
                             device float *output [[buffer(1)]],
                             constant MtpForwardParams &p [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.inputSize)
    return;
  output[index] = float(input[index]);
}

// Zero rows at or beyond the device-valid prefix. The upstream DMTP commit
// feeds zero padding there; production OutputTokens/capture rows are instead
// nonzero garbage whose exact values must never affect the retained prefix.
kernel void mtp_zero_invalid_rows(device float *plane [[buffer(0)]],
                                  device const uint *writeRows [[buffer(1)]],
                                  constant MtpForwardParams &p [[buffer(2)]],
                                  uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.inputSize)
    return;
  const uint row = index / p.inputSize;
  if (row >= writeRows[0])
    plane[index] = 0.0f;
}

// Convert one contiguous fp32 activation plane to the bf16 operand layout of
// the engine's simdgroup float-projection tiles. This is the production-path
// precision contract; the proof's fp32 operators remain in the oracle path's
// nonlinear stages.
kernel void mtp_fp32_to_bf16(device const float *input [[buffer(0)]],
                             device bfloat *output [[buffer(1)]],
                             constant MtpForwardParams &p [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.inputSize)
    return;
  output[index] = bfloat(input[index]);
}

// Copy the last device-valid row of a fixed-width MTP pass into one lane's
// hmtp stash. Rows [writeRows, rows) never contribute to either KV or the
// carried hidden state.
kernel void mtp_gather_hmtp(device const float *hmtp [[buffer(0)]],
                            device const uint *writeRows [[buffer(1)]],
                            device float *stash [[buffer(2)]],
                            constant MtpForwardParams &p [[buffer(3)]],
                            uint index [[thread_position_in_grid]]) {
  if (index >= RICHENGINE_MTP_HIDDEN || writeRows[0] == 0 ||
      writeRows[0] > p.rows)
    return;
  device const float *source = hmtp + ulong(writeRows[0] - 1u) *
      RICHENGINE_MTP_HIDDEN;
  stash[index] = source[index];
}

// Affine-Q4 row decode in the expert-slab StorageN=256 packed byte order.
// `expert` points at one expert stride. Codes occupy elements/2 bytes first,
// then one bf16 scale and one bf16 bias per row-aligned 64-value group.
inline float mtp_q4_value(device const uchar *expert, uint storedRows,
                          uint inputSize, uint row, uint in) {
  const uint groups = inputSize / 64u;
  const uint group = in / 64u;
  const ulong elements = ulong(storedRows) * inputSize;
  const ulong codesBytes = elements / 2u;
  const ulong metaBytes = elements / 32u;
  const ulong at = (ulong(row / 256u) * groups + group) * 256u + row % 256u;
  const uint byte = expert[at * 32u + (in % 64u) / 2u];
  const uint code = (in & 1u) ? byte >> 4u : byte & 15u;
  device const bfloat *scales =
      reinterpret_cast<device const bfloat *>(expert + codesBytes);
  device const bfloat *biases =
      reinterpret_cast<device const bfloat *>(expert + codesBytes + metaBytes);
  return float(scales[at]) * float(code) + float(biases[at]);
}

// Routed expert gate/up projection directly from the production Q4 slabs.
// This is deliberately serial correctness code; it preserves checkpoint ids
// and route order while the production sparse-MoE tile integration remains
// outside this slice. p.extra is each expert's packed stride in bytes.
kernel void mtp_expert_gateup_q4(device const float *hidden [[buffer(0)]],
                                 device const uchar *gateSlab [[buffer(1)]],
                                 device const uchar *upSlab [[buffer(2)]],
                                 device const uint *selected [[buffer(3)]],
                                 device float *activated [[buffer(4)]],
                                 constant MtpForwardParams &p [[buffer(5)]],
                                 uint index [[thread_position_in_grid]]) {
  constexpr uint intermediate = RICHENGINE_MTP_EXPERT_INTERMEDIATE;
  constexpr uint storedRows = 768u;
  constexpr uint inputSize = RICHENGINE_MTP_HIDDEN;
  constexpr uint groups = inputSize / 64u;
  const uint routes = p.rows * RICHENGINE_MTP_ROUTES;
  if (index >= routes * intermediate)
    return;
  const uint route = index / intermediate;
  const uint dim = index - route * intermediate;
  const uint row = route / RICHENGINE_MTP_ROUTES;
  const uint expert = selected[route];
  if (expert >= RICHENGINE_MTP_EXPERTS)
    return;
  device const float *x = hidden + ulong(row) * inputSize;
  device const uchar *gateExpert = gateSlab + ulong(expert) * p.extra;
  device const uchar *upExpert = upSlab + ulong(expert) * p.extra;
  constexpr ulong elements = ulong(storedRows) * inputSize;
  constexpr ulong codesBytes = elements / 2u;
  constexpr ulong metaBytes = elements / 32u;
  device const bfloat *gateScales = reinterpret_cast<device const bfloat *>(gateExpert + codesBytes);
  device const bfloat *gateBiases = reinterpret_cast<device const bfloat *>(gateExpert + codesBytes + metaBytes);
  device const bfloat *upScales = reinterpret_cast<device const bfloat *>(upExpert + codesBytes);
  device const bfloat *upBiases = reinterpret_cast<device const bfloat *>(upExpert + codesBytes + metaBytes);
  const uint rowTile = (dim / 256u) * groups * 256u + dim % 256u;
  float gateSum = 0.0f;
  float upSum = 0.0f;
  for (uint group = 0; group < groups; ++group) {
    const ulong at = ulong(rowTile + group * 256u);
    device const uchar *gateCodes = gateExpert + at * 32u;
    device const uchar *upCodes = upExpert + at * 32u;
    const float gateScale = float(gateScales[at]);
    const float gateBias = float(gateBiases[at]);
    const float upScale = float(upScales[at]);
    const float upBias = float(upBiases[at]);
    device const float *xg = x + group * 64u;
    for (uint pair = 0; pair < 32u; ++pair) {
      const uint gateByte = gateCodes[pair];
      const uint upByte = upCodes[pair];
      const float x0 = xg[pair * 2u];
      const float x1 = xg[pair * 2u + 1u];
      gateSum += x0 * (gateScale * float(gateByte & 15u) + gateBias);
      gateSum += x1 * (gateScale * float(gateByte >> 4u) + gateBias);
      upSum += x0 * (upScale * float(upByte & 15u) + upBias);
      upSum += x1 * (upScale * float(upByte >> 4u) + upBias);
    }
  }
  activated[index] = mtp_silu(gateSum) * upSum;
}

// Routed Q4 down projection and top-k weighted accumulation. Accumulation is
// route-slot order, matching the dense proof kernel.
kernel void mtp_expert_down_q4(device const float *activated [[buffer(0)]],
                               device const uchar *downSlab [[buffer(1)]],
                               device const uint *selected [[buffer(2)]],
                               device const float *routeWeights [[buffer(3)]],
                               device float *routed [[buffer(4)]],
                               constant MtpForwardParams &p [[buffer(5)]],
                               uint index [[thread_position_in_grid]]) {
  constexpr uint storedRows = RICHENGINE_MTP_HIDDEN;
  constexpr uint inputSize = RICHENGINE_MTP_EXPERT_INTERMEDIATE;
  constexpr uint groups = inputSize / 64u;
  if (index >= p.rows * RICHENGINE_MTP_HIDDEN)
    return;
  const uint row = index / RICHENGINE_MTP_HIDDEN;
  const uint dim = index - row * RICHENGINE_MTP_HIDDEN;
  float total = 0.0f;
  for (uint routeSlot = 0; routeSlot < RICHENGINE_MTP_ROUTES; ++routeSlot) {
    const uint route = row * RICHENGINE_MTP_ROUTES + routeSlot;
    const uint expert = selected[route];
    if (expert >= RICHENGINE_MTP_EXPERTS)
      continue;
    device const float *x = activated + ulong(route) * inputSize;
    device const uchar *expertBytes = downSlab + ulong(expert) * p.extra;
    constexpr ulong elements = ulong(storedRows) * inputSize;
    constexpr ulong codesBytes = elements / 2u;
    constexpr ulong metaBytes = elements / 32u;
    device const bfloat *scales = reinterpret_cast<device const bfloat *>(expertBytes + codesBytes);
    device const bfloat *biases = reinterpret_cast<device const bfloat *>(expertBytes + codesBytes + metaBytes);
    const uint rowTile = (dim / 256u) * groups * 256u + dim % 256u;
    float sum = 0.0f;
    for (uint group = 0; group < groups; ++group) {
      const ulong at = ulong(rowTile + group * 256u);
      device const uchar *codes = expertBytes + at * 32u;
      const float scale = float(scales[at]);
      const float bias = float(biases[at]);
      device const float *xg = x + group * 64u;
      for (uint pair = 0; pair < 32u; ++pair) {
        const uint byte = codes[pair];
        sum += xg[pair * 2u] * (scale * float(byte & 15u) + bias);
        sum += xg[pair * 2u + 1u] * (scale * float(byte >> 4u) + bias);
      }
    }
    total += routeWeights[route] * sum;
  }
  routed[index] = total;
}

// Gather each dispatch lane's persistent fp32 hmtp row into the compact bf16
// rows the shared quantized vocabulary head consumes. Padding rows are zeroed
// because GGUF decode tiles evaluate their whole storage tile.
kernel void dmtp_gather_hmtp_t1(device const float *hmtp [[buffer(0)]],
                                device bfloat *input [[buffer(1)]],
                                constant DmtpT1GatherParams &p [[buffer(2)]],
                                uint index [[thread_position_in_grid]]) {
  if (index >= p.rows * p.hidden)
    return;
  const uint row = index / p.hidden;
  const uint dim = index - row * p.hidden;
  const uint lane = p.rowStride ? row / p.rowStride : p.rows;
  const uint slot = p.rowStride ? row - lane * p.rowStride : 1u;
  if (lane >= p.lanes || slot) {
    input[index] = bfloat(0.0f);
    return;
  }
  const uint stateLane = p.stateLanes[lane];
  input[index] = bfloat(hmtp[ulong(stateLane) * p.hidden + dim]);
}

// The DMTP native-proposal token: greedy argmax of one compact vocabulary row
// per dispatch lane, written back to that lane's persistent state-lane slot.
kernel void dmtp_argmax_t1(device const float *logits [[buffer(0)]],
                           device uint *tokens [[buffer(1)]],
                           constant DmtpT1ArgmaxParams &p [[buffer(2)]],
                           uint lane [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup float values[256];
  threadgroup uint ids[256];
  if (lane >= p.lanes) return;
  float best = -INFINITY;
  uint best_id = 0xffffffffu;
  device const float *row = logits + ulong(lane) * p.rowStride * p.stride;
  for (uint token = thread_index; token < p.vocabulary; token += 256u) {
    const float value = row[token];
    if (value > best || (value == best && token < best_id)) {
      best = value;
      best_id = token;
    }
  }
  values[thread_index] = best;
  ids[thread_index] = best_id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 128u; step; step >>= 1u) {
    if (thread_index < step) {
      const float other = values[thread_index + step];
      const uint other_id = ids[thread_index + step];
      if (other > best || (other == best && other_id < best_id)) {
        best = other;
        best_id = other_id;
        values[thread_index] = best;
        ids[thread_index] = best_id;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!thread_index)
    tokens[p.stateLanes[lane]] = best_id;
}

// First pass of the exact greedy T1 reduction: 32 independent threadgroups
// scan interleaved vocabulary spans per lane. One threadgroup scanning the
// whole row leaves almost every GPU core idle; partials keep the ordering
// exact because maxima compare (value, lowest token id) pairwise.
kernel void dmtp_argmax_t1_partial(device const float *logits [[buffer(0)]],
                                   device float *values [[buffer(1)]],
                                   device uint *indices [[buffer(2)]],
                                   constant DmtpT1ArgmaxParams &p [[buffer(3)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint parts = 32u;
  threadgroup float scratchValues[256];
  threadgroup uint scratchIds[256];
  const uint lane = group.x;
  const uint part = group.y;
  if (lane >= p.lanes || part >= parts) return;
  device const float *row = logits + ulong(lane) * p.rowStride * p.stride;
  float best = -INFINITY;
  uint best_id = 0xffffffffu;
  for (uint token = part * 256u + thread_index; token < p.vocabulary;
       token += parts * 256u) {
    const float value = row[token];
    if (value > best || (value == best && token < best_id)) {
      best = value;
      best_id = token;
    }
  }
  scratchValues[thread_index] = best;
  scratchIds[thread_index] = best_id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint step = 128u; step; step >>= 1u) {
    if (thread_index < step) {
      const float other = scratchValues[thread_index + step];
      const uint other_id = scratchIds[thread_index + step];
      if (other > best || (other == best && other_id < best_id)) {
        best = other;
        best_id = other_id;
        scratchValues[thread_index] = best;
        scratchIds[thread_index] = best_id;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (!thread_index) {
    const uint slot = lane * parts + part;
    values[slot] = best;
    indices[slot] = best_id;
  }
}

// Second pass of the exact T1 reduction: fold the 32 partial winners.
kernel void dmtp_argmax_t1_reduce(device const float *values [[buffer(0)]],
                                  device const uint *indices [[buffer(1)]],
                                  device uint *tokens [[buffer(2)]],
                                  constant DmtpT1ArgmaxParams &p [[buffer(3)]],
                                  uint lane [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint parts = 32u;
  if (lane >= p.lanes || thread_index >= parts) return;
  const uint slot = lane * parts + thread_index;
  const float best = values[slot];
  const uint best_id = indices[slot];
  const float group_best = simd_max(best);
  const uint group_id =
      simd_min(best == group_best ? best_id : 0xffffffffu);
  if (!thread_index)
    tokens[p.stateLanes[lane]] = group_id;
}

// Overwrite the DMTP draft block's row-1 MASK token with the persistent
// native proposal. The host-packed and GPU-packed input paths converge on
// this one post-pack scatter.
kernel void dmtp_scatter_t1_input(device const uint *t1 [[buffer(0)]],
                                  device uint *draftInput [[buffer(1)]],
                                  constant DmtpDraftInputParams &p [[buffer(2)]],
                                  uint lane [[threadgroup_position_in_grid]]) {
  if (lane >= p.lanes || p.queryRows < 2)
    return;
  draftInput[ulong(lane) * p.queryRows + 1u] = t1[p.stateLanes[lane]];
}

// The trained DMTP row-1 conditioner:
//   E += linear_fc([RMSNorm1(E); RMSNorm2(hmtp)])
// One threadgroup per lane. Both checkpoint RMSNorm weights are direct
// PyTorch-style multipliers (not the zero-centered qwen4exp trunk norm
// encoding). The matmul remains a simple correctness kernel for this slice.
kernel void dmtp_condition_row1(device bfloat *embedding [[buffer(0)]],
                                device const float *hmtp [[buffer(1)]],
                                device const bfloat *linear [[buffer(2)]],
                                device const bfloat *norm1 [[buffer(3)]],
                                device const bfloat *norm2 [[buffer(4)]],
                                constant DmtpConditionerParams &p [[buffer(5)]],
                                uint lane [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint hidden = RICHENGINE_MTP_HIDDEN;
  constexpr uint width = 2 * hidden;
  threadgroup float concat[width];
  threadgroup float scratch[8];
  if (lane >= p.lanes || p.hidden != hidden || p.queryRows < 2)
    return;
  device bfloat *row = embedding + (ulong(lane) * p.queryRows + 1u) * hidden;
  device const float *h = hmtp + ulong(p.stateLanes[lane]) * hidden;

  float squares = 0.0f;
  for (uint i = tid; i < hidden; i += 256u) {
    const float value = float(row[i]);
    squares += value * value;
  }
  float total = mtp_reduce(squares, scratch, tid, 8u);
  const float embeddingScale = rsqrt(total / float(hidden) + p.epsilon);
  for (uint i = tid; i < hidden; i += 256u)
    concat[i] = float(row[i]) * embeddingScale * float(norm1[i]);

  squares = 0.0f;
  for (uint i = tid; i < hidden; i += 256u) {
    const float value = h[i];
    squares += value * value;
  }
  total = mtp_reduce(squares, scratch, tid, 8u);
  const float hiddenScale = rsqrt(total / float(hidden) + p.epsilon);
  for (uint i = tid; i < hidden; i += 256u)
    concat[hidden + i] = h[i] * hiddenScale * float(norm2[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  for (uint out = tid; out < hidden; out += 256u) {
    device const bfloat *weight = linear + ulong(out) * width;
    float sum = 0.0f;
    for (uint input = 0; input < width; ++input)
      sum += concat[input] * float(weight[input]);
    row[out] = bfloat(float(row[out]) + sum);
  }
}
