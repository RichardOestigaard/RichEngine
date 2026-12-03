#pragma once

// Parameter layouts shared by host dispatch code and Metal kernels.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The batched draft kernels' grids cover exactly the dispatch's lanes:
// per-lane arrays hold those lanes, and entries past them are zero and unread.

struct DraftConvBatchParams {
  uint32_t finish;
  // The lanes' packed query-row stride: the draft's trained-block depth
  // (draft.queryRows()), at most RICHENGINE_DRAFT_QUERY_ROWS.
  uint32_t query_rows;
};

static_assert(sizeof(DraftConvBatchParams) == 8,
              "Draft convolution parameters are 8 bytes on both sides");

// The attention core's split count (RICHENGINE_DRAFT_ATTENTION_SPLITS) and its
// rings' slots per KV head (RICHENGINE_DRAFT_SLIDING_WINDOW) are compiled in.
// window is how far back each lane's draft attends — the draft's declared
// sliding_window clamped to the ring — while value_stride, the values ring's
// stride between head dimensions, is the capacity itself (the op passes
// nothing else) but stays a run-time value: with it
// compiled into the value tiles, the split kernel returns wrong rows at random
// on an M5 Max, and reports no error, when MTL_SHADER_VALIDATION instruments
// threadgroup memory, tensors and resource usage together; with any of the
// three off, without validation, or on an M3 Max, its output is bitwise that
// of the run-time stride.
struct DraftAttentionBatchParams {
  uint32_t value_stride;
  uint32_t window;
  uint32_t lanes;
  // Nonzero masks the eight current rows causally (a plain DFlash draft's
  // sliding layers); zero keeps the DFlash2 block-bidirectional pattern.
  uint32_t causal;
  // The lanes' packed query-row stride: the draft's trained-block depth
  // (draft.queryRows()), at most RICHENGINE_DRAFT_QUERY_ROWS.
  uint32_t query_rows;
  uint32_t cache_length[RICHENGINE_MAXIMUM_BATCH_WIDTH];
  // Nonzero: the split kernel takes each lane's cache length from the
  // bound DecodeStepPackLane block (the chained predraft, whose lengths
  // the encode could not know) instead of this payload.
  uint32_t device_pack;
  // Nonzero: the reduce kernel's bound per-head attention-sink bias
  // ([queryHeads] bf16) contributes exp(sink) to every row's softmax
  // denominator — a GPT-OSS style sink with no K/V row. Only the q32k2
  // head core's reduce declares the binding.
  uint32_t attention_sinks;
};

static_assert(sizeof(DraftAttentionBatchParams) == 28 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "Draft attention parameters are 44 bytes on both sides");

struct DraftContextParams {
  uint32_t tokens;
  uint32_t start_position;
};

static_assert(sizeof(DraftContextParams) == 8,
              "Draft context prefill parameters are 8 bytes on both sides");

struct DraftContextBatchParams {
  uint32_t start_position[RICHENGINE_MAXIMUM_BATCH_WIDTH];
  // The lanes' packed query-row stride: the draft's trained-block depth
  // (draft.queryRows()), at most RICHENGINE_DRAFT_QUERY_ROWS.
  uint32_t query_rows;
};

static_assert(sizeof(DraftContextBatchParams) == 4 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "Draft context commit parameters are 20 bytes on both sides");

struct DraftAneShadowPrefillParams {
  uint32_t tokens;
  uint32_t start_position;
  // Artifact shadow-ring slots per KV head. The source remains the runtime's
  // wider physical ring; positions are modulo each width independently.
  uint32_t shadow_modulus;
};

static_assert(sizeof(DraftAneShadowPrefillParams) == 12,
              "Draft ANE shadow prefill parameters are 12 bytes on both sides");

struct DraftAneShadowCommitParams {
  uint32_t start_position[RICHENGINE_MAXIMUM_BATCH_WIDTH];
  uint32_t query_rows;
  uint32_t shadow_modulus;
};

static_assert(sizeof(DraftAneShadowCommitParams) == 8 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "Draft ANE shadow commit parameters are 24 bytes on both sides");

struct DraftAneMaskParams {
  // Physical ring slots per KV head, the effective attention window and the
  // batch width. cache_length is the next query row's logical position: the
  // committed context occupies [length - (window - 1), length).
  uint32_t ring_modulus;
  uint32_t window;
  uint32_t lanes;
  // Nonzero reads cache_length from the bound DecodeStepPackLane block.
  uint32_t device_pack;
  uint32_t cache_length[RICHENGINE_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DraftAneMaskParams) == 16 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "Draft ANE mask parameters are 32 bytes on both sides");

struct DraftAneShadowRebuildParams {
  // Elements of one lane's K or V ring of one layer.
  uint32_t elements_per_lane;
  uint32_t lanes;
};

static_assert(sizeof(DraftAneShadowRebuildParams) == 8,
              "Draft ANE shadow rebuild parameters are 8 bytes on both sides");
