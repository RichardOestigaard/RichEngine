#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"

#include <cstdint>
#include <span>

namespace richengine::ops {

// The compiled kernels a model's draft binds. The family maker declares the
// pair on its DFlashDraftLayout (the ops/draft_cores/ files name each head
// geometry's kernels); the plan validates the declared geometry rather than
// inferring a kernel from it, so an unmatched shape fails instead of
// silently binding another model's kernels.
enum class DraftHeadCore : uint8_t {
  Unspecified,
  Q32K8D128,
  Q16K2D128,
  Q32K8D64Interleaved,
  Q8K2D256,
  // 32 query heads over 2 KV heads of 128 (Nemotron-3.5-Lightning's DSpark
  // draft): sixteen-head KV groups tile as two M=64 head subtiles, and its
  // reduce optionally binds a per-head attention-sink bias.
  Q32K2D128,
};
enum class DraftContextCore : uint8_t {
  Unspecified,
  Hidden5120,
  Hidden2048,
  Hidden4096,
  Hidden2560,
  Plain5120,
  Plain4096,
  Plain2816,
  Plain2048,
  Plain2688,
};

struct DraftAttentionShape final {
  uint32_t hiddenSize = 0;
  uint32_t dynamicSize = 0;
  uint32_t qkvSize = 0;
  uint32_t attentionSize = 0;
  uint32_t queryHeads = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  // Nonzero selects the interleaved (GPT-J) rotary pairing over the default
  // half-split one (a DSpark draft's rope_is_neox_style = false).
  uint32_t ropeInterleaved = 0;
  // The draft's declared sliding_window clamped to the ring capacity: how far
  // back its attention reads, independent of the ring's physical size.
  uint32_t slidingWindow = 0;
  // The maker-declared kernel bindings (see above). Unspecified is rejected
  // at plan time.
  DraftHeadCore headCore = DraftHeadCore::Unspecified;
  DraftContextCore contextCore = DraftContextCore::Unspecified;

  bool operator==(const DraftAttentionShape &) const = default;
};

struct DraftAttentionWorkspace final {
  uint64_t convolutionBytes = 0;
  uint64_t qkvBytes = 0;
  uint64_t groupedQueriesBytes = 0;
  uint64_t queryKeysBytes = 0;
  uint64_t queryValuesBytes = 0;
};

// Constructed only by DraftAttention::plan so the shape, physical rows and
// workspace cannot disagree. The grouped-queries tensor also carries the
// split partials of the attention core behind the query rows, so the core
// needs no device scratch beyond these tensors.
class DraftAttentionPlan final {
public:
  [[nodiscard]] DraftAttentionShape shape() const noexcept { return shape_; }
  [[nodiscard]] uint32_t lanes() const noexcept { return lanes_; }
  // The lanes' packed query-row stride: the draft's trained-block depth
  // (draft.queryRows()), at most RICHENGINE_DRAFT_QUERY_ROWS.
  [[nodiscard]] uint32_t rows() const noexcept { return rows_; }
  [[nodiscard]] DraftAttentionWorkspace workspace() const noexcept;

private:
  DraftAttentionPlan(DraftAttentionShape shape, uint32_t lanes, uint32_t rows)
      : shape_(shape), lanes_(lanes), rows_(rows) {}

  DraftAttentionShape shape_;
  uint32_t lanes_;
  uint32_t rows_;

  friend class DraftAttention;
};

enum class DraftConvolutionStage : uint8_t { Prepare, Residual };

struct DraftConvolutionBuffers final {
  metal::MetalBuffer input;
  metal::MetalBuffer dynamic;
  metal::MetalBuffer weights;
  metal::MetalBuffer residual;
  metal::MetalBuffer output;
};

struct DraftPrepareBuffers final {
  metal::MetalBuffer qkv;
  metal::MetalBuffer groupedQueries;
  metal::MetalBuffer queryNorm;
  metal::MetalBuffer keyNorm;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
};

struct DraftAneInputBuffers final {
  // bf16 embedded rows and fp32 rope tables produced by the ordinary draft
  // embedding/rope dispatches.
  metal::MetalBuffer sourceEmbedded;
  metal::MetalBuffer sourceRopeCos;
  metal::MetalBuffer sourceRopeSin;
  // fp16 fixed-shape artifact inputs owned by model::ane::DSparkMemory.
  metal::MetalBuffer embedded;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer contextMask;
  metal::MetalBuffer blockMask;
  // Optional DecodeStepPackLane block for device-resolved cache lengths.
  metal::MetalBuffer devicePack;
};

struct DraftDecodeAttentionBuffers final {
  metal::MetalBuffer groupedQueries;
  std::span<const metal::MetalBuffer> persistentKeys;
  std::span<const metal::MetalBuffer> persistentValues;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
  // An optional per-head attention-sink bias ([queryHeads] bf16) bound per
  // layer: the sink's exp joins each row's softmax denominator with no K/V
  // row (GPT-OSS style). Only the Q32K2D128 head core's reduce declares the
  // binding; other cores reject a non-empty buffer.
  metal::MetalBuffer attentionSinks;
};

class DraftAttention final {
public:
  [[nodiscard]] static DraftAttentionPlan plan(DraftAttentionShape shape,
                                               uint32_t lanes,
                                               uint32_t queryRows =
                                                   RICHENGINE_DRAFT_QUERY_ROWS);

  static void addConvolution(metal::CommandGraph &graph,
                             DraftConvolutionBuffers buffers,
                             const DraftAttentionPlan &plan,
                             DraftConvolutionStage stage);
  static void addPrepare(metal::CommandGraph &graph,
                         DraftPrepareBuffers buffers,
                         const DraftAttentionPlan &plan);
  // `causal` masks the eight current rows to the block rows up to each
  // query's position (a plain DFlash draft's sliding layers); the DFlash2
  // blocks attend bidirectionally. `devicePack` binds the step's
  // DecodeStepPackLane block: the split kernel reads each lane's cache
  // length from it instead of `cacheLengths` (the GPU-chained predraft,
  // whose positions the encode cannot know). cacheLengths still sizes
  // the batch.
  static void addDecode(metal::CommandGraph &graph,
                        DraftDecodeAttentionBuffers buffers,
                        std::span<const uint32_t> cacheLengths,
                        const DraftAttentionPlan &plan, bool causal = false,
                        const metal::MetalBuffer &devicePack = {});
  // output = input + residual over the plan's rows: the plain draft's
  // residual adds, which the DFlash2 convolutions fold in.
  static void addResidual(metal::CommandGraph &graph,
                          metal::MetalBuffer input,
                          metal::MetalBuffer residual,
                          metal::MetalBuffer output,
                          const DraftAttentionPlan &plan);
  // The split/reduce core writes the normalized rows in the output
  // projection's [row][head][dim] order; no reorder pass follows it.

  // The context writers. A row of contextKv holds its keys, then its values
  // (kvHeads * headDimension each); its normalized, rotated keys and its
  // values go to its position's slot of the ring.
  static void addContextPrefill(
      metal::CommandGraph &graph, metal::MetalBuffer contextKv,
      metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
      metal::MetalBuffer ropeSin, metal::MetalBuffer keys,
      metal::MetalBuffer values, uint32_t tokens, uint32_t startPosition,
      DraftAttentionShape shape);
  static void addContextCommit(
      metal::CommandGraph &graph, metal::MetalBuffer contextKv,
      metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
      metal::MetalBuffer ropeSin,
      std::span<const metal::MetalBuffer> persistentKeys,
      std::span<const metal::MetalBuffer> persistentValues,
      metal::MetalBuffer retainedCounts,
      std::span<const uint32_t> startPositions, DraftAttentionShape shape,
      uint32_t queryRows = RICHENGINE_DRAFT_QUERY_ROWS);

  // Writes the fp16 embedded, RoPE and mask inputs of an ANE DSpark
  // evaluation from the GPU draft's decode tensors. cacheLengths is host
  // authoritative unless devicePack is bound, matching addDecode.
  static void addAneInputConversion(
      metal::CommandGraph &graph, DraftAneInputBuffers buffers,
      DraftAttentionShape shape, uint32_t lanes, uint32_t queryRows,
      uint32_t ringModulus, std::span<const uint32_t> cacheLengths);

  // fp16 shadow-ring maintenance for the ANE DSpark backbone. These copy
  // only the rows a prefill or decode commit just wrote. The source rings use
  // the runtime's physical capacity, while shadowModulus is the artifact's
  // potentially compacted ring width. Positions are written modulo each width;
  // rope already carries absolute position, so ring order is only a mask index.
  static void addAneShadowPrefill(
      metal::CommandGraph &graph, metal::MetalBuffer keys,
      metal::MetalBuffer values, metal::MetalBuffer shadowKeys,
      metal::MetalBuffer shadowValues, uint32_t tokens,
      uint32_t startPosition, DraftAttentionShape shape,
      uint32_t shadowModulus);
  static void addAneShadowCommit(
      metal::CommandGraph &graph,
      std::span<const metal::MetalBuffer> persistentKeys,
      std::span<const metal::MetalBuffer> persistentValues,
      metal::MetalBuffer shadowKeys, metal::MetalBuffer shadowValues,
      metal::MetalBuffer retainedCounts,
      std::span<const uint32_t> startPositions, DraftAttentionShape shape,
      uint32_t shadowModulus,
      uint32_t queryRows = RICHENGINE_DRAFT_QUERY_ROWS);

  // Converts every element of one layer's per-lane rings. Used only when a
  // lane's derived shadow state is dirty; steady decode uses the row updates
  // above instead.
  static void addAneShadowRebuild(
      metal::CommandGraph &graph,
      std::span<const metal::MetalBuffer> persistentKeys,
      std::span<const metal::MetalBuffer> persistentValues,
      metal::MetalBuffer shadowKeys, metal::MetalBuffer shadowValues,
      uint32_t lanes, DraftAttentionShape shape, uint32_t shadowModulus);
};

} // namespace richengine::ops
