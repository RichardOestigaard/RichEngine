#pragma once

// The decode lane's packed scratch layout and its allocation owner.

#include "model/RuntimeGeometry.hpp"

#include "Checked.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/ExecutionPlans.hpp"

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace richengine::model {

enum class DecodeTensor : uint32_t {
  Hidden0,
  Hidden1,
  InputTokens,
  Normalized,
  GdnHidden,
  GdnOutput,
  Intermediate,
  FullPacked,
  FullQueries,
  AttentionPartials,
  AttentionStatistics,
  FullAttention,
  AttentionHidden,
  AttentionOutput,
  Positions,
  DraftPositions,
  RopeCos,
  RopeSin,
  ContextProjected,
  ContextHidden,
  ContextKv,
  CapturedTargetHidden,
  DraftQueryKeys,
  DraftQueryValues,
  DraftRopeCos,
  DraftRopeSin,
  FinalHidden,
  Logits,
  ArgmaxValues,
  ArgmaxIndices,
  // The fused greedy head's per-(selected row, 128-column tile) argmax
  // partials; sized rows * ceil(vocabulary / 128) each. Empty when the model
  // never takes the fused path.
  HeadArgmaxValues,
  HeadArgmaxIndices,
  TargetPartialMasses,
  TargetVocabularyRows,
  TargetVocabularyRanges,
  TargetVocabularyArrivals,
  SamplingUniforms,
  ConstraintMasks,
  OutputTokens,
  RetainedCount,
  AcceptedCount,
  DraftInputTokens,
  DraftHidden0,
  DraftHidden1,
  DraftNormalized,
  DraftDynamic,
  DraftConvolved,
  DraftProposalQkv,
  DraftAttention,
  DraftProjected,
  DraftResidual,
  DraftIntermediate,
  DraftFinalHidden,
  SelectorHidden,
  Candidates,
  Unary,
  TopPartialIds,
  TopPartialValues,
  ProposalProbs,
  ProposedTokens,
  // Verify-tree tables (draft_select_tree): packed node descriptors, node
  // tokens and node counts, RICHENGINE_TREE_VERIFY_NODES-stride per lane.
  TreeNodes,
  TreeTokens,
  TreeCounts,
  // Tree-verify operands (verify_input_tree_tokens/decode_accept_tree): one
  // ancestor bitmask per node, the retained path's DFS row indices, the
  // per-node argmax selections and the path-gathered captured hidden rows.
  TreeMasks,
  RetainedPath,
  TreeSelected,
  CapturedPath,
  // The alternate-geometry layers' rope tables (Gemma's globals).
  RopeCosAlt,
  RopeSinAlt,
  // Gemma's per-lane post-attention residual and the zeroed rows its routed
  // MoE combine adds to (memset once at arena creation).
  GemmaResidual,
  ZeroResidual,
  PageTable,
  // Parallel packed sliding-window unit table, indexed by state lane like
  // PageTable. Empty for linear KV storage.
  WindowPageTable,
  // Indexed by state lane, like PageTable: a penalized request's penalty
  // words (ops::Sampling::rebuildPenaltyWords).
  PenaltyState,
  // GPU-DFA constrained decode (kernels/decode/dfa.metal): one u32
  // automaton state per state lane, indexed like PenaltyState — the state
  // the lane's pending anchor walks from.
  DfaState,
  // Per dispatch lane, the automaton state behind each of the
  // kDecodeRows + 1 mask rows, written by decode_dfa_chain for
  // decode_dfa_mask.
  DfaRowStates,
  // Per dispatch lane, kDecodeRows + 1 rows of vocabulary int16 next-states
  // written by decode_dfa_mask (-1 = not admitted) and read by the selection
  // kernels in place of a constraint bitmask on dfaLanes lanes.
  DfaNextStates,
  // Per state lane, the next round's forced-token span the commit-stage
  // decode_dfa_forced_* kernels derive (metal/abi/Dfa.h DfaForcedSpan).
  DfaForced,
  // Per dispatch lane, one u32 truncation row written by
  // decode_dfa_truncate: the correction row of a greedy Full-mode DFA
  // lane's round, read by the indexed mask, correction argmax and
  // acceptance dispatches of the same commit.
  DfaTrunc,
  // The lanes' verify rows (ops::DraftSelector::addVerifyRows), a uint32 per
  // lane; a sparse-MoE target's verify steps route them alone, and
  // acceptance retains at most that many tokens.
  VerifyRows,
  // fp32 per lane per proposal position: the draft selector's per-position
  // confidence, which the verify-row budget's acceptance model reads
  // (model::VerifyBudget).
  VerifyConfidence,
  VerifyPackedBase,
  VerifyMixedBase,
  VerifyDecayBase,
  VerifyBetaBase,
  ChunkKeysBase,
  ChunkValuesBase,
  // A lane's pages' block index: an entry per logical page, the RichKvPage
  // of the index plane (PageStorage::writeIndexEntries). Allocated only
  // when the kv layout has an index plane (qwen4exp's QSA).
  IndexTable,
  // A verify lane's pleNgram - 1 prior tokens, the PLE hash's tail inputs
  // (qwen4exp; addVerifyInput's trailing argument). 0 bytes elsewhere.
  PlePriorTokens,
  // The maxwell-moe MTP draft's per-lane pass scratch and stream anchor
  // (model/MaxwellMtpDraft.cpp): the fp32 chained stream state, the fused
  // eh operand rows and projection output, the mHC fp32 planes, the
  // layer's ordinary bf16 rows and the pass token; the anchor the next
  // pass 0 reads, one 8192-wide bf16 row per state lane; and the context
  // commit's lanes*verifyRows row scratch. All zero-sized unless the
  // draft is DraftKind::Mtp.
  MtpStreams,
  MtpEh,
  MtpEhOut,
  MtpPlane,
  MtpMappings,
  MtpHeadWeights,
  MtpEmbed,
  MtpEmbedNormed,
  MtpAggregate,
  MtpNormed,
  MtpQueries,
  MtpKeys,
  MtpValues,
  MtpAttention,
  MtpBranch,
  MtpShared,
  MtpIntermediate,
  MtpHead,
  MtpLogits,
  MtpTokenIn,
  // The nemotron MTP draft's sigmoid-MoE scratch: the nmtp_moe_route
  // records (16 u32 per row) and the down pass's fp32 per-slot partials
  // ([topK + 1][hidden] per row). Zero-sized on maxwell.
  MtpMoeRoutes,
  MtpMoePartials,
  MtpAnchor,
  MtpCtxStreams,
  MtpCtxEh,
  MtpCtxEhOut,
  MtpCtxPlane,
  MtpCtxMappings,
  MtpCtxEmbed,
  MtpCtxEmbedNormed,
  MtpCtxKeys,
  MtpCtxValues,
  MtpQwenZeros,
  MtpQwenHyperNormalized,
  MtpQwenHyperLow,
  MtpQwenHyperGate,
  MtpQwenHyperWeights,
  MtpCtxQwenHyperNormalized,
  MtpCtxQwenHyperLow,
  MtpCtxQwenHyperGate,
  MtpCtxQwenHyperWeights,
  // Bolt's LatentMoE rows: the latent-down rows, the experts' latent
  // combine and the immutable zero residual it reads. Zero-sized elsewhere.
  MoeLatentRows,
  MoeLatentOutput,
  MoeZeroLatent,
  // LiLiCorr's per-dispatch-lane scorer image and the per-state-lane
  // context anchor row the next block consumes. Zero-sized elsewhere.
  LiLiCorrScratch,
  LiLiCorrAnchor,
  // One tensor per ops::kMoeScratchFields entry, in its order (moeScratchTensor).
  MoeScratch,
  MoeScratchLast = MoeScratch + ops::kMoeScratchFields.size() - 1,
  Count,
};

constexpr uint32_t decodeTensorCount =
    static_cast<uint32_t>(DecodeTensor::Count);

constexpr bool isGdnLayerTensor(DecodeTensor tensor) noexcept {
  return tensor == DecodeTensor::VerifyPackedBase ||
         tensor == DecodeTensor::VerifyMixedBase ||
         tensor == DecodeTensor::VerifyDecayBase ||
         tensor == DecodeTensor::VerifyBetaBase;
}

constexpr bool isAttentionLayerTensor(DecodeTensor tensor) noexcept {
  return tensor == DecodeTensor::ChunkKeysBase ||
         tensor == DecodeTensor::ChunkValuesBase;
}

constexpr bool isLayerMajorTensor(DecodeTensor tensor) noexcept {
  return isGdnLayerTensor(tensor) || isAttentionLayerTensor(tensor);
}

[[nodiscard]] std::array<uint64_t, decodeTensorCount>
decodeTensorBytes(const RuntimeGeometry &geometry,
                  const ops::ExecutionPlans &operators);
// A decode tensor is one packed M32 allocation.  B1/B2/B3/B4 are prefixes
// containing 8/16/24/32 rows. Lanes are never separated by arena-alignment
// holes; only whole tensor boundaries are aligned.
[[nodiscard]] uint64_t decodeArenaBaseBytes(const RuntimeGeometry &geometry,
                                            const ops::ExecutionPlans &operators);
[[nodiscard]] uint64_t plannedDecodeBytes(const RuntimeGeometry &geometry,
                                          const ops::ExecutionPlans &operators);

class DecodeArena final {
public:
  DecodeArena(metal::MetalBackend &backend, RuntimeGeometry geometry,
               const ops::ExecutionPlans &operators)
      : backend_(backend), geometry_(std::move(geometry)) {
    const uint64_t baseBytes = decodeArenaBaseBytes(geometry_, operators);
    auto sizes = decodeTensorBytes(geometry_, operators);
    base_ = backend_.allocateBuffer(baseBytes, metal::BufferStorage::Shared,
                                    "shared-decode");
    uint64_t cursor = 0;
    for (uint32_t tensor = 0; tensor < sizes.size(); ++tensor) {
      uint64_t stride = sizes[tensor];
      offsets_[tensor] = cursor;
      sizes_[tensor] = sizes[tensor];
      const DecodeTensor kind = static_cast<DecodeTensor>(tensor);
      if (sizes[tensor] && !isLayerMajorTensor(kind)) {
        for (uint32_t lane = 0; lane < kLaneCount; ++lane) {
          tensors_[lane][tensor] = backend_.view(
              base_, cursor + uint64_t{lane} * stride, sizes[tensor]);
        }
        for (uint32_t lanes = 1; lanes <= kLaneCount; ++lanes) {
          slices_[lanes - 1][tensor] = backend_.view(
              base_, cursor, uint64_t{lanes} * stride);
        }
      }
      cursor +=
          alignUp(checkedMultiply(stride, kLaneCount, "decode tensor"));
    }
    if (cursor != baseBytes)
      throw std::logic_error("decode arena mismatch");
    // Sampled rows' draws return their arrival counts to zero; they start
    // there.
    const metal::MetalBuffer arrivals =
        packed(DecodeTensor::TargetVocabularyArrivals, kLaneCount);
    std::memset(arrivals.contents(), 0, arrivals.sizeBytes());
    // Forced spans start empty: a count is only ever produced by a commit's
    // forced kernels.
    if (const metal::MetalBuffer forced =
            packed(DecodeTensor::DfaForced, kLaneCount))
      std::memset(forced.contents(), 0, forced.sizeBytes());
    // Gemma's MoE combine residual: zeroed once at arena creation.
    if (const metal::MetalBuffer zero =
            packed(DecodeTensor::ZeroResidual, kLaneCount))
      std::memset(zero.contents(), 0, zero.sizeBytes());
    // Bolt's latent combine residual: zeroed once here and never mutated
    // (moe_combine reads residual only).
    if (const metal::MetalBuffer zero =
            packed(DecodeTensor::MoeZeroLatent, kLaneCount))
      std::memset(zero.contents(), 0, zero.sizeBytes());

    const uint64_t denseScratchBytes = gateScratchBytes(geometry_, operators);
    if (denseScratchBytes) {
      gateScratch_ = backend_.allocateBuffer(
          denseScratchBytes, metal::BufferStorage::Private, "gate-scratch");
    }
    // Each field exists only when some plan uses it (split-only plans have
    // partials and counters but no activation table).
    const auto linearSize = linearScratchSize(geometry_, operators);
    const auto allocate = [&](uint64_t bytes, metal::BufferStorage storage, const char *label) {
      return bytes ? backend_.allocateBuffer(bytes, storage, label) : metal::MetalBuffer{};
    };
    linearScratch_.input = allocate(linearSize.input, metal::BufferStorage::Private, "q4-input");
    linearScratch_.sums = allocate(linearSize.sums, metal::BufferStorage::Private, "q4-sums");
    linearScratch_.partials =
        allocate(linearSize.partials, metal::BufferStorage::Private, "q4-partials");
    linearScratch_.counters =
        allocate(linearSize.counters, metal::BufferStorage::Shared, "q4-counters");
    linearScratch_.rotated = allocate(linearSize.rotated, metal::BufferStorage::Private, "linear-rotated");
    linearScratch_.intermediate =
        allocate(linearSize.intermediate, metal::BufferStorage::Private, "q4-intermediate");
    if (linearSize.counters)
      std::memset(linearScratch_.counters.contents(), 0, linearSize.counters);
    bytes_ = plannedDecodeBytes(geometry_, operators);
  }

  [[nodiscard]] metal::MetalBuffer get(uint32_t lane, DecodeTensor tensor) const {
    if (lane >= kLaneCount)
      throw std::out_of_range("invalid decode lane");
    if (isLayerMajorTensor(tensor)) {
      throw std::logic_error(
          "layer-major decode scratch requires a layer view");
    }
    return tensors_[lane][static_cast<uint32_t>(tensor)];
  }

  // The first `lanes` lanes of `tensor`, a view built with the arena:
  // decode binds dozens of these, so none allocates or copies a view here.
  [[nodiscard]] const metal::MetalBuffer &packed(DecodeTensor tensor, uint32_t lanes) const {
    if (!lanes || lanes > kLaneCount)
      throw std::out_of_range("invalid packed decode width");
    if (isLayerMajorTensor(tensor)) {
      throw std::logic_error(
          "layer-major decode scratch requires a layer view");
    }
    return slices_[lanes - 1][static_cast<uint32_t>(tensor)];
  }

  [[nodiscard]] ops::MoeScratch moeScratch(uint32_t lanes) const {
    ops::MoeScratch scratch;
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      scratch.*ops::kMoeScratchFields[field].buffer =
          packed(moeScratchTensor<DecodeTensor>(field), lanes);
    return scratch;
  }

  [[nodiscard]] ops::LinearScratch linearScratch() const { return linearScratch_; }
  static ops::LinearScratchSize linearScratchSize(const RuntimeGeometry &geometry,
                                                 const ops::ExecutionPlans &operators);
  // The packed lanes a `lanes`-wide draft forward binds: its AF4-block
  // projections pad rows to the staged tile like the target's do, so an
  // affine target's decodeStorageLanes under-slices them (three lanes'
  // 24 rows stage a 32-row tile on MiniCPM5-2B/Qwen3.8-27B).
  static uint32_t draftStorageLanes(const RuntimeGeometry &geometry,
                                    const ops::ExecutionPlans &operators,
                                    uint32_t lanes);

  [[nodiscard]] metal::MetalBuffer gateScratch() const { return gateScratch_; }

  static uint64_t gateScratchBytes(const RuntimeGeometry &geometry,
                                  const ops::ExecutionPlans &operators) {
    // One private gate buffer is reused serially by the target dense FFN (when
    // present) and the always-dense DFlash draft. Sparse target FFNs use their
    // own route-major arena tensors, but must not remove the draft's scratch.
    // The draft's shared expert may carry either tile layout (MTP's GGUF
    // weights plan Block32) — hedge as linearScratchSize does.
    // A nemotron draft's weights are GGUF-block or float segments — no
    // affine projections exist to hedge (its 2688-wide hidden fails the
    // affine tile contract anyway).
    const bool nemotronDraft = geometry.target.mambaLayers != 0;
    const uint64_t draft =
        geometry.draft.kind == DraftKind::Null
            ? 0
            : std::max(
                  nemotronDraft
                      ? 0
                      : operators.gateUpWorkspace(
                            {geometry.draft.intermediateSize,
                             geometry.draft.hiddenSize,
                             ops::WeightLayout::Affine64}),
                  operators.gateUpWorkspace(
                      {geometry.draft.intermediateSize,
                       geometry.draft.hiddenSize,
                       ops::WeightLayout::Block32}));
    uint64_t target = 0;
    for (const auto &p : geometry.target.gateUpProjections)
      target = std::max(target, operators.gateUpWorkspace(p));
    return std::max(target, draft);
  }

  [[nodiscard]] metal::MetalBuffer gdnBatchSlice(DecodeTensor base, uint32_t gdnLayer,
                                          uint32_t lanes) const {
    const uint32_t layers = geometry_.target.stateLayout.layers;
    if (!lanes || lanes > kLaneCount || gdnLayer >= layers ||
        !isGdnLayerTensor(base))
      throw std::out_of_range("invalid batched GDN layer");
    return layerBatchSlice(base, layers, gdnLayer, lanes);
  }

  [[nodiscard]] metal::MetalBuffer gdnStorage(DecodeTensor base) const {
    if (!isGdnLayerTensor(base))
      throw std::invalid_argument("tensor is not GDN replay scratch");
    const uint32_t index = static_cast<uint32_t>(base);
    // A target without the tensor's field (an LFM2 target's decay/beta) has
    // a zero-sized entry; the unused binding is an empty buffer.
    if (!sizes_[index]) return {};
    return backend_.view(base_, offsets_[index], sizes_[index] * kLaneCount);
  }

  [[nodiscard]] metal::MetalBuffer attentionBatchSlice(DecodeTensor base,
                                                uint32_t attentionLayer,
                                                uint32_t lanes) const {
    const uint32_t layers = geometry_.target.kvLayout.attentionLayers;
    if (!lanes || lanes > kLaneCount || attentionLayer >= layers ||
        !isAttentionLayerTensor(base)) {
      throw std::out_of_range("invalid batched attention layer");
    }
    return layerBatchSlice(base, layers, attentionLayer, lanes);
  }

  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }

private:
  // A layer-major tensor holds one stride per lane for each of its `layers`
  // layers, layer by layer; the planner sized it as layers x stride, so the
  // stride is recovered here, not supplied.
  [[nodiscard]] metal::MetalBuffer layerBatchSlice(DecodeTensor base, uint32_t layers,
                                                   uint32_t layer, uint32_t lanes) const {
    const uint32_t index = static_cast<uint32_t>(base);
    if (!sizes_[index]) return {};
    const uint64_t stride = sizes_[index] / layers;
    return backend_.view(base_, offsets_[index] + uint64_t{layer} * kLaneCount * stride,
                         uint64_t{lanes} * stride);
  }

  metal::MetalBackend &backend_;
  RuntimeGeometry geometry_;
  metal::MetalBuffer base_;
  std::array<std::array<metal::MetalBuffer, decodeTensorCount>, kLaneCount> tensors_{};
  // slices_[lanes - 1][tensor]: packed()'s prebuilt width views, empty for
  // an unused tensor.
  std::array<std::array<metal::MetalBuffer, decodeTensorCount>, kLaneCount> slices_{};
  std::array<uint64_t, decodeTensorCount> offsets_{};
  std::array<uint64_t, decodeTensorCount> sizes_{};
  metal::MetalBuffer gateScratch_;
  ops::LinearScratch linearScratch_;
  uint64_t bytes_ = 0;
};

} // namespace richengine::model
