#pragma once

// The runtime's model geometry and the scratch-layout helpers both arena
// domains share.

#include "model/DFlashDraft.hpp"
#include "model/Model.hpp"
#include "model/ModelFactory.hpp"
#include "ModelTuning.hpp"
#include "model/TargetModel.hpp"
#include "model/WeightLayout.hpp"

#include "metal/abi/Sampling.h"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <variant>

namespace richengine::model {

inline constexpr uint32_t kLaneCount = ExecutionLimits::maximumBatchWidth;
inline constexpr uint32_t kDecodeRows = ExecutionLimits::targetVerifyRows;
// Per-lane sampling uniforms handed to the sampler each cycle, in the
// layout of metal/abi/Sampling.h.
inline constexpr uint32_t kSamplingUniformCount = RICHENGINE_SAMPLING_UNIFORMS;
inline constexpr uint32_t kDraftProposalTokens = ExecutionLimits::draftProposalTokens;
inline constexpr uint32_t kPrefillRows = ExecutionLimits::prefillTokenBudget;
inline constexpr uint32_t kTileRows = kv::kPageTokens;
inline constexpr uint32_t kPackedAttentionRows =
    kPrefillRows + kLaneCount * (kTileRows - 1);
inline constexpr uint32_t kDraftCacheStride = ExecutionLimits::draftRingCapacity;
inline constexpr uint32_t kMaximumPageTableEntries =
    (kv::kMaximumPhysicalTokens + kv::kPageTokens - 1) / kv::kPageTokens;

struct RuntimeGeometry final {
  TargetModelGeometry target;
  DFlashDraftLayout draft;
  // The descriptor's runtime policy, copied here so the model's makers —
  // not type probes on the weight variants — own the switches below.
  ModelTuning tuning;
  // The steps of a prefill command: two halves of kPrefillRows for a dense
  // target, whose Neural Engine split pipelines a command's two steps
  // (ops::FfnSplit::firstStepRows); otherwise one. And the rows each step's
  // views of the step tensors begin after the one before's: a step tensor
  // holds prefillChunks * prefillChunkRows rows, the first step's view all
  // of them, so that a command of one step takes them all.
  uint32_t prefillChunks = 1, prefillChunkRows = kPrefillRows;

  [[nodiscard]] static RuntimeGeometry from(
      const ModelPackage &package, kv::Format format,
      const std::optional<kv::Layout> &storageKvLayout = std::nullopt) {
    RuntimeGeometry result;
    result.target = std::visit(
        [](const auto &weights) { return targetModelGeometry(weights); },
        package.target);
    result.target.kvLayout = storageKvLayout.value_or(package.targetKvLayout(format));
    // The descriptor's layout carries the declared DuoAttention policy
    // only; the resolved one (declared or RICHENGINE_DUO_OVERRIDE) lives on
    // duoAttention — the per-layer plans read it through kvLayout.duo.
    result.target.kvLayout.duo = result.target.duoAttention;
    // DuoAttention's kernels exist for int8/int4 pages only; on any other
    // KV format the policy drops to dense rather than fail the run.
    if (format != kv::Format::Int8 && format != kv::Format::Int4) {
      result.target.duoAttention = {};
      result.target.kvLayout.duo = {};
    }
    result.draft = std::visit(
        [](const auto &weights) { return weights.layout; }, package.draft);
    result.tuning = package.descriptor.tuning;
    // Two halves of a command's rows pipeline beside the Neural Engine's
    // evaluations; a MoE target's experts leave the split nothing to take.
    if (result.target.ffnKind != FfnKind::SparseMoe) {
      result.prefillChunks = 2;
      result.prefillChunkRows = kPrefillRows / 2;
    }
    // A Null draft carries a placeholder layout only: it never encodes, so
    // it needs no hidden/vocabulary agreement with the target. Real drafts
    // still require a valid ring layout and matching sizes.
    const bool nullDraft = result.draft.kind == DraftKind::Null;
    if (!result.target.valid() || !result.draft.stateLayout().valid() ||
        (!nullDraft &&
         (result.target.hiddenSize != result.draft.hiddenSize ||
          result.target.vocabularySize != result.draft.vocabularySize ||
          result.target.capturedHiddenSize() != result.draft.targetHiddenSize))) {
      throw std::invalid_argument("invalid model runtime geometry");
    }
    return result;
  }

  [[nodiscard]] uint32_t draftRotaryPairs() const noexcept {
    return draft.rotaryPairs ? draft.rotaryPairs
                             : draft.attentionHeadDimension / 2;
  }
  [[nodiscard]] uint32_t maskWords() const noexcept {
    return maskWordsPerToken(target.vocabularySize);
  }
  [[nodiscard]] uint32_t projectionSumsWidth() const noexcept {
    uint32_t maximumInput = std::max(
        {target.hiddenSize, target.attentionWidth,
         target.capturedHiddenSize(), target.ffnScratchWidth(),
         draft.targetHiddenSize, draft.hiddenSize,
         draft.intermediateSize});
    return (maximumInput + kQ4GroupElements - 1) / kQ4GroupElements;
  }
};

template <class T> constexpr uint64_t bytesFor(uint64_t elements) noexcept {
  return elements * sizeof(T);
}

// The arena tensor of MoE scratch field `field` (ops::kMoeScratchFields).
template <class Tensor>
constexpr Tensor moeScratchTensor(size_t field) noexcept {
  return static_cast<Tensor>(static_cast<uint32_t>(Tensor::MoeScratch) + field);
}

} // namespace richengine::model
