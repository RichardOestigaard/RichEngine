#pragma once

// Qwen4-35B-A3B's embedded MTP draft (blk.40 + nextn tensors of the target
// GGUF): one hyper-connected dense-attention/MoE decoder layer over the
// target's captured four-stream residual, chained one pass per proposal.
// Its persistent state is the one-layer draft K/V ring whose slot s holds
// the pair (target streams at s, embedding of x_{s+1}).

#include "model/DFlashDraft.hpp"
#include "model/DraftRuntime.hpp"
#include "model/GgufTarget.hpp"
#include "model/Qwen4Exp.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <vector>

namespace richengine::model {

struct Qwen4MtpDraftWeights final {
  DFlashDraftLayout layout;
  ops::NormWeights enorm;
  ops::NormWeights hnorm;
  ops::Projection ehProjection;
  Qwen4HyperWeights attentionHyper;
  ops::Projection queryProjection;
  ops::Projection keyProjection;
  ops::Projection valueProjection;
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
  ops::Projection outputProjection;
  Qwen4HyperWeights ffnHyper;
  ops::MoeWeights moe;
  Qwen4HyperWeights hcHead;
  ops::EmbeddingWeights tokenEmbedding;
  ops::MoeShape moeShape{};
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

[[nodiscard]] Qwen4MtpDraftWeights
loadQwen4MtpDraftWeights(metal::MetalBackend &backend,
                         const DFlashDraftLayout &layout, WeightFile mtp,
                         const Qwen4ExpWeights &target,
                         uint64_t allocationBaseline);

class Qwen4MtpDraft final : public DraftRuntime {
public:
  Qwen4MtpDraft(Qwen4MtpDraftWeights weights, metal::MetalBackend &backend,
                const ops::ExecutionPlans &operators);
  [[nodiscard]] const Qwen4MtpDraftWeights &weights() const noexcept {
    return weights_;
  }

  void addDecode(metal::CommandGraph &graph, DFlashDecodeBuffers buffers,
                 const ops::Projection &vocabularyProjection,
                 std::span<const uint32_t> cacheLengths,
                 const metal::MetalBuffer &devicePack,
                 std::span<const uint32_t> passLimits) const override;
  void addSelection(metal::CommandGraph &graph,
                    const ops::DraftSelectorBuffers &buffers,
                    std::span<const uint32_t> anchors,
                    std::span<const ops::SamplingPolicy> policies,
                    uint32_t treeMask) const override;
  void addContextCommit(metal::CommandGraph &graph,
                        DFlashContextBuffers buffers,
                        std::span<const uint32_t> startPositions) const override;
  void addContextPrefill(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers, uint32_t capturedRows,
                         std::span<const DFlashPrefillSpan> spans) const override;
  [[nodiscard]] DraftKind draftKind() const noexcept override {
    return DraftKind::Mtp;
  }

private:
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  Qwen4MtpDraftWeights weights_;
  ops::HyperShape hyperShape_{};
};

} // namespace richengine::model
