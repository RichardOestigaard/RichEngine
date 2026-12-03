#pragma once

#include "DFlashDraft.hpp"
#include "DraftRuntime.hpp"
#include "Model.hpp"
#include "StateLayout.hpp"
#include "WeightImages.hpp"
#include "WeightStore.hpp"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

namespace richengine::model {

// The dynamic convolutions of every DFlash2 draft layer, as the draft
// kernels run them (decode/draft.metal): two taps, a row and the one before
// it, each with one dynamic weight per group of 16 channels.
inline constexpr uint32_t kDraftConvolutionGroup = 16;
inline constexpr uint32_t kDraftConvolutionTaps = 2;

struct DFlashDraftLayerWeights final {
  ops::NormWeights inputNorm;
  metal::MetalBuffer attentionConvolution;
  ops::Projection attentionDynamic;
  ops::Projection qkvProjection;
  metal::MetalBuffer queryNorm;
  metal::MetalBuffer keyNorm;
  ops::Projection outputProjection;
  // Per-query-head attention-sink logits, empty for DFlash2 checkpoints that
  // do not train them; LiLiCorr does.
  metal::MetalBuffer attentionSinks;
  ops::NormWeights postAttentionNorm;
  metal::MetalBuffer mlpConvolution;
  ops::Projection mlpDynamic;
  ops::Projection gateProjection;
  ops::Projection upProjection;
  ops::Projection downProjection;
};

// LiLiCorr's scorer tensors, kept in their GGUF row order. The f32 matrices
// are raw fp32 rows; the nvfp4 matrices are raw block_nvfp4 rows and carry
// their tensor-global scale separately.
struct LiLiCorrScorerLayerWeights final {
  metal::MetalBuffer attentionNorm;
  metal::MetalBuffer attentionIn;
  metal::MetalBuffer attentionInBias;
  metal::MetalBuffer attentionOut;
  metal::MetalBuffer attentionOutBias;
  metal::MetalBuffer mlpNorm;
  metal::MetalBuffer mlpUp;
  metal::MetalBuffer mlpUpBias;
  metal::MetalBuffer mlpDown;
  metal::MetalBuffer mlpDownBias;
  float attentionOutScale = 1.0F;
  float mlpUpScale = 1.0F;
  float mlpDownScale = 1.0F;
};

struct LiLiCorrScorerWeights final {
  metal::MetalBuffer tokenProjection;
  metal::MetalBuffer tokenBias;
  metal::MetalBuffer passProjection;
  metal::MetalBuffer passBias;
  metal::MetalBuffer contextProjection;
  metal::MetalBuffer contextBias;
  metal::MetalBuffer featureNorm;
  metal::MetalBuffer featureNormBias;
  metal::MetalBuffer featureUp;
  metal::MetalBuffer featureUpBias;
  metal::MetalBuffer featureDown;
  metal::MetalBuffer featureDownBias;
  metal::MetalBuffer slotEmbedding;
  metal::MetalBuffer rankEmbedding;
  metal::MetalBuffer attentionBias;
  metal::MetalBuffer outputNorm;
  metal::MetalBuffer anchorNorm;
  metal::MetalBuffer factorInput;
  metal::MetalBuffer factorInputBias;
  metal::MetalBuffer outHead;
  metal::MetalBuffer outHeadBias;
  metal::MetalBuffer inHead;
  metal::MetalBuffer inHeadBias;
  metal::MetalBuffer anchorOutHead;
  metal::MetalBuffer anchorOutHeadBias;
  std::vector<LiLiCorrScorerLayerWeights> layers;
  float tokenScale = 1.0F;
  float passScale = 1.0F;
  float contextScale = 1.0F;
  float vectorEpsilon = 1e-4F;
  float logitScale = 8.0F;
  float rmsEpsilon = 1e-6F;
  bool present = false;
};

struct DFlashDraftWeights final {
  DFlashDraftLayout layout;
  std::vector<DFlashDraftLayerWeights> layers;
  ops::Projection contextProjection;
  ops::NormWeights hiddenNorm;
  ops::NormWeights finalNorm;
  ops::Projection selectorProjection;
  metal::MetalBuffer predecessorCodebook;
  metal::MetalBuffer successorCodebook;
  // Optional DMTP row-1 conditioner tensors, bf16 exactly as the checkpoint
  // stores them. linearFc is [hidden][2*hidden] row-major.
  metal::MetalBuffer dmtpConditionerLinear;
  metal::MetalBuffer dmtpConditionerNorm1;
  metal::MetalBuffer dmtpConditionerNorm2;
  bool dmtpConditioner = false;
  LiLiCorrScorerWeights lilicorr;
  std::vector<WeightFileRecord> files;
  uint64_t actualAllocatedBytes = 0;
};

inline constexpr std::string_view kDFlashLayerMagic = "MDFD0004";

// An RichEngine package's draft files: layer-<N>.bin and model.bin.
struct PackedDraftFiles final {
  WeightImages &images;
  std::filesystem::path directory;
  const DFlashDraftLayout &layout;
  [[nodiscard]] WeightFile layer(uint32_t index) const;
  [[nodiscard]] WeightFile model() const;
};

class DraftCheckpointLoader;

// The files a draft is read from: a package's packed files, or the images
// DraftCheckpointLoader writes from a DFlash2 checkpoint.
using DraftFiles = std::variant<PackedDraftFiles, std::reference_wrapper<DraftCheckpointLoader>>;

[[nodiscard]] DFlashDraftWeights
loadDFlashDraftWeights(metal::MetalBackend &backend, const DraftFiles &files,
                       DFlashDraftLayout layout);

// Builds the draft layer graph and its proposal selection
// (ops::DraftSelector) from packed buffers and persistent context; the
// target's sampling and acceptance policy remain outside the model.
class DFlashDraft : public DraftRuntime {
public:
  DFlashDraft(const DFlashDraftWeights &weights, metal::MetalBackend &backend,
               const ops::ExecutionPlans &operators);

  void addContextPrefill(metal::CommandGraph &graph,
                         DFlashPrefillBuffers buffers, uint32_t rows,
                         std::span<const DFlashPrefillSpan> spans) const override;

  // `devicePack` binds the committed step's DecodeStepPackLane block: the
  // attention splits read each lane's cache length from it, which the
  // GPU-chained predraft needs — the encode cannot know them.
  void addDecode(metal::CommandGraph &graph, DFlashDecodeBuffers buffers,
                 const ops::Projection &vocabularyProjection,
                 std::span<const uint32_t> cacheLengths,
                 const metal::MetalBuffer &devicePack,
                 std::span<const uint32_t> passLimits) const override;
  // treeMask marks greedy, unconstrained lanes whose selector emits sibling
  // leaves for tree verification; 0 selects the chain-only pipeline.
  void addSelection(metal::CommandGraph &graph,
                    const ops::DraftSelectorBuffers &buffers,
                    std::span<const uint32_t> anchors,
                    std::span<const ops::SamplingPolicy> policies,
                    uint32_t treeMask) const override;
  void addContextCommit(metal::CommandGraph &graph,
                        DFlashContextBuffers buffers,
                        std::span<const uint32_t> startPositions) const override;
  [[nodiscard]] DraftKind draftKind() const noexcept override {
    return DraftKind::DFlashTwo;
  }
  [[nodiscard]] bool chainable() const noexcept override { return true; }

private:
  const DFlashDraftWeights &weights_;
  metal::MetalBackend &backend_;
  const ops::ExecutionPlans &operators_;
  ops::DraftSelector selector_;
  // The layout's pool-selector flag with RICHENGINE_DFLASH_POOL's override
  // folded in ("0" forces the merged-16 walk, "1" forces the pool walk).
  const bool poolSelector_;
  // Each layer's key and value rows of its QKV projection, views of its
  // planes, which the context writers project with.
  std::vector<ops::Projection> contextKvProjections_;
};

} // namespace richengine::model
