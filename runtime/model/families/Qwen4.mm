// The qwen4exp family's registry rows: Qwen3.8-Flash-Next (GGUF
// architecture qwen4exp, text model type qwen4_exp_text). The target
// loads from packed files only and its layer encoder throws named errors
// at the pieces whose kernels richengine does not have yet
// (model/Qwen4Exp.cpp).
#include "model/DescriptorChecks.hpp"
#include "model/ModelRegistry.hpp"
#include "model/TargetLayerEncoder.hpp"
#include "model/TargetLoader.hpp"
#include "model/TargetWeights.hpp"
#include "model/Qwen4Exp.hpp"

namespace richengine::model {
namespace {

// The family's real DFlash2 draft — incoai/Qwen3.8-Flash-Next-DFlash2:
// five sliding-attention layers over hidden 2560, the shared 32x8x128
// head pattern (fused QKV 6144, attention 4096), intermediate 7680,
// selector rank 256, block size 8 and a 640-wide dynamic convolution
// (hidden/4), bound to DraftContextCore::Hidden2560's compiled
// draft_conv_h2560 kernel. Its context projection reads the target
// layers 5, 15, 25, 35 and 45's stream-mean hidden captures —
// 5 x 2560 = 12800 wide — which Qwen4Exp.cpp's capture path already produces.
DFlashDraftLayout qwen4DraftLayout() {
  const TargetLayout target = qwen4ExpTargetLayout();
  DFlashDraftLayout layout;
  layout.kind = DraftKind::DFlashTwo;
  layout.layers = 5;
  layout.hiddenSize = 2560;
  layout.vocabularySize = target.vocabularySize;
  layout.dynamicSize = 640;
  layout.qkvSize = 6144;
  layout.attentionSize = 4096;
  layout.intermediateSize = 7680;
  layout.selectorRank = 256;
  layout.kvHeads = 8;
  layout.attentionHeadDimension = 128;
  layout.rotaryTheta = 10'000.0F;
  layout.blockSize = 8;
  layout.targetHiddenSize = target.capturedHiddenSize();
  layout.headCore = ops::DraftHeadCore::Q32K8D128;
  layout.contextCore = ops::DraftContextCore::Hidden2560;
  return layout;
}

// The Null fallback for an assembly that ships no draft/config.json: the
// n-gram predraft still proposes. A declared draft/config.json swaps in
// qwen4DraftLayout through acceptsDeclaredDraft.
DFlashDraftLayout qwen4DraftDefaults() {
  const TargetLayout target = qwen4ExpTargetLayout();
  DFlashDraftLayout layout;
  layout.kind = DraftKind::Null;
  layout.layers = 1;
  layout.hiddenSize = target.hiddenSize;
  layout.vocabularySize = target.vocabularySize;
  layout.dynamicSize = 0;
  layout.qkvSize = 6144;
  layout.attentionSize = 4096;
  layout.intermediateSize = 5120;
  layout.selectorRank = 0;
  layout.kvHeads = 8;
  layout.targetHiddenSize = target.capturedHiddenSize();
  layout.headCore = ops::DraftHeadCore::Q32K8D128;
  layout.contextCore = ops::DraftContextCore::Unspecified;
  return layout;
}

// Qwen4-35B-A3B's embedded MTP block (blk.40): one hyper-connected dense
// attention/MoE decoder layer chained for the proposals. dynamicSize carries
// the hyper rank, intermediateSize the shared expert width and
// targetHiddenSize the full stream capture width. This binding requires a
// GGUF with nextn_predict_layers=1; GGUFs without blk.40 fail image planning
// with the missing tensor's name.
DFlashDraftLayout qwen4Moe35DraftDefaults() {
  const TargetLayout target = qwen4Moe35TargetLayout();
  DFlashDraftLayout layout;
  layout.kind = DraftKind::Mtp;
  layout.layers = 1;
  layout.hiddenSize = target.hiddenSize;
  layout.vocabularySize = target.vocabularySize;
  layout.dynamicSize = target.hyperRank;
  layout.qkvSize = target.attentionWidth +
                   2 * target.attentionKvHeads * target.attentionHeadDimension;
  layout.attentionSize = target.attentionWidth;
  layout.intermediateSize = target.expertIntermediateSize;
  layout.selectorRank = 0;
  layout.kvHeads = target.attentionKvHeads;
  layout.attentionHeadDimension = target.attentionHeadDimension;
  layout.rotaryTheta = target.rotaryTheta;
  layout.rotaryPairs = target.rotaryPairs;
  layout.targetHiddenSize = target.capturedHiddenSize();
  layout.blockSize = ExecutionLimits::targetVerifyRows;
  // qwen4exp's GGUF norm epsilon; the constexpr target layout does not
  // carry the GGUF metadata value.
  layout.rmsEpsilon = 1e-6F;
  layout.headCore = ops::DraftHeadCore::Unspecified;
  layout.contextCore = ops::DraftContextCore::Unspecified;
  return layout;
}

// RadixArk's Qwen4-35B-A3B DFlash2 draft: five causal GQA layers over
// hidden 2048 (16 query heads on 2 KV heads of 128), 512-wide dynamic
// convolutions, selector rank 256 and the trained block-8 pathway. Its fc
// reads the five 2048-wide target taps (10,240 values) declared in the
// checkpoint; the declared-draft descriptor swap retargets the capture set.
DFlashDraftLayout qwen4Moe35DFlash2Layout() {
  DFlashDraftLayout layout;
  layout.kind = DraftKind::DFlashTwo;
  layout.causalLayers = 0x1F;
  layout.layers = 5;
  layout.hiddenSize = 2048;
  layout.vocabularySize = 248320;
  layout.dynamicSize = 512;
  layout.qkvSize = 2560;
  layout.attentionSize = 2048;
  layout.intermediateSize = 6144;
  layout.targetHiddenSize = 10240;
  layout.selectorRank = 256;
  layout.kvHeads = 2;
  layout.blockSize = 8;
  layout.headCore = ops::DraftHeadCore::Q16K2D128;
  layout.contextCore = ops::DraftContextCore::Hidden2048;
  return layout;
}

// The Qwen VL tower (the staged family manifest's vision block is the same
// tower the qwen3 families pack), its output the target's hidden.
ops::VisionLayout qwen4VisionLayout(uint32_t outputHiddenSize) {
  ops::VisionLayout vision;
  vision.depth = 27;
  vision.hiddenSize = 1152;
  vision.patchDimension = 1536;
  vision.intermediateSize = 4304;
  vision.paddedIntermediateSize = 4352;
  vision.mergedHiddenSize = 4608;
  vision.outputHiddenSize = outputHiddenSize;
  vision.heads = 16;
  vision.headDimension = 72;
  vision.positionGridSide = 48;
  vision.patchSize = 16;
  vision.spatialMerge = 2;
  return vision;
}

ModelDescriptor qwen4ExpDescriptor(std::string name) {
  ModelDescriptor descriptor =
      makeModelDescriptor(std::move(name), qwen4ExpTargetLayout(),
                          qwen4DraftDefaults(),
                          qwen4VisionLayout(qwen4ExpTargetLayout().hiddenSize));
  // Sustained 15G decode favored adaptive VerifyBudget row pricing over a
  // hard confidence cut: the hard prune discarded correct low-confidence
  // continuations on harder prompts. A 1.5 marginal-cost scale preserves the
  // budget's prompt adaptivity while pricing expert rows closer to measured
  // cost. Environment overrides remain authoritative.
  descriptor.tuning.verifyCostScale = 1.5;
  return descriptor;
}

ModelDescriptor qwen4Moe35Descriptor(std::string name) {
  const TargetLayout target = qwen4Moe35TargetLayout();
  ModelDescriptor descriptor =
      makeModelDescriptor(std::move(name), target, qwen4Moe35DraftDefaults(),
                          qwen4VisionLayout(target.hiddenSize));
  descriptor.tuning.verifyCostScale = 1.5;
  // With the MTP predraft adopted, n-gram lanes are otherwise never
  // evaluated: exact-repeat content collapsed from ~250 to ~100 tok/s
  // without the mix. GPU_MIX alone recovered it to ~288 tok/s replicated;
  // the skip/pseudo-conf/chain-clip companions did not help further.
  descriptor.tuning.ngramGpuMix = true;
  // Mixed lanes replace live MTP rows rather than adding verify width, so
  // their copied chains must clear the draft's own candidates: agreement
  // keeps exact repetitions while blocking patterned continuations the MTP
  // draft does not prefer.
  descriptor.tuning.ngramDraftAgreement = true;
  return descriptor;
}

// The registry's erased-signature entry for the qwen4exp target.
TargetWeights loadQwen4ExpTarget(metal::MetalBackend &backend,
                               const TargetLayout &layout,
                               const TargetFiles &files) {
  return loadQwen4ExpWeights(backend, layout, files);
}

const bool kRegisteredQwen4Families = [] {
  registerTargetArch({"qwen4exp", &loadQwen4ExpTarget, nullptr,
                      &makeQwen4LayerEncoder});
  registerModelFamily({.name = "Qwen3.8-Flash-Next",
                       .modelType = "qwen4_exp_text", .legacyType = "",
                       .makeDescriptor = &qwen4ExpDescriptor,
                       .draftLayout = &qwen4DraftLayout,
                       .refineSourceConfig = &refineQwenSourceText,
                       .acceptsDeclaredDraft = true,
                       .servesVisionTower = true});
  registerModelFamily({.name = "Qwen4-35B-A3B",
                       .modelType = "qwen4_exp_text", .legacyType = "",
                       .makeDescriptor = &qwen4Moe35Descriptor,
                       .draftLayout = &qwen4Moe35DFlash2Layout,
                       .refineSourceConfig = &refineQwenSourceText,
                       .acceptsDeclaredDraft = true,
                       .servesVisionTower = true});
  return true;
}();

} // namespace
} // namespace richengine::model
