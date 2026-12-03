#include "model/MiniCpm5Moe.hpp"
#include "model/TargetLoader.hpp"
#include "model/TargetWeights.hpp"

#include <algorithm>
#include <variant>

namespace richengine::model {
namespace {

// The attention mixer: one fused QKV projection whose query rows already
// interleave each head's gate half, no q/k norms, and the output projection.
template <class Format>
MixerWeights readAttention(WeightFile &file, const Format &format,
                           const MixerGeometry &geometry) {
  AttentionMixerWeights attention;
  attention.inputProjection =
      format.fused(file, geometry.packedFullWidth, geometry.hiddenSize,
                   "attention-input", {"attn-q", "attn-k", "attn-v"});
  attention.outputProjection = format.projection(
      file, geometry.hiddenSize, geometry.attentionWidth, "attention-output");
  return attention;
}

MixerWeights readMixer(WeightFile &file, const TargetLayout &, const auto &format,
                       const MixerGeometry &geometry, bool) {
  return readAttention(file, format, geometry);
}

void requireMiniCpm5MoeLayout(const TargetLayout &layout) {
  if (layout.layers != 28 || layout.hiddenSize != 2048 ||
      layout.vocabularySize != 130560 || layout.packedGdnWidth ||
      layout.convolutionDimension || layout.gdnKeyHeads ||
      layout.gdnValueHeads || layout.gdnHeadDimension ||
      layout.attentionWidth != 4096 || layout.attentionQueryHeads != 32 ||
      layout.attentionKvHeads != 2 || layout.attentionHeadDimension != 128 ||
      layout.attentionQueryStride != 2 || layout.attentionQkNorm ||
      layout.rotaryPairs != 64 || !(layout.rotaryTheta > 0.0F) ||
      layout.denseLayers != 1 || layout.intermediateSize != 8192 ||
      layout.experts != 160 || layout.expertsPerToken != 16 ||
      layout.expertIntermediateSize != 512 ||
      layout.sharedIntermediateSize != 512 || !layout.moeSharedExpert ||
      !layout.moeSharedExpertUnitWeight || layout.moeUngatedExperts ||
      layout.packedFullWidth != 8704 ||
      std::ranges::any_of(layout.hiddenCaptureLayers,
                          [&](uint32_t layer) { return layer >= layout.layers; }) ||
      !layout.kvLayout().valid() || !layout.gdnStateLayout().valid())
    throw WeightStoreError("MiniCPM5-MoE target layout is inconsistent");
  validateQ4Layout(layout.packedFullWidth, layout.hiddenSize);
  validateQ4Layout(layout.hiddenSize, layout.attentionWidth);
  validateQ4Layout(layout.intermediateSize, layout.hiddenSize);
  validateQ4Layout(layout.hiddenSize, layout.intermediateSize);
  validateQ4Layout(layout.expertIntermediateSize, layout.hiddenSize);
  validateQ4Layout(layout.hiddenSize, layout.expertIntermediateSize);
  validateQ4Layout(paddedVocabularySize(layout.vocabularySize), layout.hiddenSize);
}

template <class Format>
Lfm2DenseFfn readDenseFfn(WeightFile &file, const Format &format,
                          const TargetLayout &layout) {
  return {format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate"),
          format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up"),
          format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down")};
}

// GGUF/oQ images: F32 router, F32 correction bias, routed expert slabs and
// the one-expert shared slabs. There is deliberately no scalar shared gate.
template <class Format>
void readMoeFfn(WeightFile &file, TargetLayerWeights &layer,
                const TargetLayout &, const Format &) {
  ops::BlockMoeWeights ffn;
  ffn.router = readQuantizedSegment(file, "router");
  ffn.expertBias = readQuantizedSegment(file, "expert-bias");
  ffn.gate.routed = readQuantizedSegment(file, "experts-gate");
  ffn.up.routed = readQuantizedSegment(file, "experts-up");
  ffn.down.routed = readQuantizedSegment(file, "experts-down");
  ffn.gate.shared = readQuantizedSegment(file, "shared-expert-gate");
  ffn.up.shared = readQuantizedSegment(file, "shared-expert-up");
  ffn.down.shared = readQuantizedSegment(file, "shared-expert-down");
  layer.ffn = Lfm2FfnWeights{ops::MoeWeights{std::move(ffn)}};
}

// The legacy affine form is retained only so the generic loader instantiates;
// MiniCPM5's released group-128 checkpoint always takes the oQ block reader.
void readMoeFfn(WeightFile &file, TargetLayerWeights &layer,
                const TargetLayout &layout, const AffineTargetFormat &) {
  ops::AffineMoeWeights ffn;
  const uint32_t hidden = layout.hiddenSize;
  const uint32_t width = layout.expertIntermediateSize;
  ffn.router = readAffineQ8Projection(file, kQ4StorageN, hidden, "router");
  ffn.expertBias = file.section(uint64_t{layout.experts} * sizeof(float), "expert-bias");
  ffn.expertGate = readAffineExpertProjection(file, layout.experts, width, hidden, "experts-gate");
  ffn.expertUp = readAffineExpertProjection(file, layout.experts, width, hidden, "experts-up");
  ffn.expertDown = readAffineExpertProjection(file, layout.experts, hidden, width, "experts-down");
  ffn.sharedGate = readAffineExpertProjection(file, 1, width, hidden, "shared-expert-gate");
  ffn.sharedUp = readAffineExpertProjection(file, 1, width, hidden, "shared-expert-up");
  ffn.sharedDown = readAffineExpertProjection(file, 1, hidden, width, "shared-expert-down");
  layer.ffn = Lfm2FfnWeights{ops::MoeWeights{std::move(ffn)}};
}

} // namespace

TargetModelWeights loadMiniCpm5MoeWeights(metal::MetalBackend &backend,
                                          const TargetLayout &layout,
                                          const TargetFiles &files) {
  requireMiniCpm5MoeLayout(layout);
  const auto mixerReader = [](WeightFile &file, const TargetLayout &l,
                              const auto &format, const MixerGeometry &g,
                              bool full) {
    return readMixer(file, l, format, g, full);
  };
  uint32_t layerIndex = 0;
  const auto ffnReader = [&](WeightFile &file, TargetLayerWeights &layer,
                             const auto &format) {
    if (layout.isMoeLayer(layerIndex++))
      readMoeFfn(file, layer, layout, format);
    else
      layer.ffn = Lfm2FfnWeights{readDenseFfn(file, format, layout)};
  };
  TargetModelWeights weights =
      loadTargetWeights(backend, layout, files, mixerReader, ffnReader);
  if (layerIndex != layout.layers)
    throw WeightStoreError("MiniCPM5-MoE layer count mismatch");
  return weights;
}

DFlashDraftLayout minicpm5MoeDraftLayout() {
  DFlashDraftLayout layout;
  layout.kind = DraftKind::DSpark;
  layout.layers = 5;
  layout.hiddenSize = 2048;
  layout.vocabularySize = 130560;
  layout.dynamicSize = 0;
  layout.qkvSize = 4608;
  layout.attentionSize = 4096;
  layout.intermediateSize = 8192;
  layout.attentionHeadDimension = 128;
  layout.rotaryTheta = 5'000'000.0F;
  layout.targetHiddenSize = 10240;
  layout.selectorRank = 0;
  layout.kvHeads = 2;
  layout.markovRank = 256;
  layout.blockSize = 7;
  layout.headCore = ops::DraftHeadCore::Q32K2D128;
  layout.contextCore = ops::DraftContextCore::Plain2048;
  return layout;
}

} // namespace richengine::model
