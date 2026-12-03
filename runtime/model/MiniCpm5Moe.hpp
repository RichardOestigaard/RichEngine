#pragma once

// openbmb/MiniCPM5-15B-A2.5B-MLX (arch "minicpm5_moe"): 28 full-attention
// layers of hidden 2048, 32 query heads over 2 KV heads of 128 with a
// per-head [query|gate] packing and full rotary, one dense FFN layer and 27
// sparse MoE layers. Each MoE block routes 16 of 160 gated SwiGLU experts
// plus one gated shared expert at constant weight 1.

#include "TargetLayout.hpp"
#include "TargetModel.hpp"
#include "TargetFiles.hpp"
#include "DFlashDraft.hpp"

#include <cstdint>

namespace richengine::model {

[[nodiscard]] constexpr TargetLayout minicpm5MoeTargetLayout() noexcept {
  TargetLayout layout;
  layout.arch = "minicpm5_moe";
  layout.layerMagic = "MC5M0001";
  layout.headMagic = "MC5M0002";
  layout.ffnKind = FfnKind::SparseMoe;
  layout.attentionQueryStride = 2;
  layout.attentionQkNorm = false;
  layout.denseLayers = 1;
  layout.maximumContextTokens = kv::kMaximumLogicalTokens; // 262144 of the checkpoint's 524288
  layout.layers = 28;
  layout.hiddenSize = 2048;
  layout.vocabularySize = 130560;
  layout.packedFullWidth = 8704; // 32 * 2 * 128 query/gate + 2 * 2 * 128 k/v
  layout.attentionWidth = 4096;
  layout.attentionQueryHeads = 32;
  layout.attentionKvHeads = 2;
  layout.attentionHeadDimension = 128;
  layout.rotaryPairs = 64;
  layout.rotaryTheta = 5'000'000.0F;
  layout.fullAttentionPeriod = 1;
  layout.maskToken = 5;
  layout.stopTokens = {1, 130073};
  layout.hiddenCaptureLayers = {1, 7, 13, 19, 25};
  layout.captureLayerCount = 5;
  layout.attentionCore = kv::Core::Kv2Group16D128;
  layout.intermediateSize = 8192;
  layout.experts = 160;
  layout.expertsPerToken = 16;
  layout.expertIntermediateSize = 512;
  layout.sharedIntermediateSize = 512;
  layout.moeSharedExpert = true;
  layout.moeSharedExpertUnitWeight = true;
  layout.moeRoutedScale = 3.66F;
  return layout;
}

using MiniCpm5MoeWeights = TargetModelWeights;

[[nodiscard]] TargetModelWeights
loadMiniCpm5MoeWeights(metal::MetalBackend &backend,
                       const TargetLayout &layout, const TargetFiles &files);

// The companion DSpark draft: five full-attention layers of hidden 2048,
// 32 query heads over two KV heads of 128, no query gate, q/k norms, a
// rank-256 Markov head and a seven-row trained block.
[[nodiscard]] DFlashDraftLayout minicpm5MoeDraftLayout();

} // namespace richengine::model
