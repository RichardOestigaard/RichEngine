#include "model/AffinePlan.hpp"
#include "model/AffineTarget.hpp"
#include "model/DescriptorChecks.hpp"
#include "model/MiniCpm5Moe.hpp"
#include "model/ModelRegistry.hpp"
#include "model/OqWrite.hpp"
#include "model/TargetLoader.hpp"
#include "model/TargetWeights.hpp"

namespace richengine::model {
namespace {

using affine::copy;
using affine::embeddingSection;
using affine::image;
using affine::Image;
using affine::projection;
using affine::ProjectionPart;
using affine::Section;
using affine::SectionKind;

void validateSourceConfig(id textObj, const ModelDescriptor &descriptor) {
  NSDictionary *text = static_cast<NSDictionary *>(textObj);
  const TargetLayout &layout = descriptor.target;
  requireGeometryNumbers(text, {
      {"hidden_size", layout.hiddenSize},
      {"num_hidden_layers", layout.layers},
      {"vocab_size", layout.vocabularySize},
      {"max_position_embeddings", 524288}, // the trained window; serving caps at 256K
      {"num_attention_heads", layout.attentionQueryHeads},
      {"num_key_value_heads", layout.attentionKvHeads},
      {"head_dim", layout.attentionHeadDimension},
      {"intermediate_size", layout.intermediateSize},
      {"moe_intermediate_size", layout.expertIntermediateSize},
      {"n_routed_experts", layout.experts},
      {"num_experts_per_tok", layout.expertsPerToken},
      {"first_k_dense_replace", layout.denseLayers},
  });
}

ModelDescriptor miniCpm5MoeDescriptor(std::string name) {
  ops::VisionLayout vision;
  vision.outputHiddenSize = minicpm5MoeTargetLayout().hiddenSize;
  ModelDescriptor descriptor = makeModelDescriptor(
      std::move(name), minicpm5MoeTargetLayout(), minicpm5MoeDraftLayout(),
      vision);
  descriptor.visionSource = VisionSource::None;
  descriptor.tuning.ngramGpuMix = true;
  descriptor.tuning.prefillFastInt8 = true;
  descriptor.tuning.ngramGpuMixMinWidth = 2;
  descriptor.tuning.ngramMixCorpusOnly = true;
  return descriptor;
}

void validateConfiguration(const SafetensorsCheckpoint &source,
                           const TargetLayout &layout) {
  const std::pair<const char *, double> fields[] = {
      {"num_hidden_layers", layout.layers},
      {"hidden_size", layout.hiddenSize},
      {"vocab_size", layout.vocabularySize},
      {"head_dim", layout.attentionHeadDimension},
      {"num_attention_heads", layout.attentionQueryHeads},
      {"num_key_value_heads", layout.attentionKvHeads},
      {"intermediate_size", layout.intermediateSize},
      {"moe_intermediate_size", layout.expertIntermediateSize},
      {"n_routed_experts", layout.experts},
      {"n_shared_experts", 1},
      {"num_experts_per_tok", layout.expertsPerToken},
      {"first_k_dense_replace", layout.denseLayers},
      {"use_gated_attention", 1},
      // The JSON config carries doubles; layout fields are float32, whose
      // roundtrip (3.66F != 3.66) an exact comparison rejects. Validate
      // against the config's own double values.
      {"routed_scaling_factor", 3.66},
      {"rms_norm_eps", 1e-6},
      {"rope_theta", 5e6},
      {"tie_word_embeddings", 0},
      {"max_position_embeddings", 524288}}; // the source context; the engine caps at 256K
  for (const auto &[key, value] : fields)
    source.requireConfigNumber(key, value);
  source.requireConfigNumberOrAbsent("attention_bias", 0);
  source.requireConfigNumberOrAbsent("n_group", 1);
  source.requireConfigNumberOrAbsent("topk_group", 1);
  source.requireConfigString("model_type", "minicpm5_moe");
  source.requireConfigString("hidden_act", "silu");
  const auto spec = source.quantization("model.layers.0.self_attn.q_proj");
  if (!spec || spec->bits != 4 || spec->groupSize != 128 ||
      spec->mode != "affine")
    throw WeightStoreError("MiniCPM5-MoE requires affine Q4 group-128 weights");
  if (source.quantization("model.embed_tokens"))
    throw WeightStoreError("MiniCPM5-MoE embedding must stay unquantized");
  // The head may stay bf16 or take the opt-in quantized form of
  // dev/tools/quantize_lm_head.py: affine group-128, 4 or 8 bits.
  if (const auto head = source.quantization("lm_head"))
    if ((head->bits != 4 && head->bits != 8) || head->groupSize != 128 ||
        head->mode != "affine")
      throw WeightStoreError("MiniCPM5-MoE head quantization must be affine group-128");
}

Image layerImage(const TargetLayout &layout, uint32_t layer,
                 const QuantResolver &resolve) {
  Image result = image("layer-" + std::to_string(layer) + ".bin",
                       layout.layerMagic, layer, 1u);
  const std::string prefix = "model.layers." + std::to_string(layer) + ".";
  copy(result, prefix + "input_layernorm.weight", {layout.hiddenSize});
  const std::string attention = prefix + "self_attn.";
  const uint32_t queryRows = layout.attentionQueryStride * layout.attentionWidth;
  const uint64_t kvRows = uint64_t{layout.attentionKvHeads} *
                          layout.attentionHeadDimension;
  projection(result,
             {{attention + "q_proj", queryRows},
              {attention + "k_proj", kvRows},
              {attention + "v_proj", kvRows}},
             layout.packedFullWidth, layout.hiddenSize, 4, 1, resolve);
  projection(result, {{attention + "o_proj", layout.hiddenSize}},
             layout.hiddenSize, layout.attentionWidth, 4, 1, resolve);
  copy(result, prefix + "post_attention_layernorm.weight",
       {layout.hiddenSize});

  const std::string mlp = prefix + "mlp.";
  if (!layout.isMoeLayer(layer)) {
    projection(result, {{mlp + "gate_proj", layout.intermediateSize}},
               layout.intermediateSize, layout.hiddenSize, 4, 1, resolve);
    projection(result, {{mlp + "up_proj", layout.intermediateSize}},
               layout.intermediateSize, layout.hiddenSize, 4, 1, resolve);
    projection(result, {{mlp + "down_proj", layout.hiddenSize}},
               layout.hiddenSize, layout.intermediateSize, 4, 1, resolve);
    return result;
  }

  // The F32 sigmoid router. Its 160 logical rows pad to the block row tile.
  projection(result, {{mlp + "gate", layout.experts}}, kQ4StorageN,
             layout.hiddenSize, 4, 1, resolve, true);
  // The sigmoid router's selection bias as a one-row oQ float segment;
  // readQuantizedSegment cannot consume a bare Copy section.
  Section bias;
  bias.kind = SectionKind::Oq;
  bias.rows = 1;
  bias.columns = layout.experts;
  ProjectionPart biasPart{1, {}};
  biasPart.unquantized = true;
  biasPart.fields.push_back({mlp + "gate.e_score_correction_bias",
                             {"F32", "BF16", "F16"}, {layout.experts}});
  bias.parts.push_back(std::move(biasPart));
  bias.bytes = affine::oq::sectionBytes(bias);
  affine::append(result, std::move(bias));
  const std::string experts = mlp + "switch_mlp.";
  const uint32_t width = layout.expertIntermediateSize;
  projection(result, {{experts + "gate_proj", width}}, width,
             layout.hiddenSize, 4, layout.experts, resolve);
  projection(result, {{experts + "up_proj", width}}, width,
             layout.hiddenSize, 4, layout.experts, resolve);
  projection(result, {{experts + "down_proj", layout.hiddenSize}},
             layout.hiddenSize, width, 4, layout.experts, resolve);
  const std::string shared = mlp + "shared_experts.";
  projection(result, {{shared + "gate_proj", width}}, width,
             layout.hiddenSize, 4, 1, resolve);
  projection(result, {{shared + "up_proj", width}}, width,
             layout.hiddenSize, 4, 1, resolve);
  projection(result, {{shared + "down_proj", layout.hiddenSize}},
             layout.hiddenSize, width, 4, 1, resolve);
  return result;
}

Image headImage(const TargetLayout &layout, const QuantResolver &resolve) {
  Image result = image("head.bin", layout.headMagic, layout.layers, 2);
  copy(result, "model.norm.weight", {layout.hiddenSize});
  projection(result, {{"lm_head", layout.vocabularySize}},
             layout.vocabularySize, layout.hiddenSize, 4, 1, resolve);
  return result;
}

Image embeddingImage(const TargetLayout &layout, const QuantResolver &resolve) {
  Image result = image("embedding.bin", kEmbeddingMagic,
                       layout.vocabularySize, layout.hiddenSize);
  embeddingSection(result, "model.embed_tokens", layout.vocabularySize,
                   layout.hiddenSize, resolve);
  return result;
}

std::vector<Image> images(const SafetensorsCheckpoint *,
                          const TargetLayout &layout,
                          const QuantResolver &resolve) {
  if (!resolve)
    throw WeightStoreError("MiniCPM5-MoE supports oQ group-128 images only");
  std::vector<Image> result;
  for (uint32_t layer = 0; layer < layout.layers; ++layer)
    result.push_back(layerImage(layout, layer, resolve));
  result.push_back(headImage(layout, resolve));
  result.push_back(embeddingImage(layout, resolve));
  return result;
}

constexpr AffineArchHooks kHooks{&images, &validateConfiguration};

TargetWeights loadTarget(metal::MetalBackend &backend,
                         const TargetLayout &layout,
                         const TargetFiles &files) {
  return loadMiniCpm5MoeWeights(backend, layout, files);
}

const bool kRegistered = [] {
  registerTargetArch({"minicpm5_moe", &loadTarget, &kHooks});
  registerModelFamily({.name = "MiniCPM5-15B-A2.5B",
                       .modelType = "minicpm5_moe",
                       .makeDescriptor = &miniCpm5MoeDescriptor,
                       .draftLayout = &minicpm5MoeDraftLayout,
                       .validateSourceConfig = &validateSourceConfig});
  return true;
}();

} // namespace
} // namespace richengine::model
