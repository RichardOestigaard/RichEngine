#include "ProtocolPeer.hpp"
#include "Q8PageFormatReference.hpp"
#include "TestChecks.hpp"
#include "TestFiles.hpp"
#include "TestImmediateTicket.hpp"
#include "TestKvPool.hpp"
#include "TestStatus.hpp"
#include "engine/cache/Cache.hpp"
#include "engine/Bootstrap.hpp"
#include "model/ModelDescriptor.hpp"
#include "model/Ornith9B.hpp"
#include "TestModel.hpp"

#import <Foundation/Foundation.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {

using namespace richengine;
using namespace richengine::engine;
namespace runtime = richengine::engine;

using richengine::test::require;

constexpr uint32_t physicalWidth = model::ExecutionLimits::maximumBatchWidth;
constexpr int compositeWarmupStep = static_cast<int>(physicalWidth) + 1;

std::vector<int> expectedWarmupCalls(uint32_t width) {
  std::vector<int> expected{0};
  for (uint32_t decode = 1; decode <= width; ++decode)
    expected.push_back(static_cast<int>(decode));
  expected.push_back(compositeWarmupStep);
  return expected;
}

class TemporaryModelRoot final {
public:
  explicit TemporaryModelRoot(uint32_t hiddenSize = 5120) {
    path_ = std::filesystem::temp_directory_path() /
            ("richengine-geometry-" +
             std::string([NSUUID UUID].UUIDString.UTF8String));
    if (!std::filesystem::create_directory(path_))
      throw std::runtime_error("unable to create temporary model root");
    std::filesystem::create_directories(path_ / "tokenizer");
    std::ofstream config(path_ / "tokenizer" / "config.json");
    config << R"({"text_config":{"model_type":"qwen3_5_text","max_position_embeddings":262144,"hidden_size":)"
           << hiddenSize << R"(,"vocab_size":248320}})";
    if (!config)
      throw std::runtime_error("unable to write tokenizer config");
  }
  ~TemporaryModelRoot() { std::filesystem::remove_all(path_); }

  const std::filesystem::path &path() const noexcept { return path_; }
  void write(std::string_view document) const {
    std::ofstream output(path_ / "manifest.json");
    output << document;
    if (!output)
      throw std::runtime_error("unable to write temporary model manifest");
  }

private:
  std::filesystem::path path_;
};

std::string executionManifest(uint32_t draftRows = 8,
                              std::string_view extraGeometry = {},
                              std::string_view model = "Qwen3.8-27B-DFlash2") {
  std::ostringstream out;
  out << R"({"schema_version":3,"model":")" << model
      << R"(","format":{"name":"richengine-packed-q4","q4_bits":4,"q4_group_size":64,"q4_storage_n":256,"section_alignment_bytes":16384,"target_layer_magic":"MDFL0006","draft_layer_magic":"MDFD0004","vision_magic":"MDFV0001"},"execution_geometry":{)"
      << R"("draft_proposal_tokens":7,)"
      << "\"draft_query_rows\":" << draftRows << ','
      << R"("draft_sliding_window":2048,)"
      << R"("maximum_batch_width":4,)"
      << R"("prefill_token_budget":2048,)"
      << R"("target_kv_block_tokens":32,)"
      << R"("target_verify_rows":8)" << extraGeometry << "}}";
  return out.str();
}

void testInstalledManifestBindsExecutionGeometry() {
  TemporaryModelRoot root;
  root.write(executionManifest());
  // The sources' identity is the digest of the record naming them.
  const std::string sourceIdentity = model::inspectModelPackage(root.path()).sourceIdentity;
  require(sourceIdentity == model::weightDigest(executionManifest()),
          "the sources' identity is not the manifest's digest");

  // A recorded block past the runtime's draft capacity is refused
  // (executionGeometry is a capacity bound, not an equality contract).
  root.write(executionManifest(999));
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("geometry mismatch was accepted");
  } catch (const std::invalid_argument &error) {
    require(std::string_view(error.what()).find("draft_query_rows") !=
                std::string_view::npos,
            "geometry mismatch did not identify its field");
  }

  root.write(executionManifest(8, R"(,"description":"package metadata")"));
  require(model::inspectModelPackage(root.path()).sourceIdentity != sourceIdentity,
          "another manifest named the same sources");

  // The batch width, prefill budget, KV page and verify rows a package
  // records are the runtime's choices, not its weights': other ones load.
  std::string retuned = executionManifest();
  for (const auto &[published, other] :
       {std::pair<std::string, std::string>{"\"maximum_batch_width\":4", "\"maximum_batch_width\":8"},
        {"\"prefill_token_budget\":2048", "\"prefill_token_budget\":4096"},
        {"\"target_kv_block_tokens\":32", "\"target_kv_block_tokens\":16"},
        {"\"target_verify_rows\":8", "\"target_verify_rows\":16"}}) {
    const size_t at = retuned.find(published);
    require(at != std::string::npos, "test manifest lost " + published);
    retuned.replace(at, published.size(), other);
  }
  root.write(retuned);
  static_cast<void>(model::inspectModelPackage(root.path()));

  // A whole number written as a float, as Python writes 1e7, is that
  // integer; a fraction is not one.
  std::string floatRows = executionManifest();
  const std::string rows = "\"draft_query_rows\":8,";
  const size_t rowsAt = floatRows.find(rows);
  require(rowsAt != std::string::npos, "test manifest lost draft rows");
  root.write(std::string(floatRows).replace(rowsAt, rows.size(),
                                            "\"draft_query_rows\":8.0,"));
  static_cast<void>(model::inspectModelPackage(root.path()));
  root.write(floatRows.replace(rowsAt, rows.size(),
                               "\"draft_query_rows\":8.5,"));
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("fractional geometry was accepted");
  } catch (const std::invalid_argument &error) {
    require(std::string_view(error.what()).find("draft_query_rows") !=
                std::string_view::npos,
            "fractional geometry did not identify its field");
  }

  std::string missingGeometry = executionManifest();
  const std::string requiredField = "\"draft_sliding_window\":2048,";
  const size_t field = missingGeometry.find(requiredField);
  require(field != std::string::npos, "test manifest lost required geometry");
  missingGeometry.erase(field, requiredField.size());
  root.write(missingGeometry);
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("missing geometry field was accepted");
  } catch (const std::invalid_argument &error) {
    require(std::string_view(error.what()).find("draft_sliding_window") !=
                std::string_view::npos,
            "missing geometry field did not identify its name");
  }

  std::string wrongStorage = executionManifest();
  const size_t storage = wrongStorage.find("\"q4_storage_n\":256");
  require(storage != std::string::npos, "test manifest lost Q4 storage");
  wrongStorage.replace(storage, std::string("\"q4_storage_n\":256").size(),
                       "\"q4_storage_n\":128");
  root.write(wrongStorage);
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("wrong Q4 storage was accepted");
  } catch (const std::invalid_argument &error) {
    require(std::string_view(error.what()).find("q4_storage_n") !=
                std::string_view::npos,
            "Q4 storage mismatch did not identify the weight format");
  }
}

// Both dense qwen3_5_text families share the packed format; the tokenizer
// config's hidden size selects Ornith 9B's layout and its text-only draft.
void testDenseManifestSelectsTargetByHiddenSize() {
  TemporaryModelRoot root(4096);
  root.write(executionManifest(8, {}, "Ornith-1.5-9B-DFlash2"));
  const model::ModelDescriptor descriptor =
      model::inspectModelPackage(root.path());
  const model::TargetLayout &target = descriptor.target;
  require(target.arch == "ornith9" && descriptor.valid(), "Ornith manifest built an invalid descriptor");
  require(target.hiddenSize == 4096 && target.layers == 32 &&
              target.captureLayerCount == 8,
          "Ornith packed manifest selected the wrong target layout");
  require(descriptor.draft.layers == 6 && descriptor.draft.hiddenSize == 4096 &&
              descriptor.draft.targetHiddenSize == 32768,
          "Ornith packed manifest selected the wrong draft layout");
  require(descriptor.visionSource == model::VisionSource::None,
          "Ornith packed manifest kept a vision source");
}

// An upstream assembly's text_config layer count selects the dense family;
// Ornith's own draft signature is then required.
void testSourceModelSelectsDenseFamilyByLayers() {
  class SourceRoot final {
  public:
    SourceRoot() {
      path_ = std::filesystem::temp_directory_path() /
              ("richengine-source-" +
               std::string([NSUUID UUID].UUIDString.UTF8String));
      if (!std::filesystem::create_directories(path_ / "draft"))
        throw std::runtime_error("unable to create source model root");
    }
    ~SourceRoot() { std::filesystem::remove_all(path_); }
    void write(const std::filesystem::path &file,
               std::string_view document) const {
      std::ofstream output(path_ / file);
      output << document;
      if (!output) throw std::runtime_error("unable to write " + file.string());
    }
    const std::filesystem::path &path() const noexcept { return path_; }
  private:
    std::filesystem::path path_;
  } root;
  root.write("model.json",
             R"({"version":1,"model":"Ornith-1.5-9B","family":"Ornith-1.5-9B","target_format":"mlx-affine","vision_format":"none"})");
  root.write("config.json",
             R"({"text_config":{"model_type":"qwen3_5_text","hidden_size":4096,"num_hidden_layers":32,"vocab_size":248320,"max_position_embeddings":262144,"num_attention_heads":16,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,"rms_norm_eps":1e-06,"intermediate_size":12288,"attention_bias":false,"attn_output_gate":true,"tie_word_embeddings":false,"hidden_act":"silu","rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"rope_type":"default"},"layer_types":["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]}})");
  root.write("draft/config.json",
             R"({"architectures":["DFlash2DraftModel"],"num_hidden_layers":6,"hidden_size":4096,"vocab_size":248320,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"sliding_window":2048,"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"hidden_act":"silu","rope_parameters":{"rope_type":"default","rope_theta":10000000},"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,"mask_token_id":248077,"target_layer_ids":[1,5,9,13,17,21,25,29]}})");
  const model::ModelDescriptor descriptor =
      model::inspectModelPackage(root.path());
  require(descriptor.target.arch == "ornith9" &&
              descriptor.valid() &&
              descriptor.targetSource == model::TargetSource::Mlx &&
              descriptor.visionSource == model::VisionSource::None,
          "an Ornith source assembly did not select the Ornith layout");
  // A mismatched capture list is rejected.
  root.write("draft/config.json",
             R"({"architectures":["DFlash2DraftModel"],"num_hidden_layers":6,"hidden_size":4096,"vocab_size":248320,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"sliding_window":2048,"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"hidden_act":"silu","rope_parameters":{"rope_type":"default","rope_theta":10000000},"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,"mask_token_id":248077,"target_layer_ids":[1,5,9,13,17,21,25,30]}})");
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("a wrong capture layer was accepted");
  } catch (const std::invalid_argument &) {
  }
  // The record's family names the model; the 27B's assembly records its own.
  root.write("model.json",
             R"({"version":1,"model":"Qwen3.8-27B","family":"Qwen3.8-27B","target_format":"mlx-affine","vision_format":"none"})");
  root.write("config.json",
             R"({"text_config":{"model_type":"qwen3_5_text","hidden_size":5120,"num_hidden_layers":64,"vocab_size":248320,"max_position_embeddings":262144,"num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,"linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"full_attention_interval":4,"rms_norm_eps":1e-06,"intermediate_size":17408,"attention_bias":false,"attn_output_gate":true,"tie_word_embeddings":false,"hidden_act":"silu","rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25,"rope_type":"default"},"layer_types":["linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention","linear_attention","linear_attention","linear_attention","full_attention"]}})");
  root.write("draft/config.json",
             R"({"architectures":["DFlash2DraftModel"],"num_hidden_layers":5,"hidden_size":5120,"vocab_size":248320,"intermediate_size":17408,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"sliding_window":2048,"is_causal":false,"attention_bias":false,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"hidden_act":"silu","rope_parameters":{"rope_type":"default","rope_theta":10000000},"dflash_config":{"block_size":8,"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,"mask_token_id":248070,"target_layer_ids":[5,19,33,47,61]}})");
  require(model::inspectModelPackage(root.path()).target.arch == "qwen3_8",
          "a 27B source assembly did not select the 27B layout");
  // A family the installer never resolved, and a config contradicting its
  // family's model type, are refused.
  root.write("model.json",
             R"({"version":1,"model":"x","family":"Future-9B","target_format":"mlx-affine","vision_format":"none"})");
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("an unrecorded family was accepted");
  } catch (const std::invalid_argument &) {
  }
  root.write("model.json",
             R"({"version":1,"model":"x","family":"MiniCPM5-2B","target_format":"mlx-affine","vision_format":"none"})");
  try {
    static_cast<void>(model::inspectModelPackage(root.path()));
    throw std::runtime_error("a config contradicting its family was accepted");
  } catch (const std::invalid_argument &) {
  }
}

// What an installed Qwen3.8-27B assembly records: model.json, the MLX
// target's config.json and the DFlash2 draft's config.json.
struct SourceModel final {
  std::string record =
      R"({"version":1,"model":"Qwen3.8-27B","family":"Qwen3.8-27B","target_format":"mlx-affine","vision_format":"none"})";
  std::string config =
      R"({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":5120,)"
      R"("num_hidden_layers":64,"vocab_size":248320,"max_position_embeddings":262144,)"
      R"("num_attention_heads":24,"num_key_value_heads":4,"head_dim":256,"linear_num_key_heads":16,)"
      R"("linear_num_value_heads":48,"linear_key_head_dim":128,"linear_value_head_dim":128,)"
      R"("linear_conv_kernel_dim":4,"full_attention_interval":4,"rms_norm_eps":1e-06,)"
      R"("intermediate_size":17408,"attention_bias":false,"attn_output_gate":true,)"
      R"("tie_word_embeddings":false,"hidden_act":"silu","rope_parameters":{"rope_theta":10000000,)"
      R"("partial_rotary_factor":0.25,"rope_type":"default"},"layer_types":)" +
      layerTypes() + "}}";
  std::string draft =
      R"({"architectures":["DFlash2DraftModel"],"num_hidden_layers":5,"hidden_size":5120,)"
      R"("vocab_size":248320,"intermediate_size":17408,"num_attention_heads":32,)"
      R"("num_key_value_heads":8,"head_dim":128,"sliding_window":2048,"is_causal":false,)"
      R"("attention_bias":false,"tie_word_embeddings":false,"rms_norm_eps":1e-06,"hidden_act":"silu",)"
      R"("rope_parameters":{"rope_type":"default","rope_theta":10000000},"dflash_config":{"block_size":8,)"
      R"("conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,"selector_top_k":16,)"
      R"("mask_token_id":248070,"target_layer_ids":[5,19,33,47,61]}})";

  // Every fourth layer full attention.
  static std::string layerTypes() {
    std::string types;
    for (uint32_t layer = 0; layer < 64; ++layer)
      types += std::string(layer ? "," : "") + ((layer + 1) % 4 ? R"("linear_attention")" : R"("full_attention")");
    return "[" + types + "]";
  }

  // This model with the first `from` of one of its files replaced by `to`.
  [[nodiscard]] SourceModel with(std::string SourceModel::*file, std::string_view from,
                                 std::string_view to) const {
    SourceModel result = *this;
    std::string &text = result.*file;
    const size_t at = text.find(from);
    require(at != std::string::npos, "the source model has no " + std::string(from));
    text.replace(at, from.size(), to);
    return result;
  }
};

// An upstream model's configs are checked where the descriptor is made, each
// once, and each number by one rule: a JSON number, never a boolean, of the
// model's value, which a whole number may also spell as a float.
void testSourceModelConfigs() {
  const test::TemporaryDirectory root("richengine-source-model");
  std::filesystem::create_directory(root.path() / "draft");
  const auto inspect = [&](const SourceModel &source) {
    test::writeFile(root.path() / "model.json", source.record);
    test::writeFile(root.path() / "config.json", source.config);
    test::writeFile(root.path() / "draft" / "config.json", source.draft);
    return model::inspectModelPackage(root.path());
  };
  const SourceModel source;
  const model::ModelDescriptor descriptor = inspect(source);
  model::DFlashDraftLayout expectedDraft;
  expectedDraft.blockSize = 8;
  expectedDraft.headCore = ops::DraftHeadCore::Q32K8D128;
  expectedDraft.contextCore = ops::DraftContextCore::Hidden5120;
  require(descriptor.name == "Qwen3.8-27B" && descriptor.targetSource == model::TargetSource::Mlx &&
              !descriptor.hasVision() && descriptor.draft == expectedDraft,
          "an MLX Qwen3.8-27B made another descriptor");
  static_cast<void>(inspect(source.with(&SourceModel::config, R"("rope_theta":10000000)", R"("rope_theta":1e7)")
                                .with(&SourceModel::draft, R"("block_size":8)", R"("block_size":8.0)")));
  // Transformers also reads the rope type from the older `type` key.
  static_cast<void>(inspect(source.with(&SourceModel::config, R"("rope_type":"default")", R"("type":"default")")));
  // A GGUF's config, which the installer derives from its metadata, holds
  // only the sizes the descriptor shares with it.
  SourceModel gguf = source.with(&SourceModel::record, R"("mlx-affine")", R"("gguf")");
  gguf.config = R"({"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_size":5120,)"
                R"("max_position_embeddings":262144,"num_attention_heads":24,"num_key_value_heads":4,)"
                R"("head_dim":256,"num_hidden_layers":64,"vocab_size":248320}})";
  require(inspect(gguf).targetSource == model::TargetSource::Gguf, "a GGUF's derived config was refused");

  struct Refused final {
    std::string SourceModel::*file;
    std::string_view from, to, error;
  };
  for (const Refused &refused : std::initializer_list<Refused>{
           {&SourceModel::config, R"("num_hidden_layers":64)", R"("num_hidden_layers":true)",
            "text config num_hidden_layers must be a number"},
           {&SourceModel::config, R"("head_dim":256,)", "", "text config head_dim must be a number"},
           {&SourceModel::config, R"("linear_num_value_heads":48)", R"("linear_num_value_heads":47)",
            "text config linear_num_value_heads mismatch: package 47, runtime 48"},
           {&SourceModel::config, R"("attn_output_gate":true)", R"("attn_output_gate":1)",
            "text config attn_output_gate must be true"},
           {&SourceModel::config, R"("rope_type":"default")", R"("type":"yarn")",
            "text config rope_parameters type mismatch"},
           {&SourceModel::config, R"("linear_attention","full_attention")", R"("linear_attention","linear_attention")",
            "text config layer_types 3 must be full_attention"},
           {&SourceModel::draft, R"("target_layer_ids":[5,)", R"("target_layer_ids":[5.9,)",
            "draft config target_layer_ids 0 mismatch: package 5.9, runtime 5"},
           {&SourceModel::draft, R"(19,33,47,61])", R"(19,33,47,61,1])",
            "draft config target_layer_ids count mismatch: package 6, runtime 5"},
           {&SourceModel::draft, R"("rope_theta":10000000)", R"("rope_theta":1000000)",
            "draft config rope_parameters rope_theta mismatch"},
           {&SourceModel::draft, R"("selector_top_k":16)", R"("selector_top_k":8)",
            "draft config dflash_config selector_top_k mismatch"},
           {&SourceModel::draft, R"("is_causal":false)", R"("is_causal":0)", "draft config is_causal must be false"},
       })
    test::rejects([&] { static_cast<void>(inspect(source.with(refused.file, refused.from, refused.to))); },
                  refused.error, "an upstream config was accepted with " + std::string(refused.to));
  // A file past a megabyte is not a record or a config, and is not read.
  test::rejects(
      [&] {
        static_cast<void>(inspect(source.with(&SourceModel::config, R"({"model_type")",
                                              R"({"padding":")" + std::string(1 << 20, ' ') +
                                                  R"(","model_type")")));
      },
      "upstream model config exceeds 1048576 bytes", "an oversized config was read");
}

// The identity reports the loaded model's digests in lowercase hex and the
// KV layout as loaded; a malformed digest or a missing build id fails before
// anything is served.
void testRuntimeCacheIdentityReportsTheLoadedModel() {
  constexpr kv::Layout int8Layout{16, 4, 256};
  constexpr kv::Layout bf16Layout{16, 4, 256, kv::Format::BFloat16};
  const std::string combined(64, 'A');
  const std::string target(64, 'c');
  const engine::RuntimeCacheIdentity int8 =
      engine::makeRuntimeCacheIdentity(combined, target, "build", int8Layout);
  require(int8.modelLayoutSha256 == std::string(64, 'a') &&
              int8.targetModelSha256 == target && int8.buildId == "build" &&
              int8.kvLayout == int8Layout,
          "the cache identity did not report the loaded model");
  const engine::RuntimeCacheIdentity bf16 =
      engine::makeRuntimeCacheIdentity(combined, target, "build", bf16Layout);
  require(bf16.kvLayout == bf16Layout && bf16.kvLayout.format != int8.kvLayout.format,
          "the cache identity did not report the KV format");
  const auto rejected = [&](std::string_view combinedDigest,
                            std::string_view targetDigest, std::string_view build) {
    try {
      static_cast<void>(engine::makeRuntimeCacheIdentity(combinedDigest, targetDigest,
                                                         build, int8Layout));
    } catch (const std::invalid_argument &) {
      return true;
    }
    return false;
  };
  require(rejected(std::string(63, 'a'), target, "build") &&
              rejected(combined, std::string(63, 'c') + 'g', "build") &&
              rejected(combined, target, ""),
          "a malformed digest or an empty build id was accepted");
}

DeviceCapabilities device() {
  DeviceCapabilities result;
  result.deviceName = "bootstrap-test";
  result.appleGpuFamily = 9;
  result.macosMajor = 27;
  result.macosMinor = 0;
  result.physicalMemoryBytes = 32 * kGiB;
  result.recommendedMaxWorkingSetBytes = 24 * kGiB;
  result.maxBufferLengthBytes = 16 * kGiB;
  result.maxThreadgroupMemoryBytes = 32 * 1024;
  result.maxThreadgroupWidth = 1024;
  result.hasUnifiedMemory = true;
  return result;
}

EngineMemoryPlan memoryPlan() {
  return test::requireMemoryPlan(
      device(), test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB));
}

ActualMemoryReport validActual(const EngineMemoryPlan &plan) {
  const auto &budget = plan.breakdown();
  ActualMemoryReport actual;
  actual.targetWeightsBytes = budget.targetWeightsBytes;
  actual.draftWeightsBytes = budget.draftWeightsBytes;
  actual.visionWeightsBytes = budget.visionWeightsBytes;
  actual.stateAllocatedBytes = budget.laneStateBytes;
  actual.sharedPrefillBytes = budget.sharedPrefillBytes;
  actual.sharedDecodeBytes = budget.sharedDecodeBytes;
  actual.kvAllocatedBytes = budget.kvExtentBytes;
  actual.backendAllocatedBytes =
      actual.targetWeightsBytes + actual.draftWeightsBytes +
      actual.visionWeightsBytes +
      actual.stateAllocatedBytes + actual.sharedPrefillBytes +
      actual.sharedDecodeBytes + actual.kvAllocatedBytes;
  actual.deviceCurrentAllocatedBytes = actual.backendAllocatedBytes;
  actual.devicePeakAllocatedBytes = actual.backendAllocatedBytes;
  actual.backendPeakAllocatedBytes = actual.backendAllocatedBytes;
  return actual;
}

class State final : public CompositeState {
public:
  uint64_t bytes() const noexcept override { return 64; }
};

class Executor final : public model::RuntimeModel {
public:
  explicit Executor(int throwingStep = -1) : throwingStep_(throwingStep) {}

  StateAdmission begin(const ModelRequest &) override {
    return {0, StateFailure::None};
  }
  void suspend(uint64_t) override {}
  StateAdmission resume(const ModelRequest &) override {
    return {0, StateFailure::None};
  }
  std::unique_ptr<StateRestore> beginRestore(uint64_t, uint32_t,
                                             std::shared_ptr<const CompositeState>, bool,
                                             std::function<void()>) override {
    return {};
  }
  void setDraftContextPlan(uint64_t, DraftContextPlan) override {}
  std::vector<ModelStepResult> prefill(const BatchPlan &,
                                          std::span<const ModelBatchItem>) {
    return {};
  }
  std::vector<ModelStepResult> decode(const BatchPlan &,
                                         std::span<const ModelBatchItem>) {
    return {};
  }
  std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion) override {
    return test::immediateTicket(plan.kind == WorkKind::Prefill
                                     ? prefill(plan, items)
                                     : decode(plan, items),
                                 completion);
  }
  uint64_t snapshotBytes() const noexcept override { return 64; }
  std::shared_ptr<const CompositeState> snapshot(uint64_t) override {
    return std::make_shared<State>();
  }
  uint64_t reclaimIdleState(bool, model::IdleMemory) noexcept override { return 0; }
  std::optional<std::string> provideMask(uint64_t,
                                         std::span<const uint32_t>) override {
    return std::nullopt;
  }
  void end(uint64_t) override {}

  model::WarmupStepResult warmupPrefill(uint32_t rows) override {
    if (!rows || rows > model::ExecutionLimits::prefillTokenBudget)
      throw std::invalid_argument("invalid prefill warmup rows");
    lastPrefillRows = rows;
    return warmup(0);
  }
  model::WarmupStepResult warmupDecodeBatch(uint32_t width) override {
    if (width < 1 || width > model::ExecutionLimits::maximumBatchWidth) {
      throw std::invalid_argument("invalid decode width");
    }
    return warmup(static_cast<int>(width));
  }
  model::WarmupStepResult warmupCompositeStateRestore() override {
    return warmup(compositeWarmupStep);
  }
  model::ModelMemoryActual actualRuntimeMemory() const override {
    return {1, 1};
  }
  model::ModelTelemetry telemetry() const noexcept override {
    return {};
  }

  std::vector<int> calls;
  uint32_t lastPrefillRows = 0;
  std::function<void(int, model::WarmupStepResult &)> warmupHook;

private:
  model::WarmupStepResult warmup(int step) {
    calls.push_back(step);
    if (step == throwingStep_) {
      throw std::runtime_error("injected warmup exception");
    }
    model::WarmupStepResult result{"measured", 0.001, {}};
    if (warmupHook)
      warmupHook(step, result);
    return result;
  }

  int throwingStep_ = -1;
};

class Harness final {
public:
  explicit Harness(int throwingStep = -1, bool failReadyWrite = false,
                   uint32_t admissionWidth = 0)
      : backing_(16, 4096, 4), pool_(backing_, 16),
        resources_(pool_, nullptr, nullptr),
        executor_(throwingStep),
        loop_(
            loopConfig(admissionWidth), resources_, executor_,
            [this, failReadyWrite](std::span<const uint8_t> bytes) {
              if (failReadyWrite) {
                throw std::runtime_error("injected output failure");
              }
              output_.insert(output_.end(), bytes.begin(), bytes.end());
            },
            test::readyStatusJson, protocol::ProtocolLimits{}) {
    backing_.commandInFlight = [this] { return loop_.commandInFlight(); };
  }

  Executor &executor() noexcept { return executor_; }
  engine::NativeRuntime &loop() noexcept { return loop_; }
  const std::vector<uint8_t> &output() const noexcept { return output_; }

private:
  static engine::NativeLoopConfig loopConfig(uint32_t admissionWidth) {
    engine::NativeLoopConfig config;
    config.engine.maxContext = 1024;
    config.engine.maxBatchWidth = admissionWidth;
    return config;
  }

  test::TestKvStorage backing_;
  KvPool pool_;
  engine::Cache resources_;
  Executor executor_;
  std::vector<uint8_t> output_;
  engine::NativeRuntime loop_;
};

void testAllNativeWarmupsPrecedeReady() {
  const EngineMemoryPlan plan = memoryPlan();
  Harness harness;
  require(!harness.loop().ready() && harness.output().empty(),
          "runtime became visible before warmup");
  auto report = engine::RuntimeBootstrap::requireWarmupAndAnnounce(
      plan, harness.executor(), [&] { return validActual(plan); },
      harness.loop());
  require(report.stage == RuntimeBootstrapStage::Ready && report.memoryAudit.valid &&
              harness.loop().ready() && !harness.output().empty(),
          "successful native bootstrap was incomplete");
  require(harness.executor().calls == expectedWarmupCalls(physicalWidth),
          "bootstrap did not warm fixed prefill and every physical decode width in order");
  require(harness.executor().lastPrefillRows == model::ExecutionLimits::prefillTokenBudget,
          "bootstrap memory warmup did not explicitly use maximum prefill rows");
  require(report.warmup.decodeBatches[2] == WarmupStepStatus::Complete,
          "bootstrap report omitted the real B3 graph");
}

RuntimeBootstrapReport warmup(Harness &harness, const EngineMemoryPlan &plan) {
  return RuntimeBootstrap::requireWarmupAndAnnounce(
      plan, harness.executor(), [&] { return validActual(plan); },
      harness.loop());
}

void requireReadyAtWidth(Harness &harness, const RuntimeBootstrapReport &report,
                         uint32_t width) {
  require(report.stage == RuntimeBootstrapStage::Ready && report.memoryAudit.valid &&
              harness.loop().ready(),
          "capped warmup did not become ready");
  const auto events = protocol::peer::decodeEvents(harness.output());
  require(events.size() == 1, "bootstrap did not emit one complete Ready frame");
  const auto *ready = std::get_if<protocol::ReadyEvent>(&events.front());
  require(ready && ready->maxConcurrentRequests == width,
          "Ready did not advertise the resolved admission width");
}

void testBudgetLimitedWarmupNarrowsRuntimeConcurrency() {
  const auto complete = memoryPlan().breakdown();
  for (uint32_t width = 1; width < physicalWidth; ++width) {
    // Enough for the requested lanes' state and the KV runway, with less
    // than one more lane's state to spare. This is a valid single-lane plan.
    const uint64_t ceiling = complete.minimumRequiredBytes +
                            (width - 1) * complete.laneStateBytes +
                            complete.laneStateBytes / 2;
    const EngineMemoryPlan plan = test::requireMemoryPlan(
        device(), test::modelMemoryProfile(2 * kGiB, 1 * kGiB, 1 * kGiB),
        ceiling);
    require(affordableBatchWidth(plan.breakdown()) == width,
            "memory affordability did not resolve the test width");
    Harness harness(-1, false, width);
    const auto report = warmup(harness, plan);
    requireReadyAtWidth(harness, report, width);
    require(harness.executor().calls == expectedWarmupCalls(width),
            "warmup attempted a decode width outside the admission cap");
    for (uint32_t lane = 0; lane < report.warmup.decodeBatches.size(); ++lane) {
      require(report.warmup.decodeBatches[lane] ==
                  (lane < width ? WarmupStepStatus::Complete
                                : WarmupStepStatus::Pending),
              "a width outside the admission cap was not left pending");
    }
  }
}

void testConfiguredAdmissionWidthCapsWarmupAndReady() {
  const EngineMemoryPlan plan = memoryPlan();
  constexpr uint32_t width = 2;
  Harness harness(-1, false, width);
  const auto report = warmup(harness, plan);
  requireReadyAtWidth(harness, report, width);
  require(harness.executor().calls == expectedWarmupCalls(width),
          "a configured admission cap did not bound the warmup ladder");
  for (uint32_t lane = 0; lane < report.warmup.decodeBatches.size(); ++lane) {
    require(report.warmup.decodeBatches[lane] ==
                (lane < width ? WarmupStepStatus::Complete
                              : WarmupStepStatus::Pending),
            "a capped warmup width was reported as memory-limited");
  }
}

void testOptionalAllocationFailuresAreMemoryLimited() {
  const EngineMemoryPlan plan = memoryPlan();
  std::vector<int> deniedWidths{-1};
  for (uint32_t width = 2; width <= physicalWidth; ++width)
    deniedWidths.push_back(static_cast<int>(width));
  for (int deniedWidth : deniedWidths) {
    for (bool denyRestore : {false, true}) {
      Harness harness;
      harness.executor().warmupHook = [&](int step, model::WarmupStepResult &) {
        if (step == deniedWidth || (step == compositeWarmupStep && denyRestore))
          throw metal::MetalAllocationError("injected allocation denial");
      };
      const auto report = warmup(harness, plan);
      requireReadyAtWidth(harness, report, physicalWidth);
      const uint32_t completedWidth =
          deniedWidth < 0 ? physicalWidth : uint32_t(deniedWidth - 1);
      std::vector<int> expected{0};
      for (uint32_t width = 1; width <= completedWidth; ++width)
        expected.push_back(static_cast<int>(width));
      if (deniedWidth >= 0)
        expected.push_back(deniedWidth);
      expected.push_back(compositeWarmupStep);
      require(harness.executor().calls == expected,
              "bootstrap retried wider batches after allocation denial");
      for (uint32_t lane = 0; lane < report.warmup.decodeBatches.size(); ++lane) {
        require(report.warmup.decodeBatches[lane] ==
                    (lane < completedWidth ? WarmupStepStatus::Complete
                                           : WarmupStepStatus::MemoryLimited),
                "allocation-limited decode status is incorrect");
      }
      require(report.warmup.compositeStateRestore ==
                  (denyRestore ? WarmupStepStatus::MemoryLimited
                               : WarmupStepStatus::Complete),
              "restore allocation denial was reported as a measured success");
    }
  }
}

void testResourceFailureClassificationSurvivesBootstrap() {
  for (RuntimeResourceStage stage : {RuntimeResourceStage::ModelLoading,
                                    RuntimeResourceStage::MemoryPlanning}) {
    for (RuntimeResourceFailure failure : {RuntimeResourceFailure::Other,
                                          RuntimeResourceFailure::HostCapacity,
                                          RuntimeResourceFailure::EngineCapacity,
                                          RuntimeResourceFailure::DriverAllocation}) {
      // Text must neither opt a generic error into retries nor opt a real
      // capacity shortage out. Preserve the diagnostics through wrapping.
      for (const char *message : {
               "currently available; close memory-heavy applications and retry",
               "different diagnostic wording"}) {
        RuntimeResourcesError resourceError(stage, message, "{\"budget\":1}",
                                             "budget details", failure);
        RuntimeBootstrapError error(resourceError);
        const auto &report = error.report();
        require(report.stage == RuntimeBootstrapStage::ResourceAssembly &&
                    report.resourceFailure == failure &&
                    report.message == message &&
                    report.memoryPlanJson == "{\"budget\":1}" &&
                    report.budgetDescription == "budget details",
                "bootstrap lost resource failure classification or diagnostics");
      }
    }
  }
  RuntimeResourcesError unclassified(RuntimeResourceStage::BackendCreation,
                                      "currently available; close memory-heavy ");
  require(RuntimeBootstrapError(unclassified).report().resourceFailure ==
              RuntimeResourceFailure::Other,
          "resource error became retryable without explicit classification");
}

void testRequiredWarmupPreservesAllocationFailure() {
  const EngineMemoryPlan plan = memoryPlan();
  for (auto failure : {metal::AllocationFailure::HostPressure,
                       metal::AllocationFailure::EngineBudget,
                       metal::AllocationFailure::DriverRejected}) {
    Harness harness;
    harness.executor().warmupHook =
        [failure](int step, model::WarmupStepResult &) {
          if (step == 0)
            throw metal::MetalAllocationError("required allocation", failure);
        };
    try {
      static_cast<void>(warmup(harness, plan));
      throw std::runtime_error("required allocation refusal announced ready");
    } catch (const RuntimeBootstrapError &error) {
      require(error.report().resourceFailure == resourceAllocationFailure(failure) &&
                  !harness.loop().ready() && harness.output().empty(),
              "required warmup erased allocation refusal classification");
    }
  }
}

void testFinalHostPressurePreventsReady() {
  const EngineMemoryPlan plan = memoryPlan();
  Harness harness;
  try {
    static_cast<void>(RuntimeBootstrap::requireWarmupAndAnnounce(
        plan, harness.executor(),
        []() -> ActualMemoryReport {
          throw metal::MetalAllocationError("pressure after warmup",
                                             metal::AllocationFailure::HostPressure);
        }, harness.loop()));
    throw std::runtime_error("final pressure check announced ready");
  } catch (const RuntimeBootstrapError &error) {
    require(error.report().resourceFailure == RuntimeResourceFailure::HostCapacity &&
                !harness.loop().ready() && harness.output().empty(),
            "final host pressure lost retryability or announced ready");
  }
}

void testWarmupErrorsCannotMasqueradeAsMemoryLimits() {
  enum class Failure {
    Allocation, Backend, General, ZeroTime, InfiniteTime, NanTime
  };
  std::vector<int> steps{0};
  std::vector<RuntimeBootstrapStage> stages{
      RuntimeBootstrapStage::MaximumPrefill};
  for (uint32_t width = 1; width <= physicalWidth; ++width) {
    steps.push_back(static_cast<int>(width));
    stages.push_back(RuntimeBootstrapStage::DecodeWarmup);
  }
  steps.push_back(compositeWarmupStep);
  stages.push_back(RuntimeBootstrapStage::CompositeStateRestore);
  const EngineMemoryPlan plan = memoryPlan();
  for (size_t stepIndex = 0; stepIndex < steps.size(); ++stepIndex) {
    const int step = steps[stepIndex];
    for (Failure failure : {Failure::Allocation, Failure::Backend,
                            Failure::General, Failure::ZeroTime,
                            Failure::InfiniteTime, Failure::NanTime}) {
      if (failure == Failure::Allocation &&
          ((step >= 2 && step <= static_cast<int>(physicalWidth)) ||
           step == compositeWarmupStep))
        continue; // Only these paths may skip a real allocation refusal.
      Harness harness;
      harness.executor().warmupHook =
          [&](int current, model::WarmupStepResult &result) {
            if (current != step)
              return;
            switch (failure) {
            case Failure::Allocation:
              throw metal::MetalAllocationError("injected required allocation");
            case Failure::Backend:
              throw metal::MetalBackendError("injected GPU command failure");
            case Failure::General:
              throw std::runtime_error("injected general warmup failure");
            case Failure::ZeroTime:
              result.wallSeconds = 0.0;
              break;
            case Failure::InfiniteTime:
              result.wallSeconds = std::numeric_limits<double>::infinity();
              break;
            case Failure::NanTime:
              result.wallSeconds = std::numeric_limits<double>::quiet_NaN();
              break;
            }
          };
      try {
        static_cast<void>(warmup(harness, plan));
        throw std::runtime_error("invalid warmup announced ready");
      } catch (const RuntimeBootstrapError &error) {
        require(error.report().stage == stages[stepIndex] &&
                    (failure == Failure::Allocation ||
                     error.report().resourceFailure == RuntimeResourceFailure::Other) &&
                    !harness.loop().ready() &&
                    harness.output().empty() &&
                    harness.executor().calls.back() == step,
                "warmup failure was swallowed as a memory-limited success");
      }
    }
  }
}

void testExceptionsMemoryAndReadyWriteAreFailClosed() {
  const EngineMemoryPlan plan = memoryPlan();
  {
    Harness harness(3);
    try {
      static_cast<void>(engine::RuntimeBootstrap::requireWarmupAndAnnounce(
          plan, harness.executor(), [] { return ActualMemoryReport{}; },
          harness.loop()));
      throw std::runtime_error("warmup exception announced ready");
    } catch (const engine::RuntimeBootstrapError &error) {
      require(error.report().stage ==
                      engine::RuntimeBootstrapStage::DecodeWarmup &&
                  !harness.loop().ready(),
              "warmup exception was not contained");
    }
  }
  {
    Harness harness;
    try {
      static_cast<void>(engine::RuntimeBootstrap::requireWarmupAndAnnounce(
          plan, harness.executor(), [] { return ActualMemoryReport{}; },
          harness.loop()));
      throw std::runtime_error("invalid memory report announced ready");
    } catch (const engine::RuntimeBootstrapError &error) {
      require(error.report().stage ==
                      engine::RuntimeBootstrapStage::MemoryAudit &&
                  !harness.loop().ready(),
              "invalid memory report escaped the audit");
    }
  }
  {
    Harness harness(-1, true);
    try {
      static_cast<void>(engine::RuntimeBootstrap::requireWarmupAndAnnounce(
          plan, harness.executor(), [&] { return validActual(plan); },
          harness.loop()));
      throw std::runtime_error("failed Ready write left runtime ready");
    } catch (const engine::RuntimeBootstrapError &error) {
      require(error.report().stage ==
                      engine::RuntimeBootstrapStage::AnnounceReady &&
                  !harness.loop().ready() && harness.output().empty(),
              "Ready write failure left a visible runtime");
    }
  }
}

void testStartupRetryWindowOpensAtFirstFailure() {
  using namespace std::chrono_literals;
  RuntimeBootstrapReport failure;
  failure.resourceFailure = RuntimeResourceFailure::HostCapacity;
  StartupRetryWindow window(30s);
  // A slow start fails for the first time minutes in.
  const auto first = StartupRetryWindow::Clock::time_point{} + 5min;
  require(window.retryUntil(failure, first) == first + 30s &&
              window.retryUntil(failure, first + 29s) == first + 30s &&
              !window.retryUntil(failure, first + 30s),
          "the startup retry window did not open at the first failure");
  // A retry that fails later in startup made progress: a new window opens.
  // Failing again at that stage or before does not extend it.
  failure.stage = RuntimeBootstrapStage::MaximumPrefill;
  require(window.retryUntil(failure, first + 40s) == first + 70s,
          "progress to a later startup stage did not open a new window");
  for (auto stage : {RuntimeBootstrapStage::MaximumPrefill,
                     RuntimeBootstrapStage::ResourceAssembly}) {
    failure.stage = stage;
    require(window.retryUntil(failure, first + 50s) == first + 70s,
            "a failure without progress extended the retry window");
  }
  failure.resourceFailure = RuntimeResourceFailure::DriverAllocation;
  require(StartupRetryWindow(30s).retryUntil(failure, first) == first + 30s,
          "a driver allocation failure was not retried");
  for (auto other : {RuntimeResourceFailure::Other,
                     RuntimeResourceFailure::EngineCapacity}) {
    failure.resourceFailure = other;
    require(!StartupRetryWindow(30s).retryUntil(failure, first),
            "a failure that cannot recover was retried");
  }
}

class ScopedBatchWidthEnv final {
public:
  explicit ScopedBatchWidthEnv(const char *value) {
    if (const char *existing = std::getenv("RICHENGINE_MAX_BATCH_WIDTH"))
      previous_ = existing;
    if (value)
      setenv("RICHENGINE_MAX_BATCH_WIDTH", value, 1);
    else
      unsetenv("RICHENGINE_MAX_BATCH_WIDTH");
  }
  ~ScopedBatchWidthEnv() {
    if (previous_)
      setenv("RICHENGINE_MAX_BATCH_WIDTH", previous_->c_str(), 1);
    else
      unsetenv("RICHENGINE_MAX_BATCH_WIDTH");
  }

private:
  std::optional<std::string> previous_;
};

void testBatchWidthResolutionPrecedenceAndClamps() {
  const EngineMemoryPlan plan = memoryPlan();
  const EngineMemoryBreakdown &budget = plan.breakdown();
  {
    const ScopedBatchWidthEnv unset(nullptr);
    const uint32_t automatic = affordableBatchWidth(budget);
    require(resolveMaximumBatchWidth(0, budget) == automatic &&
                resolveMaximumBatchWidth(2, budget) == 2 &&
                resolveMaximumBatchWidth(physicalWidth + 99, budget) ==
                    physicalWidth,
            "configured or automatic admission width resolved incorrectly");
  }
  {
    const ScopedBatchWidthEnv narrow("1");
    require(resolveMaximumBatchWidth(3, budget) == 1,
            "the environment did not override the configured width");
  }
  {
    const ScopedBatchWidthEnv wide("999999");
    require(resolveMaximumBatchWidth(0, budget) == physicalWidth,
            "a wide environment override did not clamp to the ABI width");
  }
  for (const char *invalid : {"", "0", "abc", "2x"}) {
    const ScopedBatchWidthEnv ignored(invalid);
    require(resolveMaximumBatchWidth(2, budget) == 2,
            "an invalid environment override did not fall back to config");
  }

  EngineMemoryBreakdown narrow = budget;
  const uint64_t runway =
      kvRunwayPages(narrow.kvExtentPages) * narrow.kvPageBytes;
  narrow.dynamicBudgetBytes = runway + 2 * narrow.laneStateBytes +
                              narrow.laneStateBytes / 2;
  const ScopedBatchWidthEnv unset(nullptr);
  require(resolveMaximumBatchWidth(0, narrow) == 2,
          "automatic admission width did not follow memory affordability");
}

// The disk tier suggestion follows the plan within the host's headroom
// beyond its reserve and the warning margin; a host with no more than those
// holds nothing.
void testMemoryMayNotHoldBeyondHostHeadroom() {
  const EngineMemoryPlan plan = memoryPlan();
  const auto &budget = plan.breakdown();
  const uint64_t held = EngineMemoryPolicy::hostAvailableReserveBytes(
                            budget.physicalMemoryBytes) +
                        kHostWarningMarginBytes;
  const uint64_t available = held + budget.minimumRequiredBytes + 64 * kMiB;
  const uint32_t fits = plan.contextTokensWithin(available - held);
  require(fits && fits < plan.maximumContextTokens() &&
              !memoryMayNotHold(plan, available, fits) &&
              memoryMayNotHold(plan, available, fits + 1) &&
              !memoryMayNotHold(plan, 64 * kGiB, plan.maximumContextTokens()) &&
              memoryMayNotHold(plan, held, 1),
          "the disk tier suggestion does not follow the host's headroom");
}

// The parser's limits follow the model: prompts and outputs up to the served
// context, the engine's step and draft query rows, and a mask row of the
// vocabulary for each draft query and the anchor.
void testProtocolLimitsFollowTheModel() {
  model::ModelCapabilities capabilities;
  capabilities.vocabularySize = 248320;
  const protocol::ProtocolLimits limits = protocolLimitsFor(capabilities, 4096);
  require(limits.maxMaskWords ==
                  model::maskWordsPerToken(capabilities.vocabularySize) *
                      (model::ExecutionLimits::draftQueryRows + 1) &&
              limits.maxSimulationTokens == model::ExecutionLimits::draftQueryRows &&
              limits.maxTokenBatch == model::ExecutionLimits::maximumStepTokens &&
              limits.maxPromptTokens == 4096 &&
              limits.maxLogicalOutputTokens == 4096,
          "the protocol limits do not follow the model and the served context");
}

} // namespace

int main() {
  try {
    testInstalledManifestBindsExecutionGeometry();
    testDenseManifestSelectsTargetByHiddenSize();
    testSourceModelSelectsDenseFamilyByLayers();
    testSourceModelConfigs();
    testRuntimeCacheIdentityReportsTheLoadedModel();
    testAllNativeWarmupsPrecedeReady();
    testBudgetLimitedWarmupNarrowsRuntimeConcurrency();
    testConfiguredAdmissionWidthCapsWarmupAndReady();
    testOptionalAllocationFailuresAreMemoryLimited();
    testResourceFailureClassificationSurvivesBootstrap();
    testRequiredWarmupPreservesAllocationFailure();
    testFinalHostPressurePreventsReady();
    testWarmupErrorsCannotMasqueradeAsMemoryLimits();
    testExceptionsMemoryAndReadyWriteAreFailClosed();
    testStartupRetryWindowOpensAtFirstFailure();
    testBatchWidthResolutionPrecedenceAndClamps();
    testMemoryMayNotHoldBeyondHostHeadroom();
    testProtocolLimitsFollowTheModel();
    std::cout << "native bootstrap tests passed\n";
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "native bootstrap tests failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
