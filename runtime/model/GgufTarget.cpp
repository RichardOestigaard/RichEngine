#include "model/GgufTarget.hpp"
#include "model/GgufExpertStream.hpp"
#include "model/GgufPreparation.hpp"

#include "metal/abi/Gguf.h"

#include <algorithm>
#include <cctype>

namespace richengine::model {

// The GGUF geometry of a target's layout. The GGUF schema the arch implies
// names the metadata keys and tensor schema the image planner reads:
// "llama" the dense target, "granite" Granite 4.2's llama tensors plus the
// fixed attention multiplier and the unit embedding/residual/logit scales,
// "lfm2"/"lfm2moe" the LFM2 targets — tied embeddings and the shared-
// expert-free sigmoid MoE with leading dense-FFN layers — and the hybrids
// the empty arch that resolves to "qwen35"/"qwen35moe" on the MoE split.
gguf::TargetGeometry ggufTargetGeometry(const TargetLayout &layout) {
  if (layout.packedOnly && layout.ggufArch != "maxwell-moe" && layout.ggufArch != "qwen4exp")
    throw std::invalid_argument("Gemma 4 targets load from packed files only");
  gguf::TargetGeometry geometry;
  geometry.layers = layout.layers;
  geometry.hiddenSize = layout.hiddenSize;
  geometry.vocabularySize = layout.vocabularySize;
  geometry.intermediateSize = layout.intermediateSize;
  geometry.gdnKeyHeads = layout.gdnKeyHeads;
  geometry.gdnValueHeads = layout.gdnValueHeads;
  geometry.gdnHeadDimension = layout.gdnHeadDimension;
  geometry.convolutionDimension = layout.convolutionDimension;
  // The conv-only mixers declare their taps; the GDN hybrids' geometry
  // keeps the zero that defaults to kGdnConvolutionTaps.
  if (!layout.gdnHeadDimension) geometry.convolutionTaps = layout.convolutionTaps;
  geometry.attentionWidth = layout.attentionWidth;
  geometry.attentionKvHeads = layout.attentionKvHeads;
  geometry.attentionHeadDimension = layout.attentionHeadDimension;
  geometry.rotaryPairs = layout.rotaryPairs;
  geometry.rotaryTheta = layout.rotaryTheta;
  geometry.fullAttentionPeriod = layout.fullAttentionPeriod;
  geometry.attentionMask = layout.attentionMask;
  geometry.globalAttentionMask = layout.globalAttentionMask;
  geometry.altRotaryTheta = layout.altRotaryTheta;
  geometry.slidingWindowTokens = layout.slidingWindowTokens;
  geometry.attentionGateRows = layout.attentionGateRows;
  geometry.sandwichNorm = layout.sandwichNorm;
  if (layout.rmsEpsilon) geometry.rmsEpsilon = layout.rmsEpsilon;
  geometry.attentionScale = layout.attentionScale;
  // The packed query rows interleave a gate row each on the hybrids alone.
  geometry.attentionQueryGate = layout.attentionQueryStride == 2;
  geometry.attentionQkNorm = layout.attentionQkNorm;
  if (layout.ffnKind == FfnKind::SparseMoe) {
    geometry.experts = layout.experts;
    geometry.expertsPerToken = layout.expertsPerToken;
    geometry.expertIntermediateSize = layout.expertIntermediateSize;
    geometry.leadingDenseLayers = layout.denseLayers;
    geometry.sharedExpert = layout.moeSharedExpert;
  }
  geometry.arch = std::string(layout.ggufArch);
  if (layout.ggufArch == "maxwell-moe") {
    // The Maxwell (maxwell-moe) extras: the MBSA indexer, the mHC modules
    // and HC head, and the MoE's selection bias beside its wider ungated
    // shared expert.
    geometry.indexerHeads = layout.indexerHeads;
    geometry.indexerHeadDimension = layout.indexerHeadDimension;
    geometry.indexerBlockTokens = layout.indexerBlockTokens;
    geometry.indexerPrefixBlocks = layout.indexerPrefixBlocks;
    geometry.indexerLocalBlocks = layout.indexerLocalBlocks;
    geometry.indexerRemoteBlocks = layout.indexerRemoteBlocks;
    geometry.mhcMixWidth = layout.mhcMixWidth;
    geometry.mhcStreams = layout.hyperConnections;
    geometry.mhcSinkhornIterations = layout.mhcSinkhornIterations;
    geometry.mhcHead = layout.mhcHead;
    // layout.moeSharedExpert is false because the shared expert runs
    // beside the routed block, but the GGUF carries its shexp tensors.
    geometry.sharedExpert = true;
    geometry.expertBias = true;
    geometry.sharedIntermediateSize = layout.sharedIntermediateSize;
    // The one MTP block the maxwell-moe GGUFs ship (nextn_predict_layers;
    // requireMaxwellMetadata accounts for it in block_count).
    geometry.mtpLayers = 1;
  }
  if (layout.ggufArch == "qwen4exp") {
    geometry.hyperConnections = layout.hyperConnections;
    geometry.hyperRank = layout.hyperRank;
    geometry.indexerHeads = layout.indexerHeads;
    geometry.indexerHeadDimension = layout.indexerHeadDimension;
    geometry.indexerTopBlocks = layout.indexerTopBlocks;
    geometry.packedExpertWidth = layout.packedExpertWidth;
    geometry.indexerBlockTokens = layout.indexerBlockTokens;
    geometry.pleLayer = layout.pleLayer;
    geometry.pleNgram = layout.pleNgram;
    geometry.pleHeadsPerNgram = layout.pleHeadsPerNgram;
    geometry.pleHeadDimension = layout.pleHeadDimension;
    geometry.pleConvolutionTaps = layout.pleConvolutionTaps;
    // qwen4exp GGUFs that embed the Nextn block carry it at blk.layers;
    // planMtpImage validates the metadata/tensor inventory when a family
    // binds it as the draft.
    geometry.mtpLayers = 1;
  }
  if (layout.ggufArch == "nemotron_h_moe") {
    // The nemotron extras: the MoE-only blocks' mask, the Mamba-2
    // geometry and the sigmoid router's per-expert bias beside its
    // ungated shared expert (expertBias carries both facts — the MoE
    // block routes the shared slot at unit weight).
    geometry.moeMask = layout.moeMask;
    geometry.mambaHeads = layout.mambaHeads;
    geometry.mambaHeadDimension = layout.mambaHeadDimension;
    geometry.mambaGroups = layout.mambaGroups;
    geometry.mambaStateSize = layout.mambaStateSize;
    geometry.mambaInnerSize = layout.mambaInnerSize;
    geometry.mambaTimeStepRank = layout.mambaTimeStepRank;
    geometry.mambaInputRows = layout.packedGdnWidth;
    geometry.expertBias = true;
    geometry.sharedIntermediateSize = layout.sharedIntermediateSize;
    // The sigmoid router's scaling factor and, Bolt's LatentMoE only, the
    // latent width the routed experts read and write (zero on Lightning,
    // whose experts span the hidden size).
    geometry.expertWeightsScale = layout.moeRoutedScale;
    geometry.moeLatentSize = layout.moeLatentSize;
  }
  // The LFM2 targets tie their output head to the token embedding.
  geometry.tiedOutput = layout.tiedOutput;
  return geometry;
}
namespace {

// Parses NAME-0000K-of-0000N.gguf. GGUF split numbers are fixed-width in
// practice; accepting any digit run keeps this a filename convention check,
// not a metadata decision (the headers pin the real count).
bool splitPartName(const std::string &name, std::string &base, uint32_t &index, uint32_t &count) {
  if (name.size() < 20 || !name.ends_with(".gguf")) return false;
  const size_t of = name.rfind("-of-");
  if (of == std::string::npos || of + 4 >= name.size() - 5) return false;
  const size_t dash = name.rfind('-', of - 1);
  if (dash == std::string::npos) return false;
  const auto number = [&](size_t first, size_t size, uint32_t &value) {
    if (!size || size > 5) return false;
    value = 0;
    for (size_t i = 0; i < size; ++i) {
      if (!std::isdigit(static_cast<unsigned char>(name[first + i]))) return false;
      value = value * 10 + uint32_t(name[first + i] - '0');
    }
    return true;
  };
  if (!number(dash + 1, of - dash - 1, index) ||
      !number(of + 4, name.size() - 5 - (of + 4), count))
    return false;
  base = name.substr(0, dash);
  return index && count && index <= count;
}

} // namespace

std::vector<std::filesystem::path> findTargetGgufs(const std::filesystem::path &directory) {
  std::vector<std::filesystem::path> files;
  std::error_code error;
  for (const auto &entry : std::filesystem::directory_iterator(directory, error))
    if (entry.path().extension() == ".gguf") files.push_back(entry.path());
  if (error) throw GgufError("cannot list target directory: " + directory.string());
  if (files.empty()) throw GgufError("target directory holds no GGUF: " + directory.string());
  std::sort(files.begin(), files.end());
  if (files.size() == 1) return files;
  struct Part { uint32_t index; std::filesystem::path path; };
  std::string base;
  uint32_t count = 0;
  std::vector<Part> parts;
  for (const std::filesystem::path &path : files) {
    std::string partBase;
    uint32_t index = 0, partCount = 0;
    if (!splitPartName(path.filename().string(), partBase, index, partCount) ||
        (!base.empty() && (partBase != base || partCount != count)))
      throw GgufError("target directory holds more than one GGUF: " + directory.string());
    base = partBase;
    count = partCount;
    parts.push_back({index, path});
  }
  if (parts.size() != count) throw GgufError("target directory holds an incomplete split GGUF: " + directory.string());
  std::sort(parts.begin(), parts.end(), [](const Part &a, const Part &b) { return a.index < b.index; });
  std::vector<std::filesystem::path> result;
  for (uint32_t index = 1; index <= count; ++index) {
    if (parts[index - 1].index != index)
      throw GgufError("target directory holds an incomplete split GGUF: " + directory.string());
    result.push_back(parts[index - 1].path);
  }
  return result;
}

std::filesystem::path findTargetGguf(const std::filesystem::path &directory) {
  std::filesystem::path found;
  std::error_code error;
  for (const auto &entry : std::filesystem::directory_iterator(directory, error)) {
    if (entry.path().extension() != ".gguf") continue;
    if (!found.empty()) throw GgufError("target directory holds more than one GGUF: " + directory.string());
    found = entry.path();
  }
  if (error) throw GgufError("cannot list target directory: " + directory.string());
  if (found.empty()) throw GgufError("target directory holds no GGUF: " + directory.string());
  return found;
}

GgufTargetLoader::GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                   const std::filesystem::path &path, const gguf::TargetGeometry &geometry)
    : GgufTargetLoader(backend, images, std::vector<std::filesystem::path>{path}, geometry) {}

GgufTargetLoader::GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                                   const std::vector<std::filesystem::path> &paths,
                                   const gguf::TargetGeometry &geometry)
    : backend_(backend), images_(images), planned_(std::make_shared<Planned>(paths)) {
  planned_->geometry = geometry;
  const GgufFile file(planned_->parts());
  rotation_ = file.rotation();
  planned_->images = gguf::planImages(file, geometry);
  if (geometry.streamExperts) {
    gguf::TargetGeometry resident = geometry;
    resident.streamExperts = false;
    planned_->fullImages = gguf::planImages(file, resident);
  }
}

std::filesystem::path GgufTargetLoader::ensureExpertStream(uint32_t index) {
  if (!planned_->geometry.streamExperts || index >= planned_->fullImages.size() - 2)
    throw GgufError("target layer has no expert-stream plan");
  const std::filesystem::path path =
      ggufExpertStreamPath(planned_->source.path(), index);
  ensureGgufExpertStream(backend_, planned_->source, planned_->fullImages[index],
                         path, index, sourceBytes());
  return path;
}

uint64_t GgufTargetLoader::sourceBytes() const {
  uint64_t bytes = 0;
  for (const auto &source : planned_->owned) bytes += source->bytes();
  return bytes;
}

bool GgufTargetLoader::streamsExperts() const noexcept {
  return planned_->geometry.streamExperts;
}

WeightFile GgufTargetLoader::open(size_t index) {
  const gguf::Image &plan = planned_->images[index];
  return images_.load({"target/" + plan.name, plan.magic, plan.layer, plan.type, plan.bytes,
                       [&backend = backend_, planned = planned_, index](std::span<uint8_t>,
                                                                         const metal::MetalBuffer &buffer) {
                         writeGgufImage(backend, planned->source, buffer, planned->images[index]);
                         planned->source.checkUnchanged();
                       }});
}

namespace {
[[nodiscard]] bool hasPleTable(const std::vector<gguf::Image> &images) {
  return !images.empty() && images.back().name == "ple.bin";
}
}

WeightFile GgufTargetLoader::layer(uint32_t index) {
  if (index >= planned_->images.size() - (hasPleTable(planned_->images) ? 3 : 2))
    throw GgufError("target layer is out of range");
  return open(index);
}

WeightFile GgufTargetLoader::head() {
  return open(planned_->images.size() - (hasPleTable(planned_->images) ? 3 : 2));
}

WeightFile GgufTargetLoader::embedding() {
  return open(planned_->images.size() - (hasPleTable(planned_->images) ? 2 : 1));
}

WeightFile GgufTargetLoader::pleTable() {
  if (!hasPleTable(planned_->images)) throw GgufError("target GGUF has no PLE table image");
  return open(planned_->images.size() - 1);
}

std::vector<double> GgufTargetLoader::numericArray(std::string_view key) const {
  const GgufFile file(planned_->parts());
  const auto values = file.numericArray(key);
  if (!values) return {};
  return {values->begin(), values->end()};
}

std::optional<uint64_t> GgufTargetLoader::unsignedValue(std::string_view key) const {
  const GgufFile file(planned_->parts());
  return file.unsignedValue(key);
}

GgufPleTableRows GgufTargetLoader::pleTableRows() const {
  const GgufFile file(planned_->parts());
  const GgufTensor *tensor = file.find("per_layer_token_embd.weight");
  if (!tensor) throw GgufError("target GGUF lacks per_layer_token_embd.weight");
  uint32_t format = gguf_format_of(tensor->type);
  // llama.cpp's ggml type 6 is Q5_0, which only the PLE row gather consumes.
  if (format == GGUF_FMT_COUNT && tensor->type == 6)
    format = GGUF_FMT_Q50_EMBED;
  if (format == GGUF_FMT_COUNT || tensor->columns() != planned_->geometry.pleHeadDimension ||
      tensor->bytes % tensor->rows())
    throw GgufError("target GGUF PLE table rows are inconsistent");
  const WeightSource &part = file.tensorSource(*tensor);
  std::shared_ptr<const WeightSource> shared(planned_, &part);
  GgufPleTableRows rows;
  rows.source = std::move(shared);
  rows.rows = {"target/ple-table.bin", tensor->rows(),
               static_cast<uint32_t>(tensor->bytes / tensor->rows()),
               part.dataOffset() + tensor->offset};
  rows.rows.validate();
  rows.planeBytes = tensor->bytes;
  rows.format = format;
  rows.record = {"target/ple-table.bin", "gguf", 0, 0, tensor->bytes, {}};
  return rows;
}

bool GgufTargetLoader::hasMtp() const {
  const GgufFile file(planned_->parts());
  return file.hasEmbeddedNextn(planned_->geometry.layers);
}

WeightFile GgufTargetLoader::mtp() {
  const GgufFile file(planned_->parts());
  const gguf::Image plan = gguf::planMtpImage(file, planned_->geometry);
  return images_.load({"target/" + plan.name, plan.magic, plan.layer, plan.type, plan.bytes,
                       [&backend = backend_, planned = planned_, plan](std::span<uint8_t>,
                                                                       const metal::MetalBuffer &buffer) {
                         writeGgufImage(backend, planned->source, buffer, plan);
                         planned->source.checkUnchanged();
                       }});
}

std::filesystem::path findMtpSidecarGguf(const std::filesystem::path &directory) {
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error)) return {};
  std::filesystem::path found;
  for (const auto &entry : std::filesystem::directory_iterator(directory, error)) {
    if (entry.path().extension() != ".gguf") continue;
    if (!found.empty())
      throw GgufError("draft directory holds more than one GGUF: " + directory.string());
    found = entry.path();
  }
  if (error) throw GgufError("cannot list draft directory: " + directory.string());
  return found;
}

WeightFile loadGgufMtpSidecarImage(metal::MetalBackend &backend, WeightImages &images,
                                   const std::filesystem::path &path,
                                   const gguf::TargetGeometry &geometry) {
  // The sidecar is one self-contained GGUF whose MTP block keeps the trunk
  // GGUF's blk.<layers> numbering, so the embedded block's image plan
  // applies unchanged; the embedding and output head it also ships are
  // never read.
  auto source = std::make_shared<WeightSource>(path);
  const GgufFile file(*source);
  const gguf::Image plan = gguf::planMtpImage(file, geometry);
  return images.load({"draft/" + plan.name, plan.magic, plan.layer, plan.type, plan.bytes,
                      [&backend, source, plan](std::span<uint8_t>, const metal::MetalBuffer &buffer) {
                        writeGgufImage(backend, *source, buffer, plan);
                        source->checkUnchanged();
                      }});
}

} // namespace richengine::model
