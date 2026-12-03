#include "model/SafetensorsCheckpoint.hpp"
#include "Checked.hpp"
#include "model/WeightStore.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <set>

namespace richengine::model {
namespace {

uint64_t number(id value) {
  if (![value isKindOfClass:[NSNumber class]] || CFGetTypeID((__bridge CFTypeRef)value) == CFBooleanGetTypeID())
    throw WeightStoreError("safetensors metadata requires an integer");
  const double real = [value doubleValue];
  // The checks run on the value as a double, which holds every integer
  // exactly only up to 2^53 - 1; larger values, far beyond any tensor shape
  // or file offset, are rejected rather than checked inexactly.
  if (!std::isfinite(real) || real < 0 || real > 9007199254740991.0 || std::floor(real) != real)
    throw WeightStoreError("invalid safetensors integer");
  return [value unsignedLongLongValue];
}

NSDictionary *object(NSData *data) {
  if (!data) throw WeightStoreError("unreadable safetensors JSON");
  id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
  if (![parsed isKindOfClass:[NSDictionary class]]) throw WeightStoreError("invalid safetensors JSON object");
  return parsed;
}

uint32_t elementBytes(const std::string &type) {
  if (type == "BF16" || type == "F16" || type == "I16" || type == "U16") return 2;
  if (type == "F32" || type == "I32" || type == "U32") return 4;
  if (type == "F64" || type == "I64" || type == "U64") return 8;
  if (type == "BOOL" || type == "I8" || type == "U8") return 1;
  throw WeightStoreError("unsupported safetensors dtype: " + type);
}

using TensorIndex = std::map<std::string, SourceTensor, std::less<>>;

// A shard's tensor record: its dtype, shape and bytes [begin, end) of the
// file's dataBytes of tensor data.
SourceTensor tensorRecord(NSDictionary *record, const WeightSource &file, uint64_t dataBytes) {
  if (![record isKindOfClass:[NSDictionary class]] || ![record[@"dtype"] isKindOfClass:[NSString class]] ||
      ![record[@"shape"] isKindOfClass:[NSArray class]] || ![record[@"data_offsets"] isKindOfClass:[NSArray class]] ||
      [record[@"data_offsets"] count] != 2)
    throw WeightStoreError("invalid safetensors record");
  if ([record[@"shape"] count] > 8) throw WeightStoreError("source tensor metadata exceeds bounds");
  SourceTensor tensor;
  tensor.file = &file;
  tensor.dtype = [record[@"dtype"] UTF8String];
  tensor.bytes = elementBytes(tensor.dtype);
  for (id dimension in record[@"shape"]) {
    tensor.shape.push_back(number(dimension));
    tensor.bytes = checkedMultiply<WeightStoreError>(tensor.bytes, tensor.shape.back(), "source tensor size");
  }
  const uint64_t begin = number(record[@"data_offsets"][0]);
  const uint64_t end = number(record[@"data_offsets"][1]);
  if (end < begin || end - begin != tensor.bytes || end > dataBytes)
    throw WeightStoreError("safetensors data range is invalid");
  tensor.offset = begin;
  return tensor;
}

// Adds the tensors of a shard's header to tensors, whose count and the
// checkpoint's metadataBytes are bounded, and sets where its data starts.
void indexShard(WeightSource &file, TensorIndex &tensors, uint64_t &metadataBytes) {
  if (file.bytes() < 8) throw WeightStoreError("truncated safetensors file");
  uint64_t headerBytes = 0;
  readWeightBytes(file.descriptor(), 0, {reinterpret_cast<uint8_t *>(&headerBytes), 8});
  if (!headerBytes || headerBytes > 1024 * 1024 || headerBytes > file.bytes() - 8 ||
      (metadataBytes += headerBytes) > 4 * 1024 * 1024)
    throw WeightStoreError("safetensors header exceeds metadata or file bounds");
  file.setDataOffset(8 + headerBytes);
  NSMutableData *header = [NSMutableData dataWithLength:headerBytes];
  readWeightBytes(file.descriptor(), 8, {static_cast<uint8_t *>(header.mutableBytes), static_cast<size_t>(headerBytes)});
  NSDictionary *index = object(header);
  std::vector<std::pair<uint64_t, uint64_t>> ranges;
  for (id key in index) {
    if (![key isKindOfClass:[NSString class]] || [key lengthOfBytesUsingEncoding:NSUTF8StringEncoding] > 1024)
      throw WeightStoreError("invalid tensor name");
    if ([key isEqualToString:@"__metadata__"]) continue;
    if (tensors.size() == 16384) throw WeightStoreError("source tensor metadata exceeds bounds");
    SourceTensor tensor = tensorRecord(index[key], file, file.bytes() - file.dataOffset());
    if (tensor.bytes) ranges.emplace_back(tensor.offset, tensor.offset + tensor.bytes);
    const std::string name = [key UTF8String];
    if (!tensors.emplace(name, std::move(tensor)).second)
      throw WeightStoreError("duplicate source tensor: " + name);
  }
  std::sort(ranges.begin(), ranges.end());
  for (size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second) throw WeightStoreError("overlapping source tensors");
}

// The .safetensors shards of directory, in name order.
std::vector<std::filesystem::path> shardPaths(const std::filesystem::path &directory) {
  std::vector<std::filesystem::path> paths;
  for (const auto &entry : std::filesystem::directory_iterator(directory))
    if (entry.path().extension() == ".safetensors") {
      if (paths.size() == 1024) throw WeightStoreError("too many source shards");
      paths.push_back(entry.path());
    }
  if (paths.empty()) throw WeightStoreError("source contains no safetensors weights");
  std::sort(paths.begin(), paths.end());
  return paths;
}

} // namespace

struct SafetensorsCheckpoint::Impl {
  std::vector<std::unique_ptr<WeightSource>> files;
  TensorIndex tensors;
  NSDictionary *quantization = nil;
  NSDictionary *textConfig = nil;

  void readConfiguration(const std::filesystem::path &path) {
    if (!std::filesystem::exists(path) || std::filesystem::file_size(path) > 1024 * 1024)
      throw WeightStoreError("cannot read " + path.string());
    NSData *configuration = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]];
    if (!configuration) throw WeightStoreError("cannot read " + path.string());
    NSDictionary *config = object(configuration);
    id quantizationConfig = config[@"quantization"] ?: config[@"quantization_config"];
    if (quantizationConfig && ![quantizationConfig isKindOfClass:[NSDictionary class]])
      throw WeightStoreError("invalid source quantization configuration");
    quantization = quantizationConfig;
    textConfig = config[@"text_config"] ?: config;
    if (![textConfig isKindOfClass:[NSDictionary class]])
      throw WeightStoreError("source has no text model configuration");
  }
};

SafetensorsCheckpoint::SafetensorsCheckpoint(const std::filesystem::path &directory)
    : impl_(std::make_unique<Impl>()) {
  @autoreleasepool {
    impl_->readConfiguration(directory / "config.json");
    uint64_t metadataBytes = 0;
    for (const auto &path : shardPaths(directory)) {
      @autoreleasepool {
        auto file = std::make_unique<WeightSource>(path);
        indexShard(*file, impl_->tensors, metadataBytes);
        impl_->files.push_back(std::move(file));
      }
    }
  }
}

SafetensorsCheckpoint::SafetensorsCheckpoint(
    const std::filesystem::path &path, bool singleFile)
    : impl_(std::make_unique<Impl>()) {
  if (!singleFile)
    throw WeightStoreError("single-file safetensors constructor requires its tag");
  @autoreleasepool {
    uint64_t metadataBytes = 0;
    auto file = std::make_unique<WeightSource>(path);
    indexShard(*file, impl_->tensors, metadataBytes);
    impl_->files.push_back(std::move(file));
  }
}
SafetensorsCheckpoint::~SafetensorsCheckpoint() = default;

const SourceTensor *SafetensorsCheckpoint::find(std::string_view name) const noexcept {
  auto found = impl_->tensors.find(name);
  // Some exports nest the language model under "language_model." and some
  // (the released MLX LFM2.5 checkpoints) ship the same tensors flat.
  if (found == impl_->tensors.end() && name.starts_with("language_model.")) {
    name.remove_prefix(std::string_view("language_model.").size());
    found = impl_->tensors.find(name);
  }
  return found == impl_->tensors.end() ? nullptr : &found->second;
}
const SourceTensor &SafetensorsCheckpoint::require(std::string_view name) const {
  const SourceTensor *tensor = find(name);
  if (!tensor) throw WeightStoreError("missing source tensor: " + std::string(name));
  return *tensor;
}
void SafetensorsCheckpoint::requireQuantization(std::string_view projection, uint32_t bits) const {
  @autoreleasepool {
    NSString *key = [[NSString alloc] initWithBytes:projection.data() length:projection.size() encoding:NSUTF8StringEncoding];
    NSDictionary *entry = impl_->quantization[key];
    // Match find(): per-tensor overrides name tensors flat, without the
    // "language_model." prefix the target image asks about.
    if (!entry && [key hasPrefix:@"language_model."])
      entry = impl_->quantization[[key substringFromIndex:@"language_model.".length]];
    entry = entry ?: impl_->quantization;
    id mode = [entry isKindOfClass:[NSDictionary class]] ? entry[@"mode"] ?: impl_->quantization[@"mode"] : nil;
    if (![entry isKindOfClass:[NSDictionary class]] || number(entry[@"bits"] ?: impl_->quantization[@"bits"]) != bits ||
        number(entry[@"group_size"] ?: impl_->quantization[@"group_size"]) != 64 ||
        (mode && ![mode isEqual:@"affine"]))
      throw WeightStoreError("unsupported affine quantization for " + std::string(projection));
  }
}

std::optional<SafetensorsCheckpoint::QuantSpec>
SafetensorsCheckpoint::quantization(std::string_view module) const {
  @autoreleasepool {
    // A plain tensor the quantizer skipped keeps no scales; the global dict
    // entry alone does not make a module quantized.
    const std::string scales = std::string(module) + ".scales";
    if (!find(scales)) return std::nullopt;
    NSString *key = [[NSString alloc] initWithBytes:module.data() length:module.size() encoding:NSUTF8StringEncoding];
    NSDictionary *entry = impl_->quantization[key];
    if (!entry && [key hasPrefix:@"language_model."])
      entry = impl_->quantization[[key substringFromIndex:@"language_model.".length]];
    if (![entry isKindOfClass:[NSDictionary class]]) entry = impl_->quantization;
    if (![entry isKindOfClass:[NSDictionary class]]) return std::nullopt;
    // Fields a per-module entry omits take the global's, mode defaulting to
    // affine, as requireQuantization resolves them.
    id bits = entry[@"bits"] ?: impl_->quantization[@"bits"];
    id groupSize = entry[@"group_size"] ?: impl_->quantization[@"group_size"];
    if (!bits || !groupSize) return std::nullopt;
    QuantSpec spec;
    spec.bits = static_cast<uint32_t>(number(bits));
    spec.groupSize = static_cast<uint32_t>(number(groupSize));
    id mode = entry[@"mode"] ?: impl_->quantization[@"mode"];
    if (mode) {
      if (![mode isKindOfClass:[NSString class]])
        throw WeightStoreError("invalid source quantization configuration");
      spec.mode = [mode UTF8String];
    }
    return spec;
  }
}

namespace {
// hasMixedQuantization on a parsed quantization dict.
bool mixedQuantization(NSDictionary *quantization) {
  if (![quantization isKindOfClass:[NSDictionary class]]) return false;
  for (id key in quantization)
    if ([quantization[key] isKindOfClass:[NSDictionary class]]) return true;
  id bits = quantization[@"bits"];
  if (!bits) return false;
  id groupSize = quantization[@"group_size"], mode = quantization[@"mode"];
  return number(bits) != 4 || (groupSize && number(groupSize) != 64) ||
         (mode && (![mode isKindOfClass:[NSString class]] || ![mode isEqual:@"affine"]));
}
} // namespace

bool SafetensorsCheckpoint::hasMixedQuantization() const {
  @autoreleasepool {
    return mixedQuantization(impl_->quantization);
  }
}
bool SafetensorsCheckpoint::hasMixedQuantization(const std::filesystem::path &directory) {
  @autoreleasepool {
    Impl impl;
    impl.readConfiguration(directory / "config.json");
    return mixedQuantization(impl.quantization);
  }
}
namespace {
id configValue(NSDictionary *config, std::string_view key) {
  id value = config;
  while (!key.empty()) {
    const auto dot = key.find('.');
    const auto part = key.substr(0, dot);
    if (![value isKindOfClass:[NSDictionary class]]) return nil;
    NSString *name = [[NSString alloc] initWithBytes:part.data() length:part.size() encoding:NSUTF8StringEncoding];
    value = value[name];
    if (dot == key.npos) break;
    key.remove_prefix(dot + 1);
  }
  return value;
}
}
void SafetensorsCheckpoint::requireConfigNumber(std::string_view key, double expected) const {
  @autoreleasepool {
    id value = configValue(impl_->textConfig, key);
    if (![value isKindOfClass:[NSNumber class]] || [value doubleValue] != expected)
      throw WeightStoreError("source model configuration does not match: " + std::string(key));
  }
}
void SafetensorsCheckpoint::requireConfigNumberOrAbsent(std::string_view key, double expected) const {
  @autoreleasepool {
    id value = configValue(impl_->textConfig, key);
    if (value && (![value isKindOfClass:[NSNumber class]] || [value doubleValue] != expected))
      throw WeightStoreError("source model configuration does not match: " + std::string(key));
  }
}
void SafetensorsCheckpoint::requireConfigNumberAtMost(std::string_view key, double maximum) const {
  @autoreleasepool {
    id value = configValue(impl_->textConfig, key);
    if (![value isKindOfClass:[NSNumber class]] || [value doubleValue] > maximum)
      throw WeightStoreError("source model configuration does not match: " + std::string(key));
  }
}
void SafetensorsCheckpoint::requireConfigString(std::string_view key, std::string_view expected,
                                               std::string_view legacyKey) const {
  @autoreleasepool {
    id value = configValue(impl_->textConfig, key);
    if (!value && !legacyKey.empty()) {
      key = legacyKey;
      value = configValue(impl_->textConfig, key);
    }
    if (![value isKindOfClass:[NSString class]] || std::string_view([value UTF8String]) != expected)
      throw WeightStoreError("source model configuration does not match: " + std::string(key));
  }
}
void SafetensorsCheckpoint::requireLayerTypes(uint32_t layers, uint32_t fullAttentionPeriod) const {
  @autoreleasepool {
    id types = impl_->textConfig[@"layer_types"];
    if (![types isKindOfClass:[NSArray class]] || [types count] != layers)
      throw WeightStoreError("source layer schedule does not match");
    for (uint32_t layer = 0; layer < layers; ++layer) {
      NSString *expected = (layer + 1) % fullAttentionPeriod ? @"linear_attention" : @"full_attention";
      if (![types[layer] isEqual:expected]) throw WeightStoreError("source layer schedule does not match");
    }
  }
}
void SafetensorsCheckpoint::requireLayerTypeMask(uint32_t layers, uint64_t attentionMask,
                                                 std::string_view attention, std::string_view other) const {
  @autoreleasepool {
    id types = impl_->textConfig[@"layer_types"];
    if (![types isKindOfClass:[NSArray class]] || [types count] != layers)
      throw WeightStoreError("source layer schedule does not match");
    for (uint32_t layer = 0; layer < layers; ++layer) {
      NSString *expected =
          [NSString stringWithUTF8String:std::string(
                                             (attentionMask >> layer) & 1 ? attention : other).c_str()];
      if (![types[layer] isEqual:expected]) throw WeightStoreError("source layer schedule does not match");
    }
  }
}
void SafetensorsCheckpoint::checkUnchanged() const { for (const auto &source : impl_->files) source->checkUnchanged(); }

namespace {

// A quantization entry as C++ state the thin resolver's lambda can own: the
// fields a per-module or the global entry declares, each absent when the
// configuration omits it.
struct ThinQuantEntry {
  std::optional<uint32_t> bits;
  std::optional<uint32_t> groupSize;
  std::optional<std::string> mode;
};

std::optional<uint32_t> optionalNumber(id value) {
  if (!value) return std::nullopt;
  return static_cast<uint32_t>(number(value));
}

// The quantization dictionary as C++: its global entry and one entry per
// module key, the same shape quantization() resolves against.
struct ThinQuantization {
  ThinQuantEntry global;
  std::map<std::string, ThinQuantEntry, std::less<>> modules;
};

ThinQuantization thinQuantizationOf(NSDictionary *quantization) {
  ThinQuantization result;
  if (![quantization isKindOfClass:[NSDictionary class]]) return result;
  @autoreleasepool {
    result.global.bits = optionalNumber(quantization[@"bits"]);
    result.global.groupSize = optionalNumber(quantization[@"group_size"]);
    if ([quantization[@"mode"] isKindOfClass:[NSString class]])
      result.global.mode = [quantization[@"mode"] UTF8String];
    for (id key in quantization) {
      id entry = quantization[key];
      if (![key isKindOfClass:[NSString class]] || ![entry isKindOfClass:[NSDictionary class]]) continue;
      ThinQuantEntry module;
      module.bits = optionalNumber(entry[@"bits"]);
      module.groupSize = optionalNumber(entry[@"group_size"]);
      if ([entry[@"mode"] isKindOfClass:[NSString class]]) module.mode = [entry[@"mode"] UTF8String];
      result.modules.emplace([key UTF8String], std::move(module));
    }
  }
  return result;
}

} // namespace

std::function<std::optional<SafetensorsCheckpoint::QuantSpec>(std::string_view)>
SafetensorsCheckpoint::thinQuantizationResolver(const std::filesystem::path &directory) {
  // The surviving documents of a thin target: config.json's quantization
  // dictionary, and the tensor index packed-manifest.json preserved at
  // installation. Eager, so a missing or corrupt document fails the plan
  // before anything loads — as opening the checkpoint itself would.
  ThinQuantization quantization;
  std::set<std::string, std::less<>> names;
  @autoreleasepool {
    Impl impl;
    impl.readConfiguration(directory / "config.json");
    quantization = thinQuantizationOf(impl.quantization);
    const std::filesystem::path manifestPath = directory / "packed-manifest.json";
    std::error_code error;
    if (!std::filesystem::exists(manifestPath, error) ||
        std::filesystem::file_size(manifestPath, error) > 64 * 1024 * 1024)
      throw WeightStoreError("cannot read " + manifestPath.string());
    NSData *manifest = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:manifestPath.c_str()]];
    NSDictionary *document = manifest ? object(manifest) : nil;
    if (![document isKindOfClass:[NSDictionary class]] ||
        ![document[@"shards"] isKindOfClass:[NSArray class]])
      throw WeightStoreError("invalid thin target manifest");
    for (id shard in document[@"shards"]) {
      if (![shard isKindOfClass:[NSDictionary class]] ||
          ![shard[@"tensors"] isKindOfClass:[NSDictionary class]])
        throw WeightStoreError("invalid thin target manifest");
      for (id tensor in shard[@"tensors"]) {
        if (![tensor isKindOfClass:[NSString class]]) throw WeightStoreError("invalid thin target manifest");
        if (names.size() == 65536) throw WeightStoreError("source tensor metadata exceeds bounds");
        names.emplace([tensor UTF8String]);
      }
    }
  }
  return [quantization = std::move(quantization),
          names = std::move(names)](std::string_view module) mutable -> std::optional<SafetensorsCheckpoint::QuantSpec> {
    // quantization()'s resolution exactly: a module without a `.scales`
    // tensor is unquantized whatever the dictionary declares, and both the
    // tensor probe and the per-module entry retry without the
    // "language_model." prefix some exports nest under.
    const std::string scales = std::string(module) + ".scales";
    bool found = names.find(scales) != names.end();
    if (!found && scales.starts_with("language_model."))
      found = names.find(scales.substr(std::string_view("language_model.").size())) != names.end();
    if (!found) return std::nullopt;
    auto entry = quantization.modules.find(module);
    if (entry == quantization.modules.end() && module.starts_with("language_model."))
      entry = quantization.modules.find(module.substr(std::string_view("language_model.").size()));
    const ThinQuantEntry fallback = quantization.global;
    const ThinQuantEntry &spec = entry == quantization.modules.end() ? fallback : entry->second;
    const std::optional<uint32_t> bits = spec.bits ? spec.bits : fallback.bits;
    const std::optional<uint32_t> groupSize = spec.groupSize ? spec.groupSize : fallback.groupSize;
    if (!bits || !groupSize) return std::nullopt;
    SafetensorsCheckpoint::QuantSpec result;
    result.bits = *bits;
    result.groupSize = *groupSize;
    if (spec.mode) result.mode = *spec.mode;
    else if (fallback.mode) result.mode = *fallback.mode;
    return result;
  };
}

} // namespace richengine::model
