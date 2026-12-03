#include "model/ane/DSparkBackbone.hpp"

#import <Foundation/Foundation.h>

#include <sstream>
#include <stdexcept>
#include <utility>

namespace richengine::model::ane {
namespace {

uint32_t integer(NSDictionary *object, NSString *key) {
  NSNumber *value = object[key];
  if (![value isKindOfClass:NSNumber.class])
    throw std::runtime_error("ANE DSpark metadata field is missing or not numeric: " +
                             std::string(key.UTF8String));
  return value.unsignedIntValue;
}

bool boolean(NSDictionary *object, NSString *key) {
  NSNumber *value = object[key];
  if (![value isKindOfClass:NSNumber.class])
    throw std::runtime_error("ANE DSpark metadata field is missing or not boolean: " +
                             std::string(key.UTF8String));
  return value.boolValue;
}

std::string string(NSDictionary *object, NSString *key) {
  NSString *value = object[key];
  if (![value isKindOfClass:NSString.class])
    throw std::runtime_error("ANE DSpark metadata field is missing or not a string: " +
                             std::string(key.UTF8String));
  return value.UTF8String;
}

std::string joined(const std::vector<std::string> &errors) {
  std::ostringstream out;
  for (size_t index = 0; index < errors.size(); ++index) {
    if (index) out << "; ";
    out << errors[index];
  }
  return out.str();
}

} // namespace

DSparkArtifactContract readDSparkArtifactContract(
    const std::filesystem::path &artifact) {
  const std::filesystem::path sidecarPath =
      artifact.string() + ".anedspark.json";
  NSError *error = nil;
  NSData *data = [NSData dataWithContentsOfFile:
      @(sidecarPath.c_str()) options:0 error:&error];
  if (!data)
    throw std::runtime_error("missing ANE DSpark metadata sidecar: " +
                             sidecarPath.string());
  id parsed = [NSJSONSerialization JSONObjectWithData:data options:0 error:&error];
  if (![parsed isKindOfClass:NSDictionary.class])
    throw std::runtime_error("invalid ANE DSpark metadata sidecar: " +
                             sidecarPath.string());
  NSDictionary *document = (NSDictionary *)parsed;
  NSDictionary *geometryDocument = document[@"geometry"];
  if (![geometryDocument isKindOfClass:NSDictionary.class])
    throw std::runtime_error("ANE DSpark metadata geometry is missing");

  DSparkArtifactContract contract;
  contract.artifactVersion = integer(document, @"artifact_version");
  contract.dtype = string(document, @"dtype");
  contract.keyLayout = string(document, @"key_layout");
  contract.valueLayout = string(document, @"value_layout");
  contract.geometry = {
      .lanes = integer(geometryDocument, @"lanes"),
      .queryRows = integer(geometryDocument, @"query_rows"),
      .hiddenSize = integer(geometryDocument, @"hidden_size"),
      .layers = integer(geometryDocument, @"layers"),
      .kvHeads = integer(geometryDocument, @"kv_heads"),
      .queryHeads = integer(geometryDocument, @"query_heads"),
      .headDimension = integer(geometryDocument, @"head_dimension"),
      .slidingWindow = integer(geometryDocument, @"sliding_window"),
      .ringModulus = integer(geometryDocument, @"ring_modulus"),
      .proposalLimit = integer(geometryDocument, @"proposal_limit"),
      .ropeInterleaved = boolean(geometryDocument, @"rope_interleaved"),
  };
  return contract;
}

DSparkArtifactContract loadDSparkArtifactContract(
    const std::filesystem::path &artifact, const DSparkGeometry &expected) {
  DSparkArtifactContract contract = readDSparkArtifactContract(artifact);
  const std::vector<std::string> errors =
      validateDSparkArtifact(contract, expected);
  if (!errors.empty())
    throw std::runtime_error("ANE DSpark artifact contract mismatch: " +
                             joined(errors));
  return contract;
}


DSparkGeometry validatedGeometry(const std::filesystem::path &artifact,
                                 const DSparkGeometry &geometry) {
  static_cast<void>(loadDSparkArtifactContract(artifact, geometry));
  return geometry;
}

DSparkBackbone::DSparkBackbone(
    metal::MetalBackend &backend, std::shared_ptr<StateAllocationTracker> tracker,
    const DSparkGeometry &geometry, const std::filesystem::path &artifact,
    const metal::SharedEvent &event)
    : geometry_(validatedGeometry(artifact, geometry)),
      memory_(backend, tracker, geometry),
      shadows_(backend, std::move(tracker), geometry),
      transport_(backend, geometry, artifact.string(),
                 "dspark_backbone_l" + std::to_string(geometry.lanes), event) {}

DSparkBackbone::~DSparkBackbone() { close(); }

uint64_t DSparkBackbone::allocatedBytes() const noexcept {
  return memory_.allocatedBytes() + shadows_.allocatedBytes();
}

void DSparkBackbone::addInputConversion(
    metal::CommandGraph &graph, metal::MetalBuffer sourceEmbedded,
    metal::MetalBuffer sourceRopeCos, metal::MetalBuffer sourceRopeSin,
    ops::DraftAttentionShape shape, uint32_t lanes, uint32_t queryRows,
    std::span<const uint32_t> cacheLengths, const metal::MetalBuffer &devicePack) {
  ops::DraftAttention::addAneInputConversion(
      graph,
      {std::move(sourceEmbedded), std::move(sourceRopeCos),
       std::move(sourceRopeSin), memory_.embedded(), memory_.ropeCos(),
       memory_.ropeSin(), memory_.contextMask(), memory_.blockMask(), devicePack},
      shape, lanes, queryRows, geometry_.ringModulus, cacheLengths);
}

void DSparkBackbone::enqueue(const metal::SharedEvent &event, uint64_t wait,
                             uint64_t signal, DSparkTransport::Report report) {
  transport_.enqueue({memory_.embedded(), memory_.ropeCos(), memory_.ropeSin(),
                      memory_.contextMask(), memory_.blockMask(), shadows_.keys(),
                      shadows_.values(), memory_.finalHidden()},
                     event, wait, signal, std::move(report));
}

void DSparkBackbone::close() { transport_.close(); }

} // namespace richengine::model::ane
