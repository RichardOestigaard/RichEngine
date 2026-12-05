// M3 runner test. The first half keeps the scaffold checks: exact safetensors
// inventory, GPU-resident weights, affine-Q4 slab packing and the extra-layer
// KV plan. The proof half covers the original standalone forward, the same
// rows at nonzero absolute RoPE positions, and a two-forward twelve-ordinal
// continuation using persistent dense attention/indexer cache state.
//
// Proof simplifications, deliberately explicit: activations are fp32 rather
// than production bf16 capture rows; attention reads dense proof-cache scratch
// rather than target pages; only each case's routed-expert union is resident
// as dense BF16 slices; the LM head and proposal packing are outside the
// checkpoint and this test.

#include "metal/BackendInstrumentation.hpp"
#include "model/Qwen4MtpRunner.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/AffinePreparation.hpp"
#include "model/GgufTarget.hpp"
#include "model/TargetLoader.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace richengine;
using namespace richengine::model;

namespace {

constexpr uint32_t kTokens = 4;
constexpr uint32_t kContinuationPartTokens = 6;
constexpr uint32_t kContinuationCapacity = 12;
constexpr uint32_t kContinuationBlocks = kContinuationCapacity / 4;
constexpr uint32_t kHidden = 2560;
constexpr uint32_t kStreams = 4;
constexpr uint32_t kWideHidden = 10240;
constexpr uint32_t kHeads = 24;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kIndexerHeads = 4;
constexpr uint32_t kIndexerDim = 128;
constexpr uint32_t kExperts = 512;
constexpr uint32_t kRoutes = 10;
constexpr uint32_t kSelectionWidth = 2051;
// The CPU oracle used atol 2e-5/rtol 2e-4 for fp32 arithmetic. The Metal proof
// keeps fp32 activations and exact bf16 weight widening, but uses GPU FMA,
// simd/group reduction ordering and device exp/sin/cos. The ten-times-wider
// budget below covers those implementation deviations without hiding an
// algebraic error at the stage boundaries.
constexpr double kAtol = 2e-4;
constexpr double kRtol = 2e-3;

void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error(message);
}

std::string quoted(std::string_view key) { return "\"" + std::string(key) + "\""; }

size_t jsonValuePosition(const std::string &json, std::string_view key, size_t start,
                         std::string_view context) {
  const std::string needle = quoted(key);
  const size_t name = json.find(needle, start);
  if (name == std::string::npos)
    fail(std::string(context) + ": missing JSON key " + needle);
  const size_t colon = json.find(':', name + needle.size());
  if (colon == std::string::npos)
    fail(std::string(context) + ": missing JSON colon after " + needle);
  size_t position = colon + 1;
  while (position < json.size() &&
         (json[position] == ' ' || json[position] == '\n' || json[position] == '\t' ||
          json[position] == '\r'))
    ++position;
  if (position == json.size())
    fail(std::string(context) + ": truncated JSON value after " + needle);
  return position;
}

std::string parseJsonString(const std::string &json, std::string_view key, size_t start,
                            std::string_view context) {
  size_t position = jsonValuePosition(json, key, start, context);
  if (json[position] != '"')
    fail(std::string(context) + ": JSON value for " + quoted(key) + " is not a string");
  ++position;
  std::string result;
  while (position < json.size() && json[position] != '"') {
    if (json[position] == '\\') {
      ++position;
      if (position == json.size()) break;
    }
    result.push_back(json[position++]);
  }
  if (position == json.size())
    fail(std::string(context) + ": unterminated JSON string for " + quoted(key));
  return result;
}

uint64_t parseUnsignedAt(const std::string &json, size_t &position,
                         std::string_view context) {
  if (position >= json.size() || json[position] < '0' || json[position] > '9')
    fail(std::string(context) + ": expected an unsigned integer");
  uint64_t value = 0;
  while (position < json.size() && json[position] >= '0' && json[position] <= '9') {
    const uint32_t digit = static_cast<uint32_t>(json[position++] - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10)
      fail(std::string(context) + ": unsigned integer overflow");
    value = value * 10 + digit;
  }
  return value;
}

uint64_t parseJsonUnsigned(const std::string &json, std::string_view key, size_t start,
                           std::string_view context) {
  size_t position = jsonValuePosition(json, key, start, context);
  return parseUnsignedAt(json, position, context);
}

std::vector<uint64_t> parseJsonUnsignedArray(const std::string &json, std::string_view key,
                                             size_t start, std::string_view context) {
  size_t position = jsonValuePosition(json, key, start, context);
  if (json[position] != '[')
    fail(std::string(context) + ": JSON value for " + quoted(key) + " is not an array");
  ++position;
  std::vector<uint64_t> result;
  for (;;) {
    while (position < json.size() &&
           (json[position] == ' ' || json[position] == '\n' || json[position] == '\t' ||
            json[position] == '\r'))
      ++position;
    if (position < json.size() && json[position] == ']') return result;
    result.push_back(parseUnsignedAt(json, position, context));
    while (position < json.size() &&
           (json[position] == ' ' || json[position] == '\n' || json[position] == '\t' ||
            json[position] == '\r'))
      ++position;
    if (position >= json.size())
      fail(std::string(context) + ": unterminated array for " + quoted(key));
    if (json[position] == ']') return result;
    if (json[position] != ',')
      fail(std::string(context) + ": malformed array for " + quoted(key));
    ++position;
  }
}

uint64_t valueCount(const std::vector<uint64_t> &shape, std::string_view context) {
  uint64_t count = 1;
  for (const uint64_t dimension : shape) {
    if (!dimension || count > std::numeric_limits<uint64_t>::max() / dimension)
      fail(std::string(context) + ": invalid tensor shape");
    count *= dimension;
  }
  return count;
}

void requireShape(const std::vector<uint64_t> &actual, std::vector<uint64_t> expected,
                  std::string_view name) {
  if (actual != expected) fail(std::string(name) + ": unexpected golden shape");
}

uint64_t littleEndian64(const uint8_t *bytes) {
  uint64_t value = 0;
  for (uint32_t shift = 0; shift < 64; shift += 8)
    value |= uint64_t{bytes[shift / 8]} << shift;
  return value;
}

float littleEndianFloat(const uint8_t *bytes) {
  const uint32_t bits = uint32_t{bytes[0]} | (uint32_t{bytes[1]} << 8) |
                        (uint32_t{bytes[2]} << 16) | (uint32_t{bytes[3]} << 24);
  return std::bit_cast<float>(bits);
}

int32_t littleEndianInt32(const uint8_t *bytes) {
  const uint32_t bits = uint32_t{bytes[0]} | (uint32_t{bytes[1]} << 8) |
                        (uint32_t{bytes[2]} << 16) | (uint32_t{bytes[3]} << 24);
  return std::bit_cast<int32_t>(bits);
}

int64_t littleEndianInt64(const uint8_t *bytes) {
  return std::bit_cast<int64_t>(littleEndian64(bytes));
}

// golden_to_bin.py's MTPGLD01 reader, same format as the CPU oracle harness.
class GoldenBin final {
public:
  explicit GoldenBin(const std::filesystem::path &path) {
    const uint64_t fileBytes = std::filesystem::file_size(path);
    if (fileBytes < 16 || fileBytes > 128 * 1024 * 1024)
      fail("invalid golden binary size");
    std::ifstream input(path, std::ios::binary);
    if (!input) fail("cannot open " + path.string());
    std::vector<uint8_t> file(static_cast<size_t>(fileBytes));
    input.read(reinterpret_cast<char *>(file.data()), static_cast<std::streamsize>(file.size()));
    if (!input) fail("cannot read " + path.string());
    if (std::memcmp(file.data(), "MTPGLD01", 8) != 0)
      fail("bad golden binary magic");
    const uint64_t headerBytes = littleEndian64(file.data() + 8);
    if (!headerBytes || headerBytes > fileBytes - 16 || headerBytes > 4 * 1024 * 1024)
      fail("invalid golden binary header size");
    header_.assign(reinterpret_cast<const char *>(file.data() + 16),
                   static_cast<size_t>(headerBytes));
    const size_t payloadStart = 16 + static_cast<size_t>(headerBytes);
    payload_.assign(file.begin() + static_cast<std::ptrdiff_t>(payloadStart), file.end());
    if (header_.find("\"format\":\"qwen4exp-mtp-golden-bin-v1\"") == std::string::npos)
      fail("unexpected golden binary format");
  }

  std::vector<float> floatArray(std::string_view name,
                                const std::vector<uint64_t> &expectedShape) const {
    const size_t arrays = header_.find("\"arrays\"");
    if (arrays == std::string::npos) fail("golden binary has no arrays object");
    const size_t object = jsonValuePosition(header_, name, arrays, "golden binary");
    const std::string dtype = parseJsonString(header_, "dtype", object,
                                              std::string(name));
    if (dtype != "float32")
      fail(std::string(name) + ": golden dtype is " + dtype + ", not float32");
    const std::vector<uint64_t> shape = parseJsonUnsignedArray(
        header_, "shape", object, std::string(name));
    requireShape(shape, expectedShape, name);
    const uint64_t offset = parseJsonUnsigned(header_, "offset", object,
                                              std::string(name));
    const uint64_t nbytes = parseJsonUnsigned(header_, "nbytes", object,
                                              std::string(name));
    const uint64_t count = valueCount(shape, name);
    if (nbytes != count * sizeof(float) || offset > payload_.size() ||
        nbytes > payload_.size() - offset)
      fail(std::string(name) + ": invalid golden payload extent");
    std::vector<float> result(count);
    const uint8_t *bytes = payload_.data() + offset;
    for (uint64_t i = 0; i < count; ++i) result[i] = littleEndianFloat(bytes + i * 4);
    return result;
  }

  std::vector<int64_t> integerArray(std::string_view name,
                                    const std::vector<uint64_t> &expectedShape,
                                    std::string_view expectedDtype) const {
    const size_t arrays = header_.find("\"arrays\"");
    if (arrays == std::string::npos) fail("golden binary has no arrays object");
    const size_t object = jsonValuePosition(header_, name, arrays, "golden binary");
    const std::string dtype = parseJsonString(header_, "dtype", object,
                                              std::string(name));
    if (dtype != expectedDtype)
      fail(std::string(name) + ": golden dtype is " + dtype + ", not " +
           std::string(expectedDtype));
    const std::vector<uint64_t> shape = parseJsonUnsignedArray(
        header_, "shape", object, std::string(name));
    requireShape(shape, expectedShape, name);
    const uint64_t offset = parseJsonUnsigned(header_, "offset", object,
                                              std::string(name));
    const uint64_t nbytes = parseJsonUnsigned(header_, "nbytes", object,
                                              std::string(name));
    const uint64_t count = valueCount(shape, name);
    const uint64_t width = expectedDtype == "int32" ? 4 : expectedDtype == "int64" ? 8 : 0;
    if (!width || nbytes != count * width || offset > payload_.size() ||
        nbytes > payload_.size() - offset)
      fail(std::string(name) + ": invalid golden integer payload extent");
    std::vector<int64_t> result(count);
    const uint8_t *bytes = payload_.data() + offset;
    for (uint64_t i = 0; i < count; ++i) {
      result[i] = width == 4 ? littleEndianInt32(bytes + i * width)
                             : littleEndianInt64(bytes + i * width);
    }
    return result;
  }

private:
  std::string header_;
  std::vector<uint8_t> payload_;
};

void checkInventory(const Qwen4MtpCheckpoint &checkpoint) {
  checkpoint.validateInventory();
  require(checkpoint.tensors().size() == 31, "expected 31 MTP tensors");
  const auto &gateUp = checkpoint.require("mtp.layers.0.mlp.experts.gate_up_proj");
  require(gateUp.shape.size() == 3 && gateUp.shape[0] == 512 &&
              gateUp.shape[1] == 1280 && gateUp.shape[2] == 2560,
          "gate_up inventory mismatch");
  const uint64_t expectedGateUpBytes = uint64_t{512} * 1280 * 2560 * 2;
  require(gateUp.bytes == expectedGateUpBytes, "gate_up byte extent mismatch");
  require(checkpoint.dataBytes() > 4'900'000'000, "MTP data extent too small");
}

void checkKvPlan() {
  const TargetLayout target = qwen4ExpTargetLayout();
  const kv::Layout targetKv = target.kvLayout();
  const Qwen4MtpKvPlan plan = qwen4MtpKvPlan(target);
  require(plan.targetAttentionLayers == targetKv.attentionLayers,
          "MTP target attention ordinal base mismatch");
  require(plan.mtpAttentionOrdinal == targetKv.attentionLayers,
          "MTP layer must be the trailing attention ordinal");
  require(plan.poolLayout.attentionLayers == targetKv.attentionLayers + 1,
          "MTP pool must carry exactly one extra attention layer");
  require(plan.poolLayout.kvHeads == targetKv.kvHeads &&
              plan.poolLayout.headDimension == targetKv.headDimension &&
              plan.poolLayout.indexDimension == targetKv.indexDimension &&
              plan.poolLayout.indexPerToken == targetKv.indexPerToken &&
              plan.poolLayout.valuesTokenMajor == targetKv.valuesTokenMajor,
          "MTP pool geometry must preserve target KV geometry");
  require(plan.sharesTargetPageTables && plan.runnerOwnsPendingIndexerKeys,
          "MTP KV ownership contract mismatch");
}

float bf16AsFloat(const uint8_t *bytes) {
  const uint32_t bits = (uint32_t(bytes[0]) | uint32_t(bytes[1]) << 8) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

void checkLoadedWeights(const Qwen4MtpCheckpoint &checkpoint,
                        const Qwen4MtpWeights &weights,
                        size_t expectedProofExperts) {
  require(weights.fusion.embeddingProjection.outputSize == 2560 &&
              weights.fusion.embeddingProjection.inputSize == 2560,
          "fusion projection dimensions mismatch");
  require(weights.attention.query.outputSize == 12288,
          "attention q projection width mismatch");
  require(weights.attention.indexerQK.outputSize == 640,
          "indexer fused projection width mismatch");
  require(weights.moe.expertGate.outputSize == 640 &&
              weights.moe.expertGate.paddedOutputSize == 768 &&
              weights.moe.expertGate.inputSize == 2560,
          "gate slab dimensions mismatch");
  require(weights.moe.expertDown.outputSize == 2560 &&
              weights.moe.expertDown.paddedOutputSize == 2560 &&
              weights.moe.expertDown.inputSize == 640,
          "down slab dimensions mismatch");
  require(weights.moe.expertGate.experts == 512 &&
              weights.moe.expertGate.expertStrideBytes == q4PackedBytes(768, 2560),
          "gate slab stride mismatch");
  require(weights.routedExpertPackedBytes > 1'500'000'000 &&
              weights.routedExpertPackedBytes < 1'800'000'000,
          "Q4 expert footprint outside expected range");
  require(weights.moe.denseProof.slots == expectedProofExperts,
          "dense proof expert count mismatch");

  std::vector<uint8_t> firstBf16(2);
  checkpoint.readTensorRange("mtp.layers.0.mlp.gate.weight", 0, firstBf16);
  const float expected = bf16AsFloat(firstBf16.data());
  const auto &routerSegment = weights.moe.router.blocks().segments.front();
  require(routerSegment.formatId == ops::QuantizedSegment::kFloat32,
          "router must remain an fp32 float segment");
  float actual = 0;
  std::memcpy(&actual, routerSegment.plane0.contents(), sizeof(actual));
  require(actual == expected, "router fp32 conversion mismatch");

  std::vector<uint8_t> group(kQ4GroupElements * kBFloat16Bytes);
  checkpoint.readTensorRange("mtp.layers.0.mlp.experts.gate_up_proj", 0, group);
  std::vector<uint8_t> expectedCodes(kQ4GroupElements / 2);
  uint16_t expectedScale = 0, expectedBias = 0;
  affine::quantizeGroup(group.data(), expectedCodes.data(), expectedScale, expectedBias);
  const uint8_t *slab = static_cast<const uint8_t *>(weights.moe.expertGate.packed.contents());
  require(std::memcmp(slab, expectedCodes.data(), expectedCodes.size()) == 0,
          "gate Q4 codes mismatch");
  const uint64_t elements = uint64_t{768} * 2560;
  const uint64_t codesBytes = elements / 2;
  const uint64_t metaBytes = elements / 32;
  uint16_t actualScale = 0, actualBias = 0;
  std::memcpy(&actualScale, slab + codesBytes, sizeof(actualScale));
  std::memcpy(&actualBias, slab + codesBytes + metaBytes, sizeof(actualBias));
  require(actualScale == expectedScale && actualBias == expectedBias,
          "gate Q4 scale/bias placement mismatch");
}

void checkEncodeTodo(metal::MetalBackend &backend, Qwen4MtpRunner &runner) {
  metal::MetalBuffer tokenEmbeddings = backend.allocateBuffer(16, metal::BufferStorage::Shared, "test-mtp-emb");
  metal::MetalBuffer streams = backend.allocateBuffer(16, metal::BufferStorage::Shared, "test-mtp-streams");
  metal::MetalBuffer positions = backend.allocateBuffer(16, metal::BufferStorage::Shared, "test-mtp-positions");
  metal::MetalBuffer counts = backend.allocateBuffer(16, metal::BufferStorage::Shared, "test-mtp-counts");
  metal::MetalBuffer candidates = backend.allocateBuffer(16, metal::BufferStorage::Shared, "test-mtp-candidates");
  Qwen4MtpProposeInputs inputs{tokenEmbeddings, streams, {}, positions, counts};
  Qwen4MtpProposeOutputs outputs{candidates, {}, {}};
  std::vector<Qwen4MtpLaneState> lanes(1);
  bool namedTodo = false;
  try {
    metal::CommandGraph graph;
    runner.encodePropose(graph, inputs, outputs, lanes);
  } catch (const std::runtime_error &error) {
    namedTodo = std::string(error.what()).find("TODO(M3)") != std::string::npos;
  }
  require(namedTodo, "encodePropose must fail with the explicit production TODO");
}

metal::MetalBuffer floats(metal::MetalBackend &backend, uint64_t count,
                          std::string_view label) {
  return backend.allocateBuffer(count * sizeof(float), metal::BufferStorage::Shared, label);
}

metal::MetalBuffer ints(metal::MetalBackend &backend, uint64_t count,
                        std::string_view label) {
  return backend.allocateBuffer(count * sizeof(int32_t), metal::BufferStorage::Shared, label);
}

template <class T>
std::vector<T> readBuffer(const metal::MetalBuffer &buffer, uint64_t count) {
  std::vector<T> result(count);
  std::memcpy(result.data(), buffer.contents(), count * sizeof(T));
  return result;
}

Qwen4MtpForwardDebug allocateDebug(metal::MetalBackend &backend, uint32_t tokens,
                                   uint32_t maxBlocks, uint32_t contextStride) {
  Qwen4MtpForwardDebug debug;
  debug.postFusionStreams = floats(backend, tokens * kWideHidden, "dbg-post-fusion");
  debug.postAttnHcInput = floats(backend, tokens * kHidden, "dbg-attn-hc-input");
  debug.indexerProjectedQ = floats(backend, tokens * kIndexerHeads * kIndexerDim, "dbg-indexer-q");
  debug.indexerRawKeys = floats(backend, tokens * kIndexerDim, "dbg-indexer-raw");
  debug.indexerBlockKeys = floats(backend, maxBlocks * kIndexerDim, "dbg-indexer-block-keys");
  debug.indexerBlockScores = floats(backend, tokens * maxBlocks, "dbg-indexer-scores");
  debug.indexerBlockPositions = ints(backend, maxBlocks, "dbg-indexer-positions");
  debug.indexerCompleteCounts = ints(backend, tokens, "dbg-indexer-complete");
  debug.qsaSelectedIndices = ints(backend, uint64_t{tokens} * kSelectionWidth, "dbg-qsa-indices");
  debug.qsaSelectedValidCounts = ints(backend, tokens, "dbg-qsa-counts");
  debug.attentionQueryRope = floats(backend, tokens * kHeads * kHeadDim, "dbg-attn-q");
  debug.attentionKeyRope = floats(backend, tokens * kKvHeads * kHeadDim, "dbg-attn-k");
  debug.attentionValue = floats(backend, tokens * kKvHeads * kHeadDim, "dbg-attn-v");
  debug.attentionOutputGate = floats(backend, tokens * kHeads * kHeadDim, "dbg-attn-gate");
  debug.attentionProbabilities = floats(backend, uint64_t{tokens} * kHeads * contextStride, "dbg-attn-probs");
  debug.attentionPreOGated = floats(backend, uint64_t{tokens} * kHeads * kHeadDim, "dbg-attn-pre-o");
  debug.attentionOutput = floats(backend, tokens * kHidden, "dbg-attn-output");
  debug.postAttentionStreams = floats(backend, tokens * kWideHidden, "dbg-post-attn");
  debug.postMlpHcInput = floats(backend, tokens * kHidden, "dbg-mlp-input");
  debug.moeRouterLogits = floats(backend, uint64_t{tokens} * kExperts, "dbg-router-logits");
  debug.moeRouterProbs = floats(backend, uint64_t{tokens} * kExperts, "dbg-router-probs");
  debug.moeSelectedExperts = ints(backend, tokens * kRoutes, "dbg-route-experts");
  debug.moeSelectedWeights = floats(backend, tokens * kRoutes, "dbg-route-weights");
  debug.moeRoutedOutput = floats(backend, tokens * kHidden, "dbg-routed");
  debug.moeSharedOutput = floats(backend, tokens * kHidden, "dbg-shared");
  debug.moeSharedScalar = floats(backend, tokens, "dbg-shared-scalar");
  debug.moeOutput = floats(backend, tokens * kHidden, "dbg-moe");
  debug.postMoeStreams = floats(backend, tokens * kWideHidden, "dbg-post-moe");
  debug.hmtp = floats(backend, tokens * kHidden, "dbg-hmtp");
  return debug;
}

void zero(metal::MetalBuffer &buffer) {
  if (buffer && buffer.contents())
    std::memset(buffer.contents(), 0, buffer.sizeBytes());
}

Qwen4MtpForwardState allocateState(metal::MetalBackend &backend, uint32_t capacity) {
  require(capacity % 4 == 0 && capacity <= 16, "proof state capacity outside 4..16 multiple-of-four range");
  const uint32_t maxBlocks = capacity / 4;
  Qwen4MtpForwardState state;
  state.attentionKeys = floats(backend, uint64_t{capacity} * kKvHeads * kHeadDim, "state-attention-keys");
  state.attentionValues = floats(backend, uint64_t{capacity} * kKvHeads * kHeadDim, "state-attention-values");
  state.indexerRawKeys = floats(backend, uint64_t{capacity} * kIndexerDim, "state-indexer-raw");
  state.indexerBlockKeys = floats(backend, uint64_t{maxBlocks} * kIndexerDim, "state-indexer-blocks");
  state.indexerBlockPositions = ints(backend, maxBlocks, "state-indexer-block-positions");
  state.ropePositions = ints(backend, capacity, "state-rope-positions");
  state.capacity = capacity;
  zero(state.attentionKeys);
  zero(state.attentionValues);
  zero(state.indexerRawKeys);
  zero(state.indexerBlockKeys);
  zero(state.indexerBlockPositions);
  zero(state.ropePositions);
  return state;
}

std::string goldenName(std::string_view prefix, std::string_view name) {
  if (prefix.empty()) return std::string(name);
  return std::string(prefix) + "_" + std::string(name);
}

struct Comparison final {
  double maxAbs = 0.0;
  double maxRelative = 0.0;
  double worstToleranceRatio = 0.0;
  size_t worstIndex = 0;
};

Comparison compare(const std::vector<float> &actual, const std::vector<float> &expected) {
  require(actual.size() == expected.size(), "comparison size mismatch");
  Comparison result;
  for (size_t i = 0; i < actual.size(); ++i) {
    const double difference = std::fabs(static_cast<double>(actual[i]) - expected[i]);
    const double relative = difference / std::max(1e-30, std::fabs(static_cast<double>(expected[i])));
    const double allowed = kAtol + kRtol * std::fabs(static_cast<double>(expected[i]));
    const double ratio = difference / allowed;
    result.maxAbs = std::max(result.maxAbs, difference);
    result.maxRelative = std::max(result.maxRelative, relative);
    if (ratio > result.worstToleranceRatio) {
      result.worstToleranceRatio = ratio;
      result.worstIndex = i;
    }
  }
  return result;
}

bool reportComparison(std::string_view name, const metal::MetalBuffer &actualBuffer,
                      const std::vector<float> &expected) {
  const std::vector<float> actual = readBuffer<float>(actualBuffer, expected.size());
  const Comparison stats = compare(actual, expected);
  const bool pass = stats.worstToleranceRatio <= 1.0;
  std::cout << std::scientific << std::setprecision(9) << name
            << ": max_abs=" << stats.maxAbs << " max_rel=" << stats.maxRelative
            << " tolerance_ratio=" << stats.worstToleranceRatio
            << " worst_index=" << stats.worstIndex
            << (pass ? " PASS" : " FAIL") << '\n';
  return pass;
}

bool reportIntComparison(std::string_view name, const metal::MetalBuffer &actualBuffer,
                         const std::vector<int64_t> &expected) {
  const std::vector<int32_t> actual = readBuffer<int32_t>(actualBuffer, expected.size());
  size_t mismatches = 0;
  size_t first = 0;
  for (size_t index = 0; index < expected.size(); ++index) {
    if (int64_t{actual[index]} == expected[index]) continue;
    if (!mismatches) first = index;
    ++mismatches;
  }
  const bool pass = !mismatches;
  std::cout << name << ": mismatches=" << mismatches;
  if (mismatches)
    std::cout << " first_index=" << first << " actual=" << actual[first]
              << " expected=" << expected[first];
  std::cout << (pass ? " PASS" : " FAIL") << '\n';
  return pass;
}


// Production-Q4 expert smoke. The exact goldens remain dense-proof oracles;
// affine Q4 is lossy, so this does not require bitwise stage equality after
// the routed projection. It does require every pre-expert stage to keep the
// exact oracle values, finiteness after the Q4 kernels, and a small relative
// L2 error. A stride, expert-id or packing-layout error is large-angle noise
// and fails the cosine/L2 gates.
void checkQ4ExpertSmoke(metal::MetalBackend &backend,
                        const Qwen4MtpRunner &runner,
                        const GoldenBin &goldens) {
  const std::vector<float> embeddings = goldens.floatArray(
      "input_token_embedding", {kTokens, kHidden});
  const std::vector<float> residual = goldens.floatArray(
      "input_residual_streams", {kTokens, kStreams, kHidden});
  const std::vector<int64_t> positions64 = goldens.integerArray(
      "positions", {kTokens}, "int64");
  metal::MetalBuffer embeddingBuffer = floats(backend, embeddings.size(), "mtp-q4-input-emb");
  metal::MetalBuffer residualBuffer = floats(backend, residual.size(), "mtp-q4-input-streams");
  metal::MetalBuffer positionBuffer = ints(backend, positions64.size(), "mtp-q4-input-positions");
  std::memcpy(embeddingBuffer.contents(), embeddings.data(), embeddings.size() * sizeof(float));
  std::memcpy(residualBuffer.contents(), residual.data(), residual.size() * sizeof(float));
  auto *positions = static_cast<int32_t *>(positionBuffer.contents());
  for (size_t i = 0; i < positions64.size(); ++i) positions[i] = int32_t(positions64[i]);

  Qwen4MtpForwardState state = allocateState(backend, 4);
  Qwen4MtpForwardDebug debug = allocateDebug(backend, kTokens, 1, 4);
  Qwen4MtpForwardInputs inputs;
  inputs.tokenEmbeddings = embeddingBuffer;
  inputs.residualStreams = residualBuffer;
  inputs.positions = positionBuffer;
  inputs.tokens = kTokens;
  inputs.state = &state;
  inputs.logicalStart = 0;
  inputs.contextStride = 4;
  metal::CommandGraph graph;
  runner.encodeForward(graph, inputs, debug);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

  bool exactPrefix = true;
  exactPrefix &= reportComparison("q4_preexpert_post_mlp_hc_input", debug.postMlpHcInput,
      goldens.floatArray("post_mlp_hc_input", {kTokens, kHidden}));
  exactPrefix &= reportComparison("q4_preexpert_router_logits", debug.moeRouterLogits,
      goldens.floatArray("moe_router_logits", {kTokens, kExperts}));
  exactPrefix &= reportIntComparison("q4_preexpert_selected_experts", debug.moeSelectedExperts,
      goldens.integerArray("moe_selected_experts", {kTokens, kRoutes}, "int32"));
  require(exactPrefix, "Q4 forward altered a pre-expert stage");

  const std::vector<float> actual = readBuffer<float>(debug.moeRoutedOutput,
      uint64_t{kTokens} * kHidden);
  const std::vector<float> expected = goldens.floatArray(
      "moe_routed_output", {kTokens, kHidden});
  double dot = 0.0, actualNorm = 0.0, expectedNorm = 0.0, errorNorm = 0.0;
  bool finite = true;
  for (size_t i = 0; i < actual.size(); ++i) {
    finite = finite && std::isfinite(actual[i]);
    dot += double{actual[i]} * expected[i];
    actualNorm += double{actual[i]} * actual[i];
    expectedNorm += double{expected[i]} * expected[i];
    const double error = double{actual[i]} - expected[i];
    errorNorm += error * error;
  }
  const double cosine = dot / std::sqrt(actualNorm * expectedNorm);
  const double relativeL2 = std::sqrt(errorNorm / expectedNorm);
  std::cout << std::scientific << std::setprecision(9)
            << "q4_expert_routed_output: cosine=" << cosine
            << " relative_l2=" << relativeL2
            << (finite && cosine > 0.98 && relativeL2 < 0.20 ? " PASS" : " FAIL")
            << '\n';
  require(finite, "Q4 routed output is non-finite");
  require(cosine > 0.98 && relativeL2 < 0.20,
          "Q4 routed output diverges beyond affine-quantization tolerance");
}

bool runForwardProof(metal::MetalBackend &backend, const Qwen4MtpRunner &runner,
                     const GoldenBin &goldens, std::string_view prefix,
                     uint32_t tokens, uint32_t maxBlocks, uint32_t contextStride,
                     uint32_t logicalStart, Qwen4MtpForwardState &state) {
  const auto name = [&](std::string_view key) { return goldenName(prefix, key); };
  const std::vector<float> embeddings = goldens.floatArray(
      name("input_token_embedding"), {tokens, kHidden});
  const std::vector<float> residual = goldens.floatArray(
      name("input_residual_streams"), {tokens, kStreams, kHidden});
  const std::vector<int64_t> positions64 = goldens.integerArray(
      name("positions"), {tokens}, "int64");
  const std::vector<int64_t> logical64 = prefix.empty()
      ? positions64
      : goldens.integerArray(name("logical_positions"), {tokens}, "int32");
  for (size_t i = 0; i < logical64.size(); ++i)
    require(logical64[i] == int64_t(logicalStart + i),
            "golden logical ordinals are not the expected contiguous chunk");

  metal::MetalBuffer embeddingBuffer = floats(backend, embeddings.size(), "mtp-proof-input-emb");
  metal::MetalBuffer residualBuffer = floats(backend, residual.size(), "mtp-proof-input-streams");
  metal::MetalBuffer positionBuffer = ints(backend, positions64.size(), "mtp-proof-input-positions");
  std::memcpy(embeddingBuffer.contents(), embeddings.data(), embeddings.size() * sizeof(float));
  std::memcpy(residualBuffer.contents(), residual.data(), residual.size() * sizeof(float));
  auto *positions = static_cast<int32_t *>(positionBuffer.contents());
  for (size_t i = 0; i < positions64.size(); ++i) positions[i] = int32_t(positions64[i]);

  Qwen4MtpForwardDebug debug = allocateDebug(backend, tokens, maxBlocks, contextStride);
  Qwen4MtpForwardInputs inputs;
  inputs.tokenEmbeddings = embeddingBuffer;
  inputs.residualStreams = residualBuffer;
  inputs.positions = positionBuffer;
  inputs.tokens = tokens;
  inputs.state = &state;
  inputs.logicalStart = logicalStart;
  inputs.contextStride = contextStride;
  metal::CommandGraph graph;
  runner.encodeForward(graph, inputs, debug);
  metal::CommandTicket ticket = backend.submitCommandAsync(graph.command());
  static_cast<void>(ticket.wait());
  require(runner.forwardProofStatus() == 0, "dense proof expert lookup failed");

  const std::string casePrefix = prefix.empty() ? "base" : std::string(prefix);
  const auto stage = [&](std::string_view key) { return casePrefix + "_gpu_" + std::string(key); };
  bool pass = true;
  pass &= reportComparison(stage("post_fusion_streams"), debug.postFusionStreams,
      goldens.floatArray(name("post_fusion_streams"), {tokens, kStreams, kHidden}));
  pass &= reportComparison(stage("post_attn_hc_input"), debug.postAttnHcInput,
      goldens.floatArray(name("post_attn_hc_input"), {tokens, kHidden}));
  pass &= reportComparison(stage("indexer_projected_q"), debug.indexerProjectedQ,
      goldens.floatArray(name("indexer_projected_q"), {tokens, kIndexerHeads, kIndexerDim}));
  pass &= reportComparison(stage("indexer_raw_keys"), debug.indexerRawKeys,
      goldens.floatArray(name("indexer_raw_keys"), {tokens, kIndexerDim}));
  pass &= reportComparison(stage("indexer_block_keys"), debug.indexerBlockKeys,
      goldens.floatArray(name("indexer_block_keys"), {maxBlocks, kIndexerDim}));
  pass &= reportComparison(stage("indexer_block_scores"), debug.indexerBlockScores,
      goldens.floatArray(name("indexer_block_scores"), {tokens, maxBlocks}));
  pass &= reportIntComparison(stage("indexer_block_positions"), debug.indexerBlockPositions,
      goldens.integerArray(name("indexer_block_positions"), {maxBlocks}, "int64"));
  pass &= reportIntComparison(stage("indexer_complete_counts"), debug.indexerCompleteCounts,
      goldens.integerArray(name("indexer_complete_block_counts"), {tokens}, "int32"));
  pass &= reportIntComparison(stage("qsa_selected_indices"), debug.qsaSelectedIndices,
      goldens.integerArray(name("qsa_selected_indices"), {tokens, kSelectionWidth}, "int32"));
  pass &= reportIntComparison(stage("qsa_selected_counts"), debug.qsaSelectedValidCounts,
      goldens.integerArray(name("qsa_selected_valid_counts"), {tokens}, "int32"));
  pass &= reportComparison(stage("attention_query_rope"), debug.attentionQueryRope,
      goldens.floatArray(name("attention_query_rope"), {tokens, kHeads, kHeadDim}));
  pass &= reportComparison(stage("attention_key_rope"), debug.attentionKeyRope,
      goldens.floatArray(name("attention_key_rope"), {tokens, kKvHeads, kHeadDim}));
  pass &= reportComparison(stage("attention_value"), debug.attentionValue,
      goldens.floatArray(name("attention_value"), {tokens, kKvHeads, kHeadDim}));
  pass &= reportComparison(stage("attention_output_gate"), debug.attentionOutputGate,
      goldens.floatArray(name("attention_output_gate"), {tokens, kHeads, kHeadDim}));
  pass &= reportComparison(stage("attention_probabilities"), debug.attentionProbabilities,
      goldens.floatArray(name("attention_probabilities"), {tokens, kHeads, contextStride}));
  pass &= reportComparison(stage("attention_pre_o_gated"), debug.attentionPreOGated,
      goldens.floatArray(name("attention_pre_o_gated"), {tokens, kHeads * kHeadDim}));
  pass &= reportComparison(stage("attention_output"), debug.attentionOutput,
      goldens.floatArray(name("attention_output"), {tokens, kHidden}));
  pass &= reportComparison(stage("post_attention_streams"), debug.postAttentionStreams,
      goldens.floatArray(name("post_attention_streams"), {tokens, kStreams, kHidden}));
  pass &= reportComparison(stage("post_mlp_hc_input"), debug.postMlpHcInput,
      goldens.floatArray(name("post_mlp_hc_input"), {tokens, kHidden}));
  pass &= reportComparison(stage("moe_router_logits"), debug.moeRouterLogits,
      goldens.floatArray(name("moe_router_logits"), {tokens, kExperts}));
  pass &= reportComparison(stage("moe_router_probs"), debug.moeRouterProbs,
      goldens.floatArray(name("moe_router_probs"), {tokens, kExperts}));
  pass &= reportIntComparison(stage("moe_selected_experts"), debug.moeSelectedExperts,
      goldens.integerArray(name("moe_selected_experts"), {tokens, kRoutes}, "int32"));
  pass &= reportComparison(stage("moe_selected_weights"), debug.moeSelectedWeights,
      goldens.floatArray(name("moe_selected_weights"), {tokens, kRoutes}));
  pass &= reportComparison(stage("moe_routed_output"), debug.moeRoutedOutput,
      goldens.floatArray(name("moe_routed_output"), {tokens, kHidden}));
  pass &= reportComparison(stage("moe_shared_output"), debug.moeSharedOutput,
      goldens.floatArray(name("moe_shared_output"), {tokens, kHidden}));
  pass &= reportComparison(stage("moe_shared_scalar"), debug.moeSharedScalar,
      goldens.floatArray(name("moe_shared_scalar"), {tokens, 1}));
  pass &= reportComparison(stage("moe_output"), debug.moeOutput,
      goldens.floatArray(name("moe_output"), {tokens, kHidden}));
  pass &= reportComparison(stage("post_moe_streams"), debug.postMoeStreams,
      goldens.floatArray(name("post_moe_streams"), {tokens, kStreams, kHidden}));
  pass &= reportComparison(stage("multi_hidden_flat"), debug.postMoeStreams,
      goldens.floatArray(name("multi_hidden_flat"), {tokens, kWideHidden}));
  pass &= reportComparison(stage("hmtp"), debug.hmtp,
      goldens.floatArray(name("hmtp"), {tokens, kHidden}));
  return pass;
}

std::vector<uint32_t> expertUnion(const GoldenBin &goldens, std::string_view prefix,
                                  uint32_t tokens) {
  const std::vector<int64_t> selected = goldens.integerArray(
      goldenName(prefix, "moe_selected_experts"), {tokens, kRoutes}, "int32");
  std::set<uint32_t> experts;
  for (const int64_t expert : selected) {
    require(expert >= 0 && expert < kExperts, "golden expert id out of range");
    experts.insert(uint32_t(expert));
  }
  return {experts.begin(), experts.end()};
}

Qwen4MtpConfig proofConfig(const std::filesystem::path &expertCache,
                           std::vector<uint32_t> experts, bool loadQuantized) {
  Qwen4MtpConfig config;
  config.lanes = 1;
  config.expertCachePath = expertCache;
  config.loadQuantizedExperts = loadQuantized;
  config.denseProofExpertIds = std::move(experts);
  return config;
}

void validateContinuationOrdering(const GoldenBin &goldens) {
  const std::vector<int64_t> selection = goldens.integerArray(
      "part2_qsa_selected_indices", {kContinuationPartTokens, kSelectionWidth}, "int32");
  const std::vector<int64_t> counts = goldens.integerArray(
      "part2_qsa_selected_valid_counts", {kContinuationPartTokens}, "int32");
  require(counts[0] == 7, "first continuation row must see all seven causal ordinals");
  for (int64_t ordinal = 0; ordinal < 7; ++ordinal)
    require(selection[ordinal] == ordinal,
            "first continuation row does not attend across the prior boundary");
  const std::vector<int64_t> expectedLast{
      8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3};
  require(counts[5] == int64_t(expectedLast.size()),
          "final continuation row selection count mismatch");
  const size_t rowBase = size_t{5} * kSelectionWidth;
  for (size_t i = 0; i < expectedLast.size(); ++i)
    require(selection[rowBase + i] == expectedLast[i],
            "score-ranked multi-block expansion order mismatch in golden");
  std::cout << "continuation_semantics: cross-boundary KV ordinals 0..6, "
               "block1 completes at ordinal 7, tail rows 8..10 append last, "
               "final complete-block order is [2,1,0] PASS\n";
}

// ---------------------------------------------------------------------------
// DMTP capture plumbing tests (first live-integration slice). The synthetic
// values below are exactly representable in bf16 (small integers and halves),
// so the fp32→bf16 conversion is exact and the comparisons are bitwise — any
// layout, stride or row-offset error in the capture copy fails exactly.
// ---------------------------------------------------------------------------

float bf16ToFloat(uint16_t bits) {
  const uint32_t wide = uint32_t{bits} << 16;
  float value;
  std::memcpy(&value, &wide, sizeof(float));
  return value;
}

// Distinct, bf16-exact synthetic stream values: row-dependent sign and scale
// so a row permutation or stride error cannot accidentally match.
float syntheticStreamValue(uint32_t row, uint32_t d) {
  const int magnitude = int((d % 13) + 1) * (row % 2 ? 2 : 1);
  const float base = float(magnitude) * 0.5f - 4.0f;
  return row % 3 == 0 ? -base : base;
}

void fillSyntheticStreams(metal::MetalBuffer &streams, uint32_t rows, uint32_t width) {
  auto *data = static_cast<float *>(streams.contents());
  require(data != nullptr, "synthetic stream scratch is not CPU-visible");
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t d = 0; d < width; ++d)
      data[uint64_t{row} * width + d] = syntheticStreamValue(row, d);
}

void requireBf16RowsMatch(const metal::MetalBuffer &capture, uint32_t captureRowBegin,
                          const std::vector<float> &expectedRows, uint32_t width,
                          const char *what) {
  const auto *bits = static_cast<const uint16_t *>(capture.contents());
  require(bits != nullptr, "capture staging is not CPU-visible");
  for (uint32_t row = 0; row < expectedRows.size() / width; ++row)
    for (uint32_t d = 0; d < width; ++d) {
      const float actual = bf16ToFloat(bits[uint64_t{captureRowBegin + row} * width + d]);
      const float expected = expectedRows[uint64_t{row} * width + d];
      if (actual != expected)
        fail(std::string(what) + ": capture mismatch at row " + std::to_string(row) +
             " element " + std::to_string(d) + " actual=" + std::to_string(actual) +
             " expected=" + std::to_string(expected));
    }
}

// Flag gating: absent RICHENGINE_DMTP means no capture state at all; presence
// enables. The production encode sites sit behind `if (dmtpCapture_)`, so a
// nullopt factory result is the structural guarantee that no capture dispatch
// is ever encoded when the flag is off.
void checkDmtpFlagGating(metal::MetalBackend &backend) {
  unsetenv("RICHENGINE_DMTP");
  require(!qwen4DmtpEnabled(), "DMTP flag reads enabled while unset");
  require(!makeQwen4MtpCaptureState(backend, kWideHidden, 32, 16, 4).has_value(),
          "capture state allocated with the flag off");
  setenv("RICHENGINE_DMTP", "1", 1);
  require(qwen4DmtpEnabled(), "DMTP flag reads disabled while set");
  auto state = makeQwen4MtpCaptureState(backend, kWideHidden, 32, 16, 4);
  require(state.has_value() && state->verifyRows && state->prefillRows &&
              state->prefillCarry && state->hmtpStash,
          "capture state incomplete with the flag on");
  require(state->verifyRowCapacity == 32 && state->prefillRowCapacity == 16 &&
              state->sequenceCapacity == 4 && state->hyperWidth == kWideHidden,
          "capture state capacities mismatch");
  unsetenv("RICHENGINE_DMTP");
  std::cout << "dmtp_flag_gating: absent=off/no-allocation, present=on PASS\n";
}

// Verify-side capture: a 2-lane stride-8 synthetic verify step. The copy must
// be verbatim lane-major, and the layout record must carry the consumption
// contract inputs (lanes/stride/rows/positions) the commit-pass slice needs.
void checkVerifyCaptureCopy(metal::MetalBackend &backend) {
  setenv("RICHENGINE_DMTP", "1", 1);
  auto state = makeQwen4MtpCaptureState(backend, kWideHidden, 32, 16, 4);
  require(state.has_value(), "capture state unavailable for the copy test");
  constexpr uint32_t lanes = 2, stride = 8, rows = lanes * stride;
  metal::MetalBuffer streams = floats(backend, uint64_t{rows} * kWideHidden,
                                      "dmtp-test-verify-streams");
  fillSyntheticStreams(streams, rows, kWideHidden);
  const std::vector<uint64_t> positions{1000, 2000};
  metal::CommandGraph graph;
  const size_t dispatchesBefore = graph.dispatches().size();
  state->encodeVerifyCapture(graph, streams, {kHidden, kStreams, 320}, rows,
                             lanes, stride, positions);
  require(graph.dispatches().size() == dispatchesBefore + 1,
          "verify capture should encode exactly one dispatch");
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());

  std::vector<float> expected(uint64_t{rows} * kWideHidden);
  for (uint32_t row = 0; row < rows; ++row)
    for (uint32_t d = 0; d < kWideHidden; ++d)
      expected[uint64_t{row} * kWideHidden + d] = syntheticStreamValue(row, d);
  requireBf16RowsMatch(state->verifyRows, 0, expected, kWideHidden, "verify capture");
  require(state->verifyLayout.lanes == lanes && state->verifyLayout.stride == stride &&
              state->verifyLayout.rows == rows,
          "verify capture layout record mismatch");
  require(state->verifyLayout.firstPositions == positions,
          "verify capture first positions mismatch");
  unsetenv("RICHENGINE_DMTP");
  std::cout << "dmtp_verify_capture: 2x8 lane-major verbatim bf16 copy, exact PASS\n";
}

// Prefill-side capture and the 1-row residual carry: two chained chunks of one
// sequence (positions 100..111 then 112..115). The chunk copy must be verbatim;
// the carry slot must hold the chunk's last row after each chunk, because the
// next chunk's first token pairs with the residual state one position before
// it — the row scratch reuse would otherwise lose. Chain bookkeeping must
// record both chunks so the pairing arithmetic is recoverable.
void checkPrefillCaptureCarry(metal::MetalBackend &backend) {
  setenv("RICHENGINE_DMTP", "1", 1);
  auto state = makeQwen4MtpCaptureState(backend, kWideHidden, 32, 16, 4);
  require(state.has_value(), "capture state unavailable for the prefill test");

  const auto encodeChunk = [&](uint32_t rows, uint64_t positionBegin) {
    metal::MetalBuffer streams = floats(backend, uint64_t{rows} * kWideHidden,
                                        "dmtp-test-prefill-streams");
    fillSyntheticStreams(streams, rows, kWideHidden);
    const std::vector<Qwen4MtpPrefillChunkRecord> chunks{
        {0, positionBegin, rows, 0}};
    metal::CommandGraph graph;
    state->encodePrefillCapture(graph, backend, streams, {kHidden, kStreams, 320},
                                rows, chunks);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    std::vector<float> expected(uint64_t{rows} * kWideHidden);
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t d = 0; d < kWideHidden; ++d)
        expected[uint64_t{row} * kWideHidden + d] = syntheticStreamValue(row, d);
    return expected;
  };

  const std::vector<float> chunk1 = encodeChunk(12, 100);
  requireBf16RowsMatch(state->prefillRows, 0, chunk1, kWideHidden, "prefill chunk1");
  // The carry is the chunk's last row: exactly one row at carry slot 0.
  const std::vector<float> carry1(chunk1.end() - kWideHidden, chunk1.end());
  requireBf16RowsMatch(state->prefillCarry, 0, carry1, kWideHidden, "prefill carry1");
  require(state->prefillChunks.size() == 1 &&
              state->prefillChunks[0].positionBegin == 100 &&
              state->prefillChunks[0].rows == 12,
          "prefill chunk1 bookkeeping mismatch");

  const std::vector<float> chunk2 = encodeChunk(4, 112);
  requireBf16RowsMatch(state->prefillRows, 0, chunk2, kWideHidden, "prefill chunk2");
  const std::vector<float> carry2(chunk2.end() - kWideHidden, chunk2.end());
  requireBf16RowsMatch(state->prefillCarry, 0, carry2, kWideHidden, "prefill carry2");
  requireBf16RowsMatch(state->prefillCarryPrevious, 0, carry1, kWideHidden,
                       "prefill previous carry");
  require(state->prefillChunks.size() == 2 &&
              state->prefillChunks[1].positionBegin == 112 &&
              state->prefillChunks[1].rows == 4,
          "prefill chunk2 bookkeeping mismatch");
  // The pairing arithmetic the MTP prefill feed recovers from the records:
  // chunk2's first token (position 112) pairs with the residual state at
  // position 111 — chunk1's last row, which was the carry content between the
  // two chunks.
  const Qwen4MtpPrefillChunkRecord &first = state->prefillChunks[0];
  const Qwen4MtpPrefillChunkRecord &second = state->prefillChunks[1];
  require(second.positionBegin - 1 == first.positionBegin + first.rows - 1,
          "prefill carry chain positions do not join");

  state->resetPrefillChain();
  require(state->prefillChunks.empty(), "prefill chain reset failed");
  unsetenv("RICHENGINE_DMTP");
  std::cout << "dmtp_prefill_capture: chunk copy + 1-row carry + chain bookkeeping PASS\n";
}

// ---------------------------------------------------------------------------
// Synthetic fixed-width commit-pass validation (second live-integration
// slice). It uses the real checkpoint weights and continuation golden inputs,
// but the production-shaped bf16 input planes and device retained-count mask:
// rows 0..5 are part2 of the continuation oracle, rows 6..7 are deliberately
// zero padding, retained=6. The stash must therefore equal part2's hmtp row
// 5, and dense-cache ordinals for padding rows must remain untouched.
// ---------------------------------------------------------------------------

uint16_t floatToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

metal::MetalBuffer bf16Buffer(metal::MetalBackend &backend,
                              const std::vector<float> &values,
                              std::string_view label) {
  metal::MetalBuffer buffer = backend.allocateBuffer(
      values.size() * sizeof(uint16_t), metal::BufferStorage::Shared, label);
  auto *out = static_cast<uint16_t *>(buffer.contents());
  require(out != nullptr, "bf16 test buffer is not CPU-visible");
  for (size_t index = 0; index < values.size(); ++index)
    out[index] = floatToBf16(values[index]);
  return buffer;
}

bool compareProductionRounded(const std::vector<float> &actual,
                              const std::vector<float> &expected,
                              double &maxAbs, double &worstRatio,
                              size_t &worstIndex) {
  maxAbs = 0.0;
  worstRatio = 0.0;
  worstIndex = 0;
  // The production-commit golden is the same fp32 continuation oracle run on
  // bf16-rounded inputs, so only ordinary GPU reduction-order noise remains.
  constexpr double atol = 2e-4;
  constexpr double rtol = 2e-3;
  for (size_t index = 0; index < expected.size(); ++index) {
    const double difference = std::fabs(double(actual[index]) - double(expected[index]));
    const double allowed = atol + rtol * std::fabs(double(expected[index]));
    const double ratio = difference / allowed;
    maxAbs = std::max(maxAbs, difference);
    if (ratio > worstRatio) {
      worstRatio = ratio;
      worstIndex = index;
    }
  }
  return worstRatio <= 1.0;
}

Qwen4MtpRuntimeState prepareSyntheticCommitRuntime(
    metal::MetalBackend &backend, const Qwen4MtpRunner &runner,
    const GoldenBin &goldens) {
  constexpr uint32_t lanes = 1;
  constexpr uint32_t width = 8;
  constexpr uint32_t capacity = 16;
  Qwen4MtpRuntimeState runtime =
      makeQwen4MtpRuntimeState(backend, lanes, capacity, width);

  // Feed part1 as production-shaped bf16 rows. Positions are shifted one
  // higher than the fp32 oracle (1..6 rather than 0..5), matching the live
  // pairing contract in which input token position t occupies cache ordinal
  // t-1. RoPE is relative across the whole cache, so this uniform shift must
  // preserve the oracle continuation values.
  const std::vector<float> part1Embeddings = goldens.floatArray(
      "part1_input_token_embedding", {kContinuationPartTokens, kHidden});
  const std::vector<float> part1Residual = goldens.floatArray(
      "part1_input_residual_streams", {kContinuationPartTokens, kStreams, kHidden});
  metal::MetalBuffer feedEmbeddings =
      bf16Buffer(backend, part1Embeddings, "dmtp-commit-feed-emb");
  metal::MetalBuffer feedResidual =
      bf16Buffer(backend, part1Residual, "dmtp-commit-feed-residual");
  const std::vector<uint64_t> feedPositions{1, 2, 3, 4, 5, 6};
  Qwen4MtpFeedInputs feed;
  feed.tokenEmbeddings = feedEmbeddings;
  feed.residualStreams = feedResidual;
  feed.positions = feedPositions;
  feed.rows = kContinuationPartTokens;
  feed.stateLane = 0;
  feed.logicalStart = 0;
  metal::CommandGraph graph;
  runner.encodeFeedRows(graph, runtime, feed);
  static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  require(runner.forwardProofStatus() == 0,
          "prefill-feed dense proof expert lookup failed");
  return runtime;
}

void checkSyntheticCommitPass(metal::MetalBackend &backend,
                              const Qwen4MtpRunner &runner,
                              Qwen4MtpRuntimeState &runtime,
                              const GoldenBin &goldens) {
  constexpr uint32_t lanes = 1;
  constexpr uint32_t width = 8;
  constexpr uint32_t retained = 6;

  std::vector<float> commitEmbeddings(uint64_t{width} * kHidden, 0.0f);
  std::vector<float> commitResidual(uint64_t{width} * kWideHidden, 0.0f);
  const std::vector<float> part2Embeddings = goldens.floatArray(
      "part2_input_token_embedding", {kContinuationPartTokens, kHidden});
  const std::vector<float> part2Residual = goldens.floatArray(
      "part2_input_residual_streams", {kContinuationPartTokens, kStreams, kHidden});
  std::copy(part2Embeddings.begin(), part2Embeddings.end(), commitEmbeddings.begin());
  std::copy(part2Residual.begin(), part2Residual.end(), commitResidual.begin());
  // Production rejected rows are not naturally zero: OutputTokens and the HC
  // capture still contain real rejected-row values. Fill the padding rows
  // with deterministic nonzero garbage so the commit pass must prove its
  // upstream-conformance zeroing rather than inherit zero inputs here.
  for (uint32_t row = retained; row < width; ++row) {
    for (uint32_t d = 0; d < kHidden; ++d)
      commitEmbeddings[uint64_t{row} * kHidden + d] =
          0.03125f * float((row * 17 + d) % 13 + 1);
    for (uint32_t d = 0; d < kWideHidden; ++d)
      commitResidual[uint64_t{row} * kWideHidden + d] =
          -0.015625f * float((row * 19 + d) % 11 + 1);
  }
  metal::MetalBuffer commitEmbeddingBuffer =
      bf16Buffer(backend, commitEmbeddings, "dmtp-commit-emb");
  metal::MetalBuffer commitResidualBuffer =
      bf16Buffer(backend, commitResidual, "dmtp-commit-residual");
  metal::MetalBuffer retainedBuffer = backend.allocateBuffer(
      sizeof(uint32_t), metal::BufferStorage::Shared, "dmtp-commit-retained");
  *static_cast<uint32_t *>(retainedBuffer.contents()) = retained;
  metal::MetalBuffer stash = floats(backend, kHidden, "dmtp-commit-hmtp-stash");
  zero(stash);
  const std::vector<uint64_t> firstPositions{kContinuationPartTokens};
  const std::vector<uint32_t> stateLanes{0};
  Qwen4MtpCommitInputs commit;
  commit.tokenEmbeddings = commitEmbeddingBuffer;
  commit.residualStreams = commitResidualBuffer;
  commit.retainedCounts = retainedBuffer;
  commit.hmtpStash = stash;
  commit.firstPositions = firstPositions;
  commit.stateLanes = stateLanes;
  commit.lanes = lanes;
  {
    metal::CommandGraph graph;
    runner.encodeCommitPass(graph, runtime, commit);
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
  }
  // Dense proof expert slices cover only the golden continuation rows. The
  // two fixed-width padding rows may route outside that small union; their
  // outputs are irrelevant because retained=6 masks every cache write and the
  // stash gather. Production Q4 slabs contain all 512 experts, so this is a
  // test-harness limitation rather than a commit-pass semantics exception.

  const std::vector<int64_t> expectedRoutes64 = goldens.integerArray(
      "production_commit_moe_selected_experts", {kContinuationPartTokens, kRoutes}, "int32");
  const std::vector<int32_t> actualRoutes = readBuffer<int32_t>(
      runtime.debug.moeSelectedExperts, uint64_t{width} * kRoutes);
  const std::vector<float> actualRouteWeights = readBuffer<float>(
      runtime.debug.moeSelectedWeights, uint64_t{width} * kRoutes);
  size_t routeMismatches = 0;
  for (uint32_t row = 0; row < kContinuationPartTokens; ++row)
    for (uint32_t slot = 0; slot < kRoutes; ++slot)
      routeMismatches += actualRoutes[uint64_t{row} * kRoutes + slot] !=
                         expectedRoutes64[uint64_t{row} * kRoutes + slot];
  for (uint32_t row = retained; row < width; ++row)
    for (uint32_t slot = 0; slot < kRoutes; ++slot) {
      require(actualRoutes[uint64_t{row} * kRoutes + slot] == 512,
              "rejected commit row routed a real expert");
      require(actualRouteWeights[uint64_t{row} * kRoutes + slot] == 0.0f,
              "rejected commit row kept a nonzero route weight");
    }
  const std::vector<float> widenedEmbeddings = readBuffer<float>(
      runtime.tokenEmbeddings, uint64_t{width} * kHidden);
  const std::vector<float> widenedResiduals = readBuffer<float>(
      runtime.residualStreams, uint64_t{width} * kWideHidden);
  for (uint32_t row = retained; row < width; ++row) {
    for (uint32_t d = 0; d < kHidden; ++d)
      require(widenedEmbeddings[uint64_t{row} * kHidden + d] == 0.0f,
              "rejected commit embedding row was not zeroed");
    for (uint32_t d = 0; d < kWideHidden; ++d)
      require(widenedResiduals[uint64_t{row} * kWideHidden + d] == 0.0f,
              "rejected commit residual row was not zeroed");
  }
  std::cout << "dmtp_commit_routes: first-six-row mismatches=" << routeMismatches
            << " (bf16 input rounding diagnostic); invalid rows zeroed+unrouted PASS\n";

  const std::vector<float> expectedHmtp = goldens.floatArray(
      "production_commit_hmtp", {kContinuationPartTokens, kHidden});
  const std::vector<float> expectedLast(
      expectedHmtp.begin() + uint64_t{retained - 1} * kHidden,
      expectedHmtp.begin() + uint64_t{retained} * kHidden);
  const std::vector<float> actual = readBuffer<float>(stash, kHidden);
  double maxAbs = 0.0, worstRatio = 0.0;
  size_t worstIndex = 0;
  const bool pass = compareProductionRounded(actual, expectedLast, maxAbs,
                                             worstRatio, worstIndex);
  std::cout << std::scientific << std::setprecision(9)
            << "dmtp_commit_hmtp: max_abs=" << maxAbs
            << " tolerance_ratio=" << worstRatio
            << " worst_index=" << worstIndex
            << (pass ? " PASS" : " FAIL") << '\n';
  require(pass, "synthetic commit-pass hmtp does not match the continuation oracle");

  // Rows 6..7 occupy dense ordinals 12..13 for this base-6 pass. They are
  // zero-filled padding inputs; more importantly retained=6 must prevent all
  // K/V/indexer cache writes at those ordinals. Runtime cache storage starts
  // zeroed, so any write here is exactly observable.
  constexpr uint32_t kvWidth = kKvHeads * kHeadDim;
  const std::vector<float> keys = readBuffer<float>(
      runtime.lanes[0].cache.attentionKeys, uint64_t{runtime.cacheCapacity} * kvWidth);
  const std::vector<float> values = readBuffer<float>(
      runtime.lanes[0].cache.attentionValues, uint64_t{runtime.cacheCapacity} * kvWidth);
  const std::vector<float> raw = readBuffer<float>(
      runtime.lanes[0].cache.indexerRawKeys, uint64_t{runtime.cacheCapacity} * kIndexerDim);
  const std::vector<int32_t> rope = readBuffer<int32_t>(
      runtime.lanes[0].cache.ropePositions, runtime.cacheCapacity);
  for (uint32_t ordinal = 12; ordinal < 14; ++ordinal) {
    for (uint32_t d = 0; d < kvWidth; ++d) {
      require(keys[uint64_t{ordinal} * kvWidth + d] == 0.0f,
              "rejected commit row wrote an attention key");
      require(values[uint64_t{ordinal} * kvWidth + d] == 0.0f,
              "rejected commit row wrote an attention value");
    }
    for (uint32_t d = 0; d < kIndexerDim; ++d)
      require(raw[uint64_t{ordinal} * kIndexerDim + d] == 0.0f,
              "rejected commit row wrote an indexer key");
    require(rope[ordinal] == 0, "rejected commit row wrote a rope position");
  }
  std::cout << "dmtp_commit_mask: retained=6 masked rows 6..7; hmtp came from row 5 PASS\n";
}

// The target head of RICHENGINE_MTP_PROFILE_TARGET, loaded through exactly
// the production GGUF image path. Only head.bin is materialized; the loader's
// layer/embedding plans stay unwired. The first three sections are qwen4exp's
// final hyper-connection, consumed in loadQwen4ExpWeights's order before the
// vocabulary projection.
ops::Projection loadProfileVocabularyHead(
    metal::MetalBackend &backend, const std::filesystem::path &targetDirectory) {
  const TargetLayout layout = qwen4ExpTargetLayout();
  gguf::TargetGeometry geometry = ggufTargetGeometry(layout);
  WeightImages images(backend);
  GgufTargetLoader loader(backend, images, findTargetGgufs(targetDirectory), geometry);
  WeightFile file = loader.head();
  const BlockTargetFormat format;
  static_cast<void>(format.norm(file, layout.streamWidth(), "final-hyper"));
  static_cast<void>(format.projection(file, layout.hyperRank,
                                      layout.streamWidth(), "final-hyper"));
  static_cast<void>(format.projection(file, layout.streamWidth(),
                                      layout.hyperRank, "final-hyper"));
  ops::Projection head = format.projection(
      file, paddedVocabularySize(layout.vocabularySize), layout.hiddenSize,
      "logits");
  head.destination = ops::FloatOutput::Float32;
  file.finish();
  return head;
}

metal::MetalBuffer scratchField(metal::MetalBackend &backend, uint64_t bytes,
                                std::string_view label) {
  metal::MetalBuffer buffer = backend.allocateBuffer(
      std::max<uint64_t>(bytes, 16), metal::BufferStorage::Shared, label);
  std::memset(buffer.contents(), 0, buffer.sizeBytes());
  return buffer;
}

ops::LinearScratch profileLinearScratch(metal::MetalBackend &backend,
                                        const ops::LinearScratchSize &size) {
  ops::LinearScratch scratch;
  scratch.input = scratchField(backend, size.input, "dmtp-profile-linear-input");
  scratch.sums = scratchField(backend, size.sums, "dmtp-profile-linear-sums");
  scratch.partials = scratchField(backend, size.partials, "dmtp-profile-linear-partials");
  scratch.counters = scratchField(backend, size.counters, "dmtp-profile-linear-counters");
  scratch.rotated = scratchField(backend, size.rotated, "dmtp-profile-linear-rotated");
  scratch.intermediate = scratchField(backend, size.intermediate, "dmtp-profile-linear-intermediate");
  return scratch;
}

// Measurement-only commit-pass driver. It deliberately uses the production
// Q4 slabs rather than the dense proof expert union, and starts at a nonzero
// logical context so the attention/indexer shapes resemble decode rather than
// the length-4 proof. RICHENGINE_OP_TIMINGS=1 adds the per-pipeline table;
// ticket timings remain available without it. No oracle comparison runs here:
// this harness isolates cost, while the normal test path owns correctness.
// RICHENGINE_MTP_PROFILE_TARGET=<target directory> appends the production T1
// sequence: hmtp gather, shared GGUF vocabulary projection, greedy argmax and
// draft-row scatter.
void profileCommitPass(metal::MetalBackend &backend,
                       const Qwen4MtpCheckpoint &checkpoint,
                       const GoldenBin &continuationGoldens,
                       const std::filesystem::path &expertCache) {
  constexpr uint32_t lanes = 1;
  constexpr uint32_t width = 8;
  constexpr uint32_t retained = 6;
  const auto envUnsigned = [](const char *name, uint32_t fallback) {
    const char *value = std::getenv(name);
    if (!value || !*value) return fallback;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    return end && *end == '\0' && parsed > 0 && parsed < 100000
               ? static_cast<uint32_t>(parsed)
               : fallback;
  };
  const uint32_t warmups = envUnsigned("RICHENGINE_MTP_PROFILE_WARMUPS", 3);
  const uint32_t iterations = envUnsigned("RICHENGINE_MTP_PROFILE_ITERATIONS", 12);
  const uint32_t initialPosition = envUnsigned("RICHENGINE_MTP_PROFILE_START", 256);
  require(initialPosition + uint64_t{warmups + iterations} * retained + width <=
              RICHENGINE_MTP_PROOF_MAX_CONTEXT,
          "profile logical range exceeds the runtime cache");

  Qwen4MtpConfig config = proofConfig(expertCache, {}, true);
  Qwen4MtpWeights weights = loadQwen4MtpWeights(backend, checkpoint, config);
  require(!weights.moe.denseProof.slots && weights.moe.expertGate.packed,
          "commit profile must use the production Q4 slabs");
  Qwen4MtpRunner runner(backend, std::move(weights), config);
  Qwen4MtpRuntimeState runtime = makeQwen4MtpRuntimeState(
      backend, lanes, RICHENGINE_MTP_PROOF_MAX_CONTEXT, width);

  std::vector<float> commitEmbeddings(uint64_t{width} * kHidden, 0.0f);
  std::vector<float> commitResidual(uint64_t{width} * kWideHidden, 0.0f);
  const std::vector<float> part2Embeddings = continuationGoldens.floatArray(
      "part2_input_token_embedding", {kContinuationPartTokens, kHidden});
  const std::vector<float> part2Residual = continuationGoldens.floatArray(
      "part2_input_residual_streams", {kContinuationPartTokens, kStreams, kHidden});
  std::copy(part2Embeddings.begin(), part2Embeddings.end(), commitEmbeddings.begin());
  std::copy(part2Residual.begin(), part2Residual.end(), commitResidual.begin());
  metal::MetalBuffer embeddingBuffer =
      bf16Buffer(backend, commitEmbeddings, "dmtp-profile-emb");
  metal::MetalBuffer residualBuffer =
      bf16Buffer(backend, commitResidual, "dmtp-profile-residual");
  metal::MetalBuffer retainedBuffer = backend.allocateBuffer(
      sizeof(uint32_t), metal::BufferStorage::Shared, "dmtp-profile-retained");
  *static_cast<uint32_t *>(retainedBuffer.contents()) = retained;
  metal::MetalBuffer stash = floats(backend, kHidden, "dmtp-profile-stash");
  zero(stash);

  std::unique_ptr<ops::Projection> vocabularyHead;
  std::unique_ptr<ops::Linear> headLinear;
  ops::LinearScratch headScratch;
  metal::MetalBuffer t1Input;
  metal::MetalBuffer t1Logits;
  metal::MetalBuffer t1PartialValues;
  metal::MetalBuffer t1PartialIndices;
  metal::MetalBuffer t1Tokens;
  metal::MetalBuffer draftInput;
  DmtpT1GatherParams gather{};
  DmtpT1ArgmaxParams argmax{};
  DmtpDraftInputParams scatter{};
  uint32_t t1StorageRows = 0;
  if (const char *target = std::getenv("RICHENGINE_MTP_PROFILE_TARGET");
      target && *target) {
    vocabularyHead = std::make_unique<ops::Projection>(
        loadProfileVocabularyHead(backend, target));
    headLinear = std::make_unique<ops::Linear>(backend.capabilities());
    constexpr uint32_t t1ActivationRows = 8;
    const ops::LinearPlan headPlan = headLinear->decodePlan(
        *vocabularyHead, lanes, ops::LinearEpilogue::None, nullptr,
        t1ActivationRows);
    t1StorageRows = headPlan.storageRows();
    headScratch = profileLinearScratch(backend, headPlan.scratchSize());
    t1Input = backend.allocateBuffer(
        uint64_t{t1StorageRows} * kHidden * sizeof(uint16_t),
        metal::BufferStorage::Shared, "dmtp-profile-t1-input");
    t1Logits = backend.allocateBuffer(
        uint64_t{t1StorageRows} * vocabularyHead->outputSize * sizeof(float),
        metal::BufferStorage::Shared, "dmtp-profile-t1-logits");
    t1PartialValues = backend.allocateBuffer(
        uint64_t{t1StorageRows} * 32 * sizeof(float),
        metal::BufferStorage::Shared, "dmtp-profile-t1-values");
    t1PartialIndices = backend.allocateBuffer(
        uint64_t{t1StorageRows} * 32 * sizeof(uint32_t),
        metal::BufferStorage::Shared, "dmtp-profile-t1-indices");
    t1Tokens = backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared,
                                      "dmtp-profile-t1-token");
    draftInput = backend.allocateBuffer(
        uint64_t{lanes} * width * sizeof(uint32_t), metal::BufferStorage::Shared,
        "dmtp-profile-draft-input");
    zero(t1Tokens);
    zero(draftInput);

    gather.rows = t1StorageRows;
    gather.lanes = lanes;
    gather.hidden = kHidden;
    gather.rowStride = t1ActivationRows;
    argmax.lanes = lanes;
    argmax.vocabulary = qwen4ExpTargetLayout().vocabularySize;
    argmax.stride = vocabularyHead->outputSize;
    argmax.rowStride = t1ActivationRows;
    scatter.lanes = lanes;
    scatter.queryRows = width;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      gather.stateLanes[lane] = 0;
      argmax.stateLanes[lane] = 0;
      scatter.stateLanes[lane] = 0;
    }
    const ops::QuantizedSegment &segment = vocabularyHead->blocks().segments.front();
    std::cout << "dmtp_t1_profile_head: format=" << segment.name()
              << " out=" << vocabularyHead->outputSize
              << " in=" << vocabularyHead->inputSize
              << " rows=" << t1StorageRows
              << " splits=" << headPlan.configuration().splits
              << " pipeline=" << headPlan.pipeline() << '\n';
  }

  std::vector<double> gpuSeconds;
  std::vector<double> wallSeconds;
  std::vector<uint64_t> firstPositions(1, initialPosition);
  const std::vector<uint32_t> stateLanes(1, 0);
  gpuSeconds.reserve(iterations);
  wallSeconds.reserve(iterations);
  const bool stageProfile = std::getenv("RICHENGINE_MTP_PROFILE_STAGES") != nullptr;
  metal::BackendInstrumentation::setDispatchProfiling(backend, stageProfile);
  for (uint32_t iteration = 0; iteration < warmups + iterations; ++iteration) {
    firstPositions[0] = initialPosition + uint64_t{iteration} * retained;
    Qwen4MtpCommitInputs commit;
    commit.tokenEmbeddings = embeddingBuffer;
    commit.residualStreams = residualBuffer;
    commit.retainedCounts = retainedBuffer;
    commit.hmtpStash = stash;
    commit.firstPositions = firstPositions;
    commit.stateLanes = stateLanes;
    commit.lanes = lanes;
    metal::CommandGraph graph;
    runner.encodeCommitPass(graph, runtime, commit);
    if (vocabularyHead) {
      constexpr uint32_t t1ActivationRows = 8;
      const ops::LinearPlan headPlan = headLinear->decodePlan(
          *vocabularyHead, lanes, ops::LinearEpilogue::None, nullptr,
          t1ActivationRows);
      const uint64_t gatherElements = uint64_t{t1StorageRows} * kHidden;
      graph.add("dmtp_gather_hmtp_t1", {stash, t1Input}, gather,
                {(gatherElements + 255) / 256, 1, 1}, {256, 1, 1});
      headLinear->add(graph,
                      {.input = t1Input,
                       .output = t1Logits,
                       .scratch = headScratch},
                      *vocabularyHead, headPlan);
      graph.add("dmtp_argmax_t1_partial",
                {t1Logits, t1PartialValues, t1PartialIndices}, argmax,
                {lanes, 32, 1}, {256, 1, 1});
      graph.add("dmtp_argmax_t1_reduce",
                {t1PartialValues, t1PartialIndices, t1Tokens}, argmax,
                {lanes, 1, 1}, {32, 1, 1});
      graph.add("dmtp_scatter_t1_input", {t1Tokens, draftInput}, scatter,
                {lanes, 1, 1}, {32, 1, 1});
    }
    metal::CommandTicket ticket = backend.submitCommandAsync(graph.command());
    const metal::CommandTiming timing = ticket.wait();
    if (stageProfile && iteration + 1 == warmups)
      static_cast<void>(metal::BackendInstrumentation::takeDispatchProfile(backend));
    if (iteration >= warmups) {
      gpuSeconds.push_back(timing.gpuSeconds);
      wallSeconds.push_back(timing.wallSeconds);
    }
  }
  const auto mean = [](const std::vector<double> &values) {
    return values.empty() ? 0.0
                          : std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  };
  const auto median = [](std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  };
  std::cout << std::fixed << std::setprecision(3)
            << "dmtp_commit_profile: iterations=" << iterations
            << " start=" << initialPosition
            << " wall_mean_ms=" << mean(wallSeconds) * 1000.0
            << " wall_median_ms=" << median(wallSeconds) * 1000.0
            << " gpu_mean_ms=" << mean(gpuSeconds) * 1000.0
            << " gpu_median_ms=" << median(gpuSeconds) * 1000.0 << '\n';
  const std::vector<metal::DispatchTiming> profile =
      metal::BackendInstrumentation::takeDispatchProfile(backend);
  metal::BackendInstrumentation::setDispatchProfiling(backend, false);
  std::map<std::string, std::pair<double, uint64_t>> totals;
  if (!stageProfile) return;
  for (const metal::DispatchTiming &row : profile) {
    totals[row.pipelineName].first += row.gpuSeconds;
    totals[row.pipelineName].second += 1;
  }
  std::vector<std::pair<std::string, std::pair<double, uint64_t>>> ordered(
      totals.begin(), totals.end());
  std::sort(ordered.begin(), ordered.end(), [](const auto &a, const auto &b) {
    return a.second.first > b.second.first;
  });
  double total = 0.0;
  for (const auto &[name, row] : ordered) total += row.first;
  std::cout << "dmtp_commit_profile_stages: serial_gpu_total_ms_per_pass="
            << total * 1000.0 / iterations << '\n';
  for (const auto &[name, row] : ordered)
    std::cout << "  " << row.first * 1000.0 / iterations
              << "ms " << name << " x" << row.second / iterations
              << "/pass\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 5 && argc != 6) {
      std::cerr << "usage: " << argv[0]
                << " <mtp.safetensors> <richengine.metallib> <mtp_golden.bin>"
                << " <mtp_continuation_golden.bin> [expert-cache]\n";
      return 2;
    }
    Qwen4MtpCheckpoint checkpoint(argv[1]);
    GoldenBin goldens(argv[3]);
    GoldenBin continuationGoldens(argv[4]);
    checkInventory(checkpoint);
    checkKvPlan();
    validateContinuationOrdering(continuationGoldens);

    const std::filesystem::path expertCache =
        argc == 6 ? std::filesystem::path(argv[5])
                  : std::filesystem::path(std::string(argv[1]) + ".q4experts");
    metal::MetalBackend backend(argv[2]);

    if (std::getenv("RICHENGINE_MTP_PROFILE_COMMIT")) {
      profileCommitPass(backend, checkpoint, continuationGoldens, expertCache);
      return 0;
    }

    // DMTP capture plumbing (first integration slice): flag gating, the
    // verify copy's verbatim lane-major layout, and the prefill chunk copy
    // with its 1-row residual carry. These run first because they are fast
    // and independent of the checkpoint proofs.
    checkDmtpFlagGating(backend);
    checkVerifyCaptureCopy(backend);
    checkPrefillCaptureCarry(backend);

    std::set<uint32_t> initialExperts;
    for (const uint32_t expert : expertUnion(goldens, "", kTokens))
      initialExperts.insert(expert);
    for (const uint32_t expert : expertUnion(continuationGoldens, "nonzero", kTokens))
      initialExperts.insert(expert);
    require(initialExperts.size() == 32,
            "base + nonzero golden union should remain the M2 32-expert union");

    {
      Qwen4MtpConfig config = proofConfig(
          expertCache, {initialExperts.begin(), initialExperts.end()}, true);
      Qwen4MtpWeights weights = loadQwen4MtpWeights(backend, checkpoint, config);
      checkLoadedWeights(checkpoint, weights, initialExperts.size());
      Qwen4MtpRunner runner(backend, std::move(weights), config);
      require(runner.scratchBytes() > 0, "runner scratch accounting is zero");
      checkEncodeTodo(backend, runner);

      Qwen4MtpForwardState baseState = allocateState(backend, 4);
      if (!runForwardProof(backend, runner, goldens, "", kTokens, 1, 4, 0, baseState))
        fail("Metal MTP standalone forward comparison failed");
      Qwen4MtpForwardState nonzeroState = allocateState(backend, 4);
      if (!runForwardProof(backend, runner, continuationGoldens, "nonzero", kTokens,
                           1, 4, 0, nonzeroState))
        fail("Metal MTP nonzero-position forward comparison failed");
      std::cout << "nonzero_positions: absolute RoPE positions 100..103 PASS\n";
    }

    {
      Qwen4MtpConfig config = proofConfig(expertCache, {}, true);
      Qwen4MtpWeights weights = loadQwen4MtpWeights(backend, checkpoint, config);
      require(!weights.moe.denseProof.slots && weights.moe.expertGate.packed,
              "Q4 smoke unexpectedly loaded dense proof experts");
      Qwen4MtpRunner runner(backend, std::move(weights), config);
      checkQ4ExpertSmoke(backend, runner, goldens);
    }

    Qwen4MtpForwardState continuationState = allocateState(backend, kContinuationCapacity);
    Qwen4MtpRuntimeState syntheticCommitRuntime;
    {
      const std::vector<uint32_t> experts =
          expertUnion(continuationGoldens, "part1", kContinuationPartTokens);
      require(experts.size() <= 64, "part1 dense proof expert union exceeds ABI maximum");
      Qwen4MtpConfig config = proofConfig(expertCache, experts, false);
      Qwen4MtpWeights weights = loadQwen4MtpWeights(backend, checkpoint, config);
      Qwen4MtpRunner runner(backend, std::move(weights), config);
      if (!runForwardProof(backend, runner, continuationGoldens, "part1",
                           kContinuationPartTokens, kContinuationBlocks,
                           kContinuationCapacity, 0, continuationState))
        fail("Metal MTP continuation part1 comparison failed");
      std::cout << "continuation_part1: persistent KV/indexer state written PASS\n";
      syntheticCommitRuntime =
          prepareSyntheticCommitRuntime(backend, runner, continuationGoldens);
      std::cout << "dmtp_prefill_feed: bf16 rows committed to runner cache PASS\n";
    }
    {
      const std::vector<uint32_t> experts =
          expertUnion(continuationGoldens, "part2", kContinuationPartTokens);
      require(experts.size() <= 64, "part2 dense proof expert union exceeds ABI maximum");
      Qwen4MtpConfig config = proofConfig(expertCache, experts, false);
      Qwen4MtpWeights weights = loadQwen4MtpWeights(backend, checkpoint, config);
      Qwen4MtpRunner runner(backend, std::move(weights), config);
      checkSyntheticCommitPass(backend, runner, syntheticCommitRuntime,
                               continuationGoldens);
      if (!runForwardProof(backend, runner, continuationGoldens, "part2",
                           kContinuationPartTokens, kContinuationBlocks,
                           kContinuationCapacity, 6, continuationState))
        fail("Metal MTP continuation part2 comparison failed");
      std::cout << "continuation_part2: prior KV, cross-boundary indexer block, "
                   "tail ordering and score-ranked multi-block selection PASS\n";
    }

    // Opt-in full-dense ablation validation (RICHENGINE_MTP_TEST_DENSE=1):
    // the exact same golden continuation oracles must reproduce through the
    // identity-mapped full-resident dense expert form. This validates both
    // the whole-tensor dense load and the slots==0 kernel fast path against
    // fp32 oracle values, at the cost of a one-off ~5 GiB residency.
    if (std::getenv("RICHENGINE_MTP_TEST_DENSE")) {
      Qwen4MtpConfig config;
      config.lanes = 1;
      config.loadQuantizedExperts = false;
      config.fullDenseExperts = true;
      Qwen4MtpWeights weights = loadQwen4MtpWeights(backend, checkpoint, config);
      require(weights.moe.denseProof.slots == 512 &&
                  weights.moe.denseProof.identityIds &&
                  !weights.moe.expertGate.packed,
              "full dense ablation weight form mismatch");
      Qwen4MtpRunner runner(backend, std::move(weights), config);
      Qwen4MtpForwardState denseState = allocateState(backend, 4);
      if (!runForwardProof(backend, runner, goldens, "", kTokens, 1, 4, 0, denseState))
        fail("Metal MTP full-dense standalone forward comparison failed");
      require(runner.forwardProofStatus() == 0,
              "full-dense forward unexpectedly raised a lookup status");
      std::cout << "full_dense_experts: identity-mapped 512-expert forward matches oracle PASS\n";
    }

    std::cout << "qwen4-mtp-runner: scaffold + standalone/nonzero/continuation GPU forward ok\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "qwen4-mtp-runner: " << error.what() << '\n';
    return 1;
  }
}
