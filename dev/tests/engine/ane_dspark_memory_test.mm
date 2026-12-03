// ANE DSpark memory ownership: fixed tensor sizes, layer/lane shadow views,
// dirty-state transitions and the full-ring rebuild conversion kernel.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ane/DSparkMemory.hpp"
#include "model/ane/DSparkShadows.hpp"
#include "metal/abi/StepPack.h"
#include "ops/DraftAttention.hpp"
#include "tuning/LinearNumerics.hpp"

#import <Foundation/Foundation.h>

#include <array>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using richengine::metal::BufferStorage;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::model::StateAllocationTracker;
using richengine::model::ane::DSparkGeometry;
using richengine::model::ane::DSparkMemory;
using richengine::model::ane::DSparkShadows;
using richengine::ops::DraftAttentionShape;
using richengine::ops::DraftContextCore;
using richengine::ops::DraftHeadCore;
using richengine::test::require;

constexpr uint32_t kLanes = 2;
constexpr uint32_t kLayers = 2;
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kHeadDim = 64;
constexpr uint32_t kRing = RICHENGINE_DRAFT_SLIDING_WINDOW;
constexpr uint32_t kRows = RICHENGINE_DRAFT_QUERY_ROWS;
constexpr uint64_t kRingElements = uint64_t{kKvHeads} * kRing * kHeadDim;

template <class Function> void rejects(Function function) {
  try {
    function();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid ANE DSpark memory request was accepted");
}

uint16_t fp16Bits(float value) {
  const __fp16 converted = static_cast<__fp16>(value);
  uint16_t bits;
  std::memcpy(&bits, &converted, sizeof(bits));
  return bits;
}

DSparkGeometry geometry() {
  return DSparkGeometry{kLanes,
                        kRows,
                        2048,
                        kLayers,
                        kKvHeads,
                        32,
                        kHeadDim,
                        2048,
                        kRing,
                        kRows - 1,
                        true};
}

DraftAttentionShape shape() {
  return DraftAttentionShape{2048,
                             0,
                             3072,
                             2048,
                             32,
                             kKvHeads,
                             kHeadDim,
                             1,
                             2048,
                             DraftHeadCore::Q32K8D64Interleaved,
                             DraftContextCore::Plain2048};
}

void memorySizes(MetalBackend &backend, const DSparkGeometry &geometry) {
  auto tracker = std::make_shared<StateAllocationTracker>();
  const uint64_t before = tracker->bytes.load();
  {
    DSparkMemory memory(backend, tracker, geometry);
    const uint64_t rows = uint64_t{geometry.lanes} * geometry.queryRows;
    require(memory.embedded().sizeBytes() ==
                rows * geometry.hiddenSize * 2 &&
                memory.finalHidden().sizeBytes() == memory.embedded().sizeBytes(),
            "ANE DSpark activation tensor sizes diverged");
    require(memory.ropeCos().sizeBytes() ==
                rows * (geometry.headDimension / 2) * 2 &&
                memory.ropeSin().sizeBytes() == memory.ropeCos().sizeBytes(),
            "ANE DSpark RoPE tensor sizes diverged");
    require(memory.contextMask().sizeBytes() ==
                uint64_t{geometry.lanes} * geometry.ringModulus * 2,
            "ANE DSpark context mask size diverged");
    require(memory.blockMask().sizeBytes() ==
                uint64_t{geometry.lanes} * geometry.queryRows *
                    geometry.queryRows * 2,
            "ANE DSpark block mask size diverged");
    require(memory.scalars().sizeBytes() == 256,
            "ANE DSpark scalar buffer size diverged");
    require(tracker->bytes.load() == before + memory.allocatedBytes(),
            "ANE DSpark memory accounting diverged");
  }
  require(tracker->bytes.load() == before,
          "ANE DSpark memory accounting did not unwind");
}

void shadowLayoutAndRebuild(MetalBackend &backend,
                            const DSparkGeometry &geometry) {
  auto tracker = std::make_shared<StateAllocationTracker>();
  DSparkShadows shadows(backend, tracker, geometry);
  const uint64_t tensorBytes = kRingElements * 2;
  const uint64_t layerBytes = uint64_t{kLanes} * tensorBytes;
  require(shadows.tensorBytes() == tensorBytes &&
              shadows.keys().sizeBytes() == kLayers * layerBytes &&
              shadows.values().sizeBytes() == kLayers * layerBytes,
          "ANE DSpark shadow tensor sizes diverged");
  require(shadows.layerKeys(1).offsetBytes() -
              shadows.keys().offsetBytes() == layerBytes,
          "ANE DSpark layer key view offset diverged");
  require(shadows.laneKeys(1, 1).offsetBytes() -
              shadows.keys().offsetBytes() == layerBytes + tensorBytes,
          "ANE DSpark lane key view offset diverged");
  require(shadows.laneValues(1, 1).offsetBytes() -
              shadows.values().offsetBytes() == layerBytes + tensorBytes,
          "ANE DSpark lane value view offset diverged");
  require(shadows.dirty(0) && shadows.dirty(1),
          "ANE DSpark shadows did not start dirty");
  shadows.markClean(0);
  require(!shadows.dirty(0) && shadows.dirty(1),
          "ANE DSpark shadow clean transition diverged");
  shadows.markAllDirty();
  require(shadows.dirty(0) && shadows.dirty(1),
          "ANE DSpark shadow dirty transition diverged");
  rejects([&] { static_cast<void>(shadows.dirty(kLanes)); });
  rejects([&] { static_cast<void>(shadows.layerKeys(kLayers)); });
  rejects([&] { static_cast<void>(shadows.laneKeys(0, kLanes)); });

  // Fill the artifact tensors with a sentinel so the rebuild proves it writes
  // every element of the selected layer and none of the other layer.
  constexpr uint16_t kUntouched = 0xC2C2;
  std::fill_n(static_cast<uint16_t *>(shadows.keys().contents()),
              shadows.keys().sizeBytes() / 2, kUntouched);
  std::fill_n(static_cast<uint16_t *>(shadows.values().contents()),
              shadows.values().sizeBytes() / 2, kUntouched);

  std::vector<MetalBuffer> ownedKeys, ownedValues;
  ownedKeys.reserve(kLanes);
  ownedValues.reserve(kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    ownedKeys.push_back(backend.allocateBuffer(
        tensorBytes, BufferStorage::Shared, "ane-shadow-test-keys"));
    ownedValues.push_back(backend.allocateBuffer(
        tensorBytes, BufferStorage::Shared, "ane-shadow-test-values"));
    auto *keys = static_cast<uint16_t *>(ownedKeys.back().contents());
    auto *values = static_cast<uint16_t *>(ownedValues.back().contents());
    for (uint64_t index = 0; index < kRingElements; ++index) {
      keys[index] = richengine::ops::tuning::floatToBf16(
          float((index + lane * 17) % 61) / 32.0F - 0.5F);
      values[index] = richengine::ops::tuning::floatToBf16(
          float((index + lane * 29) % 47) / 64.0F - 0.25F);
    }
  }
  std::array<MetalBuffer, RICHENGINE_MAXIMUM_BATCH_WIDTH> keyLanes{}, valueLanes{};
  for (uint32_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane) {
    keyLanes[lane] = ownedKeys[lane < kLanes ? lane : 0];
    valueLanes[lane] = ownedValues[lane < kLanes ? lane : 0];
  }

  CommandGraph graph;
  shadows.addRebuild(graph, 0, keyLanes, valueLanes, shape());
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  const auto *outKeys = static_cast<const uint16_t *>(shadows.layerKeys(0).contents());
  const auto *outValues = static_cast<const uint16_t *>(shadows.layerValues(0).contents());
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const auto *sourceKeys =
        static_cast<const uint16_t *>(ownedKeys[lane].contents());
    const auto *sourceValues =
        static_cast<const uint16_t *>(ownedValues[lane].contents());
    for (uint64_t index = 0; index < kRingElements; ++index) {
      const uint64_t at = uint64_t{lane} * kRingElements + index;
      require(outKeys[at] == fp16Bits(richengine::ops::tuning::bf16ToFloat(sourceKeys[index])),
              "ANE key shadow rebuild conversion diverged");
      require(outValues[at] == fp16Bits(richengine::ops::tuning::bf16ToFloat(sourceValues[index])),
              "ANE value shadow rebuild conversion diverged");
    }
  }
  const auto *otherKeys = static_cast<const uint16_t *>(shadows.layerKeys(1).contents());
  const auto *otherValues = static_cast<const uint16_t *>(shadows.layerValues(1).contents());
  for (uint64_t index = 0; index < uint64_t{kLanes} * kRingElements; ++index) {
    require(otherKeys[index] == kUntouched && otherValues[index] == kUntouched,
            "ANE shadow rebuild wrote another layer");
  }

  DraftAttentionShape mismatched = shape();
  mismatched.kvHeads = 2;
  CommandGraph invalid;
  rejects([&] { shadows.addRebuild(invalid, 0, keyLanes, valueLanes, mismatched); });
  require(invalid.empty(), "invalid ANE shadow rebuild partially encoded a graph");
}


void inputConversion(MetalBackend &backend, const DSparkGeometry &geometry) {
  auto tracker = std::make_shared<StateAllocationTracker>();
  DSparkMemory memory(backend, tracker, geometry);
  const DraftAttentionShape attention = shape();
  const uint64_t rows = uint64_t{kLanes} * geometry.queryRows;
  const uint64_t embeddedElements = rows * geometry.hiddenSize;
  const uint64_t ropeElements = rows * (geometry.headDimension / 2);
  MetalBuffer sourceEmbedded = backend.allocateBuffer(
      embeddedElements * 2, BufferStorage::Shared, "ane-input-source-embedded");
  MetalBuffer sourceCos = backend.allocateBuffer(
      ropeElements * 4, BufferStorage::Shared, "ane-input-source-cos");
  MetalBuffer sourceSin = backend.allocateBuffer(
      ropeElements * 4, BufferStorage::Shared, "ane-input-source-sin");
  auto *embedded = static_cast<uint16_t *>(sourceEmbedded.contents());
  for (uint64_t index = 0; index < embeddedElements; ++index)
    embedded[index] = richengine::ops::tuning::floatToBf16(
        float((index % 127) - 63) / 128.0F);
  auto *cosines = static_cast<float *>(sourceCos.contents());
  auto *sines = static_cast<float *>(sourceSin.contents());
  for (uint64_t index = 0; index < ropeElements; ++index) {
    cosines[index] = float((index % 31) - 15) / 16.0F;
    sines[index] = float((index % 17) - 8) / 32.0F;
  }

  MetalBuffer pack = backend.allocateBuffer(
      uint64_t{kLanes} * sizeof(DecodeStepPackLane), BufferStorage::Shared,
      "ane-input-step-pack");
  auto *lanes = static_cast<DecodeStepPackLane *>(pack.contents());
  lanes[0].cache_length = 700;
  lanes[1].cache_length = 4100;

  richengine::ops::DraftAneInputBuffers buffers{
      sourceEmbedded, sourceCos, sourceSin, memory.embedded(), memory.ropeCos(),
      memory.ropeSin(), memory.contextMask(), memory.blockMask(), pack};
  const std::array<uint32_t, kLanes> ignoredLengths{1, 1};
  CommandGraph graph;
  richengine::ops::DraftAttention::addAneInputConversion(
      graph, std::move(buffers), attention, kLanes, geometry.queryRows,
      geometry.ringModulus, ignoredLengths);
  static_cast<void>(backend.submitCommand(graph.dispatches()));

  const auto *outEmbedded = static_cast<const uint16_t *>(memory.embedded().contents());
  for (uint64_t index = 0; index < embeddedElements; ++index)
    require(outEmbedded[index] ==
                fp16Bits(richengine::ops::tuning::bf16ToFloat(embedded[index])),
            "ANE embedded conversion diverged");
  const auto *outCos = static_cast<const uint16_t *>(memory.ropeCos().contents());
  const auto *outSin = static_cast<const uint16_t *>(memory.ropeSin().contents());
  for (uint64_t index = 0; index < ropeElements; ++index) {
    require(outCos[index] == fp16Bits(cosines[index]),
            "ANE rope cosine conversion diverged");
    require(outSin[index] == fp16Bits(sines[index]),
            "ANE rope sine conversion diverged");
  }
  const auto *block = static_cast<const uint16_t *>(memory.blockMask().contents());
  const uint64_t blockElements = uint64_t{kLanes} * geometry.queryRows * geometry.queryRows;
  for (uint64_t index = 0; index < blockElements; ++index)
    require(block[index] == 0, "ANE block mask was not zero");

  const auto *mask = static_cast<const uint16_t *>(memory.contextMask().contents());
  const uint16_t masked = fp16Bits(-30000.0F);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const uint32_t cacheLength = lanes[lane].cache_length;
    const uint32_t window = attention.slidingWindow;
    const uint32_t start = cacheLength >= window - 1 ? cacheLength - (window - 1) : 0;
    const uint32_t count = cacheLength - start;
    const uint32_t physicalStart = start % geometry.ringModulus;
    const uint32_t physicalEnd = physicalStart + count;
    for (uint32_t slot = 0; slot < geometry.ringModulus; ++slot) {
      bool valid = false;
      if (physicalEnd > geometry.ringModulus)
        valid = slot < physicalEnd - geometry.ringModulus || slot >= physicalStart;
      else
        valid = slot >= physicalStart && slot < physicalEnd;
      require(mask[uint64_t{lane} * geometry.ringModulus + slot] ==
                  (valid ? 0 : masked),
              "ANE context mask validity diverged");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: ane-dspark-memory METALLIB");
    MetalBackend backend(argv[1]);
    const DSparkGeometry contract = geometry();
    memorySizes(backend, contract);
    shadowLayoutAndRebuild(backend, contract);
    inputConversion(backend, contract);
    std::cout << "ane_dspark_memory_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "ane_dspark_memory_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
