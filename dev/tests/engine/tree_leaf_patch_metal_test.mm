// Width-aware tree_leaf_patch placement. The comb layout gives every lane
// RICHENGINE_TREE_VERIFY_NODES / 2 chain rows followed by at most the same
// number of sibling-leaf rows. The ANE token block remains proposal-stride,
// so proposal slots past the leaf half have no row and must be ignored even
// when a stale or corrupt node count would admit them.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/Sampling.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using richengine::metal::BufferStorage;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::ops::Sampling;
using richengine::test::require;

constexpr uint32_t kLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kNodes = RICHENGINE_TREE_VERIFY_NODES;
constexpr uint32_t kPositions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kChainRows = kNodes / 2;
constexpr uint32_t kLeafSlots = std::min(kPositions, kChainRows);
constexpr uint32_t kNone = 0xffffffffu;
// Padding keeps a regression's bad write inside the test allocation, where it
// fails the sentinel check instead of corrupting neighboring Metal storage.
constexpr uint32_t kGuardWords = 2 * kPositions + 8;

static_assert(kLanes == 4 || kLanes == 8,
              "tree leaf patch test expects lane width 4 or 8");
static_assert(kNodes == 8 || kNodes == 16,
              "tree leaf patch test expects verify geometry 8 or 16");

MetalBuffer allocate(MetalBackend &backend, uint64_t bytes, const char *label) {
  MetalBuffer buffer = backend.allocateBuffer(bytes, BufferStorage::Shared, label);
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

template <class T> T *contents(const MetalBuffer &buffer) {
  return static_cast<T *>(buffer.contents());
}

uint32_t sentinel(uint32_t index) { return 0x51500000u + index; }

struct Fixture {
  MetalBuffer treeTokens;
  MetalBuffer medusaTokens;
  MetalBuffer medusaFlag;
  MetalBuffer treeCounts;
  uint32_t flatWords;

  Fixture(MetalBackend &backend)
      : treeTokens(allocate(backend,
                            uint64_t{kLanes * kNodes + kGuardWords} * 4,
                            "tree leaf tokens")),
        medusaTokens(allocate(backend, uint64_t{kLanes} * kPositions * 4,
                              "tree leaf medusa")),
        medusaFlag(allocate(backend, 4, "tree leaf flag")),
        treeCounts(allocate(backend, uint64_t{kLanes} * 4,
                            "tree leaf counts")),
        flatWords(kLanes * kNodes) {
    reset();
    auto *medusa = contents<uint32_t>(medusaTokens);
    for (uint32_t lane = 0; lane < kLanes; ++lane)
      for (uint32_t slot = 0; slot < kPositions; ++slot) {
        const uint32_t index = lane * kPositions + slot;
        medusa[index] = 1000 + lane * 64 + slot;
      }
    // A NONE leaf keeps the draft's own alternate rather than overwriting it.
    medusa[1] = kNone;
  }

  void reset() {
    auto *tokens = contents<uint32_t>(treeTokens);
    for (uint32_t index = 0; index < flatWords + kGuardWords; ++index)
      tokens[index] = sentinel(index);
  }
};

void dispatchPatch(MetalBackend &backend, const Fixture &fixture,
                   uint32_t expected, uint32_t lanes = kLanes) {
  Sampling sampling(2048, 2048);
  CommandGraph graph;
  sampling.addTreeLeafPatch(graph, fixture.treeTokens, fixture.medusaTokens,
                            fixture.medusaFlag, fixture.treeCounts, expected,
                            lanes);
  static_cast<void>(backend.submitCommand(graph.dispatches()));
}

uint32_t medusaToken(const Fixture &fixture, uint32_t lane, uint32_t slot) {
  return contents<const uint32_t>(fixture.medusaTokens)[lane * kPositions + slot];
}

void checkPatched(const Fixture &fixture, const char *label) {
  const auto *tokens = contents<const uint32_t>(fixture.treeTokens);
  const auto *counts = contents<const uint32_t>(fixture.treeCounts);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const uint32_t liveLeaves =
        counts[lane] > kChainRows
            ? std::min(kLeafSlots, counts[lane] - kChainRows)
            : 0;
    for (uint32_t row = 0; row < kNodes; ++row) {
      const uint32_t flat = lane * kNodes + row;
      uint32_t expected = sentinel(flat);
      if (row >= kChainRows && row < kChainRows + kLeafSlots) {
        const uint32_t slot = row - kChainRows;
        const uint32_t token = medusaToken(fixture, lane, slot);
        if (slot < liveLeaves && token != kNone)
          expected = token;
      }
      require(tokens[flat] == expected,
              std::string(label) + " lane " + std::to_string(lane) +
                  " row " + std::to_string(row));
    }
  }
  for (uint32_t index = fixture.flatWords;
       index < fixture.flatWords + kGuardWords; ++index)
    require(tokens[index] == sentinel(index),
            std::string(label) + " guard word overwritten");
}

void testLayout(MetalBackend &backend) {
  Fixture fixture(backend);
  auto *counts = contents<uint32_t>(fixture.treeCounts);
  auto *flag = contents<uint32_t>(fixture.medusaFlag);
  std::fill_n(counts, kLanes, kNodes);
  *flag = 42;
  dispatchPatch(backend, fixture, 42);
  checkPatched(fixture, "tree leaf layout");
}

void testOvercountCannotEscapeLane(MetalBackend &backend) {
  Fixture fixture(backend);
  auto *counts = contents<uint32_t>(fixture.treeCounts);
  auto *flag = contents<uint32_t>(fixture.medusaFlag);
  // Counts are a liveness bound, not the capacity bound: this deliberately
  // impossible value reproduces the historical overwrite surface. Slots past
  // the comb's leaf half still have no row and must be dropped.
  std::fill_n(counts, kLanes, kNodes + kPositions);
  *flag = 43;
  dispatchPatch(backend, fixture, 43);
  checkPatched(fixture, "tree leaf overcount");
}

void testLiveCounts(MetalBackend &backend) {
  Fixture fixture(backend);
  auto *counts = contents<uint32_t>(fixture.treeCounts);
  auto *flag = contents<uint32_t>(fixture.medusaFlag);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const uint32_t live = lane % (kLeafSlots + 1);
    counts[lane] = kChainRows + live;
  }
  *flag = 44;
  dispatchPatch(backend, fixture, 44);
  checkPatched(fixture, "tree leaf live counts");
}

void testSerialMismatch(MetalBackend &backend) {
  Fixture fixture(backend);
  auto *counts = contents<uint32_t>(fixture.treeCounts);
  auto *flag = contents<uint32_t>(fixture.medusaFlag);
  std::fill_n(counts, kLanes, kNodes);
  *flag = 45;
  dispatchPatch(backend, fixture, 46);
  const auto *tokens = contents<const uint32_t>(fixture.treeTokens);
  for (uint32_t index = 0; index < fixture.flatWords + kGuardWords; ++index)
    require(tokens[index] == sentinel(index), "stale leaf serial wrote a token");
}

} // namespace

int main(int argc, char **argv) {
  std::string stage = "setup";
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: tree-leaf-patch METALLIB");
    MetalBackend backend(argv[1]);
    stage = "layout";
    testLayout(backend);
    stage = "overcount";
    testOvercountCannotEscapeLane(backend);
    stage = "live counts";
    testLiveCounts(backend);
    stage = "serial mismatch";
    testSerialMismatch(backend);
    std::cout << "tree_leaf_patch_metal_test(lanes=" << kLanes
              << ", nodes=" << kNodes << "): PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "tree_leaf_patch_metal_test(lanes=" << kLanes
              << ", nodes=" << kNodes << "): FAIL (" << stage
              << "): " << error.what() << '\n';
    return 1;
  }
}
