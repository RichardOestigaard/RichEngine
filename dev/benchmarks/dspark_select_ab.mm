// ABBA microbenchmark of the fused DSpark Markov tree walk at one simdgroup
// (legacy) against the wide dispatch whose helper simdgroups prefetch the
// positions' candidate rows (dspark_markov_prefetch). The walk's inputs are
// synthesized directly — the sharded top-16 does not run — and rotate
// through independent candidate sets so every iteration gathers rows the
// cache does not already hold, the production access shape.
//
//   dspark-select-ab METALLIB [--lanes N] [--sets R] [--iters K] [--samples S]
//
// Outputs are compared bitwise between the two arms before timing.

#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/DraftSelector.hpp"
#include "ops/KernelNames.hpp"
#include "tuning/LinearNumerics.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using richengine::metal::BufferStorage;
using richengine::metal::CommandGraph;
using richengine::metal::ComputeDispatch;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using namespace richengine::ops;

constexpr uint32_t kRows = RICHENGINE_DRAFT_QUERY_ROWS;
constexpr uint32_t kPositions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kPool = RICHENGINE_DSPARK_POOL;
constexpr uint32_t kRank = RICHENGINE_DRAFT_SELECTOR_RANK;
constexpr uint32_t kNodes = RICHENGINE_TREE_VERIFY_NODES;

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  float unit() {
    return static_cast<float>(next() & 0xFFFFFF) / 8388608.0F - 1.0F;
  }
  uint32_t next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(state_ >> 33);
  }

private:
  uint64_t state_;
};

MetalBuffer allocate(MetalBackend &backend, uint64_t bytes) {
  MetalBuffer buffer =
      backend.allocateBuffer(bytes, BufferStorage::Shared, "dspark select ab");
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

uint32_t parseCount(const char *text, const char *label) {
  char *end = nullptr;
  const unsigned long value = std::strtoul(text, &end, 10);
  if (end == text || *end || !value)
    throw std::invalid_argument(std::string(label) + " must be positive");
  return static_cast<uint32_t>(value);
}

} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2) {
      std::cerr << "usage: dspark-select-ab METALLIB [--lanes N] [--sets R] "
                   "[--iters K] [--samples S]\n";
      return 2;
    }
    uint32_t lanes = 4;
    uint32_t sets = 8;
    uint32_t iters = 12;
    uint32_t samples = 9;
    for (int index = 2; index < argc; index += 2) {
      if (index + 1 >= argc)
        throw std::invalid_argument("an option is missing its value");
      const std::string_view option(argv[index]);
      if (option == "--lanes")
        lanes = parseCount(argv[index + 1], "--lanes");
      else if (option == "--sets")
        sets = parseCount(argv[index + 1], "--sets");
      else if (option == "--iters")
        iters = parseCount(argv[index + 1], "--iters");
      else if (option == "--samples")
        samples = parseCount(argv[index + 1], "--samples");
      else
        throw std::invalid_argument("unknown option");
    }
    if (lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH)
      throw std::invalid_argument("--lanes exceeds the batch width");

    const uint32_t vocabulary = 131072;
    Random random(0x5eed1234ULL);
    MetalBackend backend(argv[1]);

    // The production-sized bf16 Markov tables: 64 MB each at the Lightning
    // vocabulary, so the gather rows are DRAM- rather than cache-resident.
    MetalBuffer w1 = allocate(backend, uint64_t{vocabulary} * kRank * 2);
    MetalBuffer w2 = allocate(backend, uint64_t{vocabulary} * kRank * 2);
    for (uint64_t index = 0; index < uint64_t{vocabulary} * kRank; ++index) {
      static_cast<uint16_t *>(w1.contents())[index] =
          tuning::floatToBf16(random.unit() * 0.02F);
      static_cast<uint16_t *>(w2.contents())[index] =
          tuning::floatToBf16(random.unit() * 0.02F);
    }

    const uint32_t positions = lanes * kPositions;
    const auto workspace = DraftSelector::workspace(positions);
    // Rotation sets of candidate pools: every set's rows differ, so no
    // iteration's gather rides the previous one's cache lines.
    std::vector<MetalBuffer> idSets, valueSets;
    for (uint32_t set = 0; set < sets; ++set) {
      MetalBuffer ids = allocate(backend, workspace.partialIdsBytes);
      MetalBuffer values = allocate(backend, workspace.partialValuesBytes);
      auto *idRows = static_cast<uint32_t *>(ids.contents());
      auto *valueRows = static_cast<float *>(values.contents());
      for (uint32_t index = 0; index < positions * kPool; ++index) {
        idRows[index] = random.next() % vocabulary;
        valueRows[index] = 4.0F * random.unit();
      }
      idSets.push_back(ids);
      valueSets.push_back(values);
    }
    MetalBuffer logits = allocate(backend, 4);
    MetalBuffer probabilities =
        allocate(backend, workspace.proposalProbabilitiesBytes);
    MetalBuffer tokens = allocate(backend, uint64_t{positions} * sizeof(uint32_t));
    MetalBuffer treeTokens =
        allocate(backend, uint64_t{lanes} * kNodes * sizeof(uint32_t));
    MetalBuffer treeNodes =
        allocate(backend, uint64_t{lanes} * kNodes * sizeof(uint32_t));
    MetalBuffer treeCounts = allocate(backend, uint64_t{lanes} * sizeof(uint32_t));
    MetalBuffer draftInput =
        allocate(backend, uint64_t{lanes} * kRows * sizeof(uint32_t));
    MetalBuffer uniforms = allocate(
        backend, uint64_t{lanes} * RICHENGINE_SAMPLING_UNIFORMS * sizeof(float));
    for (uint32_t lane = 0; lane < lanes; ++lane)
      static_cast<uint32_t *>(draftInput.contents())[lane * kRows] =
          random.next() % vocabulary;

    SelectorBatchParams params{};
    params.lanes = lanes;
    params.query_rows = kRows;
    params.vocabulary = vocabulary;
    params.rank = kRank;
    params.tree_mask = (1u << lanes) - 1;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      params.anchor[lane] =
          static_cast<const uint32_t *>(draftInput.contents())[lane * kRows];
      params.temperature[lane] = 1.0F;
    }

    // The walk dispatch template: bindings follow addDSparkTree's order.
    ComputeDispatch walk;
    walk.pipelineName = std::string(kDraftSelectDsparkMarkovTree);
    uint32_t bindIndex = 0;
    const auto bind = [&](MetalBuffer &buffer) {
      richengine::metal::BufferBinding binding;
      binding.index = bindIndex++;
      binding.buffer = buffer;
      walk.buffers.push_back(binding);
    };
    // partial ids/values rotate per iteration; they are rebound then.
    bind(idSets[0]);
    bind(valueSets[0]);
    bind(uniforms);
    bind(probabilities);
    bind(tokens);
    bind(treeTokens);
    bind(treeNodes);
    bind(treeCounts);
    bind(draftInput);
    bind(w1);
    bind(w2);
    richengine::metal::BytesBinding bytes;
    bytes.index = bindIndex;
    bytes.data = &params;
    bytes.sizeBytes = sizeof(params);
    walk.bytes.push_back(bytes);
    walk.threadgroups = {lanes, 1, 1};

    const auto runIteration = [&](ComputeDispatch &dispatch, uint32_t set) {
      dispatch.buffers[0].buffer = idSets[set];
      dispatch.buffers[1].buffer = valueSets[set];
      return backend.submit(dispatch).gpuSeconds;
    };

    ComputeDispatch narrow = walk, wide = walk;
    narrow.threadsPerThreadgroup = {32, 1, 1};
    wide.threadsPerThreadgroup = {256, 1, 1};

    // Bitwise equality of the two arms on one input set, before any timing.
    const auto snapshot = [&]() {
      std::vector<uint8_t> bytesOut;
      const auto append = [&](MetalBuffer &buffer, uint64_t count) {
        const auto *first = static_cast<const uint8_t *>(buffer.contents());
        bytesOut.insert(bytesOut.end(), first, first + count);
      };
      append(tokens, uint64_t{positions} * sizeof(uint32_t));
      append(treeTokens, uint64_t{lanes} * kNodes * sizeof(uint32_t));
      append(treeNodes, uint64_t{lanes} * kNodes * sizeof(uint32_t));
      append(treeCounts, uint64_t{lanes} * sizeof(uint32_t));
      append(probabilities, workspace.proposalProbabilitiesBytes);
      return bytesOut;
    };
    static_cast<void>(runIteration(narrow, 0));
    const std::vector<uint8_t> narrowOut = snapshot();
    static_cast<void>(runIteration(wide, 0));
    const std::vector<uint8_t> wideOut = snapshot();
    if (narrowOut != wideOut) {
      std::cerr << "FAIL: the wide dispatch's outputs differ from the legacy walk\n";
      return 1;
    }

    // Warmup, then alternating samples of `iters` serialized submissions
    // each, rotating candidate sets.
    uint32_t rotation = 0;
    const auto sample = [&](ComputeDispatch &dispatch) {
      double seconds = 0.0;
      for (uint32_t iter = 0; iter < iters; ++iter)
        seconds += runIteration(dispatch, rotation++ % sets);
      return seconds / iters;
    };
    for (uint32_t warm = 0; warm < 6; ++warm) {
      static_cast<void>(sample(narrow));
      static_cast<void>(sample(wide));
    }
    std::vector<double> narrowMs, wideMs;
    for (uint32_t round = 0; round < samples; ++round) {
      narrowMs.push_back(sample(narrow) * 1e3);
      wideMs.push_back(sample(wide) * 1e3);
    }
    const auto median = [](std::vector<double> values) {
      std::sort(values.begin(), values.end());
      return values[values.size() / 2];
    };
    std::printf("lanes %u, %u rotating candidate sets, median ms per walk\n",
                lanes, sets);
    std::printf("  legacy 32-thread:  %.3f  (min %.3f, max %.3f)\n",
                median(narrowMs), *std::min_element(narrowMs.begin(), narrowMs.end()),
                *std::max_element(narrowMs.begin(), narrowMs.end()));
    std::printf("  prefetch 256-thread: %.3f  (min %.3f, max %.3f)\n",
                median(wideMs), *std::min_element(wideMs.begin(), wideMs.end()),
                *std::max_element(wideMs.begin(), wideMs.end()));
    std::printf("  ratio legacy/prefetch: %.2fx\n", median(narrowMs) / median(wideMs));
    return 0;
  }
}
