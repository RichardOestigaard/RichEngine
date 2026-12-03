// DFlash draft selector against a direct CPU reference: the sharded top-16
// scan and its reduce must return exactly the sixteen largest logits of every
// proposal row in (value desc, id asc) order, and the codebook walk must pick
// the same tokens as a double-precision evaluation of the same scores. The
// vocabularies cover the production size, an odd size that misaligns the
// 16-byte vectors and leaves shards with only a few tokens, and one wider
// than a single register chunk per thread. The logits are fp32, and their
// order is decided below the bf16 spacing.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Sampling.h"
#include "ops/DraftSelector.hpp"
#include "tuning/LinearNumerics.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using richengine::metal::BufferStorage;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using namespace richengine::ops;

constexpr uint32_t kRows = RICHENGINE_DRAFT_QUERY_ROWS;
constexpr uint32_t kPositions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
constexpr uint32_t kCandidates = RICHENGINE_DRAFT_CANDIDATES;
constexpr uint32_t kShards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
constexpr uint32_t kRank = RICHENGINE_DRAFT_SELECTOR_RANK;
constexpr uint32_t kLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;

using richengine::test::require;

template <class Function> void rejects(Function function) {
  try {
    function();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid draft selector request was accepted");
}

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
      backend.allocateBuffer(bytes, BufferStorage::Shared, "draft selector");
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

MetalBuffer randomBfloat(MetalBackend &backend, uint64_t count, Random &random,
                         float scale) {
  MetalBuffer buffer = allocate(backend, count * sizeof(uint16_t));
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t index = 0; index < count; ++index)
    values[index] = tuning::floatToBf16(random.unit() * scale);
  return buffer;
}

// Row patterns: peaked logits with a few spikes (the production shape),
// uniform noise, heavy ties from a seven-value alphabet with -inf runs, and
// a row with ten finite tokens so -inf tokens fill the tail by id.
enum class Pattern : uint8_t { Peaked, Uniform, Ties, Sparse };

void fillRow(float *row, uint32_t vocabulary, Pattern pattern,
             Random &random) {
  for (uint32_t token = 0; token < vocabulary; ++token) {
    float value = 0.0F;
    switch (pattern) {
    case Pattern::Peaked:
      value = -8.0F + 3.0F * random.unit() * random.unit();
      break;
    case Pattern::Uniform:
      value = 4.0F * random.unit();
      break;
    case Pattern::Ties:
      value = random.next() % 11 == 0
                  ? -INFINITY
                  : static_cast<float>(int(random.next() % 7)) - 3.0F;
      break;
    case Pattern::Sparse:
      value = -INFINITY;
      break;
    }
    row[token] = value;
  }
  if (pattern == Pattern::Peaked) {
    for (uint32_t spike = 0; spike < 40; ++spike)
      row[random.next() % vocabulary] = 4.0F + 6.0F * random.unit();
  }
  if (pattern == Pattern::Sparse) {
    for (uint32_t finite = 0; finite < 10; ++finite)
      row[random.next() % vocabulary] = random.unit();
  }
}

// The row's sixteen largest tokens: value descending, id ascending on ties.
std::vector<uint32_t> referenceTop16(const float *row, uint32_t vocabulary) {
  std::vector<uint32_t> order(vocabulary);
  std::iota(order.begin(), order.end(), 0U);
  const auto beats = [&](uint32_t a, uint32_t b) {
    return row[a] > row[b] || (row[a] == row[b] && a < b);
  };
  const size_t keep = std::min<size_t>(kCandidates, vocabulary);
  std::partial_sort(order.begin(), order.begin() + keep, order.end(), beats);
  order.resize(keep);
  return order;
}

struct Case final {
  uint32_t vocabulary;
  uint32_t lanes;
  bool sampling;
  // The logits row stride when a padded head packs rows past the vocabulary.
  uint32_t stride = 0;
};

void runCase(MetalBackend &backend, const Case &c) {
  Random random(0x5e1ec7 + uint64_t{c.vocabulary} * 8 + c.lanes * 2 + c.sampling);
  const uint32_t rows = c.lanes * kRows;
  const uint32_t positions = c.lanes * kPositions;
  const auto workspace = DraftSelector::workspace(positions);
  const uint32_t stride = c.stride ? c.stride : c.vocabulary;
  const DraftSelector selector(c.vocabulary, c.stride);

  MetalBuffer logits = allocate(backend, uint64_t{rows} * stride * sizeof(float));
  auto *logitRows = static_cast<float *>(logits.contents());
  const std::array patterns{Pattern::Peaked, Pattern::Uniform, Pattern::Ties,
                            Pattern::Sparse};
  for (uint32_t row = 0; row < rows; ++row) {
    fillRow(logitRows + uint64_t{row} * stride, c.vocabulary,
            patterns[(row / kRows + row % kRows) % patterns.size()], random);
    // Pads carry bait logits: a reader at the unpadded stride or one that
    // admits them picks a token past the vocabulary.
    std::fill_n(logitRows + uint64_t{row} * stride + c.vocabulary,
                stride - c.vocabulary, 1e30F);
  }
  const MetalBuffer selectorHidden =
      randomBfloat(backend, uint64_t{rows} * kRank, random, 0.1F);
  const DraftCodebooks codebooks{
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F),
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F)};
  const MetalBuffer draftInput =
      allocate(backend, uint64_t{c.lanes} * kRows * sizeof(uint32_t));
  DraftSelectorBuffers buffers{
      logits,
      allocate(backend, workspace.partialIdsBytes),
      allocate(backend, workspace.partialValuesBytes),
      allocate(backend, workspace.candidatesBytes),
      allocate(backend, workspace.unaryBytes),
      selectorHidden,
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_SAMPLING_UNIFORMS * sizeof(float)),
      allocate(backend, uint64_t{positions} * sizeof(uint32_t)),
      allocate(backend, workspace.proposalProbabilitiesBytes),
      allocate(backend, uint64_t{c.lanes} * kPositions * sizeof(float)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend, uint64_t{c.lanes} * sizeof(uint32_t)),
      draftInput};
  auto *uniforms = static_cast<float *>(buffers.uniforms.contents());
  for (uint32_t index = 0; index < c.lanes * RICHENGINE_SAMPLING_UNIFORMS; ++index)
    uniforms[index] = (random.unit() + 1.0F) * 0.5F;
  std::vector<uint32_t> anchors(c.lanes);
  std::vector<SamplingPolicy> policies(c.lanes);
  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    anchors[lane] = random.next() % c.vocabulary;
    policies[lane] = SamplingPolicy{16, c.sampling ? 0.8F : 0.0F, 1.0F, false};
    static_cast<uint32_t *>(draftInput.contents())[lane * kRows] = anchors[lane];
  }

  CommandGraph graph;
  const uint32_t treeMask = c.sampling ? 0 : ((1U << c.lanes) - 1);
  selector.addTree(graph, buffers, codebooks, anchors, policies, treeMask);
  require(graph.dispatches().size() == 2,
          "draft selector dispatch count changed");
  static_cast<void>(backend.submitCommand(graph.dispatches()));

  const auto *candidates =
      static_cast<const uint32_t *>(buffers.candidates.contents());
  const auto *unary = static_cast<const float *>(buffers.unary.contents());
  const auto *tokens =
      static_cast<const uint32_t *>(buffers.proposedTokens.contents());
  const auto *probabilities =
      static_cast<const float *>(buffers.proposalProbabilities.contents());
  const auto *hidden =
      static_cast<const uint16_t *>(selectorHidden.contents());
  const auto *predecessors =
      static_cast<const uint16_t *>(codebooks.predecessor.contents());
  const auto *successors =
      static_cast<const uint16_t *>(codebooks.successor.contents());
  const auto *treeTokens =
      static_cast<const uint32_t *>(buffers.treeTokens.contents());
  const auto *treeNodes =
      static_cast<const uint32_t *>(buffers.treeNodes.contents());
  const auto *treeCounts =
      static_cast<const uint32_t *>(buffers.treeCounts.contents());

  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    // The comb a greedy tree lane gets: one runner-up leaf per position.
    std::vector<uint32_t> expectedLeaves;
    std::vector<uint32_t> expectedLeafParents;
    uint32_t predecessor = anchors[lane];
    for (uint32_t position = 0; position < kPositions; ++position) {
      const uint32_t global = lane * kPositions + position;
      const float *row =
          logitRows + (uint64_t{lane} * kRows + position + 1) * stride;
      const auto expected = referenceTop16(row, c.vocabulary);
      for (uint32_t rank = 0; rank < kCandidates; ++rank) {
        const uint32_t id = candidates[global * kCandidates + rank];
        const float value = unary[global * kCandidates + rank];
        if (rank < expected.size()) {
          require(id == expected[rank] && value == row[expected[rank]],
                  "draft top-16 candidates differ from the exact sorted order");
        } else {
          require(id == 0xFFFFFFFFU && value == -INFINITY,
                  "draft top-16 padding lost the empty sentinel");
        }
      }

      // Scores as the kernel defines them, in double.
      std::array<double, kCandidates> scores{};
      for (uint32_t rank = 0; rank < kCandidates; ++rank) {
        const uint32_t candidate =
            std::min(candidates[global * kCandidates + rank], c.vocabulary - 1);
        double edge = 0.0;
        for (uint32_t dim = 0; dim < kRank; ++dim) {
          edge += double(tuning::bf16ToFloat(predecessors[uint64_t{predecessor} * kRank + dim])) *
                  tuning::bf16ToFloat(hidden[(uint64_t{lane} * kRows + position + 1) * kRank + dim]) *
                  tuning::bf16ToFloat(successors[uint64_t{candidate} * kRank + dim]);
        }
        scores[rank] = double(unary[global * kCandidates + rank]) + edge;
      }
      const uint32_t token = tokens[global];
      uint32_t selected = kCandidates;
      for (uint32_t rank = 0; rank < kCandidates; ++rank)
        if (candidates[global * kCandidates + rank] == token)
          selected = selected == kCandidates ? rank : selected;
      require(selected < kCandidates,
              "draft selector proposed a token outside its candidates");
      if (c.sampling) {
        const double maximum = *std::max_element(scores.begin(), scores.end());
        double sum = 0.0;
        std::array<double, kCandidates> reference{};
        for (uint32_t rank = 0; rank < kCandidates; ++rank) {
          reference[rank] = std::exp((scores[rank] - maximum) / 0.8);
          sum += reference[rank];
        }
        const float uniform = uniforms[lane * RICHENGINE_SAMPLING_UNIFORMS +
                                       RICHENGINE_UNIFORM_PROPOSALS + position];
        std::array<double, kCandidates> cumulative{};
        uint32_t expectedSelection = kCandidates - 1;
        for (uint32_t rank = 0; rank < kCandidates; ++rank) {
          const float probability = probabilities[global * kCandidates + rank];
          require(std::fabs(probability - reference[rank] / sum) < 1e-4,
                  "draft selector probabilities diverged from the softmax");
          cumulative[rank] = (rank ? cumulative[rank - 1] : 0.0) + reference[rank] / sum;
          if (expectedSelection == kCandidates - 1 && cumulative[rank] > uniform)
            expectedSelection = rank;
        }
        // A draw within fp32 rounding of the crossed boundary may go either way.
        const double boundary =
            std::fabs(cumulative[std::min(selected, expectedSelection)] - uniform);
        require(selected == expectedSelection || boundary < 1e-5,
                "draft selector drew a different candidate than the reference");
      } else {
        uint32_t expectedSelection = 0;
        uint32_t expectedRunner = kCandidates;
        for (uint32_t rank = 1; rank < kCandidates; ++rank)
          if (scores[rank] > scores[expectedSelection])
            expectedSelection = rank;
        for (uint32_t rank = 0; rank < kCandidates; ++rank)
          if (rank != expectedSelection &&
              (expectedRunner == kCandidates ||
               scores[rank] > scores[expectedRunner]))
            expectedRunner = rank;
        // fp32 accumulation over 256 products of magnitude 1e-3 stays far
        // below this margin; only an exact tie could legitimately differ.
        require(selected == expectedSelection ||
                    std::fabs(scores[selected] - scores[expectedSelection]) < 1e-5,
                "draft selector picked a different greedy candidate");
        if (expectedRunner < kCandidates &&
            candidates[global * kCandidates + expectedRunner] != token &&
            RICHENGINE_TREE_VERIFY_NODES / 2 + position <
                RICHENGINE_TREE_VERIFY_NODES) {
          expectedLeaves.push_back(
              candidates[global * kCandidates + expectedRunner]);
          expectedLeafParents.push_back(position);
        }
      }
      predecessor = token;
    }

    const uint32_t laneBase = lane * RICHENGINE_TREE_VERIFY_NODES;
    const bool treeLane = !c.sampling && (treeMask & (1U << lane));
    require(treeTokens[laneBase] == anchors[lane] &&
                RICHENGINE_TREE_NODE_PARENT(treeNodes[laneBase]) ==
                    RICHENGINE_TREE_NODE_NONE &&
                RICHENGINE_TREE_NODE_DEPTH(treeNodes[laneBase]) == 0,
            "verify tree anchor node is malformed");
    for (uint32_t position = 0; position < kPositions; ++position) {
      const uint32_t row = laneBase + position + 1;
      // A tree lane's comb holds the chain in the node block's front half
      // only; a chain lane's block is the whole chain.
      if (treeLane && position + 1 >= RICHENGINE_TREE_VERIFY_NODES / 2)
        continue;
      require(treeTokens[row] == tokens[lane * kPositions + position] &&
                  RICHENGINE_TREE_NODE_PARENT(treeNodes[row]) == position &&
                  RICHENGINE_TREE_NODE_DEPTH(treeNodes[row]) == position + 1 &&
                  RICHENGINE_TREE_NODE_POSITION(treeNodes[row]) == position,
              "verify tree chain node is malformed");
    }
    const uint32_t expectedCount =
        std::min<uint32_t>(kPositions + 1, RICHENGINE_TREE_VERIFY_NODES);
    require(treeCounts[lane] == expectedCount,
            "verify tree node count is wrong");
    for (uint32_t leaf = 0; leaf < expectedLeaves.size(); ++leaf) {
      const uint32_t row = laneBase + RICHENGINE_TREE_VERIFY_NODES / 2 +
                           expectedLeafParents[leaf];
      require(treeTokens[row] == expectedLeaves[leaf] &&
                  RICHENGINE_TREE_NODE_PARENT(treeNodes[row]) ==
                      expectedLeafParents[leaf] &&
                  RICHENGINE_TREE_NODE_DEPTH(treeNodes[row]) ==
                      expectedLeafParents[leaf] + 1 &&
                  RICHENGINE_TREE_NODE_POSITION(treeNodes[row]) ==
                      expectedLeafParents[leaf],
              "verify tree leaf node is malformed");
    }
  }
}

// The row's sixteen largest tokens inside [begin, end): value descending,
// id ascending on ties; one DSpark pool shard covers such a range.
std::vector<uint32_t> referenceRangeTop16(const float *row, uint32_t begin,
                                        uint32_t end) {
  std::vector<uint32_t> order(end - begin);
  std::iota(order.begin(), order.end(), begin);
  const auto beats = [&](uint32_t a, uint32_t b) {
    return row[a] > row[b] || (row[a] == row[b] && a < b);
  };
  const size_t keep = std::min<size_t>(kCandidates, order.size());
  std::partial_sort(order.begin(), order.begin() + keep, order.end(), beats);
  order.resize(keep);
  return order;
}

// The DSpark selector against a direct reference: position p reads logits
// row p (the anchor row already predicts), the pool is every shard's own
// top-16 rather than a merged list, and the Markov bias W2[candidate] .
// W1[predecessor] scores the whole pool. Sampled cases mix sampled and
// greedy lanes per batch so a tree dispatch exercises both masks at once.
void runDSparkCase(MetalBackend &backend, const Case &c, bool tree) {
  Random random(0xd5a9ec + uint64_t{c.vocabulary} * 8 + c.lanes * 2 +
                c.sampling + tree);
  constexpr uint32_t kPool = RICHENGINE_DSPARK_POOL;
  const uint32_t rows = c.lanes * kRows;
  const uint32_t positions = c.lanes * kPositions;
  const auto workspace = DraftSelector::workspace(positions);
  const uint32_t stride = c.stride ? c.stride : c.vocabulary;
  const DraftSelector selector(c.vocabulary, c.stride);

  MetalBuffer logits =
      allocate(backend, uint64_t{rows} * stride * sizeof(float));
  auto *logitRows = static_cast<float *>(logits.contents());
  const std::array patterns{Pattern::Peaked, Pattern::Uniform, Pattern::Ties,
                            Pattern::Sparse};
  for (uint32_t row = 0; row < rows; ++row) {
    fillRow(logitRows + uint64_t{row} * stride, c.vocabulary,
            patterns[(row / kRows + row % kRows) % patterns.size()], random);
    // Pads carry bait logits: a reader at the unpadded stride or one that
    // admits them picks a token past the vocabulary.
    std::fill_n(logitRows + uint64_t{row} * stride + c.vocabulary,
                stride - c.vocabulary, 1e30F);
  }
  const DraftMarkovHead markov{
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F),
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F)};
  const MetalBuffer draftInput =
      allocate(backend, uint64_t{c.lanes} * kRows * sizeof(uint32_t));
  DraftSelectorBuffers buffers{
      logits,
      allocate(backend, workspace.partialIdsBytes),
      allocate(backend, workspace.partialValuesBytes),
      allocate(backend, workspace.candidatesBytes),
      allocate(backend, workspace.unaryBytes),
      allocate(backend, uint64_t{rows} * kRank * sizeof(uint16_t)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_SAMPLING_UNIFORMS * sizeof(float)),
      allocate(backend, uint64_t{positions} * sizeof(uint32_t)),
      allocate(backend, workspace.proposalProbabilitiesBytes),
      allocate(backend, uint64_t{c.lanes} * kPositions * sizeof(float)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend, uint64_t{c.lanes} * sizeof(uint32_t)),
      draftInput};
  auto *uniforms = static_cast<float *>(buffers.uniforms.contents());
  for (uint32_t index = 0; index < c.lanes * RICHENGINE_SAMPLING_UNIFORMS; ++index)
    uniforms[index] = (random.unit() + 1.0F) * 0.5F;
  std::vector<uint32_t> anchors(c.lanes);
  std::vector<SamplingPolicy> policies(c.lanes);
  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    anchors[lane] = random.next() % c.vocabulary;
    const bool laneSamples = c.sampling && (lane & 1);
    policies[lane] = SamplingPolicy{16, laneSamples ? 0.8F : 0.0F, 1.0F, false};
    static_cast<uint32_t *>(draftInput.contents())[lane * kRows] = anchors[lane];
  }

  CommandGraph graph;
  const uint32_t treeMask = (1U << c.lanes) - 1;
  if (tree)
    selector.addDSparkTree(graph, buffers, markov, anchors, policies, treeMask);
  else
    selector.addDSpark(graph, buffers, markov, anchors, policies);
  require(graph.dispatches().size() == 2,
          "dspark selector dispatch count changed");
  static_cast<void>(backend.submitCommand(graph.dispatches()));

  const auto *poolIds =
      static_cast<const uint32_t *>(buffers.partialIds.contents());
  const auto *poolValues =
      static_cast<const float *>(buffers.partialValues.contents());
  const auto *tokens =
      static_cast<const uint32_t *>(buffers.proposedTokens.contents());
  const auto *probabilities =
      static_cast<const float *>(buffers.proposalProbabilities.contents());
  const auto *treeTokens =
      static_cast<const uint32_t *>(buffers.treeTokens.contents());
  const auto *treeNodes =
      static_cast<const uint32_t *>(buffers.treeNodes.contents());
  const auto *treeCounts =
      static_cast<const uint32_t *>(buffers.treeCounts.contents());
  const auto *w1 = static_cast<const uint16_t *>(markov.embedding.contents());
  const auto *w2 =
      static_cast<const uint16_t *>(markov.projection.contents());
  const uint32_t shardTokens = (c.vocabulary + kShards - 1) / kShards;

  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    const bool laneSamples = c.sampling && (lane & 1);
    const bool treeLane = tree && !laneSamples;
    std::vector<uint32_t> expectedLeaves;
    uint32_t predecessor = anchors[lane];
    for (uint32_t position = 0; position < kPositions; ++position) {
      const uint32_t global = lane * kPositions + position;
      const float *row =
          logitRows + (uint64_t{lane} * kRows + position) * stride;
      std::array<double, kPool> scores{};
      for (uint32_t shard = 0; shard < kShards; ++shard) {
        const uint32_t begin = std::min(shard * shardTokens, c.vocabulary);
        const uint32_t end = std::min(begin + shardTokens, c.vocabulary);
        const auto expected = referenceRangeTop16(row, begin, end);
        for (uint32_t rank = 0; rank < kCandidates; ++rank) {
          const uint32_t slot = shard * kCandidates + rank;
          const uint32_t id = poolIds[global * kPool + slot];
          const float value = poolValues[global * kPool + slot];
          if (rank < expected.size()) {
            require(id == expected[rank] && value == row[expected[rank]],
                    "dspark pool shard lost its exact sorted order");
          } else {
            require(id == 0xFFFFFFFFU && value == -INFINITY,
                    "dspark pool padding lost the empty sentinel");
          }
          const uint32_t candidate = std::min(id, c.vocabulary - 1);
          const uint32_t safePredecessor =
              std::min(predecessor, c.vocabulary - 1);
          double bias = 0.0;
          for (uint32_t dim = 0; dim < kRank; ++dim)
            bias += double(tuning::bf16ToFloat(
                        w2[uint64_t{candidate} * kRank + dim])) *
                    tuning::bf16ToFloat(
                        w1[uint64_t{safePredecessor} * kRank + dim]);
          scores[slot] = double(value) + bias;
        }
      }

      const uint32_t token = tokens[global];
      uint32_t selected = kPool;
      for (uint32_t slot = 0; slot < kPool; ++slot)
        if (poolIds[global * kPool + slot] == token)
          selected = selected == kPool ? slot : selected;
      require(selected < kPool,
              "dspark selector proposed a token outside its pool");
      if (laneSamples) {
        double maximum = -INFINITY;
        for (uint32_t slot = 0; slot < kPool; ++slot)
          maximum = std::max(maximum, scores[slot] / 0.8);
        double sum = 0.0;
        std::array<double, kPool> weights{};
        for (uint32_t slot = 0; slot < kPool; ++slot) {
          weights[slot] = std::exp(scores[slot] / 0.8 - maximum);
          sum += weights[slot];
        }
        const float uniform = uniforms[lane * RICHENGINE_SAMPLING_UNIFORMS +
                                       RICHENGINE_UNIFORM_PROPOSALS + position];
        for (uint32_t slot = 0; slot < kPool; ++slot)
          require(std::fabs(probabilities[global * kPool + slot] -
                            weights[slot] / sum) < 1e-4,
                  "dspark selector probabilities diverged from the softmax");
        // The kernel draws in lane-major order: lane l owns slots l+32k.
        std::array<double, kPool> cumulative{};
        std::array<uint32_t, kPool> drawOrder{};
        uint32_t expectedSelection = kPool - 1;
        double run = 0.0;
        for (uint32_t orderLane = 0; orderLane < 32; ++orderLane) {
          for (uint32_t k = 0; k < kPool / 32; ++k) {
            const uint32_t slot = orderLane + 32 * k;
            run += weights[slot] / sum;
            cumulative[slot] = run;
            drawOrder[slot] = orderLane * (kPool / 32) + k;
            if (expectedSelection == kPool - 1 && run > uniform)
              expectedSelection = slot;
          }
        }
        const uint32_t earlier =
            drawOrder[selected] < drawOrder[expectedSelection] ? selected
                                                             : expectedSelection;
        const double boundary = std::fabs(cumulative[earlier] - uniform);
        require(selected == expectedSelection || boundary < 1e-5,
                "dspark selector drew a different candidate than the reference");
      } else {
        uint32_t expectedSelection = 0;
        for (uint32_t slot = 1; slot < kPool; ++slot)
          if (scores[slot] > scores[expectedSelection])
            expectedSelection = slot;
        require(selected == expectedSelection ||
                    std::fabs(scores[selected] - scores[expectedSelection]) <
                        1e-5,
                "dspark selector picked a different greedy candidate");
        if (treeLane) {
          uint32_t expectedRunner = kPool;
          for (uint32_t slot = 0; slot < kPool; ++slot)
            if (slot != selected &&
                (expectedRunner == kPool ||
                 scores[slot] > scores[expectedRunner]))
              expectedRunner = slot;
          const uint32_t runnerToken =
              expectedRunner < kPool ? poolIds[global * kPool + expectedRunner]
                                     : 0xFFFFFFFFU;
          expectedLeaves.push_back(runnerToken < c.vocabulary ? runnerToken
                                                              : 0xFFFFFFFFU);
        }
      }
      predecessor = token;
    }

    if (tree) {
      const uint32_t laneBase = lane * RICHENGINE_TREE_VERIFY_NODES;
      require(treeTokens[laneBase] == anchors[lane] &&
                  RICHENGINE_TREE_NODE_PARENT(treeNodes[laneBase]) ==
                      RICHENGINE_TREE_NODE_NONE &&
                  RICHENGINE_TREE_NODE_DEPTH(treeNodes[laneBase]) == 0,
              "dspark tree anchor node is malformed");
      for (uint32_t position = 0; position < kPositions; ++position) {
        const uint32_t row = laneBase + position + 1;
        // A tree lane's comb holds the chain in the node block's front half
        // only; a chain lane's block is the whole chain.
        if (!(treeLane && position + 1 >= RICHENGINE_TREE_VERIFY_NODES / 2))
          require(treeTokens[row] ==
                          tokens[lane * kPositions + position] &&
                      RICHENGINE_TREE_NODE_PARENT(treeNodes[row]) ==
                          position &&
                      RICHENGINE_TREE_NODE_DEPTH(treeNodes[row]) ==
                          position + 1 &&
                      RICHENGINE_TREE_NODE_POSITION(treeNodes[row]) ==
                          position,
                  "dspark tree chain node is malformed");
        const uint32_t leafRow =
            laneBase + RICHENGINE_TREE_VERIFY_NODES / 2 + position;
        // The comb's back half holds one leaf slot per leading position; a
        // chain lane's block carries chain rows there instead.
        if (!treeLane ||
            RICHENGINE_TREE_VERIFY_NODES / 2 + position >=
                RICHENGINE_TREE_VERIFY_NODES)
          continue;
        if (treeLane && expectedLeaves[position] != 0xFFFFFFFFU) {
          require(treeTokens[leafRow] == expectedLeaves[position] &&
                      RICHENGINE_TREE_NODE_PARENT(treeNodes[leafRow]) ==
                          position &&
                      RICHENGINE_TREE_NODE_DEPTH(treeNodes[leafRow]) ==
                          position + 1 &&
                      RICHENGINE_TREE_NODE_POSITION(treeNodes[leafRow]) ==
                          position,
                  "dspark tree leaf node is malformed");
        } else {
          require(RICHENGINE_TREE_NODE_PARENT(treeNodes[leafRow]) ==
                          RICHENGINE_TREE_NODE_NONE &&
                      RICHENGINE_TREE_NODE_DEPTH(treeNodes[leafRow]) ==
                          RICHENGINE_TREE_NODE_NONE &&
                      RICHENGINE_TREE_NODE_POSITION(treeNodes[leafRow]) ==
                          RICHENGINE_TREE_NODE_NONE,
                  "dspark tree dead leaf kept a live node");
        }
      }
      if (1 + kPositions < RICHENGINE_TREE_VERIFY_NODES) {
        const uint32_t spare = laneBase + RICHENGINE_TREE_VERIFY_NODES - 1;
        require(RICHENGINE_TREE_NODE_PARENT(treeNodes[spare]) ==
                        RICHENGINE_TREE_NODE_NONE &&
                    RICHENGINE_TREE_NODE_DEPTH(treeNodes[spare]) ==
                        RICHENGINE_TREE_NODE_NONE,
                "dspark tree spare row kept a live node");
      }
      uint32_t emittedLeaves = 0;
      for (uint32_t position = 0; position < kPositions; ++position)
        emittedLeaves +=
            position < expectedLeaves.size() &&
            expectedLeaves[position] != 0xFFFFFFFFU &&
            RICHENGINE_TARGET_VERIFY_ROWS + position <
                RICHENGINE_TREE_VERIFY_NODES;
      require(treeCounts[lane] ==
                  std::min<uint32_t>(
                      1 + kPositions + (treeLane ? emittedLeaves : 0),
                      RICHENGINE_TREE_VERIFY_NODES),
              "dspark tree node count is wrong");
    }
  }
}

// The DFlash pool selector against a direct reference: same shard-pool
// layout as the DSpark case, but position p reads logits row p + 1 and the
// edge is the codebook score (W_pred[predecessor] ⊙ hidden[p + 1]) .
// W_succ[candidate] of draft_select_edges, scored over all 128 slots.
void runDFlashPoolCase(MetalBackend &backend, const Case &c, bool tree) {
  Random random(0xdf1a5c + uint64_t{c.vocabulary} * 8 + c.lanes * 2 +
                c.sampling + tree);
  constexpr uint32_t kPool = RICHENGINE_DSPARK_POOL;
  const uint32_t rows = c.lanes * kRows;
  const uint32_t positions = c.lanes * kPositions;
  const auto workspace = DraftSelector::workspace(positions);
  const uint32_t stride = c.stride ? c.stride : c.vocabulary;
  const DraftSelector selector(c.vocabulary, c.stride);

  MetalBuffer logits =
      allocate(backend, uint64_t{rows} * stride * sizeof(float));
  auto *logitRows = static_cast<float *>(logits.contents());
  const std::array patterns{Pattern::Peaked, Pattern::Uniform, Pattern::Ties,
                            Pattern::Sparse};
  for (uint32_t row = 0; row < rows; ++row) {
    fillRow(logitRows + uint64_t{row} * stride, c.vocabulary,
            patterns[(row / kRows + row % kRows) % patterns.size()], random);
    // Pads carry bait logits: a reader at the unpadded stride or one that
    // admits them picks a token past the vocabulary.
    std::fill_n(logitRows + uint64_t{row} * stride + c.vocabulary,
                stride - c.vocabulary, 1e30F);
  }
  const MetalBuffer selectorHidden =
      randomBfloat(backend, uint64_t{rows} * kRank, random, 0.1F);
  const DraftCodebooks codebooks{
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F),
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F)};
  const MetalBuffer draftInput =
      allocate(backend, uint64_t{c.lanes} * kRows * sizeof(uint32_t));
  DraftSelectorBuffers buffers{
      logits,
      allocate(backend, workspace.partialIdsBytes),
      allocate(backend, workspace.partialValuesBytes),
      allocate(backend, workspace.candidatesBytes),
      allocate(backend, workspace.unaryBytes),
      selectorHidden,
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_SAMPLING_UNIFORMS * sizeof(float)),
      allocate(backend, uint64_t{positions} * sizeof(uint32_t)),
      allocate(backend, workspace.proposalProbabilitiesBytes),
      allocate(backend, uint64_t{c.lanes} * kPositions * sizeof(float)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend,
               uint64_t{c.lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend, uint64_t{c.lanes} * sizeof(uint32_t)),
      draftInput};
  auto *uniforms = static_cast<float *>(buffers.uniforms.contents());
  for (uint32_t index = 0; index < c.lanes * RICHENGINE_SAMPLING_UNIFORMS; ++index)
    uniforms[index] = (random.unit() + 1.0F) * 0.5F;
  std::vector<uint32_t> anchors(c.lanes);
  std::vector<SamplingPolicy> policies(c.lanes);
  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    anchors[lane] = random.next() % c.vocabulary;
    const bool laneSamples = c.sampling && (lane & 1);
    policies[lane] = SamplingPolicy{16, laneSamples ? 0.8F : 0.0F, 1.0F, false};
    static_cast<uint32_t *>(draftInput.contents())[lane * kRows] = anchors[lane];
  }

  CommandGraph graph;
  const uint32_t treeMask = (1U << c.lanes) - 1;
  if (tree)
    selector.addPoolTree(graph, buffers, codebooks, anchors, policies,
                         treeMask);
  else
    selector.addPool(graph, buffers, codebooks, anchors, policies);
  require(graph.dispatches().size() == 2,
          "dflash pool selector dispatch count changed");
  static_cast<void>(backend.submitCommand(graph.dispatches()));

  const auto *poolIds =
      static_cast<const uint32_t *>(buffers.partialIds.contents());
  const auto *poolValues =
      static_cast<const float *>(buffers.partialValues.contents());
  const auto *tokens =
      static_cast<const uint32_t *>(buffers.proposedTokens.contents());
  const auto *probabilities =
      static_cast<const float *>(buffers.proposalProbabilities.contents());
  const auto *treeTokens =
      static_cast<const uint32_t *>(buffers.treeTokens.contents());
  const auto *treeNodes =
      static_cast<const uint32_t *>(buffers.treeNodes.contents());
  const auto *treeCounts =
      static_cast<const uint32_t *>(buffers.treeCounts.contents());
  const auto *hidden =
      static_cast<const uint16_t *>(selectorHidden.contents());
  const auto *predecessors =
      static_cast<const uint16_t *>(codebooks.predecessor.contents());
  const auto *successors =
      static_cast<const uint16_t *>(codebooks.successor.contents());
  const uint32_t shardTokens = (c.vocabulary + kShards - 1) / kShards;

  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    const bool laneSamples = c.sampling && (lane & 1);
    const bool treeLane = tree && !laneSamples;
    std::vector<uint32_t> expectedLeaves;
    uint32_t predecessor = anchors[lane];
    for (uint32_t position = 0; position < kPositions; ++position) {
      const uint32_t global = lane * kPositions + position;
      const float *row =
          logitRows + (uint64_t{lane} * kRows + position + 1) * stride;
      std::array<double, kPool> scores{};
      for (uint32_t shard = 0; shard < kShards; ++shard) {
        const uint32_t begin = std::min(shard * shardTokens, c.vocabulary);
        const uint32_t end = std::min(begin + shardTokens, c.vocabulary);
        const auto expected = referenceRangeTop16(row, begin, end);
        for (uint32_t rank = 0; rank < kCandidates; ++rank) {
          const uint32_t slot = shard * kCandidates + rank;
          const uint32_t id = poolIds[global * kPool + slot];
          const float value = poolValues[global * kPool + slot];
          if (rank < expected.size()) {
            require(id == expected[rank] && value == row[expected[rank]],
                    "dflash pool shard lost its exact sorted order");
          } else {
            require(id == 0xFFFFFFFFU && value == -INFINITY,
                    "dflash pool padding lost the empty sentinel");
          }
          const uint32_t candidate = std::min(id, c.vocabulary - 1);
          const uint32_t safePredecessor =
              std::min(predecessor, c.vocabulary - 1);
          double edge = 0.0;
          for (uint32_t dim = 0; dim < kRank; ++dim)
            edge += double(tuning::bf16ToFloat(
                        predecessors[uint64_t{safePredecessor} * kRank + dim])) *
                    tuning::bf16ToFloat(
                        hidden[(uint64_t{lane} * kRows + position + 1) * kRank +
                               dim]) *
                    double(tuning::bf16ToFloat(
                        successors[uint64_t{candidate} * kRank + dim]));
          scores[slot] = double(value) + edge;
        }
      }

      const uint32_t token = tokens[global];
      uint32_t selected = kPool;
      for (uint32_t slot = 0; slot < kPool; ++slot)
        if (poolIds[global * kPool + slot] == token)
          selected = selected == kPool ? slot : selected;
      require(selected < kPool,
              "dflash pool selector proposed a token outside its pool");
      if (laneSamples) {
        double maximum = -INFINITY;
        for (uint32_t slot = 0; slot < kPool; ++slot)
          maximum = std::max(maximum, scores[slot] / 0.8);
        double sum = 0.0;
        std::array<double, kPool> weights{};
        for (uint32_t slot = 0; slot < kPool; ++slot) {
          weights[slot] = std::exp(scores[slot] / 0.8 - maximum);
          sum += weights[slot];
        }
        const float uniform = uniforms[lane * RICHENGINE_SAMPLING_UNIFORMS +
                                       RICHENGINE_UNIFORM_PROPOSALS + position];
        for (uint32_t slot = 0; slot < kPool; ++slot)
          require(std::fabs(probabilities[global * kPool + slot] -
                            weights[slot] / sum) < 1e-4,
                  "dflash pool selector probabilities diverged from the softmax");
        // The kernel draws in lane-major order: lane l owns slots l+32k.
        std::array<double, kPool> cumulative{};
        std::array<uint32_t, kPool> drawOrder{};
        uint32_t expectedSelection = kPool - 1;
        double run = 0.0;
        for (uint32_t orderLane = 0; orderLane < 32; ++orderLane) {
          for (uint32_t k = 0; k < kPool / 32; ++k) {
            const uint32_t slot = orderLane + 32 * k;
            run += weights[slot] / sum;
            cumulative[slot] = run;
            drawOrder[slot] = orderLane * (kPool / 32) + k;
            if (expectedSelection == kPool - 1 && run > uniform)
              expectedSelection = slot;
          }
        }
        const uint32_t earlier =
            drawOrder[selected] < drawOrder[expectedSelection] ? selected
                                                             : expectedSelection;
        const double boundary = std::fabs(cumulative[earlier] - uniform);
        require(selected == expectedSelection || boundary < 1e-5,
                "dflash pool selector drew a different candidate than the reference");
      } else {
        uint32_t expectedSelection = 0;
        for (uint32_t slot = 1; slot < kPool; ++slot)
          if (scores[slot] > scores[expectedSelection])
            expectedSelection = slot;
        require(selected == expectedSelection ||
                    std::fabs(scores[selected] - scores[expectedSelection]) <
                        1e-5,
                "dflash pool selector picked a different greedy candidate");
        if (treeLane) {
          uint32_t expectedRunner = kPool;
          for (uint32_t slot = 0; slot < kPool; ++slot)
            if (slot != selected &&
                (expectedRunner == kPool ||
                 scores[slot] > scores[expectedRunner]))
              expectedRunner = slot;
          const uint32_t runnerToken =
              expectedRunner < kPool ? poolIds[global * kPool + expectedRunner]
                                     : 0xFFFFFFFFU;
          expectedLeaves.push_back(runnerToken < c.vocabulary ? runnerToken
                                                              : 0xFFFFFFFFU);
        }
      }
      predecessor = token;
    }

    if (tree) {
      const uint32_t laneBase = lane * RICHENGINE_TREE_VERIFY_NODES;
      require(treeTokens[laneBase] == anchors[lane] &&
                  RICHENGINE_TREE_NODE_PARENT(treeNodes[laneBase]) ==
                      RICHENGINE_TREE_NODE_NONE &&
                  RICHENGINE_TREE_NODE_DEPTH(treeNodes[laneBase]) == 0,
              "dflash pool tree anchor node is malformed");
      for (uint32_t position = 0; position < kPositions; ++position) {
        const uint32_t row = laneBase + position + 1;
        // A tree lane's comb holds the chain in the node block's front half
        // only; a chain lane's block is the whole chain.
        if (!(treeLane && position + 1 >= RICHENGINE_TREE_VERIFY_NODES / 2))
          require(treeTokens[row] == tokens[lane * kPositions + position] &&
                      RICHENGINE_TREE_NODE_PARENT(treeNodes[row]) == position &&
                      RICHENGINE_TREE_NODE_DEPTH(treeNodes[row]) ==
                          position + 1 &&
                      RICHENGINE_TREE_NODE_POSITION(treeNodes[row]) ==
                          position,
                  "dflash pool tree chain node is malformed");
        // The comb's back half holds one leaf slot per leading position; a
        // chain lane's block carries chain rows there instead.
        if (!treeLane ||
            RICHENGINE_TREE_VERIFY_NODES / 2 + position >=
                RICHENGINE_TREE_VERIFY_NODES)
          continue;
        const uint32_t leafRow =
            laneBase + RICHENGINE_TREE_VERIFY_NODES / 2 + position;
        if (treeLane && expectedLeaves[position] != 0xFFFFFFFFU) {
          require(treeTokens[leafRow] == expectedLeaves[position] &&
                      RICHENGINE_TREE_NODE_PARENT(treeNodes[leafRow]) ==
                          position &&
                      RICHENGINE_TREE_NODE_DEPTH(treeNodes[leafRow]) ==
                          position + 1 &&
                      RICHENGINE_TREE_NODE_POSITION(treeNodes[leafRow]) ==
                          position,
                  "dflash pool tree leaf node is malformed");
        } else {
          require(RICHENGINE_TREE_NODE_PARENT(treeNodes[leafRow]) ==
                          RICHENGINE_TREE_NODE_NONE &&
                      RICHENGINE_TREE_NODE_DEPTH(treeNodes[leafRow]) ==
                          RICHENGINE_TREE_NODE_NONE &&
                      RICHENGINE_TREE_NODE_POSITION(treeNodes[leafRow]) ==
                          RICHENGINE_TREE_NODE_NONE,
                  "dflash pool tree dead leaf kept a live node");
        }
      }
      if (1 + kPositions < RICHENGINE_TREE_VERIFY_NODES) {
        const uint32_t spare = laneBase + RICHENGINE_TREE_VERIFY_NODES - 1;
        require(RICHENGINE_TREE_NODE_PARENT(treeNodes[spare]) ==
                        RICHENGINE_TREE_NODE_NONE &&
                    RICHENGINE_TREE_NODE_DEPTH(treeNodes[spare]) ==
                        RICHENGINE_TREE_NODE_NONE,
                "dflash pool tree spare row kept a live node");
      }
      require(treeCounts[lane] ==
                  std::min<uint32_t>(1 + kPositions,
                                     RICHENGINE_TREE_VERIFY_NODES),
              "dflash pool tree node count is wrong");
    }
  }
}

// ---- Fused predecessor-only edge parity ----
// The fused kernels (draft_select_dflash_fused/_tree_fused,
// dflash_select_pool_fused/_tree_fused) must reproduce the unfused paths
// byte for byte: same candidates and unary merges, same proposal tokens,
// probabilities, confidences and tree tables, because every edge rounds in
// the table pass's multiply and simd reduction order and the walks' pick
// logic is copied unchanged.

void requireBytesEqual(const void *baseline, const void *fused, uint64_t bytes,
                       const char *label) {
  if (std::memcmp(baseline, fused, bytes) == 0)
    return;
  const auto *a = static_cast<const uint8_t *>(baseline);
  const auto *b = static_cast<const uint8_t *>(fused);
  for (uint64_t index = 0; index < bytes; ++index) {
    if (a[index] != b[index]) {
      std::cerr << "first mismatch at byte " << index << " of " << bytes
                << ": baseline " << unsigned(a[index]) << " fused "
                << unsigned(b[index]) << '\n';
      break;
    }
  }
  throw std::runtime_error(std::string("fused selector parity mismatch: ") +
                           label);
}

struct ParityCase final {
  uint32_t vocabulary;
  uint32_t lanes;
  bool sampling;
  bool tree;
  uint32_t threads;
};

// One full set of selector scratch and output buffers; inputs (logits,
// hidden, codebooks, uniforms, draft input) are shared between the baseline
// and fused runs.
struct SelectorOutputSet final {
  MetalBuffer partialIds;
  MetalBuffer partialValues;
  MetalBuffer candidates;
  MetalBuffer unary;
  MetalBuffer tokens;
  MetalBuffer probabilities;
  MetalBuffer confidence;
  MetalBuffer treeTokens;
  MetalBuffer treeNodes;
  MetalBuffer treeCounts;
};

SelectorOutputSet allocateOutputs(MetalBackend &backend,
                                  const DraftSelectorWorkspace &workspace,
                                  uint32_t lanes, uint32_t positions) {
  return {allocate(backend, workspace.partialIdsBytes),
          allocate(backend, workspace.partialValuesBytes),
          allocate(backend, workspace.candidatesBytes),
          allocate(backend, workspace.unaryBytes),
          allocate(backend, uint64_t{positions} * sizeof(uint32_t)),
          allocate(backend, workspace.proposalProbabilitiesBytes),
          allocate(backend, uint64_t{lanes} * kPositions * sizeof(float)),
          allocate(backend,
                   uint64_t{lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
          allocate(backend,
                   uint64_t{lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
          allocate(backend, uint64_t{lanes} * sizeof(uint32_t))};
}

void compareOutputs(const SelectorOutputSet &baseline,
                    const SelectorOutputSet &fused,
                    const DraftSelectorWorkspace &workspace, uint32_t lanes,
                    uint32_t positions, bool chainConfidence) {
  requireBytesEqual(baseline.candidates.contents(), fused.candidates.contents(),
                    workspace.candidatesBytes, "candidates");
  requireBytesEqual(baseline.unary.contents(), fused.unary.contents(),
                    workspace.unaryBytes, "unary");
  requireBytesEqual(baseline.tokens.contents(), fused.tokens.contents(),
                    uint64_t{positions} * sizeof(uint32_t), "proposal tokens");
  requireBytesEqual(baseline.probabilities.contents(),
                    fused.probabilities.contents(),
                    workspace.proposalProbabilitiesBytes, "probabilities");
  if (chainConfidence)
    requireBytesEqual(baseline.confidence.contents(), fused.confidence.contents(),
                      uint64_t{lanes} * kPositions * sizeof(float), "confidence");
  requireBytesEqual(baseline.treeTokens.contents(), fused.treeTokens.contents(),
                    uint64_t{lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t),
                    "tree tokens");
  requireBytesEqual(baseline.treeNodes.contents(), fused.treeNodes.contents(),
                    uint64_t{lanes} * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t),
                    "tree nodes");
  requireBytesEqual(baseline.treeCounts.contents(), fused.treeCounts.contents(),
                    uint64_t{lanes} * sizeof(uint32_t), "tree counts");
}

SelectorBatchParams parityParams(const std::vector<uint32_t> &anchors,
                                 const std::vector<SamplingPolicy> &policies,
                                 uint32_t vocabulary, uint32_t treeMask) {
  SelectorBatchParams params{};
  params.lanes = static_cast<uint32_t>(anchors.size());
  params.query_rows = kRows;
  params.vocabulary = vocabulary;
  params.tree_mask = treeMask;
  for (uint32_t lane = 0; lane < params.lanes; ++lane) {
    params.anchor[lane] = anchors[lane];
    params.temperature[lane] = policies[lane].temperature;
    if (policies[lane].samples())
      params.sampling_mask |= uint32_t{1} << lane;
  }
  return params;
}

// The merged top-16 path: baseline draft_select_edges + draft_select_dflash
// (or _tree) against the fused single-dispatch walk, at both the prefetched
// 256-thread width and the bare 32-thread one.
void runMergedFusedParity(MetalBackend &backend, const ParityCase &c) {
  Random random(0x9a17e5 + uint64_t{c.vocabulary} * 8 + c.lanes * 2 +
                c.sampling + c.tree * 3 + c.threads);
  const uint32_t rows = c.lanes * kRows;
  const uint32_t positions = c.lanes * kPositions;
  const auto workspace = DraftSelector::workspace(positions);

  MetalBuffer logits =
      allocate(backend, uint64_t{rows} * c.vocabulary * sizeof(float));
  auto *logitRows = static_cast<float *>(logits.contents());
  const std::array patterns{Pattern::Peaked, Pattern::Uniform, Pattern::Ties,
                            Pattern::Sparse};
  for (uint32_t row = 0; row < rows; ++row)
    fillRow(logitRows + uint64_t{row} * c.vocabulary, c.vocabulary,
            patterns[(row / kRows + row % kRows) % patterns.size()], random);
  const MetalBuffer selectorHidden =
      randomBfloat(backend, uint64_t{rows} * kRank, random, 0.1F);
  const DraftCodebooks codebooks{
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F),
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F)};
  const MetalBuffer draftInput =
      allocate(backend, uint64_t{c.lanes} * kRows * sizeof(uint32_t));
  const MetalBuffer uniformsBuffer =
      allocate(backend, uint64_t{c.lanes} * RICHENGINE_SAMPLING_UNIFORMS * sizeof(float));
  auto *uniforms = static_cast<float *>(uniformsBuffer.contents());
  for (uint32_t index = 0; index < c.lanes * RICHENGINE_SAMPLING_UNIFORMS; ++index)
    uniforms[index] = (random.unit() + 1.0F) * 0.5F;
  std::vector<uint32_t> anchors(c.lanes);
  std::vector<SamplingPolicy> policies(c.lanes);
  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    anchors[lane] = random.next() % c.vocabulary;
    const bool laneSamples = c.sampling && (lane & 1);
    policies[lane] = SamplingPolicy{16, laneSamples ? 0.8F : 0.0F, 1.0F, false};
    static_cast<uint32_t *>(draftInput.contents())[lane * kRows] = anchors[lane];
  }

  SelectorOutputSet base =
      allocateOutputs(backend, workspace, c.lanes, positions);
  SelectorOutputSet fused =
      allocateOutputs(backend, workspace, c.lanes, positions);
  const uint32_t treeMask = c.tree ? ((1U << c.lanes) - 1) : 0;
  const SelectorBatchParams baseParams =
      parityParams(anchors, policies, c.vocabulary, treeMask);
  // The unfused baseline is encoded by hand: the host methods default to the
  // fused selectors, and this harness exists to compare the two paths.
  CommandGraph baselineGraph;
  baselineGraph.addTail("draft_select_top16_sharded",
                        {logits, base.partialIds, base.partialValues},
                        DraftTop16Params{c.vocabulary, c.vocabulary, 1}, kRows,
                        {uint64_t{c.lanes} * kPositions * kShards, 1, 1});
  baselineGraph.add("draft_select_edges",
                    {base.partialIds, base.partialValues, base.candidates,
                     base.unary, selectorHidden, codebooks.predecessor,
                     codebooks.successor, draftInput},
                    baseParams, {uint64_t{c.lanes} * kPositions, 1, 1},
                    {256, 1, 1});
  if (c.tree) {
    baselineGraph.add("draft_select_tree",
                      {base.candidates, base.unary, base.partialValues,
                       uniformsBuffer, base.tokens, base.probabilities,
                       base.treeTokens, base.treeNodes, base.treeCounts,
                       draftInput},
                      baseParams, {c.lanes, 1, 1}, {1, 1, 1});
  } else {
    baselineGraph.add("draft_select_dflash",
                      {base.candidates, base.unary, base.partialValues,
                       uniformsBuffer, base.tokens, base.probabilities,
                       base.confidence},
                      baseParams, {c.lanes, 1, 1}, {1, 1, 1});
  }
  static_cast<void>(backend.submitCommand(baselineGraph.dispatches()));

  // The fused path: the same sharded top-16 tail, then the single walking
  // dispatch at the case's thread width.
  CommandGraph fusedGraph;
  fusedGraph.addTail("draft_select_top16_sharded",
                     {logits, fused.partialIds, fused.partialValues},
                     DraftTop16Params{c.vocabulary, c.vocabulary, 1}, kRows,
                     {uint64_t{c.lanes} * kPositions * kShards, 1, 1});
  const SelectorBatchParams params =
      parityParams(anchors, policies, c.vocabulary, treeMask);
  if (c.tree) {
    fusedGraph.add("draft_select_tree_fused",
                   {fused.partialIds, fused.partialValues, fused.candidates,
                    fused.unary, selectorHidden, codebooks.predecessor,
                    codebooks.successor, draftInput, uniformsBuffer,
                    fused.tokens, fused.probabilities, fused.treeTokens,
                    fused.treeNodes, fused.treeCounts},
                   params, {c.lanes, 1, 1}, {c.threads, 1, 1});
  } else {
    fusedGraph.add("draft_select_dflash_fused",
                   {fused.partialIds, fused.partialValues, fused.candidates,
                    fused.unary, selectorHidden, codebooks.predecessor,
                    codebooks.successor, draftInput, uniformsBuffer,
                    fused.tokens, fused.probabilities, fused.confidence},
                   params, {c.lanes, 1, 1}, {c.threads, 1, 1});
  }
  static_cast<void>(backend.submitCommand(fusedGraph.dispatches()));

  compareOutputs(base, fused, workspace, c.lanes, positions, !c.tree);
}

// The pool path: baseline dflash_select_pool_edges + draft_select_dspark
// (or _tree) against the fused single-dispatch pool walk.
void runPoolFusedParity(MetalBackend &backend, const ParityCase &c) {
  Random random(0x7c3d19 + uint64_t{c.vocabulary} * 8 + c.lanes * 2 +
                c.sampling + c.tree * 3 + c.threads);
  const uint32_t rows = c.lanes * kRows;
  const uint32_t positions = c.lanes * kPositions;
  const auto workspace = DraftSelector::workspace(positions);

  MetalBuffer logits =
      allocate(backend, uint64_t{rows} * c.vocabulary * sizeof(float));
  auto *logitRows = static_cast<float *>(logits.contents());
  const std::array patterns{Pattern::Peaked, Pattern::Uniform, Pattern::Ties,
                            Pattern::Sparse};
  for (uint32_t row = 0; row < rows; ++row)
    fillRow(logitRows + uint64_t{row} * c.vocabulary, c.vocabulary,
            patterns[(row / kRows + row % kRows) % patterns.size()], random);
  const MetalBuffer selectorHidden =
      randomBfloat(backend, uint64_t{rows} * kRank, random, 0.1F);
  const DraftCodebooks codebooks{
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F),
      randomBfloat(backend, uint64_t{c.vocabulary} * kRank, random, 0.1F)};
  const MetalBuffer draftInput =
      allocate(backend, uint64_t{c.lanes} * kRows * sizeof(uint32_t));
  const MetalBuffer uniformsBuffer =
      allocate(backend, uint64_t{c.lanes} * RICHENGINE_SAMPLING_UNIFORMS * sizeof(float));
  auto *uniforms = static_cast<float *>(uniformsBuffer.contents());
  for (uint32_t index = 0; index < c.lanes * RICHENGINE_SAMPLING_UNIFORMS; ++index)
    uniforms[index] = (random.unit() + 1.0F) * 0.5F;
  std::vector<uint32_t> anchors(c.lanes);
  std::vector<SamplingPolicy> policies(c.lanes);
  for (uint32_t lane = 0; lane < c.lanes; ++lane) {
    anchors[lane] = random.next() % c.vocabulary;
    const bool laneSamples = c.sampling && (lane & 1);
    policies[lane] = SamplingPolicy{16, laneSamples ? 0.8F : 0.0F, 1.0F, false};
    static_cast<uint32_t *>(draftInput.contents())[lane * kRows] = anchors[lane];
  }

  SelectorOutputSet base =
      allocateOutputs(backend, workspace, c.lanes, positions);
  SelectorOutputSet fused =
      allocateOutputs(backend, workspace, c.lanes, positions);
  const uint32_t treeMask = c.tree ? ((1U << c.lanes) - 1) : 0;
  // The unfused baseline is encoded by hand: the host methods default to
  // the fused selectors, and this harness exists to compare the two paths.
  const SelectorBatchParams baseParams =
      parityParams(anchors, policies, c.vocabulary, treeMask);
  CommandGraph baselineGraph;
  baselineGraph.addTail("draft_select_top16_sharded",
                        {logits, base.partialIds, base.partialValues},
                        DraftTop16Params{c.vocabulary, c.vocabulary, 1}, kRows,
                        {uint64_t{c.lanes} * kPositions * kShards, 1, 1});
  baselineGraph.add("dflash_select_pool_edges",
                    {base.partialIds, base.partialValues, selectorHidden,
                     codebooks.predecessor, codebooks.successor, draftInput},
                    baseParams, {uint64_t{c.lanes} * kPositions, 1, 1},
                    {256, 1, 1});
  if (c.tree) {
    baselineGraph.add("draft_select_dspark_tree",
                      {base.partialIds, base.partialValues, uniformsBuffer,
                       base.probabilities, base.tokens, base.treeTokens,
                       base.treeNodes, base.treeCounts, draftInput},
                      baseParams, {c.lanes, 1, 1}, {32, 1, 1});
  } else {
    baselineGraph.add("draft_select_dspark",
                      {base.partialIds, base.partialValues, uniformsBuffer,
                       base.probabilities, base.tokens, base.confidence},
                      baseParams, {c.lanes, 1, 1}, {32, 1, 1});
  }
  static_cast<void>(backend.submitCommand(baselineGraph.dispatches()));

  CommandGraph fusedGraph;
  fusedGraph.addTail("draft_select_top16_sharded",
                     {logits, fused.partialIds, fused.partialValues},
                     DraftTop16Params{c.vocabulary, c.vocabulary, 1}, kRows,
                     {uint64_t{c.lanes} * kPositions * kShards, 1, 1});
  const SelectorBatchParams params =
      parityParams(anchors, policies, c.vocabulary, treeMask);
  if (c.tree) {
    fusedGraph.add("dflash_select_pool_tree_fused",
                   {fused.partialIds, fused.partialValues, selectorHidden,
                    codebooks.predecessor, codebooks.successor, draftInput,
                    uniformsBuffer, fused.probabilities, fused.tokens,
                    fused.treeTokens, fused.treeNodes, fused.treeCounts},
                   params, {c.lanes, 1, 1}, {c.threads, 1, 1});
  } else {
    fusedGraph.add("dflash_select_pool_fused",
                   {fused.partialIds, fused.partialValues, selectorHidden,
                    codebooks.predecessor, codebooks.successor, draftInput,
                    uniformsBuffer, fused.probabilities, fused.tokens,
                    fused.confidence},
                   params, {c.lanes, 1, 1}, {c.threads, 1, 1});
  }
  static_cast<void>(backend.submitCommand(fusedGraph.dispatches()));

  // The pool kernels never write candidates/unary; both sets stay zeroed.
  compareOutputs(base, fused, workspace, c.lanes, positions, !c.tree);
}

void invalidRequests(MetalBackend &backend) {
  rejects([] { DraftSelector(0); });
  const DraftSelector selector(1024);
  const auto workspace = DraftSelector::workspace(kPositions);
  const DraftSelectorBuffers buffers{
      allocate(backend, uint64_t{kRows} * 1024 * sizeof(float)),
      allocate(backend, workspace.partialIdsBytes),
      allocate(backend, workspace.partialValuesBytes),
      allocate(backend, workspace.candidatesBytes),
      allocate(backend, workspace.unaryBytes),
      allocate(backend, uint64_t{kRows} * kRank * 2),
      allocate(backend, RICHENGINE_SAMPLING_UNIFORMS * sizeof(float)),
      allocate(backend, kPositions * sizeof(uint32_t)),
      allocate(backend, workspace.proposalProbabilitiesBytes),
      allocate(backend, kLanes * kPositions * sizeof(float)),
      allocate(backend, kLanes * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend, kLanes * RICHENGINE_TREE_VERIFY_NODES * sizeof(uint32_t)),
      allocate(backend, kLanes * sizeof(uint32_t)),
      allocate(backend, kLanes * kRows * sizeof(uint32_t))};
  const DraftCodebooks codebooks{allocate(backend, uint64_t{1024} * kRank * 2),
                                 allocate(backend, uint64_t{1024} * kRank * 2)};
  const std::array<uint32_t, 2> anchors{1, 2};
  const std::array<SamplingPolicy, 1> policies{SamplingPolicy{}};
  CommandGraph graph;
  rejects([&] { selector.add(graph, buffers, codebooks, anchors, policies); });
  require(graph.empty(), "invalid draft selector request encoded a graph");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: draft-selector METALLIB");
    MetalBackend backend(argv[1]);
    invalidRequests(backend);
    for (const uint32_t vocabulary : {248320U, 1003U, 270005U}) {
      for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
        runCase(backend, {vocabulary, lanes, false});
        runCase(backend, {vocabulary, lanes, true});
        runDSparkCase(backend, {vocabulary, lanes, false}, false);
        runDSparkCase(backend, {vocabulary, lanes, true}, false);
        runDSparkCase(backend, {vocabulary, lanes, false}, true);
        runDSparkCase(backend, {vocabulary, lanes, true}, true);
        runDFlashPoolCase(backend, {vocabulary, lanes, false}, false);
        runDFlashPoolCase(backend, {vocabulary, lanes, true}, false);
        runDFlashPoolCase(backend, {vocabulary, lanes, false}, true);
        runDFlashPoolCase(backend, {vocabulary, lanes, true}, true);
      }
    }
    // MiniCPM-V's geometry: a 248144 vocabulary over the head's padded
    // 248320 rows — pads carry bait logits.
    for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
      for (const bool sampling : {false, true}) {
        const Case padded{248144U, lanes, sampling, 248320U};
        runCase(backend, padded);
        runDSparkCase(backend, padded, false);
        runDSparkCase(backend, padded, true);
        runDFlashPoolCase(backend, padded, false);
        runDFlashPoolCase(backend, padded, true);
      }
    }
    // The fused predecessor-only selectors against their unfused paths, byte
    // for byte, at the prefetched 256-thread width and the bare 32-thread
    // one — greedy, sampled and mixed-lane batches, ties included.
    for (const uint32_t vocabulary : {248320U, 1003U, 270005U}) {
      for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
        for (const bool sampling : {false, true}) {
          for (const bool tree : {false, true}) {
            for (const uint32_t threads : {32U, 256U}) {
              runMergedFusedParity(backend,
                                   {vocabulary, lanes, sampling, tree, threads});
              runPoolFusedParity(backend,
                                 {vocabulary, lanes, sampling, tree, threads});
            }
          }
        }
      }
    }
    std::cout << "draft_selector_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft_selector_metal_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
