// Draft sliding-window attention against a direct CPU reference. The kernel
// streams the 2048-slot ring in ring-aligned 128-token tiles over a fixed
// number of splits and combines their partials in split order; these cases
// cover an unaligned wrap, a wrap that starts exactly one slot before the ring
// end, the short prefix before any wrap, aligned wraps, windows that fill
// exactly one or several splits, and the last slot of the ring, so that tile
// bounds, the window mask, empty splits and the empty-row softmax guard are
// all exercised.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "Tuning.hpp"
#include "ops/DraftAttention.hpp"
#include "tuning/LinearNumerics.hpp"

#import <Foundation/Foundation.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using richengine::metal::BufferStorage;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::metal::CommandGraph;
using namespace richengine::ops;

constexpr uint32_t kRows = RICHENGINE_DRAFT_QUERY_ROWS;
constexpr uint32_t kKvHeads = 8;
constexpr uint32_t kQueryHeadsPerKv = 4;
constexpr uint32_t kHeadDim = 128;
// The horizon the tested drafts declare; the rings are sized to the shipped
// capacity, which may be wider.
constexpr uint32_t kWindow = 2048;
constexpr uint32_t kRing = RICHENGINE_DRAFT_SLIDING_WINDOW;
constexpr uint32_t kLanes = 4;
// The shipped split count and the fp32 partial one split leaves per (lane,
// head) behind the grouped queries: 32 rows x (128 + max + sum).
// The draft split count follows RICHENGINE_DRAFT_SPLITS at process start
// (Tuning.hpp) — the workspace formula and the dispatch check read the
// same snapshot the ops layer does.
inline uint32_t kSplits() {
  return richengine::tuning().draftAttentionSplits;
}
constexpr uint64_t kPartialBytes =
    uint64_t{kQueryHeadsPerKv} * kRows * (kHeadDim + 2) * sizeof(float);
constexpr uint32_t kAttention = kKvHeads * kQueryHeadsPerKv * kHeadDim;
constexpr float kScale = 0.08838834765F;

constexpr std::array kShapes{
    DraftAttentionShape{5120, 1280, 6144, 4096, 32, 8, 128, 0, kWindow,
                        DraftHeadCore::Q32K8D128, DraftContextCore::Hidden5120},
    DraftAttentionShape{2048, 512, 6144, 4096, 32, 8, 128, 0, kWindow,
                        DraftHeadCore::Q32K8D128, DraftContextCore::Hidden2048},
    // Qwen3.8-Flash-Next's DFlash2 draft: hidden 2560 over the same
    // 32x8x128 heads, its dynamic convolutions 640 wide.
    DraftAttentionShape{2560, 640, 6144, 4096, 32, 8, 128, 0, kWindow,
                        DraftHeadCore::Q32K8D128, DraftContextCore::Hidden2560}};

using richengine::test::require;

template <class Function> void rejects(Function function) {
  try {
    function();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid draft attention request was accepted");
}

class Random final {
public:
  explicit Random(uint64_t seed) : state_(seed) {}
  float unit() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state_ >> 40) & 0xFFFFFF) / 8388608.0F - 1.0F;
  }

private:
  uint64_t state_;
};

MetalBuffer randomBfloat(MetalBackend &backend, uint64_t count, Random &random,
                         const char *label) {
  MetalBuffer buffer =
      backend.allocateBuffer(count * sizeof(uint16_t), BufferStorage::Shared,
                             label);
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t index = 0; index < count; ++index)
    values[index] = tuning::floatToBf16(random.unit());
  return buffer;
}

uint16_t fp16Bits(float value) {
  const __fp16 converted = static_cast<__fp16>(value);
  uint16_t bits;
  std::memcpy(&bits, &converted, sizeof(bits));
  return bits;
}

// Reference for one lane and kv head: every row attends to the ring window it
// can see plus the current rows — causally (only up to its own block row)
// when causal, all of them otherwise — exactly as the kernel's mask defines.
void referenceRows(const uint16_t *queries, const uint16_t *keys,
                   const uint16_t *values, const uint16_t *queryKeys,
                   const uint16_t *queryValues, uint32_t cacheLength,
                   uint32_t rows, std::vector<float> &output,
                   bool causal = false) {
  const uint32_t groupRows = rows * kQueryHeadsPerKv;
  const uint32_t commonStart =
      cacheLength >= kWindow - 1 ? cacheLength - (kWindow - 1) : 0;
  const uint32_t oldCount = cacheLength - commonStart;
  std::vector<double> scores(oldCount + rows);
  std::vector<double> accumulated(kHeadDim);
  for (uint32_t row = 0; row < groupRows; ++row) {
    const uint32_t proposal = row % rows;
    const uint32_t queryPosition = cacheLength + proposal;
    const uint32_t rowStart =
        queryPosition >= kWindow - 1 ? queryPosition - (kWindow - 1) : 0;
    const uint32_t hiddenPrefix = rowStart - commonStart;
    const uint16_t *query = queries + uint64_t{row} * kHeadDim;
    double best = -INFINITY;
    for (uint32_t key = 0; key < oldCount + rows; ++key) {
      double score = -INFINITY;
      if (key >= oldCount) {
        const uint32_t current = key - oldCount;
        double dot = 0.0;
        if (!causal || current <= proposal) {
          for (uint32_t d = 0; d < kHeadDim; ++d) {
            dot += double(tuning::bf16ToFloat(query[d])) *
                   tuning::bf16ToFloat(queryKeys[current * kHeadDim + d]);
          }
          score = dot * kScale;
        }
      } else if (key >= hiddenPrefix) {
        const uint32_t slot = (commonStart + key) % kRing;
        double dot = 0.0;
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          dot += double(tuning::bf16ToFloat(query[d])) *
                 tuning::bf16ToFloat(keys[uint64_t{slot} * kHeadDim + d]);
        }
        score = dot * kScale;
      }
      scores[key] = score;
      best = std::max(best, score);
    }
    double sum = 0.0;
    std::fill(accumulated.begin(), accumulated.end(), 0.0);
    for (uint32_t key = 0; key < oldCount + rows; ++key) {
      if (scores[key] == -INFINITY)
        continue;
      const double probability = std::exp(scores[key] - best);
      sum += probability;
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        const float value =
            key >= oldCount
                ? tuning::bf16ToFloat(queryValues[uint64_t{d} * rows + key - oldCount])
                : tuning::bf16ToFloat(values[uint64_t{d} * kRing +
                                    (commonStart + key) % kRing]);
        accumulated[d] += probability * value;
      }
    }
    for (uint32_t d = 0; d < kHeadDim; ++d)
      output[uint64_t{row} * kHeadDim + d] =
          static_cast<float>(accumulated[d] / sum);
  }
}

void runCase(MetalBackend &backend, uint32_t lanes, DraftAttentionShape shape,
             const std::array<uint32_t, kLanes> &cacheLengths,
             uint32_t rows = kRows, bool causal = false) {
  Random random(0x5eed0000ULL + cacheLengths[0]);
  const uint64_t ringElements = uint64_t{kKvHeads} * kRing * kHeadDim;
  const auto plan = DraftAttention::plan(shape, lanes, rows);
  // The grouped-queries tensor is sized by the plan so the split partials
  // behind the query rows end exactly at the allocation under validation.
  MetalBuffer queries = randomBfloat(
      backend, plan.workspace().groupedQueriesBytes / 2,
      random, "draft queries");
  std::vector<MetalBuffer> keys;
  std::vector<MetalBuffer> values;
  // Each tensor follows the last head's ring with one 128-token tile of bf16
  // NaN. Shader validation does not see the MPP loads of a tile that reads
  // past the ring, but a masked NaN value still reaches its row as
  // 0 x NaN, which the finiteness check below rejects.
  const uint64_t tailElements = uint64_t{128} * kHeadDim;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    keys.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                "draft keys"));
    values.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                  "draft values"));
    for (const MetalBuffer &tensor : {keys.back(), values.back()})
      std::fill_n(static_cast<uint16_t *>(tensor.contents()) + ringElements,
                  tailElements, uint16_t{0x7FC0});
  }
  // The buffers carry the full query-row capacity; rows past the live
  // stride hold random content the kernel must ignore.
  MetalBuffer queryKeys = randomBfloat(
      backend, uint64_t{lanes} * kKvHeads * kRows * kHeadDim, random,
      "draft query keys");
  MetalBuffer queryValues = randomBfloat(
      backend, uint64_t{lanes} * kKvHeads * kHeadDim * kRows, random,
      "draft query values");
  std::vector<uint16_t> input(
      static_cast<const uint16_t *>(queries.contents()),
      static_cast<const uint16_t *>(queries.contents()) +
          uint64_t{lanes} * rows * kAttention);

  CommandGraph graph;
  DraftAttention::addDecode(graph,
      {queries, keys, values, queryKeys, queryValues, {}},
      std::span(cacheLengths).first(lanes), plan, causal);
  const auto dispatches = graph.dispatches();
  require(dispatches.size() == 2 &&
              dispatches[0].threadgroups.x == kKvHeads * (rows / 8) &&
              dispatches[0].threadgroups.y == lanes &&
              dispatches[0].threadgroups.z == kSplits() &&
              dispatches[1].threadgroups.x == kKvHeads * (rows / 8) &&
              dispatches[1].threadgroups.y == lanes &&
              dispatches[1].threadgroups.z == 1,
          "draft attention core dispatch changed");
  static_cast<void>(backend.submitCommand(dispatches));
  // A cache length for each of the plan's lanes, no fewer.
  CommandGraph mismatched;
  rejects([&] {
    DraftAttention::addDecode(mismatched,
        {queries, keys, values, queryKeys, queryValues, {}},
        std::span(cacheLengths).first(lanes - 1),
        DraftAttention::plan(shape, lanes));
  });
  require(mismatched.empty(), "mismatched cache lengths encoded a graph");

  const auto *output = static_cast<const uint16_t *>(queries.contents());
  const uint32_t groupRows = rows * kQueryHeadsPerKv;
  std::vector<float> reference(uint64_t{groupRows} * kHeadDim);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    // Reference the first and final head, whose ring the NaN tile follows;
    // all eight execute above.
    for (const uint32_t head : {0U, kKvHeads - 1}) {
      const uint64_t queryOffset =
          uint64_t{lane} * rows * kAttention + uint64_t{head} * groupRows *
                                                    kHeadDim;
      referenceRows(
          input.data() + queryOffset,
          static_cast<const uint16_t *>(keys[lane].contents()) +
              uint64_t{head} * kRing * kHeadDim,
          static_cast<const uint16_t *>(values[lane].contents()) +
              uint64_t{head} * kRing * kHeadDim,
          static_cast<const uint16_t *>(queryKeys.contents()) +
              (uint64_t{lane} * kKvHeads + head) * rows * kHeadDim,
          static_cast<const uint16_t *>(queryValues.contents()) +
              (uint64_t{lane} * kKvHeads + head) * kHeadDim * rows,
          cacheLengths[lane], rows, reference, causal);
      for (uint64_t index = 0; index < reference.size(); ++index) {
        // The reduce writes row-major: the grouped reference index
        // (query head in the KV group, proposal row, dim) maps to
        // [row][head][dim] of the lane's attention rows.
        const uint32_t queryHead = uint32_t(index) / (rows * kHeadDim);
        const uint32_t remainder = uint32_t(index) % (rows * kHeadDim);
        const uint64_t rowMajor =
            uint64_t{lane} * rows * kAttention +
            uint64_t{remainder / kHeadDim} * kAttention +
            (uint64_t{head} * kQueryHeadsPerKv + queryHead) * kHeadDim +
            remainder % kHeadDim;
        const float actual = tuning::bf16ToFloat(output[rowMajor]);
        const float expected = reference[index];
        if (!std::isfinite(actual) ||
            std::fabs(actual - expected) >
                0.02F + 0.02F * std::fabs(expected)) {
          std::cerr << "lane " << lane << " head " << head << " length "
                    << cacheLengths[lane] << " row " << index / kHeadDim
                    << " dim " << index % kHeadDim << ": " << actual
                    << " vs " << expected << '\n';
          throw std::runtime_error("draft attention diverged from reference");
        }
      }
    }
  }
}

// The same split/reduce check against a different head geometry: kvHeads,
// query-heads-per-group and head dimension all come from the shape.
void runCaseGeneric(MetalBackend &backend, uint32_t lanes,
                    DraftAttentionShape shape,
                    const std::array<uint32_t, kLanes> &cacheLengths) {
  const uint32_t kvHeads = shape.kvHeads;
  const uint32_t headDim = shape.headDimension;
  const uint32_t qPerKv = shape.queryHeads / kvHeads;
  const uint32_t attention = shape.attentionSize;
  const uint32_t groupRows = qPerKv * kRows;
  const float scale = 1.0F / std::sqrt(static_cast<float>(headDim));
  Random random(0x5eed9000ULL + cacheLengths[0]);
  const uint64_t ringElements = uint64_t{kvHeads} * kRing * headDim;
  MetalBuffer queries = randomBfloat(
      backend, DraftAttention::plan(shape, lanes).workspace().groupedQueriesBytes / 2,
      random, "draft queries");
  std::vector<MetalBuffer> keys, values;
  const uint64_t tailElements = uint64_t{128} * headDim;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    keys.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                "draft keys"));
    values.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                  "draft values"));
    for (const MetalBuffer &tensor : {keys.back(), values.back()})
      std::fill_n(static_cast<uint16_t *>(tensor.contents()) + ringElements,
                  tailElements, uint16_t{0x7FC0});
  }
  MetalBuffer queryKeys = randomBfloat(
      backend, uint64_t{lanes} * kvHeads * kRows * headDim, random,
      "draft query keys");
  MetalBuffer queryValues = randomBfloat(
      backend, uint64_t{lanes} * kvHeads * headDim * kRows, random,
      "draft query values");
  std::vector<uint16_t> input(
      static_cast<const uint16_t *>(queries.contents()),
      static_cast<const uint16_t *>(queries.contents()) +
          uint64_t{lanes} * kRows * attention);

  CommandGraph graph;
  DraftAttention::addDecode(graph,
      {queries, keys, values, queryKeys, queryValues, {}},
      std::span(cacheLengths).first(lanes), DraftAttention::plan(shape, lanes));
  static_cast<void>(backend.submitCommand(graph.dispatches()));

  const auto *output = static_cast<const uint16_t *>(queries.contents());
  std::vector<float> reference(uint64_t{groupRows} * headDim);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    for (const uint32_t head : {0U, kvHeads - 1}) {
      const uint64_t queryOffset =
          uint64_t{lane} * kRows * attention + uint64_t{head} * groupRows * headDim;
      const uint32_t commonStart =
          cacheLengths[lane] >= kWindow - 1 ? cacheLengths[lane] - (kWindow - 1) : 0;
      const uint32_t oldCount = cacheLengths[lane] - commonStart;
      const uint16_t *qk = static_cast<const uint16_t *>(queryKeys.contents()) +
                           (uint64_t{lane} * kvHeads + head) * kRows * headDim;
      const uint16_t *qv = static_cast<const uint16_t *>(queryValues.contents()) +
                           (uint64_t{lane} * kvHeads + head) * headDim * kRows;
      const uint16_t *kk = static_cast<const uint16_t *>(keys[lane].contents()) +
                           uint64_t{head} * kRing * headDim;
      const uint16_t *vv = static_cast<const uint16_t *>(values[lane].contents()) +
                           uint64_t{head} * kRing * headDim;
      for (uint32_t row = 0; row < groupRows; ++row) {
        const uint32_t proposal = row % kRows;
        const uint32_t queryPosition = cacheLengths[lane] + proposal;
        const uint32_t rowStart =
            queryPosition >= kWindow - 1 ? queryPosition - (kWindow - 1) : 0;
        const uint32_t hiddenPrefix = rowStart - commonStart;
        const uint16_t *query = input.data() + queryOffset + uint64_t{row} * headDim;
        std::vector<double> scores(oldCount + kRows, -INFINITY);
        double best = -INFINITY;
        for (uint32_t key = 0; key < oldCount + kRows; ++key) {
          double score = -INFINITY;
          if (key >= oldCount) {
            const uint32_t current = key - oldCount;
            double dot = 0.0;
            for (uint32_t d = 0; d < headDim; ++d)
              dot += double(tuning::bf16ToFloat(query[d])) *
                     tuning::bf16ToFloat(qk[current * headDim + d]);
            score = dot * scale;
          } else if (key >= hiddenPrefix) {
            const uint32_t slot = (commonStart + key) % kRing;
            double dot = 0.0;
            for (uint32_t d = 0; d < headDim; ++d)
              dot += double(tuning::bf16ToFloat(query[d])) *
                     tuning::bf16ToFloat(kk[uint64_t{slot} * headDim + d]);
            score = dot * scale;
          }
          scores[key] = score;
          best = std::max(best, score);
        }
        double sum = 0.0;
        std::vector<double> accumulated(headDim, 0.0);
        for (uint32_t key = 0; key < oldCount + kRows; ++key) {
          if (scores[key] == -INFINITY)
            continue;
          const double probability = std::exp(scores[key] - best);
          sum += probability;
          for (uint32_t d = 0; d < headDim; ++d) {
            const float value =
                key >= oldCount
                    ? tuning::bf16ToFloat(qv[uint64_t{d} * kRows + key - oldCount])
                    : tuning::bf16ToFloat(vv[uint64_t{d} * kRing +
                                        (commonStart + key) % kRing]);
            accumulated[d] += probability * value;
          }
        }
        for (uint32_t d = 0; d < headDim; ++d)
          reference[uint64_t{row} * headDim + d] =
              static_cast<float>(accumulated[d] / sum);
      }
      for (uint64_t index = 0; index < reference.size(); ++index) {
        const uint32_t queryHead = uint32_t(index) / (kRows * headDim);
        const uint32_t remainder = uint32_t(index) % (kRows * headDim);
        const uint64_t rowMajor =
            uint64_t{lane} * kRows * attention +
            uint64_t{remainder / headDim} * attention +
            (uint64_t{head} * qPerKv + queryHead) * headDim +
            remainder % headDim;
        const float actual = tuning::bf16ToFloat(output[rowMajor]);
        const float expected = reference[index];
        if (!std::isfinite(actual) ||
            std::fabs(actual - expected) > 0.02F + 0.02F * std::fabs(expected)) {
          std::cerr << "generic lane " << lane << " head " << head
                    << " length " << cacheLengths[lane] << " row "
                    << index / headDim << " dim " << index % headDim << ": "
                    << actual << " vs " << expected << '\n';
          throw std::runtime_error("draft attention diverged from reference");
        }
      }
    }
  }
}

// The q32k2 sink case: the same grouped-queries check as runCaseGeneric,
// with a per-head attention-sink bias bound — each row's softmax
// denominator gains exp(sink[global head]) with no K/V row contributing.
void runCaseSink(MetalBackend &backend, uint32_t lanes,
                 DraftAttentionShape shape,
                 const std::array<uint32_t, kLanes> &cacheLengths) {
  const uint32_t kvHeads = shape.kvHeads;
  const uint32_t headDim = shape.headDimension;
  const uint32_t qPerKv = shape.queryHeads / kvHeads;
  const uint32_t attention = shape.attentionSize;
  const uint32_t groupRows = qPerKv * kRows;
  const float scale = 1.0F / std::sqrt(static_cast<float>(headDim));
  Random random(0x5eed7100ULL + cacheLengths[0]);
  const uint64_t ringElements = uint64_t{kvHeads} * kRing * headDim;
  MetalBuffer queries = randomBfloat(
      backend, DraftAttention::plan(shape, lanes).workspace().groupedQueriesBytes / 2,
      random, "draft queries");
  std::vector<MetalBuffer> keys, values;
  const uint64_t tailElements = uint64_t{128} * headDim;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    keys.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                "draft keys"));
    values.push_back(randomBfloat(backend, ringElements + tailElements, random,
                                  "draft values"));
    for (const MetalBuffer &tensor : {keys.back(), values.back()})
      std::fill_n(static_cast<uint16_t *>(tensor.contents()) + ringElements,
                  tailElements, uint16_t{0x7FC0});
  }
  MetalBuffer queryKeys = randomBfloat(
      backend, uint64_t{lanes} * kvHeads * kRows * headDim, random,
      "draft query keys");
  MetalBuffer queryValues = randomBfloat(
      backend, uint64_t{lanes} * kvHeads * headDim * kRows, random,
      "draft query values");
  MetalBuffer sinks = randomBfloat(backend, shape.queryHeads, random,
                                   "draft attention sinks");
  const auto *sink = static_cast<const uint16_t *>(sinks.contents());
  std::vector<uint16_t> input(
      static_cast<const uint16_t *>(queries.contents()),
      static_cast<const uint16_t *>(queries.contents()) +
          uint64_t{lanes} * kRows * attention);

  CommandGraph graph;
  DraftAttention::addDecode(graph,
      {queries, keys, values, queryKeys, queryValues, sinks},
      std::span(cacheLengths).first(lanes), DraftAttention::plan(shape, lanes));
  const auto dispatches = graph.dispatches();
  // The head subtiles double each KV group's row-tile count.
  require(dispatches.size() == 2 &&
              dispatches[0].threadgroups.x == kvHeads * (kRows / 8) * 2 &&
              dispatches[1].threadgroups.x == kvHeads * (kRows / 8) * 2,
          "q32k2 draft attention dispatch missed its head subtiles");
  static_cast<void>(backend.submitCommand(dispatches));

  // Another head core's reduce declares no sink binding; the host rejects.
  CommandGraph foreign;
  const DraftAttentionShape gemma{
      2816, 0, 6144, 4096, 32, 8, 128, 0, kWindow,
      DraftHeadCore::Q32K8D128, DraftContextCore::Plain2816};
  rejects([&] {
    DraftAttention::addDecode(
        foreign,
        {queries, keys, values, queryKeys, queryValues, sinks},
        std::span(cacheLengths).first(lanes),
        DraftAttention::plan(gemma, lanes));
  });
  require(foreign.empty(), "a foreign head core accepted attention sinks");

  const auto *output = static_cast<const uint16_t *>(queries.contents());
  std::vector<float> reference(uint64_t{groupRows} * headDim);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    for (const uint32_t head : {0U, kvHeads - 1}) {
      const uint64_t queryOffset =
          uint64_t{lane} * kRows * attention + uint64_t{head} * groupRows * headDim;
      const uint32_t commonStart =
          cacheLengths[lane] >= kWindow - 1 ? cacheLengths[lane] - (kWindow - 1) : 0;
      const uint32_t oldCount = cacheLengths[lane] - commonStart;
      const uint16_t *qk = static_cast<const uint16_t *>(queryKeys.contents()) +
                           (uint64_t{lane} * kvHeads + head) * kRows * headDim;
      const uint16_t *qv = static_cast<const uint16_t *>(queryValues.contents()) +
                           (uint64_t{lane} * kvHeads + head) * headDim * kRows;
      const uint16_t *kk = static_cast<const uint16_t *>(keys[lane].contents()) +
                           uint64_t{head} * kRing * headDim;
      const uint16_t *vv = static_cast<const uint16_t *>(values[lane].contents()) +
                           uint64_t{head} * kRing * headDim;
      for (uint32_t row = 0; row < groupRows; ++row) {
        const uint32_t proposal = row % kRows;
        const uint32_t queryPosition = cacheLengths[lane] + proposal;
        const uint32_t rowStart =
            queryPosition >= kWindow - 1 ? queryPosition - (kWindow - 1) : 0;
        const uint32_t hiddenPrefix = rowStart - commonStart;
        const uint16_t *query = input.data() + queryOffset + uint64_t{row} * headDim;
        // The sink is a logit on the row's global query head.
        const double headSink =
            tuning::bf16ToFloat(sink[head * qPerKv + row / kRows]);
        std::vector<double> scores(oldCount + kRows, -INFINITY);
        double best = headSink;
        for (uint32_t key = 0; key < oldCount + kRows; ++key) {
          double score = -INFINITY;
          if (key >= oldCount) {
            const uint32_t current = key - oldCount;
            double dot = 0.0;
            for (uint32_t d = 0; d < headDim; ++d)
              dot += double(tuning::bf16ToFloat(query[d])) *
                     tuning::bf16ToFloat(qk[current * headDim + d]);
            score = dot * scale;
          } else if (key >= hiddenPrefix) {
            const uint32_t slot = (commonStart + key) % kRing;
            double dot = 0.0;
            for (uint32_t d = 0; d < headDim; ++d)
              dot += double(tuning::bf16ToFloat(query[d])) *
                     tuning::bf16ToFloat(kk[uint64_t{slot} * headDim + d]);
            score = dot * scale;
          }
          scores[key] = score;
          best = std::max(best, score);
        }
        double sum = std::exp(headSink - best);
        std::vector<double> accumulated(headDim, 0.0);
        for (uint32_t key = 0; key < oldCount + kRows; ++key) {
          if (scores[key] == -INFINITY)
            continue;
          const double probability = std::exp(scores[key] - best);
          sum += probability;
          for (uint32_t d = 0; d < headDim; ++d) {
            const float value =
                key >= oldCount
                    ? tuning::bf16ToFloat(qv[uint64_t{d} * kRows + key - oldCount])
                    : tuning::bf16ToFloat(vv[uint64_t{d} * kRing +
                                        (commonStart + key) % kRing]);
            accumulated[d] += probability * value;
          }
        }
        for (uint32_t d = 0; d < headDim; ++d)
          reference[uint64_t{row} * headDim + d] =
              static_cast<float>(accumulated[d] / sum);
      }
      for (uint64_t index = 0; index < reference.size(); ++index) {
        const uint32_t queryHead = uint32_t(index) / (kRows * headDim);
        const uint32_t remainder = uint32_t(index) % (kRows * headDim);
        const uint64_t rowMajor =
            uint64_t{lane} * kRows * attention +
            uint64_t{remainder / headDim} * attention +
            (uint64_t{head} * qPerKv + queryHead) * headDim +
            remainder % headDim;
        const float actual = tuning::bf16ToFloat(output[rowMajor]);
        const float expected = reference[index];
        if (!std::isfinite(actual) ||
            std::fabs(actual - expected) > 0.02F + 0.02F * std::fabs(expected)) {
          std::cerr << "sink lane " << lane << " head " << head
                    << " length " << cacheLengths[lane] << " row "
                    << index / headDim << " dim " << index % headDim << ": "
                    << actual << " vs " << expected << '\n';
          throw std::runtime_error("draft attention diverged from reference");
        }
      }
    }
  }
}

void planGeometry() {
  for (const auto shape : kShapes) {
    for (uint32_t lanes = 1; lanes <= kLanes; ++lanes) {
      const uint64_t rows = uint64_t{lanes} * kRows;
      const auto plan = DraftAttention::plan(shape, lanes);
      const auto workspace = plan.workspace();
      require(plan.lanes() == lanes && plan.shape() == shape &&
                  workspace.convolutionBytes == rows * shape.hiddenSize * 2 &&
                  workspace.qkvBytes == rows * 6144 * 2 &&
                  workspace.groupedQueriesBytes ==
                      rows * 4096 * 2 +
                          uint64_t{lanes} * kKvHeads * kSplits() * kPartialBytes &&
                  workspace.queryKeysBytes == rows * kKvHeads * kHeadDim * 2 &&
                  workspace.queryValuesBytes == rows * kKvHeads * kHeadDim * 2,
              "draft plan padded lanes or changed tensor storage");
    }
    rejects([&] { (void)DraftAttention::plan(shape, 0); });
    rejects([&] { (void)DraftAttention::plan(shape, 5); });
  }
  auto unsupported = kShapes[0];
  unsupported.queryHeads = 16;
  rejects([&] { (void)DraftAttention::plan(unsupported, 1); });
  rejects([&] { (void)DraftAttention::plan({}, 1); });
}

void fillDyadic(const MetalBuffer &buffer, uint32_t multiplier, uint32_t modulus) {
  auto *values = static_cast<uint16_t *>(buffer.contents());
  for (uint64_t i = 0; i < buffer.sizeBytes() / 2; ++i)
    values[i] = tuning::floatToBf16((int((i * multiplier) % modulus) - int(modulus / 2)) /
                        8.0F);
}

void surroundingPhases(MetalBackend &backend, DraftAttentionShape shape,
                       uint32_t lanes) {
  const auto plan = DraftAttention::plan(shape, lanes);
  const auto workspace = plan.workspace();
  const uint64_t rows = uint64_t{lanes} * kRows;
  auto allocate = [&](uint64_t bytes) {
    return backend.allocateBuffer(bytes, BufferStorage::Shared, "draft phases");
  };
  const auto input = allocate(workspace.convolutionBytes);
  const auto dynamic = allocate(rows * shape.dynamicSize * 2);
  const auto weights = allocate(uint64_t{4} * shape.hiddenSize * 2);
  const auto residual = allocate(workspace.convolutionBytes);
  const auto output = allocate(workspace.convolutionBytes);
  fillDyadic(input, 7, 23);
  fillDyadic(dynamic, 5, 17);
  fillDyadic(weights, 3, 13);
  fillDyadic(residual, 11, 19);
  const auto *in = static_cast<const uint16_t *>(input.contents());
  const auto *dyn = static_cast<const uint16_t *>(dynamic.contents());
  const auto *base = static_cast<const uint16_t *>(weights.contents());
  const auto *res = static_cast<const uint16_t *>(residual.contents());
  const uint32_t channelsPerGroup = 16;
  const uint32_t convolutionGroups = shape.hiddenSize / channelsPerGroup;

  Random random(0x5eed1234 + shape.hiddenSize + lanes);
  const auto qkv = randomBfloat(backend, workspace.qkvBytes / 2, random, "QKV");
  const auto queries = allocate(workspace.groupedQueriesBytes);
  const auto queryKeys = allocate(workspace.queryKeysBytes);
  const auto queryValues = allocate(workspace.queryValuesBytes);
  const auto queryNorm = allocate(kHeadDim * 2);
  const auto keyNorm = allocate(kHeadDim * 2);
  std::fill_n(static_cast<uint16_t *>(queryNorm.contents()), kHeadDim,
              tuning::floatToBf16(1));
  std::fill_n(static_cast<uint16_t *>(keyNorm.contents()), kHeadDim,
              tuning::floatToBf16(1));
  const auto ropeCos = allocate(rows * kHeadDim / 2 * sizeof(float));
  const auto ropeSin = allocate(rows * kHeadDim / 2 * sizeof(float));
  for (uint64_t i = 0; i < rows * kHeadDim / 2; ++i) {
    static_cast<float *>(ropeCos.contents())[i] = std::cos(float(i) * 0.01F);
    static_cast<float *>(ropeSin.contents())[i] = std::sin(float(i) * 0.01F);
  }
  std::vector<uint16_t> originalQkv(
      static_cast<const uint16_t *>(qkv.contents()),
      static_cast<const uint16_t *>(qkv.contents()) + workspace.qkvBytes / 2);
  for (const auto stage : {DraftConvolutionStage::Prepare,
                          DraftConvolutionStage::Residual}) {
    std::memset(output.contents(), 0xFF, output.sizeBytes());
    CommandGraph graph;
    DraftAttention::addConvolution(graph,
        {input, dynamic, weights, residual, output}, plan, stage);
    const bool finish = stage == DraftConvolutionStage::Residual;
    uint32_t params = 0;
    std::memcpy(&params, graph.dispatches()[0].bytes[0].data, sizeof(params));
    require(graph.dispatches()[0].threadgroups.x ==
                    ((uint64_t{kRows} * (shape.hiddenSize / 4) + 255) / 256) &&
                params == (finish ? 1U : 0U),
            "convolution dispatch does not cover each element once");
    static_cast<void>(backend.submitCommand(graph.dispatches()));
    const auto *actual = static_cast<const uint16_t *>(output.contents());
    const uint32_t kind = finish ? 1 : 0;
    for (uint64_t row = 0; row < rows; ++row) {
      for (uint32_t channel = 0; channel < shape.hiddenSize; ++channel) {
        const uint64_t index = row * shape.hiddenSize + channel;
        const uint32_t group = channel / channelsPerGroup;
        float value = tuning::bf16ToFloat(in[index]) *
            (tuning::bf16ToFloat(base[(kind * 2) * shape.hiddenSize + channel]) +
             tuning::bf16ToFloat(dyn[row * shape.dynamicSize +
                            (kind * 2) * convolutionGroups + group]));
        if (row % kRows != 0)
          value += tuning::bf16ToFloat(in[index - shape.hiddenSize]) *
              (tuning::bf16ToFloat(base[(kind * 2 + 1) * shape.hiddenSize + channel]) +
               tuning::bf16ToFloat(dyn[row * shape.dynamicSize +
                              (kind * 2 + 1) * convolutionGroups + group]));
        if (finish)
          value += tuning::bf16ToFloat(res[index]);
        require(actual[index] == tuning::floatToBf16(value),
                "draft convolution differed from exact CPU arithmetic");
      }
    }
  }

  CommandGraph graph;
  DraftAttention::addPrepare(graph,
      {qkv, queries, queryNorm, keyNorm, ropeCos, ropeSin, queryKeys,
       queryValues}, plan);
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  require(std::equal(originalQkv.begin(), originalQkv.end(),
                     static_cast<const uint16_t *>(qkv.contents())),
          "draft prepare wrote its QKV input");
  // Every query and key head RMS-normalized (unit norm weights), rounded to
  // bf16 and rotated, and every value head copied. A rotated value is within
  // an ulp of the fp64 rotation of the bf16-rounded norms plus an ulp of the
  // larger input, which covers fp32 rounding a norm to its other neighbour.
  constexpr uint32_t kPacked = 6144, kPairs = kHeadDim / 2;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < kRows; ++row) {
      const uint64_t laneRow = uint64_t{lane} * kRows + row;
      const uint16_t *packedRow = originalQkv.data() + laneRow * kPacked;
      for (uint32_t head = 0; head < shape.queryHeads + kKvHeads; ++head) {
        const bool query = head < shape.queryHeads;
        const uint32_t h = query ? head : head - shape.queryHeads;
        const uint16_t *source = packedRow + (query ? 0 : kAttention) + h * kHeadDim;
        const auto *prepared = static_cast<const uint16_t *>(
            (query ? queries : queryKeys).contents()) +
            ((uint64_t{lane} * (query ? shape.queryHeads : kKvHeads) + h) * kRows + row) * kHeadDim;
        double squares = 0;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          squares += double(tuning::bf16ToFloat(source[d])) * tuning::bf16ToFloat(source[d]);
        const double inverse = 1 / std::sqrt(squares / kHeadDim + 1e-6);
        for (uint32_t d = 0; d < kPairs; ++d) {
          const double first = tuning::bf16ToFloat(
              tuning::floatToBf16(float(tuning::bf16ToFloat(source[d]) * inverse)));
          const double second = tuning::bf16ToFloat(
              tuning::floatToBf16(float(tuning::bf16ToFloat(source[d + kPairs]) * inverse)));
          const double c = static_cast<const float *>(ropeCos.contents())[laneRow * kPairs + d];
          const double s = static_cast<const float *>(ropeSin.contents())[laneRow * kPairs + d];
          const double rotated[2] = {first * c - second * s, second * c + first * s};
          for (uint32_t half = 0; half < 2; ++half)
            require(std::fabs(tuning::bf16ToFloat(prepared[d + half * kPairs]) - rotated[half]) <=
                        tuning::ulpBf16(float(rotated[half])) +
                            tuning::ulpBf16(float(std::max(std::fabs(first), std::fabs(second)))),
                    "draft prepare differs from the fp64 norm and rotation");
        }
        if (!query)
          for (uint32_t d = 0; d < kHeadDim; ++d)
            require(static_cast<const uint16_t *>(queryValues.contents())
                            [((uint64_t{lane} * kKvHeads + h) * kHeadDim + d) * kRows + row] ==
                        packedRow[kAttention + kKvHeads * kHeadDim + h * kHeadDim + d],
                    "draft prepare value copy differs");
      }
    }
  CommandGraph invalid;
  const auto shortBuffer = backend.view(output, 0, output.sizeBytes() - 2);
  rejects([&] {
    DraftAttention::addConvolution(invalid,
        {input, dynamic, weights, residual, shortBuffer}, plan,
        DraftConvolutionStage::Prepare);
  });
  rejects([&] {
    DraftAttention::addPrepare(invalid,
        {qkv, queries, queryNorm, keyNorm, ropeCos, ropeSin, {}, queryValues},
        plan);
  });
  const std::array<MetalBuffer, kLanes> emptyRings{};
  const std::array<uint32_t, kLanes> lengths{};
  rejects([&] {
    DraftAttention::addDecode(invalid,
        {queries, emptyRings, emptyRings, queryKeys, queryValues, {}},
        std::span(lengths).first(lanes), plan);
  });
  require(invalid.empty(), "invalid draft request partially encoded a graph");
}

// The context writers against a CPU ring: a row's key is RMS-normalized,
// scaled by the key norm and rotated, its value copied, into slot
// position % capacity of each KV head's ring (keys [head][slot][dim], values
// [head][dim][slot]); every other slot keeps its bits. The prefill writes
// its rows from a start position, the commit each lane's retained verify
// rows (at most eight). The buffers hold exactly what the writers read, and
// the host rejects a buffer below its rows.
void contextWriters(MetalBackend &backend, DraftAttentionShape shape) {
  // A context row holds its keys, then its values.
  constexpr uint32_t kRowWidth = 2048, kKeyColumn = 0, kValueColumn = 1024;
  constexpr uint16_t kUntouched = 0xC2C2;
  const uint64_t ringElements = uint64_t{kKvHeads} * kRing * kHeadDim;
  Random random(0xc0de0000ULL + shape.hiddenSize);
  const MetalBuffer keyNorm =
      randomBfloat(backend, kHeadDim, random, "draft key norm");
  const auto *norm = static_cast<const uint16_t *>(keyNorm.contents());
  const auto ring = [&] {
    MetalBuffer buffer = backend.allocateBuffer(
        ringElements * 2, BufferStorage::Shared, "draft ring");
    std::fill_n(static_cast<uint16_t *>(buffer.contents()), ringElements,
                kUntouched);
    return buffer;
  };
  const auto table = [&](uint64_t rows, bool sine) {
    MetalBuffer buffer =
        backend.allocateBuffer(rows * kHeadDim / 2 * sizeof(float),
                               BufferStorage::Shared, "draft rope");
    for (uint64_t i = 0; i < rows * kHeadDim / 2; ++i)
      static_cast<float *>(buffer.contents())[i] =
          sine ? std::sin(float(i) * 0.37F) : std::cos(float(i) * 0.37F);
    return buffer;
  };
  // Compares one lane's rings with `rows` rows of `kv` and the RoPE tables
  // written from `start` on.
  const auto check = [&](const MetalBuffer &keys, const MetalBuffer &values,
                         const uint16_t *kv, const float *cosines,
                         const float *sines, uint32_t rows, uint32_t start) {
    std::vector<uint16_t> wantValues(ringElements, kUntouched);
    std::vector<float> wantKeys(ringElements, NAN);
    for (uint32_t row = 0; row < rows; ++row) {
      const uint32_t slot = (start + row) % kRing;
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        const uint16_t *key =
            kv + uint64_t{row} * kRowWidth + kKeyColumn + head * kHeadDim;
        const uint16_t *value =
            kv + uint64_t{row} * kRowWidth + kValueColumn + head * kHeadDim;
        float square = 0.0F;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          square += tuning::bf16ToFloat(key[d]) * tuning::bf16ToFloat(key[d]);
        const float inverse = 1.0F / std::sqrt(square / kHeadDim + 1e-6F);
        std::array<float, kHeadDim> normalized;
        for (uint32_t d = 0; d < kHeadDim; ++d)
          normalized[d] = tuning::bf16ToFloat(
              tuning::floatToBf16(tuning::bf16ToFloat(key[d]) * inverse *
                                  tuning::bf16ToFloat(norm[d])));
        float *out =
            wantKeys.data() + (uint64_t{head} * kRing + slot) * kHeadDim;
        for (uint32_t d = 0; d < kHeadDim / 2; ++d) {
          const float c = cosines[uint64_t{row} * kHeadDim / 2 + d],
                      s = sines[uint64_t{row} * kHeadDim / 2 + d];
          out[d] = normalized[d] * c - normalized[d + kHeadDim / 2] * s;
          out[d + kHeadDim / 2] =
              normalized[d + kHeadDim / 2] * c + normalized[d] * s;
        }
        for (uint32_t d = 0; d < kHeadDim; ++d)
          wantValues[(uint64_t{head} * kHeadDim + d) * kRing + slot] =
              value[d];
      }
    }
    const auto *gotKeys = static_cast<const uint16_t *>(keys.contents());
    const auto *gotValues = static_cast<const uint16_t *>(values.contents());
    for (uint64_t i = 0; i < ringElements; ++i) {
      const float expected = wantKeys[i],
                  actual = tuning::bf16ToFloat(gotKeys[i]);
      require(gotValues[i] == wantValues[i] &&
                  (std::isnan(expected)
                       ? gotKeys[i] == kUntouched
                       : std::fabs(actual - expected) <=
                             0.02F + 0.02F * std::fabs(expected)),
              "draft context writer diverged from the CPU ring");
    }
  };

  const auto shadowRing = [&](uint32_t lanes) {
    MetalBuffer buffer = backend.allocateBuffer(
        uint64_t{lanes} * ringElements * 2, BufferStorage::Shared,
        "draft ANE shadow ring");
    std::fill_n(static_cast<uint16_t *>(buffer.contents()),
                uint64_t{lanes} * ringElements, kUntouched);
    return buffer;
  };
  // The shadow conversion is dtype-only at every written ring element and
  // leaves every unwritten element untouched. `counts` are the commit's raw
  // retained counts; the kernel clamps them to the packed row stride.
  const auto checkShadow = [&](std::span<const MetalBuffer> keyRings,
                               std::span<const MetalBuffer> valueRings,
                               const MetalBuffer &shadowKeys,
                               const MetalBuffer &shadowValues,
                               std::span<const uint32_t> starts,
                               std::span<const uint32_t> counts,
                               uint32_t rowLimit) {
    const uint32_t lanes = static_cast<uint32_t>(starts.size());
    require(keyRings.size() >= lanes && valueRings.size() >= lanes &&
                counts.size() >= lanes,
            "shadow reference geometry is incomplete");
    // K and V mark their layouts independently below.
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t rows = std::min(counts[lane], rowLimit);
      const auto *keys = static_cast<const uint16_t *>(keyRings[lane].contents());
      const auto *values = static_cast<const uint16_t *>(valueRings[lane].contents());
      auto *outKeys = static_cast<uint16_t *>(shadowKeys.contents()) +
                      uint64_t{lane} * ringElements;
      auto *outValues = static_cast<uint16_t *>(shadowValues.contents()) +
                        uint64_t{lane} * ringElements;
      for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t slot = (starts[lane] + row) % kRing;
        for (uint32_t head = 0; head < kKvHeads; ++head) {
          for (uint32_t d = 0; d < kHeadDim; ++d) {
            const uint64_t keyIndex =
                (uint64_t{head} * kRing + slot) * kHeadDim + d;
            const uint64_t valueIndex =
                (uint64_t{head} * kHeadDim + d) * kRing + slot;
            require(outKeys[keyIndex] ==
                        fp16Bits(tuning::bf16ToFloat(keys[keyIndex])),
                    "ANE key shadow differs from its bf16 ring");
            require(outValues[valueIndex] ==
                        fp16Bits(tuning::bf16ToFloat(values[valueIndex])),
                    "ANE value shadow differs from its bf16 ring");
          }
        }
      }
    }
    const auto *outKeys = static_cast<const uint16_t *>(shadowKeys.contents());
    const auto *outValues = static_cast<const uint16_t *>(shadowValues.contents());
    // Unwritten slots keep their sentinel. Track K and V independently
    // because their layouts map one row to different element indexes.
    std::vector<bool> writtenKeys(uint64_t{lanes} * ringElements, false),
        writtenValues(uint64_t{lanes} * ringElements, false);
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t rows = std::min(counts[lane], rowLimit);
      for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t slot = (starts[lane] + row) % kRing;
        for (uint32_t head = 0; head < kKvHeads; ++head) {
          for (uint32_t d = 0; d < kHeadDim; ++d) {
            writtenKeys[uint64_t{lane} * ringElements +
                        (uint64_t{head} * kRing + slot) * kHeadDim + d] = true;
            writtenValues[uint64_t{lane} * ringElements +
                          (uint64_t{head} * kHeadDim + d) * kRing + slot] = true;
          }
        }
      }
    }
    for (uint64_t index = 0; index < uint64_t{lanes} * ringElements; ++index) {
      require(writtenKeys[index] || outKeys[index] == kUntouched,
              "ANE key shadow wrote an uncommitted slot");
      if (!(writtenValues[index] || outValues[index] == kUntouched)) {
        const uint64_t local = index % ringElements;
        std::cerr << "value shadow lane " << index / ringElements
                  << " head " << local / (kHeadDim * kRing)
                  << " dim " << (local / kRing) % kHeadDim
                  << " slot " << local % kRing << " actual 0x" << std::hex
                  << outValues[index] << std::dec << '\n';
      }
      require(writtenValues[index] || outValues[index] == kUntouched,
              "ANE value shadow wrote an uncommitted slot");
    }
  };

  // Prefill: 37 rows from position 6130 (slot 2034), across the ring's end.
  constexpr uint32_t kTokens = 37, kStart = 6130;
  const MetalBuffer kv = randomBfloat(backend, uint64_t{kTokens} * kRowWidth,
                                      random, "draft context kv");
  const MetalBuffer ropeCos = table(kTokens, false),
                    ropeSin = table(kTokens, true);
  const MetalBuffer keys = ring(), values = ring();
  CommandGraph prefill;
  DraftAttention::addContextPrefill(prefill, kv, keyNorm, ropeCos, ropeSin,
                                    keys, values, kTokens, kStart, shape);
  static_cast<void>(backend.submitCommand(prefill.dispatches()));
  check(keys, values, static_cast<const uint16_t *>(kv.contents()),
        static_cast<const float *>(ropeCos.contents()),
        static_cast<const float *>(ropeSin.contents()), kTokens, kStart);
  const MetalBuffer prefillShadowKeys = shadowRing(1),
                    prefillShadowValues = shadowRing(1);
  CommandGraph prefillShadow;
  DraftAttention::addAneShadowPrefill(
      prefillShadow, keys, values, prefillShadowKeys, prefillShadowValues,
      kTokens, kStart, shape, kRing);
  static_cast<void>(backend.submitCommand(prefillShadow.dispatches()));
  {
    const std::array<MetalBuffer, 1> keyRings{keys}, valueRings{values};
    const std::array<uint32_t, 1> starts{kStart}, counts{kTokens};
    checkShadow(keyRings, valueRings, prefillShadowKeys, prefillShadowValues,
                starts, counts, UINT32_MAX);
  }

  // Commit: three lanes retaining 8, 3 and (clamped) 8 of their verify rows.
  constexpr uint32_t kCommitLanes = 3;
  const std::array<uint32_t, kCommitLanes> starts{2044, 0, 4101};
  const uint32_t retained[kCommitLanes] = {8, 3, 12};
  const MetalBuffer laneKv =
      randomBfloat(backend, uint64_t{kCommitLanes} * kRows * kRowWidth, random,
                   "draft lane kv");
  const MetalBuffer laneCos = table(kCommitLanes * kRows, false),
                    laneSin = table(kCommitLanes * kRows, true);
  MetalBuffer retainedCounts = backend.allocateBuffer(
      sizeof(retained), BufferStorage::Shared, "draft retained counts");
  std::memcpy(retainedCounts.contents(), retained, sizeof(retained));
  std::array<MetalBuffer, kLanes> laneKeys, laneValues;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    laneKeys[lane] = lane < kCommitLanes ? ring() : laneKeys[0];
    laneValues[lane] = lane < kCommitLanes ? ring() : laneValues[0];
  }
  CommandGraph commit;
  DraftAttention::addContextCommit(commit, laneKv, keyNorm, laneCos, laneSin,
                                   laneKeys, laneValues, retainedCounts, starts,
                                   shape);
  static_cast<void>(backend.submitCommand(commit.dispatches()));
  for (uint32_t lane = 0; lane < kCommitLanes; ++lane)
    check(laneKeys[lane], laneValues[lane],
          static_cast<const uint16_t *>(laneKv.contents()) +
              uint64_t{lane} * kRows * kRowWidth,
          static_cast<const float *>(laneCos.contents()) +
              uint64_t{lane} * kRows * kHeadDim / 2,
          static_cast<const float *>(laneSin.contents()) +
              uint64_t{lane} * kRows * kHeadDim / 2,
          std::min(retained[lane], kRows), starts[lane]);
  const MetalBuffer shadowKeys = shadowRing(kCommitLanes),
                    shadowValues = shadowRing(kCommitLanes);
  CommandGraph shadow;
  DraftAttention::addAneShadowCommit(shadow, laneKeys, laneValues, shadowKeys,
                                     shadowValues, retainedCounts, starts,
                                     shape, kRing);
  static_cast<void>(backend.submitCommand(shadow.dispatches()));
  checkShadow(std::span<const MetalBuffer>(laneKeys).first(kCommitLanes),
              std::span<const MetalBuffer>(laneValues).first(kCommitLanes),
              shadowKeys, shadowValues, starts,
              std::span<const uint32_t>(retained, kCommitLanes), kRows);

  const auto shorter = [&](const MetalBuffer &buffer) {
    return backend.view(buffer, 0, buffer.sizeBytes() - 2);
  };
  CommandGraph invalid;
  const auto prefillWith = [&](const MetalBuffer &q, const MetalBuffer &sines,
                               const MetalBuffer &k) {
    DraftAttention::addContextPrefill(invalid, q, keyNorm, ropeCos, sines, k,
                                      values, kTokens, kStart, shape);
  };
  rejects([&] { prefillWith(kv, ropeSin, shorter(keys)); });
  rejects([&] { prefillWith(shorter(kv), ropeSin, keys); });
  rejects([&] { prefillWith(kv, shorter(ropeSin), keys); });
  // The last lane's values ring.
  const MetalBuffer lastRing = laneValues[kCommitLanes - 1];
  const auto commitWith = [&](const MetalBuffer &q, const MetalBuffer &counts,
                              const MetalBuffer &last) {
    std::array<MetalBuffer, kLanes> rings = laneValues;
    rings[kCommitLanes - 1] = last;
    DraftAttention::addContextCommit(invalid, q, keyNorm, laneCos, laneSin,
                                     laneKeys, rings, counts, starts, shape);
  };
  rejects([&] { commitWith(laneKv, retainedCounts, shorter(lastRing)); });
  rejects([&] { commitWith(shorter(laneKv), retainedCounts, lastRing); });
  rejects([&] { commitWith(laneKv, shorter(retainedCounts), lastRing); });
  // The start positions name the lanes: none, or more than a batch, commit
  // nothing.
  const std::array<uint32_t, kLanes + 1> overfull{};
  for (const std::span<const uint32_t> positions :
       {std::span<const uint32_t>(), std::span<const uint32_t>(overfull)})
    rejects([&] {
      DraftAttention::addContextCommit(invalid, laneKv, keyNorm, laneCos,
                                       laneSin, laneKeys, laneValues,
                                       retainedCounts, positions, shape);
    });
  require(invalid.empty(),
          "invalid draft context write partially encoded a graph");
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: draft-attention METALLIB");
    planGeometry();
    MetalBackend backend(argv[1]);
    for (const auto shape : kShapes) {
      for (uint32_t lanes = 1; lanes <= kLanes; ++lanes)
        surroundingPhases(backend, shape, lanes);
      contextWriters(backend, shape);
      runCase(backend, 1, shape, {0, 0, 0, 0});
      runCase(backend, 2, shape, {2048, 2047, 0, 0});
      runCase(backend, 3, shape, {2100, 4094, 6143, 0});
      runCase(backend, 4, shape, {262137, 4094, 500, 6143});
      runCase(backend, 4, shape, {512, 513, 1024, 1536});
      runCase(backend, 4, shape, {2046, 2049, 4095, 4096});
      runCase(backend, 2, shape, {8191, 262144, 0, 0});
      runCase(backend, 1, shape, {512, 0, 0, 0}, 8);
      runCase(backend, 2, shape, {512, 513, 0, 0}, 8);
      runCase(backend, 4, shape, {262137, 4094, 500, 6143}, 8);
      // The DSpline layers' causal block attention: block keys masked past
      // each row's own position, context keys unmasked within the window —
      // over an empty ring, a short prefix, a wrap and a full window.
      runCase(backend, 1, shape, {0, 0, 0, 0}, kRows, true);
      runCase(backend, 1, shape, {81, 0, 0, 0}, kRows, true);
      runCase(backend, 2, shape, {2048, 2047, 0, 0}, kRows, true);
      runCase(backend, 4, shape, {262137, 4094, 500, 6143}, kRows, true);
      runCase(backend, 4, shape, {2046, 2049, 4095, 4096}, kRows, true);
      runCase(backend, 1, shape, {512, 0, 0, 0}, 8, true);
    }
    // The Gemma 4 DFlash draft geometry: a plain draft (no convolutions) of
    // hidden 2816 over the shared 32x8x128 head pattern.
    const DraftAttentionShape gemma{
        2816, 0, 6144, 4096, 32, 8, 128, 0, kWindow,
        DraftHeadCore::Q32K8D128, DraftContextCore::Plain2816};
    runCaseGeneric(backend, 1, gemma, {58, 0, 0, 0});
    runCaseGeneric(backend, 2, gemma, {2048, 2047, 0, 0});
    runCaseGeneric(backend, 4, gemma, {512, 513, 1024, 1536});
    contextWriters(backend, gemma);
    // The MiniCPM5 DSpark geometry: 16 query heads over 2 KV heads of 128.
    const DraftAttentionShape dense{
        2048, 0, 2560, 2048, 16, 2, 128, 0, kWindow,
        DraftHeadCore::Q16K2D128, DraftContextCore::Plain2048};
    runCaseGeneric(backend, 1, dense, {58, 0, 0, 0});
    runCaseGeneric(backend, 2, dense, {2048, 2047, 0, 0});
    runCaseGeneric(backend, 4, dense, {512, 513, 1024, 1536});
    // The MiniCPM-V 4.7 DSpark geometry: 8 query heads over 2 KV heads of
    // 256 — the _q8k2d256 cores' split-phase attention.
    const DraftAttentionShape minicpm{
        2048, 0, 3072, 2048, 8, 2, 256, 0, kWindow,
        DraftHeadCore::Q8K2D256, DraftContextCore::Plain2048};
    runCaseGeneric(backend, 1, minicpm, {58, 0, 0, 0});
    runCaseGeneric(backend, 2, minicpm, {2048, 2047, 0, 0});
    runCaseGeneric(backend, 4, minicpm, {512, 513, 1024, 1536});
    // The Nemotron-3.5-Lightning DSpark geometry: 32 query heads over 2 KV
    // heads of 128 — two M=64 head subtiles per KV group — and the
    // per-head attention-sink bias of its checkpoint.
    const DraftAttentionShape nemotron{
        2688, 0, 4608, 4096, 32, 2, 128, 0, kWindow,
        DraftHeadCore::Q32K2D128, DraftContextCore::Plain2688};
    runCaseGeneric(backend, 1, nemotron, {58, 0, 0, 0});
    runCaseSink(backend, 1, nemotron, {58, 0, 0, 0});
    runCaseSink(backend, 2, nemotron, {2048, 2047, 0, 0});
    runCaseSink(backend, 4, nemotron, {512, 513, 1024, 1536});
    runCaseSink(backend, 4, nemotron, {0, 0, 0, 0});
    std::cout << "draft_attention_metal_test: PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "draft_attention_metal_test: FAIL: " << error.what() << '\n';
    return 1;
  }
}
