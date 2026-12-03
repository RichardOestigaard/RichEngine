// Kernel-level A/B bench of the QSA block-indexer decode scan
// (block_indexer_score + block_indexer_select). The harness owns one synthetic
// paged block index and dispatches the two kernels directly through Metal, so
// both metallib arms read exactly the same input pages. Repetitions are
// interleaved between arms. Outputs are compared as bytes: both the raw fp32
// score scratch and the final selection bitmaps.
//
// usage: qsa-indexer-bench NEWLIB OLDLIB [--history N] [--rows N] [--repeat N]
//        [--new-score NAME] [--old-score NAME] [--new-select NAME] [--old-select NAME]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/abi/BlockIndexer.h"
#include "metal/abi/KvExtent.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t kLanes = 4;
constexpr uint32_t kDimension = BLOCK_INDEXER_DIMENSION;
constexpr uint32_t kHeads = BLOCK_INDEXER_HEADS;
constexpr uint32_t kBlockTokens = BLOCK_INDEXER_BLOCK;
constexpr uint32_t kPageTokens = RICHENGINE_TARGET_KV_BLOCK_TOKENS;
constexpr uint32_t kPageBlocks = kPageTokens / kBlockTokens;
constexpr uint32_t kKeyBytes = kDimension * sizeof(uint16_t);
constexpr uint32_t kTopBlocks = 512;
constexpr uint32_t kExtentPages = 256;

static_assert(kLanes <= RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "the bench uses the production lane count");

id<MTLBuffer> makeBuffer(id<MTLDevice> device, uint64_t bytes) {
  id<MTLBuffer> result =
      [device newBufferWithLength:std::max<uint64_t>(bytes, 1)
                          options:MTLResourceStorageModeShared];
  if (!result) throw std::runtime_error("Metal buffer allocation failed");
  std::memset(result.contents, 0, bytes);
  return result;
}

uint16_t bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return uint16_t(bits >> 16);
}

uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

float uniformSigned(uint64_t seed) {
  const uint64_t bits = mix64(seed) >> 40; // 24 bits
  return float(bits) * (1.0f / 8388608.0f) - 1.0f;
}

float heavyScale(uint32_t lane, uint32_t block) {
  const uint64_t h = mix64(uint64_t(lane) * 0x100000001b3ull ^ block);
  // A deterministic log-spread magnitude distribution: most pooled keys are
  // small, a minority dominate the top-k selection. No ties are engineered.
  const int exponentBucket = int(h % 29) - 14;
  return std::ldexp(1.0f, exponentBucket / 2) * (1.0f + float((h >> 8) & 0xff) / 512.0f);
}

uint64_t fingerprint(const void *contents, uint64_t bytes) {
  const auto *p = static_cast<const uint8_t *>(contents);
  uint64_t hash = 14695981039346656037ull;
  for (uint64_t i = 0; i < bytes; ++i) {
    hash ^= p[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

double median(std::vector<double> values) {
  if (values.empty()) throw std::runtime_error("empty timing median");
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

struct Options {
  std::string newLibrary;
  std::string oldLibrary;
  uint32_t history = 32768;
  uint32_t rows = 16;
  uint32_t repeat = 9;
  uint32_t inner = 8;
  std::string newScore = "block_indexer_score";
  std::string oldScore = "block_indexer_score";
  std::string newSelect = "block_indexer_select";
  std::string oldSelect = "block_indexer_select";
  uint32_t newScoreRows = BLOCK_INDEXER_SCORE_ROWS;
  uint32_t oldScoreRows = BLOCK_INDEXER_SCORE_ROWS;
  uint32_t newScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
  uint32_t oldScoreBlocks = BLOCK_INDEXER_SCORE_BLOCKS;
  uint32_t newScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
  uint32_t oldScoreThreads = BLOCK_INDEXER_SCORE_THREADS;
  uint32_t newSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
  uint32_t oldSelectThreads = BLOCK_INDEXER_SELECT_THREADS;
};

struct LaneIndex {
  std::vector<id<MTLBuffer>> extents;
  id<MTLBuffer> table;
};

struct Case {
  std::vector<LaneIndex> lanes;
  id<MTLBuffer> queries;
  BlockIndexerParams params{};
  uint32_t rows = 0;
  uint32_t maxComplete = 0;
  uint32_t pages = 0;
  uint32_t scoreStride = 0;
  uint32_t maskWords = 0;
};

struct Arm {
  id<MTLComputePipelineState> scorePipeline;
  id<MTLComputePipelineState> selectPipeline;
  id<MTLBuffer> scores;
  id<MTLBuffer> mask;
  MTLSize scoreGroups{};
  MTLSize scoreThreads{};
  MTLSize selectGroups{};
  MTLSize selectThreads{};
};

struct Result {
  double scoreMs = 0.0;
  double selectMs = 0.0;
  double fusedMs = 0.0;
  uint64_t scoreFingerprint = 0;
  uint64_t maskFingerprint = 0;
  std::vector<uint8_t> scoreBytes;
  std::vector<uint8_t> maskBytes;
};

id<MTLLibrary> loadLibrary(id<MTLDevice> device, const std::string &path) {
  NSError *error = nil;
  NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
  id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
  if (!library) {
    std::string message = "unable to load metallib " + path;
    if (error) {
      message += ": ";
      message += error.localizedDescription.UTF8String;
    }
    throw std::runtime_error(message);
  }
  return library;
}

id<MTLComputePipelineState> makePipeline(id<MTLDevice> device,
                                         id<MTLLibrary> library,
                                         const std::string &name) {
  id<MTLFunction> function =
      [library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
  if (!function) throw std::runtime_error("missing Metal kernel: " + name);
  NSError *error = nil;
  id<MTLComputePipelineState> result =
      [device newComputePipelineStateWithFunction:function error:&error];
  if (!result) {
    std::string message = "unable to create Metal pipeline " + name;
    if (error) {
      message += ": ";
      message += error.localizedDescription.UTF8String;
    }
    throw std::runtime_error(message);
  }
  return result;
}

// Fills one lane's shuffled paged index. The pooled-key plane begins at byte
// zero of every extent in this synthetic layout (params.index_offset = 0).
LaneIndex makeIndex(id<MTLDevice> device, uint32_t lane, uint32_t pages) {
  LaneIndex result;
  const uint32_t extentCount = (pages + kExtentPages - 1) / kExtentPages;
  const uint64_t extentBytes = uint64_t{kExtentPages} * kPageBlocks * kKeyBytes;
  result.extents.reserve(extentCount);
  for (uint32_t extent = 0; extent < extentCount; ++extent) {
    result.extents.push_back(makeBuffer(device, extentBytes));
    if (result.extents.back().gpuAddress & RICHENGINE_KV_PAGE_INDEX_MASK)
      throw std::runtime_error("Metal extent allocation is not KV-entry aligned");
  }
  result.table = makeBuffer(device, uint64_t{pages} * sizeof(RichKvPage));

  std::vector<uint32_t> permutation(extentCount * kExtentPages);
  for (uint32_t i = 0; i < permutation.size(); ++i) permutation[i] = i;
  // A deterministic Fisher-Yates shuffle spreads logical pages over extents.
  for (uint32_t i = uint32_t(permutation.size()) - 1; i; --i) {
    const uint32_t j = uint32_t(mix64((uint64_t(lane) << 32) ^ i) % (i + 1));
    std::swap(permutation[i], permutation[j]);
  }

  auto *entries = static_cast<RichKvPage *>(result.table.contents);
  for (uint32_t logical = 0; logical < pages; ++logical) {
    const uint32_t physical = permutation[logical];
    const uint32_t extent = physical / kExtentPages;
    const uint32_t index = physical % kExtentPages;
    entries[logical] = richengine_kv_page_entry(result.extents[extent].gpuAddress, index);
    auto *dst = reinterpret_cast<uint16_t *>(
        static_cast<uint8_t *>(result.extents[extent].contents) +
        uint64_t{index} * kPageBlocks * kKeyBytes);
    for (uint32_t inPage = 0; inPage < kPageBlocks; ++inPage) {
      const uint32_t block = logical * kPageBlocks + inPage;
      const float scale = heavyScale(lane, block);
      for (uint32_t dim = 0; dim < kDimension; ++dim) {
        const uint64_t seed = (uint64_t(lane) << 48) ^ (uint64_t(block) << 16) ^ dim;
        dst[inPage * kDimension + dim] = bf16(uniformSigned(seed) * scale);
      }
    }
  }
  return result;
}

Case makeCase(id<MTLDevice> device, const Options &options) {
  Case result;
  result.rows = options.rows;
  std::array<uint32_t, kLanes> first{};
  uint32_t maxFirst = 0;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    // Small lane stagger exposes the row/tail masking edges without changing
    // the bulk history scaling.
    first[lane] = options.history + lane * 3;
    maxFirst = std::max(maxFirst, first[lane]);
  }
  result.maxComplete = (maxFirst + result.rows) / kBlockTokens;
  result.pages = (result.maxComplete + kPageBlocks - 1) / kPageBlocks;
  result.scoreStride = result.maxComplete + kPageBlocks;
  result.maskWords = (result.maxComplete + BLOCK_INDEXER_TILE_SLACK + 32 + 31) / 32;

  result.lanes.reserve(kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    result.lanes.push_back(makeIndex(device, lane, result.pages));

  result.queries = makeBuffer(device,
                              uint64_t{kLanes} * result.rows * kHeads * kDimension * sizeof(uint16_t));
  auto *q = static_cast<uint16_t *>(result.queries.contents);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    for (uint32_t row = 0; row < result.rows; ++row)
      for (uint32_t head = 0; head < kHeads; ++head)
        for (uint32_t dim = 0; dim < kDimension; ++dim) {
          const uint64_t element =
              ((uint64_t{lane} * result.rows + row) * kHeads + head) * kDimension + dim;
          const uint64_t seed = 0x515a0000ull ^ (uint64_t(lane) << 42) ^
                                (uint64_t(row) << 24) ^ (uint64_t(head) << 12) ^ dim;
          q[element] = bf16(uniformSigned(seed) * 0.75f);
        }

  result.params.lanes = kLanes;
  result.params.rows = result.rows;
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    result.params.first_position[lane] = first[lane];
  result.params.lane_records = 0;
  result.params.row_offset = 0;
  result.params.top_blocks = kTopBlocks;
  result.params.mask_words = result.maskWords;
  result.params.score_stride = result.scoreStride;
  result.params.index_offset = 0;
  result.params.rope_scale = 0.0f;
  return result;
}

Arm prepareArm(id<MTLDevice> device, id<MTLLibrary> library, const Case &data,
               const std::string &scoreName, const std::string &selectName,
               uint32_t scoreRows, uint32_t scoreBlocks, uint32_t scoreThreads,
               uint32_t selectThreads) {
  Arm arm;
  arm.scorePipeline = makePipeline(device, library, scoreName);
  arm.selectPipeline = makePipeline(device, library, selectName);
  arm.scores = makeBuffer(device, uint64_t{kLanes} * data.rows * data.scoreStride * sizeof(float));
  arm.mask = makeBuffer(device, uint64_t{kLanes} * data.rows * data.maskWords * sizeof(uint32_t));
  arm.scoreGroups = MTLSizeMake((data.maxComplete + scoreBlocks - 1) / scoreBlocks,
                                (data.rows + scoreRows - 1) / scoreRows,
                                kLanes);
  arm.scoreThreads = MTLSizeMake(scoreThreads, 1, 1);
  arm.selectGroups = MTLSizeMake(data.rows, kLanes, 1);
  arm.selectThreads = MTLSizeMake(selectThreads, 1, 1);
  return arm;
}

void encodeScore(id<MTLComputeCommandEncoder> encoder, const Arm &arm, const Case &data) {
  [encoder setComputePipelineState:arm.scorePipeline];
  [encoder setBuffer:arm.scores offset:0 atIndex:1 + RICHENGINE_MAXIMUM_BATCH_WIDTH];
  [encoder setBuffer:data.queries offset:0 atIndex:0];
  for (uint32_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane) {
    const uint32_t use = std::min(lane, kLanes - 1);
    [encoder setBuffer:data.lanes[use].table offset:0 atIndex:1 + lane];
  }
  [encoder setBytes:&data.params length:sizeof(data.params)
            atIndex:2 + RICHENGINE_MAXIMUM_BATCH_WIDTH];
  [encoder dispatchThreadgroups:arm.scoreGroups threadsPerThreadgroup:arm.scoreThreads];
}

void encodeSelect(id<MTLComputeCommandEncoder> encoder, const Arm &arm, const Case &data) {
  [encoder setComputePipelineState:arm.selectPipeline];
  [encoder setBuffer:arm.scores offset:0 atIndex:0];
  [encoder setBuffer:arm.mask offset:0 atIndex:1];
  [encoder setBytes:&data.params length:sizeof(data.params) atIndex:2];
  [encoder dispatchThreadgroups:arm.selectGroups threadsPerThreadgroup:arm.selectThreads];
}

enum class Part { Score, Select, Chain };

double submitOne(id<MTLCommandQueue> queue, const Arm &arm, const Case &data, Part part,
                 uint32_t inner) {
  @autoreleasepool {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    for (uint32_t iteration = 0; iteration < inner; ++iteration) {
      if (part == Part::Score || part == Part::Chain) encodeScore(encoder, arm, data);
      if (part == Part::Select || part == Part::Chain) encodeSelect(encoder, arm, data);
    }
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
      std::string message = "Metal command failed";
      if (command.error) {
        message += ": ";
        message += command.error.localizedDescription.UTF8String;
      }
      throw std::runtime_error(message);
    }
    const double seconds = command.GPUEndTime - command.GPUStartTime;
    if (!std::isfinite(seconds) || seconds < 0.0)
      throw std::runtime_error("Metal command returned no valid GPU interval");
    return seconds * 1000.0 / inner;
  }
}

Result snapshot(const Arm &arm) {
  Result result;
  result.scoreBytes.resize(arm.scores.length);
  result.maskBytes.resize(arm.mask.length);
  std::memcpy(result.scoreBytes.data(), arm.scores.contents, arm.scores.length);
  std::memcpy(result.maskBytes.data(), arm.mask.contents, arm.mask.length);
  result.scoreFingerprint = fingerprint(result.scoreBytes.data(), result.scoreBytes.size());
  result.maskFingerprint = fingerprint(result.maskBytes.data(), result.maskBytes.size());
  return result;
}

void printHex(const char *label, uint64_t value) {
  char hex[32];
  std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(value));
  std::cout << label << ' ' << hex;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::cerr << "usage: qsa-indexer-bench NEWLIB OLDLIB [--history N] [--rows N] "
                     "[--repeat N] [--new-score NAME] [--old-score NAME] "
                     "[--new-select NAME] [--old-select NAME] "
                     "[--new-score-rows N] [--new-score-blocks N] [--new-score-threads N] "
                     "[--old-score-rows N] [--old-score-blocks N] [--old-score-threads N] "
                     "[--new-select-threads N] [--old-select-threads N] [--inner N]\n";
        return 64;
      }
      Options options;
      options.newLibrary = argv[1];
      options.oldLibrary = argv[2];
      for (int i = 3; i + 1 < argc; i += 2) {
        const std::string_view option(argv[i]);
        const std::string value(argv[i + 1]);
        if (option == "--history") options.history = uint32_t(std::stoul(value));
        else if (option == "--rows") options.rows = uint32_t(std::stoul(value));
        else if (option == "--repeat") options.repeat = uint32_t(std::stoul(value));
        else if (option == "--inner") options.inner = uint32_t(std::stoul(value));
        else if (option == "--new-score") options.newScore = value;
        else if (option == "--old-score") options.oldScore = value;
        else if (option == "--new-select") options.newSelect = value;
        else if (option == "--old-select") options.oldSelect = value;
        else if (option == "--new-score-rows") options.newScoreRows = uint32_t(std::stoul(value));
        else if (option == "--old-score-rows") options.oldScoreRows = uint32_t(std::stoul(value));
        else if (option == "--new-score-blocks") options.newScoreBlocks = uint32_t(std::stoul(value));
        else if (option == "--old-score-blocks") options.oldScoreBlocks = uint32_t(std::stoul(value));
        else if (option == "--new-score-threads") options.newScoreThreads = uint32_t(std::stoul(value));
        else if (option == "--old-score-threads") options.oldScoreThreads = uint32_t(std::stoul(value));
        else if (option == "--new-select-threads") options.newSelectThreads = uint32_t(std::stoul(value));
        else if (option == "--old-select-threads") options.oldSelectThreads = uint32_t(std::stoul(value));
        else throw std::invalid_argument("unknown option " + std::string(option));
      }
      if (!options.rows || !options.repeat || !options.inner || !options.newScoreRows || !options.newScoreBlocks ||
          !options.newScoreThreads || !options.oldScoreRows || !options.oldScoreBlocks ||
          !options.oldScoreThreads || !options.newSelectThreads || !options.oldSelectThreads)
        throw std::invalid_argument("rows, repeat, and score geometry must be nonzero");

      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device) throw std::runtime_error("no default Metal device");
      id<MTLCommandQueue> queue = [device newCommandQueue];
      if (!queue) throw std::runtime_error("Metal command queue allocation failed");
      id<MTLLibrary> newLibrary = loadLibrary(device, options.newLibrary);
      id<MTLLibrary> oldLibrary = loadLibrary(device, options.oldLibrary);

      std::cerr << "qsa indexer bench: history=" << options.history
                << " rows=" << options.rows << " lanes=" << kLanes
                << " repeat=" << options.repeat << " inner=" << options.inner
                << " top=" << kTopBlocks
                << " threadgroup-memory=" << device.maxThreadgroupMemoryLength << "\n";

      Case data = makeCase(device, options);
      Arm a = prepareArm(device, newLibrary, data, options.newScore, options.newSelect,
                         options.newScoreRows, options.newScoreBlocks, options.newScoreThreads,
                         options.newSelectThreads);
      Arm b = prepareArm(device, oldLibrary, data, options.oldScore, options.oldSelect,
                         options.oldScoreRows, options.oldScoreBlocks, options.oldScoreThreads,
                         options.oldSelectThreads);

      // Warm both pipelines, the input pages and the GPU clock in alternating
      // order before any measurement is kept.
      for (uint32_t round = 0; round < 4; ++round) {
        (void)submitOne(queue, a, data, Part::Chain, options.inner);
        (void)submitOne(queue, b, data, Part::Chain, options.inner);
      }

      std::vector<double> aScore, bScore, aSelect, bSelect, aFused, bFused;
      for (uint32_t round = 0; round < options.repeat; ++round) {
        if (round % 2 == 0) {
          if (round >= 2) aScore.push_back(submitOne(queue, a, data, Part::Score, options.inner));
          if (round >= 2) bScore.push_back(submitOne(queue, b, data, Part::Score, options.inner));
        } else {
          if (round >= 2) bScore.push_back(submitOne(queue, b, data, Part::Score, options.inner));
          if (round >= 2) aScore.push_back(submitOne(queue, a, data, Part::Score, options.inner));
        }
      }
      for (uint32_t round = 0; round < options.repeat; ++round) {
        if (round % 2 == 0) {
          if (round >= 2) aSelect.push_back(submitOne(queue, a, data, Part::Select, options.inner));
          if (round >= 2) bSelect.push_back(submitOne(queue, b, data, Part::Select, options.inner));
        } else {
          if (round >= 2) bSelect.push_back(submitOne(queue, b, data, Part::Select, options.inner));
          if (round >= 2) aSelect.push_back(submitOne(queue, a, data, Part::Select, options.inner));
        }
      }
      for (uint32_t round = 0; round < options.repeat; ++round) {
        if (round % 2 == 0) {
          if (round >= 2) aFused.push_back(submitOne(queue, a, data, Part::Chain, options.inner));
          if (round >= 2) bFused.push_back(submitOne(queue, b, data, Part::Chain, options.inner));
        } else {
          if (round >= 2) bFused.push_back(submitOne(queue, b, data, Part::Chain, options.inner));
          if (round >= 2) aFused.push_back(submitOne(queue, a, data, Part::Chain, options.inner));
        }
      }

      // Final exact-output snapshots after one complete chain per arm.
      (void)submitOne(queue, a, data, Part::Chain, options.inner);
      (void)submitOne(queue, b, data, Part::Chain, options.inner);
      Result ra = snapshot(a), rb = snapshot(b);
      ra.scoreMs = median(std::move(aScore));
      rb.scoreMs = median(std::move(bScore));
      ra.selectMs = median(std::move(aSelect));
      rb.selectMs = median(std::move(bSelect));
      ra.fusedMs = median(std::move(aFused));
      rb.fusedMs = median(std::move(bFused));

      const bool scoresExact = ra.scoreBytes == rb.scoreBytes;
      const bool masksExact = ra.maskBytes == rb.maskBytes;
      std::cout << "config complete=" << data.maxComplete << " pages=" << data.pages
                << " score_groups=" << a.scoreGroups.width
                << " row_groups=" << a.scoreGroups.height << '\n';
      std::cout << "variant score_ms select_ms fused_ms\n";
      std::cout << "new " << ra.scoreMs << ' ' << ra.selectMs << ' ' << ra.fusedMs << '\n';
      std::cout << "old " << rb.scoreMs << ' ' << rb.selectMs << ' ' << rb.fusedMs << '\n';
      printHex("scores new", ra.scoreFingerprint);
      std::cout << ' ';
      printHex("old", rb.scoreFingerprint);
      std::cout << ' ' << (scoresExact ? "MATCH" : "MISMATCH") << '\n';
      printHex("bitmaps new", ra.maskFingerprint);
      std::cout << ' ';
      printHex("old", rb.maskFingerprint);
      std::cout << ' ' << (masksExact ? "MATCH" : "MISMATCH") << '\n';
      return scoresExact && masksExact ? 0 : 2;
    } catch (const std::exception &error) {
      std::cerr << "qsa_indexer_bench: " << error.what() << '\n';
      return 1;
    }
  }
}
