// Kernel-level A/B bench of the Maxwell MBSA route kernel (mbsa_route). The
// harness owns one synthetic token-level paged index and dispatches the route
// kernel directly through Metal, so both metallib arms read exactly the same
// input pages. Repetitions are interleaved between arms. Outputs are compared
// as bytes: both the emitted sparse block lists and their counts.
//
// usage: mbsa-route-bench NEWLIB OLDLIB [--history N] [--rows N] [--repeat N]
//        [--new-route NAME] [--old-route NAME] [--inner N]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/abi/KvExtent.h"
#include "metal/abi/Mbsa.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr uint32_t kLanes = 4;
constexpr uint32_t kDimension = MBSA_INDEX_DIMENSION;
constexpr uint32_t kHeads = MBSA_INDEX_HEADS;
constexpr uint32_t kRouteTokens = MBSA_ROUTE_BLOCK;
constexpr uint32_t kPageTokens = RICHENGINE_TARGET_KV_BLOCK_TOKENS;
constexpr uint32_t kRowsPerTile = MBSA_ROUTE_ROWS;
constexpr uint32_t kThreads = MBSA_ROUTE_THREADS;
constexpr uint32_t kKeyBytes = kDimension * sizeof(uint16_t);
constexpr uint32_t kExtentPages = 256;
constexpr uint32_t kListEntries =
    (MBSA_PREFIX_BLOCKS + MBSA_LOCAL_BLOCKS + 1 +
     MBSA_ROUTE_ROWS * MBSA_REMOTE_BLOCKS) *
    MBSA_ROUTE_SUBBLOCKS;

static_assert(kLanes <= RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "the bench uses the production lane count");
static_assert(kPageTokens * kKeyBytes % 16 == 0,
              "the synthetic index pages are vector aligned");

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

float heavyScale(uint32_t lane, uint32_t token) {
  const uint32_t routeBlock = token / kRouteTokens;
  const uint64_t h = mix64(uint64_t(lane) * 0x100000001b3ull ^ routeBlock);
  // A deterministic log-spread magnitude distribution: most blocks are small,
  // a minority dominate remote selection. Per-token jitter keeps the maxima
  // inside a block independent without engineering exact score ties.
  const int exponentBucket = int(h % 25) - 12;
  const float tokenJitter = 0.875f + float((mix64(token) >> 8) & 0xff) / 1024.0f;
  return std::ldexp(1.0f, exponentBucket / 2) *
         (1.0f + float((h >> 8) & 0xff) / 512.0f) * tokenJitter;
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
  uint32_t inner = 4;
  std::string newRoute = "mbsa_route";
  std::string oldRoute = "mbsa_route";
};

struct LaneIndex {
  std::vector<id<MTLBuffer>> extents;
  id<MTLBuffer> table;
};

struct Case {
  std::vector<LaneIndex> lanes;
  id<MTLBuffer> queries;
  id<MTLBuffer> lists;
  id<MTLBuffer> counts;
  MbsaRouteParams params{};
  uint32_t rows = 0;
  uint32_t rowTiles = 0;
  uint32_t tokens = 0;
  uint32_t pages = 0;
  uint32_t listCount = 0;
};

struct Arm {
  id<MTLComputePipelineState> pipeline;
  id<MTLBuffer> lists;
  id<MTLBuffer> counts;
  MTLSize groups{};
  MTLSize threads{};
};

struct Result {
  double routeMs = 0.0;
  uint64_t listFingerprint = 0;
  uint64_t countFingerprint = 0;
  std::vector<uint8_t> listBytes;
  std::vector<uint8_t> countBytes;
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

// Fills one lane's shuffled paged token index. The index plane begins at byte
// zero of every extent in this synthetic layout (params.index_offset = 0).
LaneIndex makeIndex(id<MTLDevice> device, uint32_t lane, uint32_t pages,
                    uint32_t tokens) {
  LaneIndex result;
  const uint32_t extentCount = (pages + kExtentPages - 1) / kExtentPages;
  const uint64_t extentBytes = uint64_t{kExtentPages} * kPageTokens * kKeyBytes;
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
        uint64_t{index} * kPageTokens * kKeyBytes);
    for (uint32_t slot = 0; slot < kPageTokens; ++slot) {
      const uint32_t token = logical * kPageTokens + slot;
      if (token >= tokens) break;
      const float scale = heavyScale(lane, token);
      for (uint32_t dim = 0; dim < kDimension; ++dim) {
        const uint64_t seed = 0x4b530000ull ^ (uint64_t(lane) << 48) ^
                              (uint64_t(token) << 16) ^ dim;
        dst[slot * kDimension + dim] = bf16(uniformSigned(seed) * scale);
      }
    }
  }
  return result;
}

Case makeCase(id<MTLDevice> device, const Options &options) {
  Case result;
  result.rows = options.rows;
  result.rowTiles = (options.rows + kRowsPerTile - 1) / kRowsPerTile;
  std::array<uint32_t, kLanes> first{};
  uint32_t maxFirst = 0;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    // Small lane stagger exposes row/tile boundary edges without changing the
    // bulk history scaling.
    first[lane] = options.history + lane * 3;
    maxFirst = std::max(maxFirst, first[lane]);
  }
  result.tokens = maxFirst + result.rows + kPageTokens;
  result.pages = (result.tokens + kPageTokens - 1) / kPageTokens;
  result.listCount = kLanes * result.rowTiles * kHeads;

  result.lanes.reserve(kLanes);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    result.lanes.push_back(makeIndex(device, lane, result.pages, result.tokens));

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
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    result.params.first_position[lane] = first[lane];
    result.params.active_rows[lane] = result.rows;
  }
  result.params.row_tiles = result.rowTiles;
  result.params.list = 0;
  result.params.list_stride = kListEntries;
  result.params.index_offset = 0;
  return result;
}

Arm prepareArm(id<MTLDevice> device, id<MTLLibrary> library, const Case &data,
               const std::string &routeName) {
  Arm arm;
  arm.pipeline = makePipeline(device, library, routeName);
  arm.lists = makeBuffer(device, uint64_t{data.listCount} * kListEntries * sizeof(uint32_t));
  arm.counts = makeBuffer(device, uint64_t{data.listCount} * sizeof(uint32_t));
  arm.groups = MTLSizeMake(data.rowTiles, kHeads, kLanes);
  arm.threads = MTLSizeMake(kThreads, 1, 1);
  return arm;
}

void encodeRoute(id<MTLComputeCommandEncoder> encoder, const Arm &arm, const Case &data) {
  [encoder setComputePipelineState:arm.pipeline];
  [encoder setBuffer:data.queries offset:0 atIndex:0];
  for (uint32_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane) {
    const uint32_t use = std::min(lane, kLanes - 1);
    [encoder setBuffer:data.lanes[use].table offset:0 atIndex:1 + lane];
  }
  [encoder setBuffer:arm.lists offset:0 atIndex:1 + RICHENGINE_MAXIMUM_BATCH_WIDTH];
  [encoder setBuffer:arm.counts offset:0 atIndex:2 + RICHENGINE_MAXIMUM_BATCH_WIDTH];
  [encoder setBytes:&data.params length:sizeof(data.params)
            atIndex:3 + RICHENGINE_MAXIMUM_BATCH_WIDTH];
  [encoder dispatchThreadgroups:arm.groups threadsPerThreadgroup:arm.threads];
}

double submitOne(id<MTLCommandQueue> queue, const Arm &arm, const Case &data,
                 uint32_t inner) {
  @autoreleasepool {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    for (uint32_t iteration = 0; iteration < inner; ++iteration)
      encodeRoute(encoder, arm, data);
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
  result.listBytes.resize(arm.lists.length);
  result.countBytes.resize(arm.counts.length);
  std::memcpy(result.listBytes.data(), arm.lists.contents, arm.lists.length);
  std::memcpy(result.countBytes.data(), arm.counts.contents, arm.counts.length);
  result.listFingerprint = fingerprint(result.listBytes.data(), result.listBytes.size());
  result.countFingerprint = fingerprint(result.countBytes.data(), result.countBytes.size());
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
        std::cerr << "usage: mbsa-route-bench NEWLIB OLDLIB [--history N] [--rows N] "
                     "[--repeat N] [--inner N] [--new-route NAME] [--old-route NAME]\n";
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
        else if (option == "--new-route") options.newRoute = value;
        else if (option == "--old-route") options.oldRoute = value;
        else throw std::invalid_argument("unknown option " + std::string(option));
      }
      if (!options.rows || !options.repeat || !options.inner)
        throw std::invalid_argument("rows, repeat, and inner must be nonzero");

      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device) throw std::runtime_error("no default Metal device");
      id<MTLCommandQueue> queue = [device newCommandQueue];
      if (!queue) throw std::runtime_error("Metal command queue allocation failed");
      id<MTLLibrary> newLibrary = loadLibrary(device, options.newLibrary);
      id<MTLLibrary> oldLibrary = loadLibrary(device, options.oldLibrary);

      std::cerr << "mbsa route bench: history=" << options.history
                << " rows=" << options.rows << " lanes=" << kLanes
                << " repeat=" << options.repeat << " inner=" << options.inner
                << " threadgroup-memory=" << device.maxThreadgroupMemoryLength << "\n";

      Case data = makeCase(device, options);
      Arm a = prepareArm(device, newLibrary, data, options.newRoute);
      Arm b = prepareArm(device, oldLibrary, data, options.oldRoute);

      // Warm both pipelines, the input pages and the GPU clock in alternating
      // order before any measurement is kept.
      for (uint32_t round = 0; round < 4; ++round) {
        (void)submitOne(queue, a, data, options.inner);
        (void)submitOne(queue, b, data, options.inner);
      }

      std::vector<double> aRoute, bRoute;
      for (uint32_t round = 0; round < options.repeat; ++round) {
        if (round % 2 == 0) {
          aRoute.push_back(submitOne(queue, a, data, options.inner));
          bRoute.push_back(submitOne(queue, b, data, options.inner));
        } else {
          bRoute.push_back(submitOne(queue, b, data, options.inner));
          aRoute.push_back(submitOne(queue, a, data, options.inner));
        }
      }

      // Final exact-output snapshots after one complete route per arm.
      (void)submitOne(queue, a, data, options.inner);
      (void)submitOne(queue, b, data, options.inner);
      Result ra = snapshot(a), rb = snapshot(b);
      ra.routeMs = median(std::move(aRoute));
      rb.routeMs = median(std::move(bRoute));

      const bool listsExact = ra.listBytes == rb.listBytes;
      const bool countsExact = ra.countBytes == rb.countBytes;
      std::cout << "config tokens=" << data.tokens << " pages=" << data.pages
                << " row_tiles=" << data.rowTiles << " lists=" << data.listCount
                << " list_entries=" << kListEntries << '\n';
      std::cout << "variant route_ms fused_ms\n";
      std::cout << "new " << ra.routeMs << ' ' << ra.routeMs << '\n';
      std::cout << "old " << rb.routeMs << ' ' << rb.routeMs << '\n';
      printHex("lists new", ra.listFingerprint);
      std::cout << ' ';
      printHex("old", rb.listFingerprint);
      std::cout << ' ' << (listsExact ? "MATCH" : "MISMATCH") << '\n';
      printHex("counts new", ra.countFingerprint);
      std::cout << ' ';
      printHex("old", rb.countFingerprint);
      std::cout << ' ' << (countsExact ? "MATCH" : "MISMATCH") << '\n';
      return listsExact && countsExact ? 0 : 2;
    } catch (const std::exception &error) {
      std::cerr << "mbsa_route_bench: " << error.what() << '\n';
      return 1;
    }
  }
}
