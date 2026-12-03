// Times the WINDOWED (sliding-window) verify split+reduce attention path of
// two metallibs A/B on the k4q4d128 int4 core (LFM3's sliding layers: 4 KV
// heads of 128 dimensions, 16 query heads, group 4, window 256). Both arms
// fill the same logical case — same packed pages, scales and queries, one
// page layout — so the comparison is purely kernel behavior: at long history
// every split but the trailing one is wholly below the window, and the
// early-exit/reduce-prefix-skip optimization turns those splits into
// constant-statistic writes. Reports median fused GPU ms, per-pipeline ms,
// the plan's split count, and an output fingerprint per arm — identical
// inputs make the fingerprints a bitwise MATCH/MISMATCH check.
// usage: swa_attention_bench NEWLIB OLDLIB [--history N] [--lanes N]
// [--repeat N]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "TestBuffers.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/PagedAttention.hpp"
#include "tuning/HostKvExtents.hpp"
#include "benchmarks/DispatchReplay.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <vector>

using namespace richengine;
using richengine::ops::tuning::HostKvExtents;

namespace {

constexpr uint32_t kLayer = 0;
constexpr uint32_t kKvHeads = 4, kQueryHeads = 16;   // LFM3 sliding shape
constexpr uint32_t kGroup = kQueryHeads / kKvHeads;  // 4 query heads per KV head
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kWindow = 256;                    // LFM3's sliding window
constexpr uint32_t kLanes = 4;
constexpr uint32_t kRows = RICHENGINE_TARGET_VERIFY_ROWS;

metal::MetalBuffer alloc(metal::MetalBackend &backend, uint64_t bytes) {
  auto buffer = test::sharedBuffer(backend, bytes);
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

uint16_t toBf16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, 4);
  return uint16_t(bits >> 16);
}

int code(uint32_t token, uint32_t head, uint32_t d, uint32_t lane, bool value) {
  return int((value ? token * 53 + head * 79 + d * 29 + token * d * 5
                    : token * 37 + head * 101 + d * 17 + token * d * 3) +
             lane * 7) % 15 - 7;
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

// One windowed int4 verify case per backend: lanes x kKvHeads, history
// tokens of packed pages in the single k4q4d128 layout (keys and values both
// token-major dim pairs, the int4b operand order), then the verify graph
// timed `repeat` times (median fused GPU ms and median per-pipeline ms) and
// one final replay whose output bytes are fingerprinted.
struct Result {
  double fused = 0;
  std::vector<std::pair<std::string, double>> pipelines;
  uint64_t outputFingerprint = 0;
  uint32_t splits = 0;
  std::string splitPipeline;
  std::string reducePipeline;
};

Result run(metal::MetalBackend &backend, uint32_t history, uint32_t lanes,
           uint32_t repeat) {
  kv::Layout layout{1, kKvHeads, kHeadDim, kv::Format::Int4};
  layout.attentionCore = kv::Core::Kv4Group4D128;
  layout.windowTokens = kWindow;
  const kv::Layout poolLayout{2, kKvHeads, kHeadDim, kv::Format::Int4};
  const uint32_t tokens = history + kRows;
  const uint32_t pages = (tokens + 31) / 32;
  const auto geometry = HostKvExtents::aligned(poolLayout, pages * lanes + 4);
  HostKvExtents pool(backend, poolLayout, geometry.extentPages, geometry.extents);
  const auto layer = pool.layer(kLayer);
  std::vector<uint32_t> pageIds(pages * lanes);
  for (uint32_t i = 0; i < pageIds.size(); ++i) pageIds[i] = (2 * i + 1) % pool.pageCount();

  std::array<metal::MetalBuffer, kLanes> tables;
  std::array<kv::ChunkedPrefillParams, kLanes> stores{};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    tables[lane] = alloc(backend, pages * sizeof(RichKvPage));
    pool.writeTable(std::span(pageIds).subspan(lane * pages, pages),
                    tables[lane].contents());
    stores[lane] = ops::PagedAttention::verifyParams(history, pages);
    for (uint32_t token = 0; token < history; ++token) {
      const uint32_t id = pageIds[lane * pages + token / 32];
      for (uint32_t head = 0; head < kKvHeads; ++head) {
        const uint64_t slot = richengine_kv_scale_element(head, token % 32);
        pool.slab<float>(kLayer, RICHENGINE_KV_KEY_SCALES, id)[slot] = 0.096f;
        pool.slab<float>(kLayer, RICHENGINE_KV_VALUE_SCALES, id)[slot] = 0.112f;
        for (uint32_t d = 0; d < kHeadDim; d += 2) {
          const uint8_t keyByte = uint8_t((code(token, head, d, lane, false) & 0xF) |
                                          (code(token, head, d + 1, lane, false) & 0xF) << 4);
          const uint8_t valueByte = uint8_t((code(token, head, d, lane, true) & 0xF) |
                                            (code(token, head, d + 1, lane, true) & 0xF) << 4);
          // Keys and values are both token-major [token][dim pair] in the
          // packed-int4 k4q4d128 pages — the element order of the attention
          // tile's int4b matmul2d operands (paged_store_row.h).
          const uint64_t index =
              richengine_kv_key_element_dim(head, token % 32, d, kHeadDim) / 2;
          pool.slab<uint8_t>(kLayer, RICHENGINE_KV_KEYS, id)[index] = keyByte;
          pool.slab<uint8_t>(kLayer, RICHENGINE_KV_VALUES, id)[index] = valueByte;
        }
      }
    }
  }

  const auto plan = ops::PagedAttention::verifyPlan(
      lanes, kQueryHeads, layout,
      std::vector<uint32_t>(lanes, history));
  auto queries = alloc(backend, uint64_t(lanes) * kKvHeads * RICHENGINE_VERIFY_CHUNK_STRIDE *
                                    kGroup * kHeadDim * 2);
  auto keys = alloc(backend, uint64_t(lanes) * kKvHeads * RICHENGINE_VERIFY_CHUNK_STRIDE *
                                 kHeadDim * 2);
  auto values = alloc(backend, keys.sizeBytes());
  auto partials = alloc(backend, plan.workspace.partialsBytes);
  auto statistics = alloc(backend, plan.workspace.statisticsBytes);
  auto output = alloc(backend, queries.sizeBytes());
  auto *q = static_cast<uint16_t *>(queries.contents());
  auto *ck = static_cast<uint16_t *>(keys.contents());
  auto *cv = static_cast<uint16_t *>(values.contents());
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t head = 0; head < kQueryHeads; ++head)
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          const uint64_t qi =
              ((uint64_t{lane} * kKvHeads + head / kGroup) * RICHENGINE_VERIFY_CHUNK_STRIDE + row) *
                  kGroup +
              head % kGroup;
          q[qi * kHeadDim + d] =
              toBf16(float(int((row * 43 + head * 67 + d * 11) % 1019) - 509) / 1018.0f);
        }
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t head = 0; head < kKvHeads; ++head)
        for (uint32_t d = 0; d < kHeadDim; ++d) {
          const uint64_t base = (uint64_t{lane} * kKvHeads + head) *
                                RICHENGINE_VERIFY_CHUNK_STRIDE * kHeadDim;
          ck[base + row * kHeadDim + d] = toBf16(code(history + row, head, d, lane, false) * 0.096f);
          cv[base + d * RICHENGINE_VERIFY_CHUNK_STRIDE + row] =
              toBf16(code(history + row, head, d, lane, true) * 0.112f);
        }

  ops::PagedVerifyBuffers buffers{keys, values, queries, partials,
                                  statistics, output, std::span(tables), {}};
  metal::CommandGraph graph;
  ops::PagedAttention::addVerify(graph, layer, buffers,
                                 std::span(stores).first(lanes), plan);
  // Warmup, then medians.
  std::vector<double> fused;
  for (uint32_t i = 0; i < repeat + 2; ++i) {
    const double seconds = backend.submitCommand(graph.dispatches()).gpuSeconds;
    if (i >= 2) fused.push_back(seconds * 1000.0);
  }
  Result result;
  std::sort(fused.begin(), fused.end());
  result.fused = fused[fused.size() / 2];
  for (const auto &[name, seconds] :
       benchmark::replayDispatches(backend, graph.dispatches()))
    result.pipelines.emplace_back(name, seconds * 1000.0);
  // One final clean graph: the reduce's output bytes are the bitwise
  // fingerprint of this arm's kernels on the identical inputs.
  (void)backend.submitCommand(graph.dispatches());
  result.outputFingerprint = fingerprint(output.contents(), output.sizeBytes());
  result.splits = plan.splits;
  result.splitPipeline = plan.splitPipeline;
  result.reducePipeline = plan.reducePipeline;
  return result;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::cerr << "usage: swa_attention_bench NEWLIB OLDLIB [--history N] "
                     "[--lanes N] [--repeat N]\n";
        return 64;
      }
      uint32_t history = 32768, lanes = kLanes, repeat = 7;
      for (int i = 3; i + 1 < argc; i += 2) {
        const std::string_view option(argv[i]);
        const uint32_t value = uint32_t(std::stoul(argv[i + 1]));
        if (option == "--history") history = value;
        else if (option == "--lanes") lanes = value;
        else if (option == "--repeat") repeat = value;
        else throw std::invalid_argument("unknown option " + std::string(option));
      }
      metal::MetalBackend next(argv[1]), old(argv[2]);
      std::cerr << "swa verify bench: history=" << history << " lanes=" << lanes
                << " repeat=" << repeat << " window=" << kWindow << "\n";
      const Result a = run(next, history, lanes, repeat);
      std::cerr << "plan: splits=" << a.splits << " split=" << a.splitPipeline
                << " reduce=" << a.reducePipeline << "\n";
      const Result b = run(old, history, lanes, repeat);
      std::cout << "variant fused_ms";
      for (const auto &[name, ms] : a.pipelines) std::cout << ' ' << name;
      std::cout << '\n';
      std::cout << "new " << a.fused;
      for (const auto &[name, ms] : a.pipelines) std::cout << ' ' << ms;
      std::cout << "\nold " << b.fused;
      std::map<std::string, double> bmap(b.pipelines.begin(), b.pipelines.end());
      for (const auto &[name, ms] : a.pipelines)
        std::cout << ' ' << (bmap.count(name) ? bmap[name] : 0.0);
      std::cout << '\n';
      char hex[2][32];
      std::snprintf(hex[0], sizeof(hex[0]), "%016llx",
                    static_cast<unsigned long long>(a.outputFingerprint));
      std::snprintf(hex[1], sizeof(hex[1]), "%016llx",
                    static_cast<unsigned long long>(b.outputFingerprint));
      std::cout << "fingerprint new " << hex[0] << " old " << hex[1] << ' '
                << (a.outputFingerprint == b.outputFingerprint ? "MATCH" : "MISMATCH")
                << '\n';
      return a.outputFingerprint == b.outputFingerprint ? 0 : 2;
    } catch (const std::exception &error) {
      std::cerr << "swa_attention_bench: " << error.what() << '\n';
      return 1;
    }
  }
}
