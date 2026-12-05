// GPU time of one sparse MoE layer at the 35B shape (hidden 2048, 256 experts, top 8, intermediate 512) in GGUF
// (by default the 35B UD-Q4_K_M's Q4_K gate/up and Q5_K down experts, a Q8_0 shared expert, F32 router) against the
// affine Q4 layer, on the device's plans and the other GGUF tile: a 2048-row prefill chunk, decode B1-B4 and prefill
// chunks of their rows, prefill chunks of 64 to 512 rows, then every dispatch of the long chunk, B1 and B4 replayed as
// its own command. The numbers behind the MoE plans of ops/MoE.cpp:
//   gguf-moe-benchmark <metallib> [rounds] [gate/up format] [down format]
// Printed are medians of GPU ms per layer over `rounds` (20) commands. Every row routes to 8 experts of a pool of 24
// per request lane (decode, short chunks) or of all 256 (chunks of 64 rows or more), identically for both formats:
// expert e scores 4 x[e], so the first 256 inputs pick the routes. The weights exceed the system cache, so each layer
// streams its experts from DRAM.
//   gguf-moe-benchmark <metallib> int8 [rounds] [gate/up format] [down format] [shared format] [a1b]
// - prefill chunks of 64 to 2048 rows routed at random on the staged expert passes and on the int8 passes
//   (MoeConfig::int8Passes, kernels/shared/moe_int8.metal: the MLX affine formats gguf_prefill_int8_format takes,
//   af4 throughout by default), with the routes per expert, the rows each routed expert takes on average and the
//   passes the device's plan picks (ExecutionPlans::moeConfig's gate). The mode arms
//   RICHENGINE_PREFILL_FAST_INT8 so the gate's model-policy term holds.
//   gguf-moe-benchmark <metallib> bolt [rounds]
// - same-graph direct/indirect A/B of two latent routed-layer shapes from
//   Bolt 74B-A9B 24GB GGUF, with synthetic weights and routing inputs.
//   gguf-moe-benchmark <metallib> packmatrix [rounds]
// - same-graph packed/per-sequence invariant prefill A/B over uniform and
//   ragged row compositions. Both arms use the same invariant kernels.
//   gguf-moe-benchmark <metallib> boltpack [rounds]
// - the same A/B on Bolt's latent routed-layer shapes.
//   gguf-moe-benchmark <metallib> boltroutes <fixture> [rounds]
// - M8/M32 replay of captured Bolt routes, excluding the router itself.
#include "../tests/engine/AffineQ4Fixture.hpp"
#include "../tests/engine/GgufFormatReference.hpp"
#include "DispatchReplay.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using richengine::metal::BufferStorage;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::ops::BlockMoeWeights;
using richengine::ops::MoE;
using richengine::ops::MoeBuffers;
using richengine::ops::MoeConfig;
using richengine::ops::MoeScratchField;
using richengine::ops::kMoeScratchFields;
using richengine::ops::MoeGgufTile;
using richengine::ops::MoePlan;
using richengine::ops::MoeShape;
using richengine::ops::MoeWeights;
using richengine::ops::QuantizedSegment;
using richengine::ops::WeightLayout;
using namespace gguf_reference;

float bf16(double value) { return float(__bf16(float(value))); }

MetalBuffer upload(MetalBackend &backend, const void *data, uint64_t bytes, const char *label) {
  MetalBuffer buffer = backend.allocateBuffer(bytes, BufferStorage::Shared, label);
  std::memcpy(buffer.contents(), data, bytes);
  return buffer;
}

MetalBuffer zeros(MetalBackend &backend, uint64_t bytes, const char *label) {
  if (!bytes) return {};
  MetalBuffer buffer = backend.allocateBuffer(bytes, BufferStorage::Shared, label);
  std::memset(buffer.contents(), 0, bytes);
  return buffer;
}

MetalBuffer bfloatBuffer(MetalBackend &backend, const std::vector<float> &values, const char *label) {
  std::vector<__bf16> bits(values.begin(), values.end());
  return upload(backend, bits.data(), bits.size() * 2, label);
}

// The segments of a repacked [rows, K] tensor in format f and of [rows, K] floats.
QuantizedSegment planeSegment(MetalBackend &backend, Fmt f, const Packed &planes, uint32_t rows, uint32_t K) {
  return QuantizedSegment::planes(
      f, rows, K, upload(backend, planes.w0.data(), planes.w0.size(), "gguf-plane0"),
      kQuantFormats[f].plane1_bytes ? upload(backend, planes.w1.data(), planes.w1.size(), "gguf-plane1")
                                    : MetalBuffer{},
      upload(backend, planes.meta.data(), planes.meta.size(), "gguf-meta"));
}
QuantizedSegment floatSegment(MetalBackend &backend, const std::vector<float> &values, uint32_t rows,
                              uint32_t K) {
  return QuantizedSegment::floats(rows, K, upload(backend, values.data(), values.size() * sizeof(float),
                                                  "gguf-floats"));
}

void allocate(MetalBackend &backend, MoeBuffers &m, const MoePlan &plan) {
  const auto &w = plan.workspace();
  for (const MoeScratchField &field : kMoeScratchFields)
    m.scratch.*field.buffer = zeros(backend, w.*field.bytes, "moe-scratch");
}

// A copied dispatch list whose GGUF expert passes use tile-major grids. The
// copies own their patched parameter payloads; the source graph's payloads
// stay untouched.
struct TileMajorReplay {
  std::vector<richengine::metal::ComputeDispatch> dispatches;
  std::deque<MoeGgufExpertParams> params;
};

TileMajorReplay tileMajorReplay(std::span<const richengine::metal::ComputeDispatch> source) {
  TileMajorReplay result{{source.begin(), source.end()}, {}};
  for (auto &dispatch : result.dispatches) {
    if (!dispatch.pipelineName.starts_with("moe_expert_gguf_")) continue;
    bool patched = false;
    for (auto &binding : dispatch.bytes) {
      if (binding.sizeBytes != sizeof(MoeGgufExpertParams)) continue;
      result.params.push_back(*static_cast<const MoeGgufExpertParams *>(binding.data));
      MoeGgufExpertParams &params = result.params.back();
      params.tile_major = 1u;
      binding.data = &params;
      patched = true;
    }
    if (!patched)
      throw std::runtime_error(std::string("GGUF expert dispatch lacks its parameter payload: ") +
                               std::string(dispatch.pipelineName));
    std::swap(dispatch.threadgroups.x, dispatch.threadgroups.y);
  }
  return result;
}

int boltRouteTiming(MetalBackend &backend, const char *fixture, uint32_t rounds) {
  if (!rounds) throw std::invalid_argument("rounds must be positive");
  std::ifstream input(fixture);
  if (!input) throw std::invalid_argument("cannot open Bolt route fixture");
  constexpr uint32_t hidden = 4096, latent = 1024, topK = 9, stride = 8;
  struct Capture {
    std::string label;
    uint32_t layer = 0;
    std::vector<uint32_t> live, ids;
  };
  std::vector<Capture> captures;
  for (std::string label; input >> label;) {
    uint32_t layer = 0, lanes = 0;
    if (!(input >> layer >> lanes) || (layer != 1 && layer != 48) ||
        !lanes || lanes > 4)
      throw std::invalid_argument("invalid label/layer/lanes header");
    Capture c{label, layer, std::vector<uint32_t>(lanes),
              std::vector<uint32_t>(lanes * stride * topK)};
    for (uint32_t &live : c.live)
      if (!(input >> live) || !live || live > stride)
        throw std::invalid_argument("invalid live row count");
    const uint32_t experts = layer == 1 ? 240 : 496;
    for (uint32_t &id : c.ids)
      if (!(input >> id) || id >= experts)
        throw std::invalid_argument("invalid captured expert ID");
    captures.push_back(std::move(c));
  }
  if (captures.empty()) throw std::invalid_argument("empty Bolt route fixture");
  const richengine::ops::ExecutionPlans plans(backend.capabilities());
  std::mt19937 rng(9);
  const auto expertPlanes = [&](uint32_t rows, uint32_t width) {
    auto native = makeNative(Q41, rows, width, rng, [&] { return f2h(0.001f); });
    return planeSegment(backend, IQ2XXS, repack(Q41, native, rows, width, nullptr),
                        rows, width);
  };
  const auto median = [](std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) / 2;
  };
  bool exact = true;
  for (const auto [layer, experts, intermediate] :
       {std::tuple{1u, 240u, 2048u}, std::tuple{48u, 496u, 2560u}}) {
    if (std::none_of(captures.begin(), captures.end(),
                     [&](const Capture &c) { return c.layer == layer; }))
      continue;
    const MoeShape shape{.hiddenSize = hidden,
                         .experts = experts,
                         .expertsPerToken = topK,
                         .expertIntermediateSize = intermediate,
                         .weightLayout = WeightLayout::Block32,
                         .expertFormat = GGUF_FMT_Q41,
                         .sharedExpert = false,
                         .ungatedExperts = true,
                         .expertWeightScale = 5.0f,
                         .latentSize = latent};
    BlockMoeWeights block;
    block.router = floatSegment(backend, std::vector<float>(experts * hidden),
                                experts, hidden);
    block.expertBias = floatSegment(backend, std::vector<float>(experts), 1, experts);
    block.up.routed = expertPlanes(experts * intermediate, latent);
    block.down.routed = expertPlanes(experts * latent, intermediate);
    const MoeWeights weights = block;
    for (const Capture &c : captures) {
      if (c.layer != layer) continue;
      const uint32_t lanes = static_cast<uint32_t>(c.live.size());
      const uint32_t rows = lanes * stride;
      const uint32_t liveRows = std::accumulate(c.live.begin(), c.live.end(), 0u);
      std::vector<uint32_t> histogram(experts);
      std::vector<float> coefficients(c.ids.size());
      for (uint32_t lane = 0; lane < lanes; ++lane)
        for (uint32_t row = 0; row < c.live[lane]; ++row)
          for (uint32_t k = 0; k < topK; ++k) {
            const uint32_t route = (lane * stride + row) * topK + k;
            ++histogram[c.ids[route]];
            coefficients[route] = float(topK - k) / 45.0f;
          }
      const auto distinct = std::count_if(histogram.begin(), histogram.end(),
                                          [](uint32_t n) { return n != 0; });
      std::vector<float> activation(rows * latent);
      std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
      for (float &v : activation) v = sample(rng);
      const auto source = bfloatBuffer(backend, activation, "replay-latent-in");
      const auto residual = zeros(backend, rows * latent * 2, "replay-residual");
      const auto routerInput = zeros(backend, rows * hidden * 2, "unused-router-in");
      const auto verifyRows = upload(backend, c.live.data(), lanes * sizeof(uint32_t),
                                     "captured-live-rows");
      std::array<MoeBuffers, 2> buffers;
      std::array<CommandGraph, 2> graphs;
      std::array<std::span<const richengine::metal::ComputeDispatch>, 2> replay;
      std::array<uint32_t, 2> liveTiles{};
      bool indirect = false;
      for (unsigned arm = 0; arm < 2; ++arm) {
        MoeConfig config = plans.moeDecode(shape, lanes, stride).configuration();
        config.expertTile = arm ? richengine::ops::MoeExpertTile::M32
                                : richengine::ops::MoeExpertTile::M8;
        // Force separate select/group on narrow B1. The replay starts at
        // grouping, so neither the dummy router nor union cap executes.
        config.unionCap = experts;
        const auto plan = MoE::decodePlan(shape, lanes, stride, config);
        auto &b = buffers[arm];
        b.input = routerInput;
        b.expertInput = source;
        b.residual = residual;
        b.output = zeros(backend, rows * latent * 2, "replay-output");
        b.verifyRows = verifyRows;
        allocate(backend, b, plan);
        std::memcpy(b.scratch.selectedExperts.contents(), c.ids.data(),
                    c.ids.size() * sizeof(uint32_t));
        std::memcpy(b.scratch.routingWeights.contents(), coefficients.data(),
                    coefficients.size() * sizeof(float));
        MoE::add(graphs[arm], b, weights, plan);
        const auto dispatches = graphs[arm].dispatches();
        const auto grouping = std::find_if(dispatches.begin(), dispatches.end(),
            [](const auto &d) {
              return d.pipelineName == "moe_group_routes_verified" ||
                     d.pipelineName == "moe_group_routes_verified_e512";
            });
        if (grouping == dispatches.end())
          throw std::runtime_error("expected verified grouping in Bolt replay");
        replay[arm] = dispatches.subspan(grouping - dispatches.begin());
        const auto grids = std::count_if(replay[arm].begin(), replay[arm].end(),
                                         [](const auto &d) { return bool(d.indirectGrid); });
        if (!arm) indirect = grids != 0;
        if (grids != (indirect ? 2 : 0))
          throw std::runtime_error("mismatched expert launch modes");
        std::memset(b.output.contents(), arm ? 0xa5 : 0x3c, b.output.sizeBytes());
        static_cast<void>(backend.submitCommand(replay[arm]));
        liveTiles[arm] = *static_cast<const uint32_t *>(b.scratch.tileCount.contents());
        uint32_t expectedTiles = 0;
        for (uint32_t n : histogram)
          expectedTiles += (n + plan.tileRows() - 1) / plan.tileRows();
        if (liveTiles[arm] != expectedTiles)
          throw std::runtime_error("grouping changed the captured route histogram");
        const auto *routeRows = static_cast<const uint32_t *>(b.scratch.routeRows.contents());
        const auto *bits = static_cast<const uint16_t *>(b.output.contents());
        bool nonzero = false;
        for (uint32_t row = 0; row < rows; ++row) {
          const bool live = row % stride < c.live[row / stride];
          for (uint32_t k = 0; k < topK; ++k)
            if ((routeRows[row * topK + k] != UINT32_MAX) != live)
              throw std::runtime_error("grouping changed the captured live row mask");
          for (uint32_t d = 0; d < latent; ++d) {
            const uint16_t v = bits[row * latent + d];
            if ((v & 0x7f80) == 0x7f80 || (!live && v != 0))
              throw std::runtime_error("unexpected Bolt replay output");
            nonzero |= (v & 0x7fff) != 0;
          }
        }
        if (!nonzero) throw std::runtime_error("degenerate Bolt replay output");
      }
      std::array<TileMajorReplay, 2> major;
      std::array<std::vector<uint16_t>, 2> normalBits;
      for (unsigned arm = 0; arm < 2; ++arm) {
        const auto *bits = static_cast<const uint16_t *>(buffers[arm].output.contents());
        normalBits[arm].assign(bits, bits + uint64_t{rows} * latent);
        major[arm] = tileMajorReplay(replay[arm]);
        std::memset(buffers[arm].output.contents(), arm ? 0x5a : 0xc3,
                    buffers[arm].output.sizeBytes());
        static_cast<void>(backend.submitCommand(major[arm].dispatches));
      }
      const bool matches =
          std::memcmp(buffers[0].output.contents(), buffers[1].output.contents(),
                      buffers[0].output.sizeBytes()) == 0 &&
          std::memcmp(normalBits[0].data(), normalBits[1].data(),
                      normalBits[0].size() * sizeof(uint16_t)) == 0 &&
          std::memcmp(normalBits[0].data(), buffers[0].output.contents(),
                      normalBits[0].size() * sizeof(uint16_t)) == 0 &&
          std::memcmp(normalBits[1].data(), buffers[1].output.contents(),
                      normalBits[1].size() * sizeof(uint16_t)) == 0;
      std::printf("%s layer%u B%u live=%u experts=%zu peak_rows=%u tiles=%u/%u %s:",
                  c.label.c_str(), layer, lanes, liveRows, static_cast<size_t>(distinct),
                  *std::max_element(histogram.begin(), histogram.end()),
                  liveTiles[0], liveTiles[1], indirect ? "indirect" : "direct");
      if (!matches) {
        exact = false;
        std::puts(" BF16 mismatch (not timed)");
        continue;
      }
      const std::array<std::span<const richengine::metal::ComputeDispatch>, 4> runs{
          replay[0], replay[1], major[0].dispatches, major[1].dispatches};
      std::array<std::vector<double>, 4> elapsed;
      for (uint32_t r = 0; r <= rounds; ++r)
        for (unsigned arm : {0u, 1u, 2u, 3u, 3u, 2u, 1u, 0u}) {
          const double ms = backend.submitCommand(runs[arm]).gpuSeconds * 1000.0;
          if (r) elapsed[arm].push_back(ms);
        }
      const double m8 = median(elapsed[0]), m32 = median(elapsed[1]);
      const double tm8 = median(elapsed[2]), tm32 = median(elapsed[3]);
      std::printf(" M8 %.5f ms M32 %.5f ms tile-M8 %.5f ms tile-M32 %.5f ms M32 reduction %+.2f%% tile-major reduction M8 %+.2f%% M32 %+.2f%% exact\n",
                  m8, m32, tm8, tm32, 100.0 * (1.0 - m32 / m8),
                  100.0 * (1.0 - tm8 / m8), 100.0 * (1.0 - tm32 / m32));
    }
  }
  return exact ? 0 : 1;
}

int boltTiming(MetalBackend &backend, uint32_t rounds, bool packMatrix) {
  if (!rounds)
    throw std::invalid_argument("bolt rounds must be positive");
  constexpr uint32_t hidden = 4096, latent = 1024, topK = 9;
  constexpr uint32_t maxExperts = 496, maxIntermediate = 2560;
  const MoeShape shape{.hiddenSize = hidden,
                       .experts = maxExperts,
                       .expertsPerToken = topK,
                       .expertIntermediateSize = maxIntermediate,
                       .weightLayout = WeightLayout::Block32,
                       .expertFormat = GGUF_FMT_Q41,
                       .sharedExpert = false,
                       .ungatedExperts = true,
                       .expertWeightScale = 5.0f,
                       .latentSize = latent};
  const richengine::ops::ExecutionPlans plans(backend.capabilities());
  std::mt19937 rng(9);
  const auto expertPlanes = [&](uint32_t rows, uint32_t width) {
    auto native = makeNative(Q41, rows, width, rng, [&] { return f2h(0.001f); });
    return planeSegment(backend, IQ2XXS, repack(Q41, native, rows, width, nullptr), rows, width);
  };
  const auto median = [](std::vector<double> &samples) {
    std::sort(samples.begin(), samples.end());
    const size_t middle = samples.size() / 2;
    return (samples[middle - 1] + samples[middle]) / 2;
  };
  std::printf("%s: Bolt latent routed MoE, Q4_1, %u samples per arm per case\n",
              backend.capabilities().deviceName.c_str(), 2 * rounds);
  // These are layers 1 and 48 of the 24GB GGUF. The shared expert and
  // latent projections run outside MoE::add on Bolt and are not timed.
  for (const auto [experts, intermediate] :
       {std::pair{240u, 2048u}, std::pair{496u, 2560u}}) {
    std::vector<float> router(uint64_t{experts} * hidden), bias(experts);
    for (uint32_t e = 0; e < experts; ++e)
      router[uint64_t{e} * hidden + e] = 4.0f;
    BlockMoeWeights block;
    block.router = floatSegment(backend, router, experts, hidden);
    block.expertBias = floatSegment(backend, bias, 1, experts);
    block.up.routed = expertPlanes(experts * intermediate, latent);
    block.down.routed = expertPlanes(experts * latent, intermediate);
    const MoeWeights weights = block;
    for (const auto [lanes, stride] :
         {std::pair{1u, 1u}, std::pair{4u, 1u}, std::pair{1u, 8u}}) if (!packMatrix) {
      const uint32_t rows = lanes * stride;
      const auto plan = plans.moeDecode(shape, lanes, stride);
      MoeBuffers b;
      std::vector<float> x(uint64_t{rows} * hidden, -0.25f),
          expertInput(uint64_t{rows} * latent);
      std::uniform_real_distribution<float> value(-1.0f, 1.0f);
      for (float &v : expertInput) v = value(rng);
      // Nine routes per token, with overlap inside a packed row group.
      for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < topK; ++k)
          x[uint64_t{r} * hidden + (r * 3 + k) % experts] = 1.0f - 0.05f * k;
      b.input = bfloatBuffer(backend, x, "bolt-input");
      b.expertInput = bfloatBuffer(backend, expertInput, "bolt-latent");
      b.residual = zeros(backend, uint64_t{rows} * latent * 2, "bolt-residual");
      b.output = zeros(backend, uint64_t{rows} * latent * 2, "bolt-output");
      allocate(backend, b, plan);
      CommandGraph graph;
      MoE::add(graph, b, weights, plan);
      std::vector<richengine::metal::ComputeDispatch> direct(graph.dispatches().begin(),
                                                             graph.dispatches().end());
      size_t indirectPasses = 0;
      for (auto &d : direct) {
        if (!d.indirectGrid) continue;
        ++indirectPasses;
        d.indirectGrid = {};
      }
      if (indirectPasses != 2)
        throw std::runtime_error("expected two indirect routed expert passes");
      const auto check = [&](std::span<const richengine::metal::ComputeDispatch> dispatches,
                             int sentinel) {
        for (const auto &buffer : {b.output, b.scratch.expertIntermediate, b.scratch.expertOutput})
          std::memset(buffer.contents(), sentinel, buffer.sizeBytes());
        static_cast<void>(backend.submitCommand(dispatches));
        const auto *bits = static_cast<const uint16_t *>(b.output.contents());
        return std::vector<uint16_t>(bits, bits + uint64_t{rows} * latent);
      };
      const auto reference = check(direct, 0x3c);
      if (reference != check(graph.dispatches(), 0xa5))
        throw std::runtime_error("Bolt latent routed output differs between dispatch modes");
      const auto live = *static_cast<const uint32_t *>(b.scratch.tileCount.contents());
      if (!live || live > plan.maximumTiles())
        throw std::runtime_error("invalid Bolt tile count");
      // Two warmups per arm, then ABBA; use GPU time, not graph encoding.
      std::array<std::vector<double>, 2> samples;
      for (uint32_t r = 0; r <= rounds; ++r) {
        for (const unsigned arm : {0u, 1u, 1u, 0u}) {
          const auto dispatches = arm ? graph.dispatches()
              : std::span<const richengine::metal::ComputeDispatch>(direct);
          const auto ms = backend.submitCommand(dispatches).gpuSeconds * 1000.0;
          if (r) samples[arm].push_back(ms);
        }
      }
      const double a = median(samples[0]), bms = median(samples[1]);
      std::printf("  E%u I%u B%u stride%u tiles %u/%u: direct %.5f ms, indirect %.5f ms, "
                  "latency reduction %+.2f%%, bitwise match\n",
                  experts, intermediate, lanes, stride, live, plan.maximumTiles(),
                  a, bms, 100.0 * (1.0 - bms / a));
    }
    if (packMatrix) {
      constexpr uint32_t rowsMax = 512;
      std::vector<float> x(uint64_t{rowsMax} * hidden, -0.25f),
          expertInput(uint64_t{rowsMax} * latent);
      std::uniform_real_distribution<float> value(-1.0f, 1.0f);
      for (float &v : expertInput) v = value(rng);
      for (uint32_t r = 0; r < rowsMax; ++r)
        for (uint32_t k = 0; k < topK; ++k)
          x[uint64_t{r} * hidden + (r * 3 + k) % experts] = 1.0f - 0.05f * k;
      const MetalBuffer input = bfloatBuffer(backend, x, "bolt-pack-input");
      const MetalBuffer latentInput = bfloatBuffer(backend, expertInput, "bolt-pack-latent");
      const MetalBuffer residual = zeros(backend, uint64_t{rowsMax} * latent * 2, "bolt-pack-residual");
      const MetalBuffer output = zeros(backend, uint64_t{rowsMax} * latent * 2, "bolt-pack-output");
      const auto rowView = [&](const MetalBuffer &buffer, uint32_t row, uint32_t rows, uint32_t width) {
        return buffer.subview(uint64_t{row} * width * 2, uint64_t{rows} * width * 2);
      };
      const auto allocateMaximum = [&](MoeBuffers &buffers, const std::vector<MoePlan> &planList) {
        for (const MoeScratchField &field : kMoeScratchFields) {
          uint64_t bytes = 0;
          for (const MoePlan &plan : planList)
            bytes = std::max(bytes, plan.workspace().*field.bytes);
          buffers.scratch.*field.buffer = zeros(backend, bytes, "moe-scratch");
        }
      };
      const auto medianOf = [](std::vector<double> samples) {
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
      };
      std::printf("  E%u I%u invariant prefill pack matrix: rows (total), packed ms | split ms | ratio\n",
                  experts, intermediate);
      const auto runCase = [&](const std::vector<uint32_t> &lengths, const std::string &label) {
        const uint32_t total =
            std::accumulate(lengths.begin(), lengths.end(), uint32_t{0});
        MoeBuffers packedBuffers;
        packedBuffers.input = input;
        packedBuffers.expertInput = latentInput;
        packedBuffers.residual = residual;
        packedBuffers.output = output;
        const MoePlan packedPlan = plans.moePrefill(shape, total);
        allocate(backend, packedBuffers, packedPlan);
        CommandGraph packedGraph;
        MoE::add(packedGraph, packedBuffers, weights, packedPlan);
        MoeBuffers splitBuffers;
        splitBuffers.input = input;
        splitBuffers.expertInput = latentInput;
        splitBuffers.residual = residual;
        splitBuffers.output = output;
        std::vector<MoePlan> splitPlans;
        for (const uint32_t length : lengths)
          splitPlans.push_back(plans.moePrefill(shape, length));
        allocateMaximum(splitBuffers, splitPlans);
        CommandGraph splitGraph;
        uint32_t rowBegin = 0;
        for (size_t sequence = 0; sequence < lengths.size(); ++sequence) {
          const uint32_t length = lengths[sequence];
          MoeBuffers slice = splitBuffers;
          slice.input = rowView(input, rowBegin, length, hidden);
          slice.expertInput = rowView(latentInput, rowBegin, length, latent);
          slice.residual = rowView(residual, rowBegin, length, latent);
          slice.output = rowView(output, rowBegin, length, latent);
          MoE::add(splitGraph, slice, weights, splitPlans[sequence]);
          rowBegin += length;
        }
        const auto outputBits = [&] {
          const auto *bits = static_cast<const uint16_t *>(output.contents());
          return std::vector<uint16_t>(bits, bits + uint64_t{total} * latent);
        };
        static_cast<void>(backend.submitCommand(packedGraph.dispatches()));
        const std::vector<uint16_t> packedBits = outputBits();
        static_cast<void>(backend.submitCommand(splitGraph.dispatches()));
        if (outputBits() != packedBits)
          throw std::runtime_error(label + ": Bolt packed and split invariant outputs differ");
        std::vector<double> packedSamples, splitSamples;
        const auto run = [&] {
          packedSamples.push_back(backend.submitCommand(packedGraph.dispatches()).gpuSeconds * 1e3);
          splitSamples.push_back(backend.submitCommand(splitGraph.dispatches()).gpuSeconds * 1e3);
          splitSamples.push_back(backend.submitCommand(splitGraph.dispatches()).gpuSeconds * 1e3);
          packedSamples.push_back(backend.submitCommand(packedGraph.dispatches()).gpuSeconds * 1e3);
        };
        run();
        packedSamples.clear();
        splitSamples.clear();
        for (uint32_t round = 0; round < rounds; ++round) run();
        const double packedMs = medianOf(packedSamples), splitMs = medianOf(splitSamples);
        std::printf("    %s (%u): %.3f | %.3f | %.3f | %s\n", label.c_str(), total,
                    packedMs, splitMs, packedMs / splitMs,
                    packedMs <= splitMs ? "pack" : "split");
      };
      for (const uint32_t width : {2u, 4u})
        for (const uint32_t length : {8u, 32u, 128u})
          runCase(std::vector<uint32_t>(width, length),
                  std::to_string(width) + "x" + std::to_string(length));
      for (const std::vector<uint32_t> &lengths :
           {std::vector<uint32_t>{8, 240}, std::vector<uint32_t>{32, 224},
            std::vector<uint32_t>{64, 192}, std::vector<uint32_t>{32, 64, 128, 256}}) {
        std::string label;
        for (const uint32_t length : lengths) {
          if (!label.empty()) label += "+";
          label += std::to_string(length);
        }
        runCase(lengths, label);
      }
    }
  }
  return 0;
}

int timing(MetalBackend &backend, uint32_t rounds, bool int8, bool packMatrix, Fmt gateUpFormat,
           Fmt downFormat, Fmt sharedFormat, bool a1b) {
  // The 35B shape by default; `a1b` is LFM2.5-8B-A1B's sparse block: 32
  // experts, top 4, intermediate 1792, sigmoid-bias router, no shared expert.
  const uint32_t H = 2048, I = a1b ? 1792 : 512, E = a1b ? 32 : 256,
                 TOPK = a1b ? 4 : 8, kRowsMax = 2048;
  // gate and up hold most of the routed expert weights.
  const MoeShape affineShape{H, E, TOPK, I}, ggufShape{H, E, TOPK, I, WeightLayout::Block32,
                                                       uint32_t(gateUpFormat), !a1b};
  std::mt19937 local(9);
  // Affine: random Q4 slabs with finite scales, the router and shared gate of the routing fixture.
  const auto affineExperts = [&](uint32_t experts, uint32_t n, uint32_t k) {
    const uint64_t parameters = uint64_t{n} * k / 64;
    const uint16_t scale = std::bit_cast<uint16_t>(__bf16(0.01f)), bias = std::bit_cast<uint16_t>(__bf16(-0.05f));
    return richengine::test::expertSlabs(
        backend, experts, n, k, "affine-experts", [&](uint32_t, const richengine::test::AffineQ4Planes &planes) {
          for (uint64_t i = 0; i < parameters * 32; ++i) planes.weights[i] = uint8_t(local());
          std::fill_n(planes.scales, parameters, scale);
          std::fill_n(planes.biases, parameters, bias);
        });
  };
  const auto affineRouter = [&](bool routes) {
    const uint64_t elements = uint64_t{256} * H;
    MetalBuffer weights = zeros(backend, elements, "router-weights"),
                scales = zeros(backend, elements / 32, "router-scales"),
                biases = zeros(backend, elements / 32, "router-biases");
    auto *w = static_cast<uint8_t *>(weights.contents());
    auto *sc = static_cast<__bf16 *>(scales.contents());
    for (uint32_t e = 0; e < 256; ++e) {
      if (!routes) break;
      w[(uint64_t(e / 64) * 256 + e) * 64 + e % 64] = 1;
      sc[(e / 64) * 256 + e] = __bf16(4.0f);
    }
    return richengine::ops::Q8Projection{{weights, scales, biases}, 256, H};
  };
  MoeWeights affine = richengine::ops::AffineMoeWeights{
      .router = affineRouter(true),
      .expertGate = affineExperts(E, I, H),
      .expertUp = affineExperts(E, I, H),
      .expertDown = affineExperts(E, H, I),
      .sharedGate = affineExperts(1, I, H),
      .sharedUp = affineExperts(1, I, H),
      .sharedDown = affineExperts(1, H, I),
      .sharedScalarGate = affineRouter(false),
  };
  // GGUF: the same routing in an F32 router.
  const auto planes = [&](Fmt f, uint32_t rows, uint32_t k) {
    std::uniform_real_distribution<float> d(0.0005f, 0.004f);
    const std::vector<uint8_t> native = makeNative(f, rows, k, local, [&] { return f2h(d(local)); });
    return planeSegment(backend, f, repack(f, native, rows, k, nullptr), rows, k);
  };
  std::vector<float> router(uint64_t{E} * H, 0.0f), sharedGate(H, 0.0f), bias(E, 0.0f);
  for (uint32_t e = 0; e < E; ++e) router[uint64_t{e} * H + e] = 4.0f;
  const QuantizedSegment routerSegment = floatSegment(backend, router, E, H);
  const QuantizedSegment sharedGateSegment =
      a1b ? QuantizedSegment{} : floatSegment(backend, sharedGate, 1, H);
  const QuantizedSegment biasSegment =
      a1b ? floatSegment(backend, bias, 1, E) : QuantizedSegment{};
  MoeWeights gguf;
  gguf = BlockMoeWeights{routerSegment, sharedGateSegment,
                             {planes(gateUpFormat, E * I, H), planes(sharedFormat, I, H)},
                             {planes(gateUpFormat, E * I, H), planes(sharedFormat, I, H)},
                             {planes(downFormat, E * H, I), planes(sharedFormat, H, I)},
                             biasSegment};
  // Rows route to 8 of a pool of 24 experts per lane of 8 rows (decode) or of all 256 (prefill).
  const auto input = [&](uint32_t rows, uint32_t pool) {
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::vector<float> x(uint64_t{rows} * H);
    std::vector<uint32_t> experts(E);
    std::iota(experts.begin(), experts.end(), 0u);
    for (uint32_t r = 0; r < rows; ++r) {
      if (r % 8 == 0) std::shuffle(experts.begin(), experts.end(), local);
      std::vector<uint32_t> candidates(experts.begin(), experts.begin() + pool);
      std::shuffle(candidates.begin(), candidates.end(), local);
      for (uint32_t k = 0; k < H; ++k) x[uint64_t{r} * H + k] = bf16(k < E ? 0.05f * unit(local) : unit(local));
      for (uint32_t rank = 0; rank < TOPK; ++rank) x[uint64_t{r} * H + candidates[rank]] = bf16(1.0f - 0.05f * rank);
    }
    return x;
  };
  MoeBuffers b;
  b.residual = zeros(backend, uint64_t{kRowsMax} * H * 2, "residual");
  b.output = zeros(backend, uint64_t{kRowsMax} * H * 2, "output");
  const richengine::ops::ExecutionPlans plans(backend.capabilities());
  const auto time = [&](const MoeWeights &weights, const MoePlan &plan) {
    allocate(backend, b, plan);
    CommandGraph graph;
    MoE::add(graph, b, weights, plan);
    std::vector<double> samples;
    for (uint32_t i = 0; i < rounds + 1; ++i) {
      const double seconds = backend.submitCommand(graph.dispatches()).gpuSeconds;
      if (i) samples.push_back(seconds * 1e3);   // the first round warms the pipelines
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
  };
  const MoeGgufTile device = richengine::ops::moeGgufTile(
      richengine::ops::DevicePolicy::of(backend.capabilities()), ggufShape);
  const MoeGgufTile other = device == MoeGgufTile::Register ? MoeGgufTile::Staged : MoeGgufTile::Register;
  printf("%s, GPU family %u, %u cores: median GPU ms per MoE layer of %u rounds\n",
         backend.capabilities().deviceName.c_str(), backend.capabilities().appleGpuFamily,
         backend.capabilities().gpuCoreCount, rounds);
  if (packMatrix) {
    const auto rowView = [&](const MetalBuffer &buffer, uint32_t row, uint32_t rows) {
      return buffer.subview(uint64_t{row} * H * 2, uint64_t{rows} * H * 2);
    };
    const auto allocateMaximum = [&](const std::vector<MoePlan> &planList) {
      for (const MoeScratchField &field : kMoeScratchFields) {
        uint64_t bytes = 0;
        for (const MoePlan &plan : planList)
          bytes = std::max(bytes, plan.workspace().*field.bytes);
        b.scratch.*field.buffer = zeros(backend, bytes, "moe-scratch");
      }
    };
    const auto medianOf = [](std::vector<double> samples) {
      std::sort(samples.begin(), samples.end());
      return samples[samples.size() / 2];
    };
    printf("  pack matrix: invariant packed graph against per-sequence invariant graphs\n");
    printf("  rows (total): packed ms | split ms | packed/split | choice\n");
    std::fflush(stdout);
    b.residual = zeros(backend, uint64_t{kRowsMax} * H * 2, "matrix-residual");
    b.output = zeros(backend, uint64_t{kRowsMax} * H * 2, "matrix-output");
    const auto runCase = [&](const std::vector<uint32_t> &lengths,
                             const std::string &label) {
      const uint32_t total =
          std::accumulate(lengths.begin(), lengths.end(), uint32_t{0});
      b.input = bfloatBuffer(backend, input(total, E), "matrix-input");
      const MoePlan packedPlan = plans.moePrefill(ggufShape, total);
      allocate(backend, b, packedPlan);
      CommandGraph packedGraph;
      MoE::add(packedGraph, b, gguf, packedPlan);
      std::vector<MoePlan> splitPlans;
      for (const uint32_t length : lengths)
        splitPlans.push_back(plans.moePrefill(ggufShape, length));
      allocateMaximum(splitPlans);
      CommandGraph splitGraph;
      uint32_t rowBegin = 0;
      for (size_t sequence = 0; sequence < lengths.size(); ++sequence) {
        const uint32_t length = lengths[sequence];
        MoeBuffers slice = b;
        slice.input = rowView(b.input, rowBegin, length);
        slice.residual = rowView(b.residual, rowBegin, length);
        slice.output = rowView(b.output, rowBegin, length);
        MoE::add(splitGraph, slice, gguf, splitPlans[sequence]);
        rowBegin += length;
      }
      const auto outputBits = [&] {
        const auto *bits = static_cast<const uint16_t *>(b.output.contents());
        return std::vector<uint16_t>(bits, bits + uint64_t{total} * H);
      };
      static_cast<void>(backend.submitCommand(packedGraph.dispatches()));
      const std::vector<uint16_t> packedBits = outputBits();
      static_cast<void>(backend.submitCommand(splitGraph.dispatches()));
      if (outputBits() != packedBits)
        throw std::runtime_error(label + ": packed and split invariant outputs differ");
      std::vector<double> packedSamples, splitSamples;
      const auto run = [&] {
        packedSamples.push_back(backend.submitCommand(packedGraph.dispatches()).gpuSeconds * 1e3);
        splitSamples.push_back(backend.submitCommand(splitGraph.dispatches()).gpuSeconds * 1e3);
        splitSamples.push_back(backend.submitCommand(splitGraph.dispatches()).gpuSeconds * 1e3);
        packedSamples.push_back(backend.submitCommand(packedGraph.dispatches()).gpuSeconds * 1e3);
      };
      run();
      packedSamples.clear();
      splitSamples.clear();
      for (uint32_t round = 0; round < rounds; ++round) run();
      const double packedMs = medianOf(packedSamples), splitMs = medianOf(splitSamples);
      printf("  %s (%u): %.3f | %.3f | %.3f | %s\n", label.c_str(), total,
             packedMs, splitMs, packedMs / splitMs,
             packedMs <= splitMs ? "pack" : "split");
      std::fflush(stdout);
    };
    for (const uint32_t width : {2u, 4u})
      for (const uint32_t length : {8u, 16u, 32u, 64u, 128u, 256u})
        runCase(std::vector<uint32_t>(width, length),
                std::to_string(width) + "x" + std::to_string(length));
    for (const std::vector<uint32_t> &lengths :
         {std::vector<uint32_t>{8, 240}, std::vector<uint32_t>{32, 224},
          std::vector<uint32_t>{64, 192}, std::vector<uint32_t>{8, 16, 32, 64},
          std::vector<uint32_t>{16, 16, 16, 192},
          std::vector<uint32_t>{32, 64, 128, 256}}) {
      std::string label;
      for (const uint32_t length : lengths) {
        if (!label.empty()) label += "+";
        label += std::to_string(length);
      }
      runCase(lengths, label);
    }
    return 0;
  }
  if (int8) {
    // The staged prefill passes against the int8 ones: forced off and on at
    // the same plan, as upstream's `int8` mode A/Bs them. The "plan" column
    // asks the real gate — moeConfig over a shape whose int8Experts every
    // resident AF block sets (TargetModelGeometry::moeInt8Experts).
    const auto passes = [&](uint32_t rows, bool on) {
      MoeConfig config = plans.moePrefill(ggufShape, rows).configuration();
      config.int8Passes = on;
      return MoE::prefillPlan(ggufShape, rows, config);
    };
    MoeShape int8Shape = ggufShape;
    int8Shape.int8Experts = true;
    // Warm the clocks as the default mode's 2048-row chunk does.
    b.input = bfloatBuffer(backend, input(kRowsMax, E), "input");
    static_cast<void>(time(gguf, passes(kRowsMax, false)));
    printf("  rows | routes per expert | rows per routed expert | staged ms | int8 ms | int8/staged | tile | "
           "plan\n");
    for (const uint32_t rows : {64u, 96u, 128u, 160u, 192u, 256u, 320u, 384u, 512u, 768u, 1024u, 2048u}) {
      const MoePlan stagedPlan = passes(rows, false), int8Plan = passes(rows, true);
      b.input = bfloatBuffer(backend, input(rows, E), "input");
      const double staged = time(gguf, stagedPlan), quantized = time(gguf, int8Plan),
                   staged2 = time(gguf, stagedPlan), quantized2 = time(gguf, int8Plan);
      const double before = (staged + staged2) / 2, after = (quantized + quantized2) / 2;
      // The rows each routed expert of this chunk's routes took on average:
      // its routes over the distinct experts the last run selected (the
      // routes are the staged and int8 plans' alike — the same input rows).
      const auto *selected = static_cast<const uint32_t *>(b.scratch.selectedExperts.contents());
      std::vector<uint8_t> seen(E, 0);
      uint32_t distinct = 0;
      for (uint64_t route = 0; route < uint64_t{rows} * ggufShape.routesPerToken(); ++route)
        if (selected[route] < E && !seen[selected[route]]++) ++distinct;
      const double perExpert = double(rows) * TOPK / std::max(distinct, 1u);
      printf("  %4u | %5.2f | %6.2f | %.4f | %.4f | %.3f | M%u | %s\n", rows, double(rows) * TOPK / E,
             perExpert, before, after, after / before,
             uint32_t(stagedPlan.configuration().expertTile),
             plans.moePrefill(int8Shape, rows).configuration().int8Passes ? "int8" : "staged");
    }
    return 0;
  }
  // Prefill chunks first: they also bring the GPU clocks up for the short decode layers.
  b.input = bfloatBuffer(backend, input(kRowsMax, E), "input");
  const double affinePrefill = time(affine, plans.moePrefill(affineShape, kRowsMax));
  printf("  prefill %u rows: affine %.3f  gguf %.3f\n", kRowsMax, affinePrefill,
         time(gguf, plans.moePrefill(ggufShape, kRowsMax)));
  for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
    b.input = bfloatBuffer(backend, input(lanes * 8, a1b ? E : 24), "input");
    MoeConfig config = plans.moeDecode(ggufShape, lanes, 8).configuration();
    config.ggufTile = other;
    if (other == MoeGgufTile::Register) config.expertTile = richengine::ops::MoeExpertTile::M8;
    const double a = time(affine, plans.moeDecode(affineShape, lanes, 8));
    const double g = time(gguf, plans.moeDecode(ggufShape, lanes, 8));
    const double o = time(gguf, MoE::decodePlan(ggufShape, lanes, 8, config));
    const double ap = time(affine, plans.moePrefill(affineShape, lanes * 8));
    const double gp = time(gguf, plans.moePrefill(ggufShape, lanes * 8));
    printf("  decode B%u: affine %.3f  gguf %s %.3f  gguf %s %.3f  | prefill chunk of %u rows: affine %.3f  "
           "gguf %.3f\n",
           lanes, a, device == MoeGgufTile::Register ? "register" : "staged", g,
           other == MoeGgufTile::Register ? "register" : "staged", o, lanes * 8, ap, gp);
  }
  for (const uint32_t rows : {64u, 128u, 256u, 512u}) {
    b.input = bfloatBuffer(backend, input(rows, E), "input");
    const double ap = time(affine, plans.moePrefill(affineShape, rows));
    const double gp = time(gguf, plans.moePrefill(ggufShape, rows));
    printf("  prefill chunk of %u rows: affine %.3f  gguf %.3f\n", rows, ap, gp);
  }
  // Where the time goes: every dispatch replayed as its own command.
  for (const auto &[label, weights, plan] :
       {std::tuple{"affine prefill", &affine, plans.moePrefill(affineShape, kRowsMax)},
        std::tuple{"gguf prefill", &gguf, plans.moePrefill(ggufShape, kRowsMax)},
        std::tuple{"affine B1", &affine, plans.moeDecode(affineShape, 1, 8)},
        std::tuple{"gguf B1", &gguf, plans.moeDecode(ggufShape, 1, 8)},
        std::tuple{"affine B4", &affine, plans.moeDecode(affineShape, 4, 8)},
        std::tuple{"gguf B4", &gguf, plans.moeDecode(ggufShape, 4, 8)}}) {
    b.input = bfloatBuffer(backend, input(plan.rows(), plan.rows() == kRowsMax || a1b ? E : 24), "input");
    allocate(backend, b, plan);
    CommandGraph graph;
    MoE::add(graph, b, *weights, plan);
    std::map<std::string, double> spent;
    for (uint32_t i = 0; i < rounds; ++i)
      for (const auto &[name, seconds] : richengine::benchmark::replayDispatches(backend, graph.dispatches()))
        spent[name] += seconds * 1e3 / rounds;
    printf("  %s:", label);
    for (const auto &[name, ms] : spent) printf(" %s %.3f", name.c_str(), ms);
    printf("\n");
  }
  return 0;
}

} // namespace

int main(int argc, const char *argv[]) {
  if (argc > 2 && std::string_view(argv[2]) == "boltroutes") {
    if (argc < 4 || argc > 5) {
      std::cerr << "usage: gguf-moe-benchmark <metallib> boltroutes <fixture> [rounds]\n";
      return 2;
    }
    @autoreleasepool {
      try {
        MetalBackend backend(argv[1]);
        return boltRouteTiming(backend, argv[3], argc == 5 ? std::stoul(argv[4]) : 20);
      } catch (const std::exception &error) {
        std::cerr << "gguf-moe-benchmark: " << error.what() << '\n';
        return 1;
      }
    }
  }
  const bool boltPack = argc > 2 && std::string_view(argv[2]) == "boltpack";
  if (argc > 2 && (std::string_view(argv[2]) == "bolt" || boltPack)) {
    if (argc > 4) {
      std::cerr << "usage: gguf-moe-benchmark <metallib> [bolt|boltpack] [rounds]\n";
      return 2;
    }
    setenv("RICHENGINE_MOE_INDIRECT_DISPATCH", "1", 1);
    @autoreleasepool {
      try {
        MetalBackend backend(argv[1]);
        return boltTiming(backend, argc == 4 ? std::stoul(argv[3]) : 20, boltPack);
      } catch (const std::exception &error) {
        std::cerr << "gguf-moe-benchmark: " << error.what() << '\n';
        return 1;
      }
    }
  }
  // `int8` runs the opt-in RICHENGINE_PREFILL_FAST_INT8 passes, whose plan
  // gate reads modelPolicy().prefillFastInt8 — arm it before anything reads
// tuning() or modelPolicy(), as gguf-prefill-int8's binary does.
  const bool int8 = argc > 2 && std::string_view(argv[2]) == "int8";
  const bool packMatrix = argc > 2 && std::string_view(argv[2]) == "packmatrix";
  if (int8) setenv("RICHENGINE_PREFILL_FAST_INT8", "1", 1);
  @autoreleasepool {
    const bool a1b = argc > 1 && std::string_view(argv[argc - 1]) == "a1b";
    std::vector<const char *> args(argv, argv + argc - (a1b ? 1 : 0));
    if (int8 || packMatrix) args.erase(args.begin() + 2);
    const size_t count = args.size();
    // The int8 passes take the MLX affine formats alone
    // (gguf_prefill_int8_format): af4 throughout by default.
    const Fmt gateUp = count > 3 ? fmtNamed(args[3]) : int8 ? AF4 : Q4K,
              down = count > 4 ? fmtNamed(args[4]) : int8 ? AF4 : Q5K,
              shared = count > 5 ? fmtNamed(args[5]) : int8 ? AF4 : Q80;
    if (count < 2 || count > 6 || gateUp == FMT_COUNT || down == FMT_COUNT || shared == FMT_COUNT) {
      std::cerr << "usage: gguf-moe-benchmark <metallib> [int8|packmatrix] [rounds] [gate/up format] [down format] "
                   "[shared format] [a1b]\n";
      return 2;
    }
    try {
      MetalBackend backend(args[1]);
      return timing(backend, count > 2 ? std::stoul(args[2]) : 20, int8, packMatrix, gateUp, down, shared, a1b);
    } catch (const std::exception &error) {
      std::cerr << "gguf-moe-benchmark: " << error.what() << '\n';
      return 1;
    }
  }
}
