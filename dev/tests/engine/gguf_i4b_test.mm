// Direct packed-int4 Q4_0 decode/prefill kernels (shared/gguf_i4b.metal):
// CPU-built K-major signed nibbles and fp16 scales run through ops::Linear's
// i4b dispatch and are checked against fp64 GGML-dequantized rows.
#include "GgufFormatReference.hpp"
#include "TestBuffers.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "ops/Linear.hpp"
#include "tuning/LinearNumerics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace richengine;
using namespace richengine::ops;
using namespace gguf_reference;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::ops::tuning::bf16ToFloat;
using richengine::ops::tuning::floatToBf16;

namespace {
std::mt19937 rng(11);
int failures = 0;
void fail(const std::string &s) { std::cout << "  FAIL " << s << '\n'; ++failures; }

MetalBuffer upload(MetalBackend &backend, const void *data, uint64_t bytes) {
  MetalBuffer b = test::sharedBuffer(backend, bytes);
  std::memcpy(b.contents(), data, bytes);
  return b;
}

// Q4_0 native rows -> plane0 [K][N] signed nibbles, meta [K/32][N] fp16.
QuantizedSegment directTensor(MetalBackend &backend, std::vector<uint8_t> &native, uint32_t N, uint32_t K) {
  const uint32_t groups = K / 32;
  std::vector<uint8_t> codes(uint64_t{K} * N / 2), scales(uint64_t{groups} * N * 2);
  const uint32_t rowBytes = groups * 18;
  for (uint32_t n = 0; n < N; n += 2)
    for (uint32_t g = 0; g < groups; ++g) {
      for (uint32_t r = 0; r < 2; ++r) {
        const uint8_t *block = native.data() + uint64_t{n + r} * rowBytes + g * 18;
        uint16_t d;
        std::memcpy(&d, block, 2);
        std::memcpy(scales.data() + (uint64_t{g} * N + n + r) * 2, &d, 2);
      }
      for (uint32_t e = 0; e < 32; ++e) {
        uint8_t pair = 0;
        for (uint32_t r = 0; r < 2; ++r) {
          const uint8_t *block = native.data() + uint64_t{n + r} * rowBytes + g * 18;
          const uint8_t q = block[2 + (e & 15)];
          const uint8_t code = (e < 16 ? q & 15 : q >> 4) ^ uint8_t(8);
          pair |= code << (4 * r);
        }
        codes[(uint64_t{g} * 32 + e) * (N / 2) + n / 2] = pair;
      }
    }
  QuantizedSegment s = QuantizedSegment::planes(GGUF_FMT_Q40, N, K,
      upload(backend, codes.data(), codes.size()), MetalBuffer{}, upload(backend, scales.data(), scales.size()));
  s.i4b = true;
  return s;
}

std::vector<float> activations(uint32_t rows, uint32_t width) {
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> x(uint64_t{rows} * width);
  for (float &v : x) v = bf16ToFloat(floatToBf16(unit(rng)));
  return x;
}
std::vector<uint16_t> bf16rows(const std::vector<float> &x, uint32_t width, uint32_t rows, uint32_t storage) {
  std::vector<uint16_t> out(uint64_t{storage} * width, 0x7fc0);
  for (uint64_t i = 0; i < uint64_t{rows} * width; ++i) out[i] = floatToBf16(x[i]);
  return out;
}

struct Run { std::vector<uint16_t> output; std::vector<std::string> kernels; };
Run run(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
        const std::vector<uint16_t> &x) {
  const LinearWorkload w = plan.workload();
  const auto [n, k] = w.matrix;
  const uint32_t storage = plan.storageRows();
  MetalBuffer input = upload(backend, x.data(), x.size() * 2);
  MetalBuffer output = test::sharedBuffer(backend, uint64_t{storage} * n * 2);
  std::memset(output.contents(), 0xff, uint64_t{storage} * n * 2);
  const LinearScratchSize z = plan.scratchSize();
  const auto alloc = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : MetalBuffer{}; };
  LinearScratch scratch{alloc(z.input), alloc(z.sums), alloc(z.partials), alloc(z.counters)};
  if (scratch.counters) std::memset(scratch.counters.contents(), 0, z.counters);
  LinearBuffers buffers{.input = input, .output = output, .scratch = scratch};
  CommandGraph graph;
  static_cast<void>(linear.add(graph, buffers, p, plan));
  std::vector<std::string> names;
  for (const auto &d : graph.dispatches()) names.push_back(d.pipelineName);
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  const auto *out = static_cast<const uint16_t *>(output.contents());
  return {std::vector<uint16_t>(out, out + uint64_t{storage} * n), names};
}

struct RunF32 { std::vector<float> output; };
// The fp32 decode epilogue isolates the MMA's fp32 reduction error from
// bf16 output quantization.
RunF32 runF32(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
              const std::vector<uint16_t> &x) {
  const LinearWorkload w = plan.workload();
  const auto [n, k] = w.matrix;
  const uint32_t storage = plan.storageRows();
  MetalBuffer input = upload(backend, x.data(), x.size() * 2);
  MetalBuffer output = test::sharedBuffer(backend, uint64_t{storage} * n * 4);
  std::memset(output.contents(), 0xff, uint64_t{storage} * n * 4);
  const LinearScratchSize z = plan.scratchSize();
  const auto alloc = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : MetalBuffer{}; };
  LinearScratch scratch{alloc(z.input), alloc(z.sums), alloc(z.partials), alloc(z.counters)};
  if (scratch.counters) std::memset(scratch.counters.contents(), 0, z.counters);
  LinearBuffers buffers{.input = input, .output = output, .scratch = scratch};
  CommandGraph graph;
  static_cast<void>(linear.add(graph, buffers, p, plan));
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  const auto *out = static_cast<const float *>(output.contents());
  return {std::vector<float>(out, out + uint64_t{storage} * n)};
}

// One decode tile's fp32 outputs against serial fp64. Q4_0 products of a
// bf16 activation and a signed int4 are exact in fp32, so this interval is
// accumulation and scale rounding rather than output-format tolerance.
void checkF32(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 256, K = 512, rows = 32;
  std::vector<uint8_t> native = makeNative(Q40, N, K, rng);
  QuantizedSegment segment = directTensor(backend, native, N, K);
  BlockWeights blocks;
  blocks.segments.push_back(segment);
  Projection projection(N, K, std::move(blocks));
  LinearWorkload workload{{N, K}, rows, LinearPhase::Decode, LinearEpilogue::None, WeightLayout::Block32};
  const LinearPlan plan = Linear::plan(workload, {.tile = LinearTile::GgufStaged, .splits = 1}, FloatOutput::Float32);
  const uint32_t storage = plan.storageRows();
  const std::vector<float> x = activations(rows, K);
  const RunF32 got = runF32(backend, linear, plan, projection, bf16rows(x, K, rows, storage));
  uint64_t wrong = 0;
  double worst = 0;
  std::vector<float> weights(K);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t n = 0; n < N; ++n) {
      rowValues(Q40, native.data() + uint64_t{n} * rowBytes(Q40, K), K, weights.data());
      double want = 0;
      for (uint32_t k = 0; k < K; ++k) want += double(x[uint64_t{r} * K + k]) * weights[k];
      const float out = got.output[uint64_t{r} * N + n];
      const double tolerance = 3e-6 + 2e-5 * std::fabs(want);
      const double error = std::fabs(out - want);
      worst = std::max(worst, error);
      if (!std::isfinite(out) || error > tolerance) ++wrong;
    }
  if (wrong) fail("decode fp32 interval: " + std::to_string(wrong) + " outputs off, worst " + std::to_string(worst));
  else std::cout << "  ok decode fp32 interval worst " << worst << '\n';
}

void check(MetalBackend &backend, const Linear &linear, uint32_t rows, uint32_t splits, bool prefill) {
  constexpr uint32_t N = 256, K = 512;
  std::vector<uint8_t> native = makeNative(Q40, N, K, rng);
  QuantizedSegment segment = directTensor(backend, native, N, K);
  BlockWeights blocks;
  blocks.segments.push_back(segment);
  Projection projection(N, K, std::move(blocks));
  LinearWorkload workload{{N, K}, rows, prefill ? LinearPhase::Prefill : LinearPhase::Decode,
                          LinearEpilogue::None, WeightLayout::Block32};
  LinearConfig config{.tile = prefill ? LinearTile::GgufPrefill : LinearTile::GgufStaged, .splits = splits};
  const LinearPlan plan = Linear::plan(workload, config, FloatOutput::BFloat16);
  const uint32_t storage = plan.storageRows();
  const std::vector<float> x = activations(rows, K);
  const Run got = run(backend, linear, plan, projection, bf16rows(x, K, rows, storage));
  const std::string what = (prefill ? std::string("prefill") : "decode") + std::string(" rows ") +
                           std::to_string(rows) + " split " + std::to_string(splits);
  const std::string wantKernel = prefill ? "gguf_prefill_q40i4_a"
      : "gguf_decode_q40i4_m" + std::to_string(plan.storageRows()) + "_a";
  if (std::find(got.kernels.begin(), got.kernels.end(), wantKernel) == got.kernels.end())
    fail(what + ": " + wantKernel + " did not run");
  uint64_t wrong = 0;
  double worst = 0;
  std::vector<float> weights(K);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t n = 0; n < N; ++n) {
      rowValues(Q40, native.data() + uint64_t{n} * rowBytes(Q40, K), K, weights.data());
      double want = 0;
      for (uint32_t k = 0; k < K; ++k) want += double(x[uint64_t{r} * K + k]) * weights[k];
      const float out = bf16ToFloat(got.output[uint64_t{r} * N + n]);
      const double tolerance = 2e-3 + 5e-4 * std::fabs(want);
      const double error = std::fabs(out - want);
      worst = std::max(worst, error);
      if (!std::isfinite(out) || error > tolerance) {
        if (wrong < 3)
          std::cout << "    " << what << " r" << r << " c" << n << " got " << out << " want " << want << '\n';
        ++wrong;
      }
    }
  if (wrong) fail(what + ": " + std::to_string(wrong) + " outputs off, worst " + std::to_string(worst));
  else std::cout << "  ok " << what << " worst " << worst << '\n';
}
// Median GPU seconds of one complete staged decode command. This is a
// microbenchmark of kernel occupancy and traffic, not a model-quality gate.
double benchGpuSeconds(MetalBackend &backend, const Linear &linear, QuantizedSegment segment,
                       uint32_t N, uint32_t K, uint32_t rows, const std::vector<float> &x) {
  BlockWeights blocks;
  blocks.segments.push_back(segment);
  Projection projection(N, K, std::move(blocks));
  LinearWorkload workload{{N, K}, rows, LinearPhase::Decode, LinearEpilogue::None, WeightLayout::Block32};
  const LinearPlan plan = linear.plan(workload, projection);
  const uint32_t storage = plan.storageRows();
  const std::vector<uint16_t> packed = bf16rows(x, K, rows, storage);
  MetalBuffer input = upload(backend, packed.data(), packed.size() * 2);
  MetalBuffer output = test::sharedBuffer(backend, uint64_t{storage} * N * 2);
  const LinearScratchSize z = plan.scratchSize();
  const auto alloc = [&](uint64_t bytes) { return bytes ? test::sharedBuffer(backend, bytes) : MetalBuffer{}; };
  LinearScratch scratch{alloc(z.input), alloc(z.sums), alloc(z.partials), alloc(z.counters)};
  if (scratch.counters) std::memset(scratch.counters.contents(), 0, z.counters);
  LinearBuffers buffers{.input = input, .output = output, .scratch = scratch};
  CommandGraph graph;
  static_cast<void>(linear.add(graph, buffers, projection, plan));
  for (const auto &d : graph.dispatches())
    std::cout << "    dispatch " << d.pipelineName << " grid " << d.threadgroups.x << 'x' << d.threadgroups.y
              << " threads " << d.threadsPerThreadgroup.x << '\n';
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  std::vector<double> times;
  for (uint32_t i = 0; i < 21; ++i) times.push_back(backend.submitCommand(graph.dispatches()).gpuSeconds);
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

void bench(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 4096, K = 4096, rows = 32;
  std::vector<uint8_t> native = makeNative(Q40, N, K, rng);
  QuantizedSegment direct = directTensor(backend, native, N, K);
  const Packed planes = repack(Q40, native, N, K, nullptr);
  QuantizedSegment staged = QuantizedSegment::planes(Q40, N, K,
      upload(backend, planes.w0.data(), planes.w0.size()), MetalBuffer{},
      upload(backend, planes.meta.data(), planes.meta.size()));
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> x(uint64_t{rows} * K);
  for (float &v : x) v = bf16ToFloat(floatToBf16(unit(rng)));
  const double bytes = double(N) * rowBytes(Q40, K);
  for (const uint32_t width : {8u, 16u, 32u}) {
    const double directSeconds = benchGpuSeconds(backend, linear, direct, N, K, width, x);
    const double stagedSeconds = benchGpuSeconds(backend, linear, staged, N, K, width, x);
    std::cout << "  bench N4096 K4096 rows" << width << " direct " << directSeconds * 1e6 << " us ("
              << bytes / directSeconds / 1e9 << " GB/s), staged " << stagedSeconds * 1e6 << " us ("
              << bytes / stagedSeconds / 1e9 << " GB/s), ratio " << stagedSeconds / directSeconds << '\n';
  }
}
} // namespace

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc != 2) {
      std::cerr << "usage: gguf-i4b <production.metallib>\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const Linear linear(backend.capabilities());
      for (const uint32_t rows : {8u, 16u, 32u, 64u})
        for (const uint32_t splits : {1u, 2u, 4u}) check(backend, linear, rows, splits, false);
      check(backend, linear, 128, 1, true);
      checkF32(backend, linear);
      if (std::getenv("RICHENGINE_I4B_BENCH")) bench(backend, linear);
      std::cout << "gguf-i4b: " << (failures ? "FAIL" : "PASS") << '\n';
      return failures ? 1 : 0;
    } catch (const std::exception &e) {
      std::cerr << "gguf-i4b: FAIL: " << e.what() << '\n';
      return 1;
    }
  }
}
