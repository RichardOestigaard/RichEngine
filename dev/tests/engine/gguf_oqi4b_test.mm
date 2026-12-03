// Direct packed-int4 oQ-i4b decode/prefill kernels (shared/gguf_oqi4b.metal):
// CPU-built K-major signed nibbles and bf16 (scale, bias) metadata
// run through ops::Linear's i4b dispatch and are checked against
// fp64 GGML-dequantized rows.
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
using richengine::ops::tuning::ulpBf16;

namespace {
std::mt19937 rng(11);
int failures = 0;
void fail(const std::string &s) { std::cout << "  FAIL " << s << '\n'; ++failures; }

MetalBuffer upload(MetalBackend &backend, const void *data, uint64_t bytes) {
  MetalBuffer b = test::sharedBuffer(backend, bytes);
  std::memcpy(b.contents(), data, bytes);
  return b;
}

// A deterministic nonzero affine correction, exact in fp32. The magnitudes
// are large enough that omitting the correction term fails the fp32 interval.
float correctionValue(uint32_t group, uint32_t column) {
  return static_cast<float>(static_cast<int>(column % 5) - 2) * 0.03125f +
         static_cast<float>(group % 3) * 0.0078125f;
}

// Q4_0 native rows -> oQ-i4b plane0 [K][N] signed nibbles, meta [K/64][N]
// bf16 (scale, bias) pairs. Every target K64 group reads two source Q4_0 blocks; the test first
// copies the even block's scale into the odd one so the target group has one
// scale. Q4_0's signed codes are exactly the direct operand's codes.
QuantizedSegment directTensor(MetalBackend &backend, std::vector<uint8_t> &native, uint32_t N, uint32_t K) {
  const uint32_t groups32 = K / 32, groups = K / 64;
  const uint32_t rowBytes = groups32 * 18;
  // Pairwise equal scales make the native reference and the K64 operand
  // describe the same weights.
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t g = 0; g < groups; ++g) {
      uint16_t d;
      std::memcpy(&d, native.data() + uint64_t{n} * rowBytes + 2 * g * 18, 2);
      // oQ conversion narrows fp16 meta to bf16. Keep the same value in the
      // fp16 native reference so both sides name one real scale exactly.
      const uint16_t canonical = f2h(bf16ToFloat(floatToBf16(h2f(d))));
      std::memcpy(native.data() + uint64_t{n} * rowBytes + 2 * g * 18, &canonical, 2);
      std::memcpy(native.data() + uint64_t{n} * rowBytes + (2 * g + 1) * 18, &canonical, 2);
    }
  std::vector<uint8_t> codes(uint64_t{K} * N / 2), scales(uint64_t{groups} * N * 4);
  for (uint32_t n = 0; n < N; n += 2)
    for (uint32_t g = 0; g < groups; ++g) {
      for (uint32_t r = 0; r < 2; ++r) {
        const uint8_t *block = native.data() + uint64_t{n + r} * rowBytes + 2 * g * 18;
        uint16_t d;
        std::memcpy(&d, block, 2);
        const uint16_t scaleBits = floatToBf16(h2f(d));
        const uint16_t biasBits = floatToBf16(correctionValue(g, n + r));
        std::memcpy(scales.data() + (uint64_t{g} * N + n + r) * 4, &scaleBits, 2);
        std::memcpy(scales.data() + (uint64_t{g} * N + n + r) * 4 + 2, &biasBits, 2);
      }
      for (uint32_t e = 0; e < 64; ++e) {
        uint8_t pair = 0;
        for (uint32_t r = 0; r < 2; ++r) {
          const uint8_t *block = native.data() + uint64_t{n + r} * rowBytes + (2 * g + e / 32) * 18;
          const uint32_t ee = e % 32;
          const uint8_t q = block[2 + (ee & 15)];
          const uint8_t code = (ee < 16 ? q & 15 : q >> 4) ^ uint8_t(8);
          pair |= code << (4 * r);
        }
        codes[(uint64_t{g} * 64 + e) * (N / 2) + n / 2] = pair;
      }
    }
  QuantizedSegment s = QuantizedSegment::planes(GGUF_FMT_AF4, N, K,
      upload(backend, codes.data(), codes.size()), MetalBuffer{}, upload(backend, scales.data(), scales.size()));
  s.oqi4b = true;
  return s;
}

// Native Q4_0 values plus the test's affine correction in each K64 group.
void referenceWeights(const std::vector<uint8_t> &native, uint32_t n, uint32_t K, float *weights) {
  rowValues(Q40, native.data() + uint64_t{n} * rowBytes(Q40, K), K, weights);
  for (uint32_t g = 0; g < K / 64; ++g) {
    uint16_t scaleBits;
    std::memcpy(&scaleBits, native.data() + uint64_t{n} * rowBytes(Q40, K) + 2 * g * 18, 2);
    const float scale = h2f(scaleBits);
    const float bias = bf16ToFloat(floatToBf16(correctionValue(g, n)));
    // The kernel's fp32 evaluation of the exact affine correction.
    const float correction = bias + 8.0f * scale;
    for (uint32_t e = 0; e < 64; ++e) weights[g * 64 + e] += correction;
  }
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
  const uint64_t sumBytes = uint64_t{storage} * (k / 64) * sizeof(float);
  LinearScratch scratch{alloc(std::max(z.input, sumBytes)), alloc(z.sums), alloc(z.partials), alloc(z.counters)};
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
  const uint64_t sumBytes = uint64_t{storage} * (k / 64) * sizeof(float);
  LinearScratch scratch{alloc(std::max(z.input, sumBytes)), alloc(z.sums), alloc(z.partials), alloc(z.counters)};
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
  const std::vector<float> x = activations(rows, K);
  for (const uint32_t splits : {1u, 2u, 4u}) {
    const LinearPlan plan = Linear::plan(workload, {.tile = LinearTile::GgufStaged, .splits = splits}, FloatOutput::Float32);
    const uint32_t storage = plan.storageRows();
    const RunF32 got = runF32(backend, linear, plan, projection, bf16rows(x, K, rows, storage));
    uint64_t wrong = 0;
    double worst = 0;
    std::vector<float> weights(K);
    for (uint32_t r = 0; r < rows; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        referenceWeights(native, n, K, weights.data());
        double want = 0;
        for (uint32_t k = 0; k < K; ++k) want += double(x[uint64_t{r} * K + k]) * weights[k];
        const float out = got.output[uint64_t{r} * N + n];
        const double tolerance = 3e-6 + 2e-5 * std::fabs(want);
        const double error = std::fabs(out - want);
        worst = std::max(worst, error);
        if (!std::isfinite(out) || error > tolerance) ++wrong;
      }
    const std::string what = "decode fp32 interval split " + std::to_string(splits);
    if (wrong) fail(what + ": " + std::to_string(wrong) + " outputs off, worst " + std::to_string(worst));
    else std::cout << "  ok " << what << " worst " << worst << '\n';
  }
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
  const std::string wantKernel = prefill ? "gguf_prefill_oqi4_a"
      : "gguf_decode_oqi4_m" + std::to_string(plan.storageRows()) + "_a";
  const std::string wideKernel = prefill ? "gguf_prefill_oqi4n128_a"
      : "gguf_decode_oqi4n128_m" + std::to_string(plan.storageRows()) + "_a";
  if (std::find(got.kernels.begin(), got.kernels.end(), wantKernel) == got.kernels.end() &&
      std::find(got.kernels.begin(), got.kernels.end(), wideKernel) == got.kernels.end())
    fail(what + ": neither " + wantKernel + " nor " + wideKernel + " ran");
  uint64_t wrong = 0;
  double worst = 0;
  std::vector<float> weights(K);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t n = 0; n < N; ++n) {
      referenceWeights(native, n, K, weights.data());
      double want = 0;
      for (uint32_t k = 0; k < K; ++k) want += double(x[uint64_t{r} * K + k]) * weights[k];
      const float out = bf16ToFloat(got.output[uint64_t{r} * N + n]);
      // bf16 output rounding can choose either neighbor when the fp32 sum's
      // reassociation noise crosses a rounding boundary. One output ulp is
      // therefore representation error, not affine error; the fp32 interval
      // below is the algebraic exactness gate.
      const double tolerance = std::max(ulpBf16(float(want)), ulpBf16(out)) + 3e-6 + 2e-5 * std::fabs(want);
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

// Optional large-N probe: the production lm_head is 130560 rows wide, far
// past the small correctness tile. It checks representative columns without
// a CPU-wide reference pass.
void checkLargeHeadShape(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 130560, K = 2048, rows = 8;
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
  const uint32_t cols[] = {0, 1, 63, 64, 1024, 32767, 32768, 65535, 65536, N - 2, N - 1};
  uint64_t wrong = 0;
  double worst = 0;
  std::vector<float> weights(K);
  for (uint32_t r : {0u, rows - 1})
    for (uint32_t n : cols) {
      referenceWeights(native, n, K, weights.data());
      double want = 0;
      for (uint32_t k = 0; k < K; ++k) want += double(x[uint64_t{r} * K + k]) * weights[k];
      const float out = got.output[uint64_t{r} * N + n];
      const double error = std::fabs(out - want);
      worst = std::max(worst, error);
      if (!std::isfinite(out) || error > 3e-6 + 2e-5 * std::fabs(want)) {
        if (wrong < 8) std::cout << "    large r" << r << " c" << n << " got " << out << " want " << want << '\n';
        ++wrong;
      }
    }
  if (wrong) fail("large head shape: " + std::to_string(wrong) + " outputs off, worst " + std::to_string(worst));
  else std::cout << "  ok large head shape worst " << worst << '\n';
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
  const uint64_t sumBytes = uint64_t{storage} * (K / 64) * sizeof(float);
  LinearScratch scratch{alloc(std::max(z.input, sumBytes)), alloc(z.sums), alloc(z.partials), alloc(z.counters)};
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
      if (std::getenv("RICHENGINE_I4B_LARGE")) checkLargeHeadShape(backend, linear);
      if (std::getenv("RICHENGINE_I4B_BENCH")) bench(backend, linear);
      std::cout << "gguf-i4b: " << (failures ? "FAIL" : "PASS") << '\n';
      return failures ? 1 : 0;
    } catch (const std::exception &e) {
      std::cerr << "gguf-i4b: FAIL: " << e.what() << '\n';
      return 1;
    }
  }
}
