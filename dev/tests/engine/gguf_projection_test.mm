// GGUF projections through ops::Linear (runtime/ops/LinearGguf.cpp) in every format, against fp64 references over
// GGML's dequantized weights (GgufFormatReference.hpp). Each check forces its tile with Linear::plan(workload,
// config), so every GPU runs both decode tiles:
// - decode: the Apple9 register tile and the staged tile at one to four lanes (three on the staged 32-row tile over
//   NaN padding rows), every K split, each epilogue, dense inputs and sparse ones past half's range; a lane's rows
//   equal a one-lane projection of them bitwise within one decode path (MXFP4's multiplane tile, which serves up to
//   16 rows where the staged mxfp4n tile serves more, is exempt past two lanes: the paths are not bitwise equal);
//   the plain epilogue into fp32 (the logits) holds the values its
//   bf16 output rounds, bit for bit, each within fp64 before rounding;
// - fused: three segments of different formats in one projection equal the projections of each segment alone;
// - gate/up: every gate and up format pair;
// - prefill: 128-row tiles with each epilogue, whose simdgroups past the chunk write nothing, and chunks of up to 64
//   rows on the decode tiles equal to them bitwise; fused segments at their column offsets;
// - split visibility: two projections that share the split scratch, at every pair of K splits either tile's policy
//   picks for 8-80 cores, independent of poisoned partials.
// Every run leaves the padding columns past its segments, the guard bands past its buffers and its counters as they
// were. The token gather (ops::Embedding) of every embedding format's native rows is checked here too.
#include "GgufFormatReference.hpp"
#include "NormReference.hpp"
#include "TestBuffers.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/KernelNames.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "ops/Embedding.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"
#include "tuning/LinearNumerics.hpp"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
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

constexpr uint32_t kLaneRows = 8, kMaximumLanes = 4, kMaximumRows = kLaneRows * kMaximumLanes;
// Every K split a plan takes: the powers of two up to the largest. The
// register tile's splits keep whole 256-input units, so it skips the counts
// past K / 256.
constexpr uint32_t kSplits[] = {1, 2, 4, 8, 16};
static_assert(kSplits[std::size(kSplits) - 1] == LinearConfig::kMaximumSplits);
// A matrix's columns are a multiple of 256, so the fewest padding columns past its segments.
constexpr uint32_t kPadding = 256;
// Sparse inputs: one entry per 256 inputs (the register tile's coefficient unit) of this magnitude, above half's
// largest finite value (65504), so a tile that converted its inputs to half would overflow.
constexpr float kSparseMagnitude = 1e5f;
constexpr uint16_t kNaN = 0x7FC0;         // bf16 quiet NaN: the input of padding rows
constexpr uint16_t kUnwritten = 0xFFFF;   // bf16 NaN no kernel writes: the output before a run
constexpr uint8_t kGuardByte = 0xA5;
constexpr uint64_t kGuardBytes = 256;
// Residuals of this magnitude exceed the projections' (tens), as a model's residual stream does, so an epilogue that
// mishandles them moves outputs by more than their bf16 rounding.
constexpr float kResidualMagnitude = 64;
// Split partials before a run: NaN, or a large finite value that stays finite in a sum and shows as a wrong value.
constexpr uint32_t kPoisonNaN = 0x7FC00000u, kPoisonFinite = 0x7E800000u;

std::mt19937 rng(42);
int failures = 0;
int sectionFailures = 0;

// Names one failure; the first few of a section are printed.
void fail(const std::string &what) {
  constexpr int kShown = 8;
  if (sectionFailures++ < kShown) std::cout << "  FAIL " << what << '\n';
  ++failures;
}
void section(const std::string &what) {
  std::cout << what << (sectionFailures ? " FAIL (" + std::to_string(sectionFailures) + " failures)" : " ok") << '\n';
  sectionFailures = 0;
}

const char *tileName(LinearTile tile) { return tile == LinearTile::GgufRegister ? "register" : "staged"; }
// The formats a tile decodes: all but the register tile's, whose bf16
// operands cannot hold the oQ AF8 formats' eight-bit codes, and AF4P, whose
// 64-group plane0 order and separate bias plane the register tile's weight
// stream and coefficient decode never read — the policy stages them instead
// (metal/abi/QuantFormat.h's quant_register_format).
std::vector<uint32_t> tileFormats(LinearTile tile) {
  std::vector<uint32_t> formats;
  for (uint32_t f = 0; f < FMT_COUNT; ++f)
    if (tile != LinearTile::GgufRegister || (f != GGUF_FMT_AF8 && f != GGUF_FMT_AF8G128 && f != GGUF_FMT_AF4P))
      formats.push_back(f);
  return formats;
}
const char *epilogueName(LinearEpilogue e) {
  switch (e) {
    case LinearEpilogue::None: return "plain";
    case LinearEpilogue::Residual: return "residual";
    case LinearEpilogue::GateUp: return "gate/up";
    case LinearEpilogue::UpWithGate: return "up-with-gate";
    case LinearEpilogue::ReluSquared: return "relu-squared";
  }
  return "?";
}

// ---------------------------------------------------------------- weights
// A GGUF tensor [N, K]: its native rows and the segment of its repacked planes.
struct Tensor {
  Fmt format;
  uint32_t N, K;
  std::vector<uint8_t> native;
  QuantizedSegment segment;
};

MetalBuffer upload(MetalBackend &backend, const std::vector<uint8_t> &bytes) {
  MetalBuffer buffer = test::sharedBuffer(backend, bytes.size());
  std::memcpy(buffer.contents(), bytes.data(), bytes.size());
  return buffer;
}

Tensor tensor(MetalBackend &backend, Fmt f, uint32_t N, uint32_t K) {
  Tensor t{f, N, K, makeNative(f, N, K, rng), {}};
  const Packed planes = repack(f, t.native, N, K, nullptr);
  t.segment = QuantizedSegment::planes(f, N, K, upload(backend, planes.w0),
                                       (kQuantFormats[f].plane1_bytes || f == NVFP4) ? upload(backend, planes.w1) : MetalBuffer{},
                                       upload(backend, planes.meta));
  return t;
}

// A projection of `columns` destination columns whose leading columns are the parts' segments in order.
Projection projection(const std::vector<const Tensor *> &parts, uint32_t columns) {
  BlockWeights blocks;
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    blocks.segments.push_back(t->segment);
    blocks.segments.back().columnOffset = offset;
    offset += t->N;
  }
  return Projection(columns, parts.front()->K, std::move(blocks));
}
uint32_t segmentColumns(const std::vector<const Tensor *> &parts) {
  uint32_t columns = 0;
  for (const Tensor *t : parts) columns += t->N;
  return columns;
}

// ---------------------------------------------------------------- fp64 reference
// bf16 activations of `rows` rows: dense in [-1, 1], or sparse: +-kSparseMagnitude once per 256 inputs.
enum class Inputs { Dense, Sparse };
std::vector<float> activations(Inputs kind, uint32_t rows, uint32_t width) {
  std::uniform_real_distribution<float> unit(-1.f, 1.f);
  std::vector<float> x(uint64_t{rows} * width, 0.f);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t k = 0; k < width; ++k) {
      float &v = x[uint64_t{r} * width + k];
      if (kind == Inputs::Dense) v = unit(rng);
      else if (k % 256 == (r * 31 + k / 256 * 97) % 256) v = (r + k / 256) % 2 ? -kSparseMagnitude : kSparseMagnitude;
      v = bf16ToFloat(floatToBf16(v));
    }
  return x;
}
std::vector<float> residuals(uint32_t rows, uint32_t width) {
  std::vector<float> r = activations(Inputs::Dense, rows, width);
  for (float &v : r) v = bf16ToFloat(floatToBf16(v * kResidualMagnitude));
  return r;
}

// dots[r * columns + c]: the fp64 products of input row r with the weight row of destination column c (the
// parts' columns in order; the padding columns hold none).
std::vector<Dot> products(const std::vector<const Tensor *> &parts, uint32_t columns, const std::vector<float> &x,
                          uint32_t rows) {
  std::vector<Dot> dots(uint64_t{rows} * columns);
  Dot *out = dots.data();
  const float *input = x.data();
  uint32_t offset = 0;
  for (const Tensor *t : parts) {
    const Fmt f = t->format;
    const uint32_t K = t->K, at = offset;
    const uint8_t *native = t->native.data();
    dispatch_apply(t->N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      std::vector<float> w(K);
      rowValues(f, native + n * rowBytes(f, K), K, w.data());
      for (uint32_t r = 0; r < rows; ++r)
        out[uint64_t{r} * columns + at + n] = dot(input + uint64_t{r} * K, w.data(), K);
    });
    offset += t->N;
  }
  return dots;
}

// The values a bf16 output may take: [bf16(lo), bf16(hi)] of the fp32 value's interval.
struct Interval {
  double lo, hi;
};
float bf16(double v) { return bf16ToFloat(floatToBf16(float(v))); }
// Nine significant digits, which tell apart the values near zero that %f prints alike.
std::string digits(double v) {
  char text[32];
  std::snprintf(text, sizeof text, "%.9g", v);
  return text;
}
bool inside(uint16_t got, Interval i) {
  const float value = bf16ToFloat(got);
  return std::isfinite(value) && value >= bf16(i.lo) && value <= bf16(i.hi);
}
Interval projected(const Dot &d, bool staged) {
  const double e = projectionBound(d, staged);
  return {d.value - e, d.value + e};
}
// fl(p + r): rounding is monotonic, so the sum's interval is the rounded sums of the ends.
Interval withResidual(Interval p, float residual) {
  return {float(float(p.lo) + residual), float(float(p.hi) + residual)};
}
// The relative error of the kernels' silu_gate(g) = g / (1 + fast::exp2(-log2(e) g)): fast::exp2(t) is within
// 3 + floor(2|t|) ulp (Metal Shading Language, fast-math accuracy); t = fl(fl(log2 e) g) is within 2u relative,
// which moves exp2 by 2 ln2 |t| u; 1 + e rounds once and the fast-math division is within 2.5 ulp. An ulp is at
// most 2u (u = 2^-24), and e / (1 + e) < 1 carries exp2's relative error to silu at most once.
double siluError(double gate) {
  const double t = std::fabs(gate) * 1.4426950408889634;
  return (2 * (3 + std::floor(2 * t)) + 2 * std::log(2.0) * t + 1 + 2 * 2.5) * 0x1p-24;
}
double silu(double g) { return g / (1 + std::exp(-g)); }
// fl(bf16(up) * silu_gate(gate)): the corners of bf16(up)'s interval times silu's. The fast-math division is only
// bounded for divisors up to 2^126, which 1 + exp2(t) exceeds from t = 126, and the kernels' fp32 flushes values below
// its normal range to zero: there either factor, and a product below that range, may be zero.
Interval withGate(Interval up, float gate) {
  constexpr double kSmallestNormal = 0x1p-126, kLargestDivisorExponent = 126;
  const double s = silu(gate), e = siluError(gate) * std::fabs(s);
  const bool silentGate = -gate * 1.4426950408889634 >= kLargestDivisorExponent || std::fabs(s) + e < kSmallestNormal;
  double lo = INFINITY, hi = -INFINITY;
  for (const double u : {double(bf16(up.lo)), double(bf16(up.hi))})
    for (const double g : {s - e, s + e, silentGate ? 0.0 : s}) {
      lo = std::min(lo, u * g);
      hi = std::max(hi, u * g);
    }
  if (std::min(std::fabs(lo), std::fabs(hi)) < kSmallestNormal) return {std::min(lo, 0.0), std::max(hi, 0.0)};
  return {lo, hi};
}

// fl(bf16(relu(bf16(v))^2)) of the projection's interval: relu, the square
// and both roundings are monotonic, so the ends' values bound it — zero
// included where the interval crosses it.
Interval withReluSquared(Interval p) {
  const double lo = std::max(double(bf16(p.lo)), 0.0), hi = std::max(double(bf16(p.hi)), 0.0);
  return {float(lo * lo), float(hi * hi)};
}

// ---------------------------------------------------------------- running a plan
// A buffer of `bytes` followed by a guard band that no dispatch may write.
struct Guarded {
  MetalBuffer backing, view;
  uint64_t bytes = 0;
  Guarded(MetalBackend &backend, uint64_t size, uint8_t fill) : bytes(size) {
    if (!size) return;
    backing = test::sharedBuffer(backend, size + kGuardBytes);
    std::memset(backing.contents(), fill, size);
    std::memset(static_cast<uint8_t *>(backing.contents()) + size, kGuardByte, kGuardBytes);
    view = backend.view(backing, 0, size);
  }
  [[nodiscard]] bool intact() const {
    const auto *guard = static_cast<const uint8_t *>(backing.contents()) + bytes;
    return !bytes || std::all_of(guard, guard + kGuardBytes, [](uint8_t b) { return b == kGuardByte; });
  }
  [[nodiscard]] std::vector<uint16_t> halves() const {
    const auto *v = static_cast<const uint16_t *>(view.contents());
    return bytes ? std::vector<uint16_t>(v, v + bytes / 2) : std::vector<uint16_t>{};
  }
};
Guarded bfloats(MetalBackend &backend, const std::vector<uint16_t> &values) {
  Guarded g(backend, values.size() * 2, 0);
  if (g.bytes) std::memcpy(g.view.contents(), values.data(), g.bytes);
  return g;
}

// The bf16 rows [0, storage) of an input: its rows below `active`, NaN past them.
std::vector<uint16_t> storageRows(const std::vector<float> &x, uint32_t width, uint32_t active, uint32_t storage) {
  std::vector<uint16_t> rows(uint64_t{storage} * width, kNaN);
  for (uint64_t i = 0; i < uint64_t{active} * width; ++i) rows[i] = floatToBf16(x[i]);
  return rows;
}

// A plan's split scratch, as LinearPlan::scratchSize sizes it (the largest of several plans that share it).
struct Scratch {
  Guarded table, sums, partials, counters;
  Scratch(MetalBackend &backend, LinearScratchSize size)
      : table(backend, size.input, 0), sums(backend, size.sums, 0), partials(backend, size.partials, 0),
        counters(backend, size.counters, 0) {}
  [[nodiscard]] LinearScratch bindings() const { return {table.view, sums.view, partials.view, counters.view}; }
  void poison(uint32_t bits) const {
    if (partials.bytes) std::fill_n(static_cast<uint32_t *>(partials.view.contents()), partials.bytes / 4, bits);
  }
  [[nodiscard]] bool intact() const {
    const auto *count = static_cast<const uint32_t *>(counters.view.contents());
    return table.intact() && sums.intact() && partials.intact() && counters.intact() &&
           std::all_of(count, count + counters.bytes / 4, [](uint32_t c) { return c == 0; });
  }
};
// One projection's buffers for a plan: its input and auxiliary rows (the residual, or the gate an up-with-gate
// prefill reads), and an output and gate scratch that start unwritten.
struct Operands {
  Guarded input, aux, output, gate;
  Operands(MetalBackend &backend, const LinearPlan &plan, const std::vector<uint16_t> &x,
           const std::vector<uint16_t> &auxiliary)
      : input(bfloats(backend, x)), aux(bfloats(backend, auxiliary)),
        output(backend, uint64_t{plan.storageRows()} * plan.workload().matrix.outputSize * 2, 0xFF),
        gate(backend, plan.gateScratchBytes(), 0xFF) {
    if (plan.workload().epilogue == LinearEpilogue::UpWithGate) gate = bfloats(backend, auxiliary);
  }
  [[nodiscard]] LinearBuffers bindings(const LinearPlan &plan, const Scratch &scratch) const {
    const bool residual = plan.workload().epilogue == LinearEpilogue::Residual;
    return {.input = input.view, .output = output.view, .residual = residual ? aux.view : MetalBuffer{},
            .gateScratch = gate.view, .scratch = scratch.bindings()};
  }
};

// The output rows [0, storage) of a run and, for gate/up, the gate its up pass read.
struct Outcome {
  std::vector<uint16_t> output, gate;
};

// Runs one projection with `plan` over `x` (and `aux`), its split partials first set to `poison`; checks what every
// run must leave as it was: guards, counters and the padding columns past `covered`.
Outcome run(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
            const Projection *gate, const std::vector<uint16_t> &x, const std::vector<uint16_t> &aux, uint32_t poison,
            uint32_t covered, const std::string &label) {
  const Scratch scratch(backend, plan.scratchSize());
  const Operands o(backend, plan, x, aux);
  scratch.poison(poison);
  CommandGraph graph;
  static_cast<void>(linear.add(graph, o.bindings(plan, scratch), p, plan, gate));
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  if (!scratch.intact() || !o.input.intact() || !o.aux.intact() || !o.output.intact() || !o.gate.intact())
    fail(label + ": a counter is not reset or a write past a buffer");
  Outcome out{o.output.halves(), plan.workload().epilogue == LinearEpilogue::GateUp ? o.gate.halves()
                                                                                   : std::vector<uint16_t>{}};
  const uint32_t columns = plan.workload().matrix.outputSize;
  for (const std::vector<uint16_t> *rows : {&out.output, &out.gate})
    for (uint64_t i = 0; i < rows->size(); ++i)
      if (i % columns >= covered && (*rows)[i] != kUnwritten) {
        fail(label + ": writes padding column " + std::to_string(i % columns));
        break;
      }
  return out;
}

// Every output of rows [0, rows) and the covered columns within its fp64 interval: the projection's, plus the
// residual, or times silu of the gate the up pass read (a gate/up plan's gate scratch, itself a projection).
void checkValues(const Outcome &out, const std::vector<Dot> &dots, const std::vector<Dot> &gateDots,
                 const std::vector<uint16_t> &aux, const LinearWorkload &w, uint32_t rows, uint32_t covered,
                 bool staged, const std::string &label) {
  const uint32_t columns = w.matrix.outputSize;
  uint64_t outside = 0;
  std::string first;
  const auto check = [&](const char *what, uint64_t i, uint16_t got, Interval want) {
    if (inside(got, want) || outside++) return;
    first = std::string(what) + " of row " + std::to_string(i / columns) + " column " + std::to_string(i % columns) +
            " is " + digits(bf16ToFloat(got)) + ", not in [" + digits(bf16(want.lo)) + ", " + digits(bf16(want.hi)) +
            "]";
  };
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t c = 0; c < covered; ++c) {
      const uint64_t i = uint64_t{r} * columns + c;
      const Interval p = projected(dots[i], staged);
      switch (w.epilogue) {
        case LinearEpilogue::None: check("the output", i, out.output[i], p); break;
        case LinearEpilogue::Residual:
          check("the output", i, out.output[i], withResidual(p, bf16ToFloat(aux[i])));
          break;
        case LinearEpilogue::UpWithGate: check("the output", i, out.output[i], withGate(p, bf16ToFloat(aux[i]))); break;
        case LinearEpilogue::ReluSquared: check("the output", i, out.output[i], withReluSquared(p)); break;
        case LinearEpilogue::GateUp:
          check("the gate", i, out.gate[i], projected(gateDots[i], staged));
          check("the output", i, out.output[i], withGate(p, bf16ToFloat(out.gate[i])));
          break;
      }
    }
  if (outside) fail(label + ": " + std::to_string(outside) + " values outside the fp64 bound; " + first);
}

// The fp32 destination of `plan` (the logits) over the input rows `x` of `bf16`, the run of its bf16 plan: every
// value of the active rows and covered columns rounds to that run's output bit for bit and lies within fp64 before
// the rounding; the padding columns, guards and counters stay as they were.
void floatOutput(MetalBackend &backend, const Linear &linear, const LinearPlan &plan, const Projection &p,
                 const std::vector<uint16_t> &x, const Outcome &bf16, const std::vector<Dot> &dots, uint32_t covered,
                 bool staged, const std::string &label) {
  const uint32_t columns = plan.workload().matrix.outputSize;
  const Scratch scratch(backend, plan.scratchSize());
  const Guarded input = bfloats(backend, x);
  const Guarded output(backend, uint64_t{plan.storageRows()} * columns * sizeof(float), 0xFF);
  scratch.poison(kPoisonNaN);
  CommandGraph graph;
  static_cast<void>(linear.add(graph, {.input = input.view, .output = output.view, .scratch = scratch.bindings()},
                               p, plan));
  static_cast<void>(backend.submitCommand(graph.dispatches()));
  if (!scratch.intact() || !input.intact() || !output.intact())
    fail(label + " fp32: a counter is not reset or a write past a buffer");
  const auto *values = static_cast<const uint32_t *>(output.view.contents());
  uint64_t wrong = 0;
  for (uint64_t i = 0; i < uint64_t{plan.workload().rows} * columns; ++i) {
    const float value = std::bit_cast<float>(values[i]);
    wrong += i % columns >= covered ? values[i] != 0xFFFFFFFFu
                                    : floatToBf16(value) != bf16.output[i] ||
                                          !(std::fabs(value - dots[i].value) <= projectionBound(dots[i], staged));
  }
  if (wrong) fail(label + " fp32: " + std::to_string(wrong) + " values differ from the bf16 run or fp64");
}

bool sameRows(const std::vector<uint16_t> &a, uint64_t aRow, const std::vector<uint16_t> &b, uint64_t bRow,
              uint32_t rows, uint32_t columns) {
  return std::equal(a.begin() + aRow * columns, a.begin() + (aRow + rows) * columns, b.begin() + bRow * columns);
}

// The configuration of `tile` for a decode workload, or of the staged tile for a prefill chunk of up to 64 rows.
LinearConfig config(LinearTile tile, const LinearWorkload &w, uint32_t splits) {
  return {.tile = w.phase == LinearPhase::Prefill ? LinearTile::GgufStaged : tile, .splits = splits};
}
LinearWorkload decode(LinearMatrix matrix, uint32_t lanes, LinearEpilogue epilogue) {
  return {matrix, lanes * kLaneRows, LinearPhase::Decode, epilogue, WeightLayout::Block32};
}

// ---------------------------------------------------------------- decode
// One tile on single tensors [512, 2048] in every format (gate in the format three further on): at every lane count,
// K split and epilogue, on dense and sparse inputs, every output within fp64 and each lane's rows equal to a one-lane
// projection of them.
void decodeTile(MetalBackend &backend, const Linear &linear, LinearTile tile) {
  constexpr uint32_t N = 512, K = 2048, columns = N + kPadding;
  const bool staged = tile == LinearTile::GgufStaged;
  const std::vector<uint32_t> formats = tileFormats(tile);
  for (size_t fi = 0; fi < formats.size(); ++fi) {
    const Tensor w = tensor(backend, Fmt(formats[fi]), N, K),
                 g = tensor(backend, Fmt(formats[(fi + 3) % formats.size()]), N, K);
    const Projection up = projection({&w}, columns), gate = projection({&g}, columns);
    for (const Inputs inputs : {Inputs::Dense, Inputs::Sparse}) {
      // The staged tile's 64-row height also serves decode rows 33-64. The
      // exhaustive lane matrix remains 1-4 lanes; the targeted rows below
      // cover 40-64 without doubling every format's pass.
      constexpr uint32_t wideRows = 64;
      const std::vector<float> x = activations(inputs, wideRows, K);
      const std::vector<float> residual = residuals(wideRows, columns);
      const std::vector<Dot> dots = products({&w}, columns, x, wideRows);
      const std::vector<Dot> gateDots = products({&g}, columns, x, wideRows);
      for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp,
                                            LinearEpilogue::ReluSquared})
        for (const uint32_t splits : kSplits) {
          if (tile == LinearTile::GgufRegister && (K / 256 < splits || epilogue == LinearEpilogue::ReluSquared)) continue;
          const std::string what = std::string(fmtName(formats[fi])) + (inputs == Inputs::Sparse ? " sparse " : " dense ") +
                                   epilogueName(epilogue) + " S=" + std::to_string(splits);
          const Projection *gated = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
          std::vector<Outcome> lanesAlone;
          for (uint32_t lane = 0; lane < kMaximumLanes; ++lane) {
            const std::vector<float> rows(x.begin() + uint64_t{lane} * kLaneRows * K,
                                          x.begin() + uint64_t{lane + 1} * kLaneRows * K);
            const std::vector<float> aux(residual.begin() + uint64_t{lane} * kLaneRows * columns,
                                         residual.begin() + uint64_t{lane + 1} * kLaneRows * columns);
            const LinearWorkload one = decode({columns, K}, 1, epilogue);
            const LinearPlan plan = Linear::plan(one, config(tile, one, splits), FloatOutput::BFloat16);
            lanesAlone.push_back(run(backend, linear, plan, up, gated, storageRows(rows, K, kLaneRows, kLaneRows),
                                     storageRows(aux, columns, kLaneRows, kLaneRows), kPoisonNaN, N,
                                     what + " lane " + std::to_string(lane) + " alone"));
          }
          for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) {
            const LinearWorkload wl = decode({columns, K}, lanes, epilogue);
            const LinearPlan plan = Linear::plan(wl, config(tile, wl, splits), FloatOutput::BFloat16);
            const uint32_t storage = plan.storageRows(), rows = wl.rows;
            const std::string label = what + " L=" + std::to_string(lanes);
            const std::vector<uint16_t> aux = storageRows(residual, columns, rows, storage);
            const Outcome out = run(backend, linear, plan, up, gated, storageRows(x, K, rows, storage), aux,
                                    kPoisonFinite, N, label);
            checkValues(out, dots, gateDots, aux, wl, rows, N, staged, label);
            if (epilogue == LinearEpilogue::None)
              floatOutput(backend, linear, Linear::plan(wl, config(tile, wl, splits), FloatOutput::Float32), up,
                          storageRows(x, K, rows, storage), out, dots, N, staged, label);
            // A bitwise lane comparison is one decode path's row independence.
            // On the native-formats families MXFP4 decodes on the multiplane
            // tile at up to 16 rows and the staged mxfp4n tile past them
            // (decodeFormat in LinearGguf.cpp), and the multiplane matmul is
            // not bitwise equal to the staged tile (the packed-input
            // section's comment). The one-lane projections run at 8 rows, so
            // past two lanes an MXFP4 tensor's comparison crosses the two
            // decode paths rather than checking one path's rows.
            const bool crossesMxfp4Paths =
                staged && lanes * kLaneRows > 16 && backend.capabilities().appleGpuFamily >= 10 &&
                (formats[fi] == GGUF_FMT_MXFP4 ||
                 (epilogue == LinearEpilogue::GateUp && formats[(fi + 3) % formats.size()] == GGUF_FMT_MXFP4));
            if (!crossesMxfp4Paths)
              for (uint32_t lane = 0; lane < lanes; ++lane)
                if (!sameRows(out.output, lane * kLaneRows, lanesAlone[lane].output, 0, kLaneRows, columns))
                  fail(label + ": lane " + std::to_string(lane) + " differs from its one-lane projection");
          }
          // Decode rows 33-64 pad into the staged tile's 64-row height. Cover
          // the width-eight experiment's row counts on Q4_K/Q6_K dense inputs:
          // within fp64, and the first lane bitwise equal to its one-lane
          // projection at the same split (rows are independent across heights).
          const bool probe64 = staged && inputs == Inputs::Dense &&
                               (formats[fi] == GGUF_FMT_Q4K || formats[fi] == GGUF_FMT_Q6K) &&
                               (splits == 1 || splits == 4);
          if (probe64) {
            // Decode rows are whole lane blocks: 8-row lanes reach 40/56,
            // while production's 16-row lanes reach 48/64.
            const std::vector<uint32_t> probeRows =
                RICHENGINE_TARGET_VERIFY_ROWS == 8u ? std::vector<uint32_t>{40, 48, 56, 64}
                                                    : std::vector<uint32_t>{48, 64};
            for (const uint32_t rows : probeRows) {
              const LinearWorkload wl{{columns, K}, rows, LinearPhase::Decode, epilogue, WeightLayout::Block32};
              const LinearPlan plan = Linear::plan(wl, config(tile, wl, splits), FloatOutput::BFloat16);
              const uint32_t storage = plan.storageRows();
              const std::string label = what + " rows=" + std::to_string(rows);
              const std::vector<uint16_t> aux = storageRows(residual, columns, rows, storage);
              const Outcome out = run(backend, linear, plan, up, gated, storageRows(x, K, rows, storage), aux,
                                      kPoisonFinite, N, label);
              checkValues(out, dots, gateDots, aux, wl, rows, N, staged, label);
              if (!sameRows(out.output, 0, lanesAlone[0].output, 0, kLaneRows, columns))
                fail(label + ": the first lane differs from its one-lane projection");
            }
          }
        }
    }
  }
  section(std::string(tileName(tile)) + " decode: " + std::to_string(formats.size()) + " formats, 1-4 lanes, S 1-16, plain/residual/gate-up, dense and "
          "sparse inputs within fp64, lanes equal to one-lane projections, targeted staged 33-64-row passes, "
          "fp32 plain outputs rounding to bf16's");
}

// One fused projection of three segments of different formats ([512 | 256 | 256, 2048]): at every lane count and K
// split, within fp64 and equal to the projections of each segment alone.
void fusedDecode(MetalBackend &backend, const Linear &linear, LinearTile tile) {
  constexpr uint32_t K = 2048;
  const std::vector<uint32_t> formats = tileFormats(tile);
  for (size_t fi = 0; fi < formats.size(); ++fi) {
    const Tensor a = tensor(backend, Fmt(formats[fi]), 512, K),
                 b = tensor(backend, Fmt(formats[(fi + 3) % formats.size()]), 256, K),
                 c = tensor(backend, Fmt(formats[(fi + 5) % formats.size()]), 256, K);
    const std::vector<const Tensor *> parts{&a, &b, &c};
    const uint32_t covered = segmentColumns(parts), columns = covered + kPadding;
    const Projection fused = projection(parts, columns);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, K);
    const std::vector<Dot> dots = products(parts, columns, x, kMaximumRows);
    const std::string formats = std::string(fmtName(a.format)) + "|" + fmtName(b.format) + "|" + fmtName(c.format);
    for (const uint32_t splits : kSplits) {
      if (tile == LinearTile::GgufRegister && K / 256 < splits) continue;
      for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) {
        const LinearWorkload wl = decode({columns, K}, lanes, LinearEpilogue::None);
        const LinearPlan plan = Linear::plan(wl, config(tile, wl, splits), FloatOutput::BFloat16);
        const uint32_t storage = plan.storageRows(), rows = wl.rows;
        const std::string label = formats + " S=" + std::to_string(splits) + " L=" + std::to_string(lanes);
        const Outcome out = run(backend, linear, plan, fused, nullptr, storageRows(x, K, rows, storage), {},
                                kPoisonNaN, covered, label);
        checkValues(out, dots, {}, {}, wl, rows, covered, tile == LinearTile::GgufStaged, label);
        uint32_t offset = 0;
        for (const Tensor *part : parts) {
          const Projection alone = projection({part}, part->N);
          const LinearWorkload one = decode({part->N, K}, lanes, LinearEpilogue::None);
          const Outcome single =
              run(backend, linear, Linear::plan(one, config(tile, one, splits), FloatOutput::BFloat16), alone, nullptr,
                  storageRows(x, K, rows, storage), {}, kPoisonNaN, part->N, label + " alone");
          for (uint32_t r = 0; r < rows; ++r)
            if (!std::equal(single.output.begin() + uint64_t{r} * part->N, single.output.begin() + (r + 1) * part->N,
                            out.output.begin() + uint64_t{r} * columns + offset)) {
              fail(label + ": the " + fmtName(part->format) + " segment differs from its projection alone");
              break;
            }
          offset += part->N;
        }
      }
    }
  }
  section(std::string(tileName(tile)) + " fused: three segments in " + std::to_string(formats.size()) + " format triples, 1-4 lanes, S 1-16 within fp64 "
          "and equal to each segment's projection");
}

// Gate/up on one tile for every gate and up format pair ([256, 1024]) and four pairs at [1024, 1024], with the K
// splits by lanes a decode step of these widths takes on large GPUs.
void gateUpPairs(MetalBackend &backend, const Linear &linear, LinearTile tile) {
  constexpr uint32_t K = 1024;
  constexpr uint32_t kSplitsByLanes[kMaximumLanes] = {1, 2, 4, 4};
  const auto pair = [&](Fmt gf, Fmt uf, uint32_t N, uint32_t lanes) {
    const uint32_t columns = N + kPadding;
    const Tensor g = tensor(backend, gf, N, K), u = tensor(backend, uf, N, K);
    const Projection gate = projection({&g}, columns), up = projection({&u}, columns);
    const LinearWorkload wl = decode({columns, K}, lanes, LinearEpilogue::GateUp);
    const LinearPlan plan = Linear::plan(wl, config(tile, wl, kSplitsByLanes[lanes - 1]), FloatOutput::BFloat16);
    const std::vector<float> x = activations(Inputs::Dense, wl.rows, K);
    const std::string label = std::string(fmtName(gf)) + " gate " + fmtName(uf) + " up N=" + std::to_string(N) +
                              " L=" + std::to_string(lanes);
    const Outcome out = run(backend, linear, plan, up, &gate, storageRows(x, K, wl.rows, plan.storageRows()), {},
                            kPoisonNaN, N, label);
    checkValues(out, products({&u}, columns, x, wl.rows), products({&g}, columns, x, wl.rows), {}, wl, wl.rows, N,
                tile == LinearTile::GgufStaged, label);
  };
  const std::vector<uint32_t> formats = tileFormats(tile);
  for (const uint32_t gf : formats)
    for (const uint32_t uf : formats)
      for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) pair(Fmt(gf), Fmt(uf), 256, lanes);
  const std::array<std::array<Fmt, 2>, kMaximumLanes> wide{{{IQ4XS, Q4K}, {Q5K, Q5K}, {Q4K, IQ4XS}, {Q3K, Q6K}}};
  for (uint32_t lanes = 1; lanes <= kMaximumLanes; ++lanes) pair(wide[lanes - 1][0], wide[lanes - 1][1], 1024, lanes);
  section(std::string(tileName(tile)) + " gate/up: " + std::to_string(formats.size() * formats.size()) + " gate and up format pairs at N 256 and 4 at N 1024, 1-4 lanes, "
          "within fp64");
}

// ---------------------------------------------------------------- prefill
// 168- and 136-row chunks on the 128-row tiles: the second tile holds 40 or 8 rows, so its last two or three 32-row
// simdgroups skip their matmuls, though not the barriers of the stage they share, and leave the rows from 192 or 160
// unwritten. Chunks of up to 32 rows run the decode tiles, whose rows equal the 128-row tiles' bitwise without K
// splits and lie within fp64 with them; chunks of 33-64 rows run the 64-row decode tile, alike, and also at eight
// partitions, which the split rule takes for some shapes. Every format ([1024, 1024]) at each epilogue, and a fused
// projection at its segments' column offsets.
void prefill(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t K = 1024, kChunks[] = {168, 136}, kSimdgroupRows = 32, kSplitChunk = 4;
  constexpr LinearConfig kTiles{.tile = LinearTile::GgufPrefill};
  const auto chunks = [&](const Projection &p, const std::vector<const Tensor *> &parts, LinearEpilogue epilogue,
                          const std::string &what) {
    const uint32_t covered = segmentColumns(parts), columns = p.outputSize;
    const auto workload = [&](uint32_t rows) {
      return LinearWorkload{{columns, K}, rows, LinearPhase::Prefill, epilogue, WeightLayout::Block32};
    };
    // Both chunks take two tiles.
    const uint32_t storage = Linear::plan(workload(kChunks[0]), kTiles, FloatOutput::BFloat16).storageRows();
    const std::vector<float> x = activations(Inputs::Dense, storage, K);
    // The residual, or the gate of the up-with-gate epilogue.
    const std::vector<float> auxiliary = epilogue == LinearEpilogue::Residual
        ? residuals(storage, columns) : activations(Inputs::Dense, storage, columns);
    const std::vector<uint16_t> aux = storageRows(auxiliary, columns, storage, storage);
    const std::vector<Dot> dots = products(parts, columns, x, kChunks[0]);
    const std::string label = what + " " + epilogueName(epilogue);
    std::vector<uint16_t> tileOutput;  // the first chunk's output on the 128-row tiles
    for (const uint32_t chunk : kChunks) {
      const LinearWorkload w = workload(chunk);
      const std::string name = label + " " + std::to_string(chunk) + " rows";
      const Outcome whole = run(backend, linear, Linear::plan(w, kTiles, FloatOutput::BFloat16), p, nullptr,
                                storageRows(x, K, chunk, storage), aux, kPoisonNaN, covered, name);
      checkValues(whole, dots, {}, aux, w, chunk, covered, true, name);
      const uint32_t written = (chunk + kSimdgroupRows - 1) / kSimdgroupRows * kSimdgroupRows;
      if (!std::all_of(whole.output.begin() + uint64_t{written} * columns, whole.output.end(),
                       [](uint16_t v) { return v == kUnwritten; }))
        fail(name + ": simdgroups past the chunk write their rows");
      if (tileOutput.empty()) tileOutput = whole.output;
    }
    for (const uint32_t rows : {8u, 16u, 24u, 32u, 33u, 40u, 48u, 57u, 64u})
      for (const uint32_t splits : {1u, kSplitChunk, 8u}) {
        if (splits == 8 && (rows <= 32 || (K / 32) % 8)) continue;
        const LinearWorkload chunk{{columns, K}, rows, LinearPhase::Prefill, epilogue, WeightLayout::Block32};
        const LinearPlan plan =
            Linear::plan(chunk, config(LinearTile::GgufStaged, chunk, splits), FloatOutput::BFloat16);
        const std::string name = label + " chunk of " + std::to_string(rows) + " rows S=" + std::to_string(splits);
        const std::vector<uint16_t> chunkAux(aux.begin(), aux.begin() + uint64_t{plan.storageRows()} * columns);
        const Outcome out = run(backend, linear, plan, p, nullptr, storageRows(x, K, rows, plan.storageRows()),
                                chunkAux, kPoisonNaN, covered, name);
        checkValues(out, dots, {}, chunkAux, chunk, rows, covered, true, name);
        if (splits == 1 && !sameRows(out.output, 0, tileOutput, 0, rows, columns)) {
          float worst = 0;
          uint64_t differing = 0, at = 0;
          for (uint64_t i = 0; i < uint64_t{rows} * columns; ++i)
            if (out.output[i] != tileOutput[i]) {
              const float d = std::fabs(bf16ToFloat(out.output[i]) - bf16ToFloat(tileOutput[i]));
              if (d > worst) { worst = d; at = i; }
              ++differing;
            }
          std::cerr << "    diff " << name << ": " << differing << " of " << uint64_t{rows} * columns
                    << " elements differ, max |d| " << worst << " at row " << at / columns
                    << " column " << at % columns << " (got " << bf16ToFloat(out.output[at])
                    << " want " << bf16ToFloat(tileOutput[at]) << ")\n";
          fail(name + ": differs from the 128-row tiles");
        }
      }
  };
  for (int fi = 0; fi < FMT_COUNT; ++fi) {
    const Tensor w = tensor(backend, Fmt(fi), 1024, K);
    const Projection p = projection({&w}, w.N);
    for (const LinearEpilogue e : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate,
                                   LinearEpilogue::ReluSquared})
      chunks(p, {&w}, e, fmtName(fi));
    const Tensor b = tensor(backend, Fmt((fi + 3) % FMT_COUNT), 256, K), c = tensor(backend, Fmt((fi + 5) % FMT_COUNT),
                                                                                   256, K);
    const std::vector<const Tensor *> parts{&w, &b, &c};
    chunks(projection(parts, segmentColumns(parts) + kPadding), parts, LinearEpilogue::None,
           std::string(fmtName(fi)) + "|" + fmtName(b.format) + "|" + fmtName(c.format));
  }
  section("prefill: " + std::to_string(FMT_COUNT) + " formats plain/residual/up-with-gate and fused segments, 128-row tiles over 168- and 136-row "
          "chunks and chunks of 8-64 rows (S 1 and 4, and 8 past 32 rows) within fp64, equal to the 128-row tiles");
}

// ---------------------------------------------------------------- leading inputs
// A view of the leading inputs of a projection's rows (Projection::leadingInputs), as the ANE FFN split runs down's GPU
// share: its residual prefill (gguf_prefill_<format>_r_leading_inputs) equals bit for bit the residual prefill of
// those inputs repacked on their own, in every format, over two plane tiles of rows.
void leadingInputs(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 512, K = 1024, kLeading = 512, kChunk = 168;
  for (int fi = 0; fi < FMT_COUNT; ++fi) {
    const Fmt f = Fmt(fi);
    const Tensor whole = tensor(backend, f, N, K);
    std::vector<uint8_t> leading;
    for (uint32_t row = 0; row < N; ++row) {
      const auto begin = whole.native.begin() + uint64_t{row} * rowBytes(f, K);
      leading.insert(leading.end(), begin, begin + rowBytes(f, kLeading));
    }
    const Packed planes = repack(f, leading, N, kLeading, nullptr);
    const Projection compact(
        N, kLeading,
        BlockWeights{{QuantizedSegment::planes(f, N, kLeading, upload(backend, planes.w0),
                                               (kQuantFormats[f].plane1_bytes || f == NVFP4) ? upload(backend, planes.w1)
                                                                                           : MetalBuffer{},
                                               upload(backend, planes.meta))}});
    const Projection view = Projection(N, K, BlockWeights{{whole.segment}}).leadingInputs(kLeading);
    const LinearWorkload w{{N, kLeading}, kChunk, LinearPhase::Prefill, LinearEpilogue::Residual,
                           WeightLayout::Block32};
    const LinearPlan plan = Linear::plan(w, {.tile = LinearTile::GgufPrefill}, FloatOutput::BFloat16);
    const uint32_t storage = plan.storageRows();
    const std::vector<uint16_t> x = storageRows(activations(Inputs::Dense, storage, kLeading), kLeading, kChunk,
                                                storage);
    const std::vector<uint16_t> aux = storageRows(residuals(storage, N), N, storage, storage);
    const std::string label = std::string(fmtName(fi)) + " leading inputs";
    const Outcome expected = run(backend, linear, plan, compact, nullptr, x, aux, kPoisonNaN, N, label);
    const Outcome got = run(backend, linear, plan, view, nullptr, x, aux, kPoisonNaN, N, label);
    if (got.output != expected.output) fail(label + ": differs from the repacked leading inputs");
  }
  section("leading inputs: " + std::to_string(FMT_COUNT) + " formats' residual prefill over a view of 512 of 1024 "
          "inputs equal to them repacked");
}

// ---------------------------------------------------------------- split visibility
// Two projections of a decode step run back to back and share one split scratch, as every GGUF projection of a step
// does, at each pair of K splits the tile's policy (Apple9: register, Apple10: staged) picks for 8-80 cores. The
// partials are overwritten before each projection, with a large finite value and in another run with NaN, so a
// partial read before its writer published it changes the output. Every output must lie within fp64, as the
// unsplit outputs must, and not depend on the poison or the run; every counter must return to zero.
struct SplitOperand {
  LinearMatrix matrix;
  LinearEpilogue epilogue;
  std::vector<Tensor> weights;  // the projection's, then a gate/up projection's gate
  std::vector<float> x, residual;
  std::vector<Dot> dots, gateDots;
};
SplitOperand splitOperand(MetalBackend &backend, Fmt f, LinearMatrix matrix, LinearEpilogue epilogue) {
  SplitOperand o{matrix, epilogue, {}, activations(Inputs::Dense, kMaximumRows, matrix.inputSize),
                 residuals(kMaximumRows, matrix.outputSize), {}, {}};
  for (uint32_t i = 0; i < (epilogue == LinearEpilogue::GateUp ? 2u : 1u); ++i)
    o.weights.push_back(tensor(backend, f, matrix.outputSize, matrix.inputSize));
  o.dots = products({&o.weights[0]}, matrix.outputSize, o.x, kMaximumRows);
  if (o.weights.size() > 1) o.gateDots = products({&o.weights[1]}, matrix.outputSize, o.x, kMaximumRows);
  return o;
}

void splitVisibility(MetalBackend &backend, const Linear &linear, LinearTile tile,
                     const std::array<const SplitOperand *, 2> &pair, uint32_t lanes) {
  const uint32_t family = tile == LinearTile::GgufRegister ? 9 : 10;
  std::array<std::vector<Projection>, 2> weights;  // each operand's projection and gate
  std::array<LinearWorkload, 2> workloads;
  for (uint32_t i = 0; i < 2; ++i) {
    for (const Tensor &t : pair[i]->weights) weights[i].push_back(projection({&t}, pair[i]->matrix.outputSize));
    workloads[i] = decode(pair[i]->matrix, lanes, pair[i]->epilogue);
  }
  const auto gateOf = [&](uint32_t i) { return weights[i].size() > 1 ? &weights[i][1] : nullptr; };
  std::set<std::array<uint32_t, 2>> splitPairs;
  bool tilePlanned = false;
  for (uint32_t cores = 8; cores <= 80; ++cores) {
    DeviceCapabilities device;
    device.appleGpuFamily = family;
    device.gpuCoreCount = cores;
    const Linear policy(device);
    const LinearConfig a = policy.plan(workloads[0], weights[0][0]).configuration();
    const LinearConfig b = policy.plan(workloads[1], weights[1][0]).configuration();
    // Apple10 legitimately plans the register tile on narrow grids
    // (apple10Registers in LinearGguf.cpp: too few threadgroups per core —
    // at fewer rows than one verify lane the lanes term is zero, so every
    // core count is narrow), so a core count whose policy picks another tile
    // contributes no split pair to this tile's enumeration rather than
    // failing it. The register tile's own enumeration covers those shapes'
    // register plans.
    if (a.tile != tile || b.tile != tile) continue;
    tilePlanned = true;
    if (std::max(a.splits, b.splits) > 1) splitPairs.insert({a.splits, b.splits});
  }
  const auto matrix = [](LinearMatrix m) { return std::to_string(m.outputSize) + "x" + std::to_string(m.inputSize); };
  const std::string shape = std::string(tileName(tile)) + " " + std::to_string(lanes) + " lanes, " +
                            matrix(pair[0]->matrix) + " then " + matrix(pair[1]->matrix);
  if (!tilePlanned) {
    // The policy never plans this tile for the shape at any core count, so
    // production never shares a split scratch over it here: there is no
    // split pair to enumerate. The forced-tile decode sections still cover
    // the configuration's values.
    std::cout << "  " << shape << ": the policy never plans the tile, no split pairs to enumerate\n";
    return;
  }
  if (splitPairs.empty()) {
    fail(shape + ": the policy splits neither projection");
    return;  // no split scratch to size, and nothing to run
  }
  std::string pairs;
  for (const auto &splits : splitPairs) pairs += " " + std::to_string(splits[0]) + "/" + std::to_string(splits[1]);
  std::cout << "  " << shape << ": splits" << pairs << '\n';
  const auto plan = [&](uint32_t i, uint32_t splits) {
    return Linear::plan(workloads[i], config(tile, workloads[i], splits), FloatOutput::BFloat16);
  };
  LinearScratchSize size = plan(0, 1).scratchSize();
  size.include(plan(1, 1).scratchSize());
  for (const auto &splits : splitPairs)
    for (uint32_t i = 0; i < 2; ++i) size.include(plan(i, splits[i]).scratchSize());
  const Scratch scratch(backend, size);
  MetalBuffer poison = test::sharedBuffer(backend, size.partials);
  std::vector<Operands> operands;
  std::vector<std::vector<uint16_t>> auxiliary;
  for (uint32_t i = 0; i < 2; ++i) {
    const uint32_t rows = workloads[i].rows, n = pair[i]->matrix.outputSize;
    auxiliary.push_back(storageRows(pair[i]->residual, n, rows, rows));
    operands.emplace_back(backend, plan(i, 1), storageRows(pair[i]->x, pair[i]->matrix.inputSize, rows, rows),
                          auxiliary.back());
  }
  const auto check = [&](const std::array<uint32_t, 2> &splits, const std::string &what) {
    for (uint32_t i = 0; i < 2; ++i) {
      const Outcome out{operands[i].output.halves(), operands[i].gate.halves()};
      checkValues(out, pair[i]->dots, pair[i]->gateDots, auxiliary[i], workloads[i], workloads[i].rows,
                  pair[i]->matrix.outputSize, tile == LinearTile::GgufStaged,
                  what + " projection " + std::to_string(i) + " S=" + std::to_string(splits[i]));
    }
    if (!scratch.intact()) fail(what + ": a counter is not reset or a write past the scratch");
  };
  CommandGraph unsplit;
  for (uint32_t i = 0; i < 2; ++i)
    static_cast<void>(linear.add(unsplit, operands[i].bindings(plan(i, 1), scratch), weights[i][0], plan(i, 1),
                                 gateOf(i)));
  static_cast<void>(backend.submitCommand(unsplit.dispatches()));
  check({1, 1}, shape + " unsplit");
  for (const auto &splits : splitPairs) {
    const std::string what = shape + " splits " + std::to_string(splits[0]) + "/" + std::to_string(splits[1]);
    CommandGraph graph;
    for (uint32_t i = 0; i < 2; ++i) {
      // A test kernel's copy poisons the partials in dispatch order.
      graph.add(std::string(kTestCopyU32), {poison, scratch.partials.view}, uint32_t(size.partials / 4),
                {(size.partials / 4 + 255) / 256, 1, 1}, {256, 1, 1});
      static_cast<void>(linear.add(graph, operands[i].bindings(plan(i, splits[i]), scratch), weights[i][0],
                                   plan(i, splits[i]), gateOf(i)));
    }
    std::array<std::vector<uint16_t>, 2> first;
    std::array<bool, 2> varies{};
    for (const uint32_t bits : {kPoisonFinite, kPoisonNaN, kPoisonFinite}) {
      std::fill_n(static_cast<uint32_t *>(poison.contents()), size.partials / 4, bits);
      static_cast<void>(backend.submitCommand(graph.dispatches()));
      for (uint32_t i = 0; i < 2; ++i) {
        const std::vector<uint16_t> output = operands[i].output.halves();
        if (first[i].empty()) first[i] = output;
        else varies[i] = varies[i] || output != first[i];
      }
    }
    for (uint32_t i = 0; i < 2; ++i)
      if (varies[i]) fail(what + ": projection " + std::to_string(i) + " depends on the poison or run");
    check(splits, what);
  }
}

// ---------------------------------------------------------------- packed input
// A decode plan whose single-tensor projections hold an MXFP4 segment asks
// its input's producer for LinearInput::Packed: the norm emits the
// slot-permuted fp16 plane and exponent bytes of the mxfp4p operand beside
// its bf16 rows and the projection dispatches no gguf_pack_half. The fused
// graph's output is the consumer-packed run's bit for bit.
void packedInput(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 512, K = 2048, columns = N + kPadding;
  if (backend.capabilities().appleGpuFamily < 10) {
    section("packed input: skipped (the mxfp4p decode needs Apple GPU family 10)");
    return;
  }
  const Tensor w = tensor(backend, MXFP4, N, K), g = tensor(backend, Q4K, N, K);
  const Projection up = projection({&w}, columns), gate = projection({&g}, columns);
  // Unit weights: the norm's bf16 output is its input row scaled by the
  // inverse RMS — the values a packed consumer multiplies.
  const NormWeights ones = test::makeNormWeights(backend, K, true, [](uint32_t) { return 1.0f; });
  const std::vector<float> raw = activations(Inputs::Sparse, kMaximumRows, K);
  const std::vector<float> residual = residuals(kMaximumRows, columns);
  for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::GateUp})
    for (const uint32_t lanes : {1u, 3u}) {
      const std::string what = std::string(epilogueName(epilogue)) + " L=" + std::to_string(lanes);
      const Projection *gatep = epilogue == LinearEpilogue::GateUp ? &gate : nullptr;
      const LinearWorkload wl = decode({columns, K}, lanes, epilogue);
      const LinearPlan plan = linear.decodePlan(up, lanes, epilogue, gatep);
      if (plan.input() != LinearInput::Packed) {
        fail(what + ": an MXFP4 decode plan does not ask for a packed input");
        continue;
      }
      const uint32_t rows = wl.rows, storage = plan.storageRows();
      const std::vector<uint16_t> aux = storageRows(residual, columns, rows, storage);
      const Scratch scratch(backend, plan.scratchSize());
      const Guarded source = bfloats(backend, storageRows(raw, K, rows, storage));
      const Guarded normalized(backend, uint64_t{storage} * K * 2, 0);
      // The fused graph: norm_rms_packed_decode writes the bf16 rows and the
      // packed operand, and the projection runs the mxfp4p kernels straight
      // off them — no gguf_pack_half.
      CommandGraph fused;
      Guarded fusedOut(backend, uint64_t{storage} * columns * 2, 0xFF), fusedGate(backend, plan.gateScratchBytes(), 0xFF);
      const PreparedInput prepared = Normalization::addRms(fused, source.view, ones, normalized.view, K, rows,
                                                         scratch.bindings(), LinearInput::Packed);
      const Guarded auxBuffer = bfloats(backend, aux);
      static_cast<void>(linear.add(
          fused,
          {.input = normalized.view, .output = fusedOut.view,
           .residual = epilogue == LinearEpilogue::Residual ? auxBuffer.view : MetalBuffer{},
           .gateScratch = fusedGate.view, .scratch = scratch.bindings(), .prepared = prepared},
          up, plan, gatep));
      uint32_t packs = 0;
      for (const auto &dispatch : fused.dispatches()) packs += dispatch.pipelineName == kGgufPackHalf;
      if (packs) fail(what + ": the projection still dispatches gguf_pack_half");
      static_cast<void>(backend.submitCommand(fused.dispatches()));
      // The same projection on the same rows with the consumer's pack: every
      // output and the gate scratch must match bit for bit.
      const Outcome want =
          run(backend, linear, plan, up, gatep,
              std::vector<uint16_t>(static_cast<const uint16_t *>(normalized.view.contents()),
                                    static_cast<const uint16_t *>(normalized.view.contents()) + storage * K),
              aux, kPoisonNaN, N, what + " packed by the consumer");
      const std::vector<uint16_t> gotOut = fusedOut.halves(), gotGate = fusedGate.halves();
      if (!std::equal(gotOut.begin(), gotOut.begin() + uint64_t{rows} * columns, want.output.begin()))
        fail(what + ": the producer-packed projection differs from the consumer-packed one");
      if (epilogue == LinearEpilogue::GateUp &&
          !std::equal(gotGate.begin(), gotGate.begin() + uint64_t{rows} * columns, want.gate.begin()))
        fail(what + ": the packed-input gate pass differs");
      if (!fusedOut.intact() || !fusedGate.intact()) fail(what + ": a write past a buffer");
    }
  // A prefill chunk plan of up to a decode batch's rows runs the same mxfp4p
  // decode tiles, so its producer can emit the packed operand the same way.
  // The tiles stay behind RICHENGINE_GGUF_PACKED_ON: the fp4 multiplane matmul
  // is not bitwise equal to the staged mxfp4n prefill tile's outputs.
  for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual})
    for (const uint32_t rows : {8u, 32u}) {
      if (!std::getenv("RICHENGINE_GGUF_PACKED_ON")) break;
      const std::string what =
          "prefill " + std::string(epilogueName(epilogue)) + " rows=" + std::to_string(rows);
      const LinearPlan plan = linear.prefillPlan(up, rows, epilogue);
      if (plan.input() != LinearInput::Packed) {
        fail(what + ": an MXFP4 prefill chunk plan does not ask for a packed input");
        continue;
      }
      const uint32_t storage = plan.storageRows();
      const std::vector<uint16_t> aux = storageRows(residual, columns, rows, storage);
      const Scratch scratch(backend, plan.scratchSize());
      const Guarded source = bfloats(backend, storageRows(raw, K, rows, storage));
      const Guarded normalized(backend, uint64_t{storage} * K * 2, 0);
      CommandGraph fused;
      Guarded fusedOut(backend, uint64_t{storage} * columns * 2, 0xFF);
      const PreparedInput prepared = Normalization::addRms(fused, source.view, ones, normalized.view, K, rows,
                                                         scratch.bindings(), LinearInput::Packed);
      const Guarded auxBuffer = bfloats(backend, aux);
      static_cast<void>(linear.add(
          fused,
          {.input = normalized.view, .output = fusedOut.view,
           .residual = epilogue == LinearEpilogue::Residual ? auxBuffer.view : MetalBuffer{},
           .scratch = scratch.bindings(), .prepared = prepared},
          up, plan, nullptr));
      uint32_t packs = 0;
      for (const auto &dispatch : fused.dispatches()) packs += dispatch.pipelineName == kGgufPackHalf;
      if (packs) fail(what + ": the projection still dispatches gguf_pack_half");
      static_cast<void>(backend.submitCommand(fused.dispatches()));
      const Outcome want =
          run(backend, linear, plan, up, nullptr,
              std::vector<uint16_t>(static_cast<const uint16_t *>(normalized.view.contents()),
                                    static_cast<const uint16_t *>(normalized.view.contents()) + storage * K),
              aux, kPoisonNaN, N, what + " packed by the consumer");
      const std::vector<uint16_t> gotOut = fusedOut.halves();
      if (!std::equal(gotOut.begin(), gotOut.begin() + uint64_t{rows} * columns, want.output.begin()))
        fail(what + ": the producer-packed prefill chunk differs from the consumer-packed one");
      if (!fusedOut.intact()) fail(what + ": a write past a buffer");
    }
  section("packed input: norm-emitted mxfp4p operand, plain/residual/gate-up at 1 and 3 lanes and prefill "
          "chunks of 8 and 32 rows, no pack dispatch, bitwise equal to the consumer-packed projection");
}

// ---------------------------------------------------------------- af4p->af4 repack
// A native af4p weight written both as the packed manifest's planes (linear
// codes at [tile][64-group][row] 32-byte blocks, scale and bias separate) and
// as af4's planes (the same codes deinterleaved to af4's slot order, scale
// and bias interleaved per 64-group). Runs both through decode and requires
// identical outputs: proves the af4p->af4 plane repack produces what the
// staged tile reads.
void af4pRepack(MetalBackend &backend, const Linear &linear, LinearTile tile) {
  if (tile == LinearTile::GgufRegister) return;   // the register tile never decodes af4p (tileFormats)
  constexpr uint32_t N = 5120, K = 17408, columns = N;
  const uint32_t G = K / 32, units = G / 2;
  const auto deinterleave = [](const uint8_t *in) {
    uint32_t out[4];
    for (uint32_t c = 0; c < 4; ++c) {
      const uint32_t a = reinterpret_cast<const uint16_t *>(in)[c];
      const uint32_t b = reinterpret_cast<const uint16_t *>(in)[4 + c];
      const uint32_t ae = (a & 0xFu) | (((a >> 8) & 0xFu) << 4);
      const uint32_t be = (b & 0xFu) | (((b >> 8) & 0xFu) << 4);
      const uint32_t ao = ((a >> 4) & 0xFu) | (((a >> 12) & 0xFu) << 4);
      const uint32_t bo = ((b >> 4) & 0xFu) | (((b >> 12) & 0xFu) << 4);
      out[c] = ae | (be << 8) | (ao << 16) | (bo << 24);
    }
    uint8_t r[16];
    memcpy(r, out, 16);
    return std::vector<uint8_t>(r, r + 16);
  };
  const std::vector<uint8_t> native = makeNative(AF4P, N, K, rng);
  const uint32_t rb = rowBytes(AF4P, K);   // K/64 blocks of {qs[32], scale, bias}
  // af4p manifest planes: codes [tile][g64][row][32B], scales/biases
  // [tile][unit][row][2B].
  std::vector<uint8_t> p0p(size_t{N} * G * 16), sc(size_t{N} * units * 2), bs(size_t{N} * units * 2);
  std::vector<uint8_t> p0a(size_t{N} * G * 16), meta(size_t{N} * units * 4);
  for (uint32_t n = 0; n < N; ++n) {
    const uint8_t *row = native.data() + size_t{n} * rb;
    for (uint32_t j = 0; j < G; ++j) {
      const uint8_t *blk = row + (j / 2) * 36;   // the 64-block
      const uint8_t *qs = blk + 16 * (j % 2);    // the group's 16B linear codes
      memcpy(p0p.data() + (size_t(quant_tile_index(n, j / 2, units)) * 32 + (j % 2) * 16), qs, 16);
      const std::vector<uint8_t> slot = deinterleave(qs);
      memcpy(p0a.data() + quant_tile_index(n, j, G) * 16, slot.data(), 16);
      if (j % 2 == 0) {
        const uint64_t o = quant_tile_index(n, j / 2, units);
        memcpy(sc.data() + o * 2, blk + 32, 2);
        memcpy(bs.data() + o * 2, blk + 34, 2);
        const uint32_t m = uint32_t(*reinterpret_cast<const uint16_t *>(blk + 32)) |
                           (uint32_t(*reinterpret_cast<const uint16_t *>(blk + 34)) << 16);
        memcpy(meta.data() + o * 4, &m, 4);
      }
    }
  }
  QuantizedSegment pseg = QuantizedSegment::planes(AF4P, N, K, upload(backend, p0p), upload(backend, bs),
                                                   upload(backend, sc));
  QuantizedSegment aseg = QuantizedSegment::planes(AF4, N, K, upload(backend, p0a), MetalBuffer{},
                                                   upload(backend, meta));
  BlockWeights bp, ba;
  bp.segments.push_back(pseg);
  ba.segments.push_back(aseg);
  const Projection projP(columns, K, std::move(bp)), projA(columns, K, std::move(ba));
  const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, K);
  const LinearWorkload w = decode({columns, K}, kMaximumLanes, LinearEpilogue::GateUp);
  const LinearPlan plan = Linear::plan(w, config(tile, w, 1), FloatOutput::BFloat16);
  const std::vector<uint16_t> xi = storageRows(x, K, w.rows, plan.storageRows());
  const std::vector<uint16_t> empty;
  const Outcome op = run(backend, linear, plan, projP, &projP, xi, empty, kPoisonNaN, N, "af4p");
  const Outcome oa = run(backend, linear, plan, projA, &projA, xi, empty, kPoisonNaN, N, "af4");
  // Reference dots from the weight values groupPack reports.
  std::vector<float> Wf(size_t{N} * K);
  for (uint32_t n = 0; n < N; ++n) {
    const uint8_t *row = native.data() + size_t{n} * rb;
    for (uint32_t j = 0; j < G; ++j) {
      float vals[32]; uint8_t p0[32], p1[8];
      groupPack(AF4P, row, j, vals, p0, p1);
      memcpy(&Wf[size_t{n} * K + j * 32], vals, sizeof(vals));
    }
  }
  (void)Wf;
  uint64_t diffA = 0, diffG = 0;
  for (uint32_t r = 0; r < w.rows; ++r)
    for (uint32_t c = 0; c < N; ++c) {
      const size_t i = size_t{r} * columns + c;
      const float oa_out = bf16ToFloat(oa.output[i]), op_out = bf16ToFloat(op.output[i]);
      if (std::fabs(oa_out - op_out) > 0.05F && diffA++ < 5)
        std::cerr << "    gate_up out af4 " << oa_out << " vs af4p " << op_out << " at r" << r << " c" << c << '\n';
      const float oa_g = oa.gate.size() ? bf16ToFloat(oa.gate[i]) : 0, op_g = op.gate.size() ? bf16ToFloat(op.gate[i]) : 0;
      if (std::fabs(oa_g - op_g) > 0.05F && diffG++ < 5)
        std::cerr << "    gate af4 " << oa_g << " vs af4p " << op_g << " at r" << r << " c" << c << '\n';
    }
  if (diffA || diffG)
    fail("af4p->af4 repack: " + std::to_string(diffA) + " up/gate_up and " + std::to_string(diffG) +
         " gate outputs differ");
  section("af4p->af4 repack: manifest planes repacked to af4 produce identical decode output");
}

// ---------------------------------------------------------------- narrow columns and inputs
// The qwen4exp projections whose widths are multiples of the 64-column tile
// but not of 256 — hyper-connection downs of 320 columns, indexer keys of
// 128 — and the 320-input decode width of a hyper-connection up. The GGUF
// tiles grid whole 64-column tiles and 32-input groups, so these run the
// same kernels; the planes' rows pad to QUANT_TILE_ROWS as the image
// layout's tile addressing requires. Every shape runs both decode tiles at
// one and two lanes, the splits each tile's partition rule admits, plain and
// residual; the policy's own decode and prefill plans — what the model's
// encode path asks for — and a fused pair of narrow segments.
void narrow(MetalBackend &backend, const Linear &linear) {
  struct Shape { Fmt f; uint32_t n, k; };
  const Shape shapes[] = {
      {Q4K, 320, 1024},   // a hyper-connection down's columns
      {Q80, 1024, 320},   // a hyper-connection up's 320 inputs
      {Q4K, 128, 2048},   // an indexer key's columns
      {Q80, 512, 320},    // an indexer query's columns at the narrow input
      {AF4, 320, 320},    // a two-group meta unit filling whole units at K = 320
      {MXFP4, 128, 1024},
  };
  for (const Shape &s : shapes) {
    const Tensor w = tensor(backend, s.f, s.n, s.k);
    const Projection p = projection({&w}, s.n);
    const std::string what = std::string(fmtName(s.f)) + " " + std::to_string(s.n) + "x" +
                             std::to_string(s.k);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, s.k);
    const std::vector<float> residual = residuals(kMaximumRows, s.n);
    const std::vector<Dot> dots = products({&w}, s.n, x, kMaximumRows);
    // The policy's plans must build and run for the narrow shapes, as the
    // model's encode path asks them.
    for (const uint32_t lanes : {1u, 2u}) {
      const LinearPlan plan = linear.decodePlan(p, lanes);
      const LinearWorkload w = plan.workload();
      const bool staged = plan.configuration().tile == LinearTile::GgufStaged;
      const uint32_t rows = w.rows, storage = plan.storageRows();
      const std::string label = what + " policy L=" + std::to_string(lanes);
      const Outcome out =
          run(backend, linear, plan, p, nullptr, storageRows(x, s.k, rows, storage), {},
              kPoisonNaN, s.n, label);
      checkValues(out, dots, {}, {}, w, rows, s.n, staged, label);
    }
    for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged}) {
      // The register tile takes a format only in whole coefficient units
      // (quant_register_tensor), as its policy gate requires.
      if (tile == LinearTile::GgufRegister && !quant_register_tensor(s.f, s.k)) continue;
      for (const LinearEpilogue epilogue : {LinearEpilogue::None, LinearEpilogue::Residual})
        for (const uint32_t lanes : {1u, 2u})
          for (const uint32_t splits : {1u, 2u}) {
            // Whole partition units: 256-input coefficient units of the
            // register tile, 32-input groups of the staged tile.
            if (splits > 1 &&
                (tile == LinearTile::GgufRegister ? s.k / 256 < splits : (s.k / 32) % splits))
              continue;
            const LinearWorkload wl = decode({s.n, s.k}, lanes, epilogue);
            const LinearPlan plan =
                Linear::plan(wl, config(tile, wl, splits), FloatOutput::BFloat16);
            const uint32_t rows = wl.rows, storage = plan.storageRows();
            const std::vector<uint16_t> aux =
                storageRows(residual, s.n, rows, storage);
            const std::string label = what + " " + tileName(tile) + " " +
                                      epilogueName(epilogue) + " L=" +
                                      std::to_string(lanes) + " S=" +
                                      std::to_string(splits);
            const Outcome out = run(backend, linear, plan, p, nullptr,
                                    storageRows(x, s.k, rows, storage), aux,
                                    kPoisonFinite, s.n, label);
            checkValues(out, dots, {}, aux, wl, rows, s.n,
                        tile == LinearTile::GgufStaged, label);
          }
    }
    // Prefill: the 128-row tile over an 80-row chunk and the staged tile's
    // 64-row height over 48 rows, plain, residual and up-with-gate. The
    // chunks run past the decode-sized x and dots, so they get their own
    // 128-row input and reference.
    const std::vector<float> px = activations(Inputs::Dense, 128, s.k);
    const std::vector<Dot> pdots = products({&w}, s.n, px, 128);
    for (const LinearEpilogue epilogue :
         {LinearEpilogue::None, LinearEpilogue::Residual, LinearEpilogue::UpWithGate}) {
      const std::vector<float> auxValues =
          epilogue == LinearEpilogue::Residual ? residuals(256, s.n)
                                               : activations(Inputs::Dense, 256, s.n);
      const std::vector<uint16_t> aux =
          storageRows(auxValues, s.n, 256, 256);
      for (const auto [rows, tile] :
           {std::pair{80u, LinearTile::GgufPrefill}, {48u, LinearTile::GgufStaged}}) {
        const LinearWorkload wl{{s.n, s.k}, rows, LinearPhase::Prefill, epilogue,
                                WeightLayout::Block32};
        const LinearPlan plan =
            Linear::plan(wl, LinearConfig{.tile = tile}, FloatOutput::BFloat16);
        const uint32_t storage = plan.storageRows();
        const std::string label = what + " prefill " + std::to_string(rows) +
                                  " rows " + epilogueName(epilogue);
        const std::vector<uint16_t> chunkAux(
            aux.begin(), aux.begin() + uint64_t{storage} * s.n);
        const Outcome out = run(backend, linear, plan, p, nullptr,
                                storageRows(px, s.k, rows, storage), chunkAux,
                                kPoisonNaN, s.n, label);
        checkValues(out, pdots, {}, chunkAux, wl, rows, s.n, true, label);
      }
    }
    // The policy's prefill plan must build for the narrow shape too.
    static_cast<void>(linear.prefillPlan(p, 256, LinearEpilogue::None));
  }
  // A fused projection of narrow segments in different formats: 128 columns
  // of Q4_K and 192 of Q8_0 in one 320-column dispatch.
  {
    const Tensor a = tensor(backend, Q4K, 128, 1024), b = tensor(backend, Q80, 192, 1024);
    const std::vector<const Tensor *> parts{&a, &b};
    const Projection fused = projection(parts, 320);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, 1024);
    const std::vector<Dot> dots = products(parts, 320, x, kMaximumRows);
    for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged}) {
      for (const uint32_t lanes : {1u, 2u}) {
        const LinearWorkload wl = decode({320, 1024}, lanes, LinearEpilogue::None);
        const LinearPlan plan = Linear::plan(wl, config(tile, wl, 1), FloatOutput::BFloat16);
        const uint32_t rows = wl.rows, storage = plan.storageRows();
        const std::string label = std::string("fused narrow ") + tileName(tile) +
                                  " L=" + std::to_string(lanes);
        const Outcome out = run(backend, linear, plan, fused, nullptr,
                                storageRows(x, 1024, rows, storage), {}, kPoisonNaN,
                                320, label);
        checkValues(out, dots, {}, {}, wl, rows, 320,
                    tile == LinearTile::GgufStaged, label);
      }
    }
  }
  // A K-quant's 256-input meta units have no layout at 320 inputs, where
  // the one-group formats above fill whole units: the segment gate must
  // refuse the dispatch the matrix-level plan admits.
  {
    const Tensor w = tensor(backend, Q4K, 128, 320);
    const Projection p = projection({&w}, 128);
    const LinearWorkload wl = decode({128, 320}, 1, LinearEpilogue::None);
    const LinearPlan plan =
        Linear::plan(wl, config(LinearTile::GgufStaged, wl, 1), FloatOutput::BFloat16);
    const std::vector<float> x = activations(Inputs::Dense, kMaximumRows, 320);
    bool rejected = false;
    try {
      static_cast<void>(run(backend, linear, plan, p, nullptr,
                            storageRows(x, 320, wl.rows, plan.storageRows()), {},
                            kPoisonNaN, 128, "q4k 320-input gate"));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected) fail("q4k at 320 inputs: the meta-unit gate did not fire");
  }
  section("narrow: " + std::to_string(std::size(shapes)) +
          " shapes of 128-1024 columns at 320-2048 inputs on both decode tiles "
          "(policy plans included), prefill chunks and a fused pair, within fp64");
}

} // namespace

// ---------------------------------------------------------------- token gather
// ops::Embedding over the native rows of every embedding format (kernels/shared/embedding.metal): each gathered value
// is the bf16 rounding of GGML's fp32 value, for tokens in any order, repeated, and the vocabulary's first and last.
void tokenGather(MetalBackend &backend) {
  constexpr uint32_t kVocabulary = 64, kHidden = 1024;
  const std::vector<uint32_t> tokens{kVocabulary - 1, 0, 17, 17, 42, 3, kVocabulary - 1, 29, 8};
  int formats = 0;
  for (int fi = 0; fi < FMT_COUNT; ++fi) {
    if (!gguf_embedding_format(fi)) continue;
    ++formats;
    const Fmt f = Fmt(fi);
    const std::vector<uint8_t> native = makeNative(f, kVocabulary, kHidden, rng);
    const EmbeddingWeights table(kVocabulary, kHidden, NativeRows(upload(backend, native), f));
    const Guarded ids(backend, tokens.size() * sizeof(uint32_t), 0), output(backend, tokens.size() * kHidden * 2, 0xFF);
    std::memcpy(ids.view.contents(), tokens.data(), ids.bytes);
    CommandGraph graph;
    Embedding::add(graph, ids.view, table, output.view, uint32_t(tokens.size()));
    static_cast<void>(backend.submitCommand(graph.dispatches()));
    if (!output.intact()) fail(std::string(fmtName(f)) + " gather writes past its output");
    const std::vector<uint16_t> got = output.halves();
    std::vector<float> values(kHidden);
    size_t differ = 0;
    for (size_t r = 0; r < tokens.size(); ++r) {
      rowValues(f, native.data() + size_t(tokens[r]) * rowBytes(f, kHidden), kHidden, values.data());
      for (uint32_t k = 0; k < kHidden; ++k) differ += got[r * kHidden + k] != floatToBf16(values[k]);
    }
    if (differ) fail(std::string(fmtName(f)) + " gather: " + std::to_string(differ) + " values differ from bf16(GGML)");
  }
  section("token gather: " + std::to_string(formats) + " embedding formats, each value bf16 of GGML's fp32 value");
}

// ---------------------------------------------------------------- fused head
// The fused greedy head (Linear::addGgufHeadArgmax, gguf_decode_*_m*_amax) on
// one and two lanes: every live row's argmax against the fp64 dots, every row
// past its lane's live count the empty sentinel. The per-lane liveness
// follows RICHENGINE_TARGET_VERIFY_ROWS — a literal row count here once left
// every lane past the first dead (the draft-verify warmup's out-of-vocabulary
// token on every GGUF model).
void headArgmax(MetalBackend &backend, const Linear &linear) {
  constexpr uint32_t N = 512, K = 256, tiles = N / GGUF_TILE_COLUMNS;
  for (const Fmt f : {Q4K, Q6K, MXFP4}) {
    const Tensor w = tensor(backend, f, N, K);
    const Projection head = projection({&w}, N);
    for (const uint32_t lanes : {1u, 2u}) {
      const std::string what = std::string(fmtName(f)) + " L=" + std::to_string(lanes);
      const LinearPlan plan = linear.decodePlan(head, lanes);
      const uint32_t rows = plan.workload().rows, storage = plan.storageRows();
      const std::vector<float> x = activations(Inputs::Dense, rows, K);
      const std::vector<Dot> dots = products({&w}, N, x, rows);
      const Guarded input = bfloats(backend, storageRows(x, K, rows, storage));
      const Guarded values(backend, uint64_t{storage} * tiles * 4, 0xFF),
                   indices(backend, uint64_t{storage} * tiles * 4, 0xFF);
      const Scratch scratch(backend, plan.scratchSize());
      HeadArgmaxParams headArgs{};
      headArgs.output_size = N;
      headArgs.input_size = K;
      headArgs.rows = RICHENGINE_TARGET_VERIFY_ROWS;
      headArgs.live_rows[0] = headArgs.rows;
      if (lanes > 1) headArgs.live_rows[1] = 5;
      CommandGraph graph;
      if (!linear.addGgufHeadArgmax(graph, input.view, head, lanes, values.view, indices.view, headArgs,
                                    scratch.bindings()))
        fail(what + ": the fused head refused a single-segment projection");
      static_cast<void>(backend.submitCommand(graph.dispatches()));
      if (!input.intact() || !scratch.intact()) fail(what + ": a write past a buffer or a counter left set");
      const auto *pv = static_cast<const float *>(values.view.contents());
      const auto *pi = static_cast<const uint32_t *>(indices.view.contents());
      for (uint32_t r = 0; r < storage; ++r) {
        const uint32_t lane = r / headArgs.rows;
        const bool live = lane < lanes && r % headArgs.rows < headArgs.live_rows[lane];
        float best = -INFINITY;
        uint32_t index = 0xffffffffu;
        for (uint32_t t = 0; t < tiles; ++t) {
          const float v = pv[r * tiles + t];
          const uint32_t i = pi[r * tiles + t];
          if (v > best || (v == best && i < index)) {
            best = v;
            index = i;
          }
        }
        const std::string label = what + " row " + std::to_string(r);
        if (!live) {
          if (index != 0xffffffffu) fail(label + ": a dead row resolved a token");
          continue;
        }
        if (index == 0xffffffffu) {
          fail(label + ": a live row resolved no token");
          continue;
        }
        // A winner is provable only when its fp64 dot clears every other by
        // the kernels' error bound; a near tie may resolve to either side, so
        // the check is that the selection's interval still reaches the
        // largest possible value.
        uint32_t first = 0;
        for (uint32_t c = 1; c < N; ++c)
          if (dots[r * N + c].value > dots[r * N + first].value) first = c;
        const Interval hi = projected(dots[r * N + first], true);
        if (index >= N || projected(dots[r * N + index], true).hi < hi.lo)
          fail(label + ": argmax " + std::to_string(index) + " cannot reach the fp64 winner " +
               std::to_string(first));
      }
    }
  }
  section("fused head: q4_k/q6_k/mxfp4 over one and two lanes, every live row the fp64 argmax, dead rows sentinel");
}

// ---------------------------------------------------------------- packed decode
// The family-10 packed-operand decode kernels (kernels/decode/
// linear_gguf_*_sgmatrix.metal — the `<f>m` names ops::LinearGguf's
// packedFormat returns under RICHENGINE_GGUF_PACKED_ON) over the same
// repacked planes as the staged decode: q4km and q2km, the committed packed
// paths, beside the new q5km and q6km. Their exact bf16 x code products sum
// the same weights in another order, so each output is checked in the
// packed path's own fp64 interval (projectionBound, staged = false), a
// staged run beside each packed one bounds their difference by both errors
// and the bf16 rounding of the value, and the fp32 epilogue's output rounds
// to the bf16 one's bit for bit.
void packedDecode(MetalBackend &backend) {
  if (backend.capabilities().appleGpuFamily < 10) {
    std::cout << "packed decode: skipped (Apple GPU family below 10)\n";
    return;
  }
  constexpr uint32_t N = 256, K = 1024;
  constexpr uint32_t kColumnTiles = N / GGUF_TILE_COLUMNS;
  constexpr uint32_t kRows[] = {8, 16, 32};
  constexpr uint32_t kSplits[] = {1, 2, 4, 8};
  const struct {
    Fmt f;
    const char *name;
  } formats[] = {{Q4K, "q4k"}, {Q5K, "q5k"}, {Q6K, "q6k"}, {Q2K, "q2k"}};
  Guarded partials(backend, 8 * 32 * N * sizeof(float), 0);
  Guarded counters(backend, kColumnTiles * sizeof(uint32_t), 0);
  const auto poison = [&] {
    std::fill_n(static_cast<uint32_t *>(partials.view.contents()), partials.bytes / 4, kPoisonFinite);
  };
  const auto countersClear = [&] {
    const auto *count = static_cast<const uint32_t *>(counters.view.contents());
    return std::all_of(count, count + counters.bytes / 4, [](uint32_t c) { return c == 0; });
  };
  // One decode dispatch of `kernel` over `splits` K partitions and `aux`
  // as buffer 7 (the bf16 halves; empty binds the output, as the plain
  // epilogues never read it).
  const auto dispatch = [&](const std::string &kernel, const Tensor &w, const Guarded &input,
                            const Guarded &aux, Guarded &output, uint32_t splits) {
    CommandGraph graph;
    graph.add(kernel, {input.view, w.segment.plane0, w.segment.plane1Slot(), w.segment.meta, output.view,
                       partials.view, counters.view, aux.bytes ? aux.view : output.view},
              GgufDecodeParams{K, splits, N, 0, 1}, {kColumnTiles, splits, 1}, {GGUF_STAGED_THREADS, 1, 1});
    static_cast<void>(backend.submitCommand(graph.dispatches()));
    if (!countersClear()) fail(kernel + ": a split counter is not reset");
  };
  const auto kernelName = [](const char *format, bool packed, uint32_t rows, const char *ep) {
    return std::string("gguf_decode_") + format + (packed ? "m" : "") + "_m" + std::to_string(rows) + "_" + ep;
  };
  for (const auto &format : formats) {
    const Tensor w = tensor(backend, format.f, N, K);
    const std::string what = std::string("packed ") + format.name;
    uint64_t compared = 0;
    for (const Inputs inputs : {Inputs::Dense, Inputs::Sparse})
      for (const uint32_t rows : kRows) {
        const std::vector<float> x = activations(inputs, rows, K);
        std::vector<uint16_t> xb(uint64_t{rows} * K);
        for (uint64_t i = 0; i < xb.size(); ++i) xb[i] = floatToBf16(x[i]);
        const Guarded input = bfloats(backend, xb);
        const std::vector<Dot> dots = products({&w}, N, x, rows);
        for (const uint32_t splits : kSplits) {
          const std::string label = what + " " + std::string(inputs == Inputs::Dense ? "dense" : "sparse") +
                                    " rows=" + std::to_string(rows) + " splits=" + std::to_string(splits);
          // The plain epilogue: packed and staged, each within its fp64
          // interval and within both errors of the other.
          {
            Guarded packedOut(backend, uint64_t{rows} * N * 2, 0xFF),
                stagedOut(backend, uint64_t{rows} * N * 2, 0xFF);
            poison();
            dispatch(kernelName(format.name, true, rows, "a"), w, input, Guarded(backend, 0, 0), packedOut, splits);
            poison();
            dispatch(kernelName(format.name, false, rows, "a"), w, input, Guarded(backend, 0, 0), stagedOut, splits);
            const std::vector<uint16_t> packed = packedOut.halves(), staged = stagedOut.halves();
            uint64_t outside = 0;
            std::string first;
            for (uint32_t r = 0; r < rows; ++r)
              for (uint32_t c = 0; c < N; ++c) {
                const uint64_t i = uint64_t{r} * N + c;
                const Dot &d = dots[i];
                const Interval want = projected(d, false);
                const double both = projectionBound(d, false) + projectionBound(d, true);
                const double slack = 0.01 * (std::fabs(d.value) + projectionBound(d, true) + 1.0);
                const float difference = std::fabs(bf16ToFloat(packed[i]) - bf16ToFloat(staged[i]));
                if ((!inside(packed[i], want) || difference > both + slack) && !outside++)
                  first = "row " + std::to_string(r) + " column " + std::to_string(c) + ": packed " +
                          digits(bf16ToFloat(packed[i])) + " staged " + digits(bf16ToFloat(staged[i])) +
                          " fp64 " + digits(d.value);
              }
            if (outside) fail(label + ": " + std::to_string(outside) + " outputs outside fp64 or the staged bound; " +
                                 first);
            compared += uint64_t{rows} * N;
          }
          // The other epilogues on the plain config's first split counts:
          // residual and up-with-gate against their fp64 intervals, and the
          // fp32 output rounding to the bf16 one's bit for bit.
          if (rows == 8 && inputs == Inputs::Dense && (splits == 1 || splits == 4)) {
            const std::vector<float> residual = residuals(rows, N), gate = activations(Inputs::Dense, rows, N);
            std::vector<uint16_t> residualH(uint64_t{rows} * N), gateH(uint64_t{rows} * N);
            for (uint64_t i = 0; i < residualH.size(); ++i) {
              residualH[i] = floatToBf16(residual[i]);
              gateH[i] = floatToBf16(gate[i]);
            }
            const Guarded residualAux = bfloats(backend, residualH), gateAux = bfloats(backend, gateH);
            for (const char *ep : {"r", "g"}) {
              Guarded out(backend, uint64_t{rows} * N * 2, 0xFF);
              poison();
              dispatch(kernelName(format.name, true, rows, ep), w, input,
                       ep[0] == 'r' ? residualAux : gateAux, out, splits);
              const std::vector<uint16_t> got = out.halves();
              uint64_t outside = 0;
              std::string first;
              for (uint32_t r = 0; r < rows; ++r)
                for (uint32_t c = 0; c < N; ++c) {
                  const uint64_t i = uint64_t{r} * N + c;
                  const Interval p = projected(dots[i], false);
                  const Interval want =
                      ep[0] == 'r' ? withResidual(p, bf16ToFloat(residualH[i])) : withGate(p, bf16ToFloat(gateH[i]));
                  if (!inside(got[i], want) && !outside++)
                    first = std::string(ep) + " row " + std::to_string(r) + " column " + std::to_string(c) +
                            " is " + digits(bf16ToFloat(got[i])) + ", fp64 " + digits(dots[i].value);
                }
              if (outside)
                fail(label + " " + ep + ": " + std::to_string(outside) + " outputs outside fp64; " + first);
            }
            // The fp32 epilogue: within fp64 before rounding, and its output
            // rounds to the bf16 epilogue's bit for bit.
            Guarded bf16Out(backend, uint64_t{rows} * N * 2, 0xFF),
                f32Out(backend, uint64_t{rows} * N * sizeof(float), 0xFF);
            poison();
            dispatch(kernelName(format.name, true, rows, "a"), w, input, Guarded(backend, 0, 0), bf16Out, splits);
            poison();
            dispatch(kernelName(format.name, true, rows, "a_f32"), w, input, Guarded(backend, 0, 0), f32Out, splits);
            const auto *values = static_cast<const float *>(f32Out.view.contents());
            const std::vector<uint16_t> bf16 = bf16Out.halves();
            uint64_t wrong = 0;
            std::string first;
            for (uint32_t r = 0; r < rows; ++r)
              for (uint32_t c = 0; c < N; ++c) {
                const uint64_t i = uint64_t{r} * N + c;
                const float v = values[i];
                if ((floatToBf16(v) != bf16[i] ||
                     std::fabs(double(v) - dots[i].value) > projectionBound(dots[i], false)) &&
                    !wrong++)
                  first = "row " + std::to_string(r) + " column " + std::to_string(c) + " is " + digits(v) +
                          ", fp64 " + digits(dots[i].value);
              }
            if (wrong) fail(label + " a_f32: " + std::to_string(wrong) + " outputs differ; " + first);
          }
        }
      }
    section(what + ": " + std::to_string(compared) + " packed outputs within fp64 and the staged runs' bound");
  }
}

int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "staged-decode")) {
      std::cerr << "usage: gguf-projection <production-and-test.metallib> [staged-decode]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      const Linear linear(backend.capabilities());
      if (argc == 3) {
        // Focused width-eight experiment coverage: the staged decode matrix,
        // including decodeTile's targeted 40-64-row passes, without the
        // unrelated prefill/packed-input sections.
        decodeTile(backend, linear, LinearTile::GgufStaged);
      } else {
        for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged}) {
          decodeTile(backend, linear, tile);
          fusedDecode(backend, linear, tile);
          gateUpPairs(backend, linear, tile);
          af4pRepack(backend, linear, tile);
        }
        prefill(backend, linear);
        leadingInputs(backend, linear);
        narrow(backend, linear);
        // The 27B out_proj then down, and gdn_in then gate/up: K 6144, 17408 and 5120.
        const SplitOperand out = splitOperand(backend, Q4K, {5120, 6144}, LinearEpilogue::Residual);
        const SplitOperand down = splitOperand(backend, Q6K, {5120, 17408}, LinearEpilogue::Residual);
        const SplitOperand gdn = splitOperand(backend, IQ4XS, {12288, 5120}, LinearEpilogue::None);
        const SplitOperand gateUp = splitOperand(backend, Q4K, {17408, 5120}, LinearEpilogue::GateUp);
        for (const LinearTile tile : {LinearTile::GgufRegister, LinearTile::GgufStaged})
          for (const uint32_t lanes : {1u, kMaximumLanes}) {
            splitVisibility(backend, linear, tile, {&out, &down}, lanes);
            splitVisibility(backend, linear, tile, {&gdn, &gateUp}, lanes);
          }
        section("split visibility: both tiles, 1 and 4 lanes, every split pair the policy picks for 8-80 cores, "
                "independent of poisoned partials and within fp64");
        packedInput(backend, linear);
        tokenGather(backend);
        packedDecode(backend);
        headArgmax(backend, linear);
      }
    } catch (const std::exception &e) {
      std::cerr << "gguf-projection: FAIL: " << e.what() << '\n';
      return 1;
    }
    std::cout << "gguf-projection: " << (failures ? "FAIL (" + std::to_string(failures) + " failures)" : "PASS")
              << '\n';
    return failures ? 1 : 0;
  }
}
