// GGUF projections: plan policy and dispatch (kernels/shared/gguf_linear.metal,
// kernels/decode/linear_gguf_sgmatrix.metal).
#include "Linear.hpp"
#include "DecodeI4b.hpp"
#include "Tuning.hpp"
#include "Env.hpp"
#include "ModelPolicy.hpp"
#include "ops/DeviceTuning.hpp"
#include "ops/KernelNames.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/Trellis.h"
#include "ops/BufferExtent.hpp"

#include <algorithm>
#include <cstdlib>
#include <deque>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace richengine::ops {
namespace {

// The segments one fused decode dispatch runs.
constexpr size_t kFusedSegments = std::extent_v<decltype(GgufDecodeFusedParams::cols)>;

// The row chunks a decode plan of `rows` storage rows folds into its grids.
constexpr uint32_t stagedRowChunks(uint32_t rows) noexcept {
  return rows <= 64 ? 1 : rows / 64;
}
std::string decodeKernel(const char *format, uint32_t rows, char epilogue) {
  return std::string(kGgufDecode) + format + "_m" + std::to_string(rows) + "_" + epilogue;
}
std::string prefillKernel(const char *format, char epilogue) {
  return std::string(kGgufPrefill) + format + "_" + epilogue;
}

// Decode kernel names are finite for one model geometry but are encoded once
// per projection per step. The cache lives in a deque so returned views stay
// valid for the encode thread's lifetime; no synchronization is needed.
struct DecodeKernelEntry final {
  std::string format;
  uint32_t rows = 0;
  uint32_t lanes = 0;
  char epilogue = 0;
  FloatOutput destination = FloatOutput::BFloat16;
  bool instance = false;
  bool grouped = false;
  std::string name;
};

template <class Make>
std::string_view memoizedDecodeKernel(const char *format, uint32_t rows,
                                      uint32_t lanes, char epilogue,
                                      FloatOutput destination, bool instance,
                                      bool grouped, Make &&make) {
  static thread_local std::deque<DecodeKernelEntry> entries;
  for (const DecodeKernelEntry &entry : entries) {
    if (entry.format == format && entry.rows == rows &&
        entry.lanes == lanes && entry.epilogue == epilogue &&
        entry.destination == destination && entry.instance == instance &&
        entry.grouped == grouped)
      return entry.name;
  }
  DecodeKernelEntry entry;
  entry.format = format;
  entry.rows = rows;
  entry.lanes = lanes;
  entry.epilogue = epilogue;
  entry.destination = destination;
  entry.instance = instance;
  entry.grouped = grouped;
  entry.name = make();
  entries.push_back(std::move(entry));
  return entries.back().name;
}

std::string_view decodeKernelName(const char *format, uint32_t rows,
                                  char epilogue) {
  return memoizedDecodeKernel(
      format, rows, 0, epilogue, FloatOutput::BFloat16, false, false,
      [&] { return decodeKernel(format, rows, epilogue); });
}

std::string_view decodeKernelInstance(const char *format, uint32_t rows,
                                      char epilogue,
                                      FloatOutput destination) {
  return memoizedDecodeKernel(
      format, rows, 0, epilogue, destination, true, false, [&] {
        return kernelInstance(decodeKernel(format, rows, epilogue),
                              destination);
      });
}

std::string_view decodeSgKernelInstance(const char *format, uint32_t lanes,
                                        char epilogue,
                                        FloatOutput destination) {
  return memoizedDecodeKernel(
      format, 0, lanes, epilogue, destination, true, true, [&] {
        return kernelInstance(
            std::string(kGgufDecodeSg) + format + "_l" +
                std::to_string(lanes) + "_" + epilogue,
            destination);
      });
}

// The kernel token of a segment's format, and whether the runtime-format
// kernels take their `_n` variant. On Apple GPU family 10 and up MXFP4
// decodes on the Metal 4.1 packed FP4-E2M1 path (the `n` kernels; earlier
// families never create their pipelines, whose AIR would not lower there).
const char *kernelFormat(const DevicePolicy &device, const QuantizedSegment &s) {
  return device.nativeFormats() && s.formatId == GGUF_FMT_MXFP4 ? "mxfp4n" : s.name();
}
// Decode tiles on Apple GPU family 10 and up feed MXFP4 to the Metal 4.1
// multiplane matmul (gguf_decode_mxfp4m_* in shared/gguf_linear.metal)
// instead of dequantizing it. The tile restages the shared activations per
// group, a cost per lane linear in the tile's rows, so it wins the 8- and
// 16-row tiles and loses the 32-row one to the staged decode at every split
// (mxfp4 5120 x 8192 on a 20-core M5 Pro, best split, ms: 8 rows 0.19 vs
// 0.25 staged; 16 rows 0.23 vs 0.32; 32 rows 0.41 vs 0.34 — kMxfp4Tiers
// picks the splits it wins by).
// The formats with a packed-operand decode kernel (`<f>m`, the
// gguf_decode_packed instantiations of shared/gguf_linear.metal and Q2_K's
// of decode/linear_gguf_q2k_sgmatrix.metal) on Apple
// GPU family 10 and up. Measured 2.5-4x slower than the staged decode at
// every row count and split (see the tile's comment in
// kernels/common/gguf_mxfp4_tile.h), so decodeFormat keeps them for
// benchmarks only: RICHENGINE_GGUF_PACKED_ON selects them.
const char *packedFormat(uint32_t formatId) noexcept {
  switch (formatId) {
  case GGUF_FMT_Q40: return "q40m";
  case GGUF_FMT_Q41: return "q41m";
  case GGUF_FMT_Q4K: return "q4km";
  case GGUF_FMT_Q80: return "q80m";
  case GGUF_FMT_PQ20: return "pq20m";
  case GGUF_FMT_Q2K: return "q2km";
  case GGUF_FMT_Q5K: return "q5km";
  case GGUF_FMT_Q6K: return "q6km";
  default: return nullptr;
  }
}
bool packedDecodeEnabled() {
  static const bool on = tuning().ggufPackedOn;
  return on;
}
// A segment written in RICHENGINE_DECODE_I4B's K-major Q4_0 planes. Direct
// weights cannot take the coefficient-stage or fused multi-format tiles.
bool usesI4b(std::span<const Projection *const> projections) {
  for (const Projection *p : projections) {
    if (!p) continue;
    for (const QuantizedSegment &s : p->blocks().segments)
      if (s.i4b || s.oqi4b) return true;
  }
  return false;
}
const char *decodeFormat(const DevicePolicy &device, const QuantizedSegment &s, uint32_t rows) {
  if (!device.nativeFormats()) return kernelFormat(device, s);
  if (s.formatId == GGUF_FMT_MXFP4 && rows <= 16) return "mxfp4m";
  // Unlike MXFP4 a packed format decodes on its tile at every tile height: a
  // lane's rows must equal the one-lane projection bitwise, which only holds
  // within one decode path.
  if (packedDecodeEnabled())
    if (const char *packed = packedFormat(s.formatId)) return packed;
  return kernelFormat(device, s);
}
// Whether a format has a native-operand decode tile in dispatch
// (decodeFormat), whose split demand is the MXFP4 tile's rather than the
// staged tile's.
bool nativeDecodeFormat(uint32_t formatId) noexcept {
  return formatId == GGUF_FMT_MXFP4 || (packedDecodeEnabled() && packedFormat(formatId));
}

// Whether Apple9 decodes a plan's projections (a gate/up plan's two) on the
// staged tile: where it holds the lanes' rows unpadded, so the plan binds the
// register tile's rows, and every quantized segment is in a format of
// apple9StagesFormat, or in Q2_K from two lanes. On a 40-core M3 Max at
// 17408x5120 and 5120x17408, best split of each tile, the staged tile takes
// 6-21% less time on those formats at one lane, 2-11% at two and 2-9% at
// four, and on Q2_K 24-33% less at two and four lanes but 5-8% more at one.
// Three lanes pad its 24 rows to 32, where it takes 16-47% more for every
// format; the other formats keep the register tile, 6-44% faster at one lane.
bool apple9Stages(LinearWorkload w, std::span<const Projection *const> projections) {
  // rows pack at the draft's verify stride, not the compiled 16 — the
  // producer records the lane count because it is unrecoverable here.
  const uint32_t lanes = w.lanes ? w.lanes : w.rows / RICHENGINE_TARGET_VERIFY_ROWS;
  bool quantized = false;
  for (const Projection *p : projections) {
    if (!p) continue;
    for (const QuantizedSegment &s : p->blocks().segments) {
      if (s.isFloat()) continue;
      if (!apple9StagesFormat(s.formatId) && !(s.formatId == GGUF_FMT_Q2K && lanes >= 2)) return false;
      quantized = true;
    }
  }
  return quantized && stagedTileRows(w.rows) == w.rows;
}

// The projection is the plan's matrix, and each of its segments (which tile
// its leading columns) fills whole column tiles of its kernels: 64 columns
// for a quantized segment, 8 for a float one (addGgufFloat; F32 alpha/beta
// are 96 columns on the 27B); the columns past the last segment are padding
// no kernel writes. A fused projection keeps the layout's sizes: the 35B
// GGUF's packed GDN row is 12544 columns (the affine layout's), its
// qkv|z|alpha-beta segments 12352.
void requireSegments(const Projection &p, LinearMatrix matrix) {
  if (p.outputSize != matrix.outputSize || p.inputSize != matrix.inputSize)
    throw std::invalid_argument("block projection does not match plan");
  for (const QuantizedSegment &s : p.blocks().segments) {
    if (s.isTrellis()) {
      if (s.outputSize % 16 || s.inputSize % 16)
        throw std::invalid_argument("trellis segments do not fill whole coded tiles");
      const TrellisWeight &t = *s.trellisData;
      requireBytes(t.pre, uint64_t{s.inputSize} * 4, "trellis pre");
      requireBytes(t.post, uint64_t{s.outputSize} * 4, "trellis post");
      requireBytes(t.scales, uint64_t{s.inputSize / 16} * 2, "trellis scales");
      if (t.hasPin) requireBytes(t.pin, uint64_t{s.inputSize} * 4, "trellis pin");
      if (t.hasPout) requireBytes(t.pout, uint64_t{s.outputSize} * 4, "trellis pout");
      continue;
    }
    if (s.outputSize % (s.isFloat() ? 8u : GGUF_TILE_COLUMNS))
      throw std::invalid_argument("block segments do not fill whole column tiles");
    if (!s.isFloat()) {
      // The image's meta unit is meta_groups quant groups of 32 inputs:
      // inputs that do not fill whole units have no plane layout the
      // kernels' group walk reads (a 320-input Q8_0 segment fills ten
      // units; a Q4_K one needs whole 256-input superblocks).
      if (s.inputSize % (32 * s.format().meta_groups))
        throw std::invalid_argument("block segments do not fill whole meta units");
      requireSegmentPlanes(s, "projection", p.planeInputs());
    }
  }
}

// Columns of the segments, which the fused kernels' grids cover.
uint32_t segmentColumns(const Projection &p) {
  uint32_t columns = 0;
  for (const QuantizedSegment &s : p.blocks().segments) columns += s.outputSize;
  return columns;
}

// RICHENGINE_PREFILL_FAST_INT8's GGUF half: the flag and the
// RICHENGINE_PREFILL_I8_SKIP epilogue mask Linear.cpp's affine path reads.
bool ggufInt8Prefill(LinearEpilogue epilogue) {
  static const bool on = model::modelPolicy().prefillFastInt8;
  static const uint32_t skip = envUint("RICHENGINE_PREFILL_I8_SKIP", 0);
  // The int8 tiles instantiate no relu² epilogue; the bf16 tile runs it.
  if (epilogue == LinearEpilogue::ReluSquared) return false;
  return on && !(skip & (1u << uint32_t(epilogue)));
}

// The kernel name suffix of an epilogue and the buffer it reads besides the
// input (the output for a plain projection, which reads none): 'r' adds the
// residual, 'g' multiplies silu(gate) from the gate scratch, 'q' squares the
// relu of the sum and reads no auxiliary buffer.
char epilogueSuffix(LinearEpilogue epilogue) noexcept {
  return epilogue == LinearEpilogue::None        ? 'a'
       : epilogue == LinearEpilogue::Residual    ? 'r'
       : epilogue == LinearEpilogue::ReluSquared ? 'q'
                                                 : 'g';
}
const metal::MetalBuffer &epilogueInput(const LinearBuffers &b, LinearEpilogue epilogue) noexcept {
  return epilogue == LinearEpilogue::Residual ? b.residual
       : epilogue == LinearEpilogue::None     ? b.output
       : epilogue == LinearEpilogue::ReluSquared ? b.output
                                              : b.gateScratch;
}

// The parameters and planes of a fused decode dispatch, which runs every
// segment of a fused projection (qkv|z|ab, q|k|v) in one dispatch, over
// `order`, the segments in dispatch order. Slots past the last segment take
// no columns and bind its planes again.
GgufDecodeFusedParams fusedSegments(const LinearPlan &plan, std::span<const QuantizedSegment *const> order,
                                    metal::BufferList &bindings) {
  const LinearWorkload w = plan.workload();
  if (order.size() > kFusedSegments || w.epilogue != LinearEpilogue::None)
    throw std::invalid_argument("a fused block projection takes at most three segments and no epilogue");
  GgufDecodeFusedParams params{w.matrix.inputSize, plan.configuration().splits, w.matrix.outputSize,
                               {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, 0};
  for (size_t i = 0; i < kFusedSegments; ++i) {
    const QuantizedSegment &s = *order[std::min(i, order.size() - 1)];
    if (i < order.size()) {
      params.cols[i] = s.outputSize;
      params.fmt[i] = s.formatId;
      params.offset[i] = s.columnOffset;
    }
    bindings.insert(bindings.end(), {s.plane0, s.plane1Slot(), s.meta});
  }
  params.spread = plan.configuration().spread;
  return params;
}

// Whether the staged decode tiles on this device spread their K walks and
// run a gate/up pair of one format in one pass: Apple10 and later from 16
// cores (the split rule's world — below that the extra stage read loses).
inline bool spreadsStagedDecode(const DevicePolicy &policy) noexcept {
  return policy.family >= 10 && policy.cores >= 16;
}
// A gate/up pair of n x k tensors in one pass, its K split as one projection
// of the pair's 2n columns.
inline LinearConfig oneGateUpPassDecode(const DevicePolicy &policy, uint32_t n, uint32_t k) {
  return {.tile = LinearTile::GgufStaged, .splits = decodeSplits(policy, 2 * n, k, stagedTiers(policy)),
          .spread = true, .oneGateUpPass = true};
}
// Whether a segment takes the register tile (quant_register_tensor): the
// float segments ProjectionShape counts as taking it skip the format table.
bool registerTileTakes(const QuantizedSegment &s) {
  return s.isFloat() || quant_register_tensor(s.formatId, s.inputSize);
}
// Whether a segment stores at least four bits per weight (quant_four_bits).
bool fourBitsPerWeight(const QuantizedSegment &s) {
  return s.isFloat() || quant_four_bits(s.formatId);
}
bool everyQuantizedSegment(std::span<const Projection *const> projections, bool (*takes)(const QuantizedSegment &)) {
  for (const Projection *p : projections)
    if (p)
      for (const QuantizedSegment &s : p->blocks().segments)
        if (!takes(s)) return false;
  return true;
}
// Apple10 runs decode steps on the register tile on narrow grids: where the
// grid, a threadgroup per 64 columns (a gate/up pair's that runs in one pass
// staged) and lane, holds fewer than one and a half threadgroups per core,
// half that in formats of fewer than four bits per weight.
inline bool apple10Registers(const DevicePolicy &policy, uint32_t rows, uint32_t columns, bool fourBits) noexcept {
  const uint32_t lanes = rows / RICHENGINE_TARGET_VERIFY_ROWS;
  return uint64_t{fourBits ? 2u : 4u} * (columns / GGUF_TILE_COLUMNS) * lanes < uint64_t{3} * policy.cores;
}
// Whether a gate/up plan's projections, up then gate, are single tensors of
// one format, which the one-pass kernels take.
inline bool oneFormat(std::span<const Projection *const> projections) {
  if (projections.size() != 2 || !projections[0] || !projections[1]) return false;
  const std::vector<QuantizedSegment> &up = projections[0]->blocks().segments,
                                      &gate = projections[1]->blocks().segments;
  return up.size() == 1 && gate.size() == 1 && !up.front().isFloat() &&
         up.front().formatId == gate.front().formatId;
}

// The K splits a block plan's tile may take for `k` inputs, which the split
// rule's multiple-of-256 assumption does not guarantee of narrow K:
// requireBlockConfiguration has staged partitions cover whole 32-input
// groups and the register tile whole 256-input units, so a wider pick is
// halved until it fits (splits are powers of two).
LinearConfig fitBlockSplits(LinearConfig config, uint32_t k) {
  if (config.tile == LinearTile::GgufRegister) {
    while (config.splits > 1 && k / 256 < config.splits) config.splits >>= 1;
  } else {
    while (config.splits > 1 && (k / 32) % config.splits) config.splits >>= 1;
  }
  return config;
}

// A single tensor's decode dispatches through `tensor(segment, epilogue
// suffix, output, epilogue input)`: gate/up as a gate pass into the gate
// scratch and an up pass whose epilogue applies silu(gate) to the bf16 up
// value, any other epilogue in one dispatch.
template <class Tensor>
void addDecodeTensor(const LinearBuffers &b, LinearEpilogue epilogue, const QuantizedSegment &segment,
                     const Projection *gate, const Tensor &tensor) {
  if (epilogue != LinearEpilogue::GateUp) {
    tensor(segment, epilogueSuffix(epilogue), b.output, epilogueInput(b, epilogue));
    return;
  }
  const std::vector<QuantizedSegment> &gates = gate->blocks().segments;
  if (gates.size() != 1) throw std::invalid_argument("block gate/up takes single tensors");
  tensor(gates.front(), epilogueSuffix(LinearEpilogue::None), b.gateScratch, b.gateScratch);
  tensor(segment, epilogueSuffix(LinearEpilogue::UpWithGate), b.output, b.gateScratch);
}

} // namespace

void LinearPlan::requireBlockConfiguration() const {
  const uint32_t k = workload_.matrix.inputSize;
  const LinearConfig &c = config_;
  const bool decode = workload_.phase == LinearPhase::Decode;
  if (c.simdgroups != LinearConfig{}.simdgroups)
    throw std::invalid_argument("the GGUF tiles fix their threadgroups and take the default simdgroups");
  if (c.tile == LinearTile::GgufRegister) {
    // Split boundaries fall on 256-input coefficient units.
    if (!decode || !c.validSplits() || k / 256 < c.splits)
      throw std::invalid_argument("the register block decode tile takes a K unit per split");
    return;
  }
  if (c.tile == LinearTile::GgufPrefill) {
    if (decode || c.splits != 1) throw std::invalid_argument("invalid block prefill configuration");
    return;
  }
  if (!c.validSplits() || (k / 32) % c.splits)
    throw std::invalid_argument("staged block splits take whole 32-input groups");
  // Prefill chunks of up to a decode batch run the staged tile and split K
  // as in decode; longer ones, up to kMaximumStagedPrefillRows, its 64-row
  // tile.
  if (config_.sixteenRows &&
      (config_.tile != LinearTile::GgufStaged || !decode ||
       workload_.rows != RICHENGINE_TARGET_VERIFY_ROWS))
    throw std::invalid_argument("invalid sixteen-row decode plan");
  if (!decode && workload_.rows > kMaximumStagedPrefillRows)
    throw std::invalid_argument("the staged block tile runs prefill chunks of up to 64 rows");
  if (c.spread && c.tile != LinearTile::GgufStaged)
    throw std::invalid_argument("only the staged block tile spreads its walks");
  if (c.oneGateUpPass &&
      (c.tile != LinearTile::GgufStaged || !decode || workload_.epilogue != LinearEpilogue::GateUp))
    throw std::invalid_argument("the staged block tile alone runs a gate/up pair in one pass");
}

uint32_t LinearPlan::blockStorageRows() const noexcept {
  if (config_.tile == LinearTile::GgufRegister) return workload_.rows;
  if (config_.sixteenRows) return 16;
  if (config_.tile == LinearTile::GgufPrefill)
    return (workload_.rows + GGUF_PREFILL_ROWS - 1) / GGUF_PREFILL_ROWS * GGUF_PREFILL_ROWS;
  // Decode plans wider than the 64-row tile pad to whole row chunks; prefill
  // chunks never exceed it (ggufBaseline), so their rows pad as before.
  return workload_.phase == LinearPhase::Decode ? stagedChunkedStorageRows(workload_.rows)
                                                : stagedTileRows(workload_.rows);
}

LinearScratchSize LinearPlan::blockScratchSize() const noexcept {
  const auto [n, k] = workload_.matrix;
  // Register tile: the Table16 table and sums, [lane][split][row][column]
  // partials and one counter per 64-column tile, which covers every lane.
  // Every binding exists even without splits.
  if (config_.tile == LinearTile::GgufRegister) {
    const uint64_t rows = workload_.rows;
    return {tableBytes(k, rows), tableSumsBytes(LinearInput::Table16, k, rows),
            config_.splits > 1 ? config_.splits * rows * n * sizeof(float) : sizeof(float),
            config_.splits > 1 ? uint64_t{n / tileColumns()} * sizeof(uint32_t) : sizeof(uint32_t)};
  }
  // Staged split-K: [split][row][column] fp32 partials over the tile's rows,
  // a one-pass gate/up's of both tensors, and one counter per column tile (a
  // tile covers every row of the dispatch): 64 columns, 32 in one pass. The
  // prefill tile never splits.
  const uint64_t columns = config_.oneGateUpPass ? 2 * uint64_t{n} : n;
  const uint32_t tile = config_.oneGateUpPass ? GGUF_STAGED_COLUMNS : GGUF_TILE_COLUMNS;
  // A decode plan wider than the 64-row tile folds its row chunks into the
  // grid (stagedRowChunks): each chunk reduces into its own counters.
  const uint64_t chunks = config_.tile == LinearTile::GgufStaged && workload_.phase == LinearPhase::Decode
                              ? stagedRowChunks(storageRows())
                              : 1;
  LinearScratchSize size =
      config_.splits > 1
          ? LinearScratchSize{0, 0, uint64_t{config_.splits} * storageRows() * columns * sizeof(float),
                              chunks * uint64_t{n / tile} * sizeof(uint32_t)}
          : LinearScratchSize{};
  // A prefill plan that may pack its activations (packsActivations): the
  // slot-permuted fp16 plane goes in scratch.input and its per-(row, group)
  // exponent bytes in scratch.sums (kernels/common/gguf_mxfp4p_tile.h's
  // layout). Chunk rows never exceed the tile's storage rows.
  if (packs_) {
    const uint64_t rows = storageRows();
    size.input = rows * k * sizeof(uint16_t);
    size.sums = rows * (k / 32);
  }
  // Exact affine oQ-i4b correction reads one fp32 sum per activation row and
  // K64 group. It shares scratch.input: direct oQ and MXFP4 packing never run
  // in one projection. Presence of the flag preserves flag-off memory exactly.
  if (oqi4b_ && k % 64 == 0)
    size.input = std::max(size.input, uint64_t{storageRows()} * (k / 64) * sizeof(float));
  return size;
}

LinearConfig Linear::ggufBaseline(LinearWorkload w, std::span<const Projection *const> projections) const {
  const auto [n, k] = w.matrix;
  bool trellis = false;
  for (const Projection *p : projections)
    if (p)
      for (const QuantizedSegment &s : p->blocks().segments) trellis |= s.isTrellis();
  if (trellis)
    return {.tile = w.phase == LinearPhase::Prefill && w.rows > kMaximumStagedPrefillRows ? LinearTile::GgufPrefill : LinearTile::GgufStaged,
            .splits = 1};
  // Direct i4b weights have no coefficient-stage representation: keep every
  // decode width on the staged dispatch contract, whose 64-row chunking the
  // direct kernels implement. This outranks measured/register plans.
  if (w.phase == LinearPhase::Decode && usesI4b(projections)) {
    LinearConfig config = fitBlockSplits(LinearConfig{.tile = LinearTile::GgufStaged,
                                                      .splits = decodeSplits(policy_, n, k, stagedTiers(policy_)),
                                                      .spread = spreadsStagedDecode(policy_)},
                                         k);
    // The oQ-i4b tile's split partitions cover whole K64 groups. Its M8
    // instantiation is a poor hardware shape: MPP's direct int4 tile already
    // pads narrow decodes toward a 16-row fragment, so computing two padded
    // rowsets in one M16 tile is faster than the M8 kernel while leaving
    // every live row bitwise independent (padding rows are discarded).
    while (config.splits > 1 && (k / 64) % config.splits) config.splits >>= 1;
    return config;
  }
  // The install's own kernel-pass measurement outranks every rule below. An
  // explicit staged-64 opt-out still excludes the measured rows that name
  // the experimental tile: their shapes otherwise become register-tile
  // decodes, as the unmeasured rows below do.
  if (const auto measured = measuredLinearPlan(policy_, w)) {
    if (!tuning().ggufDecode64 && w.phase == LinearPhase::Decode && w.rows > 32 &&
        measured->tile == LinearTile::GgufStaged)
      return fitBlockSplits(registerDecode(policy_, n, k), k);
    return fitBlockSplits(*measured, k);
  }
  // Prefill: 128-row tiles. A chunk of up to 32 rows runs the staged tile
  // of its rows (8, 16 or 32, two simdgroups) with the decode split rule:
  // the same half stage and matmul rows, so its outputs equal the prefill
  // tile's up to the K split's fp32 reassociation (gguf-projection full),
  // and each simdgroup streams its own 32 columns instead of four 8-row
  // simdgroups sharing a stage. Unsplit, on a 17408 x 5120 Q4_K projection
  // that is 1.8-2.9x faster on a 16-core M5 Pro (its neural accelerator pads
  // 8 rows to 16) and 1.1-2.8x on a 40-core M3 Max; the 27B down and output
  // projections split in two gain 24-37% more on the 16-core M5 Pro.
  //
  // Past 32 rows the prefill tile takes about as long for 33 rows as for
  // 64: 0.58 ms on that Q4_K projection on the 16-core M5 Pro, against 0.25
  // ms for the 32-row staged tile. On Apple10 a chunk of up to
  // kMaximumStagedPrefillRows rows runs the staged tile's 64-row height,
  // which reads the weights once: 0.48 ms there, and 6-43% less than the
  // prefill tile over the 27B's Q4_K, MLX 4-bit and Q8_0 projections at the
  // split rule's choice (gguf-projection-benchmark prefill=33,48,64).
  // Apple9 is unmeasured and keeps the prefill tile.
  if (w.phase == LinearPhase::Prefill) {
    const bool staged = w.rows <= 32 ||
                        (policy_.family == 10 && w.rows <= kMaximumStagedPrefillRows);
    return fitBlockSplits(staged ? LinearConfig{.tile = LinearTile::GgufStaged,
                                                .splits = decodeSplits(policy_, n, k, stagedTiers(policy_))}
                                 : LinearConfig{.tile = LinearTile::GgufPrefill},
                         k);
  }
  // A decode step wider than the staged decode tile runs the register
  // kernels, whose `_l` variants scale to the batch's rows. On Apple10 the
  // staged 64-row height can serve 33-64-row steps instead, reading the
  // weights once where the register tile's `_l` variants measured 2.5-4x
  // slower on the affine formats (gguf-projection-benchmark, 20-core
  // M5 Pro), and steps of up to two of its heights (the width-eight batch's
  // 80-128 rows) in row chunks folded into the dispatch's K partitions —
  // two weight passes a step, against the register `_l9`-`_l16` collapse
  // measured end to end (scratch/width8-e2e-validation). The width-eight
  // lane experiment keeps that height behind RICHENGINE_GGUF_DECODE64
  // (Tuning.hpp); production width four defaults it on. Its one-pass
  // gate/up kernel is 5.5x slower than the two-pass staged pair at 64
  // rows, so decode beyond 32 rows keeps the pair.
  // The relu² epilogue instantiates on the staged tile alone, which holds
  // every decode step's rows, so its plans never take the register tile.
  if (w.epilogue != LinearEpilogue::ReluSquared &&
      w.rows > 32 &&
      !(policy_.family == 10 && tuning().ggufDecode64 && w.rows <= 2 * kMaximumStagedPrefillRows))
    return fitBlockSplits(registerDecode(policy_, n, k), k);
  // Apple9 runs matrix operations on the FP32 pipe, so the exact register
  // kernel beats staging but for the projections apple9Stages names. A
  // projection with a segment the register tile does not decode stages
  // rather than reading it wrongly (quant_register_format).
  if (w.epilogue != LinearEpilogue::ReluSquared &&
      policy_.isApple9() && everyQuantizedSegment(projections, registerTileTakes) &&
      !apple9Stages(w, projections))
    return fitBlockSplits(registerDecode(policy_, n, k), k);
  const bool spreads = spreadsStagedDecode(policy_);
  const bool onePass =
      spreads && w.rows <= 32 && w.epilogue == LinearEpilogue::GateUp &&
      oneFormat(projections);
  // Apple10 runs decode steps on the register tile on narrow grids
  // (apple10Registers), where the staged tile's columns-per-core run its
  // threads too few; every segment must take the tile's coefficient units.
  // Steps wider than 64 rows stay on the staged tile's row chunks instead:
  // the register tile's `_l9` and wider forms are the width-eight collapse
  // the chunks replace.
  const ProjectionShape shape =
      projections.empty() || !projections.front() ? ProjectionShape{} : projections.front()->shape();
  if (w.epilogue != LinearEpilogue::ReluSquared && w.rows <= 64 && shape.registerFormats &&
      everyQuantizedSegment(projections, registerTileTakes) &&
      apple10Registers(policy_, w.rows, onePass ? 2 * n : n,
                       shape.fourBits && everyQuantizedSegment(projections, fourBitsPerWeight)))
    return fitBlockSplits(registerDecode(policy_, n, k), k);
  bool native = false;
  for (const Projection *p : projections) {
    if (!p) continue;
    for (const QuantizedSegment &s : p->blocks().segments) native |= nativeDecodeFormat(s.formatId);
  }
  LinearConfig config =
      onePass ? oneGateUpPassDecode(policy_, n, k)
              : LinearConfig{.tile = LinearTile::GgufStaged,
                             .splits = decodeSplits(policy_, n, k,
                                                    native && policy_.nativeFormats() ? mxfp4Tiers()
                                                                                      : stagedTiers(policy_)),
                             .spread = spreads};
  // Measured per-shape splits scope themselves to the devices they name
  // (DeviceTuning.cpp). The actual row count wins, so a 24-row batch can
  // take a plan distinct from the 32-row tile it pads into; the tile-row
  // lookup stays the fallback.
  if (!onePass) {
    if (const uint32_t splits = measuredGgufSplits(policy_, n, k, w.rows, native))
      config.splits = splits;
    else if (const uint32_t splits = measuredGgufSplits(policy_, n, k, stagedTileRows(w.rows), native))
      config.splits = splits;
  }
  // Under 4.5 bits a lane's rows run on the 16-row tile in two halves (the
  // tile's bit rows carry its lane) where its own plan is unsplit.
  // sixteenRows needs the input arena's storageRows pad to 16
  // (decodeStorageRows) before it may engage — disabled until then.
  if (false && shape.underFourAndHalfBits && w.epilogue != LinearEpilogue::GateUp &&
      w.rows == RICHENGINE_TARGET_VERIFY_ROWS && config.splits == 1 &&
      policy_.family >= 10)
    config.sixteenRows = true;
  return fitBlockSplits(config, k);
}

LinearScratchSize Linear::ggufDecodeScratchSize(LinearWorkload w) const {
  const auto [n, k] = w.matrix;
  LinearScratchSize size = LinearPlan(w, baseline(w)).scratchSize();
  if (w.epilogue == LinearEpilogue::GateUp && spreadsStagedDecode(policy_))
    size.include(LinearPlan(w, fitBlockSplits(oneGateUpPassDecode(policy_, n, k), k)).scratchSize());
  // A lane may run the 16-row tile (sixteenRows): its input table takes
  // twice the rows of the 8-row plan — reserve it either way.
  if (w.rows == RICHENGINE_TARGET_VERIFY_ROWS)
    size.include(LinearPlan(w, LinearConfig{.tile = LinearTile::GgufStaged,
                                            .sixteenRows = true})
                     .scratchSize());
  if (policy_.isApple9()) {
    size.include(LinearPlan(w, fitBlockSplits(stagedDecode(policy_, n, k), k)).scratchSize());
    // Decode steps wider than the staged tile run the register kernels
    // (ggufBaseline): their split count comes from the register tiers,
    // which the baseline does not reach on Apple9.
    size.include(LinearPlan(w, fitBlockSplits(registerDecode(policy_, n, k), k)).scratchSize());
  }
  if (policy_.family >= 10) {
    // Apple10 picks the register tile on narrow grids (apple10Registers):
    // reserve its Table16 operand, which the projections here are not known
    // to exclude.
    size.include(LinearPlan(w, fitBlockSplits(registerDecode(policy_, n, k), k)).scratchSize());
  }
  if (policy_.nativeFormats() && w.phase == LinearPhase::Decode && w.weightLayout == WeightLayout::Block32) {
    // An MXFP4 segment decodes on the MXFP4 tiers' splits (ggufBaseline),
    // which the baseline computed without segments under-reserves: reserve
    // the split partials and counters the MXFP4 rule may take. The measured
    // per-shape overrides can exceed either tier's pick, so the reservation
    // takes the largest of all three (the segments are not known here).
    const uint32_t splits = std::max(decodeSplits(policy_, n, k, mxfp4Tiers()),
                                     measuredGgufSplitBound(policy_, n, k, stagedTileRows(w.rows)));
    size.include(LinearPlan(w, fitBlockSplits(LinearConfig{.tile = LinearTile::GgufStaged,
                                                           .splits = splits},
                                             k))
                     .scratchSize());
  }
  // A decode plan packs its activations when a projection is MXFP4
  // (packsDecode): reserve the slot-permuted fp16 plane and the per-(row,
  // group) exponent bytes unconditionally, the segments being unknown here.
  if (policy_.nativeFormats() && w.phase == LinearPhase::Decode &&
      w.weightLayout == WeightLayout::Block32) {
    const uint64_t rows = stagedTileRows(w.rows);
    LinearScratchSize packed{};
    packed.input = rows * k * sizeof(uint16_t);
    packed.sums = rows * (k / 32);
    size.include(packed);
  }
  return size;
}

void Linear::addGguf(metal::CommandGraph &graph, const LinearBuffers &b,
                       const Projection &p, const LinearPlan &plan,
                       const Projection *gate, bool *ggufInt8Input) const {
  const LinearWorkload w = plan.workload();
  const uint32_t k = w.matrix.inputSize;
  requireSegments(p, w.matrix);
  if (gate) requireSegments(*gate, w.matrix);
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (std::any_of(segments.begin(), segments.end(), [](const QuantizedSegment &s) { return s.isFloat(); })) {
    // The quantized segments, which precede the float ones, run the plan's tiles.
    addGgufFloatSegments(graph, b, p, plan);
    BlockWeights weights{segments};
    std::erase_if(weights.segments, [](const QuantizedSegment &s) { return s.isFloat(); });
    if (!weights.segments.empty()) {
      Projection quantized(p.outputSize, p.inputSize, std::move(weights));
      quantized.rotation = p.rotation;
      addGguf(graph, b, quantized, plan, gate, ggufInt8Input);
    }
    return;
  }
  bool hasTrellis = false;
  for (const QuantizedSegment &s : p.blocks().segments) hasTrellis |= s.isTrellis();
  if (hasTrellis) {
    if (!std::all_of(segments.begin(), segments.end(), [](const QuantizedSegment &s) { return s.isTrellis(); }))
      throw std::invalid_argument("trellis projections cannot mix ordinary segments");
    if (w.epilogue == LinearEpilogue::ReluSquared)
      throw std::invalid_argument("trellis projections take no relu-squared epilogue");
    const uint32_t rows = w.rows;
    const metal::MetalBuffer x = b.scratch.input, y = b.scratch.partials;
    const auto run = [&](const Projection &projection, const metal::MetalBuffer &destination, uint32_t epilogueFlags,
                         const metal::MetalBuffer &epilogueInput) {
      for (const QuantizedSegment &s : projection.blocks().segments) {
        if (!s.isTrellis()) throw std::invalid_argument("trellis projections cannot mix ordinary segments");
        const TrellisWeight &t = *s.trellisData;
        const uint32_t flags = (t.hasPin ? 1u : 0u) | (t.hasPout ? 2u : 0u) | (t.hasScatter ? 4u : 0u) | epilogueFlags;
        const TrellisParams params{s.inputSize, s.outputSize, rows, projection.outputSize, s.columnOffset,
                                   t.inputBlock, t.outputBlock, flags};
        graph.add("trellis_input", {b.input, t.pre, t.hasPin ? t.pin : t.pre, x}, params,
                  {(s.inputSize + 255) / 256, rows, 1}, {256, 1, 1});
        if (t.inputBlock > 1)
          graph.add("trellis_fwht", {x}, TrellisTransformParams{s.inputSize, t.inputBlock,
                                                                1.0f / std::sqrt(float(t.inputBlock)), 0},
                    {s.inputSize / t.inputBlock, rows, 1}, {256, 1, 1});
        if (rows > 8 || s.outputSize < 256) {
          const bool wide = rows > 16;
          graph.add("trellis_product_mm16x32_" + std::to_string(t.bits) + (wide ? "_32" : "_16"), {t.codes, t.scales, x, y}, params,
                    {(s.outputSize + 31) / 32, wide ? (rows + 31) / 32 : (rows + 15) / 16, 1}, {128, 1, 1});
        } else if (rows > 4) {
          graph.add("trellis_zero", {y}, params, {(rows * s.outputSize + 255) / 256, 1, 1}, {256, 1, 1});
          const std::string kernel = t.bits == 3 && policy_.family == 10 ? "trellis_product_mm8_anchors_3" :
              "trellis_product_mm8_" + std::to_string(t.bits);
          graph.add(kernel, {t.codes, t.scales, x, y}, params,
                    {(s.outputSize + 31) / 32, (rows + 7) / 8, 4}, {128, 1, 1});
        } else if (s.outputSize >= 256) {
          const uint32_t columns = rows == 1 ? 1 : rows == 2 ? 2 : 4;
          graph.add("trellis_product_mv_" + std::to_string(t.bits) + "_" + std::to_string(columns),
                    {t.codes, t.scales, x, y}, params, {s.outputSize / 16, 1, 1}, {32, 4, 1});
        } else {
          const uint32_t columns = rows == 1 ? 1 : 4;
          graph.add("trellis_product_" + std::to_string(t.bits) + "_" + std::to_string(columns),
                    {t.codes, t.scales, x, y}, params,
                    {s.outputSize / 4, (rows + columns - 1) / columns, 1}, {128, 1, 1});
        }
        if (t.outputBlock > 1)
          graph.add("trellis_fwht", {y}, TrellisTransformParams{s.outputSize, t.outputBlock,
                                                                1.0f / std::sqrt(float(t.outputBlock)), 0},
                    {s.outputSize / t.outputBlock, rows, 1}, {256, 1, 1});
        graph.add(plan.destination() == FloatOutput::Float32 ? "trellis_output_f32" : "trellis_output_bf16",
                  {y, t.post, t.hasPout ? t.pout : t.post, t.hasScatter ? t.scatter : t.post, destination,
                   epilogueInput},
                  params, {(s.outputSize + 255) / 256, rows, 1}, {256, 1, 1});
      }
    };
    if (w.epilogue == LinearEpilogue::GateUp) {
      if (!gate) throw std::invalid_argument("trellis gate/up requires a gate projection");
      run(*gate, b.gateScratch, 0, b.gateScratch);
      run(p, b.output, 16, b.gateScratch);
    } else if (w.epilogue == LinearEpilogue::UpWithGate) {
      run(p, b.output, 16, b.gateScratch);
    } else if (w.epilogue == LinearEpilogue::Residual) {
      run(p, b.output, 8, b.residual);
    } else {
      run(p, b.output, 0, b.output);
    }
    return;
  }
  // The fused kernels have no fp32 instance.
  if (plan.destination() == FloatOutput::Float32 && segments.size() > 1)
    throw std::invalid_argument("an fp32 destination takes a single-tensor block projection");
  if (p.rotation) {
    // Weights stored for rotated inputs (InputRotation): the quantized
    // segments, and a gate/up pair's gate too, read H (D x) from the scratch,
    // rotated once. Rows past the workload's are padding the tiles discard.
    if (gate && !gate->rotation.signs.sameView(p.rotation.signs))
      throw std::invalid_argument("a rotated gate/up pair takes one rotation");
    if (k % GGUF_ROTATION_BLOCK)
      throw std::invalid_argument("a rotated projection takes whole rotation blocks");
    requireBytes(p.rotation.signs, k, "rotation sign");
    // A rotated projection leaves the rotated rows in the scratch (its add
    // returns LinearInput::Rotated): a second projection of the same input
    // and signs — the up pass of a prefill gate/up pair — skips the pass.
    const bool preRotated = b.prepared.layout == LinearInput::Rotated &&
                            b.prepared.source.sameView(b.input) &&
                            b.prepared.signs.sameView(p.rotation.signs);
    if (!preRotated)
      graph.add(kGgufRotate, {b.input, p.rotation.signs, b.scratch.rotated}, GgufRotationParams{k},
                {k / GGUF_ROTATION_BLOCK, w.rows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
    LinearBuffers rotated = b;
    rotated.input = b.scratch.rotated;
    rotated.prepared = {};
    Projection plain = p;
    plain.rotation = {};
    addGguf(graph, rotated, plain, plan, gate, ggufInt8Input);
    return;
  }
  switch (plan.configuration().tile) {
  case LinearTile::GgufRegister: addGgufRegister(graph, b, p, plan, gate); break;
  case LinearTile::GgufStaged: addGgufStaged(graph, b, p, plan, gate); break;
  case LinearTile::GgufPrefill: addGgufPrefill(graph, b, p, plan, ggufInt8Input); break;
  // A block plan runs only the GGUF tiles (LinearPlan's constructor).
  case LinearTile::N128:
  case LinearTile::N256:
  case LinearTile::Paired128:
  case LinearTile::Split128:
  case LinearTile::Paired256:
  case LinearTile::Simdgroup: break;
  }
}

// The staged decode tiles, for decode and prefill chunks of up to 32 rows
// (64 on Apple10): every row of the plan's storage in each threadgroup's
// tile, grid (64-column tiles, K splits). Decode runs one dispatch per
// projection (addDecodeTensor, fusedSegments); its two gate/up passes were
// within -4..+2% of the fused gate/up kernel they replaced on the 27B
// gate/up at 10-40 cores. Prefill chunks run one dispatch per segment, but
// a fused projection's chunk of 33 to 64 rows runs one.
void Linear::addGgufStaged(metal::CommandGraph &graph, const LinearBuffers &b,
                             const Projection &p, const LinearPlan &plan,
                             const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  const auto [n, k] = w.matrix;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  const uint32_t rows = plan.storageRows(), splits = config.splits;
  // Decode steps wider than the 64-row tile run row chunks folded into the
  // grid's K partitions.
  const uint32_t chunks = w.phase == LinearPhase::Decode ? stagedRowChunks(rows) : 1;
  const uint32_t tileRows = chunks > 1 ? 64 : rows;
  const uint32_t gridY = splits * chunks;
  const uint32_t threads = GGUF_STAGED_THREADS;
  // One partition never touches the partials and counters: the output stands in.
  const metal::MetalBuffer partials = splits > 1 ? b.scratch.partials : b.output;
  const metal::MetalBuffer counters = splits > 1 ? b.scratch.counters : b.output;
  // Any MXFP4 segment lets the plan pack activations (packsDecode, or the
  // env-gated packsPrefill): the pre-packed multiplane tiles then take the
  // single-tensor decode of every MXFP4 segment (0.11-0.14 ms vs the staged
  // multiplane's 0.19-0.40 and staged's 0.28-0.35 at 5120 x 8192, any tile
  // height). Fused segments keep mxfp4m: their kernel binds the raw bf16
  // input and stages inside. The mxfp4p kernels instantiate the decode
  // heights alone: a 64-row chunk's MXFP4 segments run the staged mxfp4n
  // tile instead, whose 64-row instance the family has.
  const bool packs =
      plan.packsActivations() && policy_.nativeFormats() && rows <= 32 &&
      std::any_of(segments.begin(), segments.end(),
                  [](const QuantizedSegment &s) { return s.formatId == GGUF_FMT_MXFP4; });
  // Decode tiles take the multiplane path; prefill chunks' other segments
  // keep the staged decode, and the test compares their outputs against the
  // 128-row prefill tile's.
  const auto format = [&](const QuantizedSegment &s) {
    // The multiplane and packed-operand decode tiles instantiate no relu²
    // epilogue; the staged tile of the format runs it.
    if (w.epilogue == LinearEpilogue::ReluSquared) return kernelFormat(policy_, s);
    if (w.phase == LinearPhase::Decode) {
      if (packs && s.formatId == GGUF_FMT_MXFP4) return "mxfp4p";
      return decodeFormat(policy_, s, rows);
    }
    // RICHENGINE_SCORE_TENSOR_PREFILL: a prefill chunk of decode-tile size
    // takes the packed-operand tile (gguf_decode_packed: the codes enter
    // matmul2d directly, the group's coefficient folds in the epilogue)
    // where its format has one — the tensor-unit path the staged tile
    // emulates through its dequantized stage.
    if (tuning().scoreTensorPrefill && policy_.nativeFormats())
      if (const char *packed = packedFormat(s.formatId)) return packed;
    return kernelFormat(policy_, s);
  };
  const bool needsOqi4Sums = std::any_of(segments.begin(), segments.end(),
                                         [](const QuantizedSegment &s) { return s.oqi4b; });
  if (needsOqi4Sums) {
    const uint64_t total = uint64_t{rows} * (k / 64);
    requireBytes(b.scratch.input, total * sizeof(float), "oqi4 activation sums");
    graph.add(std::string("gguf_oqi4_sums"), {b.input, b.scratch.input},
              GgufOqi4SumParams{k, w.rows, rows},
              {static_cast<uint32_t>((total + 127) / 128), 1, 1}, {128, 1, 1});
  }
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    if (s.i4b || s.oqi4b) {
      const metal::BufferList bindings = s.oqi4b
          ? metal::BufferList{b.input, s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux, b.scratch.input}
          : metal::BufferList{b.input, s.plane0, s.plane1Slot(), s.meta, output, partials, counters, aux};
      const uint32_t directColumns = s.oqi4b && !std::getenv("MTL_SHADER_VALIDATION") && s.outputSize % 128 == 0 ? 128 : GGUF_TILE_COLUMNS;
      const char *directFormat = s.oqi4b ? (directColumns == 128 ? "oqi4n128" : "oqi4") : "q40i4";
      graph.add(decodeKernelInstance(directFormat, tileRows, epilogue, plan.destination()),
                bindings,
                GgufI4bDecodeParams{k, splits, n, s.columnOffset, config.spread,
                                  static_cast<uint32_t>(s.plane0.sizeBytes() * 2 / k), rows},
                {s.outputSize / directColumns, gridY, 1}, {128, 1, 1});
      return;
    }
    const bool packed = std::strcmp(format(s), "mxfp4p") == 0;
    graph.add(decodeKernelInstance(format(s), tileRows, epilogue, plan.destination()),
              {packed ? b.scratch.input : b.input, s.plane0,
               packed ? b.scratch.sums : s.plane1Slot(), s.meta, output, partials, counters, aux},
              GgufDecodeParams{k, splits, n, s.columnOffset, config.spread}, {s.outputSize / GGUF_TILE_COLUMNS, gridY, 1},
              {threads, 1, 1});
  };
  // A fused projection's segments in one dispatch (gguf_decode_fused_m*),
  // in tile order: segments with the most bytes per tile first, so their
  // threadgroups do not form the tail.
  const auto fused = [&] {
    std::vector<const QuantizedSegment *> order;
    for (const QuantizedSegment &s : segments) order.push_back(&s);
    const auto bitsPerWeight = [](const QuantizedSegment &s) {
      const QuantFormat &f = s.format();
      return (f.plane0_bytes + f.plane1_bytes) * 8.0 / 32.0 + f.meta_bytes * 8.0 / (32.0 * f.meta_groups);
    };
    std::stable_sort(order.begin(), order.end(), [&](const QuantizedSegment *a, const QuantizedSegment *c) {
      return bitsPerWeight(*a) > bitsPerWeight(*c);
    });
    metal::BufferList bindings{b.input};
    const GgufDecodeFusedParams params = fusedSegments(plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, partials, counters});
    graph.add(std::string(kGgufDecodeFusedM) + std::to_string(tileRows) + policy_.nativeFormatSuffix(), std::move(bindings),
              params, {segmentColumns(p) / GGUF_TILE_COLUMNS, gridY, 1}, {threads, 1, 1});
  };
  if (w.phase == LinearPhase::Prefill) {
    // A fused projection's chunk of 33 to 64 rows runs its segments in one
    // dispatch: a dispatch costs about 0.045 ms however narrow, and one per
    // segment of a 35B GDN layer's qkv|z|ab made its resumes 3-5% slower
    // than the prefill tile's one per format.
    if (segments.size() > 1 && w.rows > 32 && w.epilogue == LinearEpilogue::None) {
      fused();
      return;
    }
    // A chunk's MXFP4 segments run the pre-packed multiplane decode tiles
    // (gguf_decode_mxfp4p_*, shared/gguf_mxfp4p.metal): gguf_pack_half packs
    // the chunk's rows once into the scratch fp16 plane and exponent bytes,
    // which every MXFP4 segment's dispatch then reads. Equal to the prefill
    // tile's outputs because both compute the same packed path.
    const char epilogue = epilogueSuffix(w.epilogue);
    const metal::MetalBuffer &aux = epilogueInput(b, w.epilogue);
    // A producer that emitted the packed operand already (plan.input() ==
    // LinearInput::Packed: the norm, the GDN and attention-gate variants)
    // leaves the planes in the same scratch slots, so no dispatch is needed.
    const bool prePacked =
        b.prepared.layout == LinearInput::Packed && b.prepared.source.sameView(b.input);
    if (packs && !prePacked)
      graph.add(kGgufPackHalf,
                {b.input, b.scratch.input, b.scratch.sums,
                 b.input, b.input, b.input, b.input, b.input},
                GgufDecodeParams{k, 1, n, 0, 0}, {uint64_t{rows} * k / 32, 1, 1}, {32, 1, 1});
    for (const QuantizedSegment &s : segments) {
      if (packs && s.formatId == GGUF_FMT_MXFP4) {
        graph.add(decodeKernelName("mxfp4p", rows, epilogue),
                  {b.scratch.input, s.plane0, b.scratch.sums, s.meta, b.output, partials, counters, aux},
                  GgufDecodeParams{k, splits, n, s.columnOffset, config.spread},
                  {s.outputSize / GGUF_TILE_COLUMNS, splits, 1}, {GGUF_STAGED_THREADS, 1, 1});
      } else {
        tensor(s, epilogue, b.output, aux);
      }
    }
    return;
  }
  // Gate and up in one pass (LinearConfig::oneGateUpPass): one simdgroup
  // stages both tensors' same 32 columns per step (gguf_decode_*_gate_up).
  if (config.oneGateUpPass) {
    const std::vector<QuantizedSegment> &gates = gate->blocks().segments;
    if (segments.size() != 1 || gates.size() != 1 ||
        gates.front().formatId != segments.front().formatId)
      throw std::invalid_argument("a one-pass block gate/up takes single tensors of one format");
    const QuantizedSegment &g = gates.front(), &u = segments.front();
    graph.add(std::string("gguf_decode_") + u.name() + "_m" + std::to_string(rows) + "_gate_up",
              {b.input, g.plane0, g.plane1Slot(), g.meta, u.plane0, u.plane1Slot(), u.meta, b.output,
               partials, counters},
              GgufDecodeParams{k, splits, n, u.columnOffset, config.spread},
              {u.outputSize / GGUF_STAGED_COLUMNS, splits, 1}, {GGUF_GATE_UP_THREADS, 1, 1});
    return;
  }
  if (segments.size() == 1) {
    // One pack covers every MXFP4 tensor of the projection (and its gate:
    // both read the same packed input — see the prefill branch). A producer
    // that emitted the packed operand already (plan.input() ==
    // LinearInput::Packed: the norm, GDN and attention-gate variants) leaves
    // the planes in the same scratch slots, so no dispatch is needed.
    const bool prePacked =
        b.prepared.layout == LinearInput::Packed && b.prepared.source.sameView(b.input);
    if (packs && !prePacked)
      graph.add(kGgufPackHalf,
                {b.input, b.scratch.input, b.scratch.sums,
                 b.input, b.input, b.input, b.input, b.input},
                GgufDecodeParams{k, 1, n, 0, 0}, {uint64_t{rows} * k / 32, 1, 1}, {32, 1, 1});
    addDecodeTensor(b, w.epilogue, segments.front(), gate, tensor);
    return;
  }
  // Direct int4 planes have no fused-dispatch representation. Run every
  // segment of a mixed projection through its own tensor dispatch instead;
  // the staged and direct kernels both write their column offsets, so this
  // remains exact at the cost of the fused dispatch's launch savings.
  if (std::any_of(segments.begin(), segments.end(), [](const QuantizedSegment &s) { return s.i4b || s.oqi4b; })) {
    for (const QuantizedSegment &s : segments) addDecodeTensor(b, w.epilogue, s, gate, tensor);
    return;
  }
  fused();
}

// The fused greedy head: the single-segment decode's dispatch (input, the
// projection's weight planes, partials and counters for its K splits) with
// the argmax kernel writing its per-(row, 64-column tile) partials. A rotated
// head's input takes H (D x) first, once per step: gguf_rotate into the
// scratch's rotated rows, whose layout is the input's, so the argmax kernel
// reads them unchanged.
bool Linear::addGgufHeadArgmax(metal::CommandGraph &graph, metal::MetalBuffer input, const Projection &p,
                               uint32_t lanes, metal::MetalBuffer argmaxValues, metal::MetalBuffer argmaxIndices,
                               const HeadArgmaxParams &headParams, LinearScratch scratch,
                               uint32_t verifyRows) const {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (segments.size() != 1 || segments.front().isFloat() || segments.front().isTrellis() ||
      segments.front().i4b)
    return false;
  const QuantizedSegment &s = segments.front();
  if (p.outputSize % GGUF_TILE_COLUMNS || p.inputSize % GGUF_TABLE16_SPAN_INPUTS) return false;
  const LinearPlan plan = decodePlan(p, lanes, LinearEpilogue::None, nullptr, verifyRows);
  const LinearConfig config = plan.configuration();
  const uint32_t rows = plan.storageRows();
  // The amax kernels instantiate the staged tile's 8, 16 and 32 rows only: a
  // plan on the register tile keeps its unpadded rows (a 24-row batch would
  // name gguf_decode_*_m24_amax).
  if (stagedTileRows(rows) != rows) return false;
  if (p.rotation) {
    const uint32_t k = p.inputSize, inputRows = plan.workload().rows;
    if (k % GGUF_ROTATION_BLOCK || p.rotation.signs.sizeBytes() < k ||
        scratch.rotated.sizeBytes() < uint64_t{k} * inputRows * 2)
      throw std::invalid_argument("a rotated head takes whole rotation blocks, their signs and rotated rows");
    graph.add(kGgufRotate, {input, p.rotation.signs, scratch.rotated}, GgufRotationParams{k},
              {k / GGUF_ROTATION_BLOCK, inputRows, 1}, {GGUF_ROTATION_THREADS, 1, 1});
    input = scratch.rotated;
  }
  const metal::MetalBuffer partials = config.splits > 1 ? scratch.partials : argmaxValues;
  const metal::MetalBuffer counters = config.splits > 1 ? scratch.counters : argmaxValues;
  if (s.oqi4b) {
    const uint32_t k = p.inputSize;
    // Narrow single-lane heads run the M16 tile: M8 is a poor direct-MPP
    // shape, while the fused kernel discards the padding rows. Only the
    // fused head may do this; ordinary logits projections keep their exact
    // row storage because their output buffer has no padding contract.
    const uint32_t tileRows =
        rows == RICHENGINE_TARGET_VERIFY_ROWS && rows <= 8 ? 16 : rows;
    const uint64_t total = uint64_t{tileRows} * (k / 64);
    requireBytes(scratch.input, total * sizeof(float), "oqi4 head activation sums");
    graph.add(std::string("gguf_oqi4_sums"), {input, scratch.input},
              GgufOqi4SumParams{k, plan.workload().rows, tileRows},
              {static_cast<uint32_t>((total + 127) / 128), 1, 1}, {128, 1, 1});
    // Keep the fused head unsplit: its optional M16 padding is larger than
    // the row storage covered by the ordinary plan's split-partial scratch,
    // and the vocabulary grid already exposes abundant threadgroup parallelism.
    graph.add("gguf_decode_oqi4_m" + std::to_string(tileRows) + "_amax",
              {input, s.plane0, s.plane1Slot(), s.meta, argmaxValues, argmaxIndices, partials, counters,
               scratch.input},
              GgufOqi4HeadParams{{{k, 1, p.outputSize, s.columnOffset, 0}, headParams},
                                 static_cast<uint32_t>(s.plane0.sizeBytes() * 2 / k), tileRows},
              {s.outputSize / GGUF_TILE_COLUMNS, 1, 1}, {128, 1, 1});
    return true;
  }
  graph.add(std::string(kGgufDecode) + kernelFormat(policy_, s) + "_m" + std::to_string(rows) + "_amax",
            {input, s.plane0, s.plane1Slot(), s.meta, argmaxValues, argmaxIndices, partials, counters},
            GgufHeadArgmaxParams{{p.inputSize, config.splits, p.outputSize, s.columnOffset, 0}, headParams},
            {s.outputSize / GGUF_TILE_COLUMNS, config.splits, 1}, {GGUF_STAGED_THREADS, 1, 1});
  return true;
}

// The score-gather head: the single-segment decode's dispatch once per
// contiguous run of the wanted quant tiles, the weight planes' views
// shifted by whole QUANT_TILE_ROWS columns and out_offset moved to match.
// The kernels' tile bases (group.x * GGUF_TILE_COLUMNS) then read the run's
// weights and write its absolute output columns; the columns no run covers
// are never computed.
bool Linear::addGgufHeadColumns(metal::CommandGraph &graph,
                                const metal::MetalBackend &backend,
                                const LinearBuffers &b, const Projection &p,
                                const LinearPlan &plan,
                                std::span<const uint32_t> quantTiles) const {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  const LinearTile tile = config.tile;
  if (w.phase != LinearPhase::Decode || w.epilogue != LinearEpilogue::None ||
      (tile != LinearTile::GgufStaged && tile != LinearTile::GgufRegister) ||
      quantTiles.empty())
    return false;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (segments.size() != 1)
    return false;
  const QuantizedSegment &s = segments.front();
  const uint32_t k = w.matrix.inputSize, rows = plan.storageRows(),
                 splits = config.splits;
  // A partial tail tile's run would read rows the plane does not hold; the
  // MXFP4 and packed-operand tiles read their planes in another layout this
  // path does not shift.
  if (s.isFloat() || s.isTrellis() || s.i4b || s.oqi4b || s.formatId == GGUF_FMT_MXFP4 ||
      decodeFormat(policy_, s, rows) != kernelFormat(policy_, s) ||
      s.outputSize % QUANT_TILE_ROWS)
    return false;
  const uint32_t bound = s.outputSize / QUANT_TILE_ROWS;
  if (quantTiles.back() >= bound)
    return false;
  // One dispatch per contiguous run; past this bound the run overhead loses
  // to the head's single sweep.
  uint32_t runs = 1;
  for (size_t i = 1; i < quantTiles.size(); ++i)
    runs += quantTiles[i] != quantTiles[i - 1] + 1;
  if (runs > 32)
    return false;
  const QuantFormat &f = s.format();
  // Bytes one quant tile of output rows occupies of each plane: a tile is
  // tile-major — [tile][input group][QUANT_TILE_ROWS rows] — so a view
  // shifted by whole tiles re-bases the segment's weights at it.
  const uint64_t groups = k / 32;
  const uint64_t tileP0 = groups * QUANT_TILE_ROWS * f.plane0_bytes;
  const uint64_t tileP1 = groups * QUANT_TILE_ROWS * f.plane1_bytes;
  const uint64_t tileMeta =
      groups / f.meta_groups * QUANT_TILE_ROWS * f.meta_bytes;
  // The register tile's activations arrive as its Table16: emit the prepare
  // exactly as addGgufRegister does unless the producer left it.
  if (tile == LinearTile::GgufRegister &&
      (b.prepared.layout != LinearInput::Table16 ||
       !b.prepared.source.sameView(b.input))) {
    const uint32_t lanes = w.rows / 8;
    graph.add(kDecodeLinearGgufPrepare,
              {b.input, b.scratch.input, b.scratch.sums}, k,
              {k / 32, lanes, 1}, {128, 1, 1});
  }
  const metal::MetalBuffer partials =
      splits > 1 || tile == LinearTile::GgufRegister ? b.scratch.partials
                                                   : b.output;
  const metal::MetalBuffer counters =
      splits > 1 || tile == LinearTile::GgufRegister ? b.scratch.counters
                                                   : b.output;
  // A decode plan wider than the 64-row tile runs row chunks folded into
  // the grid's K partitions, as addGgufStaged does.
  const uint32_t chunks = tile == LinearTile::GgufStaged ? stagedRowChunks(rows) : 1;
  const uint32_t tileRows = chunks > 1 ? 64 : rows;
  const std::string_view kernel =
      tile == LinearTile::GgufRegister
          ? decodeSgKernelInstance(kernelFormat(policy_, s), w.rows / 8, 'a',
                                   plan.destination())
          : decodeKernelInstance(decodeFormat(policy_, s, rows), tileRows,
                                 'a', plan.destination());
  const metal::DispatchSize threads =
      tile == LinearTile::GgufRegister
          ? metal::DispatchSize{GGUF_REGISTER_THREADS, 1, 1}
          : metal::DispatchSize{GGUF_STAGED_THREADS, 1, 1};
  for (size_t i = 0; i < quantTiles.size();) {
    const uint32_t t0 = quantTiles[i];
    uint32_t t1 = t0;
    while (++i < quantTiles.size() && quantTiles[i] == t1 + 1)
      ++t1;
    const uint32_t tiles = t1 - t0 + 1;
    const metal::MetalBuffer w0 =
        backend.view(s.plane0, t0 * tileP0, tiles * tileP0);
    const metal::MetalBuffer meta =
        backend.view(s.meta, t0 * tileMeta, tiles * tileMeta);
    // A format without a second plane binds meta in its slot, which the
    // kernel never reads as plane1. NVFP4's uniform scale is not tiled.
    const metal::MetalBuffer w1 =
        s.plane1 ? (f.plane1_bytes ? backend.view(s.plane1, t0 * tileP1, tiles * tileP1) : s.plane1) : meta;
    const GgufDecodeParams params{k, splits, w.matrix.outputSize,
                                  s.columnOffset + t0 * QUANT_TILE_ROWS, 0};
    const metal::DispatchSize grid{
        tiles * (QUANT_TILE_ROWS / GGUF_TILE_COLUMNS), splits * chunks, 1};
    if (tile == LinearTile::GgufRegister) {
      graph.add(kernel,
                {b.scratch.input, b.scratch.sums, w0, w1, meta, b.output,
                 partials, counters, b.output},
                params, grid, threads);
    } else {
      graph.add(kernel, {b.input, w0, w1, meta, b.output, partials, counters,
                         b.output},
                params, grid, threads);
    }
  }
  return true;
}

// The score gather's single dispatch: gguf_decode_score_* of
// shared/gguf_score.metal reads the wanted columns straight out of the
// planes' tile addressing, so no view arithmetic applies. The fused
// variant's `input` is the raw hidden batch and `normed` the buffer its
// in-kernel RMS norm writes `lanes` compact rows to; the unfused one's
// `input` already holds the normed rows at `laneRows` stride.
bool Linear::addGgufHeadGather(
    metal::CommandGraph &graph, metal::MetalBuffer input,
    metal::MetalBuffer normed, metal::MetalBuffer normWeights,
    bool normFloat32, float normEps, metal::MetalBuffer output,
    metal::MetalBuffer columns, uint32_t columnCount,
    const Projection &p, uint32_t lanes, uint32_t laneRows, bool fused) const {
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (segments.size() != 1 || !lanes || lanes > 8 || !laneRows || !columnCount)
    return false;
  const QuantizedSegment &s = segments.front();
  const uint32_t k = p.inputSize;
  // The gather addresses rows of the planes directly, so the tile-shape
  // restrictions of addGgufHeadColumns do not apply; a native-layout
  // segment (MXFP4, whose packed rows the meta unit does not span as one
  // coefficient) keeps its own kernels.
  if (s.isFloat() || s.isTrellis() || s.i4b || s.oqi4b || s.formatId == GGUF_FMT_MXFP4 || !s.meta || k % 32)
    return false;
  requireBytes(input, uint64_t{lanes} * laneRows * k * 2, "score input");
  requireBytes(output, uint64_t{lanes} * laneRows * p.outputSize * sizeof(float),
               "score logits");
  requireBytes(columns, uint64_t{columnCount} * sizeof(uint32_t), "score columns");
  if (fused) {
    requireBytes(normed, uint64_t{lanes} * k * 2, "score normed");
    requireBytes(normWeights, uint64_t{k} * (normFloat32 ? 4 : 2), "norm weights");
  }
  std::string kernel = "gguf_decode_score_";
  kernel += s.name();
  kernel += "_m8";
  if (fused) kernel += normFloat32 ? "_fused_f32" : "_fused";
  // The unfused variant binds its input in the two slots it never reads,
  // as a format without a second plane binds meta.
  const metal::MetalBuffer stage = fused ? normed : input;
  const metal::MetalBuffer weights = fused ? normWeights : input;
  graph.add(std::move(kernel),
            {input, stage, weights, s.plane0, s.plane1Slot(), s.meta, output,
             columns},
            GgufScoreParams{k, p.outputSize, laneRows, lanes, columnCount,
                            normEps},
            {(columnCount + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS, 1, 1},
            {256, 1, 1});
  return true;
}

// The prefill tile, which runs prefill chunks of more than 32 rows (on
// Apple10, more than kMaximumStagedPrefillRows): one dispatch per segment
// over 128-row tiles; rows past the chunk's stay inside the budget-sized
// prefill buffers, and the simdgroups of a tile that only hold them skip
// their matmuls.
void Linear::addGgufPrefill(metal::CommandGraph &graph, const LinearBuffers &b,
                            const Projection &p, const LinearPlan &plan,
                            bool *ggufInt8Input) const {
  const LinearWorkload w = plan.workload();
  const auto [n, k] = w.matrix;
  const char epilogue = epilogueSuffix(w.epilogue);
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  // MXFP4 segments run the pre-packed multiplane prefill tile
  // (gguf_prefill_mxfp4p_*, shared/gguf_mxfp4p.metal): one gguf_pack_half
  // dispatch packs the chunk's rows, rounded up to a simdgroup's
  // GGUF_PREFILL_SIMDGROUP_ROWS so a partial simdgroup's padding rows are
  // packed too, into the scratch fp16 plane and exponent bytes.
  const bool packs =
      plan.packsActivations() && policy_.nativeFormats() &&
      std::any_of(segments.begin(), segments.end(),
                  [](const QuantizedSegment &s) { return s.formatId == GGUF_FMT_MXFP4; });
  if (packs) {
    const uint32_t rows =
        (w.rows + GGUF_PREFILL_SIMDGROUP_ROWS - 1) / GGUF_PREFILL_SIMDGROUP_ROWS *
        GGUF_PREFILL_SIMDGROUP_ROWS;
    graph.add(kGgufPackHalf,
              {b.input, b.scratch.input, b.scratch.sums,
               b.input, b.input, b.input, b.input, b.input},
              GgufDecodeParams{k, 1, n, 0, 0}, {uint64_t{rows} * k / 32, 1, 1}, {32, 1, 1});
  }
  // RICHENGINE_PREFILL_FAST_INT8: the chunk's rows quantize once into the
  // int8 operand buffers, then each AF segment runs its int8 tile while the
  // rest keep the bf16 one (kernels/prefill/gguf_prefill_int8.metal). The
  // buffers are the affine int8 path's, empty when the flag is off. A gate's
  // quantization is exactly the up pass's too: the up pass reuses it through
  // the prepared-input cookie instead of emitting a second identical pass.
  const bool int8 =
      ggufInt8Prefill(w.epilogue) && k % GGUF_PREFILL_INT8_GROUP == 0 &&
      std::any_of(segments.begin(), segments.end(),
                  [](const QuantizedSegment &s) { return gguf_prefill_int8_format(s.formatId); });
  const uint32_t i8Storage = plan.storageRows();
  if (int8) {
    *ggufInt8Input = true;
    requireBytes(b.scratch.i8codes, uint64_t{w.rows} * k, "i8 codes");
    requireBytes(b.scratch.i8params, uint64_t{k / GGUF_PREFILL_INT8_GROUP} * i8Storage * 8,
                 "i8 scales");
    const bool preQuantized = w.epilogue == LinearEpilogue::UpWithGate &&
                              b.prepared.layout == LinearInput::GgufInt8 &&
                              b.prepared.source.sameView(b.input);
    if (!preQuantized) {
      const uint32_t groups = k / GGUF_PREFILL_INT8_GROUP;
      graph.add(std::string("gguf_prefill_int8_quantize"),
                {b.input, b.scratch.i8codes, b.scratch.i8params},
                GgufPrefillInt8QuantizeParams{k, w.rows, i8Storage},
                {(groups + GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS - 1) /
                     GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS,
                 w.rows, 1},
                {GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS * 32, 1, 1});
    }
  }
  const bool needsOqi4Sums = std::any_of(segments.begin(), segments.end(),
                                         [](const QuantizedSegment &s) { return s.oqi4b; });
  if (needsOqi4Sums) {
    const uint64_t total = uint64_t{plan.storageRows()} * (k / 64);
    requireBytes(b.scratch.input, total * sizeof(float), "oqi4 activation sums");
    graph.add(std::string("gguf_oqi4_sums"), {b.input, b.scratch.input},
              GgufOqi4SumParams{k, w.rows, plan.storageRows()},
              {static_cast<uint32_t>((total + 127) / 128), 1, 1}, {128, 1, 1});
  }
  for (const QuantizedSegment &s : segments) {
    if (s.i4b || s.oqi4b) {
      const metal::MetalBuffer auxiliary = w.epilogue != LinearEpilogue::None ? epilogueInput(b, w.epilogue) : b.output;
      const metal::BufferList bindings = s.oqi4b
          ? metal::BufferList{b.input, s.plane0, s.plane1Slot(), s.meta, b.output, auxiliary, b.scratch.input}
          : metal::BufferList{b.input, s.plane0, s.plane1Slot(), s.meta, b.output, auxiliary};
      const GgufI4bPrefillParams params{k, w.rows, plan.storageRows(), n, s.columnOffset,
                                                static_cast<uint32_t>(s.plane0.sizeBytes() * 2 / k), plan.storageRows()};
      const uint32_t directColumns = s.oqi4b && !std::getenv("MTL_SHADER_VALIDATION") && s.outputSize % 128 == 0 ? 128 : GGUF_TILE_COLUMNS;
      const char *directFormat = s.oqi4b ? (directColumns == 128 ? "oqi4n128_" : "oqi4_") : "q40i4_";
      graph.add(std::string("gguf_prefill_") + directFormat + epilogue, std::move(bindings), params,
                {(plan.storageRows() + 15) / 16, s.outputSize / directColumns, 1}, {128, 1, 1});
      continue;
    }
    if (int8 && gguf_prefill_int8_format(s.formatId)) {
      const uint32_t columnTiles = s.outputSize / GGUF_TILE_COLUMNS;
      const GgufPrefillInt8Params params{k, w.rows, i8Storage, n, s.columnOffset,
                                         p.planeInputs() ? p.planeInputs() : k, columnTiles};
      const metal::BufferList bindings{b.scratch.i8codes, b.scratch.i8params, s.plane0, s.meta, b.output,
                                       epilogueInput(b, w.epilogue)};
      const uint32_t rowTiles = (w.rows + GGUF_PREFILL_INT8_ROWS - 1) / GGUF_PREFILL_INT8_ROWS;
      const uint32_t tiles = columnTiles * rowTiles;
      graph.add(std::string("gguf_prefill_int8_") + s.name() + "_" + epilogue, bindings, params,
                {GGUF_PREFILL_INT8_WALK,
                 (tiles + GGUF_PREFILL_INT8_WALK - 1) / GGUF_PREFILL_INT8_WALK, 1},
                {GGUF_PREFILL_INT8_THREADS, 1, 1});
      continue;
    }
    metal::BufferList bindings;
    if (packs && s.formatId == GGUF_FMT_MXFP4) {
      bindings = {b.scratch.input, s.plane0, b.scratch.sums, s.meta, b.output};
      // The mxfp4p prefill kernels always take the aux slot: the plain
      // epilogue binds the output there, its params staying at index 6.
      bindings.push_back(w.epilogue != LinearEpilogue::None ? epilogueInput(b, w.epilogue) : b.output);
      graph.add(prefillKernel("mxfp4p", epilogue), std::move(bindings),
                GgufPrefillParams{k, w.rows, n, s.columnOffset},
                {plan.storageRows() / GGUF_PREFILL_ROWS, s.outputSize / GGUF_TILE_COLUMNS, 1},
                {GGUF_PREFILL_THREADS, 1, 1});
      continue;
    }
    bindings = {b.input, s.plane0, s.plane1Slot(), s.meta, b.output};
    if (w.epilogue != LinearEpilogue::None) bindings.push_back(epilogueInput(b, w.epilogue));
    const GgufPrefillParams params{k, w.rows, n, s.columnOffset};
    const metal::DispatchSize groups{plan.storageRows() / GGUF_PREFILL_ROWS, s.outputSize / GGUF_TILE_COLUMNS, 1};
    if (p.planeInputs())
      graph.add(leadingInputsInstance(prefillKernel(kernelFormat(policy_, s), epilogue)),
                std::move(bindings), GgufPrefillLeadingParams{params, p.planeInputs()}, groups,
                {GGUF_PREFILL_THREADS, 1, 1});
    else
      graph.add(prefillKernel(kernelFormat(policy_, s), epilogue), std::move(bindings), params, groups,
                {GGUF_PREFILL_THREADS, 1, 1});
  }
}

// All lanes in each threadgroup, decode only: single tensors and gate/up
// through addDecodeTensor, fused projections through fusedSegments.
void Linear::addGgufRegister(metal::CommandGraph &graph, const LinearBuffers &b,
                             const Projection &p, const LinearPlan &plan,
                             const Projection *gate) const {
  const LinearWorkload w = plan.workload();
  const LinearConfig config = plan.configuration();
  const auto [n, k] = w.matrix;
  const uint32_t lanes = w.rows / 8;
  const std::vector<QuantizedSegment> &segments = p.blocks().segments;
  if (b.prepared.layout != LinearInput::Table16 || !b.prepared.source.sameView(b.input))
    graph.add(kDecodeLinearGgufPrepare, {b.input, b.scratch.input, b.scratch.sums}, k,
              {k / 32, lanes, 1}, {128, 1, 1});
  const metal::DispatchSize grid{segmentColumns(p) / GGUF_TILE_COLUMNS, config.splits, 1};
  const std::string suffix = "_l" + std::to_string(lanes);
  if (segments.size() > 1) {
    std::vector<const QuantizedSegment *> order;
    for (const QuantizedSegment &s : segments) order.push_back(&s);
    metal::BufferList bindings{b.scratch.input, b.scratch.sums};
    const GgufDecodeFusedParams params = fusedSegments(plan, order, bindings);
    bindings.insert(bindings.end(), {b.output, b.scratch.partials, b.scratch.counters});
    graph.add(std::string(kGgufDecodeSgFused) + suffix + policy_.nativeFormatSuffix(), std::move(bindings), params, grid,
              {GGUF_REGISTER_THREADS, 1, 1});
    return;
  }
  const auto tensor = [&](const QuantizedSegment &s, char epilogue, const metal::MetalBuffer &output,
                          const metal::MetalBuffer &aux) {
    graph.add(decodeSgKernelInstance(kernelFormat(policy_, s), lanes,
                                     epilogue, plan.destination()),
              {b.scratch.input, b.scratch.sums, s.plane0, s.plane1Slot(), s.meta, output, b.scratch.partials,
               b.scratch.counters, aux},
              GgufDecodeParams{k, config.splits, n, s.columnOffset, 0}, grid, {GGUF_REGISTER_THREADS, 1, 1});
  };
  addDecodeTensor(b, w.epilogue, segments.front(), gate, tensor);
}

// Float segments of a projection (QuantizedSegment::isFloat): a float projection
// over the step's rows, whatever the rows of the plan's tiles.
void Linear::addGgufFloatSegments(metal::CommandGraph &graph, const LinearBuffers &b,
                                    const Projection &p, const LinearPlan &plan) const {
  const LinearWorkload w = plan.workload();
  if (w.epilogue != LinearEpilogue::None) throw std::invalid_argument("float segments take no epilogue");
  for (const QuantizedSegment &s : p.blocks().segments) {
    if (!s.isFloat()) continue;
    const FloatTile floatTile = s.formatId == QuantizedSegment::kBfloat16Tiled8x8
                                    ? FloatTile::Simdgroup
                                    : ggufFloatTile(w.rows, s.outputSize);
    addGgufFloat(graph, b.input, s, b.output, w.rows, w.matrix.outputSize, s.columnOffset, plan.destination(),
                 floatTile);
  }
}

// The neural accelerator tile needs one (Apple9's matrix operations share the
// FP32 pipe, where three bf16 matmuls cost three fp32 ones) and a grid of its
// 64-row by 32-column tiles of at least three threadgroups per two cores. A
// tile runs K / 32 dependent steps (~50 us at the 35B's K = 2048), while the
// fp32 kernel spreads fewer rows over 8-column tiles with 16 K partitions
// each and finishes first below that: at K = 2048 its time equals the
// accelerator's at 1.4-1.6 tiles per core for both float projections of the
// 35B on the 16- and 20-core M5 Pro (router, N 256: 170 and 210 rows;
// alpha/beta, N 64: 720 and 850 rows). Above it the accelerator is up to
// 2.2x (router) and 2.3x (alpha/beta) faster at 2048 rows, ms per dispatch
// 0.81 -> 0.36 and 0.20 -> 0.083 on 16 cores.
FloatTile Linear::ggufFloatTile(uint32_t rows, uint32_t outputSize) const noexcept {
  const uint64_t tiles = uint64_t{(rows + 63) / 64} * ((outputSize + 31) / 32);
  return !policy_.isApple9() && rows >= 16 && 2 * tiles >= uint64_t{3} * policy_.cores ? FloatTile::NeuralAccelerator
                                                                                     : FloatTile::Simdgroup;
}

bool addGgufFloatPairM8(metal::CommandGraph &graph, metal::MetalBuffer input,
                        const QuantizedSegment &firstWeights, metal::MetalBuffer firstOutput,
                        uint32_t firstStride, uint32_t firstOffset,
                        const QuantizedSegment &secondWeights, metal::MetalBuffer secondOutput,
                        uint32_t secondStride, uint32_t secondOffset,
                        uint32_t rows, FloatOutput type) {
  const uint32_t k = firstWeights.inputSize;
  if (!rows || rows > 8 || !k || k % 8 || firstWeights.inputSize != secondWeights.inputSize ||
      firstWeights.formatId != QuantizedSegment::kBfloat16 ||
      secondWeights.formatId != QuantizedSegment::kBfloat16 ||
      !firstWeights.outputSize || !secondWeights.outputSize ||
      firstWeights.outputSize % 8 || secondWeights.outputSize % 8 ||
      uint64_t{firstOffset} + firstWeights.outputSize > firstStride ||
      uint64_t{secondOffset} + secondWeights.outputSize > secondStride)
    return false;
  const uint64_t element = elementBytes(type);
  requireBytes(input, uint64_t{rows} * k * 2, "paired float projection input");
  requireBytes(firstWeights.plane0, uint64_t{firstWeights.outputSize} * k * 2, "first paired float weight");
  requireBytes(secondWeights.plane0, uint64_t{secondWeights.outputSize} * k * 2, "second paired float weight");
  requireBytes(firstOutput, rowBytes(rows, firstStride, uint64_t{firstOffset} + firstWeights.outputSize, element),
               "first paired float output");
  requireBytes(secondOutput, rowBytes(rows, secondStride, uint64_t{secondOffset} + secondWeights.outputSize, element),
               "second paired float output");
  // Match the ordinary decode geometry below: enough columns use two 8-column
  // tiles per threadgroup, while narrow projections keep one tile. Pairing
  // therefore changes dispatch count only, not per-projection memory parallelism.
  const auto naturalColumns = [](uint32_t n) { return !(n % 16) && n >= 320 ? 16u : 8u; };
  const uint32_t firstColumns = naturalColumns(firstWeights.outputSize);
  const uint32_t secondColumns = naturalColumns(secondWeights.outputSize);
  const GgufFloatPairParams params{rows, k,
                                   {firstWeights.outputSize, secondWeights.outputSize},
                                   {firstStride, secondStride},
                                   {firstOffset, secondOffset},
                                   {firstColumns, secondColumns}};
  const uint32_t groups = firstWeights.outputSize / firstColumns + secondWeights.outputSize / secondColumns;
  graph.add(type == FloatOutput::Float32 ? "gguf_float_pair_wbf16_f32_m8" : "gguf_float_pair_wbf16_bf16_m8",
            {std::move(input), firstWeights.plane0, std::move(firstOutput), secondWeights.plane0,
             std::move(secondOutput)},
            params, {groups, 1, 1}, {512, 1, 1});
  return true;
}

// Simdgroup: 8 columns of 32 rows per threadgroup of 16 simdgroups. Neural
// accelerator: 32 columns of 64 rows per threadgroup of 4 simdgroups, at least
// 16 rows and K a multiple of 32 (kernels/shared/gguf_float.metal).
// Measurement-only escape hatch: force the one-tile wide rows<=8 kernel.
// Width changes dispatch geometry only; every output column keeps the same
// ordered K partition and reduction chain.
[[nodiscard]] bool ggufFloatForceWidth8() {
  static const bool enabled = envFlagOn("RICHENGINE_GGUF_FLOAT_W8");
  return enabled;
}

void addGgufFloat(metal::CommandGraph &graph, metal::MetalBuffer input, const QuantizedSegment &weights,
                  metal::MetalBuffer output, uint32_t rows, uint32_t outStride, uint32_t outOffset,
                  FloatOutput type, FloatTile tile) {
  const uint32_t n = weights.outputSize, k = weights.inputSize;
  const uint64_t element = elementBytes(type);
  const bool accelerator = tile == FloatTile::NeuralAccelerator;
  if (!weights.isFloat() || !rows || !n || n % 8 || !k || k % 8 || outOffset + uint64_t{n} > outStride ||
      (accelerator && (rows < 16 || k % 32)))
    throw std::invalid_argument("invalid float projection");
  requireBytes(weights.plane0, uint64_t{n} * k * weights.floatElementBytes(), "float projection weight");
  requireBytes(input, uint64_t{rows} * k * 2, "float projection input");
  requireBytes(output, rowBytes(rows, outStride, uint64_t{outOffset} + n, element), "float projection output");
  const bool tiledWeight = weights.formatId == QuantizedSegment::kBfloat16Tiled8x8;
  const bool bf16Weight = weights.formatId == QuantizedSegment::kBfloat16 || tiledWeight;
  const bool forceWidth8 = ggufFloatForceWidth8();
  if (tiledWeight && accelerator)
    throw std::invalid_argument("tiled float weights have no neural-accelerator projection");
  std::string kernel =
      std::string(accelerator ? kGgufFloatNa : kGgufFloat) +
      (tiledWeight ? "wbf16t_" : bf16Weight ? "wbf16_" : "") +
      (type == FloatOutput::Float32 ? "f32" : "bf16");
  uint32_t threadWidth = accelerator ? 128u : 512u;
  uint32_t columnsPerGroup = 8;
  bool specialized = accelerator;
  if (tiledWeight) {
    if (rows <= 8) {
      // Experimental tall-reduction width: narrow projections such as hyper
      // down otherwise emit too few threadgroups to fill the GPU. Width-eight
      // keeps every output column's K partition and reduction order unchanged;
      // only threadgroup ownership changes.
      const bool tallWidth8 = envFlagOn("RICHENGINE_GGUF_FLOAT_TALLW8") &&
                              n <= 512 && uint64_t{k} >= 8 * uint64_t{n};
      if (!forceWidth8 && !tallWidth8 && !(n % 16) && n >= 320) {
        kernel += "_w16m8";
        columnsPerGroup = 16;
      } else {
        kernel += "_m8";
      }
    } else {
      static const bool rowFragments = [] {
        const char *value = std::getenv("RICHENGINE_GGUF_FLOAT_TILED_ROWS");
        return !value || value[0] != '0';
      }();
      if (rowFragments && rows <= 16) {
        static const bool wide32 = envFlagOn("RICHENGINE_GGUF_FLOAT_TILED_W32");
        static const bool tallW4 = envFlagOn("RICHENGINE_GGUF_FLOAT_TILED_TALLW4");
        if (wide32 && !(n % 32) && n >= 2048) {
          kernel += "_w32m16";
          columnsPerGroup = 32;
        } else if (tallW4 && n <= 512 && uint64_t{k} >= 8 * uint64_t{n} &&
                   !(n % 8)) {
          kernel += "_w4m16";
          columnsPerGroup = 4;
        } else if (!(n % 16) && n >= 640) {
          kernel += "_w16m16";
          columnsPerGroup = 16;
        } else {
          kernel += "_m16";
        }
      } else if (rowFragments && rows <= 24) {
        if (!(n % 16) && n >= 640) {
          kernel += "_w16m24";
          columnsPerGroup = 16;
        } else {
          kernel += "_m24";
        }
      }
    }
    specialized = true;
  } else if (bf16Weight && type == FloatOutput::BFloat16) {
    if (accelerator) {
      const uint32_t step = tuning().ggufFloatNaStep;
      if ((step == 64 || step == 128) && k % step == 0)
        kernel += "_k" + std::to_string(step);
    } else {
      const uint32_t splits = tuning().ggufFloatSplits;
      if (splits == 4 || splits == 8) {
        kernel += "_s" + std::to_string(splits);
        threadWidth = splits * 32;
        specialized = true;
      } else if (rows <= 8 && envFlagOn("RICHENGINE_GGUF_FLOAT_SGL")) {
        // Opt-in probe for Metal's transposed simdgroup weight load. Keep the
        // natural width-8/width-16 geometry so only the weight-load mechanism
        // moves; arithmetic and reduction order are meant to be unchanged.
        if (!(n % 16) && n >= 320) {
          kernel += "_sgl_w16m8";
          columnsPerGroup = 16;
        } else {
          kernel += "_sgl_m8";
        }
        specialized = true;
      } else if (rows <= 8 && envFlagOn("RICHENGINE_GGUF_FLOAT_W32") &&
                 n >= 2048 && uint64_t{n} >= 8 * uint64_t{k} && !(n % 32)) {
        // Wide small-row expansions put four column tiles in one threadgroup.
        // Canonical measurement rejected this as a default (w32off/on quality
        // means 33.46/26.43 tok/s over two interleaved 10G repetitions), so it
        // remains an opt-in experiment. Arithmetic is unchanged; the loss is
        // scheduling/memory parallelism, not numerics.
        kernel += "_w32m8";
        columnsPerGroup = 32;
        specialized = true;
      } else if (rows <= 8 && envFlagOn("RICHENGINE_GGUF_FLOAT_V2") &&
                 n <= 512 && uint64_t{k} >= 8 * uint64_t{n} && !(n % 4)) {
        // The tall-reduction half-width experiment remains opt-in: it buys
        // memory parallelism by wasting half of every 8-column MMA, a much
        // less certain trade than the wide-expansion tile above.
        kernel += "_w4m8";
        columnsPerGroup = 4;
        specialized = true;
      }
    }
  }
  // Decode batches need only their live row fragments, not the baseline
  // tile's zero upper fragments. Wide small-row projections group two column
  // tiles per threadgroup once enough threadgroups remain to fill the smaller
  // Apple GPUs; every form keeps the K partition and reduction order unchanged.
  if (!specialized && rows <= 24) {
    if (rows <= 8) {
      if (!forceWidth8 && !(n % 16) && n >= 320) {
        kernel += "_w16m8";
        columnsPerGroup = 16;
      } else {
        kernel += "_m8";
      }
    } else if (rows <= 16) {
      kernel += "_m16";
    } else {
      kernel += "_m24";
    }
  }
  const metal::DispatchSize grid = accelerator ? metal::DispatchSize{(n + 31) / 32, (rows + 63) / 64, 1}
                                               : metal::DispatchSize{n / columnsPerGroup, (rows + 31) / 32, 1};
  graph.add(kernel, {std::move(input), weights.plane0, std::move(output)},
            GgufFloatParams{rows, k, n, outStride, outOffset}, grid, {threadWidth, 1, 1});
}

void requireSegmentPlanes(const QuantizedSegment &segment, std::string_view what, uint32_t planeInputs) {
  if (segment.oqi4b) {
    const std::string name(what);
    if (!segment.inputSize || segment.inputSize % 64 || !segment.plane0)
      throw std::invalid_argument("malformed RICHENGINE_OQ_I4B segment");
    const uint64_t rows = segment.plane0.sizeBytes() * 2 / segment.inputSize;
    if (segment.plane0.sizeBytes() != rows * segment.inputSize / 2 || rows < segment.outputSize)
      throw std::invalid_argument("RICHENGINE_OQ_I4B plane0 does not hold its rows");
    requireBytes(segment.meta, rows * (segment.inputSize / 64) * 4, name + " oqi4b meta");
    return;
  }
  // Each plane ends at its unit of the last row's last group the segment
  // reads, or meta unit: tile row (rows - 1) % T of that group of its tile,
  // whose rows hold the groups of planeInputs inputs.
  const QuantFormat &format = segment.format();
  const uint32_t groups = segment.inputSize / 32, units = groups / format.meta_groups;
  const uint32_t rowGroups = (planeInputs ? planeInputs : segment.inputSize) / 32,
                 rowUnits = rowGroups / format.meta_groups;
  const auto planeBytes = [&](uint32_t blocks, uint32_t rowBlocks, uint32_t unitBytes) {
    return (quant_tile_index(segment.outputSize - 1, blocks - 1, rowBlocks) + 1) * unitBytes;
  };
  const std::string name(what);
  requireBytes(segment.plane0, planeBytes(groups, rowGroups, format.plane0_bytes), name + " plane0");
  if (format.plane1_bytes)
    requireBytes(segment.plane1, planeBytes(groups, rowGroups, format.plane1_bytes), name + " plane1");
  requireBytes(segment.meta, planeBytes(units, rowUnits, format.meta_bytes), name + " meta");
}

bool apple9StagesFormat(uint32_t format) noexcept {
  switch (format) {
  case GGUF_FMT_IQ3XXS: case GGUF_FMT_IQ2XXS: case GGUF_FMT_IQ2XS: case GGUF_FMT_IQ2S:
  case GGUF_FMT_IQ1S: case GGUF_FMT_IQ1M:
  // The 8-bit oQ formats stage too: the register tile encodes HasMin operands
  // as bf16(0x4300 + code), which holds only 8 significant bits — codes past
  // 127 would round.
  case GGUF_FMT_AF8: case GGUF_FMT_AF8G128: return true;
  default: return false;
  }
}

QuantizedSegment QuantizedSegment::planes(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                          metal::MetalBuffer plane0, metal::MetalBuffer plane1,
                                          metal::MetalBuffer meta) {
  if (formatId >= GGUF_FMT_COUNT) throw std::invalid_argument("unknown GGUF segment format");
  return {std::move(plane0), std::move(plane1), std::move(meta), outputSize, inputSize, 0, formatId, {}};
}
const QuantFormat &QuantizedSegment::format() const noexcept { return kQuantFormats[formatId]; }
const char *QuantizedSegment::name() const noexcept {
  return isTrellis() ? "trellis" : isFloat() ? (formatId == kFloat32 ? "f32" : formatId == kBfloat16 ? "wbf16" : "wbf16t") : format().name;
}

} // namespace richengine::ops
