#include "ops/MoE.hpp"

#include "Tuning.hpp"
#include "ops/KernelNames.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/MoE.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace richengine::ops {
namespace {

static_assert(offsetof(MoeExpertParams, expert_stride_bytes_0) == 24);

// A kill switch for the packed expert paths, read once (the decode plan
// calls this per step).
bool packedDisabled() {
  return tuning().moePackedOff;
}

// The formats an expert pass decodes, its pipeline's function constants:
// each once in ascending order, the last repeated past them (upstream's
// passFormats), so passes of one format set share a pipeline.
template <size_t Count>
std::array<uint32_t, Count> passFormats(std::array<uint32_t, Count> formats) {
  std::sort(formats.begin(), formats.end());
  const auto distinct = std::unique(formats.begin(), formats.end());
  std::fill(distinct, formats.end(), distinct[-1]);
  return formats;
}

bool ggufFormatSpecializationEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_FORMAT_SPECIALIZE");
    return !value || *value == '\0' || std::string_view(value) != "0";
  }();
  return enabled;
}

bool ggufStreamFusedEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_STREAM_FUSED");
    return !value || *value == '\0' || std::string_view(value) != "0";
  }();
  return enabled;
}

bool ggufForceStagedEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_FORCE_STAGED");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

bool ggufStreamK2Enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_STREAM_K2");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Experimental 64-column fused gate/up ownership. Two independent 32-column
// halves share one wider threadgroup; every output column keeps the same
// one-partition arithmetic chain. Off by default until sustained measurement.
bool ggufStreamGu64Enabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_STREAM_GU64");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

bool ggufColumnAllEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_COLUMN_ALL");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Experimental slot-aware register-matrix down projection for qwen4exp's
// compact streamed hit/miss passes. Off means bit-for-bit the existing
// staged/column streamed down dispatch, including the workspace footprint.
bool qwen4ExpertSgDownEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_SG_DOWN");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Experimental slot-aware register-matrix gate/up projections for qwen4exp's
// compact streamed hit/miss passes. Off means bit-for-bit the existing fused
// staged/column streamed gate/up dispatch, including the workspace footprint.
bool qwen4ExpertSgGateUpEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_SG_GATEUP");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// NVIDIA Nemotron's ungated latent experts decode faster in tile-major
// order on their captured low-occupancy routes; other GGUF blocks keep the
// opt-in flag alone.
bool ggufTileMajorDecode(const MoeShape &shape, const MoePlan &plan) {
  return plan.phase() == MoePhase::Decode && !tuning().moeTileMajorOff &&
         (tuning().moeTileMajor || (shape.ungatedExperts && shape.latentSize));
}

// The pipeline name of a format-specialized GGUF expert pass. `fc` values
// are parsed by MetalEncode.mm into function constants 1..4; the plain name
// remains the run-time-format diagnostic path.
template <size_t Count>
std::string specializedGgufKernel(std::string base,
                                  std::array<uint32_t, Count> formats) {
  if (!ggufFormatSpecializationEnabled()) return base;
  formats = passFormats(formats);
  base += "|fc=";
  for (size_t index = 0; index < Count; ++index) {
    if (index) base += '+';
    base += std::to_string(formats[index]);
  }
  return base;
}

// RICHENGINE_MOE_STATS=1 logs each MoE dispatch's routed-expert union: the
// grouping kernel appends a MoeStatsRecord to a ring in the tile-count
// scratch, which logStats prints after the command completes.
bool statsEnabled() {
  return tuning().moeStats;
}

std::atomic<uint32_t> &statsSequence() {
  static std::atomic<uint32_t> sequence{0};
  return sequence;
}

// RICHENGINE_MOE_UNION caps a decode dispatch's routed-expert union at the
// given count (0 disables). Prefill is never capped: pruning routes there
// would corrupt the KV a long prompt shares with decode.
uint32_t unionCap() {
  return tuning().moeUnionCap;
}

bool matches(const Q8Projection &projection, uint32_t output,
             uint32_t input) noexcept {
  const uint64_t elements = uint64_t{output} * input;
  const uint64_t parameterBytes = elements / 32;
  const AffineWeights &planes = projection.planes;
  return planes.weights && planes.scales && planes.biases &&
         projection.outputSize == output && projection.inputSize == input &&
         planes.weights.sizeBytes() >= elements &&
         planes.scales.sizeBytes() >= parameterBytes &&
         planes.biases.sizeBytes() >= parameterBytes;
}

bool matches(const ExpertProjection &projection, uint32_t experts,
             uint32_t output, uint32_t input) noexcept {
  if (!projection.packed || projection.experts != experts || !experts ||
      projection.outputSize != output || projection.inputSize != input)
    return false;
  const uint64_t elements = uint64_t{output} * input;
  const uint64_t payloadBytes = elements / 2 + elements / 16;
  const uint64_t stride = projection.expertStrideBytes;
  const uint64_t available = projection.packed.sizeBytes();
  if (!stride || stride < payloadBytes || stride % sizeof(uint16_t) ||
      available < payloadBytes)
    return false;
  // The shader reads [weights][BF16 scales][BF16 biases] at each stride.
  // Allow padding between experts, without requiring it after the last one.
  // Division proves the last payload fits without overflowing expert*stride.
  return uint64_t{experts - 1} <= (available - payloadBytes) / stride;
}

// A float segment holds [output][input] values of its float element type in
// plane0; a quantized one its planes in a GGUF_FMT_* format.
bool matches(const QuantizedSegment &segment, uint32_t output, uint32_t input,
             bool floatWeights) noexcept {
  if (!segment.plane0 || segment.isFloat() != floatWeights ||
      segment.outputSize != output || segment.inputSize != input)
    return false;
  return floatWeights
             ? segment.plane0.sizeBytes() >= uint64_t{output} * input * segment.floatElementBytes()
             : segment.formatId < GGUF_FMT_COUNT && segment.meta;
}

// A metadata-only routed segment has no planes to size, but its shape and
// quantized format still participate in the same validation. The streamed
// expert passes validate the arena's exact per-expert slices separately.
bool matchesStreamed(const QuantizedSegment &segment, uint32_t output,
                     uint32_t input) noexcept {
  return segment.isStreamed() && segment.outputSize == output &&
         segment.inputSize == input && segment.formatId < GGUF_FMT_COUNT;
}

bool hasStreamedRoutedExperts(const BlockMoeWeights &weights) noexcept {
  return weights.gate.routed.isStreamed() || weights.up.routed.isStreamed() ||
         weights.down.routed.isStreamed();
}

bool matches(const BlockExpertProjection &projection, uint32_t experts,
             uint32_t output, uint32_t input, uint32_t sharedOutput,
             uint32_t sharedInput, bool sharedExpert) noexcept {
  const uint32_t routedOutput = experts * output;
  const bool routed = matches(projection.routed, routedOutput, input, false) ||
                      matchesStreamed(projection.routed, routedOutput, input);
  return routed &&
         (!sharedExpert ||
          matches(projection.shared, sharedOutput, sharedInput, false));
}

// The sigmoid-gated MoE's per-expert selection bias: F32 values, as a float
// segment (a GGUF) or a raw buffer (affine files).
bool matches(const QuantizedSegment &bias, uint32_t experts) noexcept {
  return bias.isFloat() && bias.plane0 &&
         bias.plane0.sizeBytes() >= uint64_t{experts} * sizeof(float);
}
bool matches(const metal::MetalBuffer &bias, uint32_t experts) noexcept {
  return bias && bias.sizeBytes() >= uint64_t{experts} * sizeof(float);
}

// The geometry of one block's weights. The plan's shape carries the maximum
// across a model's layers; Bolt's layers vary in both experts and expert
// intermediate width, so dispatches derive their layer's values from the
// router row count and the routed slabs. inputSize/outputSize are the
// expert activations' widths — hiddenSize normally, latentSize on Bolt.
struct MoeLayerGeometry final {
  uint32_t experts = 0;
  uint32_t intermediate = 0;
  uint32_t inputSize = 0;
  uint32_t outputSize = 0;

  [[nodiscard]] bool wide() const noexcept {
    return experts > MOE_EXPERT_SLOTS;
  }
  [[nodiscard]] uint32_t routerWidth() const noexcept {
    return wide() ? MOE_WIDE_EXPERT_SLOTS : MOE_EXPERT_SLOTS;
  }
};

bool deriveBlockGeometry(const BlockMoeWeights &weights,
                         MoeLayerGeometry &geometry) noexcept {
  const uint32_t experts = weights.router.outputSize;
  if (!experts || weights.up.routed.outputSize % experts ||
      weights.down.routed.outputSize % experts)
    return false;
  geometry.experts = experts;
  geometry.intermediate = weights.up.routed.outputSize / experts;
  geometry.inputSize = weights.up.routed.inputSize;
  geometry.outputSize = weights.down.routed.outputSize / experts;
  return geometry.intermediate && geometry.inputSize && geometry.outputSize;
}

uint32_t expertWidth(MoeShape shape) noexcept {
  return shape.latentSize ? shape.latentSize : shape.hiddenSize;
}

MoeLayerGeometry layerGeometry(const MoeWeights &weights, MoeShape shape) {
  if (weights.layout() != WeightLayout::Block32) {
    return {shape.experts, shape.expertIntermediateSize, shape.hiddenSize,
            shape.hiddenSize};
  }
  MoeLayerGeometry geometry;
  if (!deriveBlockGeometry(weights.blocks(), geometry))
    throw std::invalid_argument("block MoE weights have inconsistent expert geometry");
  return geometry;
}

void validate(const MoeWeights &weights, MoeShape shape) {
  if (shape.weightLayout != weights.layout())
    throw std::invalid_argument("MoE weight layout does not match plan");
  const uint32_t hidden = shape.hiddenSize;
  const uint32_t intermediate = shape.expertIntermediateSize;
  const bool shared = shape.sharedExpert;
  if (shape.weightLayout == WeightLayout::Block32) {
    const BlockMoeWeights &blocks = weights.blocks();
    const uint32_t sharedInter = shape.sharedIntermediate();
    MoeLayerGeometry geometry;
    const bool derived = deriveBlockGeometry(blocks, geometry);
    const uint32_t width = expertWidth(shape);
    // The shape carries the model-wide maxima that size the plan and
    // scratch. This layer's router row count is its expert count, and the
    // routed up slab's rows per expert its intermediate width; both must fit
    // those maxima. On a latent shape the routed experts' input and output
    // widths are both latentSize, while the router still reads hiddenSize.
    const bool consistent =
        derived && geometry.experts <= shape.experts &&
        shape.expertsPerToken <= geometry.experts &&
        geometry.intermediate <= shape.expertIntermediateSize &&
        geometry.intermediate % 64 == 0 &&
        geometry.inputSize == width && geometry.outputSize == width &&
        blocks.down.routed.inputSize == geometry.intermediate;
    // The scalar-gated shared route reads sharedScalarGate; the unit-weight
    // route reads no gate but the sigmoid select still reads expertBias,
    // which an unshared block carries too. Ungated blocks hold no gate
    // slab, and the shared expert's segments size by its own intermediate
    // width (sharedInter, equal to intermediate unless
    // sharedExpertIntermediateSize overrides it).
    if (!shape.valid() || !consistent ||
        !matches(blocks.router, geometry.experts, hidden, true) ||
        (shared && !shape.sharedExpertUnitWeight &&
         !matches(blocks.sharedScalarGate, 1, hidden, true)) ||
        ((!shared || shape.sharedExpertUnitWeight) &&
         !matches(blocks.expertBias, geometry.experts)) ||
        (!shape.ungatedExperts &&
         !matches(blocks.gate, geometry.experts, geometry.intermediate,
                  geometry.inputSize, intermediate, hidden, shared)) ||
        !matches(blocks.up, geometry.experts, geometry.intermediate,
                 geometry.inputSize, sharedInter, hidden, shared) ||
        !matches(blocks.down, geometry.experts, geometry.outputSize,
                 geometry.intermediate, hidden, sharedInter, shared))
      throw std::invalid_argument("block MoE weights do not match execution shape");
    if (shared && !shape.sharedExpertUnitWeight &&
        blocks.sharedScalarGate.formatId != QuantizedSegment::kFloat32)
      throw std::invalid_argument("the MoE shared scalar gate is not F32");
    return;
  }
  const AffineMoeWeights &affine = weights.affine();
  if (!shape.valid() || !matches(affine.router, 256, hidden) ||
      (shared && !matches(affine.sharedScalarGate, 256, hidden)) ||
      (!shared && !matches(affine.expertBias, shape.experts)) ||
      !matches(affine.expertGate, shape.experts, intermediate, hidden) ||
      !matches(affine.expertUp, shape.experts, intermediate, hidden) ||
      !matches(affine.expertDown, shape.experts, hidden, intermediate) ||
      (shared && (!matches(affine.sharedGate, 1, intermediate, hidden) ||
                  !matches(affine.sharedUp, 1, intermediate, hidden) ||
                  !matches(affine.sharedDown, 1, hidden, intermediate)))) {
    throw std::invalid_argument("MoE weights do not match execution shape");
  }
}

// K partitions of a packed MXFP4 expert pass at decode (moe_gguf.metal's
// `_p` tiles). Measured on the LFM2.5-8B-A1B shape (gguf-moe-benchmark,
// 20-core M5 Pro): splits cost — the partials write and arrive-last reduce
// outweigh the shorter serial K loop, +13% pass time at 4 partitions and
// +2% at 2 — because the expert passes already run near DRAM bandwidth
// (~200 GB/s of ~5.8 MB per expert per pass). 1 keeps them unsplit.
constexpr uint32_t kMoeExpertSplits = 1;

// The int8 passes' operand buffers (addInt8Experts): rows of `width` int8
// codes, and a float2 (scale, scale * codes' sum) per 64 inputs of each
// row, as LinearGguf's addGgufPrefill sizes them.
constexpr uint64_t int8TableBytes(uint32_t width, uint64_t rows) {
  return rows * width;
}
constexpr uint64_t int8ScaleBytes(uint32_t width, uint64_t rows) {
  return uint64_t{width} / GGUF_PREFILL_INT8_GROUP * rows * sizeof(float) * 2;
}

// Staged GGUF prefill's composition-invariant mode. The escape hatch keeps
// the old row-count-dependent column tiles for performance A/Bs; decode is
// never affected.
bool invariantPrefill(const MoePlan &plan) {
  return plan.phase() == MoePhase::Prefill && !tuning().moeInvariantPrefillOff;
}

MoeWorkspace workspaceFor(MoeShape shape, uint32_t rows, uint32_t tileRows,
                          bool splitExperts, MoeGgufTile ggufTile,
                          bool packedPlane, bool int8Passes,
                          bool indirectDispatch) {
  if (!shape.valid())
    throw std::invalid_argument("invalid MoE workspace shape");
  const uint64_t routes = uint64_t{rows} * shape.routesPerToken();
  const uint32_t tiles = moeMaximumTiles(rows, shape, tileRows);
  const uint64_t groupedRows = uint64_t{tiles} * tileRows;
  const uint32_t width = expertWidth(shape);
  const uint32_t widest = std::max({shape.hiddenSize, shape.expertIntermediateSize,
                                    shape.sharedIntermediate(), width});
  // The unit-weight shared expert's dense passes park its intermediates in
  // expertIntermediate's private region past the routed tiles' (the grouped
  // slot the shared routes aim at strides the routed width, so the rows
  // keep a region of their own instead).
  const uint64_t sharedInterBytes =
      shape.usesDenseSharedExpert()
          ? uint64_t{rows} * shape.sharedIntermediate() * sizeof(uint16_t)
          : 0;
  const uint32_t outputWidth = splitExperts ? widest : width;
  // The router's rows of fp32 scores live in the grouped input until the
  // gather overwrites them, parked shape.routerWidth() slots apart (256 or
  // the wide family's 512). Register plans also hold the down pass's
  // Table16 tiles there.
  // The affine scores tiles park the shared gate's logit in one extra column.
  const uint64_t scoreBytes =
      uint64_t{rows} * (shape.routerWidth() + 1) * sizeof(float);
  const bool table16 = ggufTile == MoeGgufTile::Register;
  // A packed decode plan reserves the slot-permuted fp16 plane of every
  // grouped row — the packed MXFP4 expert tiles' A operand — and the
  // per-(row, group) exponent bytes in the register plans' sums slot; one
  // plane serves gate/up (the gather's output) and down (gguf_pack_half's
  // of the intermediates), each indexed by its own row stride.
  const uint64_t packedBytes = packedPlane ? groupedRows * widest * sizeof(uint16_t) : 0;
  const uint64_t exponentBytes = packedPlane ? groupedRows * (widest / 32) : 0;
  // Streamed qwen4exp plans stay Staged while the experimental register
  // down pass reads Table16. Reserve the sums of the down width even though
  // the plan itself is not Register; shape.expertIntermediateSize is the
  // model-wide padded bound, so compact 640-wide layers fit inside it.
  const uint64_t registerSums =
      table16 ? tableSumsBytes(LinearInput::Table16, widest, groupedRows) : 0;
  const uint64_t streamedSgDownSums =
      !table16 && shape.weightLayout == WeightLayout::Block32 &&
              (qwen4ExpertSgDownEnabled() || qwen4ExpertSgGateUpEnabled())
          ? tableSumsBytes(LinearInput::Table16, widest, groupedRows)
          : 0;
  const uint64_t sumsBytes =
      std::max({registerSums, streamedSgDownSums, exponentBytes});
  // K-split packed expert tiles, decode plans only (kMoeExpertSplits; the
  // prefill tiles' grid already saturates): fp32 partials per tile and
  // split, one arrival counter per 64-column segment of a tile.
  const uint64_t partialBytes = packedPlane && tileRows == 8 && kMoeExpertSplits > 1
      ? uint64_t{tiles} * kMoeExpertSplits * tileRows * widest * sizeof(float)
      : 0;
  const uint64_t counterBytes = packedPlane
      ? uint64_t{tiles} * (widest / GGUF_TILE_COLUMNS) * sizeof(uint32_t)
      : 0;
  // The int8 passes' codes and scales (addInt8Experts): the chunk's rows of
  // the hidden size, and a grouped row per grouped slot of the wider of it
  // and the intermediate size — the gate/up input's first, then the down
  // pass's of the requantized intermediates. The int8 tile reads a tile's
  // live rows alone, so neither holds a row more.
  const uint64_t i8codes = int8Passes ? int8TableBytes(shape.hiddenSize, rows) : 0;
  const uint64_t i8scales = int8Passes ? int8ScaleBytes(shape.hiddenSize, rows) : 0;
  const uint64_t sharedInputBytes =
      shape.usesDenseSharedExpert() && shape.weightLayout == WeightLayout::Block32
          ? uint64_t{tileRows} * std::max(shape.hiddenSize, shape.sharedIntermediate()) *
                sizeof(uint16_t)
          : 0;
  return {routes * sizeof(uint32_t), routes * sizeof(float),
          uint64_t{tiles} * sizeof(MoeTileDescriptor),
          statsEnabled() ? kMoeStatsLogOffset +
                               uint64_t{kMoeStatsLogSlots} * sizeof(MoeStatsRecord)
                         : (indirectDispatch ? kMoeIndirectTileCountBytes
                                             : sizeof(uint32_t)),
          groupedRows * sizeof(uint32_t), routes * sizeof(uint32_t),
          std::max(tableBytes(table16 ? widest : width, groupedRows), scoreBytes),
          shape.weightLayout == WeightLayout::Block32
              ? groupedRows * shape.expertIntermediateSize * sizeof(uint16_t)
              : 0,
          groupedRows * shape.expertIntermediateSize * sizeof(uint16_t) +
              sharedInterBytes,
          groupedRows * outputWidth * sizeof(uint16_t), sumsBytes, packedBytes,
          partialBytes, counterBytes, i8codes, i8scales,
          int8Passes ? int8TableBytes(widest, groupedRows) : 0,
          int8Passes ? int8ScaleBytes(widest, groupedRows) : 0,
          sharedInputBytes};
}

// Pipelines, column tiles and threadgroup width of a decode plan's fused
// gate/up and down passes; see MoeExpertSimdgroups for the four-simdgroup
// form's geometry and measurements.
struct ExpertPasses final {
  const char *gateUp;
  const char *down;
  uint32_t gateUpColumns;
  uint32_t downColumns;
  uint32_t threads;
};

ExpertPasses fusedExpertPasses(const MoeConfig &config) noexcept {
  const uint32_t threads = static_cast<uint32_t>(config.m8Simdgroups) * 32;
  if (config.m8Simdgroups == MoeExpertSimdgroups::Four)
    return {kMoeExpertGateUpQ4M8N128Sg4.data(),
            kMoeExpertDownQ4M8N256Sg4.data(), 128, 256, threads};
  return {kMoeExpertGateUpQ4M8.data(), kMoeExpertDownQ4M8.data(), 128, 128,
          threads};
}

void addAffineExperts(metal::CommandGraph &graph, const MoeBuffers &buffers,
                      const MoeScratch &scratch, const AffineMoeWeights &weights,
                      const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const uint32_t tiles = plan.maximumTiles();
  // A shared-expert-free block's kernels never see the shared expert's id;
  // its unused slab slots bind the routed ones.
  const metal::MetalBuffer &sharedGate =
      shape.sharedExpert ? weights.sharedGate.packed : weights.expertGate.packed;
  const metal::MetalBuffer &sharedUp =
      shape.sharedExpert ? weights.sharedUp.packed : weights.expertUp.packed;
  const metal::MetalBuffer &sharedDown =
      shape.sharedExpert ? weights.sharedDown.packed : weights.expertDown.packed;
  // The two expert strides are the gate and up slabs of the fused tile; a
  // single-matrix pass reads only the first, so its params repeat one stride.
  // routes_per_row rides in reserved0 so the indirect tiles can map a
  // grouped row's route back to its input row.
  const uint32_t routesPerRow = shape.routesPerToken();
  // RICHENGINE_MOE_TILE_MAJOR (decode only): the fused expert grids swap
  // their axes so threadgroups sweep a tile's column blocks for every
  // grouped tile at one column — same-expert row-tiles read identical
  // weight slices back-to-back. The kernels remap group through
  // params.tile_major.
  const bool tileMajor = tuning().moeTileMajor && !tuning().moeTileMajorOff &&
                         plan.phase() == MoePhase::Decode;
  const uint32_t expertTileMajor = tileMajor ? 1u : 0u;
  const MoeExpertParams gateUp{shape.hiddenSize, shape.expertIntermediateSize,
                               shape.experts, routesPerRow, expertTileMajor,
                               weights.expertGate.expertStrideBytes,
                               weights.expertUp.expertStrideBytes};
  const MoeExpertParams gate{shape.hiddenSize, shape.expertIntermediateSize,
                             shape.experts, routesPerRow, 0,
                             weights.expertGate.expertStrideBytes,
                             weights.expertGate.expertStrideBytes};
  const MoeExpertParams up{shape.hiddenSize, shape.expertIntermediateSize,
                           shape.experts, routesPerRow, 0,
                           weights.expertUp.expertStrideBytes,
                           weights.expertUp.expertStrideBytes};
  const MoeExpertParams down{shape.expertIntermediateSize, shape.hiddenSize,
                             shape.experts, routesPerRow, expertTileMajor,
                             weights.expertDown.expertStrideBytes,
                             weights.expertDown.expertStrideBytes};
  if (plan.splitExperts()) {
    // The gate and up passes read each grouped row's input through
    // grouped_routes — the gather does not run for affine plans. The gate
    // lands in expertOutput, which the down pass overwrites only after the
    // up pass has consumed it.
    const bool m16 = plan.tileRows() == 16;
    graph.add(std::string(m16 ? kPrefillMoeExpertQ4N256IndirectM16
                              : kPrefillMoeExpertQ4N256IndirectM32),
              {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, weights.expertGate.packed,
               sharedGate, scratch.expertOutput},
              gate, {shape.expertIntermediateSize / 256, tiles, 1});
    graph.add(std::string(m16 ? kPrefillMoeExpertQ4N256UpSiluIndirectM16
                              : kPrefillMoeExpertQ4N256UpSiluIndirectM32),
              {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, weights.expertUp.packed,
               sharedUp, scratch.expertOutput,
               scratch.expertIntermediate},
              up, {shape.expertIntermediateSize / 256, tiles, 1});
    graph.add(std::string(m16 ? kPrefillMoeExpertQ4N256M16
                              : kPrefillMoeExpertQ4N256M32),
              {scratch.expertIntermediate, scratch.tileDescriptors,
               scratch.tileCount, weights.expertDown.packed,
               sharedDown, scratch.expertOutput},
              down, {shape.hiddenSize / 256, tiles, 1});
  } else {
    // The workspace holds the same grouped rows whatever the column tile;
    // only the grid's column count and the threadgroup width follow it.
    const ExpertPasses passes = fusedExpertPasses(plan.configuration());
    const auto expertGrid = [&](uint32_t columns) {
      return expertTileMajor ? metal::DispatchSize{tiles, columns, 1}
                             : metal::DispatchSize{columns, tiles, 1};
    };
    // RICHENGINE_MOE_INDIRECT (decode, 8-row tiles, hidden % 256 == 0): the
    // gate/up pass resolves each grouped row through grouped_routes in its
    // staging block — the gather's groupedInput write never happens.
    const bool indirect =
        tuning().moeIndirectGather && plan.tileRows() == 8 &&
        shape.hiddenSize % 256 == 0;
    if (indirect) {
      graph.add(std::string(plan.configuration().m8Simdgroups ==
                                    MoeExpertSimdgroups::Four
                                ? kMoeExpertGateUpQ4M8N128Sg4Indirect
                                : kMoeExpertGateUpQ4M8Indirect),
                {buffers.input, scratch.groupedRoutes,
                 scratch.tileDescriptors, scratch.tileCount,
                 weights.expertGate.packed, weights.expertUp.packed,
                 sharedGate, sharedUp, scratch.expertIntermediate},
                gateUp,
                expertGrid(shape.expertIntermediateSize / passes.gateUpColumns),
                {passes.threads, 1, 1});
    } else {
      graph.add(passes.gateUp,
                {scratch.groupedInput, scratch.tileDescriptors,
                 scratch.tileCount, weights.expertGate.packed,
                 weights.expertUp.packed, sharedGate,
                 sharedUp, scratch.expertIntermediate},
                gateUp,
                expertGrid(shape.expertIntermediateSize / passes.gateUpColumns),
                {passes.threads, 1, 1});
    }
    graph.add(passes.down,
              {scratch.expertIntermediate, scratch.tileDescriptors,
               scratch.tileCount, weights.expertDown.packed,
               sharedDown, scratch.expertOutput},
              down, expertGrid(shape.hiddenSize / passes.downColumns),
              {passes.threads, 1, 1});
  }
}

// The GGUF expert passes over grouped tiles: gate into expertOutput (the
// down pass overwrites it after the up pass consumed it), up with
// silu(gate) into expertIntermediate, down into expertOutput — or, for an
// ungated block, up with relu(up)^2 into expertIntermediate and down into
// expertOutput, with the unit-weight shared expert on its own dense passes.
// Register plans read Table16 tiles from groupedInput: the gather writes the
// gate/up input's and a prepare dispatch the down input's.
void addGgufExperts(metal::CommandGraph &graph, const MoeBuffers &buffers,
                    const BlockMoeWeights &weights, const MoePlan &plan,
                    bool packed, bool indirect = false,
                    bool indirectDispatch = false) {
  const MoeScratch &scratch = buffers.scratch;
  const MoeShape shape = plan.shape();
  MoeLayerGeometry geometry;
  if (!deriveBlockGeometry(weights, geometry))
    throw std::invalid_argument("block MoE weights have inconsistent expert geometry");
  const uint32_t rows = plan.rows();
  const uint32_t tiles = plan.maximumTiles();
  const uint32_t tileRows = plan.tileRows();
  const bool table16 = plan.configuration().ggufTile == MoeGgufTile::Register;
  // RICHENGINE_MOE_TILE_MAJOR (decode only): expert grids swap axes —
  // threadgroups sweep a tile's column blocks for every grouped tile at one
  // column, so same-expert row-tiles re-read identical weight slices while
  // they are still cache-resident.
  const uint32_t ggufTileMajor = ggufTileMajorDecode(shape, plan) ? 1u : 0u;
  // RICHENGINE_MOE_INDIRECT_DISPATCH: the grouping kernel writes the expert
  // passes' grids after the live tile count (kMoeGateUpGridOffset /
  // kMoeDownGridOffset in the tile-count scratch), and each pass launches
  // indirectly on them — `groups` stays the recorded bound the snapshots
  // compare. Off, the pass adds directly as before.
  const auto dispatch = [&](std::string kernel, metal::BufferList bindings,
                            const auto &params, metal::DispatchSize groups,
                            metal::DispatchSize threads, uint32_t gridOffset) {
    if (indirectDispatch)
      graph.addIndirect(std::move(kernel), std::move(bindings), params,
                        scratch.tileCount.subview(gridOffset, kMoeDispatchGridBytes),
                        threads, groups);
    else
      graph.add(std::move(kernel), std::move(bindings), params, groups, threads);
  };
  const auto pass = [&](const BlockExpertProjection &projection, const char *epilogue,
                        const metal::MetalBuffer &input,
                        const metal::MetalBuffer &packedInput,
                        const metal::MetalBuffer &output, uint32_t n, uint32_t k,
                        uint32_t gridOffset) {
    // A shared-expert-free block's tiles never carry its id; the unused
    // shared-segment slots bind the routed segment.
    const QuantizedSegment &shared =
        shape.sharedExpert ? projection.shared : projection.routed;
    metal::BufferList bindings{input};
    if (table16) bindings.push_back(scratch.groupedSums);
    // The packed kernels take the fp16 plane and the exponent bytes ahead of
    // the tile descriptors; their MXFP4 segments read them, the rest stage
    // `input`.
    else if (packed)
      bindings.insert(bindings.end(), {packedInput, scratch.groupedSums});
    bindings.insert(bindings.end(),
                    {scratch.tileDescriptors, scratch.tileCount,
                     projection.routed.plane0, projection.routed.plane1Slot(),
                     projection.routed.meta, shared.plane0,
                     shared.plane1Slot(), shared.meta, output,
                     scratch.expertOutput});
    if (packed)
      // Unsplit plans hold no partials; the kernel never touches either
      // buffer then, but the signature still binds them.
      bindings.insert(bindings.end(),
                      {scratch.expertPartials ? scratch.expertPartials : scratch.expertCounters,
                       scratch.expertCounters});
    const std::string kernel = packed || !table16
                                      ? std::string(kMoeExpertGgufM) + std::to_string(plan.tileRows())
                                      : std::string(kMoeExpertGgufSg);
    const std::string suffix =
        packed ? "_p" : plan.configuration().mxfp4Native ? "_n" : "";
    const std::string precision =
        !packed && !table16 && plan.phase() == MoePhase::Prefill &&
                plan.tileRows() == 32
            ? "_relaxed"
            : "";
    // The split needs every segment on the packed tile: a segment it does
    // not serve runs whole-K on one partition while the rest exit early.
    const uint32_t splits =
        packed && plan.tileRows() == 8 &&
                projection.routed.formatId == GGUF_FMT_MXFP4 &&
                shared.formatId == GGUF_FMT_MXFP4
            ? kMoeExpertSplits
            : 1;
    const uint32_t columns = n / GGUF_TILE_COLUMNS;
    dispatch(kernel + epilogue + suffix + precision, std::move(bindings),
             MoeGgufExpertParams{k, n, geometry.experts, projection.routed.formatId,
                                 shared.formatId, splits, ggufTileMajor,
                                 (invariantPrefill(plan) || ggufForceStagedEnabled()) ? 1u : 0u},
             ggufTileMajor ? metal::DispatchSize{tiles * splits, columns, 1}
                           : metal::DispatchSize{columns, tiles * splits, 1},
             {table16 ? GGUF_REGISTER_THREADS : GGUF_STAGED_THREADS, 1, 1},
             gridOffset);
  };
  const uint32_t hidden = shape.hiddenSize;
  const uint32_t inputWidth = geometry.inputSize;
  const uint32_t outputWidth = geometry.outputSize;
  const uint32_t intermediate = geometry.intermediate;
  const metal::MetalBuffer &routedInput =
      shape.latentSize ? buffers.expertInput : buffers.input;
  if (shape.ungatedExperts) {
    // Ungated routed experts: up with relu(up)^2 into the intermediate
    // (`_r`), down into expertOutput (`_a`); the gate pass does not exist.
    pass(weights.up, "_r", scratch.groupedInput, scratch.groupedPacked,
         scratch.expertIntermediate, intermediate, inputWidth,
         kMoeGateUpGridOffset);
    pass(weights.down, "_a", scratch.expertIntermediate, scratch.groupedPacked,
         scratch.expertOutput, outputWidth, intermediate,
         kMoeDownGridOffset);
    if (shape.sharedExpert) {
      // The unit-weight shared expert's dense passes (moe_shared_gguf_*):
      // up reads the step's input rows ungrouped and stores relu(up)^2 in
      // the intermediate's private region past the routed tiles', which
      // the grouping (shared == 2) and the shared routes in route_rows
      // agree on; down reads it back into expertOutput's shared rows.
      const uint32_t sharedInter = shape.sharedIntermediate();
      const std::string kernel =
          std::string(kMoeSharedGgufM) + std::to_string(tileRows) +
          (plan.phase() == MoePhase::Prefill && tileRows == 32 ? "_relaxed" : "");
      const uint32_t sharedRowBlocks = (rows + tileRows - 1) / tileRows;
      const QuantizedSegment &up = weights.up.shared;
      const QuantizedSegment &down = weights.down.shared;
      const bool invariant = invariantPrefill(plan);
      const bool ragged = rows % tileRows != 0;
      const auto padRows = [&](const metal::MetalBuffer &input, uint32_t width,
                               uint32_t inputRegion) {
        if (invariant && ragged)
          graph.add(std::string(kMoePadRows),
                    {input, scratch.sharedInput, scratch.tileCount},
                    MoePadRowsParams{rows, width, tileRows, inputRegion},
                    {(width + 255) / 256, tileRows, 1}, {256, 1, 1});
      };
      padRows(buffers.input, hidden, 0);
      graph.add(kernel,
                {buffers.input, scratch.sharedInput, scratch.tileCount,
                 up.plane0, up.plane1Slot(), up.meta,
                 scratch.expertIntermediate},
                MoeGgufSharedParams{rows, hidden, sharedInter, tileRows,
                                    up.formatId, 0, intermediate, 1,
                                    invariant ? 1u : 0u},
                {sharedInter / GGUF_TILE_COLUMNS, sharedRowBlocks, 1},
                {GGUF_STAGED_THREADS, 1, 1});
      padRows(scratch.expertIntermediate, sharedInter, intermediate);
      graph.add(kernel,
                {scratch.expertIntermediate, scratch.sharedInput,
                 scratch.tileCount, down.plane0, down.plane1Slot(), down.meta,
                 scratch.expertOutput},
                MoeGgufSharedParams{rows, sharedInter, hidden, tileRows,
                                    down.formatId, intermediate, hidden, 0,
                                    invariant ? 1u : 0u},
                {hidden / GGUF_TILE_COLUMNS, sharedRowBlocks, 1},
                {GGUF_STAGED_THREADS, 1, 1});
    }
    return;
  }
  // The `_gu` tile runs gate and up in one pass, storing silu(gate) * up to
  // the intermediate — the split passes' EpUpWithGate association without the
  // expertOutput round trip or a second grouped-input read. Staged, unpacked
  // plans only (no register or `_p` variant); a plan whose gate or up holds
  // an MXFP4 segment keeps the split `_n` kernels, which decode it natively.
  // RICHENGINE_MOE_GGUF_FUSED_OFF restores the split passes for A/Bs.
  const auto mxfp4 = [](const QuantizedSegment &a, const QuantizedSegment &b) {
    return a.formatId == GGUF_FMT_MXFP4 || b.formatId == GGUF_FMT_MXFP4;
  };
  const bool nativeSegments =
      plan.configuration().mxfp4Native &&
      (mxfp4(weights.gate.routed, weights.gate.shared) ||
       mxfp4(weights.up.routed, weights.up.shared));
  if (!table16 && !packed && !nativeSegments && tuning().moeGgufFused) {
    const QuantizedSegment &gateShared =
        shape.sharedExpert ? weights.gate.shared : weights.gate.routed;
    const QuantizedSegment &upShared =
        shape.sharedExpert ? weights.up.shared : weights.up.routed;
    metal::BufferList bindings{
        scratch.groupedInput, scratch.tileDescriptors, scratch.tileCount,
        weights.gate.routed.plane0, weights.gate.routed.plane1Slot(),
        weights.gate.routed.meta, gateShared.plane0,
        gateShared.plane1Slot(), gateShared.meta,
        weights.up.routed.plane0, weights.up.routed.plane1Slot(),
        weights.up.routed.meta, upShared.plane0,
        upShared.plane1Slot(), upShared.meta,
        scratch.expertIntermediate};
    const MoeGgufFusedParams params{
        inputWidth, intermediate, geometry.experts,
        weights.gate.routed.formatId, gateShared.formatId,
        weights.up.routed.formatId, upShared.formatId,
        ggufTileMajor, (invariantPrefill(plan) || ggufForceStagedEnabled()) ? 1u : 0u,
        shape.routesPerToken()};
    const metal::DispatchSize grid =
        ggufTileMajor ? metal::DispatchSize{tiles, intermediate / GGUF_TILE_COLUMNS, 1}
                      : metal::DispatchSize{intermediate / GGUF_TILE_COLUMNS, tiles, 1};
    const metal::DispatchSize threads{GGUF_STAGED_THREADS, 1, 1};
    const std::string kernel = specializedGgufKernel<4>(
        std::string(kMoeExpertGgufM) + std::to_string(plan.tileRows()) +
            (indirect ? "_gu_i" : "_gu"),
        {weights.gate.routed.formatId, gateShared.formatId,
         weights.up.routed.formatId, upShared.formatId});
    if (indirect) {
      // The constant payload stays at index 16; the source rows and grouped
      // routes trail it at indices 17 and 18 (the `_gu_i` signature).
      bindings.push_back(routedInput);
      bindings.push_back(scratch.groupedRoutes);
      graph.addParamsAt(kernel, std::move(bindings), params, 16, grid, threads);
    } else {
      dispatch(kernel, std::move(bindings), params, grid, threads,
               kMoeGateUpGridOffset);
    }
  } else {
    pass(weights.gate, "_a", scratch.groupedInput, scratch.groupedPacked,
         scratch.expertOutput, intermediate, inputWidth,
         kMoeGateUpGridOffset);
    pass(weights.up, "_g", scratch.groupedInput, scratch.groupedPacked,
         scratch.expertIntermediate, intermediate, inputWidth,
         kMoeGateUpGridOffset);
  }
  if (table16)
    graph.add(std::string(kMoePrepareTable16),
              {scratch.expertIntermediate, scratch.tileCount,
               scratch.groupedInput, scratch.groupedSums},
              intermediate, {tiles, intermediate / 256, 1});
  // The down pass's packed input: gguf_pack_half over the bf16
  // intermediates (the dense kernels' pack, one thread per packed element),
  // into the same planes the gather filled for gate/up — only when a down
  // segment reads it.
  if (packed && (weights.down.routed.formatId == GGUF_FMT_MXFP4 ||
                 weights.down.shared.formatId == GGUF_FMT_MXFP4)) {
    graph.add(std::string(kGgufPackHalf),
              {scratch.expertIntermediate, scratch.groupedPacked,
               scratch.groupedSums, scratch.expertIntermediate,
               scratch.expertIntermediate, scratch.expertIntermediate,
               scratch.expertIntermediate, scratch.expertIntermediate},
              GgufDecodeParams{intermediate, 1, outputWidth, 0, 0},
              {uint64_t{tiles} * plan.tileRows() * intermediate / 32, 1, 1},
              {32, 1, 1});
  }
  pass(weights.down, "_a",
       table16 ? scratch.groupedInput : scratch.expertIntermediate,
       scratch.groupedPacked, scratch.expertOutput, outputWidth, intermediate,
       kMoeDownGridOffset);
}

// One simdgroup-grid of the quantizer over `rows` rows of `width` inputs
// (gguf_prefill_int8_quantize): the chunk's input rows, then the grouped
// intermediates for the down pass.
void addInt8Quantize(metal::CommandGraph &graph, const metal::MetalBuffer &input,
                     const metal::MetalBuffer &codes, const metal::MetalBuffer &scales,
                     uint32_t width, uint32_t rows) {
  const uint32_t groups = width / GGUF_PREFILL_INT8_GROUP;
  graph.add(std::string("gguf_prefill_int8_quantize"), {input, codes, scales},
            GgufPrefillInt8QuantizeParams{width, rows, rows},
            {(groups + GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS - 1) /
                 GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS,
             rows, 1},
            {GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS * 32, 1, 1});
}

// A resident block's expert passes on int8 activations
// (MoeConfig::int8Passes, kernels/shared/moe_int8.metal): the chunk's input
// rows quantized as the dense prefill quantizes them (per row and 64
// inputs), their codes and scales gathered by route (moe_gather_int8), the
// gate into expertIntermediate, up times the gate's SiLU over it in place
// (both bf16, as the staged gate/up pass rounds them), the intermediate
// quantized into the grouped codes the gate and up passes have read, and
// down into expertOutput, which the combine reads. Each pass is named by
// its projection's format, which its routed and shared experts share where
// the plan has the passes (shape.int8Experts).
void addInt8Experts(metal::CommandGraph &graph, const MoeBuffers &buffers,
                    const BlockMoeWeights &weights, const MoePlan &plan) {
  static_assert(uint32_t(MoeExpertTile::M32) <= GGUF_PREFILL_INT8_ROWS,
                "the int8 tile holds an expert tile's rows (moe_expert_int8)");
  const MoeShape shape = plan.shape();
  if (shape.latentSize)
    throw std::invalid_argument("latent MoE experts do not take the int8 passes");
  MoeLayerGeometry geometry;
  if (!deriveBlockGeometry(weights, geometry))
    throw std::invalid_argument("block MoE weights have inconsistent expert geometry");
  const MoeScratch &scratch = buffers.scratch;
  const uint32_t rows = plan.rows(), inputWidth = geometry.inputSize,
                 outputWidth = geometry.outputSize,
                 intermediate = geometry.intermediate;
  const uint32_t tileRows = plan.tileRows();
  const uint32_t groupedRows = plan.maximumTiles() * tileRows;
  addInt8Quantize(graph, buffers.input, scratch.inputCodes,
                  scratch.inputScales, inputWidth, rows);
  graph.add(std::string("moe_gather_int8"),
            {scratch.inputCodes, scratch.inputScales, scratch.groupedRoutes,
             scratch.tileDescriptors, scratch.tileCount, scratch.groupedCodes,
             scratch.groupedScales},
            MoeGatherInt8Params{inputWidth, shape.routesPerToken(), rows,
                                groupedRows, tileRows, 0},
            {plan.maximumTiles(), inputWidth / 256, 1});
  const auto pass = [&](const char *name, const BlockExpertProjection &p,
                        uint32_t k, uint32_t n,
                        const metal::MetalBuffer &output) {
    // A shared-expert-free block's tiles never carry its id; the unused
    // shared-segment slots bind the routed segment's planes.
    const QuantizedSegment &shared =
        shape.sharedExpert ? p.shared : p.routed;
    graph.add(std::string("moe_expert_int8_") + p.routed.name() + "_" + name,
              {scratch.groupedCodes, scratch.groupedScales,
               scratch.tileDescriptors, scratch.tileCount, p.routed.plane0,
               p.routed.plane1Slot(), p.routed.meta, shared.plane0,
               shared.plane1Slot(), shared.meta, output},
              MoeInt8ExpertParams{k, n, geometry.experts, p.routed.formatId,
                                  shared.formatId, tileRows, groupedRows, 0},
              {n / GGUF_TILE_COLUMNS, plan.maximumTiles(), 1},
              {GGUF_PREFILL_INT8_THREADS, 1, 1});
  };
  pass("gate", weights.gate, inputWidth, intermediate, scratch.expertIntermediate);
  pass("up", weights.up, inputWidth, intermediate, scratch.expertIntermediate);
  addInt8Quantize(graph, scratch.expertIntermediate, scratch.groupedCodes,
                  scratch.groupedScales, intermediate, groupedRows);
  pass("down", weights.down, intermediate, outputWidth, scratch.expertOutput);
}

// The streamed GGUF expert passes (MoE::addGgufPasses with a binding): the
// same three split passes of addGgufExperts — gate into expertOutput, up
// with silu(gate) into expertIntermediate, down into expertOutput — but
// every tile's routed expert resolves through the arena's slot and chunk
// tables (moe_gguf_stream_segment) instead of the resident planes, and a
// tile whose expert the current stage left out writes nothing. Staged
// tiles only: the register, packed and fused variants have no streamed
// form, so the caller plans ggufTile Staged and the weights must hold no
// MXFP4 segment (packed) — checked by the caller before it binds.
void addStreamedGgufExperts(metal::CommandGraph &graph,
                            const MoeScratch &scratch,
                            const BlockMoeWeights &weights,
                            const MoePlan &plan,
                            const MoeStreamBinding &streamed) {
  const MoeShape shape = plan.shape();
  MoeLayerGeometry geometry;
  if (!deriveBlockGeometry(weights, geometry))
    throw std::invalid_argument("block MoE weights have inconsistent expert geometry");
  const uint32_t tiles = plan.maximumTiles();
  if (!streamed.slotTable ||
      streamed.slotTable.sizeBytes() < uint64_t{geometry.experts} * sizeof(uint32_t) ||
      !streamed.chunkAddresses || !streamed.floorSlots || !streamed.chunkSlots)
    throw std::invalid_argument("streamed MoE binding is smaller than execution shape");
  const bool compactLaunch = streamed.compactTileIndices &&
                             streamed.compactTileCount &&
                             streamed.compactGateUpGrid &&
                             streamed.compactDownGrid;
  const uint32_t geometryInputWidth = geometry.inputSize;
  const uint32_t geometryOutputWidth = geometry.outputSize;
  const uint32_t geometryIntermediate = geometry.intermediate;
  // The experiment is deliberately compact-indexed only: ordinary streamed
  // rounds keep the validated staged/column down pass. The register tile is
  // an 8-row tile and needs whole 64-column spans in K and whole 64-column
  // output tiles in N.
  const bool sgRegisterStream = compactLaunch && plan.phase() == MoePhase::Decode &&
                                !shape.ungatedExperts && plan.tileRows() == 8 &&
                                scratch.groupedInput && scratch.groupedSums;
  const bool sgDown = qwen4ExpertSgDownEnabled() && sgRegisterStream &&
                      geometryIntermediate % GGUF_TABLE16_SPAN_INPUTS == 0 &&
                      geometryOutputWidth % GGUF_TILE_COLUMNS == 0;
  const bool sgGateUp = qwen4ExpertSgGateUpEnabled() && sgRegisterStream &&
                        geometryInputWidth % GGUF_TABLE16_SPAN_INPUTS == 0 &&
                        geometryIntermediate % GGUF_TILE_COLUMNS == 0 &&
                        (!streamed.validRows ||
                         streamed.validRows % GGUF_TILE_COLUMNS == 0);
  const auto pass = [&](const BlockExpertProjection &projection,
                        std::string_view epilogue,
                        const metal::MetalBuffer &input,
                        const metal::MetalBuffer &output,
                        const metal::MetalBuffer &auxiliary, uint32_t n,
                        uint32_t k, uint32_t projectionIndex) {
    // A shared-expert-free block's tiles never carry its id. Its unused
    // shared-segment slots still need valid device buffers; bind the arena
    // tables as inert placeholders there. A latent ungated block has no
    // resident routed planes, unlike the dense gated blocks.
    const QuantizedSegment &sharedSegment =
        shape.sharedExpert ? projection.shared : projection.routed;
    const bool residentShared = shape.sharedExpert && sharedSegment.plane0;
    const metal::MetalBuffer &shared0 =
        residentShared ? sharedSegment.plane0 : streamed.chunkAddresses;
    const metal::MetalBuffer &shared1 =
        residentShared ? sharedSegment.plane1Slot() : streamed.chunkAddresses;
    const metal::MetalBuffer &sharedMeta =
        residentShared ? sharedSegment.meta : streamed.chunkAddresses;
    const uint32_t sharedFormat =
        residentShared ? sharedSegment.formatId : projection.routed.formatId;
    const auto &strides = streamed.planeStrides[projectionIndex];
    const MoeGgufStreamParams params{
        k, n, geometry.experts, projection.routed.formatId, sharedFormat,
        streamed.floorSlots, streamed.chunkSlots, projectionIndex, 0,
        (invariantPrefill(plan) || ggufForceStagedEnabled()) ? 1u : 0u,
        streamed.skipShared ? 1u : 0u,
        strides[0], strides[1], strides[2],
        projectionIndex == 2 ? 0u : streamed.validRows};
    const metal::DispatchSize groups{
        (n + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS, tiles, 1};
    // Two-K streamed tiles are compiled experimentally, but the runtime-format
    // pipeline's register pressure caps it at one staged threadgroup on M5;
    // production keeps the proven 64-thread form until the passes are format-
    // specialized (upstream's m8k2 layout).
    const bool partition2 = false;
    const metal::DispatchSize threads{
        GGUF_STAGED_THREADS * (partition2 ? 2u : 1u), 1, 1};
    if (compactLaunch) {
      metal::BufferList bindings{
          input, scratch.tileDescriptors, streamed.compactTileCount,
          streamed.slotTable, streamed.chunkAddresses, shared0, shared1,
          sharedMeta, output, auxiliary, streamed.compactTileIndices};
      const bool columnAll = ggufColumnAllEnabled() && !partition2 &&
                             plan.tileRows() == 8;
      std::string kernel = specializedGgufKernel<2>(
          std::string("moe_expert_gguf_streamed_indexed_m") +
              std::to_string(plan.tileRows()) +
              (partition2 ? std::string("k2") : std::string()) +
              std::string(epilogue) +
              (columnAll ? std::string("c") : std::string()),
          {projection.routed.formatId, sharedFormat});
      // Diagnostic correctness gate: the indexed kernel already exits past
      // the compact count. RICHENGINE_QWEN4_COMPACT_DIRECT=1 uses the full
      // recorded grid, removing the CPU-written indirect grid from the
      // correctness experiment while retaining the compaction itself.
      static const bool directGrid = [] {
        const char *value = std::getenv("RICHENGINE_QWEN4_COMPACT_DIRECT");
        return value && *value && std::string_view(value) != "0";
      }();
      if (directGrid) {
        graph.add(std::move(kernel), std::move(bindings), params, groups,
                  threads);
      } else {
        graph.addIndirect(std::move(kernel), std::move(bindings), params,
                          projectionIndex == 2 ? streamed.compactDownGrid
                                               : streamed.compactGateUpGrid,
                          threads, groups);
      }
      return;
    }
    graph.add(specializedGgufKernel<2>(
                  std::string("moe_expert_gguf_streamed_m") +
                      std::to_string(plan.tileRows()) + std::string(epilogue),
                  {projection.routed.formatId, sharedFormat}),
              {input, scratch.tileDescriptors, scratch.tileCount,
               streamed.slotTable, streamed.chunkAddresses, shared0,
               shared1, sharedMeta, output,
               auxiliary},
              params, groups, threads);
  };
  // Compact indexed register-matrix down. Its buffer ABI matches
  // moe_expert_gguf_streamed_indexed_sg_down in
  // kernels/decode/linear_gguf_sgmatrix.metal; do not reorder it without
  // changing the shader. The indirect grid is the repetition's compact down
  // grid, while the recorded bound remains the full grouping scan shape.
  const auto passSgProjection = [&](const BlockExpertProjection &projection,
                                    std::string kernel,
                                    uint32_t projectionIndex,
                                    const metal::MetalBuffer &output,
                                    const metal::MetalBuffer &auxiliary,
                                    uint32_t n, uint32_t k,
                                    const metal::MetalBuffer &grid) {
    const QuantizedSegment &sharedSegment =
        shape.sharedExpert ? projection.shared : projection.routed;
    const bool residentShared = shape.sharedExpert && sharedSegment.plane0;
    const metal::MetalBuffer &shared0 =
        residentShared ? sharedSegment.plane0 : streamed.chunkAddresses;
    const metal::MetalBuffer &shared1 =
        residentShared ? sharedSegment.plane1Slot() : streamed.chunkAddresses;
    const metal::MetalBuffer &sharedMeta =
        residentShared ? sharedSegment.meta : streamed.chunkAddresses;
    const uint32_t sharedFormat =
        residentShared ? sharedSegment.formatId : projection.routed.formatId;
    const auto &strides = streamed.planeStrides[projectionIndex];
    const MoeGgufStreamParams params{
        k, n, geometry.experts,
        projection.routed.formatId, sharedFormat, streamed.floorSlots,
        streamed.chunkSlots, projectionIndex, 0,
        (invariantPrefill(plan) || ggufForceStagedEnabled()) ? 1u : 0u,
        streamed.skipShared ? 1u : 0u,
        strides[0], strides[1], strides[2],
        projectionIndex == 2 ? 0u : streamed.validRows};
    const metal::DispatchSize groups{
        n / GGUF_TILE_COLUMNS, tiles, 1};
    graph.addIndirect(
        specializedGgufKernel<2>(
            std::move(kernel),
            {projection.routed.formatId, sharedFormat}),
        {scratch.groupedInput, scratch.groupedSums, scratch.tileDescriptors,
         streamed.compactTileCount, streamed.slotTable, streamed.chunkAddresses,
         shared0, shared1, sharedMeta, output, auxiliary,
         streamed.compactTileIndices},
        params, grid, {GGUF_REGISTER_THREADS, 1, 1}, groups);
  };
  const auto passSgDown = [&] {
    passSgProjection(weights.down,
                     "moe_expert_gguf_streamed_indexed_sg_down", 2,
                     scratch.expertOutput, scratch.expertOutput,
                     geometryOutputWidth, geometryIntermediate,
                     streamed.compactDownGrid);
  };
  const auto passSgGate = [&] {
    passSgProjection(weights.gate,
                     "moe_expert_gguf_streamed_indexed_sg_gate", 0,
                     scratch.expertGate, scratch.expertGate,
                     geometryIntermediate, geometryInputWidth,
                     streamed.compactGateUpGrid);
  };
  const auto passSgUp = [&] {
    passSgProjection(weights.up,
                     "moe_expert_gguf_streamed_indexed_sg_up", 1,
                     scratch.expertIntermediate, scratch.expertGate,
                     geometryIntermediate, geometryInputWidth,
                     streamed.compactGateUpGrid);
  };
  const uint32_t inputWidth = geometryInputWidth;
  const uint32_t outputWidth = geometryOutputWidth;
  const uint32_t intermediate = geometryIntermediate;
  if (shape.ungatedExperts) {
    // Bolt's genuine two-projection route: relu(xWup)^2 Wdown. Projection
    // indexes keep the arena ABI's nine regions per chunk: gate is 0 and
    // stays empty, up is 1, down is 2.
    pass(weights.up, "_r", scratch.groupedInput, scratch.expertIntermediate,
         scratch.expertOutput, intermediate, inputWidth, 1);
    pass(weights.down, "_a", scratch.expertIntermediate,
         scratch.expertOutput, scratch.expertOutput, outputWidth, intermediate,
         2);
    return;
  }
  // Decode's gated experts use the upstream parallel fused gate/up tile:
  // one 32-column threadgroup runs gate on its even simdgroups and up on its
  // odd ones, writes silu(gate) * up directly, then down runs alone. The
  // split gate/up passes remain for prefill-width tiles and as an env
  // diagnostic.
  if (sgGateUp) {
    passSgGate();
    passSgUp();
  } else if (plan.tileRows() == 8 && ggufStreamFusedEnabled()) {
    const auto sharedParts = [&](const BlockExpertProjection &projection,
                                 metal::MetalBuffer &plane0,
                                 metal::MetalBuffer &plane1,
                                 metal::MetalBuffer &meta,
                                 uint32_t &format) {
      const QuantizedSegment &sharedSegment =
          shape.sharedExpert ? projection.shared : projection.routed;
      const bool residentShared = shape.sharedExpert && sharedSegment.plane0;
      plane0 = residentShared ? sharedSegment.plane0 : streamed.chunkAddresses;
      plane1 = residentShared ? sharedSegment.plane1Slot() : streamed.chunkAddresses;
      meta = residentShared ? sharedSegment.meta : streamed.chunkAddresses;
      format = residentShared ? sharedSegment.formatId : projection.routed.formatId;
    };
    metal::MetalBuffer gateShared0, gateShared1, gateSharedMeta;
    metal::MetalBuffer upShared0, upShared1, upSharedMeta;
    uint32_t gateSharedFormat = weights.gate.routed.formatId;
    uint32_t upSharedFormat = weights.up.routed.formatId;
    sharedParts(weights.gate, gateShared0, gateShared1, gateSharedMeta,
                gateSharedFormat);
    sharedParts(weights.up, upShared0, upShared1, upSharedMeta,
                upSharedFormat);
    const auto &gateStrides = streamed.planeStrides[0];
    const auto &upStrides = streamed.planeStrides[1];
    const MoeGgufStreamFusedParams params{
        inputWidth, intermediate, geometry.experts,
        weights.gate.routed.formatId, gateSharedFormat,
        weights.up.routed.formatId, upSharedFormat,
        streamed.floorSlots, streamed.chunkSlots, 0,
        (invariantPrefill(plan) || ggufForceStagedEnabled()) ? 1u : 0u,
        streamed.skipShared ? 1u : 0u,
        gateStrides[0], gateStrides[1], gateStrides[2],
        upStrides[0], upStrides[1], upStrides[2], streamed.validRows};
    const bool partition2 = ggufStreamK2Enabled();
    const bool gu64 = !partition2 && ggufStreamGu64Enabled() && !(intermediate % 64);
    const uint32_t gateUpColumnWidth = gu64 ? 64u : GGUF_STAGED_COLUMNS;
    const metal::DispatchSize groups{
        (intermediate + gateUpColumnWidth - 1) / gateUpColumnWidth,
        tiles, 1};
    const metal::DispatchSize threads{
        GGUF_STAGED_THREADS * (partition2 ? 2u : 1u) * (gu64 ? 2u : 1u), 1, 1};
    const bool mixedFormats =
        weights.gate.routed.formatId != weights.up.routed.formatId ||
        gateSharedFormat != upSharedFormat;
    const bool columnAll = ggufColumnAllEnabled() && !partition2 && !gu64 &&
                           plan.tileRows() == 8;
    std::string kernel =
        std::string("moe_expert_gguf_streamed") +
        (compactLaunch ? std::string("_indexed") : std::string()) +
        std::string("_m8") + (partition2 ? std::string("k2") : std::string()) +
        std::string("_gu") + (columnAll ? std::string("c") : std::string()) +
        (gu64 ? std::string("64") : std::string()) +
        (mixedFormats ? std::string() : std::string("1"));
    kernel = specializedGgufKernel<4>(
        std::move(kernel),
        {weights.gate.routed.formatId, gateSharedFormat,
         weights.up.routed.formatId, upSharedFormat});
    if (compactLaunch) {
      metal::BufferList bindings{
          scratch.groupedInput, scratch.tileDescriptors,
          streamed.compactTileCount, streamed.slotTable,
          streamed.chunkAddresses, gateShared0, gateShared1, gateSharedMeta,
          upShared0, upShared1, upSharedMeta, scratch.expertIntermediate,
          streamed.compactTileIndices};
      static const bool directGrid = [] {
        const char *value = std::getenv("RICHENGINE_QWEN4_COMPACT_DIRECT");
        return value && *value && std::string_view(value) != "0";
      }();
      if (directGrid) {
        graph.add(std::move(kernel), std::move(bindings), params, groups,
                  threads);
      } else {
        graph.addIndirect(std::move(kernel), std::move(bindings), params,
                          streamed.compactGateUpGrid, threads, groups);
      }
    } else {
      graph.add(std::move(kernel),
                {scratch.groupedInput, scratch.tileDescriptors,
                 scratch.tileCount, streamed.slotTable,
                 streamed.chunkAddresses, gateShared0, gateShared1,
                 gateSharedMeta, upShared0, upShared1, upSharedMeta,
                 scratch.expertIntermediate},
                params, groups, threads);
    }
  } else {
    // Keep gate rows out of expertOutput. Hit/miss repetitions interleave
    // whole gate/up/down triples; because the gate and down row strides
    // differ, a later repetition's gate would overwrite the earlier
    // repetition's final rows if both planes shared expertOutput.
    pass(weights.gate, "_a", scratch.groupedInput, scratch.expertGate,
         scratch.expertGate, intermediate, inputWidth, 0);
    pass(weights.up, "_g", scratch.groupedInput, scratch.expertIntermediate,
         scratch.expertGate, intermediate, inputWidth, 1);
  }
  // Convert exactly this repetition's compact tiles before the staging
  // boundary. The conversion consumes only expertIntermediate, so it can
  // overlap the trailing down-region reads; encodeBeforeDown then stays the
  // first host encode point whose following dispatch consumes down bytes.
  if (sgDown) {
    graph.add(std::string("moe_prepare_table16_indexed"),
              {scratch.expertIntermediate, streamed.compactTileCount,
               streamed.compactTileIndices, scratch.groupedInput,
               scratch.groupedSums},
              intermediate,
              {intermediate / GGUF_TABLE16_SPAN_INPUTS, tiles, 1});
  }
  if (streamed.encodeBeforeDown) streamed.encodeBeforeDown();
  if (sgDown) {
    passSgDown();
  } else {
    pass(weights.down, "_a", scratch.expertIntermediate,
         scratch.expertOutput, scratch.expertOutput, outputWidth, intermediate,
         2);
  }
}

} // namespace

// Prefill plans and GGUF plans run the three expert passes of the split
// plan, affine decode plans the fused gate/up tile.
MoePlan::MoePlan(MoeShape shape, uint32_t rows, MoeConfig config,
                 MoePhase phase)
    : shape_(shape), rows_(rows), config_(config), phase_(phase),
      splitExperts_(shape.weightLayout == WeightLayout::Block32 || phase != MoePhase::Decode) {
  // RICHENGINE_MOE_TOPK shrinks top_k for routing-cost experiments, clamped
  // to the model's k so every buffer bound sized from the shape still
  // holds; routes_per_row, select and combine all follow this field.
  static const uint32_t topK = tuning().moeTopK;
  if (topK)
    shape_.expertsPerToken = std::clamp(topK, 1u, shape_.expertsPerToken);
  // Affine plans have 32- or 16-row prefill/canvas and 8-row decode
  // kernels, GGUF plans 8-row kernels in both phases and 32-row prefill
  // kernels; wide GGUF decode batches may take the 32-row kernel so a union
  // expert's weights stream once instead of per 8-row tile. Canvas is
  // affine-only.
  const bool gguf = shape.weightLayout == WeightLayout::Block32;
  const bool canvas = phase == MoePhase::Canvas;
  const bool prefill = phase == MoePhase::Prefill;
  const bool affineRowsTile =
      config.expertTile == MoeExpertTile::M32 ||
      config.expertTile == MoeExpertTile::M16;
  const bool wideGgufDecode =
      gguf && !prefill && !canvas && config.expertTile == MoeExpertTile::M32;
  if ((!prefill && !canvas && !wideGgufDecode &&
       config.expertTile != MoeExpertTile::M8) ||
      (canvas && (gguf || !affineRowsTile)) ||
      (!gguf && prefill && config.expertTile != MoeExpertTile::M32) ||
      (gguf && prefill && config.expertTile == MoeExpertTile::M16))
    throw std::invalid_argument("invalid MoE expert tile configuration");
  if (config.ggufTile == MoeGgufTile::Register &&
      (shape.weightLayout != WeightLayout::Block32 || config.expertTile != MoeExpertTile::M8))
    throw std::invalid_argument("the register expert tile takes block 8-row tiles");
  // The ungated `_r` epilogue and the dense shared passes are staged-tile
  // kernels only; moeGgufTile never plans Register for such a shape.
  if (shape.ungatedExperts && config.ggufTile == MoeGgufTile::Register)
    throw std::invalid_argument("ungated experts take the staged GGUF tile");
  // The int8 prefill passes are the gated gate/up/down sequence only. Bolt's
  // latent experts are ungated and read encoder-produced latent rows, so
  // latent plans always take the bf16 staged passes whatever the model-wide
  // int8 capability says.
  if (shape_.latentSize)
    config_.int8Passes = false;
  // Plans that may pack their activations (the MXFP4 expert tiles) reserve
  // the fp16 plane and exponent bytes up front; whether a dispatch actually
  // packs is decided per weight set in add().
  const auto indirectMode = tuning().moeIndirectDispatch;
  config_.indirectDispatch = phase_ == MoePhase::Decode && gguf &&
      config_.ggufTile == MoeGgufTile::Staged && !config_.int8Passes &&
      (indirectMode == MoeIndirectDispatchMode::On ||
       (indirectMode == MoeIndirectDispatchMode::Auto && config_.indirectDispatch));
  workspace_ = workspaceFor(shape_, rows, tileRows(), splitExperts_, config_.ggufTile,
                            gguf && config_.mxfp4Native, config_.int8Passes,
                            config_.indirectDispatch);
  maximumTiles_ = moeMaximumTiles(rows, shape_, tileRows());
}

void MoE::add(metal::CommandGraph &graph, const MoeBuffers &buffers,
              const MoeWeights &weights, const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows();
  const uint32_t tileRows = plan.tileRows();
  if (weights.layout() == WeightLayout::Block32 &&
      hasStreamedRoutedExperts(weights.blocks()))
    throw std::invalid_argument(
        "resident MoE execution cannot read metadata-only streamed experts");
  validate(weights, shape);
  const MoeLayerGeometry geometry = layerGeometry(weights, shape);
  const uint32_t tiles = plan.maximumTiles();
  const MoeWorkspace &required = plan.workspace();
  const uint64_t inputRowBytes =
      uint64_t{rows} * shape.hiddenSize * sizeof(uint16_t);
  const uint64_t combineRowBytes =
      uint64_t{rows} * geometry.outputSize * sizeof(uint16_t);
  if (buffers.input.sizeBytes() < inputRowBytes ||
      buffers.residual.sizeBytes() < combineRowBytes ||
      buffers.output.sizeBytes() < combineRowBytes)
    throw std::invalid_argument("MoE row buffers are smaller than execution shape");
  if (shape.latentSize &&
      buffers.expertInput.sizeBytes() <
          uint64_t{rows} * geometry.inputSize * sizeof(uint16_t))
    throw std::invalid_argument("latent MoE expert input is smaller than execution shape");
  const MoeScratch &scratch = buffers.scratch;
  for (size_t f = 0; f < kMoeScratchFields.size(); ++f) {
    const MoeScratchField &field = kMoeScratchFields[f];
    if ((scratch.*field.buffer).sizeBytes() < required.*field.bytes) {
      fprintf(stderr, "MoE scratch field %zu: have %llu need %llu\n", f,
              (unsigned long long)(scratch.*field.buffer).sizeBytes(),
              (unsigned long long)(required.*field.bytes));
      throw std::invalid_argument("MoE grouped scratch is smaller than its bound");
    }
  }
  // A decode plan's routing, grouping, gather, expert and combine dispatches
  // are identical on every step of one batch width: mark them replayable.
  bool bakeable = plan.phase() == MoePhase::Decode;
  if (bakeable) graph.beginBakedSpan();
  MoeRouteParams routeParams{rows, shape.hiddenSize, geometry.experts,
                             shape.expertsPerToken, 0, shape.expertWeightScale};
  // The stats generation makes the dispatch's record slot unique across the
  // process; the baked span replays it through addPatchable below.
  const uint32_t stats = statsEnabled() ? ++statsSequence() : 0;
  // RICHENGINE_MOE_SHARED_DENSE (affine decode only): the shared expert runs
  // as one dense tile per lane block (moe_shared_*_q4) instead of a tile per
  // tile_rows rows. The grouping keeps its routes aimed at the grouped rows
  // past the routed ones (shared == 2), where the dense passes write.
  const bool denseShared =
      shape.sharedExpert && weights.layout() == WeightLayout::Affine64 &&
      plan.phase() == MoePhase::Decode && tuning().moeSharedDense &&
      (plan.laneRows() == 8 || plan.laneRows() == 16) &&
      rows % plan.laneRows() == 0;
  // shared == 2 — no shared tile descriptors, the shared routes aim at the
  // grouped rows past the routed tiles — for the affine dense dispatch and
  // for the ungated unit-weight shared expert, whose dense GGUF passes
  // (moe_shared_gguf_*) always run.
  const uint32_t sharedMode =
      !shape.sharedExpert ? 0u
                          : (denseShared || shape.usesDenseSharedExpert()) ? 2u
                                                                          : 1u;
  const bool block = weights.layout() == WeightLayout::Block32;
  // The packed path (packsDecode's MoE analog): a plan on the `_n` kernels
  // whose weights hold at least one MXFP4 expert segment gathers the packed
  // fp16 plane and exponent bytes alongside the bf16 rows, and its expert
  // passes run the `_p` kernels — MXFP4 segments on the packed multiplane
  // tile, the rest staged as before. Decode and prefill tiles both take it.
  const auto mxfp4Expert = [](const BlockExpertProjection &p) {
    return p.routed.formatId == GGUF_FMT_MXFP4 || p.shared.formatId == GGUF_FMT_MXFP4;
  };
  // The packed `_p` kernels have no `_r` (EpReluSquared) instantiation; an
  // ungated MXFP4 segment decodes on the staged `_r_n` tiles instead.
  const bool packed =
      block && !shape.ungatedExperts && plan.tileRows() == 8 &&
      plan.configuration().mxfp4Native &&
      plan.configuration().ggufTile != MoeGgufTile::Register &&
      !packedDisabled() &&
      (mxfp4Expert(weights.blocks().gate) || mxfp4Expert(weights.blocks().up) ||
       mxfp4Expert(weights.blocks().down));
  const bool ggufFused = [&] {
    if (!block || shape.ungatedExperts || packed ||
        plan.configuration().ggufTile == MoeGgufTile::Register ||
        !tuning().moeGgufFused)
      return false;
    const auto mxfp4 = [](const QuantizedSegment &a, const QuantizedSegment &b) {
      return a.formatId == GGUF_FMT_MXFP4 || b.formatId == GGUF_FMT_MXFP4;
    };
    return !(plan.configuration().mxfp4Native &&
             (mxfp4(weights.blocks().gate.routed, weights.blocks().gate.shared) ||
              mxfp4(weights.blocks().up.routed, weights.blocks().up.shared)));
  }();
  // RICHENGINE_MOE_INDIRECT extends the affine experiment to the fused GGUF
  // decode tile: its column tiles resolve their rows in place, so the sparse
  // gather skips their grouped-input materialization.
  const bool ggufIndirect = ggufFused && plan.phase() == MoePhase::Decode &&
                            tuning().moeIndirectGather;
  // RICHENGINE_MOE_INDIRECT_DISPATCH: the grouping kernel sizes the staged
  // expert passes' launches itself — the host bounds the workspace and
  // records the grid bound while the GPU writes the live grids.
  const bool indirectDispatch = plan.configuration().indirectDispatch &&
                                block && !packed && !ggufIndirect;
  const MoeGroupParams groupParams{rows, shape.expertsPerToken, tileRows,
                                   geometry.experts, sharedMode, stats,
                                   plan.laneRows(),
                                   indirectDispatch ? geometry.intermediate / GGUF_TILE_COLUMNS : 0u,
                                   indirectDispatch ? geometry.outputSize / GGUF_TILE_COLUMNS : 0u,
                                   indirectDispatch && ggufTileMajorDecode(shape, plan) ? 1u : 0u};
  // The union cap runs between select and grouping; it needs the separate
  // select even where the fused route-group would apply. The plan's value
  // (serve-native --moe-union) wins; RICHENGINE_MOE_UNION covers callers
  // that plan without an ExecutionPlans.
  uint32_t cap = plan.configuration().unionCap;
  if (!cap)
    cap = unionCap();
  cap = plan.phase() == MoePhase::Decode ? std::min(cap, geometry.experts) : 0;
  // A sigmoid-gated block (no shared expert) at a single lane's rows folds
  // the select into the grouping dispatch: one threadgroup selects a row
  // per simdgroup, then sorts the routes by expert. Wider batches keep the
  // separate select: its row-per-group grid parallelizes where the fused
  // kernel's row loop serializes. The fused kernel is narrow-only, so a
  // layer of more than 256 experts always takes the separate wide select.
  const bool wide = geometry.wide();
  const bool fusedRoute = !shape.sharedExpert && rows <= 8 && !cap && !wide;
  metal::MetalBuffer expertBias;
  if (block) {
    // fp32 scores of the F32 router, parked at this layer's select width:
    // narrow rows 256 slots apart, wide rows 512. One add never mixes the two.
    const uint32_t routerWidth = geometry.routerWidth();
    addGgufFloat(graph, buffers.input, weights.blocks().router, scratch.groupedInput, rows,
                 routerWidth, 0, FloatOutput::Float32, plan.configuration().ggufRouterTile);
    if (shape.sharedExpertUnitWeight) {
      // Sigmoid gating with the per-expert selection bias, and the shared
      // route appended at weight 1 — NVIDIA Nemotron's ungated MoE.
      graph.add(std::string(wide ? kMoeRouteSelectSigmoidSharedE512
                                 : kMoeRouteSelectSigmoidShared),
                {scratch.groupedInput, weights.blocks().expertBias.plane0,
                 scratch.selectedExperts, scratch.routingWeights},
                routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
    } else if (shape.sharedExpert) {
      graph.add(std::string(wide ? kMoeRouteSelectF32E512
                                 : kMoeRouteSelectF32),
                {scratch.groupedInput, buffers.input,
                 weights.blocks().sharedScalarGate.plane0, scratch.selectedExperts,
                 scratch.routingWeights},
                routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
    } else if (fusedRoute) {
      expertBias = weights.blocks().expertBias.plane0;
    } else {
      // Sigmoid gating with the per-expert selection bias; no shared expert.
      graph.add(std::string(wide ? kMoeRouteSelectSigmoidE512
                                 : kMoeRouteSelectSigmoid),
                {scratch.groupedInput, weights.blocks().expertBias.plane0,
                 scratch.selectedExperts, scratch.routingWeights},
                routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
    }
  } else {
    const AffineMoeWeights &affine = weights.affine();
    // shared == 1 folds the scalar gate into the scores tile (the select
    // reads the parked logit); shared == 2 re-dots the input in the select,
    // the pre-fold path RICHENGINE_MOE_FOLDED_GATE_OFF A/Bs against.
    routeParams.shared =
        shape.sharedExpert ? (tuning().moeFoldedGate ? 1u : 2u) : 0u;
    MoeRouteTile route = moeRouteTile(rows, plan.configuration().routeWideRows);
    if (plan.configuration().routeM16 && route.rows == 8)
      route = MoeRouteTile{16, 64};
    // The scores tile folds the shared gate in as a 257th column (bound but
    // unread when the shape has no shared expert, so the router planes stand
    // in); the select then reads the parked logit instead of re-dotting.
    const AffineWeights &gatePlanes = shape.sharedExpert
        ? affine.sharedScalarGate.planes
        : affine.router.planes;
    graph.add(std::string(route.rows == 8   ? kMoeRouteScoresQ8M8
                              : route.rows == 16 ? kMoeRouteScoresQ8M16
                                                 : kMoeRouteScoresQ8M32),
              {buffers.input, affine.router.planes.weights,
               affine.router.planes.scales, affine.router.planes.biases,
               scratch.groupedInput, gatePlanes.weights, gatePlanes.scales,
               gatePlanes.biases},
              routeParams,
              {(rows + route.rows - 1) / route.rows,
               (shape.experts + route.experts - 1) / route.experts, 1});
    if (shape.sharedExpert) {
      graph.add(std::string(kMoeRouteSelectQ8),
                {scratch.groupedInput, scratch.selectedExperts,
                 scratch.routingWeights, buffers.input, gatePlanes.weights,
                 gatePlanes.scales, gatePlanes.biases},
                routeParams, {rows, 1, 1});
    } else if (fusedRoute) {
      expertBias = affine.expertBias;
    } else {
      graph.add(std::string(kMoeRouteSelectSigmoid),
                {scratch.groupedInput, affine.expertBias,
                 scratch.selectedExperts, scratch.routingWeights},
                routeParams, {rows, 1, 1});
    }
  }
  // The cap dispatch rewrites the select's routes in place: experts whose
  // summed routing weight misses the budget lose their routes to ~0u.
  if (cap)
    graph.add(std::string(wide ? kMoeRouteCapE512 : kMoeRouteCap),
              {scratch.selectedExperts, scratch.routingWeights},
              MoeCapParams{rows, shape.routesPerToken(), geometry.experts, cap},
              {1, 1, 1}, {wide ? 512u : 256u, 1, 1});
  if (fusedRoute) {
    // The scores kernel's output feeds the fused select-and-group.
    if (stats)
      graph.addPatchable(std::string(kMoeRouteGroupSigmoid),
                         {scratch.groupedInput, expertBias, scratch.selectedExperts,
                          scratch.routingWeights, scratch.tileDescriptors,
                          scratch.tileCount, scratch.groupedRoutes, scratch.routeRows},
                         MoeRouteGroupParams{routeParams, groupParams}, {1, 1, 1});
    else
      graph.add(std::string(kMoeRouteGroupSigmoid),
                {scratch.groupedInput, expertBias, scratch.selectedExperts,
                 scratch.routingWeights, scratch.tileDescriptors,
                 scratch.tileCount, scratch.groupedRoutes, scratch.routeRows},
                MoeRouteGroupParams{routeParams, groupParams}, {1, 1, 1});
  } else {
    // The counting and scatter loops stride by the threadgroup width; a
    // 1024-thread group quadruples both while threads past the 256 experts
    // skip the per-expert bookkeeping between them.
    // RICHENGINE_MOE_VERIFIED_ROWS: the verify step's grouping routes each
    // lane's live rows alone — padding rows (anchor repeats) keep their
    // routes out of the expert union.
    const bool verified = buffers.verifyRows && plan.laneRows() &&
                          tuning().moeVerifiedRows;
    std::vector<metal::MetalBuffer> groupBindings{scratch.selectedExperts,
                                                scratch.tileDescriptors,
                                                scratch.tileCount,
                                                scratch.groupedRoutes,
                                                scratch.routeRows};
    if (verified)
      groupBindings.push_back(buffers.verifyRows);
    const std::string_view groupKernel =
        verified ? (wide ? kMoeGroupRoutesVerifiedE512 : kMoeGroupRoutesVerified)
                 : (wide ? kMoeGroupRoutesE512 : kMoeGroupRoutes);
    if (stats)
      graph.addPatchable(std::string(groupKernel),
                         std::move(groupBindings), groupParams, {1, 1, 1},
                         {1024, 1, 1});
    else
      graph.add(std::string(groupKernel),
                std::move(groupBindings), groupParams, {1, 1, 1},
                {1024, 1, 1});
  }
  if (denseShared) {
    const AffineMoeWeights &affine = weights.affine();
    const bool m16 = plan.laneRows() == 16;
    const bool four =
        plan.configuration().m8Simdgroups == MoeExpertSimdgroups::Four;
    const std::string_view gateUpKernel =
        m16 ? (four ? kMoeSharedGateUpQ4M16Sg4 : kMoeSharedGateUpQ4M16)
            : (four ? kMoeSharedGateUpQ4M8Sg4 : kMoeSharedGateUpQ4M8);
    const std::string_view downKernel =
        m16 ? (four ? kMoeSharedDownQ4M16Sg4 : kMoeSharedDownQ4M16)
            : (four ? kMoeSharedDownQ4M8Sg4 : kMoeSharedDownQ4M8);
    const uint32_t blocks = rows / plan.laneRows();
    graph.add(std::string(gateUpKernel),
              {buffers.input, scratch.tileCount, affine.sharedGate.packed,
               affine.sharedUp.packed, scratch.expertIntermediate},
              MoeSharedParams{rows, shape.hiddenSize,
                              shape.expertIntermediateSize, tileRows},
              {shape.expertIntermediateSize / 128, blocks, 1},
              {four ? 128u : 256u, 1, 1});
    graph.add(std::string(downKernel),
              {scratch.expertIntermediate, scratch.tileCount,
               affine.sharedDown.packed, scratch.expertOutput},
              MoeSharedParams{rows, shape.expertIntermediateSize,
                              shape.hiddenSize, tileRows},
              {shape.hiddenSize / (four ? 256u : 128u), blocks, 1},
              {four ? 128u : 256u, 1, 1});
  }
  const uint32_t gatherWidth = geometry.inputSize;
  const metal::MetalBuffer &gatherInput =
      shape.latentSize ? buffers.expertInput : buffers.input;
  const MoeGatherParams gather{tileRows, gatherWidth, shape.routesPerToken()};
  // 256-column gather blocks, ceiling: an expert-input width that is not a
  // multiple of 256 (which the ungated shapes admit) leaves a ragged last
  // block the kernels bound.
  const uint32_t gatherColumns = (gatherWidth + 255) / 256;
  // The gather materializes the grouped rows for GGUF plans and for the
  // affine decode tiles; affine prefill's indirect gate and up passes read
  // the rows' inputs through grouped_routes instead — as does the affine
  // decode gate/up under RICHENGINE_MOE_INDIRECT.
  const bool affineIndirect =
      !block && !plan.splitExperts() && tuning().moeIndirectGather &&
      plan.tileRows() == 8 && shape.hiddenSize % 256 == 0;
  // A resident block whose plan has the int8 passes gathers its rows' int8
  // codes instead (addInt8Experts' moe_gather_int8) — the bf16 grouped
  // input is never written.
  const bool int8Experts = block && plan.configuration().int8Passes;
  if ((block && !int8Experts) || (!plan.splitExperts() && !affineIndirect)) {
    if (plan.configuration().ggufTile == MoeGgufTile::Register)
      graph.add(std::string(kMoeGatherTable16),
                {gatherInput, scratch.groupedRoutes, scratch.tileCount,
                 scratch.groupedInput, scratch.groupedSums},
                gather, {tiles, gatherWidth / 256, 1});
    else if (packed)
      graph.add(std::string(kMoeGatherPacked),
                {gatherInput, scratch.groupedRoutes, scratch.tileDescriptors,
                 scratch.tileCount, scratch.groupedInput, scratch.groupedPacked,
                 scratch.groupedSums},
                gather, {tiles, gatherColumns, 1});
    else if (ggufIndirect)
      graph.add(std::string(kMoeGatherRowsGgufSparse),
                {gatherInput, scratch.groupedRoutes, scratch.tileDescriptors,
                 scratch.tileCount, scratch.groupedInput},
                gather, {tiles, gatherColumns, 1});
    else if (!block && !plan.splitExperts() && plan.tileRows() == 8 &&
             tuning().moeSmallRows)
      graph.add(std::string(kMoeGatherRowsSmall),
                {gatherInput, scratch.groupedRoutes, scratch.tileDescriptors,
                 scratch.tileCount, scratch.groupedInput},
                gather, {tiles, gatherColumns, 1});
    else
      graph.add(std::string(kMoeGatherRows),
                {gatherInput, scratch.groupedRoutes, scratch.tileDescriptors,
                 scratch.tileCount, scratch.groupedInput},
                gather, {tiles, gatherColumns, 1});
  }
  // The GGUF expert kernels produce no output when they replay from an
  // indirect command buffer on this driver (gguf-moe's staged and register
  // decodes both): suspend their dispatches — a suspension also lifts them
  // out of an enclosing span (the verify FFN's), which an inner end could
  // not. Affine experts replay fine.
  if (bakeable && block) graph.suspendBakedSpan();
  if (int8Experts)
    addInt8Experts(graph, buffers, weights.blocks(), plan);
  else if (block)
    addGgufExperts(graph, buffers, weights.blocks(), plan, packed,
                   ggufIndirect, indirectDispatch);
  else
    addAffineExperts(graph, buffers, scratch, weights.affine(), plan);
  if (bakeable && block) graph.resumeBakedSpan();
  graph.add(std::string(kMoeCombine),
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights,
             buffers.residual, buffers.output},
            MoeCombineParams{rows, geometry.outputSize, shape.routesPerToken()},
            {rows, (geometry.outputSize + 255) / 256, 1});
  if (bakeable) graph.endBakedSpan();
}

// The route-first split of add() (MoE.hpp): GGUF block plans only, for a
// host step between the routing dispatches and the expert passes. The
// pieces encode the same dispatches add() encodes for such a plan —
// add() itself is untouched for every other caller.
namespace {

void requireBlockPlan(const MoeWeights &weights, const MoePlan &plan) {
  if (weights.layout() != WeightLayout::Block32)
    throw std::invalid_argument("the route-first MoE split takes GGUF block weights");
  validate(weights, plan.shape());
}

// The packed and register plan facts add() derives for its gather and
// passes, recomputed here for the split pieces.
struct MoeGatherChoice final {
  bool table16;
  bool packed;
};

MoeGatherChoice gatherChoice(const MoeWeights &weights, const MoePlan &plan) {
  const bool table16 = plan.configuration().ggufTile == MoeGgufTile::Register ||
                       (plan.phase() == MoePhase::Decode &&
                        plan.shape().weightLayout == WeightLayout::Block32 &&
                        qwen4ExpertSgGateUpEnabled());
  const auto mxfp4Expert = [](const BlockExpertProjection &p) {
    return p.routed.formatId == GGUF_FMT_MXFP4 || p.shared.formatId == GGUF_FMT_MXFP4;
  };
  // As add(): the packed `_p` kernels have no `_r` epilogue, so ungated
  // plans never pack.
  const bool packed =
      !plan.shape().ungatedExperts && plan.tileRows() == 8 &&
      plan.configuration().mxfp4Native &&
      !table16 && !packedDisabled() &&
      (mxfp4Expert(weights.blocks().gate) || mxfp4Expert(weights.blocks().up) ||
       mxfp4Expert(weights.blocks().down));
  return {table16, packed};
}

} // namespace

void MoE::addRouting(metal::CommandGraph &graph, const MoeBuffers &buffers,
                     const MoeWeights &weights, const MoePlan &plan,
                     const MoeCacheSkipBinding *cacheSkip) {
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows();
  requireBlockPlan(weights, plan);
  const MoeLayerGeometry geometry = layerGeometry(weights, shape);
  const MoeRouteParams routeParams{rows, shape.hiddenSize, geometry.experts,
                                   shape.expertsPerToken, 0,
                                   shape.expertWeightScale};
  const uint32_t stats = statsEnabled() ? ++statsSequence() : 0;
  // shared == 2 for the unit-weight shared expert, as in add(): no shared
  // tile descriptors, the dense passes write the grouped rows the shared
  // routes aim at.
  const MoeGroupParams groupParams{
      rows, shape.expertsPerToken, plan.tileRows(), geometry.experts,
      !shape.sharedExpert ? 0u : shape.usesDenseSharedExpert() ? 2u : 1u,
      stats, plan.laneRows()};
  uint32_t cap = plan.configuration().unionCap;
  if (!cap)
    cap = unionCap();
  cap = plan.phase() == MoePhase::Decode ? std::min(cap, geometry.experts) : 0;
  const bool wide = geometry.wide();
  const bool fusedRoute = !shape.sharedExpert && rows <= 8 && !cap && !wide &&
                          !cacheSkip;
  metal::MetalBuffer expertBias;
  const BlockMoeWeights &blocks = weights.blocks();
  // fp32 scores of the F32 router at this layer's select width, as in add().
  addGgufFloat(graph, buffers.input, blocks.router, buffers.scratch.groupedInput,
               rows, geometry.routerWidth(), 0, FloatOutput::Float32,
               plan.configuration().ggufRouterTile);
  if (shape.sharedExpertUnitWeight) {
    graph.add(std::string(wide ? kMoeRouteSelectSigmoidSharedE512
                               : kMoeRouteSelectSigmoidShared),
              {buffers.scratch.groupedInput, blocks.expertBias.plane0,
               buffers.scratch.selectedExperts, buffers.scratch.routingWeights},
              routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
  } else if (shape.sharedExpert) {
    graph.add(std::string(wide ? kMoeRouteSelectF32E512
                               : kMoeRouteSelectF32),
              {buffers.scratch.groupedInput, buffers.input,
               blocks.sharedScalarGate.plane0, buffers.scratch.selectedExperts,
               buffers.scratch.routingWeights},
              routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
  } else if (fusedRoute) {
    expertBias = blocks.expertBias.plane0;
  } else {
    graph.add(std::string(wide ? kMoeRouteSelectSigmoidE512
                               : kMoeRouteSelectSigmoid),
              {buffers.scratch.groupedInput, blocks.expertBias.plane0,
               buffers.scratch.selectedExperts, buffers.scratch.routingWeights},
              routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
  }
  if (cacheSkip) {
    if (!cacheSkip->slotTable || cacheSkip->threshold <= 0.0F)
      throw std::invalid_argument("invalid MoE cache-skip binding");
    graph.add(std::string(kMoeRouteCacheSkip),
              {buffers.scratch.selectedExperts, buffers.scratch.routingWeights,
               cacheSkip->slotTable},
              MoeCacheSkipParams{rows, shape.expertsPerToken,
                                 shape.routesPerToken(), geometry.experts,
                                 cacheSkip->threshold, shape.expertWeightScale},
              {rows, 1, 1}, {32, 1, 1});
  }
  if (cap)
    graph.add(std::string(wide ? kMoeRouteCapE512 : kMoeRouteCap),
              {buffers.scratch.selectedExperts, buffers.scratch.routingWeights},
              MoeCapParams{rows, shape.routesPerToken(), geometry.experts, cap},
              {1, 1, 1}, {wide ? 512u : 256u, 1, 1});
  if (fusedRoute) {
    if (stats)
      graph.addPatchable(std::string(kMoeRouteGroupSigmoid),
                         {buffers.scratch.groupedInput, expertBias,
                          buffers.scratch.selectedExperts,
                          buffers.scratch.routingWeights,
                          buffers.scratch.tileDescriptors,
                          buffers.scratch.tileCount,
                          buffers.scratch.groupedRoutes,
                          buffers.scratch.routeRows},
                         MoeRouteGroupParams{routeParams, groupParams}, {1, 1, 1});
    else
      graph.add(std::string(kMoeRouteGroupSigmoid),
                {buffers.scratch.groupedInput, expertBias,
                 buffers.scratch.selectedExperts,
                 buffers.scratch.routingWeights,
                 buffers.scratch.tileDescriptors,
                 buffers.scratch.tileCount,
                 buffers.scratch.groupedRoutes,
                 buffers.scratch.routeRows},
                MoeRouteGroupParams{routeParams, groupParams}, {1, 1, 1});
  } else {
    const bool verified = buffers.verifyRows && plan.laneRows() &&
                          tuning().moeVerifiedRows;
    std::vector<metal::MetalBuffer> groupBindings{
        buffers.scratch.selectedExperts, buffers.scratch.tileDescriptors,
        buffers.scratch.tileCount, buffers.scratch.groupedRoutes,
        buffers.scratch.routeRows};
    if (verified)
      groupBindings.push_back(buffers.verifyRows);
    const std::string_view groupKernel =
        verified ? (wide ? kMoeGroupRoutesVerifiedE512 : kMoeGroupRoutesVerified)
                 : (wide ? kMoeGroupRoutesE512 : kMoeGroupRoutes);
    if (stats)
      graph.addPatchable(std::string(groupKernel),
                         std::move(groupBindings), groupParams, {1, 1, 1},
                         {1024, 1, 1});
    else
      graph.add(std::string(groupKernel),
                std::move(groupBindings), groupParams, {1, 1, 1},
                {1024, 1, 1});
  }
}

void MoE::addRouteSelection(metal::CommandGraph &graph, const MoeBuffers &buffers,
                            const MoeWeights &weights, const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  const uint32_t rows = plan.rows();
  requireBlockPlan(weights, plan);
  const MoeLayerGeometry geometry = layerGeometry(weights, shape);
  const MoeRouteParams routeParams{rows, shape.hiddenSize, geometry.experts,
                                   shape.expertsPerToken, 0,
                                   shape.expertWeightScale};
  const bool wide = geometry.wide();
  const BlockMoeWeights &blocks = weights.blocks();
  addGgufFloat(graph, buffers.input, blocks.router, buffers.scratch.groupedInput,
               rows, geometry.routerWidth(), 0, FloatOutput::Float32,
               plan.configuration().ggufRouterTile);
  // Never use the fused select-and-group form here: its selected routes are
  // a byproduct of grouping, which this prediction-only path deliberately
  // omits. The standalone select is the same top-k/sigmoid decision.
  if (shape.sharedExpertUnitWeight) {
    graph.add(std::string(wide ? kMoeRouteSelectSigmoidSharedE512
                               : kMoeRouteSelectSigmoidShared),
              {buffers.scratch.groupedInput, blocks.expertBias.plane0,
               buffers.scratch.selectedExperts, buffers.scratch.routingWeights},
              routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
  } else if (shape.sharedExpert) {
    graph.add(std::string(wide ? kMoeRouteSelectF32E512
                               : kMoeRouteSelectF32),
              {buffers.scratch.groupedInput, buffers.input,
               blocks.sharedScalarGate.plane0, buffers.scratch.selectedExperts,
               buffers.scratch.routingWeights},
              routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
  } else {
    graph.add(std::string(wide ? kMoeRouteSelectSigmoidE512
                               : kMoeRouteSelectSigmoid),
              {buffers.scratch.groupedInput, blocks.expertBias.plane0,
               buffers.scratch.selectedExperts, buffers.scratch.routingWeights},
              routeParams, {rows, 1, 1}, {wide ? 512u : 256u, 1, 1});
  }
  uint32_t cap = plan.configuration().unionCap;
  if (!cap)
    cap = unionCap();
  cap = plan.phase() == MoePhase::Decode ? std::min(cap, geometry.experts) : 0;
  if (cap)
    graph.add(std::string(wide ? kMoeRouteCapE512 : kMoeRouteCap),
              {buffers.scratch.selectedExperts, buffers.scratch.routingWeights},
              MoeCapParams{rows, shape.routesPerToken(), geometry.experts, cap},
              {1, 1, 1}, {wide ? 512u : 256u, 1, 1});
}

void MoE::addGgufGather(metal::CommandGraph &graph, const MoeBuffers &buffers,
                        const MoeWeights &weights, const MoePlan &plan) {
  requireBlockPlan(weights, plan);
  const MoeShape shape = plan.shape();
  const MoeLayerGeometry geometry = layerGeometry(weights, shape);
  const uint32_t tiles = plan.maximumTiles();
  const MoeGatherChoice choice = gatherChoice(weights, plan);
  const uint32_t gatherWidth = geometry.inputSize;
  if (shape.latentSize &&
      buffers.expertInput.sizeBytes() <
          uint64_t{plan.rows()} * gatherWidth * sizeof(uint16_t))
    throw std::invalid_argument("latent MoE expert input is smaller than execution shape");
  const metal::MetalBuffer &gatherInput =
      shape.latentSize ? buffers.expertInput : buffers.input;
  const MoeGatherParams gather{plan.tileRows(), gatherWidth,
                               shape.routesPerToken()};
  const MoeScratch &scratch = buffers.scratch;
  // Ceiling 256-column blocks, as in add(): ragged last blocks for the
  // ungated shapes' non-256 widths are bounded in the kernels.
  const uint32_t gatherColumns = (gatherWidth + 255) / 256;
  if (choice.table16)
    graph.add(std::string(kMoeGatherTable16),
              {gatherInput, scratch.groupedRoutes, scratch.tileCount,
               scratch.groupedInput, scratch.groupedSums},
              gather, {tiles, gatherWidth / 256, 1});
  else if (choice.packed)
    graph.add(std::string(kMoeGatherPacked),
              {gatherInput, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, scratch.groupedInput, scratch.groupedPacked,
               scratch.groupedSums},
              gather, {tiles, gatherColumns, 1});
  else
    graph.add(std::string(kMoeGatherRows),
              {gatherInput, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, scratch.groupedInput},
              gather, {tiles, gatherColumns, 1});
}

void MoE::addGgufPasses(metal::CommandGraph &graph, const MoeBuffers &buffers,
                        const MoeWeights &weights, const MoePlan &plan,
                        const MoeStreamBinding *streamed) {
  requireBlockPlan(weights, plan);
  if (!streamed) {
    if (hasStreamedRoutedExperts(weights.blocks()))
      throw std::invalid_argument(
          "resident MoE expert passes cannot read metadata-only streamed experts");
    if (plan.configuration().int8Passes) {
      addInt8Experts(graph, buffers, weights.blocks(), plan);
      return;
    }
    const MoeGatherChoice choice = gatherChoice(weights, plan);
    addGgufExperts(graph, buffers, weights.blocks(), plan,
                   choice.packed);
    return;
  }
  // The streamed kernels are the staged tiles only: no register tile, no
  // packed MXFP4 plane and no fused gate/up dispatch. Ungated latent shapes
  // use their two-projection squared-ReLU form instead.
  if (plan.configuration().ggufTile != MoeGgufTile::Staged ||
      (plan.tileRows() == 8 && gatherChoice(weights, plan).packed))
    throw std::invalid_argument(
        "streamed MoE expert passes take the staged GGUF tile");
  addStreamedGgufExperts(graph, buffers.scratch, weights.blocks(), plan,
                         *streamed);
}

void MoE::addCombine(metal::CommandGraph &graph, const MoeBuffers &buffers,
                     const MoeWeights &weights, const MoePlan &plan) {
  requireBlockPlan(weights, plan);
  const MoeShape shape = plan.shape();
  const MoeLayerGeometry geometry = layerGeometry(weights, shape);
  const uint64_t combineRowBytes =
      uint64_t{plan.rows()} * geometry.outputSize * sizeof(uint16_t);
  if (buffers.residual.sizeBytes() < combineRowBytes ||
      buffers.output.sizeBytes() < combineRowBytes)
    throw std::invalid_argument("MoE combine buffers are smaller than execution shape");
  graph.add(std::string(kMoeCombine),
            {buffers.scratch.expertOutput, buffers.scratch.routeRows,
             buffers.scratch.routingWeights, buffers.residual, buffers.output},
            MoeCombineParams{plan.rows(), geometry.outputSize,
                             shape.routesPerToken()},
            {plan.rows(), (geometry.outputSize + 255) / 256, 1});
}

// Gemma 4's routed block: a bias-free bf16 router over the router-input rows
// (the post-attention residual, normed scale-free with the learned scale and
// hidden^-0.5 by the caller), softmax over all experts, the top-k winners
// renormalized and scaled by per_expert_scale, then the grouped GeGLU expert
// tiles — the shared expert runs beside this as dense projections, not a
// route. `residual` adds into the combine; the caller binds its zero rows so
// `output` holds the routed sum alone (it is post-normed before it joins the
// residual).
void MoE::addGemma(metal::CommandGraph &graph, const MoeBuffers &buffers,
                   const GemmaMoeWeights &weights, const MoePlan &plan) {
  const MoeShape shape = plan.shape();
  if (!shape.valid() || shape.sharedExpert ||
      shape.weightLayout != WeightLayout::Affine64)
    throw std::invalid_argument("invalid Gemma MoE shape");
  const uint32_t rows = plan.rows();
  const uint32_t tiles = plan.maximumTiles();
  const uint32_t tileRows = plan.tileRows();
  const MoeScratch &scratch = buffers.scratch;
  const metal::MetalBuffer routerInput =
      buffers.routerInput ? buffers.routerInput : buffers.input;
  if (!routerInput || !buffers.input || !buffers.residual || !buffers.output ||
      !weights.routerWeights || !weights.perExpertScale ||
      weights.routerWeights.sizeBytes() <
          uint64_t{shape.experts} * shape.hiddenSize * sizeof(uint16_t) ||
      weights.perExpertScale.sizeBytes() <
          uint64_t{shape.experts} * sizeof(float) ||
      !matches(weights.expertGate, shape.experts,
               shape.expertIntermediateSize, shape.hiddenSize) ||
      !matches(weights.expertUp, shape.experts,
               shape.expertIntermediateSize, shape.hiddenSize) ||
      !matches(weights.expertDown, shape.experts, shape.hiddenSize,
               shape.expertIntermediateSize))
    throw std::invalid_argument("Gemma MoE weights do not match execution shape");
  const MoeRouteParams routeParams{rows, shape.hiddenSize, shape.experts,
                                   shape.expertsPerToken, 0,
                                   shape.expertWeightScale};
  // fp32 scores of every expert, parked in groupedInput until the select
  // reads them.
  // Canvas plans take the staged+vectorized score tile (measured 262 ->
  // 142 us on the 256x2816x128 router; the four-row variant's staging
  // costed more occupancy than its weight reuse saved).
  // moe_route_scores_gemma_vec stages its row (8 KB covers hidden 4096);
  // larger hidden falls back to the strided kernel.
  const bool canvasRoute =
      plan.phase() == MoePhase::Canvas && shape.hiddenSize <= 4096;
  graph.add(std::string(canvasRoute ? kMoeRouteScoresGemmaVec
                        : kMoeRouteScoresGemma),
            {routerInput, weights.routerWeights, scratch.groupedInput},
            routeParams, {rows, shape.experts / 8, 1});
  graph.add(std::string(kMoeRouteSelectGemma),
            {scratch.groupedInput, weights.perExpertScale,
             scratch.selectedExperts, scratch.routingWeights},
            routeParams, {rows, 1, 1}, {256, 1, 1});
  const uint32_t stats = statsEnabled() ? ++statsSequence() : 0;
  const MoeGroupParams groupParams{rows, shape.expertsPerToken, tileRows,
                                   shape.experts, 0, stats, 0};
  graph.add(std::string(kMoeGroupRoutes),
            {scratch.selectedExperts, scratch.tileDescriptors,
             scratch.tileCount, scratch.groupedRoutes, scratch.routeRows},
            groupParams, {1, 1, 1}, {1024, 1, 1});
  const uint32_t routesPerRow = shape.routesPerToken();
  const MoeExpertParams gate{shape.hiddenSize, shape.expertIntermediateSize,
                             shape.experts, routesPerRow, 0,
                             weights.expertGate.expertStrideBytes,
                             weights.expertGate.expertStrideBytes};
  const MoeExpertParams up{shape.hiddenSize, shape.expertIntermediateSize,
                           shape.experts, routesPerRow, 0,
                           weights.expertUp.expertStrideBytes,
                           weights.expertUp.expertStrideBytes};
  const MoeExpertParams down{shape.expertIntermediateSize, shape.hiddenSize,
                             shape.experts, routesPerRow, 0,
                             weights.expertDown.expertStrideBytes,
                             weights.expertDown.expertStrideBytes};
  if (plan.splitExperts()) {
    // The indirect tiles read each grouped row's input through
    // grouped_routes; the gelu up pass folds the GeGLU into its stores. No
    // tile ever carries the shared expert id, so its slab slots bind the
    // routed slabs.
    const bool m16 = plan.tileRows() == 16;
    graph.add(std::string(m16 ? kPrefillMoeExpertQ4N256IndirectM16
                              : kPrefillMoeExpertQ4N256IndirectM32),
              {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, weights.expertGate.packed,
               weights.expertGate.packed, scratch.expertOutput},
              gate, {shape.expertIntermediateSize / 256, tiles, 1});
    graph.add(std::string(m16 ? kPrefillMoeExpertQ4N256UpGeluIndirectM16
                              : kPrefillMoeExpertQ4N256UpGeluIndirectM32),
              {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, weights.expertUp.packed,
               weights.expertUp.packed, scratch.expertOutput,
               scratch.expertIntermediate},
              up, {shape.expertIntermediateSize / 256, tiles, 1});
    graph.add(std::string(m16 ? kPrefillMoeExpertQ4N256M16
                              : kPrefillMoeExpertQ4N256M32),
              {scratch.expertIntermediate, scratch.tileDescriptors,
               scratch.tileCount, weights.expertDown.packed,
               weights.expertDown.packed, scratch.expertOutput},
              down, {shape.hiddenSize / 256, tiles, 1});
  } else {
    graph.add(std::string(kMoeGatherRows),
              {buffers.input, scratch.groupedRoutes, scratch.tileDescriptors,
               scratch.tileCount, scratch.groupedInput},
              MoeGatherParams{tileRows, shape.hiddenSize, routesPerRow},
              {tiles, shape.hiddenSize / 256, 1});
    const bool four =
        plan.configuration().m8Simdgroups == MoeExpertSimdgroups::Four;
    const MoeExpertParams gateUp{shape.hiddenSize, shape.expertIntermediateSize,
                                 shape.experts, routesPerRow, 0,
                                 weights.expertGate.expertStrideBytes,
                                 weights.expertUp.expertStrideBytes};
    graph.add(std::string(four ? kMoeExpertGateUpQ4M8GeluN128Sg4
                   : kMoeExpertGateUpQ4M8Gelu),
              {scratch.groupedInput, scratch.tileDescriptors,
               scratch.tileCount, weights.expertGate.packed,
               weights.expertUp.packed, weights.expertGate.packed,
               weights.expertUp.packed, scratch.expertIntermediate},
              gateUp, {shape.expertIntermediateSize / 128, tiles, 1},
              {four ? 128u : 256u, 1, 1});
    graph.add(std::string(four ? kMoeExpertDownQ4M8N256Sg4 : kMoeExpertDownQ4M8),
              {scratch.expertIntermediate, scratch.tileDescriptors,
               scratch.tileCount, weights.expertDown.packed,
               weights.expertDown.packed, scratch.expertOutput},
              down, {shape.hiddenSize / (four ? 256u : 128u), tiles, 1},
              {four ? 128u : 256u, 1, 1});
  }
  graph.add(std::string(kMoeCombine),
            {scratch.expertOutput, scratch.routeRows, scratch.routingWeights,
             buffers.residual, buffers.output},
            MoeCombineParams{rows, shape.hiddenSize, routesPerRow},
            {rows, shape.hiddenSize / 256, 1});
}

// Prints the stats records since the last call, oldest first. Only records
// a live generation could have written are trusted: the scratch ring is
// never zeroed, so stale bytes must fail the generation bound.
void MoE::logStats(const metal::MetalBuffer &tileCount) {
  static const bool on = tuning().moeStats;
  if (!on || !tileCount ||
      tileCount.sizeBytes() <
          kMoeStatsLogOffset + sizeof(MoeStatsRecord) ||
      !tileCount.contents())
    return;
  const uint32_t slots = static_cast<uint32_t>(
      (tileCount.sizeBytes() - kMoeStatsLogOffset) / sizeof(MoeStatsRecord));
  const auto *records = reinterpret_cast<const MoeStatsRecord *>(
      static_cast<const std::byte *>(tileCount.contents()) +
      kMoeStatsLogOffset);
  static uint32_t printed = 0;
  const uint32_t newest = statsSequence().load(std::memory_order_relaxed);
  std::vector<const MoeStatsRecord *> pending;
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const MoeStatsRecord &record = records[slot];
    if (record.generation > printed && record.generation <= newest &&
        record.rows && record.routed_experts <= MOE_WIDE_EXPERT_SLOTS &&
        record.tiles)
      pending.push_back(&record);
  }
  std::sort(pending.begin(), pending.end(), [](const auto *a, const auto *b) {
    return a->generation < b->generation;
  });
  for (const MoeStatsRecord *record : pending) {
    fprintf(stderr, "moe-stats rows=%u union=%u tiles=%u\n", record->rows,
            record->routed_experts, record->tiles);
    printed = std::max(printed, record->generation);
  }
}

MoePlan MoE::prefillPlan(MoeShape shape, uint32_t rows, MoeConfig config) {
  if (!rows || rows > RICHENGINE_PREFILL_TOKEN_BUDGET)
    throw std::invalid_argument("invalid MoE prefill rows");
  return MoePlan(shape, rows, config, MoePhase::Prefill);
}

MoePlan MoE::canvasPlan(MoeShape shape, uint32_t rows, MoeConfig config) {
  if (!rows || rows > RICHENGINE_PREFILL_TOKEN_BUDGET)
    throw std::invalid_argument("invalid MoE canvas rows");
  return MoePlan(shape, rows, config, MoePhase::Canvas);
}

MoePlan MoE::decodePlan(MoeShape shape, uint32_t lanes, uint32_t verifyRows,
                        MoeConfig config) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid MoE decode batch width");
  if (!verifyRows || verifyRows > RICHENGINE_TREE_VERIFY_NODES ||
      uint64_t{lanes} * verifyRows >
          uint64_t{RICHENGINE_MAXIMUM_BATCH_WIDTH} *
              RICHENGINE_TARGET_VERIFY_ROWS)
    throw std::invalid_argument("invalid MoE decode verify rows");
  MoePlan plan(shape, lanes * verifyRows, config, MoePhase::Decode);
  plan.laneRows_ = verifyRows;
  return plan;
}

} // namespace richengine::ops
