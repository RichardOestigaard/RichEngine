#include "ops/Mamba2.hpp"
#include "ops/KernelNames.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/Mamba2.h"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace richengine::ops {
namespace {

static_assert(offsetof(Mamba2DecodeBatchParams, conv_layer_bytes) == 24);

// The compiled Mamba-2 geometry; Nemotron64 is Nemotron 3.5's 64 x 64 heads,
// 8 groups of 128 states, 6144 conv channels, 10496 packed (10304 logical
// rows padded to the storage tile). Only this shape has compiled variants.
void kernelShape(const Mamba2Shape &shape) {
  if (!shape.valid())
    throw std::invalid_argument("invalid Mamba2 shape");
  const Mamba2Shape nemotron{64, 64, 8, 128, 4, 4096, 6144, 10496,
                             shape.dtMinimum, shape.dtMaximum, shape.core};
  const Mamba2Shape bolt{128, 64, 8, 128, 4, 8192, 10240, 18688,
                         shape.dtMinimum, shape.dtMaximum, shape.core};
  if (!((shape.core == Mamba2Core::Nemotron64 && shape == nemotron) ||
        (shape.core == Mamba2Core::Bolt128 && shape == bolt)))
    throw std::invalid_argument(
        "declared Mamba2 core does not match the shape");
}

// The kernel name infix of a core's compiled variants: Bolt128's entries are
// the base names' "_h128" forms, Nemotron64's unsuffixed.
[[nodiscard]] std::string mamba2Base(std::string_view name, Mamba2Core core) {
  if (core == Mamba2Core::Bolt128) return std::string(name) + "_h128";
  return std::string(name);
}

// The kernel variant loading the norm weights in their stored type: bf16, or
// F32 as a GGUF stores them (_f32). The grouped RMSNorm's epsilon rides the
// dispatch parameters instead of an _e5 name tag, unlike normKernel.
[[nodiscard]] std::string mamba2Kernel(std::string_view name,
                                       const NormWeights &weights,
                                       uint32_t width) {
  if (!weights.buffer || weights.buffer.sizeBytes() < weights.bytes(width))
    throw std::invalid_argument("norm weights are below the width");
  std::string result(name);
  if (weights.float32)
    result += "_f32";
  return result;
}

} // namespace

void Mamba2::addPrefill(metal::CommandGraph &graph,
                        Mamba2PrefillBuffers buffers, Mamba2Shape shape,
                        uint32_t tokens, metal::MetalBuffer sums) {
  if (!tokens)
    throw std::invalid_argument("invalid Mamba2 prefill geometry");
  (void)kernelShape(shape);
  const Mamba2PrefillParams params{tokens, shape.dtMinimum, shape.dtMaximum};
  graph.add(mamba2Base(kPrefillMamba2Prepare, shape.core),
            {buffers.packed, buffers.convolutionWeights, buffers.convolutionIn,
             buffers.convolutionOut, buffers.postConvolution,
             buffers.timeBias, buffers.stepSizes, buffers.convolutionBias},
            params, {uint64_t{tokens} * shape.groups, 1, 1}, {128, 1, 1});
  graph.add(mamba2Base(kPrefillMamba2Scan, shape.core),
            {buffers.postConvolution, buffers.stepSizes, buffers.aWeights,
             buffers.skipWeights, buffers.recurrentIn, buffers.recurrentOut,
             buffers.recurrentRows},
            params,
            {uint64_t{shape.heads} * shape.headDimension /
                 RICHENGINE_GDN_SCAN_STATE_ROWS,
             1, 1},
            {RICHENGINE_GDN_SCAN_THREADS, 1, 1});
  const std::string gate = mamba2Kernel(
      mamba2Base(sums ? kPrefillMamba2GateSums : kPrefillMamba2Gate, shape.core),
      buffers.mixerNorm, shape.innerSize);
  metal::BufferList gateBindings{
      buffers.recurrentRows, buffers.packed, buffers.mixerNorm.buffer,
      buffers.hidden};
  if (sums)
    gateBindings.push_back(sums);
  graph.add(gate, gateBindings,
            Mamba2GateParams{0, buffers.mixerNorm.rmsEpsilon},
            {uint64_t{tokens} * shape.groups, 1, 1}, {256, 1, 1});
}

PreparedInput Mamba2::addDecode(metal::CommandGraph &graph,
                                Mamba2DecodeBuffers buffers, Mamba2Shape shape,
                                uint32_t lanes, uint32_t layer,
                                Mamba2StateStrides state, LinearInput input,
                                std::span<const uint32_t> liveRows,
                                uint32_t verifyStride,
                                const Mamba2TapeLanes *tapeLanes) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH || !state.valid() ||
      !verifyStride || verifyStride > RICHENGINE_TARGET_VERIFY_ROWS ||
      (!liveRows.empty() && liveRows.size() != lanes))
    throw std::invalid_argument("invalid Mamba2 decode geometry");
  (void)kernelShape(shape);
  metal::BufferList bindings{buffers.packed,
                                           buffers.convolutionWeights};
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input, shape.innerSize,
                        lanes * verifyStride);
  const bool folded = tapeLanes && buffers.tape && tapeLanes->layerBytes;
  bindings.reserve(prepare ? 21 : 19);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(),
                  {buffers.mixed, buffers.aWeights, buffers.timeBias,
                   buffers.stepSizes, buffers.skipWeights,
                   buffers.mixerNorm.buffer, buffers.hidden});
  if (prepare)
    bindings.insert(bindings.end(),
                    {buffers.linearScratch.input, buffers.linearScratch.sums});
  if (folded) {
    // The tape binds at index 20 for every variant: the plain kernel's
    // params sit at 17, so two unused but real buffers fill 18 and 19.
    if (!prepare)
      bindings.insert(bindings.end(), {buffers.hidden, buffers.hidden});
    bindings.push_back(buffers.tape);
  }
  // The conv bias binds at 21 past the params slot (17 plain, 19 with a
  // linear-input table) and the tape at 20; fillers keep it in place.
  while (bindings.size() < 12 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)
    bindings.push_back(buffers.hidden);
  bindings.push_back(buffers.convolutionBias);
  Mamba2DecodeBatchParams params{folded ? MAMBA2_TAPE_FOLD : 0u,
                                 layer,
                                 shape.dtMinimum,
                                 shape.dtMaximum,
                                 buffers.mixerNorm.rmsEpsilon,
                                 state.convolutionLayerBytes,
                                 state.recurrentLayerBytes,
                                 state.convolutionStateBytes,
                                 {},
                                 verifyStride,
                                 {},
                                 {},
                                 {}};
  for (uint32_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane)
    params.live_rows[lane] =
        lane < liveRows.size()
            ? std::clamp(liveRows[lane], uint32_t{1}, verifyStride)
            : verifyStride;
  if (folded) {
    for (uint32_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane) {
      params.pending_tape[lane] =
          tapeLanes->pending[lane] + uint64_t{layer} * tapeLanes->layerBytes;
      params.step_tape[lane] =
          tapeLanes->step[lane] + uint64_t{layer} * tapeLanes->layerBytes;
      params.pending_rows[lane] =
          lane < lanes ? tapeLanes->rows[lane] : 0;
    }
  }
  if (shape.core == Mamba2Core::Bolt128) {
    if (!buffers.decayValues ||
        buffers.decayValues.sizeBytes() <
            uint64_t{lanes} * verifyStride * shape.heads * sizeof(float))
      throw std::invalid_argument("Mamba2 decay values are below the width");
    // Bolt's fused scan keeps only groups x lanes threadgroups in flight and
    // walks each group's 1024 (head, dim) rows in one threadgroup. Split the
    // row-independent recurrence into sixteen-row tiles instead: prepare and
    // gate keep their group grids, while the scan dispatches 64 tiles per
    // group. Lightning keeps the fused kernels below bit for bit.
    constexpr uint32_t scanRowsPerThreadgroup = 16;
    const metal::MetalBuffer tapeBinding =
        folded ? buffers.tape : buffers.hidden;

    metal::BufferList prepareBindings{buffers.packed,
                                                    buffers.convolutionWeights};
    appendLaneBindings(prepareBindings, buffers.currentStates,
                       buffers.nextStates);
    prepareBindings.insert(prepareBindings.end(),
                           {buffers.mixed, buffers.aWeights, buffers.timeBias,
                            buffers.stepSizes, buffers.decayValues,
                            buffers.skipWeights, tapeBinding,
                            buffers.convolutionBias});
    graph.addParamsAt(mamba2Base(kVerifyMamba2Prepare, shape.core),
                      std::move(prepareBindings), params,
                      8 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
                      {shape.groups, lanes, 1});

    metal::BufferList scanBindings;
    scanBindings.reserve(15);
    appendLaneBindings(scanBindings, buffers.currentStates,
                       buffers.nextStates);
    scanBindings.insert(scanBindings.end(),
                        {buffers.mixed, buffers.aWeights, buffers.stepSizes,
                         buffers.decayValues, buffers.skipWeights,
                         buffers.hidden, tapeBinding});
    graph.addParamsAt(mamba2Base(kVerifyMamba2Scan, shape.core),
                      std::move(scanBindings), params,
                      6 + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
                      {shape.groupWidth() / scanRowsPerThreadgroup, lanes,
                       shape.groups});

    metal::BufferList gateBindings{
        buffers.packed, buffers.mixerNorm.buffer, buffers.hidden};
    if (prepare)
      gateBindings.insert(gateBindings.end(),
                          {buffers.linearScratch.input,
                           buffers.linearScratch.sums});
    const std::string gateName =
        mamba2Base(kVerifyMamba2Gate, shape.core) + tableSuffix(input);
    graph.addParamsAt(
        mamba2Kernel(gateName, buffers.mixerNorm, shape.innerSize),
        std::move(gateBindings), params, prepare ? 5u : 3u,
        {shape.groups, lanes, 1});
    if (!prepare)
      return {};
    return {buffers.hidden, input};
  }

  const std::string name =
      mamba2Base(kVerifyMamba2Fused, shape.core) + tableSuffix(input);
  const std::string kernel_name =
      mamba2Kernel(name, buffers.mixerNorm, shape.innerSize);
  // Every variant takes the params-through-binding-list form: the conv
  // bias's slot at 21 sits past params either way.
  graph.addParamsAt(kernel_name, std::move(bindings), params,
                    prepare ? 11u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH
                            : 9u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
                    {shape.groups, lanes, 1});
  if (!prepare)
    return {};
  return {buffers.hidden, input};
}

PreparedInput Mamba2::addDecodeTree(metal::CommandGraph &graph,
                                    Mamba2DecodeBuffers buffers,
                                    metal::MetalBuffer treeNodes,
                                    metal::MetalBuffer treeCounts,
                                    Mamba2Shape shape, uint32_t lanes,
                                    uint32_t layer, Mamba2StateStrides state,
                                    LinearInput input) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH || !state.valid() ||
      !treeNodes || !treeCounts)
    throw std::invalid_argument("invalid Mamba2 tree decode geometry");
  (void)kernelShape(shape);
  metal::BufferList bindings{buffers.packed,
                                           buffers.convolutionWeights};
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input, shape.innerSize,
                        lanes * RICHENGINE_TREE_VERIFY_NODES);
  bindings.reserve(prepare ? 22 : 20);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(),
                  {buffers.mixed, buffers.aWeights, buffers.timeBias,
                   buffers.stepSizes, buffers.skipWeights,
                   buffers.mixerNorm.buffer, buffers.hidden, treeNodes,
                   treeCounts});
  if (prepare)
    bindings.insert(bindings.end(),
                    {buffers.linearScratch.input, buffers.linearScratch.sums});
  // The conv bias binds past the params slot (19 plain, 21 with a
  // linear-input table), like the chain kernel's slot at 21.
  bindings.push_back(buffers.convolutionBias);
  Mamba2DecodeBatchParams params{0u,
                                 layer,
                                 shape.dtMinimum,
                                 shape.dtMaximum,
                                 buffers.mixerNorm.rmsEpsilon,
                                 state.convolutionLayerBytes,
                                 state.recurrentLayerBytes,
                                 state.convolutionStateBytes,
                                 {},
                                 RICHENGINE_TARGET_VERIFY_ROWS,
                                 {},
                                 {},
                                 {}};
  for (uint32_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane)
    params.live_rows[lane] = RICHENGINE_TARGET_VERIFY_ROWS;
  const std::string name =
      mamba2Base(kVerifyTreeMamba2Fused, shape.core) + tableSuffix(input);
  const std::string kernel_name =
      mamba2Kernel(name, buffers.mixerNorm, shape.innerSize);
  graph.addParamsAt(kernel_name, std::move(bindings), params,
                    prepare ? 13u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH
                            : 11u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
                    {shape.groups, lanes, 1});
  if (!prepare)
    return {};
  return {buffers.hidden, input};
}

void Mamba2::addCommit(metal::CommandGraph &graph, Mamba2CommitBuffers buffers,
                       Mamba2Shape shape, uint32_t layers, uint32_t lanes,
                       Mamba2StateStrides state, uint32_t verifyStride) {
  if (!layers || !lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      !state.valid() || !verifyStride)
    throw std::invalid_argument("invalid Mamba2 commit geometry");
  (void)kernelShape(shape);
  metal::BufferList bindings{
      buffers.packed, buffers.mixed, buffers.stepSizes, buffers.aWeights};
  bindings.reserve(13);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.push_back(buffers.retainedCounts);
  const Mamba2BatchCommitParams params{state.convolutionLayerBytes,
                                       state.recurrentLayerBytes,
                                       state.convolutionStateBytes,
                                       verifyStride};
  // Static parameters and arena/state buffers: replayable. The current/next
  // state swap alternates between the span cache's two slots.
  graph.beginBakedSpan();
  graph.add(mamba2Base(kVerifyMamba2Commit, shape.core), std::move(bindings), params,
            {shape.groups, layers, lanes});
  graph.endBakedSpan();
}

void Mamba2::addCommitTree(metal::CommandGraph &graph,
                           Mamba2CommitBuffers buffers,
                           metal::MetalBuffer retainedPath, Mamba2Shape shape,
                           uint32_t layers, uint32_t lanes,
                           Mamba2StateStrides state) {
  if (!layers || !lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      !state.valid() || !retainedPath)
    throw std::invalid_argument("invalid Mamba2 tree commit geometry");
  (void)kernelShape(shape);
  metal::BufferList bindings{
      buffers.packed, buffers.mixed, buffers.stepSizes, buffers.aWeights};
  bindings.reserve(14);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(), {buffers.retainedCounts, retainedPath});
  const Mamba2BatchCommitParams params{state.convolutionLayerBytes,
                                       state.recurrentLayerBytes,
                                       state.convolutionStateBytes,
                                       RICHENGINE_TARGET_VERIFY_ROWS};
  graph.beginBakedSpan();
  graph.add(mamba2Base(kVerifyMamba2CommitTree, shape.core),
            std::move(bindings), params, {shape.groups, layers, lanes});
  graph.endBakedSpan();
}

} // namespace richengine::ops
