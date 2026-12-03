#include "ops/GDN.hpp"
#include "Tuning.hpp"
#include "ModelPolicy.hpp"
#include "ops/KernelNames.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace richengine::ops {
namespace {

static_assert(offsetof(GDNDecodeBatchParams, conv_layer_bytes) == 8);

enum class KernelLayout : uint8_t { Value48, Value32 };

[[nodiscard]] KernelLayout kernelShape(const GdnShape &shape) {
  if (!shape.valid())
    throw std::invalid_argument("invalid GDN shape");
  switch (shape.core) {
  case GdnCore::Value48:
    if (shape == GdnShape{16, 48, 128, 10240, 16640, shape.core})
      return KernelLayout::Value48;
    break;
  case GdnCore::Value32:
    if (shape == GdnShape{16, 32, 128, 8192, 12544, shape.core})
      return KernelLayout::Value32;
    break;
  case GdnCore::Unspecified:
    break;
  }
  throw std::invalid_argument("declared GDN core does not match the shape");
}

[[nodiscard]] const char *kernelName(KernelLayout shape,
                                     const char *value48,
                                     const char *value32) noexcept {
  return shape == KernelLayout::Value48 ? value48 : value32;
}

// RICHENGINE_GDN_CHUNKED selects the WY/UT scan's chunk factor (32/64/128).
[[nodiscard]] uint32_t gdnChunkFactor() {
  const uint32_t parsed = model::modelPolicy().gdnChunked;
  return parsed == 32 || parsed == 64 || parsed == 128 ? parsed : 0;
}

// Scratch floats per (value head, chunk) slot; must match
// gdn_chunk_stride<C>() in prefill/gdn_chunked.metal.
[[nodiscard]] constexpr uint64_t gdnChunkStride(uint32_t factor) {
  return 4 * uint64_t{factor} * factor + uint64_t{factor} * factor / 2 +
         386 * uint64_t{factor} + 8;
}

} // namespace

uint64_t GDN::chunkScratchFloats(const GdnShape &shape, uint32_t tokens,
                                 uint32_t factor) {
  if (!factor)
    return 0;
  const uint64_t chunks = (tokens + factor - 1) / factor;
  return uint64_t{shape.valueHeads} * chunks * gdnChunkStride(factor);
}

void GDN::addPrefill(metal::CommandGraph &graph, GdnPrefillBuffers buffers,
                     GdnShape shape, uint32_t tokens, GdnHeadOrder order,
                     metal::MetalBuffer sums, uint32_t flags) {
  if (!tokens)
    throw std::invalid_argument("invalid GDN prefill geometry");
  const KernelLayout kernel = kernelShape(shape);
  const std::string gate =
      normKernel(kernelName(kernel,
                            (sums ? kPrefillGdnGateSums : kPrefillGdnGate).data(),
                            (sums ? kPrefillGdnGateSumsVh32 : kPrefillGdnGateVh32).data()),
                 buffers.mixerNorm, shape.headDimension);
  const GDNPrefillParams params{tokens};
  graph.add(kernelName(kernel, kPrefillGdnPrepare.data(),
                       kPrefillGdnPrepareVh32.data()),
            {buffers.packed, buffers.convolutionWeights,
             buffers.convolutionIn, buffers.convolutionOut, buffers.queries,
             buffers.keys, buffers.values, buffers.decayWeights,
             buffers.timeBias, buffers.decay, buffers.beta},
            params, {uint64_t{tokens} * shape.keyHeads, 1, 1},
            {shape.headDimension, 1, 1});
  const uint32_t chunk = buffers.chunkScratch ? gdnChunkFactor() : 0;
  if (chunk) {
    const GDNChunkedParams chunked{tokens, shape.keyHeads, shape.valueHeads,
                                   (tokens + chunk - 1) / chunk};
    const metal::BufferList bindings{
        buffers.queries,      buffers.keys,       buffers.values,
        buffers.decay,        buffers.beta,       buffers.recurrentIn,
        buffers.recurrentOut, buffers.recurrentRows, buffers.chunkScratch};
    const std::string suffix = "_c" + std::to_string(chunk);
    graph.add(std::string(kGdnChunkedPrep) + suffix, bindings, chunked,
              {uint64_t{shape.valueHeads} * chunked.chunks, 1, 1},
              {128, 1, 1});
    graph.add(std::string(kGdnChunkedScan) + suffix, bindings, chunked,
              {uint64_t{shape.valueHeads} * (shape.headDimension / 16), 1, 1},
              {128, 1, 1});
  } else {
    graph.add(kernelName(kernel, kPrefillGdnScan.data(),
                         kPrefillGdnScanVh32.data()),
              {buffers.queries, buffers.keys, buffers.values, buffers.decay,
               buffers.beta, buffers.recurrentIn, buffers.recurrentOut,
               buffers.recurrentRows},
              params,
              {uint64_t{shape.valueHeads} * shape.headDimension /
                   RICHENGINE_GDN_SCAN_STATE_ROWS,
               1, 1},
              {RICHENGINE_GDN_SCAN_THREADS, 1, 1});
  }
  metal::BufferList gateBindings{buffers.recurrentRows, buffers.packed,
                                                buffers.mixerNorm.buffer, buffers.hidden};
  if (sums) gateBindings.push_back(sums);
  graph.add(gate, gateBindings,
            GDNGatePrefillParams{flags | (order == GdnHeadOrder::Tiled
                                              ? GDN_TILED_HEADS
                                              : 0u)},
            {uint64_t{tokens} * shape.valueHeads, 1, 1}, {128, 1, 1});
}

PreparedInput GDN::addDecode(metal::CommandGraph &graph, GdnDecodeBuffers buffers,
                             GdnShape shape, uint32_t lanes, uint32_t layer,
                             GdnStateStrides state, GdnHeadOrder order, LinearInput input,
                             std::span<const uint32_t> liveRows,
                             uint32_t verifyStride,
                             const GdnTapeLanes *tapeLanes, uint32_t flags) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH || !state.valid() ||
      !verifyStride || verifyStride > RICHENGINE_TARGET_VERIFY_ROWS ||
      (!liveRows.empty() && liveRows.size() != lanes))
    throw std::invalid_argument("invalid GDN decode geometry");
  const KernelLayout kernel = kernelShape(shape);
  metal::BufferList bindings{buffers.packed,
                                           buffers.convolutionWeights};
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input, shape.valueHeads * shape.headDimension,
                        lanes * verifyStride);
  const bool folded = tapeLanes && buffers.tape && tapeLanes->layerBytes;
  bindings.reserve(prepare ? 21 : 19);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(),
                  {buffers.mixed, buffers.decayWeights, buffers.timeBias,
                   buffers.decay, buffers.beta, buffers.mixerNorm.buffer,
                   buffers.hidden});
  if (prepare)
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  if (folded) {
    // The tape binds at index 20 for every variant: the plain kernel's
    // params sit at 17, so two unused but real buffers fill 18 and 19.
    if (!prepare)
      bindings.insert(bindings.end(), {buffers.hidden, buffers.hidden});
    bindings.push_back(buffers.tape);
  }
  GDNDecodeBatchParams params{flags | (order == GdnHeadOrder::Tiled
                                           ? GDN_TILED_HEADS
                                           : 0u) |
                                  (folded ? GDN_TAPE_FOLD : 0u),
                              layer,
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
  const std::string name = std::string(kVerifyGdnFused) + tableSuffix(input) + kernelName(kernel, "", "_vh32");
  const std::string kernel_name = normKernel(name, buffers.mixerNorm, shape.headDimension);
  if (folded)
    graph.addParamsAt(kernel_name, std::move(bindings), params,
                      prepare ? 11u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH
                              : 9u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
                      {shape.valueHeads, lanes, 1});
  else
    graph.add(kernel_name, std::move(bindings), params,
              {shape.valueHeads, lanes, 1});
  if (!prepare) return {};
  return {buffers.hidden, input};
}

void GDN::addDecodeScan(metal::CommandGraph &graph, GdnDecodeBuffers buffers,
                        metal::MetalBuffer tail, GdnShape shape,
                        uint32_t lanes, uint32_t layer, GdnStateStrides state,
                        GdnHeadOrder order, std::span<const uint32_t> liveRows,
                        uint32_t verifyStride, const GdnTapeLanes *tapeLanes,
                        uint32_t flags) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH || !state.valid() ||
      !verifyStride || verifyStride > RICHENGINE_TARGET_VERIFY_ROWS ||
      (!liveRows.empty() && liveRows.size() != lanes) || !tail)
    throw std::invalid_argument("invalid GDN decode geometry");
  const KernelLayout kernel = kernelShape(shape);
  const bool folded = tapeLanes && buffers.tape && tapeLanes->layerBytes;
  // conv rows at buffer 0, the a/b tail at 1, then the fused kernel's state
  // and operand bindings; the params sit at 17 and an unfolded dispatch
  // leaves the tape at 18 unbound — the shared argument table's stale
  // address there is harmless only because the kernel gates tape access on
  // GDN_TAPE_FOLD.
  metal::BufferList bindings{buffers.packed, std::move(tail),
                                           buffers.convolutionWeights};
  bindings.reserve(18);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(),
                  {buffers.mixed, buffers.decayWeights, buffers.timeBias,
                   buffers.decay, buffers.beta, buffers.hidden});
  if (folded)
    bindings.push_back(buffers.tape);
  GDNDecodeBatchParams params{flags | (order == GdnHeadOrder::Tiled
                                           ? GDN_TILED_HEADS
                                           : 0u) |
                                  (folded ? GDN_TAPE_FOLD : 0u),
                              layer,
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
  graph.addParamsAt(std::string(kVerifyGdnFusedSplit) +
                        kernelName(kernel, "", "_vh32"),
                    std::move(bindings), params,
                    9u + 2 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
                    {shape.valueHeads, lanes, 1});
}

PreparedInput GDN::addDecodeGate(metal::CommandGraph &graph,
                                 metal::MetalBuffer z,
                                 GdnDecodeBuffers buffers, GdnShape shape,
                                 uint32_t lanes, uint32_t verifyStride,
                                 GdnHeadOrder order, LinearInput input,
                                 uint32_t flags) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      !verifyStride || verifyStride > RICHENGINE_TARGET_VERIFY_ROWS || !z)
    throw std::invalid_argument("invalid GDN gate geometry");
  const KernelLayout kernel = kernelShape(shape);
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input,
                        shape.valueHeads * shape.headDimension,
                        lanes * verifyStride);
  const GDNGateParams params{flags | (order == GdnHeadOrder::Tiled
                                        ? GDN_TILED_HEADS
                                        : 0u),
                            verifyStride};
  const std::string name =
      std::string(kGdnGateApply) + tableSuffix(input) +
      kernelName(kernel, "", "_vh32");
  const std::string kernel_name =
      normKernel(name, buffers.mixerNorm, shape.headDimension);
  if (prepare) {
    graph.add(kernel_name,
              {std::move(z), buffers.hidden, buffers.mixerNorm.buffer,
               buffers.linearScratch.input, buffers.linearScratch.sums},
              params, {shape.valueHeads, lanes, 1});
  } else {
    graph.add(kernel_name,
              {std::move(z), buffers.hidden, buffers.mixerNorm.buffer},
              params, {shape.valueHeads, lanes, 1});
  }
  if (!prepare) return {};
  return {buffers.hidden, input};
}

PreparedInput GDN::addDecodeTree(metal::CommandGraph &graph,
                                 GdnDecodeBuffers buffers,
                                 metal::MetalBuffer treeNodes,
                                 metal::MetalBuffer treeCounts, GdnShape shape,
                                 uint32_t lanes, uint32_t layer,
                                 GdnStateStrides state, GdnHeadOrder order,
                                 LinearInput input, uint32_t flags) {
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH || !state.valid() ||
      !treeNodes || !treeCounts)
    throw std::invalid_argument("invalid GDN tree decode geometry");
  const KernelLayout kernel = kernelShape(shape);
  metal::BufferList bindings{buffers.packed,
                                           buffers.convolutionWeights};
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input, shape.valueHeads * shape.headDimension,
                        lanes * RICHENGINE_TREE_VERIFY_NODES);
  bindings.reserve(prepare ? 21 : 19);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(),
                  {buffers.mixed, buffers.decayWeights, buffers.timeBias,
                   buffers.decay, buffers.beta, buffers.mixerNorm.buffer,
                   buffers.hidden, treeNodes, treeCounts});
  if (prepare)
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  GDNDecodeBatchParams params{flags | (order == GdnHeadOrder::Tiled
                                           ? GDN_TILED_HEADS
                                           : 0u),
                              layer,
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
  const std::string name = std::string(kVerifyTreeGdnFused) + tableSuffix(input) + kernelName(kernel, "", "_vh32");
  graph.add(normKernel(name, buffers.mixerNorm, shape.headDimension), std::move(bindings), params,
            {shape.valueHeads, lanes, 1});
  if (!prepare) return {};
  return {buffers.hidden, input};
}

void GDN::addCommit(metal::CommandGraph &graph, GdnCommitBuffers buffers,
                    GdnShape shape, uint32_t layers, uint32_t lanes,
                    GdnStateStrides state, uint32_t verifyStride,
                    bool convCarved) {
  if (!layers || !lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      !state.valid() || !verifyStride)
    throw std::invalid_argument("invalid GDN commit geometry");
  const KernelLayout kernel = kernelShape(shape);
  metal::BufferList bindings{
      buffers.packed, buffers.mixed, buffers.decay, buffers.beta};
  bindings.reserve(13);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.push_back(buffers.retainedCounts);
  const GDNBatchCommitParams params{state.convolutionLayerBytes,
                                    state.recurrentLayerBytes,
                                    state.convolutionStateBytes,
                                    verifyStride};
  // Static parameters and arena/state buffers: replayable. The current/next
  // state swap alternates between the span cache's two slots.
  graph.beginBakedSpan();
  graph.add(kernelName(kernel,
                       convCarved ? kVerifyGdnCommitSplit.data()
                                  : kVerifyGdnCommit.data(),
                       convCarved ? kVerifyGdnCommitSplitVh32.data()
                                  : kVerifyGdnCommitVh32.data()),
            std::move(bindings), params,
            {shape.valueHeads, layers, lanes});
  graph.endBakedSpan();
}

void GDN::addCommitTree(metal::CommandGraph &graph, GdnCommitBuffers buffers,
                        metal::MetalBuffer retainedPath, GdnShape shape,
                        uint32_t layers, uint32_t lanes,
                        GdnStateStrides state) {
  if (!layers || !lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      !state.valid() || !retainedPath)
    throw std::invalid_argument("invalid GDN tree commit geometry");
  const KernelLayout kernel = kernelShape(shape);
  metal::BufferList bindings{
      buffers.packed, buffers.mixed, buffers.decay, buffers.beta};
  bindings.reserve(14);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(), {buffers.retainedCounts, retainedPath});
  const GDNBatchCommitParams params{state.convolutionLayerBytes,
                                    state.recurrentLayerBytes,
                                    state.convolutionStateBytes,
                                    RICHENGINE_TARGET_VERIFY_ROWS};
  graph.beginBakedSpan();
  graph.add(kernelName(kernel, kVerifyGdnCommitTree.data(),
                       kVerifyGdnCommitTreeVh32.data()),
            std::move(bindings), params,
            {shape.valueHeads, layers, lanes});
  graph.endBakedSpan();
}

} // namespace richengine::ops
