#include "ops/DraftAttention.hpp"

#include "Tuning.hpp"
#include "ModelPolicy.hpp"

#include "metal/abi/DraftAttention.h"
#include "metal/abi/StepPack.h"
#include "ops/KernelNames.hpp"
#include "ops/LaneBindings.hpp"
#include "ops/draft_cores/DraftCores.hpp"

#include <algorithm>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace richengine::ops {
namespace {

constexpr uint32_t kMaximumLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kRows = RICHENGINE_DRAFT_QUERY_ROWS;
// A draft attention threadgroup covers M block rows per KV head; query
constexpr uint32_t kWindow = RICHENGINE_DRAFT_SLIDING_WINDOW;
constexpr uint32_t kThreads = metal::CommandGraph::kDefaultThreads;
// Each split leaves an (queries-per-KV-head x Rows) x (headDim + max + sum)
// fp32 partial behind the grouped queries. The count is the env's draft
// split override (Tuning.hpp) — the kernels read the same snapshot's value
// through their function constant, so workspace, dispatch and shader agree.
inline uint32_t splits() { return model::modelPolicy().draftAttentionSplits; }

// The split partial block of one (lane, KV head, split): M = grouped query
// rows (the head's query heads times the block rows), D = head dimension.
uint64_t partialFloats(DraftAttentionShape shape) {
  return uint64_t{shape.queryHeads / shape.kvHeads} * kRows *
         (shape.headDimension + 2);
}

// Dispatch width of one surrounding phase per lane: one 256-thread group per
// 256 elements and at least one group per whole-group task.
uint32_t phaseGroups(uint64_t elements, uint32_t tasks = 0) {
  return static_cast<uint32_t>(
      std::max<uint64_t>((elements + kThreads - 1) / kThreads, tasks));
}

void requireBuffer(const metal::MetalBuffer &buffer, uint64_t bytes) {
  if (!buffer || buffer.sizeBytes() < bytes)
    throw std::invalid_argument("draft attention buffer is below plan size");
}

// The grouped query rows alone, without the split partials behind them.
uint64_t queryRowsBytes(const DraftAttentionPlan &plan) {
  return uint64_t{plan.lanes()} * plan.rows() * plan.shape().attentionSize * 2;
}

// One lane's keys, or values, of one layer: the kernels place a position in
// slot position % kWindow of each KV head's ring.
uint64_t ringBytes(DraftAttentionShape shape) {
  return uint64_t{shape.kvHeads} * kWindow * shape.headDimension * 2;
}

// What the context writers read for `rows` rows: the key and value rows,
// the key norm and the rows' RoPE tables (kernels/common/draft_context_kv.h).
void requireContextInputs(const metal::MetalBuffer &contextKv,
                          const metal::MetalBuffer &keyNorm,
                          const metal::MetalBuffer &ropeCos,
                          const metal::MetalBuffer &ropeSin, uint64_t rows,
                          DraftAttentionShape shape) {
  requireBuffer(contextKv, rows * (shape.qkvSize - shape.attentionSize) * 2);
  requireBuffer(keyNorm, uint64_t{shape.headDimension} * 2);
  const uint64_t ropeBytes = rows * shape.headDimension / 2 * 4;
  requireBuffer(ropeCos, ropeBytes);
  requireBuffer(ropeSin, ropeBytes);
}

void requireLanes(uint32_t lanes) {
  if (!lanes || lanes > kMaximumLanes)
    throw std::invalid_argument("invalid draft batch width");
}

using HeadKernel = DraftHeadCore;
using KernelLayout = DraftContextCore;

// The maker's declared bindings (DraftAttentionShape.headCore/contextCore)
// select the compiled kernels; each case checks the shape carries the
// geometry the core was compiled for, so a descriptor field drift fails
// here rather than dispatching mismatched kernels.
[[nodiscard]] HeadKernel headKernel(DraftAttentionShape shape) {
  switch (shape.headCore) {
  case HeadKernel::Q32K8D128:
    if (shape.queryHeads == 32 && shape.kvHeads == 8 &&
        shape.headDimension == 128 && !shape.ropeInterleaved)
      return HeadKernel::Q32K8D128;
    break;
  case HeadKernel::Q16K2D128:
    if (shape.queryHeads == 16 && shape.kvHeads == 2 &&
        shape.headDimension == 128 && !shape.ropeInterleaved)
      return HeadKernel::Q16K2D128;
    break;
  case HeadKernel::Q32K8D64Interleaved:
    if (shape.queryHeads == 32 && shape.kvHeads == 8 &&
        shape.headDimension == 64 && shape.ropeInterleaved)
      return HeadKernel::Q32K8D64Interleaved;
    break;
  case HeadKernel::Q8K2D256:
    if (shape.queryHeads == 8 && shape.kvHeads == 2 &&
        shape.headDimension == 256 && !shape.ropeInterleaved)
      return HeadKernel::Q8K2D256;
    break;
  case HeadKernel::Q32K2D128:
    if (shape.queryHeads == 32 && shape.kvHeads == 2 &&
        shape.headDimension == 128 && !shape.ropeInterleaved)
      return HeadKernel::Q32K2D128;
    break;
  case HeadKernel::Unspecified:
    break;
  }
  throw std::invalid_argument("declared draft head core does not match the shape");
}

[[nodiscard]] const char *headKernelName(HeadKernel kernel,
                                         std::string_view base) {
  // The kernels of each geometry carry their shape's suffix; the original
  // 32x8x128 instantiations keep the unsuffixed names. Each geometry's
  // base-name table lives with it in ops/draft_cores/.
  switch (kernel) {
  case HeadKernel::Q32K8D128:
    return draftCore32x8x128(base);
  case HeadKernel::Q16K2D128:
    return draftCore16x2x128(base);
  case HeadKernel::Q32K8D64Interleaved:
    return draftCore32x8x64Interleaved(base);
  case HeadKernel::Q8K2D256:
    return draftCore8x2x256(base);
  case HeadKernel::Q32K2D128:
    return draftCore32x2x128(base);
  case HeadKernel::Unspecified:
    break;
  }
  throw std::invalid_argument("unknown draft attention kernel");
}

// The head subtiles each KV group's eight-row block splits into: the
// q32k2 group's sixteen query heads run as two M=64 tiles so the score
// workspace stays under a threadgroup's 32 KB.
[[nodiscard]] uint32_t headSubtiles(HeadKernel kernel) {
  return kernel == HeadKernel::Q32K2D128 ? 2 : 1;
}

[[nodiscard]] KernelLayout kernelShape(DraftAttentionShape shape) {
  static_cast<void>(headKernel(shape));
  // slidingWindow is a horizon, not a kernel shape: it does not select a
  // compiled layout.
  switch (shape.contextCore) {
  case KernelLayout::Hidden5120:
    if (shape.hiddenSize == 5120 && shape.dynamicSize == 1280 &&
        shape.qkvSize == 6144 && shape.attentionSize == 4096 &&
        shape.kvHeads == 8 && shape.headDimension == 128)
      return KernelLayout::Hidden5120;
    break;
  case KernelLayout::Hidden2048:
    // draft_conv_h2048 covers every hidden-2048/dynamic-512 DFlash2 draft:
    // the conv kernel derives its dynamic width from the hidden size alone
    // (Hidden/4), and headKernel() above already dispatched the attention
    // geometry (32x8x128 for Qwen3.6's draft, 16x2x128 for MiniCPM5's).
    if (shape.hiddenSize == 2048 && shape.dynamicSize == 512)
      return KernelLayout::Hidden2048;
    break;
  case KernelLayout::Hidden4096:
    if (shape.hiddenSize == 4096 && shape.dynamicSize == 1024)
      return KernelLayout::Hidden4096;
    break;
  case KernelLayout::Hidden2560:
    // Qwen3.8-Flash-Next's DFlash2 draft: draft_conv_h2560 covers every
    // hidden-2560/dynamic-640 draft; headKernel() already dispatched the
    // 32x8x128 attention geometry.
    if (shape.hiddenSize == 2560 && shape.dynamicSize == 640)
      return KernelLayout::Hidden2560;
    break;
  case KernelLayout::Plain5120:
    if (shape.dynamicSize == 0 && shape.hiddenSize == 5120)
      return KernelLayout::Plain5120;
    break;
  case KernelLayout::Plain4096:
    if (shape.dynamicSize == 0 && shape.hiddenSize == 4096)
      return KernelLayout::Plain4096;
    break;
  case KernelLayout::Plain2816:
    // Gemma 4's DFlash draft: hidden 2816 over the shared 32x8x128 head
    // geometry, so it reuses the plain draft's compiled kernels.
    if (shape.dynamicSize == 0 && shape.hiddenSize == 2816)
      return KernelLayout::Plain2816;
    break;
  case KernelLayout::Plain2048:
    if (shape.dynamicSize == 0 && shape.hiddenSize == 2048)
      return KernelLayout::Plain2048;
    break;
  case KernelLayout::Plain2688:
    // Nemotron-3.5-Lightning's DSpark draft: hidden 2688 over its own
    // 32x2x128 head geometry; no convolutions, like the other plain cores.
    if (shape.dynamicSize == 0 && shape.hiddenSize == 2688)
      return KernelLayout::Plain2688;
    break;
  case KernelLayout::Unspecified:
    break;
  }
  throw std::invalid_argument("declared draft context core does not match the shape");
}

} // namespace

DraftAttentionWorkspace DraftAttentionPlan::workspace() const noexcept {
  const uint64_t rows = uint64_t{lanes_} * kRows;
  const uint64_t kvBytes = rows * shape_.kvHeads * shape_.headDimension * 2;
  const uint64_t partialBytes =
      uint64_t{lanes_} * shape_.kvHeads * splits() * partialFloats(shape_) *
          4;
  return {rows * shape_.hiddenSize * 2, rows * shape_.qkvSize * 2,
          rows * shape_.attentionSize * 2 + partialBytes, kvBytes, kvBytes};
}

DraftAttentionPlan DraftAttention::plan(DraftAttentionShape shape,
                                        uint32_t lanes, uint32_t queryRows) {
  requireLanes(lanes);
  if (!queryRows || queryRows > kRows || queryRows % 8)
    throw std::invalid_argument("invalid draft query rows");
  static_cast<void>(kernelShape(shape));
  return {shape, lanes, queryRows};
}

void DraftAttention::addConvolution(metal::CommandGraph &graph,
                                    DraftConvolutionBuffers buffers,
                                    const DraftAttentionPlan &plan,
                                    DraftConvolutionStage stage) {
  // Every stage has a case, so a new one fails -Wswitch here.
  uint32_t finish = 0;
  switch (stage) {
  case DraftConvolutionStage::Prepare:
    break;
  case DraftConvolutionStage::Residual:
    finish = 1;
    break;
  }
  const auto shape = plan.shape();
  const auto workspace = plan.workspace();
  // Each thread convolves one row's four-channel vector.
  const uint32_t groups = phaseGroups(
      uint64_t{plan.rows()} * (shape.hiddenSize / 4));
  const uint32_t lanes = plan.lanes();
  requireBuffer(buffers.input, workspace.convolutionBytes);
  requireBuffer(buffers.output, workspace.convolutionBytes);
  requireBuffer(buffers.residual, workspace.convolutionBytes);
  requireBuffer(buffers.dynamic,
                uint64_t{lanes} * plan.rows() * shape.dynamicSize * 2);
  requireBuffer(buffers.weights, uint64_t{4} * shape.hiddenSize * 2);
  const KernelLayout kernel = kernelShape(shape);
  const char *name;
  switch (kernel) {
  case KernelLayout::Hidden5120:
    name = kDraftConv.data();
    break;
  case KernelLayout::Hidden2048:
    name = kDraftConvH2048.data();
    break;
  case KernelLayout::Hidden4096:
    name = kDraftConvH4096.data();
    break;
  case KernelLayout::Hidden2560:
    name = kDraftConvH2560.data();
    break;
  default:
    throw std::invalid_argument("a plain draft has no dynamic convolutions");
  }
  const DraftConvBatchParams params{finish, plan.rows()};
  graph.add(name,
            {std::move(buffers.input), std::move(buffers.dynamic),
             std::move(buffers.weights), std::move(buffers.residual),
             std::move(buffers.output)},
            params, {groups, lanes, 1});
}

void DraftAttention::addPrepare(metal::CommandGraph &graph,
                                DraftPrepareBuffers buffers,
                                const DraftAttentionPlan &plan) {
  const auto shape = plan.shape();
  const auto workspace = plan.workspace();
  // The prepare kernel copies one element of the value rows per thread and
  // normalizes one (row, head) per group.
  const uint32_t groups = phaseGroups(
      uint64_t{plan.rows()} * shape.kvHeads * shape.headDimension,
      plan.rows() * (shape.queryHeads + shape.kvHeads));
  const uint32_t lanes = plan.lanes();
  requireBuffer(buffers.qkv, workspace.qkvBytes);
  requireBuffer(buffers.groupedQueries, queryRowsBytes(plan));
  requireBuffer(buffers.queryKeys, workspace.queryKeysBytes);
  requireBuffer(buffers.queryValues, workspace.queryValuesBytes);
  requireBuffer(buffers.queryNorm, uint64_t{shape.headDimension} * 2);
  requireBuffer(buffers.keyNorm, uint64_t{shape.headDimension} * 2);
  const uint64_t ropeBytes = uint64_t{lanes} * kRows * shape.headDimension / 2 * 4;
  requireBuffer(buffers.ropeCos, ropeBytes);
  requireBuffer(buffers.ropeSin, ropeBytes);
  const DraftConvBatchParams params{0, plan.rows()};
  graph.add(headKernelName(headKernel(shape), kDraftAttentionQkv),
            {std::move(buffers.qkv), std::move(buffers.groupedQueries),
             std::move(buffers.queryNorm), std::move(buffers.keyNorm),
             std::move(buffers.ropeCos), std::move(buffers.ropeSin),
             std::move(buffers.queryKeys), std::move(buffers.queryValues)},
            params, {groups, lanes, 1});
}

void DraftAttention::addDecode(
    metal::CommandGraph &graph, DraftDecodeAttentionBuffers buffers,
    std::span<const uint32_t> cacheLengths, const DraftAttentionPlan &plan,
    bool causal, const metal::MetalBuffer &devicePack) {
  const auto shape = plan.shape();
  const auto workspace = plan.workspace();
  const uint32_t lanes = plan.lanes();
  if (cacheLengths.size() != lanes ||
      buffers.persistentKeys.size() != kMaximumLanes ||
      buffers.persistentValues.size() != kMaximumLanes)
    throw std::invalid_argument("invalid draft attention geometry");
  requireBuffer(buffers.groupedQueries, workspace.groupedQueriesBytes);
  requireBuffer(buffers.queryKeys, workspace.queryKeysBytes);
  requireBuffer(buffers.queryValues, workspace.queryValuesBytes);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (cacheLengths[lane] > RICHENGINE_MAXIMUM_CONTEXT_TOKENS)
      throw std::invalid_argument("draft attention cache length exceeds limit");
    requireBuffer(buffers.persistentKeys[lane], ringBytes(shape));
    requireBuffer(buffers.persistentValues[lane], ringBytes(shape));
  }
  const uint32_t window =
      std::max(1u, std::min(shape.slidingWindow, kWindow));
  DraftAttentionBatchParams params{kWindow, window, lanes,
                                   causal ? 1u : 0u, plan.rows(), {},
                                   devicePack ? 1u : 0u,
                                   buffers.attentionSinks ? 1u : 0u};
  std::copy(cacheLengths.begin(), cacheLengths.end(),
            std::begin(params.cache_length));
  metal::BufferList bindings{buffers.groupedQueries};
  bindings.reserve(2 * kMaximumLanes + 4);
  appendLaneBindings(bindings, buffers.persistentKeys,
                     buffers.persistentValues);
  bindings.push_back(buffers.queryKeys);
  bindings.push_back(buffers.queryValues);
  // The split kernels declare the step-pack binding unconditionally; the
  // flag keeps host-known lengths authoritative unless a chained predraft
  // bound its pack.
  bindings.push_back(devicePack ? devicePack : buffers.queryKeys);
  // cache_length changes every step: the payloads are patchable, so an
  // enclosing baked span replays the pair with the lengths rewritten into
  // its parameter arena.
  const HeadKernel kernel = headKernel(shape);
  if (buffers.attentionSinks) {
    // The per-head sink bias binds only on the q32k2 reduce, whose
    // signature carries it; another core's reduce would read it as params.
    if (kernel != HeadKernel::Q32K2D128)
      throw std::invalid_argument(
          "draft attention sinks require the q32k2 head core");
    requireBuffer(buffers.attentionSinks, uint64_t{shape.queryHeads} * 2);
  }
  const uint32_t rowTiles = plan.rows() / 8 * headSubtiles(kernel);
  graph.addPatchable(headKernelName(kernel, kDraftAttentionBf16Split),
                     std::move(bindings), params,
                     {shape.kvHeads * rowTiles, lanes, splits()});
  const char *reduce = headKernelName(kernel, kDraftAttentionBf16Reduce);
  if (kernel == HeadKernel::Q32K2D128) {
    // The sink-capable reduce always binds a second buffer; an empty
    // sinks field rides a dummy binding while the flag clears the term.
    graph.addPatchable(reduce,
                       {buffers.groupedQueries,
                        buffers.attentionSinks ? buffers.attentionSinks
                                               : buffers.queryKeys},
                       params, {shape.kvHeads * rowTiles, lanes, 1});
    return;
  }
  graph.addPatchable(reduce, {buffers.groupedQueries}, params,
                     {shape.kvHeads * rowTiles, lanes, 1});
}

void DraftAttention::addAneInputConversion(
    metal::CommandGraph &graph, DraftAneInputBuffers buffers,
    DraftAttentionShape shape, uint32_t lanes, uint32_t queryRows,
    uint32_t ringModulus, std::span<const uint32_t> cacheLengths) {
  requireLanes(lanes);
  if (cacheLengths.size() != lanes || !queryRows || queryRows > kRows ||
      ringModulus > kWindow || shape.slidingWindow > ringModulus)
    throw std::invalid_argument("invalid draft ANE input conversion geometry");
  const uint64_t rows = uint64_t{lanes} * queryRows;
  const uint32_t embeddedElements =
      static_cast<uint32_t>(rows * shape.hiddenSize);
  const uint32_t ropeElements =
      static_cast<uint32_t>(rows * (shape.headDimension / 2));
  const uint32_t contextElements =
      static_cast<uint32_t>(uint64_t{lanes} * ringModulus);
  const uint32_t blockElements =
      static_cast<uint32_t>(uint64_t{lanes} * queryRows * queryRows);
  requireBuffer(buffers.sourceEmbedded, uint64_t{embeddedElements} * 2);
  requireBuffer(buffers.embedded, uint64_t{embeddedElements} * 2);
  requireBuffer(buffers.sourceRopeCos, uint64_t{ropeElements} * 4);
  requireBuffer(buffers.sourceRopeSin, uint64_t{ropeElements} * 4);
  requireBuffer(buffers.ropeCos, uint64_t{ropeElements} * 2);
  requireBuffer(buffers.ropeSin, uint64_t{ropeElements} * 2);
  requireBuffer(buffers.contextMask, uint64_t{contextElements} * 2);
  requireBuffer(buffers.blockMask, uint64_t{blockElements} * 2);
  if (buffers.devicePack)
    requireBuffer(buffers.devicePack,
                  uint64_t{lanes} * sizeof(DecodeStepPackLane));

  graph.add(std::string(kDraftAneEmbeddedFp16),
            {std::move(buffers.sourceEmbedded), buffers.embedded},
            embeddedElements, {phaseGroups(embeddedElements), 1, 1});
  graph.add(std::string(kDraftAneRopeFp16),
            {std::move(buffers.sourceRopeCos), buffers.ropeCos}, ropeElements,
            {phaseGroups(ropeElements), 1, 1});
  graph.add(std::string(kDraftAneRopeFp16),
            {std::move(buffers.sourceRopeSin), buffers.ropeSin}, ropeElements,
            {phaseGroups(ropeElements), 1, 1});
  graph.add(std::string(kDraftAneZeroFp16), {buffers.blockMask}, blockElements,
            {phaseGroups(blockElements), 1, 1});

  DraftAneMaskParams params{};
  params.ring_modulus = ringModulus;
  params.window = shape.slidingWindow;
  params.lanes = lanes;
  params.device_pack = buffers.devicePack ? 1 : 0;
  std::copy(cacheLengths.begin(), cacheLengths.end(),
            std::begin(params.cache_length));
  graph.add(std::string(kDraftAneContextMask),
            {std::move(buffers.contextMask),
             buffers.devicePack ? std::move(buffers.devicePack)
                                : std::move(buffers.embedded)},
            params, {phaseGroups(contextElements), 1, 1});
}

void DraftAttention::addAneShadowPrefill(
    metal::CommandGraph &graph, metal::MetalBuffer keys,
    metal::MetalBuffer values, metal::MetalBuffer shadowKeys,
    metal::MetalBuffer shadowValues, uint32_t tokens,
    uint32_t startPosition, DraftAttentionShape shape,
    uint32_t shadowModulus) {
  static_cast<void>(kernelShape(shape));
  if (!tokens || !shadowModulus || shadowModulus > kWindow)
    throw std::invalid_argument("invalid draft ANE shadow prefill geometry");
  requireBuffer(keys, ringBytes(shape));
  requireBuffer(values, ringBytes(shape));
  const uint64_t shadowBytes =
      uint64_t{shape.kvHeads} * shadowModulus * shape.headDimension * 2;
  requireBuffer(shadowKeys, shadowBytes);
  requireBuffer(shadowValues, shadowBytes);
  const DraftAneShadowPrefillParams params{tokens, startPosition, shadowModulus};
  graph.add(headKernelName(headKernel(shape), kPrefillDraftAneShadow),
            {std::move(keys), std::move(values), std::move(shadowKeys),
             std::move(shadowValues)},
            params, {uint64_t{tokens} * shape.kvHeads, 1, 1});
}

void DraftAttention::addAneShadowCommit(
    metal::CommandGraph &graph,
    std::span<const metal::MetalBuffer> persistentKeys,
    std::span<const metal::MetalBuffer> persistentValues,
    metal::MetalBuffer shadowKeys, metal::MetalBuffer shadowValues,
    metal::MetalBuffer retainedCounts,
    std::span<const uint32_t> startPositions, DraftAttentionShape shape,
    uint32_t shadowModulus, uint32_t queryRows) {
  const auto lanes = static_cast<uint32_t>(startPositions.size());
  requireLanes(lanes);
  if (!queryRows || queryRows > kRows || queryRows % 8)
    throw std::invalid_argument("invalid draft query rows");
  static_cast<void>(kernelShape(shape));
  if (persistentKeys.size() != kMaximumLanes ||
      persistentValues.size() != kMaximumLanes)
    throw std::invalid_argument("invalid draft ANE shadow commit geometry");
  requireBuffer(retainedCounts, uint64_t{lanes} * sizeof(uint32_t));
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBuffer(persistentKeys[lane], ringBytes(shape));
    requireBuffer(persistentValues[lane], ringBytes(shape));
  }
  if (!shadowModulus || shadowModulus > kWindow)
    throw std::invalid_argument("invalid draft ANE shadow modulus");
  const uint64_t shadowBytes =
      uint64_t{shape.kvHeads} * shadowModulus * shape.headDimension * 2;
  // One layer's packed shadow rows: [lane][head][slot][dim] for keys and
  // [lane][head][dim][slot] for values. The caller passes one layer slice.
  requireBuffer(shadowKeys, uint64_t{lanes} * shadowBytes);
  requireBuffer(shadowValues, uint64_t{lanes} * shadowBytes);
  DraftAneShadowCommitParams params{};
  params.query_rows = queryRows;
  params.shadow_modulus = shadowModulus;
  std::copy(startPositions.begin(), startPositions.end(),
            std::begin(params.start_position));
  metal::BufferList bindings;
  bindings.reserve(2 * kMaximumLanes + 3);
  appendLaneBindings(bindings, persistentKeys, persistentValues);
  bindings.push_back(std::move(shadowKeys));
  bindings.push_back(std::move(shadowValues));
  bindings.push_back(std::move(retainedCounts));
  graph.add(headKernelName(headKernel(shape), kDraftAneShadowCommit),
            std::move(bindings), params,
            {uint64_t{lanes} * queryRows * shape.kvHeads, 1, 1});
}

void DraftAttention::addResidual(metal::CommandGraph &graph,
                                 metal::MetalBuffer input,
                                 metal::MetalBuffer residual,
                                 metal::MetalBuffer output,
                                 const DraftAttentionPlan &plan) {
  const uint64_t elements = uint64_t{plan.rows()} * plan.shape().hiddenSize;
  const uint64_t bytes = uint64_t{plan.lanes()} * elements * 2;
  requireBuffer(input, bytes);
  requireBuffer(residual, bytes);
  requireBuffer(output, bytes);
  graph.add(std::string(kDraftResidualAdd), {std::move(input), std::move(residual), std::move(output)},
            static_cast<uint32_t>(elements),
            {phaseGroups(elements), plan.lanes(), 1});
}

void DraftAttention::addAneShadowRebuild(
    metal::CommandGraph &graph,
    std::span<const metal::MetalBuffer> persistentKeys,
    std::span<const metal::MetalBuffer> persistentValues,
    metal::MetalBuffer shadowKeys, metal::MetalBuffer shadowValues,
    uint32_t lanes, DraftAttentionShape shape, uint32_t shadowModulus) {
  requireLanes(lanes);
  static_cast<void>(kernelShape(shape));
  if (persistentKeys.size() != kMaximumLanes ||
      persistentValues.size() != kMaximumLanes)
    throw std::invalid_argument("invalid draft ANE shadow rebuild geometry");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBuffer(persistentKeys[lane], ringBytes(shape));
    requireBuffer(persistentValues[lane], ringBytes(shape));
  }
  if (shadowModulus != kWindow)
    throw std::invalid_argument("compacted ANE shadows cannot rebuild without lane positions");
  requireBuffer(shadowKeys, uint64_t{lanes} * ringBytes(shape));
  requireBuffer(shadowValues, uint64_t{lanes} * ringBytes(shape));
  const uint32_t elements = static_cast<uint32_t>(ringBytes(shape) / 2);
  const DraftAneShadowRebuildParams params{elements, lanes};
  metal::BufferList bindings;
  bindings.reserve(2 * kMaximumLanes + 2);
  appendLaneBindings(bindings, persistentKeys, persistentValues);
  bindings.push_back(std::move(shadowKeys));
  bindings.push_back(std::move(shadowValues));
  graph.add(std::string(kDraftAneShadowRebuild), std::move(bindings), params,
            {phaseGroups(uint64_t{elements} * lanes), 1, 1});
}

void DraftAttention::addContextPrefill(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin, metal::MetalBuffer keys,
    metal::MetalBuffer values, uint32_t tokens, uint32_t startPosition,
    DraftAttentionShape shape) {
  static_cast<void>(kernelShape(shape));
  if (!tokens)
    throw std::invalid_argument("invalid draft context prefill geometry");
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin, tokens, shape);
  requireBuffer(keys, ringBytes(shape));
  requireBuffer(values, ringBytes(shape));
  const DraftContextParams params{tokens, startPosition};
  graph.add(headKernelName(headKernel(shape), kPrefillDraftContextKv),
            {std::move(contextKv), std::move(keyNorm), std::move(ropeCos),
             std::move(ropeSin), std::move(keys), std::move(values)},
            params, {uint64_t{tokens} * shape.kvHeads, 1, 1});
}

void DraftAttention::addContextCommit(
    metal::CommandGraph &graph, metal::MetalBuffer contextKv,
    metal::MetalBuffer keyNorm, metal::MetalBuffer ropeCos,
    metal::MetalBuffer ropeSin,
    std::span<const metal::MetalBuffer> persistentKeys,
    std::span<const metal::MetalBuffer> persistentValues,
    metal::MetalBuffer retainedCounts,
    std::span<const uint32_t> startPositions, DraftAttentionShape shape,
    uint32_t queryRows) {
  const auto lanes = static_cast<uint32_t>(startPositions.size());
  requireLanes(lanes);
  if (!queryRows || queryRows > kRows || queryRows % 8)
    throw std::invalid_argument("invalid draft query rows");
  static_cast<void>(kernelShape(shape));
  if (persistentKeys.size() != kMaximumLanes ||
      persistentValues.size() != kMaximumLanes)
    throw std::invalid_argument("invalid draft context commit geometry");
  // Each lane commits up to its trained-block verify rows.
  requireContextInputs(contextKv, keyNorm, ropeCos, ropeSin,
                       uint64_t{lanes} * queryRows, shape);
  requireBuffer(retainedCounts, uint64_t{lanes} * sizeof(uint32_t));
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBuffer(persistentKeys[lane], ringBytes(shape));
    requireBuffer(persistentValues[lane], ringBytes(shape));
  }
  DraftContextBatchParams params{};
  params.query_rows = queryRows;
  std::copy(startPositions.begin(), startPositions.end(),
            std::begin(params.start_position));
  metal::BufferList bindings{
      std::move(contextKv), std::move(keyNorm), std::move(ropeCos),
      std::move(ropeSin)};
  bindings.reserve(2 * kMaximumLanes + 5);
  appendLaneBindings(bindings, persistentKeys, persistentValues);
  bindings.push_back(std::move(retainedCounts));
  graph.add(headKernelName(headKernel(shape), kDraftContextKvCommit),
            std::move(bindings), params,
            {uint64_t{lanes} * queryRows * shape.kvHeads, 1, 1});
}

} // namespace richengine::ops
