// The qwen4exp embedded MTP draft (model/Qwen4MtpDraft.hpp): chained decode
// passes over the target's final hyper-stream capture, plus the context
// commit/prefill passes that retain the draft block's K/V ring.

#include "model/Qwen4MtpDraft.hpp"

#include "Env.hpp"
#include "model/Model.hpp"
#include "model/MtpPassLimit.hpp"
#include "metal/abi/Mtp.h"
#include "metal/abi/Sampling.h"
#include "model/TargetLoader.hpp"
#include "model/WeightLayout.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/LaneBindings.hpp"
#include "ops/RowCopy.hpp"
#include "ops/KernelNames.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace richengine::model {
namespace {

constexpr uint32_t kHidden = 2048;
constexpr uint32_t kStreams = 8192;
constexpr uint32_t kStreamCount = 4;
constexpr uint32_t kRank = 256;
constexpr uint32_t kHeadDim = 256;
constexpr uint32_t kHeads = 16;
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kExperts = 256;
constexpr uint32_t kTopK = 8;
constexpr uint32_t kIntermediate = 512;
constexpr uint32_t kDecodeTileRows = 8;

Qwen4HyperWeights readHyper(WeightFile &file, const BlockTargetFormat &format,
                            const TargetLayout &layout, bool inject,
                            std::string_view label) {
  const uint32_t streams = layout.streamWidth();
  Qwen4HyperWeights hyper;
  hyper.norm = format.norm(file, streams, label);
  hyper.down = format.projection(file, layout.hyperRank, streams, label);
  hyper.up = format.projection(file, streams, layout.hyperRank, label);
  if (inject)
    hyper.inject = file.section(
        uint64_t{layout.hyperConnections} * streams * sizeof(float), label);
  return hyper;
}

ops::MoeWeights readMoeBlock(WeightFile &file) {
  ops::BlockMoeWeights block;
  block.router = readQuantizedSegment(file, "router");
  block.gate.routed = readQuantizedSegment(file, "experts-gate");
  block.up.routed = readQuantizedSegment(file, "experts-up");
  block.down.routed = readQuantizedSegment(file, "experts-down");
  block.gate.shared = readQuantizedSegment(file, "shared-expert-gate");
  block.up.shared = readQuantizedSegment(file, "shared-expert-up");
  block.down.shared = readQuantizedSegment(file, "shared-expert-down");
  block.sharedScalarGate =
      readQuantizedSegment(file, "shared-expert-scalar-gate");
  return ops::MoeWeights{std::move(block)};
}

metal::MetalBuffer rows8(metal::MetalBackend &backend, metal::MetalBuffer base,
                         uint32_t lane, uint64_t elements) {
  return backend.view(base, uint64_t{lane} * kDecodeTileRows * elements * sizeof(uint16_t),
                      uint64_t{kDecodeTileRows} * elements * sizeof(uint16_t));
}

metal::MetalBuffer rows8f(metal::MetalBackend &backend, metal::MetalBuffer base,
                          uint32_t lane, uint64_t elements) {
  return backend.view(base, uint64_t{lane} * kDecodeTileRows * elements * sizeof(float),
                      uint64_t{kDecodeTileRows} * elements * sizeof(float));
}

void addHyperDecode(metal::CommandGraph &graph, const ops::Linear &linear,
                    const Qwen4HyperWeights &hyper,
                    const ops::HyperShape &shape,
                    const metal::MetalBuffer &streams,
                    const metal::MetalBuffer &normalized,
                    const metal::MetalBuffer &low,
                    const metal::MetalBuffer &gate,
                    const metal::MetalBuffer &weights,
                    const metal::MetalBuffer &mixed,
                    const ops::LinearScratch &scratch) {
  ops::HyperConnection::addNorm(graph, streams, hyper.norm, hyper.inject,
                                normalized, weights, shape, 1);
  linear.add(graph, {.input = normalized, .output = low, .scratch = scratch},
             hyper.down,
             linear.decodePlan(hyper.down, 1, ops::LinearEpilogue::None,
                               nullptr, kDecodeTileRows));
  ops::HyperConnection::addLow(graph, low, shape, 1);
  linear.add(graph, {.input = low, .output = gate, .scratch = scratch},
             hyper.up,
             linear.decodePlan(hyper.up, 1, ops::LinearEpilogue::None,
                               nullptr, kDecodeTileRows));
  ops::HyperConnection::addMix(graph, normalized, gate, mixed, shape, 1);
}

[[nodiscard]] bool hnormGlobal() {
  static const bool enabled = envUint("RICHENGINE_MTP_HNORM_GLOBAL", 1) != 0;
  return enabled;
}

void addEhToken(metal::CommandGraph &graph,
                const metal::BufferList &bindings,
                const MtpEhTokenParams &params) {
  if (hnormGlobal()) {
    graph.add("qwen4_mtp_ehtoken_global", bindings, params,
              {uint64_t{params.rows}, 1, 1}, {256, 1, 1});
    return;
  }
  graph.add("qwen4_mtp_ehtoken", bindings, params,
            {uint64_t{params.rows}, kStreamCount, 1}, {256, 1, 1});
}

void addEhTokenChain(metal::CommandGraph &graph,
                     const metal::BufferList &bindings,
                     const MtpEhTokenParams &params) {
  if (hnormGlobal()) {
    graph.add("qwen4_mtp_ehtoken_chain_global", bindings, params,
              {uint64_t{params.rows}, 1, 1}, {256, 1, 1});
    return;
  }
  graph.add("qwen4_mtp_ehtoken_chain", bindings, params,
            {uint64_t{params.rows}, kStreamCount, 1}, {256, 1, 1});
}

void addHyperRows(metal::CommandGraph &graph, const ops::Linear &linear,
                  const Qwen4HyperWeights &hyper,
                  const ops::HyperShape &shape,
                  const metal::MetalBuffer &streams,
                  const metal::MetalBuffer &normalized,
                  const metal::MetalBuffer &low,
                  const metal::MetalBuffer &gate,
                  const metal::MetalBuffer &weights,
                  const metal::MetalBuffer &mixed,
                  const ops::LinearScratch &scratch, uint32_t rows,
                  bool prefill, uint32_t decodeLanes = 1) {
  ops::HyperConnection::addNorm(graph, streams, hyper.norm, hyper.inject,
                                normalized, weights, shape, rows);
  if (prefill) {
    linear.addPrefill(graph, normalized, hyper.down, low, {}, rows, scratch);
    ops::HyperConnection::addLow(graph, low, shape, rows);
    linear.addPrefill(graph, low, hyper.up, gate, {}, rows, scratch);
  } else {
    linear.add(graph, {.input = normalized, .output = low, .scratch = scratch},
               hyper.down,
               linear.decodePlan(hyper.down, decodeLanes,
                                 ops::LinearEpilogue::None, nullptr,
                                 rows / decodeLanes));
    ops::HyperConnection::addLow(graph, low, shape, rows);
    linear.add(graph, {.input = low, .output = gate, .scratch = scratch},
               hyper.up,
               linear.decodePlan(hyper.up, decodeLanes,
                                 ops::LinearEpilogue::None, nullptr,
                                 rows / decodeLanes));
  }
  ops::HyperConnection::addMix(graph, normalized, gate, mixed, shape, rows);
}

} // namespace

Qwen4MtpDraftWeights loadQwen4MtpDraftWeights(
    metal::MetalBackend &backend, const DFlashDraftLayout &layout,
    WeightFile mtp, const Qwen4ExpWeights &target,
    uint64_t allocationBaseline) {
  if (layout.kind != DraftKind::Mtp || layout.hiddenSize != kHidden ||
      layout.targetHiddenSize != kStreams || layout.dynamicSize != kRank ||
      layout.attentionHeadDimension != kHeadDim || layout.kvHeads != kKvHeads ||
      layout.attentionSize != kHeads * kHeadDim ||
      layout.targetHiddenSize != target.layout.streamWidth() ||
      target.layout.hiddenSize != kHidden || target.layout.experts != kExperts ||
      target.layout.expertsPerToken != kTopK ||
      target.layout.expertIntermediateSize != kIntermediate)
    throw WeightStoreError("qwen4exp MTP draft layout mismatch");
  const BlockTargetFormat format{};
  TargetLayout targetLayout = target.layout;
  Qwen4MtpDraftWeights result;
  result.layout = layout;
  const float eps = layout.rmsEpsilon;
  result.enorm = format.norm(mtp, kHidden, "mtp-enorm");
  result.enorm.rmsEpsilon = eps;
  result.hnorm = format.norm(mtp, kStreams, "mtp-hnorm");
  result.ehProjection =
      format.projection(mtp, kHidden, 2 * kHidden, "mtp-eh-proj");
  result.attentionHyper =
      readHyper(mtp, format, targetLayout, true, "mtp-attn-hyper");
  result.queryProjection = format.projection(
      mtp, 2 * layout.attentionSize, kHidden, "mtp-attn-q");
  result.keyProjection =
      format.projection(mtp, kKvHeads * kHeadDim, kHidden, "mtp-attn-k");
  result.valueProjection =
      format.projection(mtp, kKvHeads * kHeadDim, kHidden, "mtp-attn-v");
  result.queryNorm = format.norm(mtp, kHeadDim, "mtp-attn-q-norm");
  result.keyNorm = format.norm(mtp, kHeadDim, "mtp-attn-k-norm");
  result.outputProjection = format.projection(
      mtp, kHidden, layout.attentionSize, "mtp-attn-output");
  result.ffnHyper = readHyper(mtp, format, targetLayout, true, "mtp-ffn-hyper");
  result.moe = readMoeBlock(mtp);
  result.hcHead = readHyper(mtp, format, targetLayout, false, "mtp-hc-head");
  result.tokenEmbedding = target.tokenEmbedding;
  result.moeShape.hiddenSize = kHidden;
  result.moeShape.experts = kExperts;
  result.moeShape.expertsPerToken = kTopK;
  result.moeShape.expertIntermediateSize = kIntermediate;
  result.moeShape.weightLayout = ops::WeightLayout::Block32;
  result.moeShape.expertFormat =
      result.moe.blocks().up.routed.formatId;
  result.moeShape.sharedExpert = true;
  result.moeShape.expertWeightScale = target.layout.moeRoutedScale
                                          ? target.layout.moeRoutedScale
                                          : 1.0F;
  mtp.finish();
  result.files.push_back(mtp.record());
  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

Qwen4MtpDraft::Qwen4MtpDraft(Qwen4MtpDraftWeights weights,
                             metal::MetalBackend &backend,
                             const ops::ExecutionPlans &operators)
    : backend_(backend), operators_(operators), weights_(std::move(weights)) {
  hyperShape_.hidden = kHidden;
  hyperShape_.streams = kStreamCount;
  hyperShape_.rank = kRank;
  if (!weights_.moeShape.valid())
    throw std::invalid_argument("invalid qwen4exp MTP MoE shape");
}

void Qwen4MtpDraft::addDecode(
    metal::CommandGraph &graph, DFlashDecodeBuffers buffers,
    const ops::Projection &vocabularyProjection,
    std::span<const uint32_t> cacheLengths,
    const metal::MetalBuffer &devicePack,
    std::span<const uint32_t> passLimits) const {
  static_cast<void>(devicePack);
  const uint32_t lanes = static_cast<uint32_t>(cacheLengths.size());
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid qwen4exp MTP batch width");
  if (!passLimits.empty() && passLimits.size() < lanes)
    throw std::invalid_argument("invalid qwen4exp MTP pass-limit batch");
  const uint32_t stride = weights_.layout.hiddenSize * 2;
  const uint32_t ring = weights_.layout.draftWindow();
  // RICHENGINE_MTP_PASSES caps the chain for offline bisection.
  static const uint32_t envPasses =
      envUint("RICHENGINE_MTP_PASSES", ~uint32_t{0});
  const uint32_t envCap = std::min(weights_.layout.proposalLimit(), envPasses);
  if (!envCap)
    throw std::invalid_argument("invalid qwen4exp MTP pass count");
  const ops::Linear &linear = operators_.linear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  const ops::MoePlan moePlan = operators_.moeDecode(weights_.moeShape, 1, 1);

  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const metal::MetalBuffer anchor = buffers.mtpAnchors[lane];
    // streams/embed rows are one-row chained state, not eight-row linear
    // tiles; every projection operand keeps the tile-depth views below.
    const metal::MetalBuffer streams = backend_.view(
        buffers.mtp.streams, uint64_t{lane} * kStreams * sizeof(float),
        uint64_t{kStreams} * sizeof(float));
    const metal::MetalBuffer embed = backend_.view(
        buffers.mtp.embed, uint64_t{lane} * kHidden * sizeof(uint16_t),
        uint64_t{kHidden} * sizeof(uint16_t));
    const metal::MetalBuffer embedNormed = backend_.view(
        buffers.mtp.embedNormed, uint64_t{lane} * kHidden * sizeof(uint16_t),
        uint64_t{kHidden} * sizeof(uint16_t));
    const metal::MetalBuffer eh = rows8(backend_, buffers.mtp.eh, lane, stride);
    const metal::MetalBuffer ehOut = rows8(backend_, buffers.mtp.ehOut, lane, kHidden);
    const metal::MetalBuffer normalized = rows8(backend_, buffers.mtp.qwenHyperNormalized, lane, kStreams);
    const metal::MetalBuffer low = rows8(backend_, buffers.mtp.qwenHyperLow, lane, kRank);
    const metal::MetalBuffer gate = rows8(backend_, buffers.mtp.qwenHyperGate, lane, kStreams);
    const metal::MetalBuffer hyperWeights = rows8f(backend_, buffers.mtp.qwenHyperWeights, lane, kStreamCount);
    const metal::MetalBuffer aggregate = rows8(backend_, buffers.mtp.aggregate, lane, kHidden);
    const metal::MetalBuffer queries = rows8(backend_, buffers.mtp.queries, lane, 2 * weights_.layout.attentionSize);
    const metal::MetalBuffer denseQueries = rows8(backend_, buffers.mtp.attention, lane, weights_.layout.attentionSize);
    const metal::MetalBuffer attention = denseQueries;
    const metal::MetalBuffer keys = rows8(backend_, buffers.mtp.keys, lane, kKvHeads * kHeadDim);
    const metal::MetalBuffer values = rows8(backend_, buffers.mtp.values, lane, kKvHeads * kHeadDim);
    const metal::MetalBuffer branch = rows8(backend_, buffers.mtp.branch, lane, kHidden);
    const metal::MetalBuffer normed = rows8(backend_, buffers.mtp.normed, lane, kHidden);
    const metal::MetalBuffer head = rows8(backend_, buffers.mtp.head, lane, kHidden);
    const metal::MetalBuffer zeros = rows8(backend_, buffers.mtp.zeros, lane, kHidden);
    const metal::MetalBuffer positions = backend_.view(
        buffers.positions, uint64_t{lane} * weights_.layout.verifyRows() * sizeof(uint32_t),
        sizeof(uint32_t));
    const metal::MetalBuffer tokenIn = backend_.view(
        buffers.mtp.tokenIn, uint64_t{lane} * sizeof(uint32_t), sizeof(uint32_t));
    const metal::MetalBuffer inputTokens = backend_.view(
        buffers.inputTokens,
        uint64_t{lane} * weights_.layout.queryRows() * sizeof(uint32_t),
        uint64_t{weights_.layout.queryRows()} * sizeof(uint32_t));
    const metal::MetalBuffer logitsWide = rows8f(
        backend_, buffers.mtp.logits, lane, weights_.layout.vocabularySize);
    const uint32_t logitsStride = paddedVocabularySize(weights_.layout.vocabularySize);

    graph.add("mtp_gather_tokens", {inputTokens, tokenIn},
              MtpGatherTokensParams{0, weights_.layout.queryRows(), 0, 0, 1},
              {1, 1, 1}, {32, 1, 1});
    const uint32_t passes =
        mtpDraftPassCount(envCap, weights_.layout.proposalLimit(), passLimits,
                          lane);
    for (uint32_t pass = 0; pass < passes; ++pass) {
      ops::Embedding::add(graph, tokenIn, weights_.tokenEmbedding, embed, 1);
      ops::Normalization::addRms(graph, embed, weights_.enorm, embedNormed,
                                 kHidden, 1);
      if (pass == 0) {
        metal::BufferList bindings = {eh, embedNormed, weights_.hnorm.buffer};
        ops::appendLaneRepeat(bindings, anchor);
        bindings.push_back(eh);
        addEhToken(graph, bindings,
                   MtpEhTokenParams{kHidden, kStreamCount, 1, 1, 0});
      } else {
        addEhTokenChain(graph,
                        {streams, embedNormed, weights_.hnorm.buffer, eh},
                        MtpEhTokenParams{kHidden, kStreamCount, 1, 0, 0});
      }
      linear.add(graph, {.input = eh, .output = ehOut, .scratch = scratch},
                 weights_.ehProjection,
                 linear.decodePlan(weights_.ehProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   kDecodeTileRows));
      graph.add("mtp_stream_init", {ehOut, streams},
                MtpStreamInitParams{kStreams, 1},
                {(uint64_t{kStreams} + 255) / 256, 1, 1}, {256, 1, 1});

      addHyperDecode(graph, linear, weights_.attentionHyper, hyperShape_,
                     streams, normalized, low, gate, hyperWeights, aggregate,
                     scratch);
      linear.add(graph, {.input = aggregate, .output = queries, .scratch = scratch},
                 weights_.queryProjection,
                 linear.decodePlan(weights_.queryProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   kDecodeTileRows));
      linear.add(graph, {.input = aggregate, .output = keys, .scratch = scratch},
                 weights_.keyProjection,
                 linear.decodePlan(weights_.keyProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   kDecodeTileRows));
      linear.add(graph, {.input = aggregate, .output = values, .scratch = scratch},
                 weights_.valueProjection,
                 linear.decodePlan(weights_.valueProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   kDecodeTileRows));
      MtpKvStoreParams kv{};
      kv.rows = 1;
      kv.heads = kHeads;
      kv.kvHeads = kKvHeads;
      kv.headDim = kHeadDim;
      kv.ring = ring;
      kv.rotaryPairs = weights_.layout.rotaryPairs;
      kv.posStride = weights_.layout.verifyRows();
      kv.pass = pass;
      kv.ropeTheta = weights_.layout.rotaryTheta;
      kv.rmsEps = weights_.layout.rmsEpsilon;
      metal::BufferList kvBindings = {queries, keys, values,
                                      weights_.queryNorm.buffer,
                                      weights_.keyNorm.buffer, positions,
                                      positions, denseQueries};
      ops::appendLaneRepeat(kvBindings, buffers.persistentKeys[0][lane]);
      ops::appendLaneRepeat(kvBindings, buffers.persistentValues[0][lane]);
      graph.add("qwen4_mtp_kv_store", kvBindings, kv,
                {1, uint32_t{kHeads + kKvHeads}, 1}, {256, 1, 1});
      metal::BufferList attentionBindings = {denseQueries, queries};
      ops::appendLaneRepeat(attentionBindings, buffers.persistentKeys[0][lane]);
      ops::appendLaneRepeat(attentionBindings, buffers.persistentValues[0][lane]);
      attentionBindings.insert(attentionBindings.end(), {positions, attention});
      graph.add("qwen4_mtp_attention", attentionBindings,
                MtpAttentionParams{1, kHeads, kKvHeads, kHeadDim, ring,
                                   weights_.layout.verifyRows(), pass},
                {1, kHeads, 1}, {32, 1, 1});
      linear.add(graph, {.input = attention, .output = branch, .scratch = scratch},
                 weights_.outputProjection,
                 linear.decodePlan(weights_.outputProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   kDecodeTileRows));
      ops::HyperConnection::addCombine(graph, streams, branch, hyperWeights,
                                       hyperShape_, 1);

      addHyperDecode(graph, linear, weights_.ffnHyper, hyperShape_, streams,
                     normalized, low, gate, hyperWeights, normed, scratch);
      ops::MoE::add(graph, {normed, zeros, branch, buffers.mtp.moe, {}, {}, {}},
                    weights_.moe, moePlan);
      ops::HyperConnection::addCombine(graph, streams, branch, hyperWeights,
                                       hyperShape_, 1);
      addHyperDecode(graph, linear, weights_.hcHead, hyperShape_, streams,
                     normalized, low, gate, hyperWeights, head, scratch);
      linear.add(graph, {.input = head, .output = logitsWide, .scratch = scratch},
                 vocabularyProjection,
                 linear.decodePlan(vocabularyProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   kDecodeTileRows));
      const metal::MetalBuffer logits = backend_.view(
          buffers.logits,
          (uint64_t{pass} * lanes + lane) * logitsStride * sizeof(float),
          uint64_t{logitsStride} * sizeof(float));
      ops::RowCopy::add(graph, logitsWide, {.row = 0, .stride = 2 * logitsStride},
                        logits, {.row = 0, .stride = 2 * logitsStride}, 1,
                        2 * logitsStride);
      graph.add("mtp_argmax", {logits, tokenIn},
                MtpArgmaxParams{1, weights_.layout.vocabularySize, logitsStride},
                {1, 1, 1}, {256, 1, 1});
    }
  }
}

void Qwen4MtpDraft::addSelection(
    metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
    std::span<const uint32_t> anchors,
    std::span<const ops::SamplingPolicy> policies, uint32_t treeMask) const {
  static_cast<void>(treeMask);
  if (anchors.empty() || anchors.size() != policies.size() ||
      anchors.size() > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid qwen4exp MTP selector batch");
  const uint32_t lanes = static_cast<uint32_t>(anchors.size());
  SelectorBatchParams params{};
  params.lanes = lanes;
  params.query_rows = weights_.layout.queryRows();
  params.vocabulary = weights_.layout.vocabularySize;
  MtpTop16Params top16{};
  top16.vocabulary = weights_.layout.vocabularySize;
  top16.stride = paddedVocabularySize(weights_.layout.vocabularySize);
  top16.lanes = lanes;
  const uint32_t environmentCap =
      mtpEnvironmentPassCap(weights_.layout.proposalLimit());
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    params.anchor[lane] = anchors[lane];
    params.temperature[lane] = policies[lane].temperature;
    if (policies[lane].samples()) params.sampling_mask |= uint32_t{1} << lane;
    const uint32_t passes =
        mtpDraftPassCount(environmentCap, weights_.layout.proposalLimit(),
                          buffers.passLimits, lane);
    params.pass_count[lane] = passes;
    top16.pass_count[lane] = passes;
  }
  constexpr uint32_t kPositions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint32_t kShards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  graph.add("mtp_select_top16_sharded",
            {buffers.logits, buffers.partialIds, buffers.partialValues}, top16,
            {uint64_t{lanes} * kPositions * kShards, 1, 1}, {256, 1, 1});
  graph.add(std::string(ops::kDraftSelectPlain),
            {buffers.partialIds, buffers.partialValues, buffers.uniforms,
             buffers.candidates, buffers.proposalProbabilities,
             buffers.proposedTokens, buffers.confidence},
            params, {uint64_t{lanes} * kPositions, 1, 1}, {32, 1, 1});
}

void Qwen4MtpDraft::addContextCommit(
    metal::CommandGraph &graph, DFlashContextBuffers buffers,
    std::span<const uint32_t> startPositions) const {
  const uint32_t lanes = static_cast<uint32_t>(startPositions.size());
  const uint32_t stride = weights_.layout.verifyRows();
  const uint32_t rows = lanes * stride;
  if (!lanes || lanes > ExecutionLimits::maximumBatchWidth)
    throw std::invalid_argument("invalid qwen4exp MTP context commit");
  const ops::Linear &linear = operators_.linear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  ops::Embedding::add(graph, buffers.outputTokens, weights_.tokenEmbedding,
                      buffers.mtp.embed, rows);
  ops::Normalization::addRms(graph, buffers.mtp.embed, weights_.enorm,
                             buffers.mtp.embedNormed, kHidden, rows);
  std::vector<metal::MetalBuffer> liveAnchors;
  for (uint32_t lane = 0; lane < lanes; ++lane)
    liveAnchors.push_back(buffers.mtpAnchors[lane]);
  metal::BufferList ehBindings = {buffers.capturedTargetHidden,
                                  buffers.mtp.embedNormed,
                                  weights_.hnorm.buffer};
  ops::appendLaneBindings(ehBindings, liveAnchors);
  ehBindings.push_back(buffers.mtp.eh);
  addEhToken(graph, ehBindings,
             MtpEhTokenParams{kHidden, kStreamCount, rows, 0, 0});
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t tile = 0; tile < kStreamCount; ++tile) {
      const uint64_t block = uint64_t{lane} * stride * kStreamCount +
                             uint64_t{tile} * stride;
      const metal::MetalBuffer ehIn = backend_.view(
          buffers.mtp.eh, block * 2 * kHidden * sizeof(uint16_t),
          uint64_t{stride} * 2 * kHidden * sizeof(uint16_t));
      const metal::MetalBuffer ehTile = backend_.view(
          buffers.mtp.ehOut, block * kHidden * sizeof(uint16_t),
          uint64_t{stride} * kHidden * sizeof(uint16_t));
      linear.add(graph, {.input = ehIn, .output = ehTile, .scratch = scratch},
                 weights_.ehProjection,
                 linear.decodePlan(weights_.ehProjection, 1,
                                   ops::LinearEpilogue::None, nullptr,
                                   stride));
    }
  graph.add("mtp_stream_init", {buffers.mtp.ehOut, buffers.mtp.streams},
            MtpStreamInitParams{kStreams, rows},
            {(uint64_t{rows} * kStreams + 255) / 256, 1, 1}, {256, 1, 1});
  addHyperRows(graph, linear, weights_.attentionHyper, hyperShape_,
               buffers.mtp.streams, buffers.mtp.qwenHyperNormalized,
               buffers.mtp.qwenHyperLow, buffers.mtp.qwenHyperGate,
               buffers.mtp.qwenHyperWeights, buffers.hidden, scratch, rows,
               false, lanes);
  linear.add(graph, {.input = buffers.hidden, .output = buffers.mtp.keys,
                     .scratch = scratch},
             weights_.keyProjection,
             linear.decodePlan(weights_.keyProjection, lanes,
                               ops::LinearEpilogue::None, nullptr, stride));
  linear.add(graph, {.input = buffers.hidden, .output = buffers.mtp.values,
                     .scratch = scratch},
             weights_.valueProjection,
             linear.decodePlan(weights_.valueProjection, lanes,
                               ops::LinearEpilogue::None, nullptr, stride));
  MtpKvStoreParams kv{};
  kv.rows = rows;
  kv.kvHeads = kKvHeads;
  kv.headDim = kHeadDim;
  kv.ring = weights_.layout.draftWindow();
  kv.rotaryPairs = weights_.layout.rotaryPairs;
  kv.mode = 1;
  kv.stride = stride;
  kv.ropeTheta = weights_.layout.rotaryTheta;
  kv.rmsEps = weights_.layout.rmsEpsilon;
  std::copy_n(startPositions.begin(), lanes, kv.startPositions);
  metal::BufferList kvBindings = {buffers.mtp.keys, buffers.mtp.keys,
                                  buffers.mtp.values, weights_.queryNorm.buffer,
                                  weights_.keyNorm.buffer,
                                  buffers.retainedCounts, buffers.retainedCounts,
                                  buffers.mtp.keys};
  ops::appendLaneBindings(kvBindings, buffers.persistentKeys[0]);
  ops::appendLaneBindings(kvBindings, buffers.persistentValues[0]);
  graph.add("qwen4_mtp_kv_store", kvBindings, kv,
            {rows, uint32_t{kKvHeads}, 1}, {256, 1, 1});
  metal::BufferList anchorBindings = {buffers.capturedTargetHidden,
                                      buffers.retainedCounts};
  ops::appendLaneBindings(anchorBindings, liveAnchors);
  graph.add("mtp_anchor_commit", anchorBindings,
            MtpAnchorParams{kStreams, stride, lanes}, {lanes, 1, 1}, {256, 1, 1});
}

void Qwen4MtpDraft::addContextPrefill(
    metal::CommandGraph &graph, DFlashPrefillBuffers buffers,
    uint32_t capturedRows, std::span<const DFlashPrefillSpan> spans) const {
  if (!capturedRows || spans.empty())
    throw std::invalid_argument("invalid qwen4exp MTP context prefill");
  const uint32_t ring = weights_.layout.draftWindow();
  const ops::Linear &linear = operators_.linear();
  const ops::LinearScratch &scratch = buffers.linearScratch;
  for (const DFlashPrefillSpan &span : spans) {
    for (uint32_t begin = 0; begin < span.rows; begin += kMtpPrefillChunk) {
      const uint32_t rows = std::min(kMtpPrefillChunk, span.rows - begin);
      const uint32_t rowBase = span.compactRow + begin;
      graph.add("mtp_gather_tokens", {buffers.inputTokens, buffers.mtp.tokens},
                MtpGatherTokensParams{2, 0, span.inputRow + begin,
                                      span.inputEnd, rows},
                {(rows + 31) / 32, 1, 1}, {32, 1, 1});
      ops::Embedding::add(graph, buffers.mtp.tokens, weights_.tokenEmbedding,
                          buffers.mtp.embed, rows);
      ops::Normalization::addRms(graph, buffers.mtp.embed, weights_.enorm,
                                 buffers.mtp.embedNormed, kHidden, rows);
      const metal::MetalBuffer captured = backend_.view(
          buffers.capturedTargetHidden,
          uint64_t{rowBase} * kStreams * sizeof(uint16_t),
          uint64_t{rows} * kStreams * sizeof(uint16_t));
      metal::BufferList ehBindings = {captured, buffers.mtp.embedNormed,
                                      weights_.hnorm.buffer};
      ops::appendLaneRepeat(ehBindings, captured);
      ehBindings.push_back(buffers.mtp.eh);
      addEhToken(graph, ehBindings,
                 MtpEhTokenParams{kHidden, kStreamCount, rows, 0, 0});
      linear.addPrefill(graph, buffers.mtp.eh, weights_.ehProjection,
                        buffers.mtp.ehOut, {}, rows * kStreamCount, scratch);
      graph.add("mtp_stream_init", {buffers.mtp.ehOut, buffers.mtp.streams},
                MtpStreamInitParams{kStreams, rows},
                {(uint64_t{rows} * kStreams + 255) / 256, 1, 1}, {256, 1, 1});
      addHyperRows(graph, linear, weights_.attentionHyper, hyperShape_,
                   buffers.mtp.streams, buffers.mtp.qwenHyperNormalized,
                   buffers.mtp.qwenHyperLow, buffers.mtp.qwenHyperGate,
                   buffers.mtp.qwenHyperWeights, buffers.hidden, scratch, rows,
                   true);
      linear.addPrefill(graph, buffers.hidden, weights_.keyProjection,
                        buffers.mtp.keys, {}, rows, scratch);
      linear.addPrefill(graph, buffers.hidden, weights_.valueProjection,
                        buffers.mtp.values, {}, rows, scratch);
      graph.add("qwen4_mtp_kv_store_prefill",
                {buffers.mtp.keys, buffers.mtp.values, weights_.keyNorm.buffer,
                 span.ring[0].keys, span.ring[0].values},
                MtpPrefillKvParams{rows, kKvHeads, kHeadDim,
                                   weights_.layout.rotaryPairs,
                                   weights_.layout.rotaryTheta, ring,
                                   span.startPosition + begin,
                                   span.inputEnd - span.inputRow +
                                       span.startPosition,
                                   weights_.layout.rmsEpsilon},
                {rows, kKvHeads, 1}, {256, 1, 1});
      if (span.anchorRow != ~0u && begin + rows > span.anchorRow - rowBase) {
        const uint32_t anchor = span.anchorRow;
        if (anchor >= rowBase && anchor < rowBase + rows) {
          const metal::MetalBuffer row = backend_.view(
              buffers.capturedTargetHidden,
              uint64_t{anchor} * kStreams * sizeof(uint16_t),
              uint64_t{kStreams} * sizeof(uint16_t));
          graph.add("mtp_anchor_prefill", {row, span.anchor},
                    MtpAnchorParams{kStreams, 0, 1}, {1, 1, 1}, {256, 1, 1});
        }
      }
    }
  }
}

} // namespace richengine::model
