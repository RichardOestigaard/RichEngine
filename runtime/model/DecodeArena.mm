#include "model/DecodeArena.hpp"

#include "metal/abi/Dfa.h"
#include "metal/abi/LiLiCorr.h"
#include "ops/DraftSelector.hpp"
#include "ops/Sampling.hpp"

namespace richengine::model {

static uint64_t gdnPackedStride(const RuntimeGeometry &geometry) noexcept {
  return bytesFor<uint16_t>(uint64_t{kDecodeRows} *
                            geometry.target.packedGdnWidth);
}
static uint64_t gdnMixedStride(const RuntimeGeometry &geometry) noexcept {
  return bytesFor<uint16_t>(uint64_t{kDecodeRows} *
                            geometry.target.convolutionDimension);
}
static uint64_t gdnDecayStride(const RuntimeGeometry &geometry) noexcept {
  // nemotron's Mamba-2 layers keep a per-row fp32 dt where a GDN layer's
  // decay logits land.
  const uint32_t values = geometry.target.gdnValueHeads
                              ? geometry.target.gdnValueHeads
                              : geometry.target.mambaHeads;
  return bytesFor<float>(uint64_t{kDecodeRows} * values);
}
static uint64_t gdnBetaStride(const RuntimeGeometry &geometry) noexcept {
  // Mamba-2 reuses the otherwise unused beta scratch for the split scan's
  // per-row fp32 decays; GDN's beta itself is bf16.
  if (!geometry.target.gdnValueHeads)
    return bytesFor<float>(uint64_t{kDecodeRows} * geometry.target.mambaHeads);
  return bytesFor<uint16_t>(uint64_t{kDecodeRows} *
                            geometry.target.gdnValueHeads);
}
static uint64_t decodeChunkLayerBytes(const RuntimeGeometry &geometry) noexcept {
  // The layer slab covers the wider of the target's two KV geometries.
  return bytesFor<uint16_t>(uint64_t{geometry.target.chunkLayerWidth()} *
                            kv::kVerifyChunkStride);
}

std::array<uint64_t, decodeTensorCount>
decodeTensorBytes(const RuntimeGeometry &geometry,
                  const ops::ExecutionPlans &operators) {
  std::array<uint64_t, decodeTensorCount> result{};
  // The MTP draft runs its own mtp_attention kernel — no shared draft
  // attention workspace, and its headCore stays Unspecified (the Q32K4
  // geometry has no compiled core).
  const auto draftWorkspace =
      (geometry.draft.kind == DraftKind::Null ||
       geometry.draft.kind == DraftKind::Mtp)
          ? ops::DraftAttentionWorkspace{}
          : operators.draftAttentionWorkspacePerLane(
                geometry.draft.attentionShape());
  // The sampling workspaces cover a tree lane's node count so the same
  // tensors serve chain (8-row) and tree (16-row) verify batches.
  const auto samplingWorkspace =
      ops::Sampling::workspace(RICHENGINE_TREE_VERIFY_NODES);
  const auto selectorWorkspace = ops::DraftSelector::workspace(kDraftProposalTokens);
  auto put = [&](DecodeTensor tensor, uint64_t bytes) {
    auto &size = result[static_cast<uint32_t>(tensor)];
    size = std::max(size, bytes);
  };
  const uint64_t r = kDecodeRows;
  put(DecodeTensor::Hidden0,
      bytesFor<uint16_t>(r * geometry.target.hiddenSize));
  put(DecodeTensor::Hidden1,
      bytesFor<uint16_t>(r * geometry.target.hiddenSize));
  put(DecodeTensor::InputTokens, bytesFor<uint32_t>(r));
  put(DecodeTensor::Normalized,
      bytesFor<uint16_t>(r * geometry.target.hiddenSize));
  put(DecodeTensor::GdnHidden,
      bytesFor<uint16_t>(r * std::max(geometry.target.attentionWidth,
                                     geometry.target.mambaInnerSize)));
  put(DecodeTensor::GdnOutput,
      bytesFor<uint16_t>(r * geometry.target.hiddenSize));
  put(DecodeTensor::Intermediate,
      bytesFor<uint16_t>(r * geometry.target.denseIntermediateSize));
  put(DecodeTensor::FullPacked,
      bytesFor<uint16_t>(r * geometry.target.maximumPackedWidth()));
  put(DecodeTensor::FullQueries,
      bytesFor<uint16_t>(uint64_t{geometry.target.attentionQueryHeads} *
                         kv::kVerifyChunkStride *
                         geometry.target.maximumHeadDimension()));
  ops::AttentionWorkspace attentionWorkspace =
      operators.verifyAttentionWorkspacePerLane(
          geometry.target.attentionQueryHeads,
          geometry.target.layerKvLayout(false));
  if (geometry.target.altAttentionMask) {
    const ops::AttentionWorkspace alt =
        operators.verifyAttentionWorkspacePerLane(
            geometry.target.attentionQueryHeads,
            geometry.target.layerKvLayout(true));
    attentionWorkspace.partialsBytes =
        std::max(attentionWorkspace.partialsBytes, alt.partialsBytes);
    attentionWorkspace.statisticsBytes =
        std::max(attentionWorkspace.statisticsBytes, alt.statisticsBytes);
  }
  put(DecodeTensor::AttentionPartials, attentionWorkspace.partialsBytes);
  put(DecodeTensor::AttentionStatistics, attentionWorkspace.statisticsBytes);
  put(DecodeTensor::FullAttention,
      bytesFor<uint16_t>(uint64_t{geometry.target.attentionQueryHeads} *
                         kv::kVerifyChunkStride *
                         geometry.target.maximumHeadDimension()));
  put(DecodeTensor::AttentionHidden,
      bytesFor<uint16_t>(r * geometry.target.maximumAttentionWidth()));
  put(DecodeTensor::AttentionOutput,
      bytesFor<uint16_t>(r * geometry.target.hiddenSize));
  put(DecodeTensor::Positions, bytesFor<uint32_t>(r * 3));
  put(DecodeTensor::DraftPositions, bytesFor<uint32_t>(r));
  put(DecodeTensor::RopeCos,
      bytesFor<float>(r * geometry.target.rotaryPairs));
  put(DecodeTensor::RopeSin,
      bytesFor<float>(r * geometry.target.rotaryPairs));
  put(DecodeTensor::RopeCosAlt,
      bytesFor<float>(r * geometry.target.altRotaryPairs));
  put(DecodeTensor::RopeSinAlt,
      bytesFor<float>(r * geometry.target.altRotaryPairs));
  put(DecodeTensor::ContextProjected,
      bytesFor<uint16_t>(uint64_t{kLaneCount} * r * geometry.draft.hiddenSize));
  put(DecodeTensor::ContextHidden,
      bytesFor<uint16_t>(uint64_t{kLaneCount} * r * geometry.draft.hiddenSize));
  put(DecodeTensor::ContextKv,
      bytesFor<uint16_t>(uint64_t{kLaneCount} * r * geometry.draft.contextKvSize()));
  // Block (AF4) draft projections read the captured hidden as plain decode
  // input rows — lanes × verifyRows rows — where the affine path staged it
  // through the scratch input table instead.
  put(DecodeTensor::CapturedTargetHidden,
      bytesFor<uint16_t>(uint64_t{kLaneCount} * r *
                         geometry.draft.targetHiddenSize));
  put(DecodeTensor::DraftQueryKeys, draftWorkspace.queryKeysBytes);
  put(DecodeTensor::DraftQueryValues, draftWorkspace.queryValuesBytes);
  // Proposal attention and accepted target-hidden injection use the same
  // eight absolute positions, so one RoPE table per lane is sufficient.
  put(DecodeTensor::DraftRopeCos,
      bytesFor<float>(r * geometry.draftRotaryPairs()));
  put(DecodeTensor::DraftRopeSin,
      bytesFor<float>(r * geometry.draftRotaryPairs()));
  // The exact oQ head's narrow decode runs the M16 direct tile even for one
  // width-row lane. FinalHidden has no per-lane consumers; give each lane's
  // stride the padded rows so the packed single-lane view satisfies the
  // projection contract. Wider batches still read their contiguous live rows
  // from the start of the view and merely have spare tail capacity.
  uint64_t finalHiddenRows = r;
  for (const ops::ProjectionShape &shape : geometry.target.decodeProjections)
    if (shape.oqi4b) finalHiddenRows = std::max<uint64_t>(finalHiddenRows, 16);
  put(DecodeTensor::FinalHidden,
      bytesFor<uint16_t>(finalHiddenRows * geometry.target.hiddenSize));
  put(DecodeTensor::Logits,
      bytesFor<float>(r * geometry.target.paddedVocabularySize));
  put(DecodeTensor::ArgmaxValues, samplingWorkspace.argmaxValuesBytes);
  put(DecodeTensor::ArgmaxIndices, samplingWorkspace.argmaxIndicesBytes);
  // The fused greedy head's per-(row, column tile) partials: the affine
  // kernel's tiles are 128 wide, the GGUF one's 64 — reserve the latter's.
  const uint64_t headTiles = geometry.target.paddedVocabularySize / 64;
  put(DecodeTensor::HeadArgmaxValues,
      bytesFor<float>(finalHiddenRows * headTiles));
  put(DecodeTensor::HeadArgmaxIndices,
      bytesFor<uint32_t>(finalHiddenRows * headTiles));
  put(DecodeTensor::TargetPartialMasses, samplingWorkspace.partialMassesBytes);
  put(DecodeTensor::TargetVocabularyRows, samplingWorkspace.vocabularyRowsBytes);
  put(DecodeTensor::TargetVocabularyRanges,
      samplingWorkspace.vocabularyRangesBytes);
  put(DecodeTensor::TargetVocabularyArrivals,
      samplingWorkspace.vocabularyArrivalsBytes);
  put(DecodeTensor::SamplingUniforms, bytesFor<float>(kSamplingUniformCount));
  put(DecodeTensor::ConstraintMasks,
      bytesFor<uint32_t>(uint64_t{ExecutionLimits::maximumStepTokens} *
                         geometry.maskWords()));
  put(DecodeTensor::OutputTokens, bytesFor<uint32_t>(r));
  put(DecodeTensor::RetainedCount, sizeof(uint32_t));
  put(DecodeTensor::AcceptedCount, sizeof(uint32_t));
  put(DecodeTensor::DraftInputTokens, bytesFor<uint32_t>(r));
  for (uint32_t index = 0; index < 2; ++index) {
    put(static_cast<DecodeTensor>(
            static_cast<uint32_t>(DecodeTensor::DraftHidden0) + index),
        bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  }
  put(DecodeTensor::DraftNormalized,
      bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftDynamic,
      bytesFor<uint16_t>(r * geometry.draft.dynamicSize));
  put(DecodeTensor::DraftConvolved, draftWorkspace.convolutionBytes);
  put(DecodeTensor::DraftProposalQkv, draftWorkspace.qkvBytes);
  put(DecodeTensor::DraftAttention, draftWorkspace.groupedQueriesBytes);
  put(DecodeTensor::DraftProjected,
      bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftResidual,
      bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  put(DecodeTensor::DraftIntermediate,
      bytesFor<uint16_t>(r * geometry.draft.intermediateSize));
  put(DecodeTensor::DraftFinalHidden,
      bytesFor<uint16_t>(r * geometry.draft.hiddenSize));
  put(DecodeTensor::SelectorHidden,
      bytesFor<uint16_t>(r * geometry.draft.selectorRank));
  put(DecodeTensor::Candidates, selectorWorkspace.candidatesBytes);
  put(DecodeTensor::Unary, selectorWorkspace.unaryBytes);
  put(DecodeTensor::TopPartialIds, selectorWorkspace.partialIdsBytes);
  put(DecodeTensor::TopPartialValues, selectorWorkspace.partialValuesBytes);
  put(DecodeTensor::ProposalProbs, selectorWorkspace.proposalProbabilitiesBytes);
  put(DecodeTensor::ProposedTokens, bytesFor<uint32_t>(kDraftProposalTokens));
  put(DecodeTensor::TreeNodes,
      bytesFor<uint32_t>(RICHENGINE_TREE_VERIFY_NODES));
  put(DecodeTensor::TreeTokens,
      bytesFor<uint32_t>(RICHENGINE_TREE_VERIFY_NODES));
  put(DecodeTensor::TreeCounts, bytesFor<uint32_t>(1));
  put(DecodeTensor::TreeMasks,
      bytesFor<uint32_t>(RICHENGINE_TREE_VERIFY_NODES));
  put(DecodeTensor::RetainedPath,
      bytesFor<uint32_t>(RICHENGINE_TARGET_VERIFY_ROWS));
  put(DecodeTensor::TreeSelected,
      bytesFor<uint32_t>(RICHENGINE_TREE_VERIFY_NODES));
  put(DecodeTensor::CapturedPath,
      bytesFor<uint16_t>(uint64_t{RICHENGINE_TREE_VERIFY_NODES} *
                         geometry.draft.targetHiddenSize));
  // Gemma's layer scratch: the post-attention residual and the zeroed rows
  // the routed combine adds to.
  put(DecodeTensor::GemmaResidual,
      geometry.target.gemmaMoe || geometry.target.sandwichNorm
          ? bytesFor<uint16_t>(r * geometry.target.hiddenSize)
          : 0);
  put(DecodeTensor::ZeroResidual,
      geometry.target.gemmaMoe
          ? bytesFor<uint16_t>(r * geometry.target.hiddenSize)
          : 0);
  // Bolt's latent rows. The shared expert's 5376-wide intermediate reuses
  // GdnHidden (rows x mambaInnerSize 8192), which a MoE-only layer never
  // touches, so it needs no allocation here.
  const uint64_t latentBytes =
      geometry.target.moeLatentSize
          ? bytesFor<uint16_t>(r * geometry.target.moeLatentSize)
          : 0;
  put(DecodeTensor::MoeLatentRows, latentBytes);
  put(DecodeTensor::MoeLatentOutput, latentBytes);
  put(DecodeTensor::MoeZeroLatent, latentBytes);
  if (geometry.draft.kind == DraftKind::LiLiCorr) {
    put(DecodeTensor::LiLiCorrScratch, LILICORR_SCRATCH_STRIDE);
    put(DecodeTensor::LiLiCorrAnchor,
        bytesFor<uint16_t>(geometry.draft.hiddenSize));
  }
  put(DecodeTensor::PageTable, bytesFor<RichKvPage>(kMaximumPageTableEntries));
  put(DecodeTensor::WindowPageTable,
      geometry.target.kvLayout.windowedLayers
          ? bytesFor<RichKvPage>(kMaximumPageTableEntries)
          : 0);
  put(DecodeTensor::IndexTable,
      geometry.target.kvLayout.indexDimension
          ? bytesFor<RichKvPage>(kMaximumPageTableEntries)
          : 0);
  put(DecodeTensor::PlePriorTokens,
      geometry.target.pleNgram
          ? bytesFor<uint32_t>(geometry.target.pleNgram - 1)
          : 0);
  put(DecodeTensor::PenaltyState,
      bytesFor<uint32_t>(geometry.target.vocabularySize));
  put(DecodeTensor::DfaState, bytesFor<uint32_t>(1));
  put(DecodeTensor::DfaRowStates, bytesFor<uint32_t>(kDecodeRows + 1));
  // The DFA lane's admission record: kDecodeRows + 1 next-state rows of the
  // unpadded vocabulary, int16 each (~8.4 MB/lane at V=248k).
  put(DecodeTensor::DfaNextStates,
      bytesFor<int16_t>(uint64_t{kDecodeRows + 1} *
                        geometry.target.vocabularySize));
  put(DecodeTensor::DfaForced, sizeof(DfaForcedSpan));
  put(DecodeTensor::DfaTrunc, bytesFor<uint32_t>(1));
  put(DecodeTensor::VerifyRows, bytesFor<uint32_t>(1));
  put(DecodeTensor::VerifyConfidence, bytesFor<float>(kDraftProposalTokens));
  put(DecodeTensor::VerifyPackedBase,
      uint64_t{geometry.target.stateLayout.layers} *
          gdnPackedStride(geometry));
  put(DecodeTensor::VerifyMixedBase,
      uint64_t{geometry.target.stateLayout.layers} *
          gdnMixedStride(geometry));
  put(DecodeTensor::VerifyDecayBase,
      uint64_t{geometry.target.stateLayout.layers} *
          gdnDecayStride(geometry));
  put(DecodeTensor::VerifyBetaBase,
      uint64_t{geometry.target.stateLayout.layers} *
          gdnBetaStride(geometry));
  put(DecodeTensor::ChunkKeysBase,
      uint64_t{geometry.target.kvLayout.attentionLayers} *
          decodeChunkLayerBytes(geometry));
  put(DecodeTensor::ChunkValuesBase,
      uint64_t{geometry.target.kvLayout.attentionLayers} *
          decodeChunkLayerBytes(geometry));
  if (geometry.target.ffnKind == FfnKind::SparseMoe) {
    const ops::MoeWorkspace workspace =
        operators.moeDecodeWorkspacePerLane(geometry.target.moeShape());
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      put(moeScratchTensor<DecodeTensor>(field),
          workspace.*ops::kMoeScratchFields[field].bytes);
  }
  if (geometry.draft.kind == DraftKind::Mtp) {
    const uint32_t h = geometry.draft.hiddenSize;
    // The MTP layout carries the streams' full width in
    // targetHiddenSize, the mHC mix width in dynamicSize and the shared
    // expert's intermediate in intermediateSize.
    const uint32_t streams = geometry.draft.targetHiddenSize;
    const uint32_t mix = geometry.draft.dynamicSize;
    const uint32_t q = geometry.draft.attentionSize;
    const uint32_t kv = geometry.draft.contextKvSize() / 2;
    const uint32_t cr = r; // context commit rows per lane
    const bool qwenMtp = geometry.draft.attentionHeadDimension == 256;
    // The decode linear's eight-row activation tile: each lane's slice
    // of a buffer a projection reads or writes is eight rows deep (one
    // real row — the chained pass's — and seven pad rows).
    // The nemotron draft's chain state is the hidden row itself (2688 fp32)
    // and its eh operand the [embed | hidden] concat — its scratch keeps
    // the decode tile's eight rows; the nmtp MoE kernels take their own
    // route/partial buffers instead of the generic workspace.
    const bool nemotronMtp = geometry.target.mambaLayers != 0;
    put(DecodeTensor::MtpStreams, bytesFor<float>(streams));
    put(DecodeTensor::MtpEh,
        bytesFor<uint16_t>(uint64_t{streams} * (nemotronMtp ? 16 : 4)));
    put(DecodeTensor::MtpEhOut,
        bytesFor<uint16_t>(uint64_t{streams} * (nemotronMtp ? 8 : 2)));
    put(DecodeTensor::MtpPlane, bytesFor<float>(mix));
    put(DecodeTensor::MtpMappings, bytesFor<float>(mix));
    put(DecodeTensor::MtpHeadWeights, bytesFor<float>(mix));
    put(DecodeTensor::MtpEmbed, bytesFor<uint16_t>(h));
    put(DecodeTensor::MtpEmbedNormed, bytesFor<uint16_t>(h));
    put(DecodeTensor::MtpAggregate, bytesFor<uint16_t>(8 * h));
    put(DecodeTensor::MtpNormed, bytesFor<uint16_t>(8 * h));
    put(DecodeTensor::MtpQueries,
        bytesFor<uint16_t>(8 * q * (qwenMtp ? 2 : 1)));
    put(DecodeTensor::MtpKeys, bytesFor<uint16_t>(8 * kv));
    put(DecodeTensor::MtpValues, bytesFor<uint16_t>(8 * kv));
    put(DecodeTensor::MtpAttention, bytesFor<uint16_t>(8 * q));
    put(DecodeTensor::MtpBranch, bytesFor<uint16_t>(8 * h));
    put(DecodeTensor::MtpShared, bytesFor<uint16_t>(8 * h));
    put(DecodeTensor::MtpIntermediate,
        bytesFor<uint16_t>(nemotronMtp
                               ? uint64_t{8} * 7 * 4096
                               : 8 * geometry.draft.intermediateSize));
    if (nemotronMtp) {
      put(DecodeTensor::MtpMoeRoutes, bytesFor<uint32_t>(8 * 16));
      put(DecodeTensor::MtpMoePartials,
          bytesFor<float>(uint64_t{8} * 7 * h));
    }
    put(DecodeTensor::MtpHead, bytesFor<uint16_t>(8 * h));
    // The vocabulary head's eight-row tile output: row 0 holds the pass's
    // logits, copied into the pass's selector slot.
    put(DecodeTensor::MtpLogits,
        bytesFor<float>(uint64_t{8} *
                        paddedVocabularySize(geometry.draft.vocabularySize)));
    put(DecodeTensor::MtpTokenIn, bytesFor<uint32_t>(1));
    put(DecodeTensor::MtpAnchor, bytesFor<uint16_t>(streams));
    put(DecodeTensor::MtpCtxStreams, bytesFor<float>(uint64_t{cr} * streams));
    put(DecodeTensor::MtpCtxEh, bytesFor<uint16_t>(uint64_t{cr} * streams * 2));
    put(DecodeTensor::MtpCtxEhOut, bytesFor<uint16_t>(uint64_t{cr} * streams));
    put(DecodeTensor::MtpCtxPlane, bytesFor<float>(uint64_t{cr} * mix));
    put(DecodeTensor::MtpCtxMappings, bytesFor<float>(uint64_t{cr} * mix));
    put(DecodeTensor::MtpCtxEmbed, bytesFor<uint16_t>(uint64_t{cr} * h));
    put(DecodeTensor::MtpCtxEmbedNormed, bytesFor<uint16_t>(uint64_t{cr} * h));
    put(DecodeTensor::MtpCtxKeys, bytesFor<uint16_t>(uint64_t{cr} * kv));
    put(DecodeTensor::MtpCtxValues, bytesFor<uint16_t>(uint64_t{cr} * kv));
    if (qwenMtp) {
      const uint32_t streamCount = streams / h;
      put(DecodeTensor::MtpQwenZeros, bytesFor<uint16_t>(uint64_t{8} * h));
      put(DecodeTensor::MtpQwenHyperNormalized,
          bytesFor<uint16_t>(uint64_t{8} * streams));
      put(DecodeTensor::MtpQwenHyperLow,
          bytesFor<uint16_t>(uint64_t{8} * mix));
      put(DecodeTensor::MtpQwenHyperGate,
          bytesFor<uint16_t>(uint64_t{8} * streams));
      put(DecodeTensor::MtpQwenHyperWeights,
          bytesFor<float>(uint64_t{8} * streamCount));
      put(DecodeTensor::MtpCtxQwenHyperNormalized,
          bytesFor<uint16_t>(uint64_t{cr} * streams));
      put(DecodeTensor::MtpCtxQwenHyperLow,
          bytesFor<uint16_t>(uint64_t{cr} * mix));
      put(DecodeTensor::MtpCtxQwenHyperGate,
          bytesFor<uint16_t>(uint64_t{cr} * streams));
      put(DecodeTensor::MtpCtxQwenHyperWeights,
          bytesFor<float>(uint64_t{cr} * streamCount));
    }
    // The MTP block's own routed MoE needs the decode scratch of its
    // shape too — the target's fields sized for its plan cover a draft
    // plan's smaller or equal footprint. Nemotron's nmtp kernels read
    // moeRoutes/moePartials instead of the generic workspace.
    if (nemotronMtp)
      return result;
    const ops::MoeWorkspace draftMoe = operators.moeDecodeWorkspacePerLane(
        {h, geometry.target.experts, geometry.target.expertsPerToken,
         geometry.target.expertIntermediateSize,
         geometry.target.moeLayout, geometry.target.moeExpertFormat,
         false});
    for (size_t field = 0; field < ops::kMoeScratchFields.size(); ++field)
      put(moeScratchTensor<DecodeTensor>(field),
          draftMoe.*ops::kMoeScratchFields[field].bytes);
  }
  return result;
}

uint64_t decodeArenaBaseBytes(const RuntimeGeometry &geometry,
                             const ops::ExecutionPlans &operators) {
  uint64_t bytes = 0;
  for (uint64_t value : decodeTensorBytes(geometry, operators)) {
    bytes = checkedAdd(
        bytes, alignUp(checkedMultiply(value, kLaneCount, "decode tensor")),
        "decode arena");
  }
  return bytes;
}

namespace {

// The draft forward's projection shapes; its dynamic and selector heads
// are absent (size 0) on plain drafts, which callers skip.
std::array<ops::ProjectionShape, 8> draftProjectionShapes(const DFlashDraftLayout &d) {
  if (d.kind == DraftKind::Null)
    return {};
  if (d.kind == DraftKind::Mtp)
    // The MTP block's own shapes: the per-stream eh projection, the GQA
    // query and key/value projections, the attention output and the
    // shared expert's SwiGLU. Its mHC planes and HC head are float
    // segments the mhc kernels read directly, and its vocabulary head is
    // the target's.
    return {ops::ProjectionShape{d.hiddenSize, 2 * d.hiddenSize},
            {d.attentionSize, d.hiddenSize},
            {d.contextKvSize() / 2, d.hiddenSize},
            {d.contextKvSize() / 2, d.hiddenSize},
            {d.hiddenSize, d.attentionSize},
            {d.intermediateSize, d.hiddenSize},
            {d.intermediateSize, d.hiddenSize},
            {d.hiddenSize, d.intermediateSize}};
  return {ops::ProjectionShape{d.dynamicSize, d.hiddenSize},
          {d.qkvSize, d.hiddenSize},
          {d.contextKvSize(), d.hiddenSize},
          {d.hiddenSize, d.attentionSize},
          {d.intermediateSize, d.hiddenSize},
          {d.hiddenSize, d.intermediateSize},
          {d.selectorRank, d.hiddenSize},
          {d.hiddenSize, d.targetHiddenSize}};
}

} // namespace

ops::LinearScratchSize DecodeArena::linearScratchSize(
    const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators) {
  const auto &d = geometry.draft;
  ops::LinearScratchSize result;
  // Includes the vocabulary head shared with the draft, whose own
  // projections are affine.
  for (const auto &p : geometry.target.decodeProjections) result.include(operators.linear().decodeScratchSize(p));
  // A DSpark draft's context projections are dequantized float segments;
  // every other draft's stay affine. Nemotron's drafts carry no affine
  // projections at all (their 2688-wide hidden is off the affine tile).
  const bool nemotronDraft = geometry.target.mambaLayers != 0;
  for (const ops::ProjectionShape shape : draftProjectionShapes(d)) {
    // A plain draft's dynamic and selector projections are absent (size 0).
    if (!shape.outputSize || !shape.inputSize) continue;
    // Reserve the affine bound only where an affine decode plan can exist:
    // DFlash2's 640-wide dynamic projections are block-only float segments,
    // and validating their impossible affine form rejects the whole model.
    const bool affinePossible =
        shape.outputSize % kQ4StorageN == 0 && shape.inputSize % kQ4StorageN == 0;
    if (!nemotronDraft && affinePossible)
      result.include(operators.linear().decodeScratchSize(shape));
    // Draft checkpoint images load as AF4 blocks (affine::blockImages):
    // the GGUF decode plans need their own, larger scratch bound.
    ops::ProjectionShape block = shape;
    block.layout = ops::WeightLayout::Block32;
    block.registerFormats = block.fourBits = true;
    result.include(operators.linear().decodeScratchSize(block));
    // Small block projections take more decode splits than the tier bounds
    // reach: reserve per-split sums flatly rather than missing the kernel's
    // pick (ggufDecodeScratchSize only adds register tiers on Apple9). A
    // nemotron draft's float-segment projections stage 64 input rows
    // (gguf_float's 64-row accelerator tile), the others' 32.
    ops::LinearScratchSize splits{};
    const uint64_t stagedRows = nemotronDraft ? 64 : 32;
    splits.input = stagedRows * uint64_t{shape.inputSize} * 2;
    splits.rotated = splits.input;
    splits.sums = 64 /*rows*/ * (shape.inputSize / 32) * 32 /*splits*/;
    splits.partials = 64 /*rows*/ * uint64_t{shape.outputSize} * 4;
    result.include(splits);
  }
  return result;
}

uint32_t DecodeArena::draftStorageLanes(
    const RuntimeGeometry &geometry, const ops::ExecutionPlans &operators,
    uint32_t lanes) {
  const auto &d = geometry.draft;
  const uint32_t rows = lanes * d.queryRows();
  uint32_t storageRows = rows;
  for (const ops::ProjectionShape shape : draftProjectionShapes(d)) {
    if (!shape.outputSize || !shape.inputSize) continue;
    ops::ProjectionShape block = shape;
    block.layout = ops::WeightLayout::Block32;
    storageRows = std::max(
        storageRows, operators.linear().decodeStorageRows(rows, block));
  }
  // The draft's query stride is not a multiple of the packed lane stride:
  // a 16-row build binds eight query rows' storage in one lane's span.
  return (storageRows + ExecutionLimits::targetVerifyRows - 1) /
         ExecutionLimits::targetVerifyRows;
}

uint64_t plannedDecodeBytes(const RuntimeGeometry &geometry,
                           const ops::ExecutionPlans &operators) {
  return checkedAdd(decodeArenaBaseBytes(geometry, operators),
                    checkedAdd(DecodeArena::gateScratchBytes(geometry, operators),
                               DecodeArena::linearScratchSize(geometry, operators).bytes(),
                               "Q4 decode scratch"),
                    "planned gate scratch");
}

} // namespace richengine::model
