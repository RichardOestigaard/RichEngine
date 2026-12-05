#pragma once

#include "MaxwellMtpBuffers.hpp"
#include "Model.hpp"
#include "StateLayout.hpp"
#include "WeightImages.hpp"
#include "WeightStore.hpp"
#include "ops/DraftAttention.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/ExecutionPlans.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <array>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace richengine::model {

// RICHENGINE_VERIFY_NARROW ("1"): run a block-8 draft's verify at its
// trained eight rows (the _m8 tile) inside the compiled-sixteen engine.
// NOT shippable on a 16-compiled build — the runtime stride produces a
// degenerate trajectory (2026-10-25: acc 27.5%, hash 8310862365725899509
// vs oracle 8845173885570541823 at every width). The correct path is a
// compiled 8/8/7 geometry — verified oracle-identical and ~2× at B4 —
// which needs a per-draft-kind build variant, not a runtime stride.
inline bool allowVerifyNarrow() {
  static const bool narrow = [] {
    const char *env = std::getenv("RICHENGINE_VERIFY_NARROW");
    return env && env[0] == '1' && !env[1];
  }();
  return narrow;
}

struct DFlashDraftRingLayer final {
  // K is [head][ring_position][dimension].
  metal::MetalBuffer keys;
  // V is [head][dimension][ring_position].
  metal::MetalBuffer values;
};

// Draft-owned persistent context, paired with target state in composite caches.
class DFlashDraftRing final {
public:
  DFlashDraftRing(metal::MetalBackend &backend,
                  std::shared_ptr<StateAllocationTracker> tracker,
                  DraftStateLayout layout,
                  std::string_view label);
  ~DFlashDraftRing();
  DFlashDraftRing(const DFlashDraftRing &) = delete;
  DFlashDraftRing &operator=(const DFlashDraftRing &) = delete;

  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &layers() const noexcept {
    return layers_;
  }

private:
  std::shared_ptr<StateAllocationTracker> tracker_;
  std::vector<DFlashDraftRingLayer> layers_;
  uint64_t actualAllocatedBytes_ = 0;
};

// Which draft architecture a layout describes: DFlash2 (dynamic convolutions,
// candidate-selector codebooks, block-bidirectional attention —
// DFlashTwoDraft.{hpp,cpp}), a plain transformer DFlash draft (no
// convolutions or selector; its sliding attention layers mask the block
// rows causally, its full layer does not), DSpark (no convolutions or
// selector codebooks; block-bidirectional layers like DFlash2, plus a
// sequential Markov head that corrects each proposal position's logits with
// a low-rank bias of the previously sampled token and a confidence head the
// runtime loads but does not score) or DSpline (Tencent's DSpine: the plain
// draft's all-causal sliding layers plus a selected-prefix code bridge —
// gated adjacent writes of each position's predicted feature into its
// successor; the bridge writes run as the dspline_bridge_* kernels between
// the plain layers, the serial last-write refinement stays deferred).
enum class DraftKind : uint8_t { DFlashTwo, DFlashV1, DSpark, DSpline, Mtp, NemotronMtp, LiLiCorr, Null };

// The kind's user-facing name; Null reads "none" since the n-gram predraft
// still proposes for a draft-less family.
inline constexpr std::string_view draftKindName(DraftKind kind) {
  switch (kind) {
  case DraftKind::DFlashTwo: return "DFlash2";
  case DraftKind::DFlashV1: return "DFlash";
  case DraftKind::DSpark: return "DSpark";
  case DraftKind::DSpline: return "DSpline";
  case DraftKind::Mtp: return "MTP";
  case DraftKind::NemotronMtp: return "Nemotron MTP";
  case DraftKind::LiLiCorr: return "LiLiCorr";
  default: return "none";
  }
}

struct DFlashDraftLayout final {
  DraftKind kind = DraftKind::DFlashTwo;
  // The bitmask of layers whose current block rows attend causally (bit i
  // is layer i). Plain drafts set it from their sliding_attention layers;
  // a causal DFlash2 checkpoint sets every bit, while the original
  // block-bidirectional DFlash2 checkpoints keep zero.
  uint32_t causalLayers = 0;
  uint32_t layers = 5;
  uint32_t hiddenSize = 5120;
  uint32_t vocabularySize = 248320;
  uint32_t dynamicSize = 1280;
  uint32_t qkvSize = 6144;
  uint32_t attentionSize = 4096;
  uint32_t intermediateSize = 17408;
  uint32_t attentionHeadDimension = 128;
  float rotaryTheta = 10'000'000.0F;
  // Rotated dimension pairs per head; zero selects the full head's
  // attentionHeadDimension / 2. Qwen4's partial rotary rotates 32 pairs
  // of its 256-wide heads.
  uint32_t rotaryPairs = 0;
  uint32_t targetHiddenSize = 25600;
  uint32_t selectorRank = 256;
  uint32_t kvHeads = 8;
  // YaRN RoPE scaling (rope_parameters.rope_type "yarn" — NVIDIA's
  // Nemotron DFlash v1 draft): the declared factor the inverse
  // frequencies interpolate over (model/YarnRope.hpp), the window it
  // stretches (original_max_position_embeddings) and the draft's own
  // max_position_embeddings the attention factor's scale derives from.
  // ropeFactor <= 1 or ropeOriginalMax 0 is the unscaled "default" rope.
  float ropeFactor = 1.0F;
  uint32_t ropeOriginalMax = 0;
  uint32_t ropeMaxPosition = 0;
  // DSpark only: the Markov head's inner rank (markov_w1/markov_w2 rows of
  // vocabularySize x markovRank), the config's declared block_size (the
  // runtime dispatches the draft's verifyRows query rows — the trained
  // block's own span) and whether the rotary is the
  // interleaved (GPT-J) pairing rather than the half-split NeoX one.
  uint32_t markovRank = 0;
  uint32_t blockSize = 0;
  uint32_t ropeInterleaved = 0;
  // The trained attention window (the draft config's sliding_window): how far
  // back attention reads. The ring's physical capacity is
  // ExecutionLimits::draftRingCapacity; the effective window is clamped to it.
  uint32_t slidingWindow = ExecutionLimits::draftContextTokens;
  // The norms' epsilon: 1e-6 unless the family declares another (LFM2's
  // 1e-5, which also selects the _e5 draft kernels).
  float rmsEpsilon = 1e-6F;
  // The shared vocabulary head's logit softcap (Gemma's 30); 0 disables.
  float logitSoftcap = 0.0F;
  // The compiled kernels the draft binds (ops/DraftAttention.hpp). Makers
  // declare the pair; an Unspecified core or a shape that does not carry
  // the core's compiled geometry is rejected when the draft plans.
  ops::DraftHeadCore headCore = ops::DraftHeadCore::Unspecified;
  ops::DraftContextCore contextCore = ops::DraftContextCore::Unspecified;
  // DFlash2 only: the selector walks the whole 128-slot shard pool instead
  // of the merged top-16 when the batch has no sampled lanes (the residual
  // draw stages only kDraftCandidates). Off by default: the walk's argmax
  // was never the rejected position's target pick on the 35B-A3B decode
  // benchmark, and the wider edge table costs ~7% of decode throughput.
  bool poolSelector = false;
  // DSpline only: the selected-prefix code bridge
  // (dflash_config.selected_prefix_code_bridge): the code width the per-layer
  // reads and the codebook share, the feature writes' inner rank, the bitmask
  // of draft layers whose output a write follows (selected_prefix_feature_
  // layers, 1-based in the config) and the serial last-write refinement's
  // head_topk, kept for the deferred code_bridge_second_pass.
  uint32_t bridgeCodeSize = 0;
  uint32_t bridgeRank = 0;
  uint32_t bridgeWriteLayers = 0;
  uint32_t bridgeHeadTopk = 0;
  // DSpark only: the layer stack's per-head attention-sink bias
  // (layers.N.self_attn.attention_sink_bias, [queryHeads] bf16 — the
  // Nemotron-3.5-Lightning DSpark draft): each head's softmax denominator
  // gains exp(sink) with no K/V row, GPT-OSS style. And whether the
  // checkpoint carries the confidence head (enable_confidence_head);
  // every shipped DSpark draft except Nemotron's does.
  bool attentionSinks = false;
  bool confidenceHead = true;
  // The draft carries its own embed_tokens (has_embed_tokens — Nemotron's
  // DSpark draft trains a mask embedding the target's table lacks); the
  // block's input rows gather it instead of the target's.
  bool tokenEmbedding = false;
  // A bonus-anchor DSpark (Nemotron's, dspark_bonus_anchor): its config's
  // block_size counts the input block's rows — the anchor plus
  // block_size - 1 masks — and block row 0 is a bonus slot whose output
  // reproduces the anchor, so the proposals read block rows
  // 1..blockSize - 1. The anchor-first dialects declare emitted proposals
  // instead: their block is the anchor plus block_size masks and row 0 is
  // already a real prediction (sample_from_anchor).
  bool bonusAnchor = false;

  // The trained block's usable proposal count. A plain or DFlash2
  // block_size counts the block's query rows (the anchor among them);
  // DSpark's counts the emitted proposals. The runtime dispatches the
  // draft's verifyRows — a shorter block's tail never runs.
  [[nodiscard]] constexpr uint32_t proposalLimit() const noexcept {
    if (kind == DraftKind::Null || !blockSize)
      return ExecutionLimits::draftProposalTokens;
    const uint32_t trained =
        kind == DraftKind::DSpark
            ? (bonusAnchor ? blockSize - 1 : blockSize)
            : blockSize - 1;
    return std::min(trained, ExecutionLimits::draftProposalTokens);
  }

  // The chain verify's packed lane stride: the anchor plus the trained
  // block's proposals, rounded up to the decode kernels' eight-row tile —
  // a block-8 draft verifies eight rows per lane instead of the compiled
  // sixteen, halving the verify projections' fused-M work. A deeper block
  // keeps sixteen.
  [[nodiscard]] uint32_t verifyRows() const noexcept {
    // The trained-block verify is output-identical to the compiled
    // sixteen: verified 2026-10-25 on the 27B DFlash2 (int8 KV, 64-token
    // decode, --ane-ffn-share 0) — every width emits oracle hash
    // 8845173885570541823 at 88.7% acceptance, and all eight transcript
    // cases match the 16-row frame token-for-token. Earlier divergence
    // reports traced to a stale mixed metallib, not the stride change.
    if (!allowVerifyNarrow())
      return ExecutionLimits::targetVerifyRows;
    const uint32_t trained =
        kind == DraftKind::DSpark
            ? (bonusAnchor ? blockSize : blockSize + 1)
            : blockSize;
    return !blockSize || trained >= ExecutionLimits::targetVerifyRows
               ? ExecutionLimits::targetVerifyRows
               : (trained + 7) / 8 * 8;
  }

  // The draft forward packs at the trained block's rows — a block-8 draft
  // runs eight query rows per lane, halving its fused-M work against the
  // compiled sixteen. Verified output-identical to the 16-row draft on the
  // 27B DFlash2; a deeper block keeps sixteen.
  [[nodiscard]] constexpr uint32_t queryRows() const noexcept {
    const uint32_t trained =
        kind == DraftKind::DSpark
            ? (bonusAnchor ? blockSize : blockSize + 1)
            : blockSize;
    return !blockSize || trained >= ExecutionLimits::targetVerifyRows
               ? ExecutionLimits::targetVerifyRows
               : (trained + 7) / 8 * 8;
  }

  [[nodiscard]] constexpr uint32_t draftWindow() const noexcept {
    return slidingWindow < ExecutionLimits::draftRingCapacity
               ? slidingWindow
               : ExecutionLimits::draftRingCapacity;
  }
  [[nodiscard]] constexpr DraftStateLayout stateLayout() const noexcept {
    // A Null draft holds no ring: its layout is zero throughout, so the
    // composite snapshot neither allocates nor expects draft state.
    return kind == DraftKind::Null
               ? DraftStateLayout{}
               : DraftStateLayout{layers, kvHeads, attentionHeadDimension,
                                  draftWindow()};
  }
  [[nodiscard]] constexpr ops::DraftAttentionShape attentionShape() const noexcept {
    return {hiddenSize, dynamicSize, qkvSize, attentionSize,
            attentionSize / attentionHeadDimension, kvHeads,
            attentionHeadDimension, ropeInterleaved, draftWindow(),
            headCore, contextCore};
  }
  // The key and value columns of the fused QKV projection, all the context
  // writers read.
  [[nodiscard]] constexpr uint32_t contextKvSize() const noexcept {
    return qkvSize - attentionSize;
  }

  bool operator==(const DFlashDraftLayout &) const = default;
};

struct DFlashDecodeBuffers final {
  ops::LinearScratch linearScratch{};
  std::array<metal::MetalBuffer, 2> hidden;
  // The packed draft input rows (the lane's anchor token at each
  // queryRows-stride row 0): only the DSpline code bridge reads it, for
  // its anchor codebook substitution. Empty on every other draft kind.
  metal::MetalBuffer inputTokens;
  metal::MetalBuffer normalized;
  metal::MetalBuffer dynamic;
  metal::MetalBuffer convolved;
  metal::MetalBuffer proposalQkv;
  metal::MetalBuffer attention;
  metal::MetalBuffer projected;
  metal::MetalBuffer residual;
  metal::MetalBuffer intermediate;
  metal::MetalBuffer finalHidden;
  metal::MetalBuffer logits;
  metal::MetalBuffer selectorHidden;
  metal::MetalBuffer queryKeys;
  metal::MetalBuffer queryValues;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer gateScratch;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentKeys;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentValues;
  // MaxwellMtpDraft only: the lanes' draft positions (the pass slots'
// base), the per-state-lane stream anchors and the pass scratch.
  metal::MetalBuffer positions;
  std::array<metal::MetalBuffer,
             ExecutionLimits::maximumBatchWidth> mtpAnchors{};
  MtpDecodeScratch mtp{};
  // Optional qwen4exp DMTP row-1 inputs: persistent fp32 hmtp rows indexed
  // by state lane, plus the dispatch lane -> state lane map. hmtp empty keeps
  // every non-DMTP draft bit-identical.
  metal::MetalBuffer dmtpHmtp;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> dmtpStateLanes{};
};

struct DFlashContextBuffers final {
  ops::LinearScratch linearScratch{};
  metal::MetalBuffer capturedTargetHidden;
  metal::MetalBuffer projected;
  metal::MetalBuffer hidden;
  metal::MetalBuffer contextKv;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer retainedCounts;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentKeys;
  std::vector<std::array<metal::MetalBuffer,
                         ExecutionLimits::maximumBatchWidth>> persistentValues;
  // MaxwellMtpDraft only: the verify step's committed output tokens (the
  // retained rows' eh tokens) and the anchors each lane's pass 0 reads.
  metal::MetalBuffer outputTokens;
  std::array<metal::MetalBuffer,
             ExecutionLimits::maximumBatchWidth> mtpAnchors{};
  MtpContextScratch mtp{};
};

struct DFlashPrefillSpan final {
  uint32_t compactRow = 0;
  uint32_t rows = 0;
  uint32_t startPosition = 0;
  std::span<const DFlashDraftRingLayer> ring;
  // inputRow and inputEnd are MaxwellMtpDraft only: the span's first
  // captured row's input row (its prompt tokens sit at inputRow + i) and
  // the sequence's packed input row end (the last row's rolled token is
  // past it). anchorRow and anchor are the MTP drafts' and LiLiCorr's:
  // on the span that covers the sequence tail, the compact row whose
  // hidden state anchors the first decode plus that state lane's anchor
  // buffer. anchorRow of ~0u marks a non-tail span.
  uint32_t inputRow = 0;
  uint32_t inputEnd = 0;
  uint32_t anchorRow = ~0u;
  metal::MetalBuffer anchor;
};

struct DFlashPrefillBuffers final {
  metal::MetalBuffer capturedTargetHidden;
  metal::MetalBuffer projectionSums;
  metal::MetalBuffer projected;
  metal::MetalBuffer hidden;
  metal::MetalBuffer contextKv;
  metal::MetalBuffer contextQkv;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  // RICHENGINE_PREFILL_FAST_INT8 operand buffers (empty when the flag is off).
  ops::LinearScratch linearScratch{};
  // MaxwellMtpDraft only: the packed input tokens (its rolled-token
  // gathers) and the context scratch at kMtpPrefillChunk rows.
  metal::MetalBuffer inputTokens;
  MtpContextScratch mtp{};
};

} // namespace richengine::model
