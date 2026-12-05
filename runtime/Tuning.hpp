#pragma once

// Central registry of the engine's RICHENGINE_* development/tuning knobs.
// Call sites take tuning().field instead of reading the environment: the
// snapshot is built once per process (function-local static), the same
// once-read semantics the scattered `static const` reads had. Flag
// conventions are preserved from Env.hpp — a "(presence)" comment means
// envFlag, "=1" means envFlagOn, a bare name means envUint parse-or-default.
//
// RICHENGINE_MAX_BATCH_WIDTH is the process admission ceiling resolved in
// engine/Bootstrap.mm before the runtime exists: a positive integer narrows
// the configured or memory-afforded width, clamped to the compiled ABI. It
// cannot widen a width4 build; use the opt-in width8 engine for lanes 5-8.

#include "Env.hpp"
#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace richengine {

// The staged 64-row GGUF decode tile is production policy at the four-lane
// geometry, where the 16-row verify stride already reaches it. Width-8 lane
// experiments keep it opt-in: their verify stride is eight rows, so widths
// 5-8 are the first batch shapes that pad into the tile. A build may override
// the default with RICHENGINE_GGUF_DECODE64_DEFAULT; the runtime knob is
// RICHENGINE_GGUF_DECODE64=1/0.
#ifdef RICHENGINE_GGUF_DECODE64_DEFAULT
inline constexpr bool kGgufDecode64Default = RICHENGINE_GGUF_DECODE64_DEFAULT != 0;
#else
inline constexpr bool kGgufDecode64Default = RICHENGINE_MAXIMUM_BATCH_WIDTH <= 4;
#endif

// RICHENGINE_MOE_INDIRECT_DISPATCH policy: Auto (the default) lets the
// execution plans arm live-tile dispatch on measured device/model/checkpoint
// combinations only, Off disables it everywhere, and any other present value
// ("1", "on", ...) forces it on every eligible path — the previous presence
// flag's behavior.
enum class MoeIndirectDispatchMode : uint8_t { Auto, Off, On };

struct Tuning {
  // ops/MoE.cpp, ops/ExecutionPlans.cpp
  bool moeStats = false;      // RICHENGINE_MOE_STATS=1
  bool moePackedOff = false;  // RICHENGINE_MOE_PACKED_OFF (presence)
  uint32_t moeUnionCap = 0;   // RICHENGINE_MOE_UNION
  uint32_t moeTopK = 0;       // RICHENGINE_MOE_TOPK
  // A verify step's grouping routes each lane's live rows alone
  // (moe_group_routes_verified): measured +10-13% decode on Ornith, token
  // parity — default on, opt-out for A/B.
  bool moeVerifiedRows = true;  // RICHENGINE_MOE_VERIFIED_ROWS_OFF (presence)
  // A/B candidate (NEW_DSP_FINDINGS.md §8): the shared expert leaves the
  // tiled route loop for one dense dispatch per lane block
  // (moe_shared_*_q4). Affine64 targets only.
  bool moeSharedDense = false;  // RICHENGINE_MOE_SHARED_DENSE (presence)
  // engine/Scheduler.cpp: pack a decode batch by mask exchange, not
  // constraint mode — a GPU-DFA constrained lane joins free lanes instead of
  // splitting the command (NEW_DSP_FINDINGS.md §3.4). Default on, opt-out
  // for A/B.
  bool mixedDecodePack = true;  // RICHENGINE_MIXED_DECODE_PACK_OFF (presence)
  // ops/MoE.cpp, ops/MoE.hpp: the staged, unpacked gate and up passes run the
  // fused `_gu` tile (measured −7% at a 512-row GGUF prefill chunk, bitwise
  // outputs on the gguf-moe suite) — default on, opt-out for A/B.
  bool moeGgufFused = true;       // RICHENGINE_MOE_GGUF_FUSED_OFF (presence)
  // Composition-invariant staged GGUF prefill: column tiles stay off and
  // ragged dense shared blocks run zero-padded. Default on; OFF restores
  // the old row-count-dependent tiles for A/B measurement.
  bool moeInvariantPrefillOff = false; // RICHENGINE_MOE_INVARIANT_PREFILL_OFF (presence)
  std::string_view moeGgufTile;   // RICHENGINE_MOE_GGUF_TILE=register|staged
  // ops/ExecutionPlans.cpp: GGUF decode plans take 32-row expert tiles
  // (wideGgufDecode) so a hot expert's weights stream once, for A/Bs.
  bool moeDecodeM32 = false;      // RICHENGINE_MOE_DECODE_M32 (presence)
  // ops/ExecutionPlans.cpp: forces the four-simdgroup affine expert tiles
  // (moe_expert_*_sg4) on families that default to eight, for A/Bs.
  bool moeSg4 = false;            // RICHENGINE_MOE_SG4 (presence)
  // ops/MoE.cpp, metal/kernels/shared/moe.metal: affine decode gathers and
  // expert tiles size to a partial expert tile's live rows (1/2/4/8) instead
  // of always staging eight. Affine-layout MoE only — GGUF decode already
  // live-row-specializes. A/B candidate; Ornith 35B (Block32) never takes it.
  bool moeSmallRows = false;      // RICHENGINE_MOE_SMALL_ROWS (presence)
  // ops/ExecutionPlans.cpp, metal/kernels/shared/moe.metal: wide decode
  // batches route through the 16x64 score tile, halving router weight
  // re-reads versus the 8x32 tile. Affine-layout MoE only — GGUF decode
  // routes through gguf_float_f32 instead. A/B candidate.
  bool moeRouteM16 = false;       // RICHENGINE_MOE_ROUTE_M16 (presence)
  // ops/MoE.cpp, metal/kernels/{shared,decode}/*moe*.metal: decode expert
  // passes launch tile-major — threadgroups sweep an expert tile's column
  // blocks for every grouped tile at one column, so same-expert row-tiles
  // read identical weight slices back-to-back (L2 reuse) instead of each
  // tile streaming its whole slab before the next. Ungated latent GGUF
  // experts use it by default; the flag opts other layouts in.
  bool moeTileMajor = false;      // RICHENGINE_MOE_TILE_MAJOR (presence)
  bool moeTileMajorOff = false;   // RICHENGINE_MOE_TILE_MAJOR_OFF (presence)
  // ops/MoE.cpp, metal/kernels/shared/moe*.metal: affine decode gate/up
  // reads each grouped row's input through grouped_routes; fused GGUF decode
  // resolves its column tiles indirectly and sparsely gathers the rest.
  // A/B candidate.
  bool moeIndirectGather = false; // RICHENGINE_MOE_INDIRECT (presence)
  // ops/MoE.cpp, ops/ExecutionPlans.cpp, metal/kernels/shared/moe.metal:
  // staged GGUF decode plans launch their expert passes on grids the
  // grouping kernel writes after the live tile count, sizing the launches
  // to the step's live tiles. Excludes prefill/canvas, register, streamed,
  // packed, int8 and fused GGUF indirect gather (_gu_i). RICHENGINE_MOE_
  // INDIRECT_DISPATCH=auto|0|<anything else>: auto arms it on measured
  // device/model/checkpoint combinations only (ops/ExecutionPlans.cpp).
  MoeIndirectDispatchMode moeIndirectDispatch = MoeIndirectDispatchMode::Auto;
                                                 // RICHENGINE_MOE_INDIRECT_DISPATCH=auto|0|<other>
  // The affine scores tiles fold the shared-expert scalar gate in as a 257th
  // column; OFF makes the select re-dot the input instead. A/B candidate.
  bool moeFoldedGate = true;    // RICHENGINE_MOE_FOLDED_GATE_OFF (presence)
  // ops/GDN.cpp, model/RuntimeArenas.hpp
  uint32_t gdnChunked = 0;    // RICHENGINE_GDN_CHUNKED
  // model/TargetModelHybrid.cpp, ops/GDN.cpp: split the GDN input
  // projection's z-gate columns into their own GEMV, dispatched un-barriered
  // beside the ALU-bound recurrent scan (the lithos-metal overlap). Opt-in;
  // RICHENGINE_SPAN_BARRIERS is what lets the sibling dispatches overlap.
  bool gdnZSplit = false;     // RICHENGINE_GDN_ZSPLIT (presence)
  // ops/Linear.cpp, ops/LinearGguf.cpp
  bool ggufPackedOn = false;  // RICHENGINE_GGUF_PACKED_ON (presence)
  bool ggufPackedOff = false; // RICHENGINE_GGUF_PACKED_OFF (presence)
  // ops/LinearGguf.cpp: Apple10 decode steps of 33-64 rows use the staged
  // tile's 64-row height instead of the register tile. Production width four
  // defaults on; width-eight experiment binaries default off.
  bool ggufDecode64 = kGgufDecode64Default; // RICHENGINE_GGUF_DECODE64=1/0
  // ops/LinearGguf.cpp BF16 float-projection A/B geometry. These variants
  // serve bf16-weight draft projections; f32 target projections keep the
  // production kernels.
  uint32_t ggufFloatNaStep = 32; // RICHENGINE_GGUF_FLOAT_NA_STEP (32/64/128)
  uint32_t ggufFloatSplits = 16; // RICHENGINE_GGUF_FLOAT_SPLITS (16/8/4)
  // ops/Linear.cpp, model/RuntimeArenas.hpp
  bool prefillFastInt8 = false; // RICHENGINE_PREFILL_FAST_INT8 (presence)
  // Vetoes prefillFastInt8 even when a family maker promotes it on: the
  // rollback path for a per-family default (PROMOTION.md). Presence.
  bool prefillFastInt8Off = false; // RICHENGINE_PREFILL_FAST_INT8_OFF (presence)
  // ops/PagedAttention.cpp: opt-in INT8-query (q8q) attention scoring on
  // INT8 pages — RICHENGINE_Q8Q_ATTENTION (presence), and the
  // pages-per-split at which a split's query quantization pays —
  // RICHENGINE_Q8Q_ATTENTION_PAGES (0 keeps the measured default).
  bool q8qAttention = false;      // RICHENGINE_Q8Q_ATTENTION (presence)
  uint32_t q8qAttentionPages = 0; // RICHENGINE_Q8Q_ATTENTION_PAGES
  // ops/Linear.cpp
  bool prefillQ4M64 = false;  // RICHENGINE_PREFILL_Q4_M64 (presence)
  // Opt-in prefill experiments: >1 splits K across that many threadgroups of
  // each prefill tile (the *_ksplit kernels' fp32 partials + reduce), >0
  // loops column tiles inside that many threadgroups per row tile
  // (the *_persist kernels; 1 picks a per-core heuristic).
  uint32_t prefillQ4Ksplit = 0;     // RICHENGINE_PREFILL_Q4_KSPLIT
  uint32_t prefillQ4Persistent = 0; // RICHENGINE_PREFILL_Q4_PERSISTENT
  // metal/MetalEncode.mm
  bool icbOff = false;          // RICHENGINE_ICB_OFF (presence)
  bool mtl4 = false;            // RICHENGINE_MTL4_OFF disables (default on)
  // Baked spans replay while another command is in flight: the parameter
  // arena and ICB of the submission's parity bank are built on first use, so
  // a backend that never overlaps pays nothing for the second bank. Off
  // restores the GPU-idle-only replay.
  bool spanBankOff = false;     // RICHENGINE_SPAN_BANK_OFF (presence)
  // A baked span barriers a command only where its bytes overlap an earlier
  // command's since the last barrier. Real spans are chains (N-1 of N
  // barriers needed), so this is opt-in until a graph with independent
  // branches shows a win.
  bool spanBarriers = false;    // RICHENGINE_SPAN_BARRIERS (presence)
  // Event-bearing commands on the Metal 4 encoder (queue-level signal/wait
  // between the split's commits). Off keeps the Metal 3 encoder.
  bool mtl4Events = false;      // RICHENGINE_MTL4_EVENTS (presence)
  bool preparedCacheOff = false; // RICHENGINE_PREPARED_CACHE_OFF (presence)
  bool opTimings = false;       // RICHENGINE_OP_TIMINGS=1
  bool gpuSpans = false;        // RICHENGINE_GPU_SPANS (presence)
  bool metalInlineEventSignals = false; // RICHENGINE_METAL_INLINE_EVENT_SIGNALS (presence)
  bool metalGpuTimeline = false;        // RICHENGINE_METAL_GPU_TIMELINE (presence)
  bool metalGpuTimelineSplitWaits = false; // RICHENGINE_METAL_GPU_TIMELINE_SPLIT_WAITS (presence)
  bool metalShaderValidation = false;   // MTL_SHADER_VALIDATION (presence)
  // GGUF decode projections (ops/Linear.cpp's Block32 decode plans) ride
  // GPU-encoded spans by default: the host-baked ICB replay produces no
  // output for these kernels on this driver (ISSUES.md), while the commands
  // gpu_encode writes on device replay correctly (verified bitwise on the
  // gguf-moe suite). GGUF prefill chunks keep the suspension; RICHENGINE_GPU_SPANS
  // still covers them, and *_OFF is the A/B escape hatch. Still suppressed
  // under MTL_SHADER_VALIDATION (MetalEncode.mm::gpuSpansEnabled).
  bool ggufDecodeGpuSpans = true; // RICHENGINE_GGUF_DECODE_GPU_SPANS_OFF disables (default on)
  // ops/PagedAttention.cpp: the kv4/g6 16-row chain verify splits its two
  // fused-row passes across two threadgroups (the _r2 kernels), halving the
  // tile's threadgroup footprint so two groups share a core. Measured 1.40x
  // at 4K history, 1.36x at 32K, 1.24x at 131K on the q8 attention harness.
  // Off restores the single-group split.
  bool verifySplitR2Off = false; // RICHENGINE_VERIFY_SPLIT_R2_OFF (presence)
  // model/RuntimeEncodeVerify.mm: the verify round's GPU-DFA mask pass
  // launches through an indirect grid written on-device by
  // decode_dfa_mask_grid, which also consumes the lanes' GPU forced spans.
  bool gpuDecodeGrid = false;   // RICHENGINE_GPU_DECODE_GRID_OFF disables (default on)
  // model/RuntimeEncodeVerify.mm: decode_step_pack mirrors each lane's
  // acceptance output into a device params block the next step's
  // verify-input pass binds for its anchor and live rows — the encode
  // carries no host-readback dependency on the previous step.
  bool deviceVerifyParams = false; // RICHENGINE_DEVICE_VERIFY_PARAMS_OFF disables (default on)
  // model/RuntimeImpl.hpp: a Full-mode constrained batch whose lanes all
  // carry a GPU DFA and owe no host-pushed forced span encodes draft,
  // verify and commit as one command — decode_dfa_span_apply moves the
  // forced-span patch on-device and the WaitingMask stage never opens.
  // Unset keeps the three-command split.
  bool dfaMerge = false;          // RICHENGINE_DFA_MERGE_OFF disables (default on)
  // model/RuntimeEncodeVerify.mm, kernels/decode/dfa.metal: a Full-mode
  // DFA lane's mask rows gate each token on the grammar's termination
  // bound (the CONSTRAINT_DFA frame's per-state cost table) fitting under
  // the lane's remaining output budget — a JSON or tool call the budget
  // cannot finish is refused instead of truncated mid-value. Its absence
  // is the A/B opt-out: rows keep the plain grammar walk.
  bool dfaBudgetOff = false;      // RICHENGINE_DFA_BUDGET_OFF (presence)
  // model/Runtime.mm: a greedy DFA lane whose pending GPU forced span
  // covers its whole proposal budget takes every live proposal row from
  // the span, so when every lane of a batch qualifies the draft embedding
  // and forward encode nothing the verify stage reads and are skipped.
  bool dfaSpanSkipDraft = false;  // RICHENGINE_DFA_SPAN_SKIP_DRAFT_OFF disables (default on)
  // ops/Embedding.cpp: a presence flag restores the pre-anchor-fill verify
  // routing (every row live), the A/B kill switch for the anchor-fill path.
  bool verifyAllLive = false;   // RICHENGINE_VERIFY_ALL_LIVE (presence)
  // model/RuntimeEncodeVerify.mm, model/TargetModel.cpp: the fused greedy
  // head's all-or-nothing rule becomes per-lane — the *_logits kernel
  // variants write the rows of sampled, penalized and constrained lanes
  // beside the argmax partials, so one such lane no longer forfeits the
  // fused head for the whole packed batch. Opt-in A/B: absent keeps the
  // whole batch unfused whenever any lane needs logits.
  bool headPerLane = false;     // RICHENGINE_HEAD_PER_LANE (presence)
  // model/RuntimeEncodeVerify.mm, model/TargetModel.cpp,
  // metal/kernels/decode/sampling.metal: the 64-row affine fused head splits
  // the vocabulary projection's K in two and reuses the logits buffer as the
  // first split's fp32 partials, avoiding the half-precision m64h tile.
  // Measured on Ornith 35B B4 (the only width it engages): 53.23 ms vs
  // 52.93 ms baseline — no win, tokens bitwise identical. Kept off.
  bool headKsplit = false;      // RICHENGINE_HEAD_KSPLIT (presence)
  // metal/CommandGraph.hpp
  bool patchableOff = false;    // RICHENGINE_PATCHABLE_OFF (presence)
  // model/TargetModelGemma.cpp
  bool gemmaSkipAttn = false;   // RICHENGINE_GEMMA_SKIP_ATTN (presence)
  bool gemmaSkipMoe = false;    // RICHENGINE_GEMMA_SKIP_MOE (presence)
  bool gegluOff = false;        // RICHENGINE_GEGLU_OFF (presence)
  // model/TargetModel.cpp, model/TargetModelGemma.cpp
  bool noFusedGate = false;     // RICHENGINE_NO_FUSED_GATE (presence)
  // ops/Canvas.cpp A/B gates: on by default, =0 selects the old kernel.
  bool canvasEmbedHist = true;  // RICHENGINE_CANVAS_EMBED_HIST
  bool canvasStatsFused = true; // RICHENGINE_CANVAS_STATS_FUSED
  // model/RuntimeImpl.hpp canvas policy (model/RuntimeDiffusion.mm consumes).
  uint32_t canvasStepsPerCmd = 4;   // RICHENGINE_CANVAS_STEPS_PER_CMD, clamped 1..4
  bool canvasPrefixExit = true;     // RICHENGINE_CANVAS_PREFIX_EXIT, =0 disables
  bool canvasCommitTail = true;     // RICHENGINE_CANVAS_COMMIT_TAIL, =0 disables
  bool canvasSpeculativePrefill = true; // RICHENGINE_CANVAS_SPECULATIVE_PREFILL, =0 disables
  std::string_view canvasProfile;   // RICHENGINE_CANVAS_PROFILE
  float canvasExitStable = 0.9F;    // RICHENGINE_CANVAS_EXIT_STABLE (else profile default)
  bool canvasDriftExit = false;     // RICHENGINE_CANVAS_EXIT_DRIFT=1 (else profile default)
  uint32_t canvasMaxSteps = 0;      // RICHENGINE_CANVAS_MAX_STEPS (else profile default)
  std::string_view canvasProbe;     // RICHENGINE_CANVAS_PROBE
  bool canvasTiming = false;        // RICHENGINE_CANVAS_TIMING (presence)
  // ops/LfmConv.cpp: the chain verify mixer writes the out-projection's
  // Table16 operand itself (verify_lfm_conv_v4_table16) when the consumer's
  // plan wants it — a register-tile out_proj then skips its
  // decode_linear_gguf_prepare dispatch per conv layer. Measured −0.2…1.9%
  // decode on LFM2.5-24B; bitwise-identical.
  bool convFuse = false;            // RICHENGINE_CONV_FUSE_OFF disables (default on)
  // model/RuntimeImpl.hpp speculative-decode policy
  bool verifyTreeSet = false;       // RICHENGINE_VERIFY_TREE (presence)
  bool verifyTree = false;          // RICHENGINE_VERIFY_TREE=1
  bool adaptiveProposals = true;    // RICHENGINE_ADAPTIVE_PROPOSALS, =0 disables
  bool ngramPredraft = true;        // RICHENGINE_NGRAM_PREDRAFT, =0 disables
  bool draftBypass = true;          // RICHENGINE_DRAFT_BYPASS, =0 disables
  bool gpuPredraft = true;          // RICHENGINE_GPU_PREDRAFT, =0 disables
  // The predraft dispatches chain inside the committed step's own command
  // (draft_predraft_pack stages inputs from the step pack) instead of a
  // second submission in the host's result-handling gap.
  bool chainPredraft = true;        // RICHENGINE_CHAIN_PREDRAFT, =0 disables
  // GPU-DFA constraint scope (model/RuntimeImpl.hpp): "full" computes the
  // lane's masks and forced spans on the GPU, "forced" keeps the host mask
  // round trip and only derives forced spans and the automaton state
  // on-device, "off" drops every DFA. Anything else is "full".
  std::string_view dfaMode;         // RICHENGINE_DFA_MODE
  double draftBypassExpect = 0.15;  // RICHENGINE_DRAFT_BYPASS_EXPECT
  double ngramDraftExpect = 4.0;    // RICHENGINE_NGRAM_DRAFT_EXPECT
  // A DSpark draft's confidence head scores each emitted proposal when
  // set; positions whose head sigmoid falls under it cut the lane's
  // proposal suffix before verify (draft_conf_score + VerifyRowsParams's
  // conf_min). 0 disables.
  double draftConfMin = 0.0;        // RICHENGINE_DRAFT_CONF_MIN
  double verifyCostScale = 1.0;     // RICHENGINE_VERIFY_COST_SCALE
  // LiLiCorr's lattice-walk softmax confidence floor: the first proposal
  // under it cuts the lane's suffix before verify. 0 disables.
  double lilicorrPmin = 0.0;        // RICHENGINE_LILICORR_PMIN
  uint32_t ngramWarmup = 8;         // RICHENGINE_NGRAM_WARMUP
  double ngramTreeMin = 1.0;        // RICHENGINE_NGRAM_TREE_MIN
  // The cross-request corpus (model/NgramIndex.hpp): 0 keeps it off, 1
  // lets every greedy lane draft from it, 2 only lanes carrying
  // RequestNgramCorpusHint. CORPUS_ALL indexes the finished stream whole
  // (prompt + output — tool results included); the default indexes the
  // emitted span only. CORPUS_MARGIN is AgSpec's preference margin: the
  // corpus match's pattern must beat the live match's by that many tokens.
  uint32_t ngramCorpus = 0;         // RICHENGINE_NGRAM_CORPUS
  bool ngramCorpusAll = false;      // RICHENGINE_NGRAM_CORPUS_ALL (presence)
  uint32_t ngramCorpusMargin = 5;   // RICHENGINE_NGRAM_CORPUS_MARGIN
  bool ngramCorpusSessionGate = true; // RICHENGINE_NGRAM_CORPUS_SESSION_GATE
  bool ngramCorpusLive = true;      // RICHENGINE_NGRAM_CORPUS_LIVE
  // Per-lane n-gram/draft mixing: when the batch stays drafted, a lane
  // whose n-gram score beats the draft EWMA still gets the n-gram chain —
  // the draft forward ran anyway, so the better proposal set is free.
  bool ngramMix = true;             // RICHENGINE_NGRAM_MIX
  // Backward-extension scan cap for exact-match chains. UINT32_MAX preserves
  // the uncapped legacy scan; experiments set 64 or another finite bound.
  uint32_t ngramExtensionCap = UINT32_MAX; // RICHENGINE_NGRAM_EXTENSION_CAP
  // The draft forward's share of a drafted step (ρ): all-ngram
  // displacement clears the mixed total discounted by it — a proposer
  // slightly under the draft's score can still win because skipping the
  // draft pass refunds its cost.
  double ngramDraftCost = 0.1;      // RICHENGINE_NGRAM_DRAFT_COST
  // Let a displaced drafted batch emit the n-gram comb tree — off by
  // default: the tree verify path is exercised only on Null drafts.
  bool ngramTreeDrafted = false;    // RICHENGINE_NGRAM_TREE_DRAFTED
  double treeAcceptMin = 0.0;       // RICHENGINE_TREE_ACCEPT_MIN
  double treeAcceptMax = 6.0;       // RICHENGINE_TREE_ACCEPT_MAX
  // Presence flags for the threshold knobs above: a family's ModelTuning
  // value is the default and an explicitly set variable overrides it.
  bool draftBypassExpectSet = false;
  bool draftConfMinSet = false;
  bool verifyCostScaleSet = false;
  bool lilicorrPminSet = false;
  bool ngramDraftExpectSet = false;
  bool ngramWarmupSet = false;
  bool ngramTreeMinSet = false;
  bool treeAcceptMinSet = false;
  bool treeAcceptMaxSet = false;
  // model/RuntimeImpl.hpp debug gates
  bool treeDebug = false;           // RICHENGINE_TREE_DEBUG (presence)
  bool draftDebug = false;          // RICHENGINE_DRAFT_DEBUG (presence)
  bool draftConf = false;           // RICHENGINE_DRAFT_CONF (presence)
  bool verifyBudgetDebug = false;   // RICHENGINE_VERIFY_BUDGET_DEBUG=1
  std::string treeSkip;             // RICHENGINE_TREE_SKIP
  bool aneDebug = false;            // RICHENGINE_ANE_DEBUG (presence)
  bool ngramDebug = false;          // RICHENGINE_NGRAM_DEBUG (presence)
  uint32_t aneWaitMs = 3;           // RICHENGINE_ANE_WAIT_MS
  const char *aneMedusa = nullptr;  // RICHENGINE_ANE_MEDUSA path
  const char *anePredraft = nullptr; // RICHENGINE_ANE_PREDRAFT path
  const char *aneDspark = nullptr;  // RICHENGINE_ANE_DSPARK path
  bool diffusionAr = false;         // RICHENGINE_DIFFUSION_AR=1
  // model/DFlashTwoDraft.cpp
  bool dflashPoolSet = false;       // RICHENGINE_DFLASH_POOL (presence)
  bool dflashPool = false;          // RICHENGINE_DFLASH_POOL=1
  // Registered for completeness; the call sites below live in engine/ or in
  // model/*.mm files outside the conversion scope and still read the
  // environment directly.
  bool submitAhead = false;         // RICHENGINE_SUBMIT_AHEAD — engine/Engine.cpp
  bool decodeRing2 = false;         // RICHENGINE_DECODE_RING2_OFF disables (default on) — engine/Engine.cpp
  bool decodeTiming = false;        // RICHENGINE_DECODE_TIMING — model/Runtime.mm
  bool headFusedOff = false;        // RICHENGINE_HEAD_FUSED_OFF — model/RuntimeEncode.mm
  bool proposalCapSet = false;      // RICHENGINE_PROPOSAL_CAP (presence) — model/Runtime.mm
  uint32_t proposalCap = 0;         // RICHENGINE_PROPOSAL_CAP — model/Runtime.mm
  bool denyDebug = false;           // RICHENGINE_DENY_DEBUG — engine/
  // RICHENGINE_SYSTEMONE_WINDOW — server/frontend.py caps /v1/systemone's
  // in-flight questions below the preparation bound; the runtime never
  // reads it.
  // model/Qwen4Exp.cpp QSA opt-ins (experimental):
  // Cross-layer index reuse (IndexCache): every Nth full-attention layer
  // runs the indexer's select; the N-1 layers after it reuse its block
  // lists. 0 or 1 keeps per-layer selection.
  uint32_t qsaIndexShare = 0;       // RICHENGINE_QSA_INDEX_SHARE
  // Fused score+top-k selection for verify (one dispatch, no scores
  // buffer round trip); the score+select pair stays for prefill.
  bool qsaFusedTopk = false;        // RICHENGINE_QSA_FUSED_TOPK (presence)
  // Decode-time sliding window over the indexer's selection (Kara-style):
  // after selection, a row keeps only its newest window blocks plus the
  // first sink blocks. In BLOCK_INDEXER_BLOCK blocks; 0 disables.
  uint32_t qsaDecodeWindow = 0;     // RICHENGINE_QSA_DECODE_WINDOW
  uint32_t qsaDecodeWindowSink = 0; // RICHENGINE_QSA_DECODE_WINDOW_SINK
  // Page-probe prefilter inside the fused selection (LOCKS-style: only
  // pages whose first block probes high enough get their blocks scored).
  bool qsaLocks = false;            // RICHENGINE_QSA_LOCKS (presence)
  // engine/Engine.cpp: a finished request publishes its recurrent state at
  // the generation's last full page (SuffixReplay), so the next turn
  // resumes there instead of replaying the whole suffix. Experimental.
  bool suffixReplay = false;        // RICHENGINE_SUFFIX_REPLAY (presence)
  // engine/Engine.cpp sharedPrefillBoundary: revert to prompt-only
  // comparison (no junctions over shared generated history). Opt-out.
  bool noHistoryJunctions = false;  // RICHENGINE_NO_HISTORY_JUNCTIONS (presence)
  // ops/LinearGguf.cpp, model/TargetModel.cpp: an all-score batch's head
  // dispatches only the quant tiles holding a wanted logit column.
  bool scoreGather = false;         // RICHENGINE_SCORE_GATHER=1
  // metal/kernels/shared/gguf_score.metal: the same restriction as one
  // gather dispatch over the wanted columns, the fused variant folding the
  // final RMS norm into it.
  bool scoreTensor = false;         // RICHENGINE_SCORE_TENSOR=1
  bool scoreFused = false;          // RICHENGINE_SCORE_FUSED=1
  // ops/LinearGguf.cpp: GGUF decode tiles take their packed-operand
  // (tensor-operand) variants for the formats that have one — the
  // SCORE_GATHER head's dispatch among them. RICHENGINE_GGUF_PACKED_ON's
  // enablement scoped to the score pathway's kernels.
  bool scoreTensorPrefill = false;  // RICHENGINE_SCORE_TENSOR_PREFILL=1
  // Kernel geometry the registry can reshape at process start
  // (ExecutionGeometry.h's table). The draft split count reaches
  // draft.metal as the Metal function constant
  // RICHENGINE_DRAFT_SPLITS_FUNCTION_CONSTANT (MetalEncode.mm) — workspace,
  // dispatch and kernel read the same snapshot. The verify/prefill maxima
  // only cap downward: workspaces stay sized for the compile-time maximum
  // and the shaders' contract bounds stay the baked ones.
  uint32_t draftAttentionSplits =
      RICHENGINE_DRAFT_ATTENTION_SPLITS;  // RICHENGINE_DRAFT_SPLITS
  uint32_t verifySplitsMax =
      RICHENGINE_VERIFY_ATTENTION_MAXIMUM_SPLITS;  // RICHENGINE_VERIFY_SPLITS_MAX
  uint32_t prefillSplitsMax =
      RICHENGINE_PREFILL_ATTENTION_MAXIMUM_SPLITS;  // RICHENGINE_PREFILL_SPLITS_MAX
  // Pages of history one dense prefill split covers — 0 takes the
  // generation's measured default (ExecutionPlans::prefillPagesPerSplit);
  // RICHENGINE_PREFILL_PAGES_PER_SPLIT overrides on any tier.
  uint32_t prefillPagesPerSplit = 0;  // RICHENGINE_PREFILL_PAGES_PER_SPLIT
  // The install's measured affine Linear plans, written into tuning.json by
  // the autotune's kernel pass (install/autotune.py) as
  // "{{output, input}, rows, LinearPhase::X, LinearEpilogue::Y}="
  // "{LinearTile::Z, groups, LinearSimdgroups::W, splits}" entries separated
  // by ';' — tune-kernels' report text verbatim. ops/DeviceTuning.cpp
  // parses it once and lets an entry outrank the shipped measured tables.
  const char *linearPlans = nullptr;  // RICHENGINE_LINEAR_PLANS
};

namespace detail {

inline Tuning makeTuning() {
  // On-by-default knobs: "0" is the only disabling value; any other set
  // value (including "1" and the empty string) leaves them on.
  const auto unlessZero = [](const char *name) {
    const char *value = std::getenv(name);
    return !(value && std::string_view(value) == "0");
  };
  const auto stringOrEmpty = [](const char *name) -> std::string_view {
    const char *value = std::getenv(name);
    return value ? std::string_view(value) : std::string_view{};
  };
  Tuning t;
  t.moeStats = envFlagOn("RICHENGINE_MOE_STATS");
  t.moePackedOff = envFlag("RICHENGINE_MOE_PACKED_OFF");
  t.moeUnionCap = envUint("RICHENGINE_MOE_UNION", 0);
  t.moeTopK = envUint("RICHENGINE_MOE_TOPK", 0);
  t.moeVerifiedRows = !envFlag("RICHENGINE_MOE_VERIFIED_ROWS_OFF");
  t.moeSharedDense = envFlag("RICHENGINE_MOE_SHARED_DENSE");
  t.mixedDecodePack = !envFlag("RICHENGINE_MIXED_DECODE_PACK_OFF");
  t.moeGgufFused = !envFlag("RICHENGINE_MOE_GGUF_FUSED_OFF");
  t.moeInvariantPrefillOff = envFlag("RICHENGINE_MOE_INVARIANT_PREFILL_OFF");
  t.moeGgufTile = stringOrEmpty("RICHENGINE_MOE_GGUF_TILE");
  t.moeDecodeM32 = envFlag("RICHENGINE_MOE_DECODE_M32");
  t.moeSg4 = envFlag("RICHENGINE_MOE_SG4");
  t.moeSmallRows = envFlag("RICHENGINE_MOE_SMALL_ROWS");
  t.moeRouteM16 = envFlag("RICHENGINE_MOE_ROUTE_M16");
  t.moeTileMajor = envFlag("RICHENGINE_MOE_TILE_MAJOR");
  t.moeTileMajorOff = envFlag("RICHENGINE_MOE_TILE_MAJOR_OFF");
  t.moeIndirectGather = envFlag("RICHENGINE_MOE_INDIRECT");
  if (const char *value = std::getenv("RICHENGINE_MOE_INDIRECT_DISPATCH")) {
    const std::string_view mode(value);
    t.moeIndirectDispatch = mode == "auto" ? MoeIndirectDispatchMode::Auto
        : mode == "0" ? MoeIndirectDispatchMode::Off : MoeIndirectDispatchMode::On;
  }
  t.moeFoldedGate = !envFlag("RICHENGINE_MOE_FOLDED_GATE_OFF");
  t.gdnChunked = envUint("RICHENGINE_GDN_CHUNKED", 0);
  t.ggufPackedOn = envFlag("RICHENGINE_GGUF_PACKED_ON");
  t.ggufPackedOff = envFlag("RICHENGINE_GGUF_PACKED_OFF");
  t.ggufDecode64 = envUint("RICHENGINE_GGUF_DECODE64", kGgufDecode64Default ? 1 : 0) != 0;
  t.ggufFloatNaStep = envUint("RICHENGINE_GGUF_FLOAT_NA_STEP", 32);
  t.ggufFloatSplits = envUint("RICHENGINE_GGUF_FLOAT_SPLITS", 16);
  t.prefillFastInt8 = envFlag("RICHENGINE_PREFILL_FAST_INT8");
  t.prefillFastInt8Off = envFlag("RICHENGINE_PREFILL_FAST_INT8_OFF");
  t.q8qAttention = envFlag("RICHENGINE_Q8Q_ATTENTION");
  t.q8qAttentionPages = envUint("RICHENGINE_Q8Q_ATTENTION_PAGES", 0);
  t.prefillQ4M64 = envFlag("RICHENGINE_PREFILL_Q4_M64");
  t.prefillQ4Ksplit = envUint("RICHENGINE_PREFILL_Q4_KSPLIT", 0);
  t.prefillQ4Persistent = envUint("RICHENGINE_PREFILL_Q4_PERSISTENT", 0);
  t.icbOff = envFlag("RICHENGINE_ICB_OFF");
  // A/B-measured winners default on; the *_OFF flag is the escape hatch.
  t.mtl4 = !envFlag("RICHENGINE_MTL4_OFF");
  t.spanBankOff = envFlag("RICHENGINE_SPAN_BANK_OFF");
  t.spanBarriers = envFlag("RICHENGINE_SPAN_BARRIERS");
  t.mtl4Events = envFlag("RICHENGINE_MTL4_EVENTS");
  t.preparedCacheOff = envFlag("RICHENGINE_PREPARED_CACHE_OFF");
  t.verifySplitR2Off = envFlag("RICHENGINE_VERIFY_SPLIT_R2_OFF");
  t.opTimings = envFlagOn("RICHENGINE_OP_TIMINGS");
  t.gpuSpans = envFlag("RICHENGINE_GPU_SPANS");
  t.metalInlineEventSignals = envFlag("RICHENGINE_METAL_INLINE_EVENT_SIGNALS");
  t.metalGpuTimeline = envFlag("RICHENGINE_METAL_GPU_TIMELINE");
  t.metalGpuTimelineSplitWaits =
      envFlag("RICHENGINE_METAL_GPU_TIMELINE_SPLIT_WAITS");
  t.metalShaderValidation = std::getenv("MTL_SHADER_VALIDATION") != nullptr;
  t.ggufDecodeGpuSpans = !envFlag("RICHENGINE_GGUF_DECODE_GPU_SPANS_OFF");
  t.gpuDecodeGrid = !envFlag("RICHENGINE_GPU_DECODE_GRID_OFF");
  t.deviceVerifyParams = !envFlag("RICHENGINE_DEVICE_VERIFY_PARAMS_OFF");
  t.dfaMerge = !envFlag("RICHENGINE_DFA_MERGE_OFF");
  t.dfaBudgetOff = envFlag("RICHENGINE_DFA_BUDGET_OFF");
  t.dfaSpanSkipDraft = !envFlag("RICHENGINE_DFA_SPAN_SKIP_DRAFT_OFF");
  t.verifyAllLive = envFlag("RICHENGINE_VERIFY_ALL_LIVE");
  t.headPerLane = !envFlag("RICHENGINE_HEAD_PER_LANE_OFF");
  t.headKsplit = envFlag("RICHENGINE_HEAD_KSPLIT");
  t.patchableOff = envFlag("RICHENGINE_PATCHABLE_OFF");
  t.gemmaSkipAttn = envFlag("RICHENGINE_GEMMA_SKIP_ATTN");
  t.gemmaSkipMoe = envFlag("RICHENGINE_GEMMA_SKIP_MOE");
  t.gegluOff = envFlag("RICHENGINE_GEGLU_OFF");
  t.noFusedGate = envFlag("RICHENGINE_NO_FUSED_GATE");
  t.canvasEmbedHist = unlessZero("RICHENGINE_CANVAS_EMBED_HIST");
  t.canvasStatsFused = unlessZero("RICHENGINE_CANVAS_STATS_FUSED");
  t.canvasStepsPerCmd =
      std::clamp(envUint("RICHENGINE_CANVAS_STEPS_PER_CMD", 4), 1u, 4u);
  t.canvasPrefixExit = unlessZero("RICHENGINE_CANVAS_PREFIX_EXIT");
  t.canvasCommitTail = unlessZero("RICHENGINE_CANVAS_COMMIT_TAIL");
  t.canvasSpeculativePrefill =
      unlessZero("RICHENGINE_CANVAS_SPECULATIVE_PREFILL");
  t.canvasProfile = stringOrEmpty("RICHENGINE_CANVAS_PROFILE");
  // The CANVAS_PROFILE bundle supplies each knob's default when the knob's
  // own variable is unset; set always wins over the profile.
  if (const char *value = std::getenv("RICHENGINE_CANVAS_EXIT_STABLE"))
    t.canvasExitStable = std::clamp(std::strtof(value, nullptr), 0.0F, 1.0F);
  else
    t.canvasExitStable = t.canvasProfile == "fast"     ? 0.6F
                         : t.canvasProfile == "balanced" ? 0.75F
                                                         : 0.9F;
  if (const char *value = std::getenv("RICHENGINE_CANVAS_EXIT_DRIFT"))
    t.canvasDriftExit = std::string_view(value) == "1";
  else
    t.canvasDriftExit =
        t.canvasProfile == "balanced" || t.canvasProfile == "fast";
  if (std::getenv("RICHENGINE_CANVAS_MAX_STEPS"))
    t.canvasMaxSteps = envUint("RICHENGINE_CANVAS_MAX_STEPS", 0);
  else
    t.canvasMaxSteps = t.canvasProfile == "fast"     ? 24u
                       : t.canvasProfile == "balanced" ? 32u
                                                       : 0u;
  t.canvasProbe = stringOrEmpty("RICHENGINE_CANVAS_PROBE");
  t.canvasTiming = envFlag("RICHENGINE_CANVAS_TIMING");
  t.convFuse = !envFlag("RICHENGINE_CONV_FUSE_OFF");
  t.verifyTreeSet = envFlag("RICHENGINE_VERIFY_TREE");
  t.verifyTree = envFlagOn("RICHENGINE_VERIFY_TREE");
  t.adaptiveProposals = unlessZero("RICHENGINE_ADAPTIVE_PROPOSALS");
  t.ngramPredraft = unlessZero("RICHENGINE_NGRAM_PREDRAFT");
  t.draftBypass = unlessZero("RICHENGINE_DRAFT_BYPASS");
  t.gpuPredraft = unlessZero("RICHENGINE_GPU_PREDRAFT");
  t.chainPredraft = unlessZero("RICHENGINE_CHAIN_PREDRAFT");
  {
    const char *dfaModeEnv = std::getenv("RICHENGINE_DFA_MODE");
    t.dfaMode = dfaModeEnv && *dfaModeEnv ? dfaModeEnv : "full";
  }
  t.draftBypassExpectSet = envFlag("RICHENGINE_DRAFT_BYPASS_EXPECT");
  t.draftBypassExpect = envDouble("RICHENGINE_DRAFT_BYPASS_EXPECT", 0.15);
  t.ngramDraftExpectSet = envFlag("RICHENGINE_NGRAM_DRAFT_EXPECT");
  t.ngramDraftExpect = envDouble("RICHENGINE_NGRAM_DRAFT_EXPECT", 4.0);
  t.draftConfMinSet = envFlag("RICHENGINE_DRAFT_CONF_MIN");
  t.draftConfMin = envDouble("RICHENGINE_DRAFT_CONF_MIN", 0.0);
  t.verifyCostScaleSet = envFlag("RICHENGINE_VERIFY_COST_SCALE");
  t.verifyCostScale = envDouble("RICHENGINE_VERIFY_COST_SCALE", 1.0);
  t.lilicorrPminSet = envFlag("RICHENGINE_LILICORR_PMIN");
  t.lilicorrPmin = envDouble("RICHENGINE_LILICORR_PMIN", 0.0);
  t.ngramWarmupSet = envFlag("RICHENGINE_NGRAM_WARMUP");
  t.ngramWarmup = envUint("RICHENGINE_NGRAM_WARMUP", 8);
  t.ngramTreeMinSet = envFlag("RICHENGINE_NGRAM_TREE_MIN");
  t.ngramTreeMin = envDouble("RICHENGINE_NGRAM_TREE_MIN", 1.0);
  // Corpus on by default (mode 2: hinted/self-armed lanes) with the
  // prompt+output corpus — measured safe (docs/NGRAM_V2_RESEARCH.md):
  // margin-gated displacement, lossless verify, opt-out with =0.
  t.ngramCorpus = envUint("RICHENGINE_NGRAM_CORPUS", 2);
  t.ngramCorpusAll = envUint("RICHENGINE_NGRAM_CORPUS_ALL", 1) != 0;
  t.ngramCorpusMargin = envUint("RICHENGINE_NGRAM_CORPUS_MARGIN", 5);
  // Hard session isolation is the default: cross-session docs are
  // invisible, not just outranked — kills the "a match existed" timing
  // leak entirely. =0 restores the ranking-only mode.
  t.ngramCorpusSessionGate =
      envUint("RICHENGINE_NGRAM_CORPUS_SESSION_GATE", 1) != 0;
  // In-flight requests publish their committed stream to the corpus so
  // concurrent lanes can draft from it; =0 pushes only at request end.
  t.ngramCorpusLive = envUint("RICHENGINE_NGRAM_CORPUS_LIVE", 1) != 0;
  t.ngramMix = envUint("RICHENGINE_NGRAM_MIX", 1) != 0;
  t.ngramExtensionCap =
      envUint("RICHENGINE_NGRAM_EXTENSION_CAP", UINT32_MAX);
  t.ngramDraftCost = envDouble("RICHENGINE_NGRAM_DRAFT_COST", 0.1);
  t.ngramTreeDrafted = envFlag("RICHENGINE_NGRAM_TREE_DRAFTED");
  t.treeAcceptMinSet = envFlag("RICHENGINE_TREE_ACCEPT_MIN");
  t.treeAcceptMin = envDouble("RICHENGINE_TREE_ACCEPT_MIN", 0.0);
  t.treeAcceptMaxSet = envFlag("RICHENGINE_TREE_ACCEPT_MAX");
  t.treeAcceptMax = envDouble("RICHENGINE_TREE_ACCEPT_MAX", 6.0);
  t.treeDebug = envFlag("RICHENGINE_TREE_DEBUG");
  t.draftDebug = envFlag("RICHENGINE_DRAFT_DEBUG");
  t.draftConf = envFlag("RICHENGINE_DRAFT_CONF");
  t.verifyBudgetDebug = envFlagOn("RICHENGINE_VERIFY_BUDGET_DEBUG");
  if (const char *value = std::getenv("RICHENGINE_TREE_SKIP"))
    t.treeSkip = value;
  t.aneDebug = envFlag("RICHENGINE_ANE_DEBUG");
  t.ngramDebug = envFlag("RICHENGINE_NGRAM_DEBUG");
  t.aneWaitMs = envUint("RICHENGINE_ANE_WAIT_MS", 3);
  t.aneMedusa = std::getenv("RICHENGINE_ANE_MEDUSA");
  t.anePredraft = std::getenv("RICHENGINE_ANE_PREDRAFT");
  t.aneDspark = std::getenv("RICHENGINE_ANE_DSPARK");
  t.diffusionAr = envFlagOn("RICHENGINE_DIFFUSION_AR");
  t.dflashPoolSet = envFlag("RICHENGINE_DFLASH_POOL");
  t.dflashPool = envFlagOn("RICHENGINE_DFLASH_POOL");
  t.submitAhead = envFlag("RICHENGINE_SUBMIT_AHEAD");
  t.decodeRing2 = !envFlag("RICHENGINE_DECODE_RING2_OFF");
  t.decodeTiming = envFlag("RICHENGINE_DECODE_TIMING");
  t.headFusedOff = envFlag("RICHENGINE_HEAD_FUSED_OFF");
  t.proposalCapSet = envFlag("RICHENGINE_PROPOSAL_CAP");
  t.proposalCap = envUint("RICHENGINE_PROPOSAL_CAP", 0);
  t.denyDebug = envFlag("RICHENGINE_DENY_DEBUG");
  t.qsaIndexShare = envUint("RICHENGINE_QSA_INDEX_SHARE", 0);
  t.qsaFusedTopk = envFlag("RICHENGINE_QSA_FUSED_TOPK");
  t.qsaDecodeWindow = envUint("RICHENGINE_QSA_DECODE_WINDOW", 0);
  t.qsaDecodeWindowSink = envUint("RICHENGINE_QSA_DECODE_WINDOW_SINK", 0);
  t.qsaLocks = envFlag("RICHENGINE_QSA_LOCKS");
  t.suffixReplay = envFlag("RICHENGINE_SUFFIX_REPLAY");
  t.noHistoryJunctions = envFlag("RICHENGINE_NO_HISTORY_JUNCTIONS");
  t.scoreGather = envFlagOn("RICHENGINE_SCORE_GATHER");
  t.scoreTensor = envFlagOn("RICHENGINE_SCORE_TENSOR");
  t.scoreFused = envFlagOn("RICHENGINE_SCORE_FUSED");
  t.scoreTensorPrefill = envFlagOn("RICHENGINE_SCORE_TENSOR_PREFILL");
  t.draftAttentionSplits = std::clamp(
      envUint("RICHENGINE_DRAFT_SPLITS", RICHENGINE_DRAFT_ATTENTION_SPLITS),
      1u, RICHENGINE_DRAFT_SPLITS_MAXIMUM);
  t.verifySplitsMax = std::clamp(
      envUint("RICHENGINE_VERIFY_SPLITS_MAX",
              RICHENGINE_VERIFY_ATTENTION_MAXIMUM_SPLITS),
      1u, RICHENGINE_VERIFY_ATTENTION_MAXIMUM_SPLITS);
  t.prefillSplitsMax = std::clamp(
      envUint("RICHENGINE_PREFILL_SPLITS_MAX",
              RICHENGINE_PREFILL_ATTENTION_MAXIMUM_SPLITS),
      1u, RICHENGINE_PREFILL_ATTENTION_MAXIMUM_SPLITS);
  t.prefillPagesPerSplit =
      envUint("RICHENGINE_PREFILL_PAGES_PER_SPLIT", 0);
  t.linearPlans = std::getenv("RICHENGINE_LINEAR_PLANS");
  t.gdnZSplit = envFlag("RICHENGINE_GDN_ZSPLIT");
  return t;
}

} // namespace detail

// The process-wide snapshot, built on first call.
inline const Tuning &tuning() {
  static const Tuning snapshot = detail::makeTuning();
  return snapshot;
}

} // namespace richengine
