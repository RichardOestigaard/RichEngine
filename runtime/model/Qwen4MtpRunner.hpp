#pragma once

// Architectural scaffold for qwen4exp's native MTP/DMTP continuation head.
//
// The runner owns one additional decoder block, not a draft ring. Its KV is
// positional target-sequence KV and is intended to live in the target page
// pool as one extra attention-layer ordinal. That ordinal is spare capacity
// in the pool layout only: the trunk's logical attentionLayerCount and its
// recurrent-state layout must not change. In particular the MTP indexer keys
// of a partial trailing indexer block are runner lane state, not bytes hidden
// in the target's GDN state cells.
//
// This is M3 scaffolding. Weight parsing, validation, dense small-projection
// construction and Q4 expert-slab packing are implemented here; continuation
// encoding and integration into RuntimeBindings are deliberately explicit
// TODOs rather than silent approximations.

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/MtpForward.h"
#include "model/TargetLayout.hpp"
#include "model/WeightSource.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedKv.hpp"
#include "ops/Weights.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace richengine::model {

struct Qwen4MtpGeometry final {
  static constexpr uint32_t hiddenSize = 2560;
  static constexpr uint32_t hyperStreams = 4;
  static constexpr uint32_t hyperRank = 320;
  static constexpr uint32_t hyperWidth = hiddenSize * hyperStreams;
  static constexpr uint32_t attentionHeads = 24;
  static constexpr uint32_t attentionKvHeads = 2;
  static constexpr uint32_t attentionHeadDimension = 256;
  static constexpr uint32_t attentionWidth = attentionHeads * attentionHeadDimension;
  // One interleaved gate row per query-head row block, exactly like the
  // qwen4exp trunk's packed q/gate projection.
  static constexpr uint32_t attentionQueryStride = 2;
  static constexpr uint32_t attentionQueryProjectionWidth = attentionWidth * attentionQueryStride;
  static constexpr uint32_t indexerHeads = 4;
  static constexpr uint32_t indexerHeadDimension = 128;
  static constexpr uint32_t indexerProjectionWidth = (indexerHeads + 1) * indexerHeadDimension;
  static constexpr uint32_t indexerPerTokenKeys = 8;
  static constexpr uint32_t indexerTopBlocks = 512;
  static constexpr uint32_t indexerBlockTokens = 4;
  static constexpr uint32_t experts = 512;
  static constexpr uint32_t expertsPerToken = 10;
  static constexpr uint32_t expertIntermediateSize = 640;
  static constexpr uint32_t fusedExpertIntermediateSize = 1280;
  static constexpr uint32_t proposalTokens = 7;
  static constexpr uint32_t verifyRows = 8;
  static constexpr uint32_t vocabularySize = 248320;
};

struct Qwen4MtpTensor final {
  std::string name;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t offset = 0;
  uint64_t bytes = 0;
};

// Parsed metadata of the bare safetensors artifact exported for the M2 CPU
// oracle. The parser intentionally supports the flat, non-aliased tensor
// namespace this artifact uses; it is not a general safetensors checkpoint
// replacement.
class Qwen4MtpCheckpoint final {
public:
  explicit Qwen4MtpCheckpoint(const std::filesystem::path &path);

  [[nodiscard]] const std::filesystem::path &path() const noexcept;
  [[nodiscard]] const std::vector<Qwen4MtpTensor> &tensors() const noexcept;
  [[nodiscard]] const Qwen4MtpTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const Qwen4MtpTensor &require(std::string_view name) const;
  // Validates the exact 31-tensor M2/M3 inventory and every shape the runner
  // consumes. Throws std::runtime_error with the first mismatch.
  void validateInventory() const;
  void readTensor(std::string_view name, std::span<uint8_t> destination) const;
  void readTensorRange(std::string_view name, uint64_t byteOffset,
                       std::span<uint8_t> destination) const;
  [[nodiscard]] uint64_t dataBytes() const noexcept;

private:
  WeightSource source_;
  uint64_t dataBytes_ = 0;
  std::vector<Qwen4MtpTensor> tensors_;
};

// Small tensors remain bf16 float segments for the scaffold. They are exact
// checkpoint values and the existing block/linear kernels can consume them;
// the later production slice can replace the projections with packed affine
// Q4 without changing runner semantics.
struct Qwen4MtpFusionWeights final {
  ops::NormWeights embeddingNorm;
  ops::NormWeights hiddenNorm;
  ops::Projection embeddingProjection;
  ops::Projection hiddenProjection;
};

struct Qwen4MtpHyperWeights final {
  ops::NormWeights norm;
  ops::Projection down;
  ops::Projection up;
  metal::MetalBuffer inject; // empty for the terminal mixer
};

struct Qwen4MtpAttentionWeights final {
  ops::Projection query;  // [12288][2560], q/gate interleaved per head
  ops::Projection key;    // [512][2560]
  ops::Projection value;  // [512][2560]
  ops::Projection output; // [2560][6144]
  ops::NormWeights queryNorm;
  ops::NormWeights keyNorm;
  // The checkpoint stores one fused indexer projection [640][2560]: query
  // rows first (4 * 128), key row last (128). Keeping it fused preserves the
  // source semantics; the encoder TODO decides whether to split or adapt the
  // existing separate-q/k BlockIndexer encode.
  ops::Projection indexerQK;
  ops::NormWeights indexerQueryNorm;
  ops::NormWeights indexerKeyNorm;
};

// One expert-major affine-Q4 slab in the same packed byte order as the
// engine's affine Q4 sections: codes, scales and biases in StorageN=256
// tiles, then the next expert. This is a weight-container representation for
// the scaffold, not yet a claim that ops::MoE consumes it: the logical expert
// width is 640, while the affine expert path requires 256-row padding. The
// encode slice either pads/transcodes these slabs into a Block32 GGUF form or
// teaches a narrow expert tile to consume them directly.
struct Qwen4MtpExpertSlab final {
  metal::MetalBuffer packed;
  uint32_t experts = 0;
  uint32_t outputSize = 0;
  // StorageN-padded rows physically represented in `packed` (768 for the
  // 640-row gate/up projections). Padding groups are zero-valued affine rows.
  uint32_t paddedOutputSize = 0;
  uint32_t inputSize = 0;
  uint64_t expertStrideBytes = 0;
};

// Dense BF16 expert slices for the standalone M3 correctness proof. The
// production-sized quantized slabs remain the scaffold weight container; this
// optional form holds only the small expert union exercised by a reference
// case (32 experts maximum for the M2 golden), plus the checkpoint id of each
// resident slot.
struct Qwen4MtpDenseProofExperts final {
  metal::MetalBuffer gateUp; // [slots][1280][2560] bf16 checkpoint rows
  metal::MetalBuffer down;   // [slots][2560][640] bf16 checkpoint rows
  metal::MetalBuffer ids;    // [slots] uint32 checkpoint expert ids
  uint32_t slots = 0;
  // True when every checkpoint expert is resident in checkpoint-id order
  // (the full dense ablation form). The expert kernels then treat the slot
  // as the routed expert id itself and skip the id-table scan entirely;
  // `ids` still carries the identity table for introspection.
  bool identityIds = false;
};

struct Qwen4MtpMoeWeights final {
  // FP32 float segments because the oracle pins unrounded fp32 routing and
  // sigmoid shared-expert gating.
  ops::Projection router;          // [512][2560] fp32
  ops::Projection sharedScalarGate; // [1][2560] fp32
  // Dense bf16 float segments in the scaffold; the shared intermediate width
  // 640 is legal for the wide block-MoE kernels but not for affine Q4 tiles.
  ops::Projection sharedGate;
  ops::Projection sharedUp;
  ops::Projection sharedDown;
  Qwen4MtpExpertSlab expertGate;
  Qwen4MtpExpertSlab expertUp;
  Qwen4MtpExpertSlab expertDown;
  Qwen4MtpDenseProofExperts denseProof;
};

struct Qwen4MtpWeights final {
  Qwen4MtpFusionWeights fusion;
  Qwen4MtpHyperWeights attentionHyper;
  Qwen4MtpAttentionWeights attention;
  Qwen4MtpHyperWeights ffnHyper;
  Qwen4MtpMoeWeights moe;
  Qwen4MtpHyperWeights finalHyper;
  // Aggregate bytes of the packed resident routed expert slabs.
  uint64_t routedExpertPackedBytes = 0;
  uint64_t totalPackedBytes = 0;
};

struct Qwen4MtpKvPlan final {
  // Same geometry as the target pool plus one trailing attention layer. The
  // target ordinal space remains unchanged; the MTP layer is the trailing
  // ordinal and is full-attention/QSA regardless of the trunk's period.
  kv::Layout poolLayout{};
  uint32_t targetAttentionLayers = 0;
  uint32_t mtpAttentionOrdinal = 0;
  bool sharesTargetPageTables = true;
  bool runnerOwnsPendingIndexerKeys = true;
};

[[nodiscard]] Qwen4MtpKvPlan qwen4MtpKvPlan(const TargetLayout &target);

struct Qwen4MtpConfig final {
  uint32_t lanes = 1;
  // Optional packed expert cache. Empty uses `<checkpoint>.q4experts` beside
  // the safetensors file. The cache is a private v1 scaffold format, not a
  // production weight image.
  std::filesystem::path expertCachePath;
  // Test hook. Production v1 should keep quantization enabled: bf16 experts
  // are roughly 5 GB and are not a viable resident form.
  bool quantizeExperts = true;
  // Proof-only memory hook. The first scaffold test keeps this true and
  // validates the Q4 slabs; repeated correctness-proof instantiations may skip
  // the unused 1.5 GiB production container while loading small dense slices.
  bool loadQuantizedExperts = true;
  // Standalone-proof hook: checkpoint expert ids to load as dense BF16
  // slices. This list is deliberately small (the M2 golden union is exactly
  // 32) and is not a production weight format or routing shortcut.
  std::vector<uint32_t> denseProofExpertIds;
  // Ablation hook (RICHENGINE_DMTP_DENSE_EXPERTS in production): load all
  // 512 routed experts as dense BF16 checkpoint rows instead of the affine
  // Q4 slabs. Roughly 5 GiB resident versus the 1.5 GiB Q4 cache. Routing,
  // the shared expert and every other stage are unchanged, so A/B outcomes
  // isolate the Q4 approximation's effect on T1 quality. When enabled the
  // Q4 slabs are not loaded and the expert cache is neither read nor
  // written.
  bool fullDenseExperts = false;
};

// Loads and validates the checkpoint, converts router/scalar gates to fp32,
// copies small tensors as bf16 segments, and packs routed/shared experts as
// affine Q4 expert-major slabs compatible with ops::AffineMoeWeights.
[[nodiscard]] Qwen4MtpWeights loadQwen4MtpWeights(
    metal::MetalBackend &backend, const Qwen4MtpCheckpoint &checkpoint,
    const Qwen4MtpConfig &config = {});

struct Qwen4MtpLaneState final {
  uint64_t committedTokens = 0;
  uint64_t nextInputPosition = 0;
  // Placeholder ownership token for the runner-private pending indexer keys.
  // The actual device allocation is a runtime slice decision.
  uint32_t pendingIndexerKeys = 0;
};

// ---------------------------------------------------------------------------
// DMTP hyper-connection capture plumbing (first live-integration slice).
//
// RICHENGINE_DMTP gates the entire DMTP path: presence enables (the tree's
// envFlag convention; `=1` is the documented spelling), absent means fully
// off — no capture buffers are allocated and no capture dispatch is encoded,
// so flag-off behaviour is structurally identical to a build without this
// slice, not merely empirically similar.
[[nodiscard]] bool qwen4DmtpEnabled() noexcept;

// The decode-cycle consumption contract of a captured verify step. The
// capture is a verbatim lane-major copy of the verify step's fp32 residual
// streams (streamWidth = hiddenSize * hyperStreams wide) converted to bf16:
// capture row `lane*stride + j` is the target's pre-mix residual stream state
// R at position p+j where p = firstPositions[lane] (the lane's committed
// base). The MTP pairing contract consumes row j with the embedding of the
// token at position p+1+j (OutputTokens[j] of the step pack) — token x_{t+1}
// with the HC state of position t — and the row is valid iff j < retained,
// retained being the lane's device-side retained count of that cycle. The
// last valid row predicts the next cycle's T1; rows at or beyond retained and
// rows beyond `rows` are garbage and must never be consumed. The commit-pass
// slice reads this layout directly; the capture itself is unconditional
// (fixed-shape, graph-friendly) and validity is a consumption-time filter.
struct Qwen4MtpVerifyCaptureLayout final {
  uint32_t lanes = 0;
  uint32_t stride = 0; // the captured step's rowCapacity
  uint32_t rows = 0;   // live rows copied this step
  std::vector<uint64_t> firstPositions; // committed base p per lane
};

// One prefill chunk's capture bookkeeping. Staging row `captureRowBegin + i`
// of Qwen4MtpCaptureState::prefillRows is the target residual stream state at
// position `positionBegin + i` and pairs with the token at position
// `positionBegin + i + 1` in the MTP input contract. The next chunk's first
// token pairs with this chunk's last row; because both the step scratch and
// the staging are chunk-local, that single row is copied into
// prefillCarry[sequence] at capture time — the 1-row residual carry across
// chunk boundaries.
struct Qwen4MtpPrefillChunkRecord final {
  uint32_t sequence = 0;
  uint64_t positionBegin = 0;
  uint32_t rows = 0;
  uint32_t captureRowBegin = 0; // step-local row offset of the sequence
};

// Runner-owned capture state: the bf16 staging buffers the target's verify
// and prefill encode paths copy residual streams into, plus the host-side
// bookkeeping a later commit/prefill-feed pass consumes. Everything here is
// inert data plumbing: nothing in this slice runs the MTP forward, produces
// T1, or feeds the draft. hmtpStash is the reserved per-sequence home of the
// MTP pre-LM-head hidden that the first decode cycle's T1 production will
// read; a later slice writes it.
struct Qwen4MtpCaptureState final {
  metal::MetalBuffer verifyRows;   // [verifyRowCapacity][10240] bf16, lane-major
  metal::MetalBuffer prefillRows;  // [prefillRowCapacity][10240] bf16, chunk-local
  metal::MetalBuffer prefillCarry; // [sequenceCapacity][10240] bf16 last row per sequence
  metal::MetalBuffer prefillCarryPrevious; // same slots, value before this chunk's carry update
  metal::MetalBuffer hmtpStash;    // [sequenceCapacity][2560] fp32 pre-head hidden
  metal::MetalBuffer t1Tokens;     // [sequenceCapacity] uint32 persistent native proposal
  uint32_t hyperWidth = 0;
  uint32_t verifyRowCapacity = 0;
  uint32_t prefillRowCapacity = 0;
  uint32_t sequenceCapacity = 0;
  Qwen4MtpVerifyCaptureLayout verifyLayout;
  std::vector<Qwen4MtpPrefillChunkRecord> prefillChunks;

  // Encode the verify-step capture copy and record the layout. `streams` is
  // the verify step's fp32 residual scratch holding `rows` live rows in
  // lane-major order at `stride`; firstPositions carries each lane's
  // committed base. Validates against the allocated capacity.
  void encodeVerifyCapture(metal::CommandGraph &graph,
                           metal::MetalBuffer streams, ops::HyperShape shape,
                           uint32_t rows, uint32_t lanes, uint32_t stride,
                           std::span<const uint64_t> firstPositions);
  // Encode a prefill chunk's capture copy: rows 0..rows-1 of the chunk-local
  // fp32 streams into prefillRows, plus each sequence's last row into
  // prefillCarry[sequence] (the 1-row residual carry the next chunk's first
  // MTP input pairs with). Each chunk row span is (sequence ordinal, position
  // begin, rows, capture row begin) in step-row indexing.
  void encodePrefillCapture(metal::CommandGraph &graph,
                            metal::MetalBackend &backend,
                            metal::MetalBuffer streams, ops::HyperShape shape,
                            uint32_t rows,
                            std::span<const Qwen4MtpPrefillChunkRecord> chunks);
  // A new request's prefill chain drops the previous chain's bookkeeping.
  // Device buffers need no clearing: rows are always consumed under the
  // validity contract of the current chain's records.
  void resetPrefillChain();
};

// Allocate the capture state, or nullopt when RICHENGINE_DMTP is absent.
// Capacities come from the engine's execution limits at the call site; the
// state validates every encode against them.
[[nodiscard]] std::optional<Qwen4MtpCaptureState> makeQwen4MtpCaptureState(
    metal::MetalBackend &backend, uint32_t hyperWidth, uint32_t verifyRowCapacity,
    uint32_t prefillRowCapacity, uint32_t sequenceCapacity);

struct Qwen4MtpProposeInputs final {
  // Contract for the encode slice: rows are lanes * verifyRows in chain-row
  // order. The target embeddings are bf16 rows of hiddenSize; the HC capture
  // rows are bf16 rows of hyperWidth. T1 uses the target's pre-LM-head
  // normalized hidden instead of an HC row; that handoff buffer is separate
  // and intentionally explicit here.
  metal::MetalBuffer tokenEmbeddings;
  metal::MetalBuffer previousHyperStreams;
  metal::MetalBuffer firstConditionerHidden;
  metal::MetalBuffer positions;
  metal::MetalBuffer committedTokenCounts;
};

struct Qwen4MtpProposeOutputs final {
  // Seven proposal rows per lane. Row 0 of the eight-row fixed-width pass is
  // T1/native MTP; tail rows 1..6 are the DFlash-tail continuation rows and
  // predict T2..T7. Row 0 of the tail chain output is discarded by the
  // proposal packing step, not by this runner.
  metal::MetalBuffer candidateTokens;
  metal::MetalBuffer continuationHidden;
  metal::MetalBuffer continuationHyperStreams;
};

// Dense proof-cache state for continuation semantics. This is deliberately
// small, contiguous and CPU-visible rather than paged: it is the state-management
// oracle for the proof kernels, not the production target-page representation.
// Logical token ordinals index every cache row. K is stored after head RMSNorm
// and partial RoPE; V is stored without either transform. Raw indexer keys are
// stored before norm/RoPE; complete compressed blocks are stored after pooling,
// key norm, and rotation at the block-start checkpoint position.
struct Qwen4MtpForwardState final {
  metal::MetalBuffer attentionKeys;       // [capacity][2][256] fp32
  metal::MetalBuffer attentionValues;     // [capacity][2][256] fp32
  metal::MetalBuffer indexerRawKeys;      // [capacity][128] fp32
  metal::MetalBuffer indexerBlockKeys;    // [capacity/4][128] fp32
  metal::MetalBuffer indexerBlockPositions; // [capacity/4] int32
  metal::MetalBuffer ropePositions;       // [capacity] int32
  uint32_t capacity = 0;
};

// Inputs of the standalone/continuation M3 proof. Unlike the production
// proposal contract, these activations are fp32 CPU-visible rows matching the
// NumPy goldens exactly; positions are int32 checkpoint/RoPE positions.
// logicalStart is the first dense cache ordinal. In real contiguous text it
// equals the first checkpoint position; the nonzero-RoPE proof deliberately
// separates the two to test absolute rotation without inventing missing KV.
struct Qwen4MtpForwardInputs final {
  metal::MetalBuffer tokenEmbeddings;   // [tokens][2560] fp32
  metal::MetalBuffer residualStreams;   // [tokens][4][2560] fp32 stream-major
  metal::MetalBuffer positions;         // [tokens] int32 checkpoint positions
  uint32_t tokens = 0;
  const Qwen4MtpForwardState *state = nullptr;
  uint32_t logicalStart = 0;
  // Optional device uint32 prefix-valid row count. Empty means all `tokens`
  // rows commit KV. DMTP commit passes bind the lane's device RetainedCount
  // view here: fixed-width rows at or beyond it may be evaluated for batch
  // shape, but their K/V/indexer writes are masked and never enter the cache.
  metal::MetalBuffer writeRows;
  // Column stride of the attention-probability debug matrix. For continuation
  // goldens this is the final sequence length, so not-yet-visible columns are
  // deterministic zero padding.
  uint32_t contextStride = 0;
};

// Device-written stage boundaries used by the reference harness. Every row is
// contiguous fp32 except integer indexer/routing metadata. Attention consumes
// the indexer-selected ordinal list from the dense proof K/V cache. The cache
// is correctness scratch only: production still needs the target page-table,
// compressed-indexer ownership and ring lifetime implementation.
struct Qwen4MtpForwardDebug final {
  metal::MetalBuffer postFusionStreams;       // [tokens][10240] fp32
  metal::MetalBuffer postAttnHcInput;         // [tokens][2560] fp32
  metal::MetalBuffer indexerProjectedQ;       // [tokens][4][128] fp32
  metal::MetalBuffer indexerRawKeys;          // [tokens][128] fp32
  metal::MetalBuffer indexerBlockKeys;        // [capacity/4][128] fp32
  metal::MetalBuffer indexerBlockScores;      // [tokens][capacity/4] fp32
  metal::MetalBuffer indexerBlockPositions;   // [capacity/4] int32
  metal::MetalBuffer indexerCompleteCounts;   // [tokens] int32
  metal::MetalBuffer qsaSelectedIndices;      // [tokens][2051] int32
  metal::MetalBuffer qsaSelectedValidCounts;  // [tokens] int32
  metal::MetalBuffer attentionQueryRope;      // [tokens][24][256] fp32
  metal::MetalBuffer attentionKeyRope;        // [tokens][2][256] fp32
  metal::MetalBuffer attentionValue;          // [tokens][2][256] fp32
  metal::MetalBuffer attentionOutputGate;     // [tokens][24][256] fp32
  metal::MetalBuffer attentionProbabilities;  // [tokens][24][contextStride] fp32
  metal::MetalBuffer attentionPreOGated;      // [tokens][6144] fp32
  metal::MetalBuffer attentionOutput;         // [tokens][2560] fp32
  metal::MetalBuffer postAttentionStreams;    // [tokens][10240] fp32
  metal::MetalBuffer postMlpHcInput;          // [tokens][2560] fp32
  metal::MetalBuffer moeRouterLogits;         // [tokens][512] fp32
  metal::MetalBuffer moeRouterProbs;          // [tokens][512] fp32
  metal::MetalBuffer moeSelectedExperts;      // [tokens][10] uint32
  metal::MetalBuffer moeSelectedWeights;      // [tokens][10] fp32
  metal::MetalBuffer moeRoutedOutput;         // [tokens][2560] fp32
  metal::MetalBuffer moeSharedOutput;         // [tokens][2560] fp32
  metal::MetalBuffer moeSharedScalar;         // [tokens] fp32
  metal::MetalBuffer moeOutput;               // [tokens][2560] fp32
  metal::MetalBuffer postMoeStreams;          // [tokens][10240] fp32
  metal::MetalBuffer hmtp;                    // [tokens][2560] fp32
};

// Runner-owned interim continuation state used by the live DMTP slice while
// trailing target-page KV remains unwired. This is intentionally the same
// dense, contiguous, CPU-visible layout as the proof cache. It is correct for
// chain lengths up to cacheCapacity, but it is not the final memory or paging
// design. The capacity default is 2048 ordinals, exactly the largest causal
// context the fixed QSA selection plane (512 complete blocks plus a three-row
// tail) can represent.
struct Qwen4MtpRuntimeLane final {
  Qwen4MtpForwardState cache;
};

struct Qwen4MtpRuntimeState final {
  std::vector<Qwen4MtpRuntimeLane> lanes;
  metal::MetalBuffer positions;       // [lanes][verifyStride] int32, host-filled
  metal::MetalBuffer writeCounts;     // [lanes] uint32 fragment valid rows
  metal::MetalBuffer tokenEmbeddings; // [lanes][verifyStride][2560] fp32
  metal::MetalBuffer residualStreams; // [lanes][verifyStride][10240] fp32
  Qwen4MtpForwardDebug debug;         // fixed verifyStride-row forward planes
  uint32_t cacheCapacity = 0;
  uint32_t verifyStride = 0;
};

[[nodiscard]] Qwen4MtpRuntimeState makeQwen4MtpRuntimeState(
    metal::MetalBackend &backend, uint32_t lanes,
    uint32_t cacheCapacity = RICHENGINE_MTP_PROOF_MAX_CONTEXT,
    uint32_t verifyStride = Qwen4MtpGeometry::verifyRows);

// Device/buffer inputs of one fixed-width commit pass. Token embedding rows
// are the target-table gathers of OutputTokens[j]; residual rows are the
// captured pre-mix HC states. Both use lane-major row order with independent
// element strides. `retainedCounts` holds one device uint32 per dispatch lane;
// a lane subview masks KV writes. `firstPositions` is the verify base p and
// this pass feeds positions p+1+j while committing them at dense ordinals
// p+j — the MTP input x_{p+1+j} extends the sequence after anchor position p.
struct Qwen4MtpCommitInputs final {
  metal::MetalBuffer tokenEmbeddings;
  metal::MetalBuffer residualStreams;
  metal::MetalBuffer retainedCounts;
  metal::MetalBuffer hmtpStash; // [state lane][2560] fp32
  std::span<const uint64_t> firstPositions;
  std::span<const uint32_t> stateLanes;
  uint32_t lanes = 0;
  // Element offsets between consecutive dispatch lanes in the source planes.
  // Rows themselves are contiguous hidden/hyperWidth-element bf16 rows.
  uint32_t embeddingLaneStride = Qwen4MtpGeometry::verifyRows * Qwen4MtpGeometry::hiddenSize;
  uint32_t residualLaneStride = Qwen4MtpGeometry::verifyRows * Qwen4MtpGeometry::hyperWidth;
};

// One compact prefill-feed fragment. Rows are at most the fixed MTP width
// (8) and are contiguous bf16 row planes. positions are checkpoint/RoPE
// positions; logicalStart is the corresponding first dense cache ordinal.
// writeHmtp copies the fragment's final valid row into hmtpStash[stateLane]
// and is used only for the terminal anchor-input row.
struct Qwen4MtpFeedInputs final {
  metal::MetalBuffer tokenEmbeddings;
  metal::MetalBuffer residualStreams;
  metal::MetalBuffer hmtpStash;
  std::span<const uint64_t> positions;
  // Optional device-position/write-count rows for batched assembly of several
  // fragments in one command. Empty uses the runtime lane scratch and the
  // host `positions` span, which is sufficient for one fragment per command.
  metal::MetalBuffer positionsBuffer;
  metal::MetalBuffer writeRowsBuffer;
  uint32_t rows = 0;
  uint32_t stateLane = 0;
  uint32_t logicalStart = 0;
  bool writeHmtp = false;
};

class Qwen4MtpRunner final {
public:
  Qwen4MtpRunner(metal::MetalBackend &backend, Qwen4MtpWeights weights,
                 Qwen4MtpConfig config);

  [[nodiscard]] const Qwen4MtpWeights &weights() const noexcept;
  [[nodiscard]] const Qwen4MtpConfig &config() const noexcept;
  [[nodiscard]] uint64_t scratchBytes() const noexcept;
  // CPU-visible diagnostic written by dense-proof expert kernels when a routed
  // checkpoint expert id is absent from the small resident proof union.
  [[nodiscard]] uint32_t forwardProofStatus() const noexcept;

  // M3 scaffold boundary: this validates shapes and ownership then throws a
  // named TODO. No fake attention/MoE encode is silently substituted.
  void encodePropose(metal::CommandGraph &graph,
                     const Qwen4MtpProposeInputs &inputs,
                     const Qwen4MtpProposeOutputs &outputs,
                     std::span<Qwen4MtpLaneState> lanes);

  // Test-facing forward for one contiguous 1..16-token chunk. It encodes the
  // full fusion -> attention-HC -> fused-indexer QSA -> persistent-cache
  // selected attention -> MLP-HC -> MoE -> final-HC chain with the runner's
  // checkpoint weights. Target KV pages, LM head and proposal packing remain
  // deliberately outside this proof boundary.
  void encodeForward(metal::CommandGraph &graph,
                     const Qwen4MtpForwardInputs &inputs,
                     const Qwen4MtpForwardDebug &debug) const;

  // Live DMTP fragments. These use the same mathematically exact forward
  // chain as encodeForward, with bf16 capture/embedding input planes first
  // widened into runner fp32 scratch. encodeCommitPass binds the device-side
  // retained prefix as the KV write mask and gathers only row retained-1 into
  // the lane's hmtp stash. encodeFeedRows commits a fully valid prefill
  // fragment. Both use runner-owned dense scratch KV as the documented
  // interim representation; target-page KV provisioning remains future work.
  void encodeCommitPass(metal::CommandGraph &graph,
                        Qwen4MtpRuntimeState &state,
                        const Qwen4MtpCommitInputs &inputs) const;
  void encodeFeedRows(metal::CommandGraph &graph,
                      Qwen4MtpRuntimeState &state,
                      const Qwen4MtpFeedInputs &inputs) const;

private:
  Qwen4MtpWeights weights_;
  Qwen4MtpConfig config_;
  std::vector<metal::MetalBuffer> forwardScratch_;
};

} // namespace richengine::model
