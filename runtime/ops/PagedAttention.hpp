#pragma once

#include "Tuning.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "ops/PagedKv.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

namespace richengine::kv {

// Host aliases for the layouts shared with Metal; containers require these traits.
using ChunkedPrefillParams = ::RichChunkedPrefillParams;
using VerifyAttentionParams = ::RichVerifyAttentionParams;
using PrefillAttentionParams = ::RichPrefillAttentionParams;

static_assert(std::is_standard_layout_v<ChunkedPrefillParams>);
static_assert(std::is_trivially_copyable_v<ChunkedPrefillParams>);
static_assert(std::is_standard_layout_v<VerifyAttentionParams>);
static_assert(std::is_trivially_copyable_v<VerifyAttentionParams>);
static_assert(std::is_standard_layout_v<PrefillAttentionParams>);
static_assert(std::is_trivially_copyable_v<PrefillAttentionParams>);

inline constexpr uint32_t kVerifyRows = RICHENGINE_TARGET_VERIFY_ROWS;
inline constexpr uint32_t kVerifyMaximumSplits =
    RICHENGINE_VERIFY_ATTENTION_MAXIMUM_SPLITS;
// Rows per KV head (and per query group) of one lane's verify chunk
// staging: one KV block, which holds the lane's verify rows.
inline constexpr uint32_t kVerifyChunkStride = RICHENGINE_VERIFY_CHUNK_STRIDE;
static_assert(kVerifyChunkStride >= kVerifyRows &&
              kVerifyChunkStride % kPageTokens == 0);
// Verify attention runs one split per kVerifyPagesPerSplit visible Page32
// blocks, at least kVerifySplits and at most the maximum that sizes the
// partial workspace (verifyAttentionSplits).
// The attention-sweep optimum (~32-64 Page32 blocks per split at every
// width and history measured, M5 Pro): partial write+read traffic grows
// linearly in splits and already exceeds the KV stream below ~8K at the
// old floor/cap, while too few splits starve occupancy at long history.
inline constexpr uint32_t kVerifySplits = 8;
inline constexpr uint32_t kVerifyPagesPerSplit = 64;
inline constexpr uint32_t kVerifyPolicySplits = 64;
static_assert(kVerifySplits <= kVerifyPolicySplits &&
              kVerifyPolicySplits <= kVerifyMaximumSplits);

// One lane's verify split count: one split per kVerifyPagesPerSplit
// pages its history and verify rows fill, never fewer than kVerifySplits
// and never more than the measured optimum, nor the maximum the partial
// workspace is sized for. It depends only on the lane's own history, so
// batching never changes a lane's arithmetic. `rows` is the lane's live
// row count: kVerifyRows for a chain, RICHENGINE_TREE_VERIFY_NODES - 1
// for a tree lane.
[[nodiscard]] inline uint32_t
verifyAttentionSplits(uint32_t committedTokens,
                      uint32_t rows = kVerifyRows) noexcept {
  const uint64_t visible = uint64_t{committedTokens} + rows;
  const uint64_t pages = (visible + kPageTokens - 1) / kPageTokens;
  const uint64_t scaled =
      (pages + kVerifyPagesPerSplit - 1) / kVerifyPagesPerSplit;
  // RICHENGINE_VERIFY_SPLITS_MAX lowers the ceiling — the partial
  // workspace stays sized for kVerifyMaximumSplits and the shader
  // contract's baked bound still admits the smaller count.
  const uint64_t maximum =
      std::min<uint64_t>(kVerifyPolicySplits, richengine::tuning().verifySplitsMax);
  return static_cast<uint32_t>(std::min<uint64_t>(
      std::max<uint64_t>(kVerifySplits, scaled), maximum));
}

inline constexpr uint32_t kChunkedPrefillMaximumRows =
    RICHENGINE_PREFILL_TOKEN_BUDGET;
inline constexpr uint32_t kPrefillAttentionTileRows =
    RICHENGINE_PREFILL_ATTENTION_TILE_ROWS;

// Sparse attention over a tile's block list (kernels/shared/
// sparse_attention.metal): a tile of a block list entry's row bits — eight
// rows — and the partition the splits and the reduce share of a list of
// `count` entries over at most `splits` splits, whole units of
// kSparsePartitionBlocks each (the shader's richengine_sparse_* twins, so the
// host's slot bound and the kernels' partition agree).
inline constexpr uint32_t kSparseTileRows = RICHENGINE_ATTENTION_BLOCK_ROW_BITS;
inline constexpr uint32_t kSparsePartitionBlocks = 8;
inline constexpr uint32_t kSparseSplitBlocks = RICHENGINE_SPARSE_SPLIT_BLOCKS;
inline constexpr uint32_t kSparseMinimumSplits =
    RICHENGINE_SPARSE_MINIMUM_SPLITS;

[[nodiscard]] constexpr uint32_t
sparseHistoryBlocks(uint32_t firstPosition, uint32_t rows) noexcept {
  return (firstPosition + rows + RICHENGINE_ATTENTION_BLOCK_TOKENS - 1) /
         RICHENGINE_ATTENTION_BLOCK_TOKENS;
}

[[nodiscard]] constexpr uint32_t sparseSplitEntries(uint32_t count,
                                                    uint32_t splits) noexcept {
  const uint32_t units =
      (count + kSparsePartitionBlocks - 1) / kSparsePartitionBlocks;
  const uint32_t used = std::clamp(
      std::max((count + kSparseSplitBlocks - 1) / kSparseSplitBlocks,
               std::min(kSparseMinimumSplits, units)),
      1u, splits);
  const uint32_t share = (count + used - 1) / used;
  return (share + kSparsePartitionBlocks - 1) / kSparsePartitionBlocks *
         kSparsePartitionBlocks;
}

// The splits of `splits` a list of `count` fills: what a plan's workspace
// and grid must cover when the list could hold the whole `count`.
[[nodiscard]] constexpr uint32_t sparseWrittenSplits(uint32_t count,
                                                     uint32_t splits) noexcept {
  const uint32_t perSplit = sparseSplitEntries(count, splits);
  return perSplit ? (count + perSplit - 1) / perSplit : 0;
}

[[nodiscard]] constexpr uint32_t
prefillAttentionTiles(uint32_t rows) noexcept {
  return (rows + kPrefillAttentionTileRows - 1) / kPrefillAttentionTileRows;
}

[[nodiscard]] constexpr uint32_t
chunkedPrefillRequiredPages(const ChunkedPrefillParams &params) noexcept {
  return (params.committed_tokens + params.chunk_tokens + kPageTokens - 1) /
         kPageTokens;
}

[[nodiscard]] constexpr std::string_view
chunkedPrefillValidationError(const ChunkedPrefillParams &params) noexcept {
  if (!params.chunk_tokens || params.chunk_tokens > kChunkedPrefillMaximumRows)
    return "chunk_tokens_out_of_range";
  if (uint64_t{params.committed_tokens} + params.chunk_tokens >
      kMaximumPhysicalTokens)
    return "context_out_of_range";
  if (params.chunk_stride < params.chunk_tokens ||
      params.chunk_stride > kChunkedPrefillMaximumRows ||
      params.chunk_stride % kPageTokens)
    return "chunk_stride_invalid";
  if (params.page_table_entries < chunkedPrefillRequiredPages(params))
    return "page_table_too_short";
  return {};
}

} // namespace richengine::kv

namespace richengine::ops {

struct AttentionWorkspace final {
  uint64_t partialsBytes = 0;
  uint64_t statisticsBytes = 0;
};

// Immutable factory-built plans are shared by allocation, measurement and
// encoding. Each prefill uses one split dispatch followed by one reduction.
// Callers cannot replace a dispatch or reduce its scratch bound.
struct PrefillAttentionPlan final {
  const kv::Format format;
  const uint32_t rows;
  const uint32_t splits;
  const AttentionWorkspace workspace;
  const std::string splitPipeline;
  const std::string reducePipeline;
  const metal::DispatchSize splitGroups;
  const metal::DispatchSize reduceGroups;
  // The reduce threadgroup: one thread per head-dimension element.
  const metal::DispatchSize reduceThreads;
  // The q*k softmax scale the kernels apply; zero selects 1/sqrt(d).
  const float scoreScale;
  // The split kernel's trailing-context window in tokens (the _swa
  // pipelines' buffer(5)); zero leaves the split windowless.
  const uint32_t windowTokens;
  // Whether the kernels attend through block lists (AttentionBlocks).
  const bool sparse;
  // Whether the kernels run the DuoAttention _duo variants: addPrefill
  // binds the layer's DuoPolicy tail constant (metal/abi/DuoAttention.h).
  const bool duo;

private:
  friend class PagedAttention;
  PrefillAttentionPlan(uint32_t rows, uint32_t splits, AttentionWorkspace workspace,
                       std::string splitPipeline, std::string reducePipeline,
                       metal::DispatchSize splitGroups, metal::DispatchSize reduceGroups,
                       metal::DispatchSize reduceThreads, kv::Format format,
                       float scoreScale = 0.0F, uint32_t windowTokens = 0,
                       bool sparse = false, bool duo = false)
      : format(format), rows(rows),
        splits(splits), workspace(workspace),
        splitPipeline(std::move(splitPipeline)),
        reducePipeline(std::move(reducePipeline)),
        splitGroups(splitGroups), reduceGroups(reduceGroups),
        reduceThreads(reduceThreads), scoreScale(scoreScale),
        windowTokens(windowTokens), sparse(sparse), duo(duo) {}
};

struct VerifyAttentionPlan final {
  const kv::Format format;
  const uint32_t lanes;
  // Each lane's history-scaled split count; splits is their maximum, the
  // split grid and the slot stride of every lane's partials. The workspace
  // covers the maximum split count for every lane regardless of history.
  const std::array<uint32_t, RICHENGINE_MAXIMUM_BATCH_WIDTH> laneSplits;
  const uint32_t splits;
  const AttentionWorkspace workspace;
  const std::string splitPipeline;
  const std::string reducePipeline;
  const metal::DispatchSize splitGroups;
  const metal::DispatchSize reduceGroups;
  // The tile's row capacity per lane: RICHENGINE_TARGET_VERIFY_ROWS for the
  // chain plan, RICHENGINE_TREE_VERIFY_NODES for a tree plan.
  const uint32_t rowCapacity;
  // The q*k softmax scale the kernels apply; zero selects 1/sqrt(d).
  const float scoreScale;
  // The split kernel's trailing-context window in tokens (the _swa
  // pipelines' buffer(8)); zero leaves the split windowless.
  const uint32_t windowTokens;
  // Whether the kernels attend through block lists (AttentionBlocks): the
  // lane's rowCapacity/8 eight-row tiles, tile t reading list
  // block_list + t.
  const bool sparse;
  // Eight-row tiles of a lane's rowCapacity rows, the sparse split and
  // reduce grids' tiles per lane.
  const uint32_t rowTiles;
  // Whether the kernels run the DuoAttention _duo variants: addVerify binds
  // the layer's DuoPolicy tail constant and sizes its lanes' splits to the
  // streaming heads' sink-plus-window bound (metal/abi/DuoAttention.h).
  const bool duo;

private:
  friend class PagedAttention;
  const std::string storePipeline_;
  const metal::DispatchSize storeGroups_;
  const metal::DispatchSize storeThreads_;
  // The reduce threadgroup: one thread per head-dimension element.
  const metal::DispatchSize reduceThreads_;
  VerifyAttentionPlan(uint32_t lanes,
                      std::array<uint32_t, RICHENGINE_MAXIMUM_BATCH_WIDTH> laneSplits,
                      uint32_t splits, AttentionWorkspace workspace,
                      std::string splitPipeline, std::string reducePipeline,
                      metal::DispatchSize splitGroups, metal::DispatchSize reduceGroups,
                      std::string storePipeline, metal::DispatchSize storeGroups,
                      metal::DispatchSize storeThreads,
                      metal::DispatchSize reduceThreads, kv::Format format,
                      uint32_t rowCapacity, float scoreScale = 0.0F,
                      uint32_t windowTokens = 0, bool sparse = false,
                      bool duo = false)
      : format(format), lanes(lanes), laneSplits(laneSplits),
        splits(splits), workspace(workspace),
        splitPipeline(std::move(splitPipeline)),
        reducePipeline(std::move(reducePipeline)),
        splitGroups(splitGroups), reduceGroups(reduceGroups),
        rowCapacity(rowCapacity), scoreScale(scoreScale),
        windowTokens(windowTokens), sparse(sparse),
        rowTiles((rowCapacity + kv::kSparseTileRows - 1) / kv::kSparseTileRows),
        duo(duo),
        storePipeline_(std::move(storePipeline)), storeGroups_(storeGroups),
        storeThreads_(storeThreads), reduceThreads_(reduceThreads) {}
};

// The block lists a sparse plan's tiles attend through (metal/abi/
// PagedAttention.h, PagedAttention::addBlockLists): lists of `stride` entries,
// each list's count in `counts`; a verify lane's eight-row tile t reads list
// `list` + lane * rowTiles + t, a prefill tile list `list` + tile. Without a
// stride every tile attends to every block of its history. Only a sparse
// plan takes lists.
struct AttentionBlocks final {
  metal::MetalBuffer lists;
  metal::MetalBuffer counts;
  uint32_t stride = 0;
  uint32_t list = 0;
  // Tree verify only: the QSA-filtered scratch-slot masks, one uint per
  // packed row. Empty in chain and dense verifies.
  metal::MetalBuffer rowMasks{};
};

// Rows whose block masks become block lists (PagedAttention::addBlockLists):
// `rows` rows from row `maskRow` of the masks, the first at position
// `firstPosition`, whose eight-row tiles take the lists from `list` on.
struct BlockListRows final {
  uint32_t maskRow = 0;
  uint32_t rows = 0;
  uint32_t firstPosition = 0;
  uint32_t list = 0;
};

struct PagedVerifyBuffers final {
  metal::MetalBuffer chunkKeys;
  metal::MetalBuffer chunkValues;
  metal::MetalBuffer queries;
  metal::MetalBuffer partials;
  metal::MetalBuffer statistics;
  metal::MetalBuffer output;
  std::span<const metal::MetalBuffer> pageTables;
  // The lanes' ancestor bitmasks (verify_input_tree_tokens), bound by the
  // tree split kernels only.
  metal::MetalBuffer treeMasks;
};

// Target attention over paged INT8 or BF16 history. Prefill and verify both
// read the history one Page32 at a time; neither changes cache ownership or
// commit semantics.
class PagedAttention final {
public:
  // The kernels read a sequence's history from its chunk parameters, so a
  // plan depends on the rows only. `sparse` selects the block-list kernels
  // (AttentionBlocks), which only the Kv2Group12H256 core compiles.
  // committedTokens is the chunk's history before its rows — the q8q gate
  // reads the pages one split covers; int8QueriesFromPages is the
  // pages-per-split threshold, 0 keeping the bf16-query kernels.
  // prefillPagesPerSplit adds the history term to the splits — one per that
  // many pages the chunk reads, 0 keeping the shared splits at every history.
  [[nodiscard]] static PrefillAttentionPlan
  prefillPlan(uint32_t rows, uint32_t queryHeads, kv::Layout layout,
              bool sparse = false, uint32_t committedTokens = 0,
              uint32_t int8QueriesFromPages = 0,
              uint32_t prefillPagesPerSplit = 0);
  [[nodiscard]] static PrefillAttentionPlan
  prefillWideInt8Plan(const PrefillAttentionPlan &base, uint32_t queryHeads,
                      kv::Layout layout);
  // The DiffusionGemma canvas splits: same grids and workspace, but every
  // row admits the whole visible range — the read-only encoder prefix (its
  // pages) plus the canvas positions (scratch pages the host appended to
  // the table). Every variant takes window_tokens as a trailing constant;
  // only the sliding-window kernels apply it.
  [[nodiscard]] static PrefillAttentionPlan
  prefillCanvasPlan(uint32_t rows, uint32_t queryHeads, kv::Layout layout);
  // historyTokens holds each lane's committed tokens before its verify rows,
  // one entry per lane. A tree plan selects the RICHENGINE_TREE_VERIFY_NODES-row
  // kernels and workspaces; fp8 KV has none and throws. liveNodes bounds the
  // tree's live node count per lane (the store kernel decodes lanes by a
  // uniform row count, so callers pass the batch's maximum); 0 or a value
  // over the capacity keeps the full RICHENGINE_TREE_VERIFY_NODES - 1.
  // rows is a chain lane's packed verify stride: draft.verifyRows() — a
  // trained-block draft verifies fewer than kVerifyRows rows per lane. Tree
  // plans keep RICHENGINE_TREE_VERIFY_NODES regardless.
  // `sparse` selects the block-list kernels (AttentionBlocks): each lane's
  // rows attend in eight-row tiles through list block_list + t. Tree verify
  // has no sparse kernels; fp8 and int4 have none either.
  // int8QueriesFromPages is the q8q gate's pages-per-split threshold — the
  // longest lane's split read count decides, 0 keeping the bf16-query
  // kernels.
  [[nodiscard]] static VerifyAttentionPlan
  verifyPlan(uint32_t lanes, uint32_t queryHeads, kv::Layout layout,
             std::span<const uint32_t> historyTokens, bool tree = false,
             uint32_t liveNodes = 0, uint32_t rows = kv::kVerifyRows,
             bool sparse = false, uint32_t int8QueriesFromPages = 0);

  // Whether RICHENGINE_ATTENTION_ACC16 selected the bfloat-accumulator
  // (_a16) split kernels on this device: the environment flag and the
  // Apple10+ gate the plans apply, before any per-layout eligibility.
  [[nodiscard]] static bool attentionAcc16Enabled();

  // The runtime owns allocation, not the selected kernel's workspace layout.
  // Prefill storage covers every sequence length up to maximumRows; sequences
  // in a packed command reuse it serially. Verify storage covers all lanes at
  // the maximum split count.
  [[nodiscard]] static AttentionWorkspace
  prefillWorkspace(uint32_t maximumRows, uint32_t queryHeads,
                   kv::Layout layout);
  [[nodiscard]] static AttentionWorkspace
  verifyWorkspace(uint32_t lanes, uint32_t queryHeads, kv::Layout layout);

  static void
  addPrefillProjection(metal::CommandGraph &graph, metal::MetalBuffer packed,
                       const NormWeights &queryNorm, const NormWeights &keyNorm,
                       metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                       metal::MetalBuffer queries, metal::MetalBuffer chunkKeys,
                       metal::MetalBuffer chunkValues, uint32_t tokens,
                       uint32_t stride, uint32_t queryHeads, kv::Layout layout,
                       bool queryGate = false);
  // `queryGate` selects the sigmoid gate of the gated rows or the plain
  // gather of the no-gate targets (dense, LFM2); `headGate` selects LFM3's
  // per-head sigmoid gate, reading `packed` as the [row][head] gate buffer.
  static void addPrefillGate(metal::CommandGraph &graph,
                             metal::MetalBuffer packed,
                             metal::MetalBuffer attention,
                             metal::MetalBuffer hidden, uint32_t tokens,
                             uint32_t stride, uint32_t queryHeads,
                             kv::Layout layout, bool queryGate = true,
                             bool headGate = false);
  // The *_sums variant for the gated layouts: the gate also writes the
  // out-projection's input sums beside the gated rows.
  static void addPrefillGateSums(metal::CommandGraph &graph,
                                 metal::MetalBuffer packed,
                                 metal::MetalBuffer attention,
                                 metal::MetalBuffer hidden,
                                 metal::MetalBuffer sums, uint32_t tokens,
                                 uint32_t stride, uint32_t queryHeads,
                                 kv::Layout layout, bool headGate = false);
  // `rows` is the lanes' row count of this verify step:
  // RICHENGINE_TARGET_VERIFY_ROWS chain, RICHENGINE_TREE_VERIFY_NODES tree.
  static void
  addVerifyProjection(metal::CommandGraph &graph, metal::MetalBuffer packed,
                      const NormWeights &queryNorm, const NormWeights &keyNorm,
                      metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                      metal::MetalBuffer queries, metal::MetalBuffer chunkKeys,
                      metal::MetalBuffer chunkValues, uint32_t queryHeads,
                      kv::Layout layout, uint32_t lanes,
                      uint32_t rows = kv::kVerifyRows,
                      bool queryGate = false);
  // Also writes the out-projection's `input` table into `scratch` when it is
  // not Plain, and throws when `scratch` cannot hold it.
  static PreparedInput addVerifyGate(metal::CommandGraph &graph,
                                     metal::MetalBuffer packed,
                                     metal::MetalBuffer attention,
                                     metal::MetalBuffer hidden,
                                     uint32_t queryHeads, kv::Layout layout,
                                     uint32_t lanes, LinearScratch scratch,
                                     LinearInput input, bool queryGate = true,
                                     uint32_t rows = kv::kVerifyRows,
                                     bool headGate = false);

  // A lane's parameters; each layer's encoding adds the layer's place in
  // the extents.
  [[nodiscard]] static kv::ChunkedPrefillParams
  prefillParams(uint64_t logicalPosition, uint32_t chunkTokens,
                uint32_t chunkStride, uint32_t pageTableEntries);
  // A verify lane's chunk: its verify rows in kVerifyChunkStride rows of
  // staging, the only parameters addVerify attends.
  [[nodiscard]] static kv::ChunkedPrefillParams
  verifyParams(uint64_t logicalPosition, uint32_t pageTableEntries,
               uint32_t rows = kv::kVerifyRows);
  // A tree lane's chunk: its emitted nodes' DFS rows. liveNodes is the
  // batch-uniform live node count — a leafless comb's eight chain rows cost
  // a chain's verify instead of the full tree's.
  [[nodiscard]] static kv::ChunkedPrefillParams
  verifyTreeParams(uint64_t logicalPosition, uint32_t pageTableEntries,
                   uint32_t liveNodes = RICHENGINE_TREE_VERIFY_NODES - 1);

  static void addPrefillStore(metal::CommandGraph &graph, RichKvLayer layer,
                              metal::MetalBuffer chunkKeys,
                              metal::MetalBuffer chunkValues,
                              metal::MetalBuffer pageTable,
                              const kv::ChunkedPrefillParams &params,
                              kv::Layout layout);
  // Queries and output are [KV head][row][query head in group][dimension] and
  // must not alias. Encode the store before attention; both stay in one
  // compute encoder. The plan owns both dispatch grids and their exact scratch.
  // prefillWorkspace() bounds every legal history for the command's largest
  // sequence.
  static void addPrefill(metal::CommandGraph &graph, RichKvLayer layer,
                         metal::MetalBuffer queries, metal::MetalBuffer output,
                         metal::MetalBuffer partials,
                         metal::MetalBuffer statistics,
                         metal::MetalBuffer pageTable,
                         const kv::ChunkedPrefillParams &chunk,
                         const PrefillAttentionPlan &plan,
                         AttentionBlocks blocks = {},
                         const kv::DuoPolicy &duo = {});
  // Stores each lane's chunk (verifyParams, one per plan lane) and attends
  // its verify rows with the plan's split counts. When `gatePacked` and
  // `gateHidden` are bound (a Plain-input out-projection), the reduce
  // dispatch also applies the query gate addVerifyGate would, from the lane's
  // packed QKV rows into `gateHidden` — one fewer dispatch and no
  // attention-row round trip, bitwise identical. With `gateHidden` bound and
  // `gatePacked` empty the no-gate fusion runs instead: the reduce writes
  // `gateHidden` directly (verify_attention_reduce_gather_*, chain plans).
  // With a sparse plan, `blocks` names the lanes' block lists
  // (addBlockLists); a zero stride leaves every tile attending its whole
  // history. The fused gate variants are dense-only; a sparse reduce writes
  // `buffers.output`.
  static void addVerify(metal::CommandGraph &graph, RichKvLayer layer,
                        PagedVerifyBuffers buffers,
                        std::span<const kv::ChunkedPrefillParams> chunks,
                        const VerifyAttentionPlan &plan,
                        metal::MetalBuffer gatePacked = {},
                        metal::MetalBuffer gateHidden = {},
                        AttentionBlocks blocks = {}, bool headGate = false,
                        const kv::DuoPolicy &duo = {});
  // One dispatch of the block lists of up to a batch of sequences of query
  // rows, whose block masks are rows of `mask`, `maskWords` words each
  // (metal/abi/PagedAttention.h) that cover each sequence's history: each
  // sequence's tiles of eight rows, its tile t's list into list
  // blocks.list + its list + t. A list holds at most blocks.stride entries,
  // which the masks' rows must keep to.
  static void addBlockLists(metal::CommandGraph &graph,
                            const metal::MetalBuffer &mask, uint32_t maskWords,
                            std::span<const BlockListRows> sequences,
                            const AttentionBlocks &blocks);
  // The tree-verify tail after acceptance: the store wrote every node's K/V
  // at committed + emitted row, while the committed tokens are the retained
  // path — this dispatch copies each path row's slab to its path slot
  // committed + i, skipping slots already correct. Encode after
  // decode_accept_tree wrote retained/retainedPath.
  static void
  addVerifyTreeCompact(metal::CommandGraph &graph, RichKvLayer layer,
                       std::span<const metal::MetalBuffer> pageTables,
                       metal::MetalBuffer retainedPath,
                       metal::MetalBuffer retained,
                       std::span<const kv::ChunkedPrefillParams> chunks,
                       uint32_t lanes, kv::Layout layout);
};

} // namespace richengine::ops
