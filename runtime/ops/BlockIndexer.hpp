#pragma once

// The block indexer of a block-sparse attention (Qwen3.8-Flash-Next's QSA,
// for one), which picks the blocks a full-attention layer's rows attend
// (kernels/shared/block_indexer.metal). Its projections run through
// ops::Linear; a target composes them.

#include "metal/CommandGraph.hpp"
#include "metal/abi/BlockIndexer.h"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace richengine::ops {

// Where a layer's block index sits for a dispatch's lanes: lane l's pooled
// keys through index table tables[l], an entry per logical page
// (RichKvPage), `offset` bytes into the index plane each entry names
// (metal/abi/BlockIndexer.h). Every KV page keeps its index in its extent's
// index plane, whatever its form, so an index table has entries of its own
// (kv::PageStorage::writeIndexEntries and indexOffset).
struct BlockIndex final {
  std::span<const metal::MetalBuffer> tables;
  uint32_t offset = 0;
};

// The indexer's rows of a dispatch's lanes (a verify step's, or a prefill
// sequence as one): `rows` query rows of each lane, lane l's from logical
// position firstPositions[l], which attend sparsely past topBlocks complete
// blocks of the index; bitmaps of maskWords words and scores of scoreStride
// per row, which cover each row's complete blocks and its tail.
struct IndexerRows final {
  uint32_t rows = 0;
  std::span<const uint32_t> firstPositions;
  BlockIndex index;
  uint32_t topBlocks = 0;
  uint32_t maskWords = 0;
  uint32_t scoreStride = 0;
};

// The blocks a dispatch's lanes' rows complete, which the pool pools: lane
// l's counts[l] BlockIndexerBlock records from record l * laneRecords of
// `records`, from the rows' raw keys (`keys`, bf16 rows of
// BLOCK_INDEXER_DIMENSION as the project writes them) and the tokens before
// lane l's rows from pending[l], its pending keys (BLOCK_INDEXER_PENDING bf16
// rows).
struct IndexerBlocks final {
  metal::MetalBuffer records;
  std::span<const uint32_t> counts;
  uint32_t laneRecords = 0;
  metal::MetalBuffer keys;
  std::span<const metal::MetalBuffer> pending;
};

struct BlockIndexer final {
  // The complete blocks of BLOCK_INDEXER_BLOCK tokens before the last of
  // `rows` rows from `firstPosition`, its own included.
  [[nodiscard]] static constexpr uint64_t completeBlocks(uint64_t firstPosition, uint32_t rows) noexcept {
    return (firstPosition + rows) / BLOCK_INDEXER_BLOCK;
  }
  // Whether any row of `rows` from `firstPosition` attends sparsely: has
  // more than topBlocks complete blocks.
  [[nodiscard]] static bool sparse(uint32_t firstPosition, uint32_t rows, uint32_t topBlocks) noexcept {
    return completeBlocks(firstPosition, rows) > topBlocks;
  }
  // The indexer's query heads, normalized and rotated (bf16 rows of
  // BLOCK_INDEXER_HEADS heads), and the rows' raw keys (bf16).
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                         const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                         metal::MetalBuffer queries, metal::MetalBuffer keys, const IndexerRows &rows);
  // The pooled keys of the blocks the lanes' rows complete, into the index,
  // rotated by the target's RoPE of `inverseFrequencies` scaled by ropeScale,
  // as the queries' tables are: YaRN's attention factor, 1 without YaRN.
  static void addPool(metal::CommandGraph &graph, const IndexerBlocks &blocks, const NormWeights &keyNorm,
                      metal::MetalBuffer inverseFrequencies, float ropeScale, const IndexerRows &rows);
  // The rows' scores of their complete blocks' pooled keys and, from them,
  // their bitmaps. A dispatch of one lane scores its rows in batches of the
  // score scratch's scoreRows rows; one of several lanes scores every lane's
  // rows at once, which the scratch must hold.
  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer scores,
                        uint32_t scoreRows, metal::MetalBuffer mask, const IndexerRows &rows);
  // The fused score-and-select (block_indexer_topk): one dispatch per row
  // does both, into `mask`, the score scratch `scores` reused as working
  // space. `locks` runs the kernel's page-probe prefilter first (a
  // LOCKS-style restriction of which pages' blocks get scored).
  static void addTopk(metal::CommandGraph &graph, metal::MetalBuffer queries,
                      metal::MetalBuffer scores, metal::MetalBuffer mask,
                      const IndexerRows &rows, bool locks = false);
  // The decode-time window over an already-selected mask
  // (block_indexer_window): each row keeps only its blocks below
  // `sink` and at or past `complete - window`, its tail always kept.
  static void addWindow(metal::CommandGraph &graph, metal::MetalBuffer mask,
                        uint32_t window, uint32_t sink, const IndexerRows &rows);
  // A sequence's pending keys of one layer after its first `retained` rows
  // from `firstPosition`, of which `keys` holds the raw keys: those of the
  // block they leave open, from `keys` and `pendingIn`, its pending keys
  // before them.
  static void addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer pendingIn,
                         metal::MetalBuffer pendingOut, uint32_t firstPosition, uint32_t retained);
  // Tree verify: pool each block a row's path completes into that row's
  // temporary block key rather than into the index. `treeNodes` is the
  // selector's lane-major comb table and `treeMasks` the input pass's
  // ancestor bitmasks (both RICHENGINE_TREE_VERIFY_NODES a lane); `rows.rows`
  // is that same lane stride and `firstPositions` the lanes' anchors.
  static void addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks,
                          metal::MetalBuffer treeNodes, metal::MetalBuffer treeMasks,
                          metal::MetalBuffer blockKeys, const NormWeights &keyNorm,
                          metal::MetalBuffer inverseFrequencies, float ropeScale,
                          const IndexerRows &rows);
  // Tree verify: score history blocks from the index and step-local blocks
  // from addTreePool's keys, emit each row's sparse block bitmap, and emit
  // the per-row scratch-slot masks the sparse tree attention reads.
  static void addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries,
                            metal::MetalBuffer blockKeys, metal::MetalBuffer treeNodes,
                            metal::MetalBuffer treeMasks, metal::MetalBuffer scores,
                            metal::MetalBuffer mask, metal::MetalBuffer rowMasks,
                            const IndexerRows &rows);
  // Each verify lane's pending keys of each of `layers` layers after the rows
  // it retained (`retained`, a count per lane the GPU wrote), from the step's
  // keys of every layer (`layerRows` rows apart, each lane's `laneRows` rows
  // from firstPositions[l] after the lanes before it) and pendingIn[l], the
  // lane's pending keys before the step; a lane's layers follow each other in
  // its pending keys.
  static void addCommit(metal::CommandGraph &graph, metal::MetalBuffer keys, uint32_t layers, uint32_t layerRows,
                        uint32_t laneRows, std::span<const uint32_t> firstPositions, metal::MetalBuffer retained,
                        std::span<const metal::MetalBuffer> pendingIn,
                        std::span<const metal::MetalBuffer> pendingOut);
  // The tree commit: write the retained path's completed block keys into the
  // lane's index, then roll its pending keys forward along that path.
  // `retainedPath` is decode_accept_tree's lane-major row table.
  static void addTreeCommit(metal::CommandGraph &graph, metal::MetalBuffer keys,
                            metal::MetalBuffer blockKeys, uint32_t layers,
                            uint32_t layerRows, uint32_t laneRows,
                            std::span<const uint32_t> firstPositions,
                            metal::MetalBuffer retainedPath,
                            metal::MetalBuffer retained,
                            std::span<const metal::MetalBuffer> pendingIn,
                            std::span<const metal::MetalBuffer> pendingOut,
                            std::span<const metal::MetalBuffer> indexTables,
                            uint32_t indexLayerBytes);
};

} // namespace richengine::ops
