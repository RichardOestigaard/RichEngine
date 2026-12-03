#include "ops/BlockIndexer.hpp"

#include "metal/abi/BlockIndexer.h"
#include "metal/abi/ExecutionGeometry.h"
#include "ops/BufferExtent.hpp"
#include "ops/KernelNames.hpp"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>
#include <vector>

namespace richengine::ops {

namespace {

constexpr uint64_t kKeyBytes = BLOCK_INDEXER_DIMENSION * sizeof(uint16_t);
constexpr uint64_t kPendingBytes = BLOCK_INDEXER_PENDING * kKeyBytes;

// The parameters every indexer dispatch of `rows`' lanes shares.
BlockIndexerParams indexerParams(const IndexerRows &rows) {
  if (!rows.rows || rows.firstPositions.empty() ||
      rows.firstPositions.size() > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      rows.index.tables.size() != rows.firstPositions.size())
    throw std::invalid_argument("invalid indexer rows");
  BlockIndexerParams params{.lanes = static_cast<uint32_t>(rows.firstPositions.size()),
                            .rows = rows.rows,
                            .first_position = {},
                            .counts = {},
                            .lane_records = 0,
                            .row_offset = 0,
                            .top_blocks = rows.topBlocks,
                            .mask_words = rows.maskWords,
                            .score_stride = rows.scoreStride,
                            .index_offset = rows.index.offset,
                            .rope_scale = 0.0F};
  std::ranges::copy(rows.firstPositions, std::begin(params.first_position));
  return params;
}

} // namespace

void BlockIndexer::addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                              const NormWeights &queryNorm, metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
                              metal::MetalBuffer queries, metal::MetalBuffer keys, const IndexerRows &rows) {
  const BlockIndexerParams params = indexerParams(rows);
  if (!queryNorm.float32) throw std::invalid_argument("the indexer query norm is not F32");
  const uint64_t laneRows = uint64_t{params.lanes} * rows.rows;
  requireBytes(query, laneRows * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query");
  requireBytes(key, laneRows * BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer key");
  requireBytes(queryNorm.buffer, BLOCK_INDEXER_DIMENSION * sizeof(float), "indexer query norm");
  requireBytes(ropeCos, laneRows * BLOCK_INDEXER_ROPE_PAIRS * sizeof(float), "indexer RoPE cosine");
  requireBytes(ropeSin, laneRows * BLOCK_INDEXER_ROPE_PAIRS * sizeof(float), "indexer RoPE sine");
  requireBytes(queries, laneRows * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t), "indexer queries");
  requireBytes(keys, laneRows * kKeyBytes, "indexer keys");
  graph.add(std::string(kBlockIndexerProject),
            {std::move(query), std::move(key), queryNorm.buffer, std::move(ropeCos), std::move(ropeSin),
             std::move(queries), std::move(keys)},
            params, {rows.rows, BLOCK_INDEXER_HEADS + 1, params.lanes}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addPool(metal::CommandGraph &graph, const IndexerBlocks &blocks, const NormWeights &keyNorm,
                           metal::MetalBuffer inverseFrequencies, float ropeScale, const IndexerRows &rows) {
  BlockIndexerParams params = indexerParams(rows);
  if (blocks.counts.size() != params.lanes || blocks.pending.size() != params.lanes ||
      (params.lanes > 1 && !blocks.laneRecords))
    throw std::invalid_argument("invalid indexer blocks");
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  params.lane_records = blocks.laneRecords;
  params.rope_scale = ropeScale;
  uint32_t most = 0;
  for (uint32_t lane = 0; lane < params.lanes; ++lane) {
    const uint32_t count = blocks.counts[lane];
    if (count && params.lanes > 1 && count > blocks.laneRecords)
      throw std::invalid_argument("an indexer lane's blocks overrun the next lane's");
    // A lane's rows complete at most the blocks their last row ends, the
    // first of them reaching back into its pending keys.
    if (count > completeBlocks(rows.firstPositions[lane], rows.rows) - rows.firstPositions[lane] / BLOCK_INDEXER_BLOCK)
      throw std::invalid_argument("an indexer lane's blocks are not its rows'");
    requireBytes(blocks.records, (uint64_t{blocks.laneRecords} * lane + count) * sizeof(BlockIndexerBlock),
                 "indexer block");
    requireBytes(blocks.pending[lane], kPendingBytes, "indexer pending keys");
    params.counts[lane] = count;
    most = std::max(most, count);
  }
  if (!most) return;
  requireBytes(blocks.keys, uint64_t{params.lanes} * rows.rows * kKeyBytes, "indexer keys");
  metal::BufferList bindings{blocks.records, blocks.keys};
  appendLaneBindings(bindings, blocks.pending);
  bindings.insert(bindings.end(),
                  {keyNorm.buffer, std::move(inverseFrequencies)});
  appendLaneBindings(bindings, rows.index.tables);
  graph.add(std::string(kBlockIndexerPool), std::move(bindings), params,
            {most, params.lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer scores,
                             uint32_t scoreRows, metal::MetalBuffer mask, const IndexerRows &rows) {
  BlockIndexerParams params = indexerParams(rows);
  if (!scoreRows || !rows.topBlocks || !rows.maskWords ||
      (params.lanes > 1 && scoreRows < uint64_t{params.lanes} * rows.rows))
    throw std::invalid_argument("invalid indexer selection");
  uint32_t blocks = 0;
  for (const uint32_t first : rows.firstPositions)
    blocks = std::max(blocks, static_cast<uint32_t>(completeBlocks(first, rows.rows)));
  // A row's scores hold each complete block before it, and its bitmap those
  // and its tail block: the kernels write no further.
  if (rows.scoreStride < blocks || uint64_t{rows.maskWords} * 32 <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  const uint64_t laneRows = uint64_t{params.lanes} * rows.rows;
  requireBytes(queries, laneRows * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t), "indexer queries");
  requireBytes(scores, (params.lanes > 1 ? laneRows : std::min<uint64_t>(scoreRows, rows.rows)) *
                           uint64_t{rows.scoreStride} * sizeof(float),
               "indexer score");
  requireBytes(mask, laneRows * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
  // One lane's rows in batches of the scratch's rows; several lanes' at once.
  const uint32_t batchRows = params.lanes > 1 ? rows.rows : scoreRows;
  for (uint32_t offset = 0; offset < rows.rows; offset += batchRows) {
    params.row_offset = offset;
    params.rows = std::min(batchRows, rows.rows - offset);
    metal::BufferList bindings{queries};
    appendLaneBindings(bindings, rows.index.tables);
    bindings.push_back(scores);
    graph.add(std::string(kBlockIndexerScore), std::move(bindings), params,
              {(blocks + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS,
               (params.rows + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS, params.lanes},
              {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
    graph.add(std::string(kBlockIndexerSelect), {scores, mask}, params, {params.rows, params.lanes, 1},
              {BLOCK_INDEXER_SELECT_THREADS, 1, 1});
  }
}

void BlockIndexer::addTopk(metal::CommandGraph &graph, metal::MetalBuffer queries,
                           metal::MetalBuffer scores, metal::MetalBuffer mask,
                           const IndexerRows &rows, bool locks) {
  if (!rows.rows || rows.firstPositions.empty() ||
      rows.firstPositions.size() > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      rows.index.tables.size() != rows.firstPositions.size() ||
      !rows.topBlocks || !rows.maskWords || !rows.scoreStride)
    throw std::invalid_argument("invalid indexer topk rows");
  uint32_t blocks = 0;
  for (const uint32_t first : rows.firstPositions)
    blocks = std::max(blocks, static_cast<uint32_t>(completeBlocks(first, rows.rows)));
  if (blocks > uint64_t{BLOCK_INDEXER_TOPK_THREADS} * BLOCK_INDEXER_TOPK_LOCAL)
    throw std::invalid_argument("indexer topk history exceeds the fused kernel's reach");
  if (rows.scoreStride < blocks || uint64_t{rows.maskWords} * 32 <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  const uint64_t laneRows =
      uint64_t{rows.firstPositions.size()} * rows.rows;
  requireBytes(queries, laneRows * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(scores, laneRows * uint64_t{rows.scoreStride} * sizeof(float),
               "indexer score");
  requireBytes(mask, laneRows * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
  BlockIndexerTopkParams params{
      .lanes = static_cast<uint32_t>(rows.firstPositions.size()),
      .rows = rows.rows,
      .first_position = {},
      .top_blocks = rows.topBlocks,
      .mask_words = rows.maskWords,
      .score_stride = rows.scoreStride,
      .index_offset = rows.index.offset,
      .window_blocks = 0,
      .sink_blocks = 0,
      .prefilter = locks ? 1u : 0u};
  std::ranges::copy(rows.firstPositions, std::begin(params.first_position));
  metal::BufferList bindings{std::move(queries)};
  appendLaneBindings(bindings, rows.index.tables);
  bindings.insert(bindings.end(), {std::move(scores), std::move(mask)});
  graph.add(std::string(kBlockIndexerTopk), std::move(bindings), params,
            {rows.rows, params.lanes, 1},
            {BLOCK_INDEXER_TOPK_THREADS, 1, 1});
}

void BlockIndexer::addWindow(metal::CommandGraph &graph, metal::MetalBuffer mask,
                             uint32_t window, uint32_t sink, const IndexerRows &rows) {
  if (!rows.rows || rows.firstPositions.empty() ||
      rows.firstPositions.size() > RICHENGINE_MAXIMUM_BATCH_WIDTH || !rows.maskWords)
    throw std::invalid_argument("invalid indexer window rows");
  const uint64_t laneRows =
      uint64_t{rows.firstPositions.size()} * rows.rows;
  requireBytes(mask, laneRows * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
  BlockIndexerWindowParams params{
      .lanes = static_cast<uint32_t>(rows.firstPositions.size()),
      .rows = rows.rows,
      .first_position = {},
      .mask_words = rows.maskWords,
      .window_blocks = window,
      .sink_blocks = sink};
  std::ranges::copy(rows.firstPositions, std::begin(params.first_position));
  graph.add(std::string(kBlockIndexerWindow), {std::move(mask)}, params,
            {rows.rows, params.lanes, 1}, {BLOCK_INDEXER_TOPK_THREADS, 1, 1});
}

void BlockIndexer::addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks,
                               metal::MetalBuffer treeNodes, metal::MetalBuffer treeMasks,
                               metal::MetalBuffer blockKeys, const NormWeights &keyNorm,
                               metal::MetalBuffer inverseFrequencies, float ropeScale,
                               const IndexerRows &rows) {
  BlockIndexerParams params = indexerParams(rows);
  if (blocks.counts.size() != params.lanes || blocks.pending.size() != params.lanes ||
      !blocks.laneRecords || rows.rows != RICHENGINE_TREE_VERIFY_NODES)
    throw std::invalid_argument("invalid indexer tree blocks");
  if (!(ropeScale > 0.0F)) throw std::invalid_argument("invalid indexer RoPE scale");
  params.lane_records = blocks.laneRecords;
  params.rope_scale = ropeScale;
  for (uint32_t lane = 0; lane < params.lanes; ++lane) {
    const uint32_t count = blocks.counts[lane];
    if (count > blocks.laneRecords)
      throw std::invalid_argument("an indexer lane's blocks overrun its records");
    requireBytes(blocks.pending[lane], kPendingBytes, "indexer pending keys");
    params.counts[lane] = count;
  }
  const uint64_t laneRows = uint64_t{params.lanes} * rows.rows;
  requireBytes(blocks.keys, laneRows * kKeyBytes, "indexer keys");
  requireBytes(blockKeys, laneRows * kKeyBytes, "indexer block keys");
  requireBytes(treeNodes, laneRows * sizeof(uint32_t), "indexer tree nodes");
  requireBytes(treeMasks, laneRows * sizeof(uint32_t), "indexer tree masks");
  metal::BufferList bindings{blocks.records, blocks.keys, std::move(treeNodes),
                             std::move(treeMasks)};
  appendLaneBindings(bindings, blocks.pending);
  bindings.insert(bindings.end(), {keyNorm.buffer, std::move(inverseFrequencies),
                                   std::move(blockKeys)});
  graph.add("block_indexer_pool_tree", std::move(bindings), params,
            {rows.rows, params.lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries,
                                 metal::MetalBuffer blockKeys, metal::MetalBuffer treeNodes,
                                 metal::MetalBuffer treeMasks, metal::MetalBuffer scores,
                                 metal::MetalBuffer mask, metal::MetalBuffer rowMasks,
                                 const IndexerRows &rows) {
  const BlockIndexerParams params = indexerParams(rows);
  if (!rows.topBlocks || !rows.maskWords || rows.rows != RICHENGINE_TREE_VERIFY_NODES)
    throw std::invalid_argument("invalid indexer tree selection");
  uint32_t blocks = 0, history = 0;
  for (const uint32_t anchor : rows.firstPositions) {
    blocks = std::max(blocks, static_cast<uint32_t>(completeBlocks(anchor, rows.rows)));
    history = std::max(history, anchor / BLOCK_INDEXER_BLOCK);
  }
  if (rows.scoreStride < blocks || uint64_t{rows.maskWords} * 32 <= blocks)
    throw std::invalid_argument("indexer scores or bitmaps narrower than the rows' history");
  const uint64_t laneRows = uint64_t{params.lanes} * rows.rows;
  requireBytes(queries, laneRows * BLOCK_INDEXER_HEADS * BLOCK_INDEXER_DIMENSION * sizeof(uint16_t),
               "indexer queries");
  requireBytes(blockKeys, laneRows * kKeyBytes, "indexer block keys");
  requireBytes(treeNodes, laneRows * sizeof(uint32_t), "indexer tree nodes");
  requireBytes(treeMasks, laneRows * sizeof(uint32_t), "indexer tree masks");
  requireBytes(scores, laneRows * uint64_t{rows.scoreStride} * sizeof(float), "indexer score");
  requireBytes(mask, laneRows * rows.maskWords * sizeof(uint32_t), "indexer bitmap");
  requireBytes(rowMasks, laneRows * sizeof(uint32_t), "indexer row masks");
  metal::BufferList bindings{std::move(queries), std::move(blockKeys),
                             std::move(treeNodes), std::move(treeMasks)};
  appendLaneBindings(bindings, rows.index.tables);
  bindings.push_back(scores);
  graph.add("block_indexer_score_tree", std::move(bindings), params,
            {(history + BLOCK_INDEXER_SCORE_BLOCKS - 1) / BLOCK_INDEXER_SCORE_BLOCKS + 1,
             (rows.rows + BLOCK_INDEXER_SCORE_ROWS - 1) / BLOCK_INDEXER_SCORE_ROWS,
             params.lanes},
            {BLOCK_INDEXER_SCORE_THREADS, 1, 1});
  graph.add("block_indexer_select_tree",
            {scores, treeNodes, treeMasks, std::move(mask), std::move(rowMasks)},
            params, {rows.rows, params.lanes, 1},
            {BLOCK_INDEXER_SELECT_THREADS, 1, 1});
}

void BlockIndexer::addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer pendingIn,
                              metal::MetalBuffer pendingOut, uint32_t firstPosition, uint32_t retained) {
  requireBytes(keys, uint64_t{retained} * kKeyBytes, "indexer keys");
  requireBytes(pendingIn, kPendingBytes, "indexer pending keys");
  requireBytes(pendingOut, kPendingBytes, "indexer pending keys");
  const BlockIndexerPendingParams params{
      .lanes = 1, .rows = retained, .layer_rows = 0, .first_position = {firstPosition}, .retained = {retained}};
  graph.add(std::string(kBlockIndexerPending), {std::move(keys), std::move(pendingIn), std::move(pendingOut)},
            params, {1, 1, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addCommit(metal::CommandGraph &graph, metal::MetalBuffer keys, uint32_t layers, uint32_t layerRows,
                             uint32_t laneRows, std::span<const uint32_t> firstPositions, metal::MetalBuffer retained,
                             std::span<const metal::MetalBuffer> pendingIn,
                             std::span<const metal::MetalBuffer> pendingOut) {
  const auto lanes = static_cast<uint32_t>(firstPositions.size());
  if (!layers || !laneRows || !lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH || pendingIn.size() != lanes ||
      pendingOut.size() != lanes || uint64_t{lanes} * laneRows > layerRows)
    throw std::invalid_argument("invalid indexer commit");
  requireBytes(keys, uint64_t{layers} * layerRows * kKeyBytes, "indexer keys");
  requireBytes(retained, uint64_t{lanes} * sizeof(uint32_t), "indexer retained rows");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(pendingIn[lane], layers * kPendingBytes, "indexer pending keys");
    requireBytes(pendingOut[lane], layers * kPendingBytes, "indexer pending keys");
  }
  BlockIndexerPendingParams params{
      .lanes = lanes, .rows = laneRows, .layer_rows = layerRows, .first_position = {}, .retained = {}};
  std::ranges::copy(firstPositions, std::begin(params.first_position));
  metal::BufferList bindings{std::move(keys), std::move(retained)};
  appendLaneBindings(bindings, pendingIn);
  appendLaneBindings(bindings, pendingOut);
  graph.add(std::string(kBlockIndexerCommit), std::move(bindings), params,
            {layers, lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

void BlockIndexer::addTreeCommit(metal::CommandGraph &graph, metal::MetalBuffer keys,
                                 metal::MetalBuffer blockKeys, uint32_t layers,
                                 uint32_t layerRows, uint32_t laneRows,
                                 std::span<const uint32_t> firstPositions,
                                 metal::MetalBuffer retainedPath,
                                 metal::MetalBuffer retained,
                                 std::span<const metal::MetalBuffer> pendingIn,
                                 std::span<const metal::MetalBuffer> pendingOut,
                                 std::span<const metal::MetalBuffer> indexTables,
                                 uint32_t indexLayerBytes) {
  const auto lanes = static_cast<uint32_t>(firstPositions.size());
  if (!layers || !laneRows || !lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      pendingIn.size() != lanes || pendingOut.size() != lanes ||
      indexTables.size() != lanes || uint64_t{lanes} * laneRows > layerRows)
    throw std::invalid_argument("invalid indexer tree commit");
  const uint64_t keyBytes = uint64_t{layers} * layerRows * kKeyBytes;
  requireBytes(keys, keyBytes, "indexer keys");
  requireBytes(blockKeys, keyBytes, "indexer block keys");
  requireBytes(retainedPath,
               uint64_t{lanes} * RICHENGINE_TARGET_VERIFY_ROWS * sizeof(uint32_t),
               "indexer retained path");
  requireBytes(retained, uint64_t{lanes} * sizeof(uint32_t), "indexer retained rows");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(pendingIn[lane], layers * kPendingBytes, "indexer pending keys");
    requireBytes(pendingOut[lane], layers * kPendingBytes, "indexer pending keys");
  }
  BlockIndexerTreeCommitParams params{.lanes = lanes,
                                      .rows = laneRows,
                                      .layer_rows = layerRows,
                                      .index_layer_bytes = indexLayerBytes,
                                      .first_position = {}};
  std::ranges::copy(firstPositions, std::begin(params.first_position));
  metal::BufferList bindings{std::move(keys), std::move(blockKeys),
                             std::move(retainedPath), std::move(retained)};
  appendLaneBindings(bindings, pendingIn);
  appendLaneBindings(bindings, pendingOut);
  appendLaneBindings(bindings, indexTables);
  graph.add("block_indexer_commit_tree", std::move(bindings), params,
            {layers, lanes, 1}, {BLOCK_INDEXER_DIMENSION, 1, 1});
}

} // namespace richengine::ops
