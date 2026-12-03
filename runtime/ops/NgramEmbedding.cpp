#include "ops/NgramEmbedding.hpp"

#include "metal/abi/NgramEmbedding.h"
#include "ops/KernelNames.hpp"

#include <stdexcept>
#include <utility>

namespace richengine::ops {
namespace {

constexpr uint32_t kThreads = RICHENGINE_HYPER_CONNECTION_ROW_THREADS;

// The gate's and convolution's kernels hold a row's per-stream values in
// arrays of the most streams a mix reads.
void requireShape(NgramShape shape) {
  if (!shape.hidden || !shape.streams ||
      shape.streams > RICHENGINE_HYPER_CONNECTION_MAXIMUM_STREAMS ||
      !shape.taps ||
      !shape.dilation)
    throw std::invalid_argument("invalid n-gram embedding shape");
}

uint32_t groups(uint32_t width) { return (width + kThreads - 1) / kThreads; }

NgramEmbeddingParams ngramParams(NgramShape shape, uint32_t rows,
                                 bool writeHistory) {
  return {rows,        shape.hidden,   shape.streams,
          shape.taps, shape.dilation, writeHistory ? 1u : 0u};
}

} // namespace

void NgramEmbedding::addGate(metal::CommandGraph &graph,
                             metal::MetalBuffer key, metal::MetalBuffer value,
                             metal::MetalBuffer streams,
                             const NormWeights &keyNorm,
                             const NormWeights &queryNorm,
                             const NormWeights &convolutionNorm,
                             metal::MetalBuffer gated,
                             metal::MetalBuffer convolutionInput,
                             NgramShape shape, uint32_t rows) {
  requireShape(shape);
  graph.add(std::string(kNgramEmbeddingGate),
            {std::move(key), std::move(value), std::move(streams),
             keyNorm.buffer, queryNorm.buffer, convolutionNorm.buffer,
             std::move(gated), std::move(convolutionInput)},
            ngramParams(shape, rows, false), {rows, 1, 1}, {kThreads, 1, 1});
}

void NgramEmbedding::addConvolution(metal::CommandGraph &graph,
                                    metal::MetalBuffer convolutionInput,
                                    metal::MetalBuffer historyIn,
                                    metal::MetalBuffer historyOut,
                                    metal::MetalBuffer taps,
                                    metal::MetalBuffer gated,
                                    metal::MetalBuffer streams,
                                    NgramShape shape, uint32_t rows) {
  requireShape(shape);
  const bool writeHistory = static_cast<bool>(historyOut);
  const uint32_t gridRows = rows + (writeHistory ? shape.history() : 0);
  graph.add(std::string(kNgramEmbeddingConv),
            {std::move(convolutionInput), historyIn,
             writeHistory ? historyOut : historyIn, std::move(taps),
             std::move(gated), std::move(streams)},
            ngramParams(shape, rows, writeHistory),
            {gridRows, groups(shape.width()), 1}, {kThreads, 1, 1});
}

void NgramEmbedding::addHistory(metal::CommandGraph &graph,
                                metal::MetalBuffer convolutionInput,
                                metal::MetalBuffer historyIn,
                                metal::MetalBuffer historyOut,
                                NgramShape shape, uint32_t rows) {
  requireShape(shape);
  if (!rows)
    throw std::invalid_argument("invalid n-gram embedding history");
  graph.add(std::string(kNgramEmbeddingHistory),
            {std::move(convolutionInput), std::move(historyIn),
             std::move(historyOut)},
            ngramParams(shape, rows, true),
            {shape.history(), groups(shape.width()), 1}, {kThreads, 1, 1});
}


void NgramEmbedding::addConvolutionTree(
    metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
    metal::MetalBuffer historyIn, metal::MetalBuffer taps,
    metal::MetalBuffer gated, metal::MetalBuffer streams,
    metal::MetalBuffer treeNodes, metal::MetalBuffer treeMasks,
    NgramShape shape, uint32_t rows) {
  if (!rows || rows > RICHENGINE_TREE_VERIFY_NODES)
    throw std::invalid_argument("invalid tree PLE convolution rows");
  const NgramEmbeddingParams params = ngramParams(shape, rows, false);
  graph.add("ngram_embedding_conv_tree",
            {std::move(convolutionInput), std::move(historyIn),
             std::move(taps), std::move(gated), std::move(streams),
             std::move(treeNodes), std::move(treeMasks)},
            params, {rows, groups(shape.width()), 1}, {kThreads, 1, 1});
}

void NgramEmbedding::addCommit(metal::CommandGraph &graph,
                               metal::MetalBuffer convolutionInput,
                               metal::MetalBuffer historyIn,
                               metal::MetalBuffer historyOut,
                               metal::MetalBuffer retained, NgramShape shape) {
  requireShape(shape);
  graph.add(std::string(kNgramEmbeddingCommit),
            {std::move(convolutionInput), std::move(historyIn),
             std::move(historyOut), std::move(retained)},
            ngramParams(shape, 0, true),
            {shape.history(), groups(shape.width()), 1}, {kThreads, 1, 1});
}

void NgramEmbedding::addHash(metal::CommandGraph &graph,
                             metal::MetalBuffer tokens,
                             metal::MetalBuffer before,
                             metal::MetalBuffer indices,
                             const NgramHashParams &params, uint32_t heads) {
  if (!params.rows || !params.row_stride ||
      heads != (params.ngram - 1) * params.heads_per_ngram ||
      heads > NGRAM_EMBEDDING_MAXIMUM_HEADS ||
      params.ngram > NGRAM_EMBEDDING_MAXIMUM_NGRAM)
    throw std::invalid_argument("invalid n-gram hash");
  graph.add(std::string(kNgramEmbeddingHash),
            {std::move(tokens), std::move(before), std::move(indices)}, params,
            {groups(params.rows), 1, 1}, {kThreads, 1, 1});
}


void NgramEmbedding::addCommitTree(
    metal::CommandGraph &graph, metal::MetalBuffer convolutionInput,
    metal::MetalBuffer historyIn, metal::MetalBuffer historyOut,
    metal::MetalBuffer retainedPath, metal::MetalBuffer retained,
    NgramShape shape) {
  const NgramEmbeddingParams params =
      ngramParams(shape, RICHENGINE_TARGET_VERIFY_ROWS, false);
  graph.add("ngram_embedding_commit_tree",
            {std::move(convolutionInput), std::move(historyIn),
             std::move(historyOut), std::move(retainedPath),
             std::move(retained)},
            params, {shape.history(), groups(shape.width()), 1},
            {kThreads, 1, 1});
}

void NgramEmbedding::addHashTree(
    metal::CommandGraph &graph, metal::MetalBuffer tokens,
    metal::MetalBuffer before, metal::MetalBuffer indices,
    metal::MetalBuffer treeNodes, metal::MetalBuffer treeMasks,
    const NgramHashParams &params, uint32_t heads) {
  (void)heads;
  graph.add("ngram_embedding_hash_tree",
            {std::move(tokens), std::move(before), std::move(indices),
             std::move(treeNodes), std::move(treeMasks)},
            params, {params.rows, 1, 1}, {1, 1, 1});
}

} // namespace richengine::ops
