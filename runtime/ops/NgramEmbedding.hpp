#pragma once

// The n-gram embedding (kernels/prefill/ngram_embedding.metal,
// kernels/decode/ngram_embedding.metal), Qwen3.8-Flash-Next's PLE: the GPU's
// hash of a step's n-grams into table rows, and the gate and dilated
// convolution through which the rows' projections reach each stream of a
// hyper-connected residual. Its table's gather is ops::Embedding's and its
// projections run through ops::Linear; model/Qwen4Exp.cpp's layer encoder
// composes them. Ported from the vendored
// runtime/qwen4/ops/NgramEmbedding.hpp.

#include "metal/CommandGraph.hpp"
#include "metal/abi/NgramEmbedding.h"
#include "ops/Normalization.hpp"

#include <cstdint>

namespace richengine::ops {

// The gate and convolution over `streams` streams of `hidden` values: `taps`
// taps `dilation` rows apart.
struct NgramShape final {
  uint32_t hidden = 0;
  uint32_t streams = 0;
  uint32_t taps = 0;
  uint32_t dilation = 0;
  [[nodiscard]] constexpr uint32_t width() const noexcept {
    return hidden * streams;
  }
  [[nodiscard]] constexpr uint32_t history() const noexcept {
    return (taps - 1) * dilation;
  }
};

struct NgramEmbedding final {
  static void addGate(metal::CommandGraph &graph, metal::MetalBuffer key,
                      metal::MetalBuffer value, metal::MetalBuffer streams,
                      const NormWeights &keyNorm, const NormWeights &queryNorm,
                      const NormWeights &convolutionNorm,
                      metal::MetalBuffer gated,
                      metal::MetalBuffer convolutionInput, NgramShape shape,
                      uint32_t rows);
  // One sequence's rows; writes the history after them unless historyOut is
  // empty.
  static void addConvolution(metal::CommandGraph &graph,
                             metal::MetalBuffer convolutionInput,
                             metal::MetalBuffer historyIn,
                             metal::MetalBuffer historyOut,
                             metal::MetalBuffer taps, metal::MetalBuffer gated,
                             metal::MetalBuffer streams, NgramShape shape,
                             uint32_t rows);
  // The history after the first `rows` rows of one sequence's prefill (a
  // state captured inside its command).
  static void addHistory(metal::CommandGraph &graph,
                         metal::MetalBuffer convolutionInput,
                         metal::MetalBuffer historyIn,
                         metal::MetalBuffer historyOut, NgramShape shape,
                         uint32_t rows);
  // One tree lane's rows. `treeNodes` is the selector's descriptor table
  // and `treeMasks` the input pass's ancestor masks, both viewed at this
  // lane's RICHENGINE_TREE_VERIFY_NODES rows.
  static void addConvolutionTree(metal::CommandGraph &graph,
                                 metal::MetalBuffer convolutionInput,
                                 metal::MetalBuffer historyIn,
                                 metal::MetalBuffer taps,
                                 metal::MetalBuffer gated,
                                 metal::MetalBuffer streams,
                                 metal::MetalBuffer treeNodes,
                                 metal::MetalBuffer treeMasks,
                                 NgramShape shape, uint32_t rows);
  // The history after a lane's `retained` (a GPU count) rows.
  static void addCommit(metal::CommandGraph &graph,
                        metal::MetalBuffer convolutionInput,
                        metal::MetalBuffer historyIn,
                        metal::MetalBuffer historyOut,
                        metal::MetalBuffer retained, NgramShape shape);
  // The history after a tree lane's retained path. `retainedPath` is the
  // lane's depth-ordered row indices.
  static void addCommitTree(metal::CommandGraph &graph,
                            metal::MetalBuffer convolutionInput,
                            metal::MetalBuffer historyIn,
                            metal::MetalBuffer historyOut,
                            metal::MetalBuffer retainedPath,
                            metal::MetalBuffer retained, NgramShape shape);
  static void addHash(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                      metal::MetalBuffer before, metal::MetalBuffer indices,
                      const NgramHashParams &params, uint32_t heads);
  // Tree-verify hash: each row's token context follows its ancestor path,
  // with `before` supplying tokens before the lane anchor.
  static void addHashTree(metal::CommandGraph &graph, metal::MetalBuffer tokens,
                          metal::MetalBuffer before, metal::MetalBuffer indices,
                          metal::MetalBuffer treeNodes,
                          metal::MetalBuffer treeMasks,
                          const NgramHashParams &params, uint32_t heads);
};

} // namespace richengine::ops
