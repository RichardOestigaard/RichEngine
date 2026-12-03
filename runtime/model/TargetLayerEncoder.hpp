#pragma once

// The layer-encode seam: TargetModel's per-layer dispatch is delegated to
// the target architecture's registered encoder (ModelRegistry.hpp's
// TargetArchRegistration::makeEncoder; a null factory selects the standard
// encoder). A new architecture implements the four hooks in its own
// translation unit instead of branching the shared layer loops. The step
// records the hooks walk live in the internal TargetModelGemmaHelpers.hpp.
#include "model/TargetModel.hpp"
#include "ops/Linear.hpp"

#include <memory>
#include <span>

namespace richengine::model {

// The pass inputs addPrefill routes to the active layer encoder:
// PrefillStep::extension holds one until the encoder's beginPrefill
// replaces it with the encoder's own per-pass state record.
struct TargetPrefillInputs {
  // The caller's per-layer scalar overrides — the DiffusionGemma encoder
  // pass runs the trunk with the separately packed encoder scalars while
  // its canvas pass keeps the files' (decoder) values. Empty applies each
  // layer's packed layer_scalar.
  std::span<const float> layerScalars;
};

class TargetLayerEncoder {
public:
  virtual ~TargetLayerEncoder() = default;

  // One layer of the pass over rows [input -> output]; the prefill hook
  // returns the buffer the layer's rows land in (`output` today).
  virtual metal::MetalBuffer addPrefillLayer(TargetModel::PrefillStep &step,
                                           uint32_t index,
                                           metal::MetalBuffer input,
                                           metal::MetalBuffer output) const = 0;
  virtual void addVerifyLayer(TargetModel::VerifyStep &step, uint32_t index,
                              metal::MetalBuffer input,
                              metal::MetalBuffer output) const = 0;
  // The encoder's per-pass state, built once before the layer loop.
  // step.extension holds the routed pass inputs (prefill:
  // TargetPrefillInputs) on entry and the encoder's state record after.
  virtual void beginPrefill(TargetModel::PrefillStep &) const {}
  virtual void beginVerify(TargetModel::VerifyStep &) const {}
  // Whether the encoder writes the capture layers' rows itself (qwen4exp's
  // stream-mean capture): the shared loops' flat row copies of the layer
  // output are skipped then. False keeps the shared RowCopy capture.
  [[nodiscard]] virtual bool capturesHidden() const { return false; }
  // Whether the architecture's end hooks below produce the rows the LM head
  // consumes, replacing the target's ordinary final RMS norm. qwen4exp's
  // final hyper-connection mix does; every other target keeps finalNorm.
  [[nodiscard]] virtual bool replacesFinalNorm() const { return false; }
  // The pass end after the last layer. `headInput` is the buffer the shared
  // loop would pass to the head; an encoder whose replacesFinalNorm is true
  // writes the head's input rows into it.
  // Final-layer step hook, before another packed step can overwrite
  // architecture-owned per-step scratch. Unlike endPrefill it must not write
  // the head input; qwen4exp uses it for additive DMTP residual capture.
  virtual void endPrefillStep(TargetModel::PrefillStep &) const {}
  virtual void endPrefill(TargetModel::PrefillStep &,
                          metal::MetalBuffer /*headInput*/) const {}
  virtual void endVerify(TargetModel::VerifyStep &,
                         metal::MetalBuffer /*headInput*/) const {}
  // Optional architecture continuation pass after acceptance bookkeeping has
  // written OutputTokens/RetainedCount and before the next chained predraft.
  // qwen4exp uses this seam for its RICHENGINE_DMTP commit pass; the default
  // is a structural no-op for every other target.
  // Terminal prompt-anchor rows are independent of chain/tree acceptance:
  // feed them before whichever verify shape the first decode uses.
  virtual void encodeDmtpPrefillAnchors(
      metal::CommandGraph &, std::span<const uint32_t> /*stateLanes*/,
      std::span<const uint32_t> /*anchorTokens*/, bool /*tree*/,
      ops::LinearScratch /*linearScratch*/) const {}
  [[nodiscard]] virtual bool dmtpActive() const { return false; }
  // Persistent per-state-lane DMTP T1/hidden rows the draft conditioner
  // consumes. Empty outside qwen4exp's active DMTP path.
  [[nodiscard]] virtual metal::MetalBuffer dmtpT1Tokens() const { return {}; }
  [[nodiscard]] virtual metal::MetalBuffer dmtpHmtpStash() const { return {}; }
  // Measurement-only shadow T1 rows of the dense-expert ablation runner
  // (RICHENGINE_DMTP_COMPARE_DENSE). Empty unless the dual-run compare is
  // active; see Qwen4Exp.cpp for the exact contract.
  [[nodiscard]] virtual metal::MetalBuffer dmtpCompareT1Tokens() const { return {}; }
  virtual void encodeDmtpCommit(
      metal::CommandGraph &, metal::MetalBuffer /*outputTokens*/,
      metal::MetalBuffer /*retainedCounts*/,
      uint32_t /*lanes*/, uint32_t /*outputStride*/,
      std::span<const uint64_t> /*firstPositions*/,
      std::span<const uint32_t> /*stateLanes*/,
      std::span<const uint32_t> /*anchorTokens*/,
      ops::LinearScratch /*linearScratch*/) const {}
  // A chain-verify step's input hook: TargetModel::addVerifyInput calls it
  // after the token gather with the verify rows' tokens and the
  // pleNgram - 1 tokens before each lane's first row (`plePriorTokens`,
  // empty for targets without the qwen4exp PLE hash, which the GPU
  // computes from them). `pleRowIds` carries the rows' PLE table ids a
  // streamed table stages (qwen4ExpVerifyPleIds); empty lets the encoder
  // hash them on the GPU.
  virtual void onVerifyInput(metal::CommandGraph &,
                             metal::MetalBuffer /*verifyInput*/,
                             metal::MetalBuffer /*plePriorTokens*/,
                             uint32_t /*lanes*/,
                             uint32_t /*verifyStride*/,
                             std::span<const uint32_t> /*pleRowIds*/ = {}) const {}
  // A tree-verify step's input hook, called after verify_input_tree_tokens
  // has published the row tokens, positions and ancestor masks. qwen4exp
  // uses it for its tree-aware PLE hash or streamed-table staging.
  virtual void onVerifyTreeInput(metal::CommandGraph &,
                                 metal::MetalBuffer /*verifyInput*/,
                                 metal::MetalBuffer /*treeTokens*/,
                                 metal::MetalBuffer /*treeNodes*/,
                                 metal::MetalBuffer /*treeCounts*/,
                                 metal::MetalBuffer /*treeMasks*/,
                                 metal::MetalBuffer /*plePriorTokens*/,
                                 uint32_t /*lanes*/) const {}
  // The auxiliary-state commit at the end of TargetModel::addStateCommit:
  // the shared commit consumed the GDN cells; an arch whose state cells
  // reserve auxiliaryBytes (qwen4exp's PLE history and QSA pending keys)
  // commits them here from the same lane cells and retained counts.
  virtual void commitState(metal::CommandGraph &,
                           const TargetModelCommitBuffers & /*buffers*/,
                           uint32_t /*lanes*/,
                           uint32_t /*verifyStride*/) const {}
  // The tree auxiliary-state commit at the end of
  // TargetModel::addStateCommitTree. `retainedPath` holds each lane's
  // depth-ordered tree row indices.
  virtual void commitStateTree(metal::CommandGraph &,
                               const TargetModelCommitBuffers & /*buffers*/,
                               metal::MetalBuffer /*retainedPath*/,
                               uint32_t /*lanes*/) const {}
};

// The Gemma 4 target's layer encoder (TargetModelGemma.cpp), shared by the
// gemma4 and diffusion_gemma archs — the diffusion trunk's canvas and
// encoder-scalar state is its step extension.
[[nodiscard]] std::unique_ptr<TargetLayerEncoder>
makeGemmaLayerEncoder(const TargetModel &model);

// The qwen4exp target's layer encoder (Qwen4Exp.cpp): the hyper-connected
// residual streams, the PLE layer and the QSA sparse attention. The pieces
// whose kernels richengine does not have yet throw named errors at encode
// time rather than silently skipping.
[[nodiscard]] std::unique_ptr<TargetLayerEncoder>
makeQwen4LayerEncoder(const TargetModel &model);

// The lfm3 target's layer encoder (TargetModelLfm3.cpp): the tri-hybrid
// conv/sliding/global schedule, sandwich norms and the head-wise attention
// gate.
[[nodiscard]] std::unique_ptr<TargetLayerEncoder>
makeLfm3LayerEncoder(const TargetModel &model);

// The maxwell_moe target's layer encoder (MaxwellMoe.cpp): the
// hyper-connected streams' mHC mixes and the per-KV-group MBSA routes. The
// pieces whose kernels richengine does not have yet throw named errors at
// encode time rather than silently skipping.
[[nodiscard]] std::unique_ptr<TargetLayerEncoder>
makeMaxwellLayerEncoder(const TargetModel &model);

// The nemotron target's layer encoder (Nemotron.cpp): the tri-hybrid's
// one-sub-layer blocks — the Mamba-2 mixers, the plain GQA attention
// blocks and the ungated relu-squared MoE blocks.
[[nodiscard]] std::unique_ptr<TargetLayerEncoder>
makeNemotronLayerEncoder(const TargetModel &model);

} // namespace richengine::model
