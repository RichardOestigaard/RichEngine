#pragma once

// The draft runtime's uniform interface. Every draft implementation —
// DFlash2's width pathways, the plain DFlash, DSpark, DSpline, the MTP
// drafts and the no-op NullDraft — exposes the same four encode points
// through it, so the engine's decode/verify/prefill encoders program the
// draft polymorphically instead of visiting a variant of unrelated types.
// The interface is a compile firewall too: RuntimeImpl no longer parses
// every draft implementation's header, and encode sites compile once
// rather than instantiating per alternative.

#include "model/DFlashDraft.hpp"

#include <cstdint>
#include <span>

namespace richengine::metal {
class CommandGraph;
} // namespace richengine::metal

namespace richengine::ops {
class Projection;
struct DraftSelectorBuffers;
struct SamplingPolicy;
} // namespace richengine::ops

namespace richengine::model {

class DSparkDraft;
class DFlashV1Draft;

class DraftRuntime {
public:
  virtual ~DraftRuntime() = default;

  virtual void addContextPrefill(
      metal::CommandGraph &graph, DFlashPrefillBuffers buffers, uint32_t rows,
      std::span<const DFlashPrefillSpan> spans) const = 0;

  // The superset of every implementation's decode arguments: the
  // transformer drafts (DFlash2, V1, DSpark, DSpline) read devicePack —
  // the committed step's DecodeStepPackLane block the attention splits
  // take each lane's cache length from — and ignore passLimits; the MTP
  // drafts read passLimits (empty caps nothing) and ignore devicePack.
  virtual void addDecode(
      metal::CommandGraph &graph, DFlashDecodeBuffers buffers,
      const ops::Projection &vocabularyProjection,
      std::span<const uint32_t> cacheLengths,
      const metal::MetalBuffer &devicePack,
      std::span<const uint32_t> passLimits) const = 0;

  // treeMask marks greedy, unconstrained lanes whose selector emits
  // sibling leaves for tree verification; 0 selects the chain-only
  // pipeline. Implementations without a candidate DAG ignore it.
  virtual void addSelection(
      metal::CommandGraph &graph, const ops::DraftSelectorBuffers &buffers,
      std::span<const uint32_t> anchors,
      std::span<const ops::SamplingPolicy> policies,
      uint32_t treeMask) const = 0;

  virtual void addContextCommit(
      metal::CommandGraph &graph, DFlashContextBuffers buffers,
      std::span<const uint32_t> startPositions) const = 0;

  // The kind this implementation serves as a runtime class, mirroring the
  // variant alternatives the engine used to inspect: Null for the no-op
  // draft (including a RICHENGINE_NO_DRAFT-forced one), DFlashTwo for the
  // DFlash2 width pathways whatever the layout's trained kind (a LiLiCorr
  // draft runs the DFlash2 class). Runtime behavior gates that mean the
  // layout's trained kind read geometry.draft.kind instead.
  [[nodiscard]] virtual DraftKind draftKind() const noexcept = 0;

  // Whether the draft's decode binds the committed step pack, so the
  // GPU-chained predraft can encode ahead of the host-known cache
  // lengths: true of the transformer drafts, false of the MTP drafts and
  // the null draft.
  [[nodiscard]] virtual bool chainable() const noexcept { return false; }

  // Narrowing accessors for the kind-specific runtime paths (the ANE
  // DSpark backbone's phase decomposition, the confidence-head scoring,
  // the V1 draft's acceptance bookkeeping). Null for every other kind.
  [[nodiscard]] virtual const DSparkDraft *asDSpark() const noexcept {
    return nullptr;
  }
  [[nodiscard]] virtual const DFlashV1Draft *asDFlashV1() const noexcept {
    return nullptr;
  }
};

} // namespace richengine::model
