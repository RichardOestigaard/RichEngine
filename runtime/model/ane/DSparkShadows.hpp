#pragma once

#include "model/Model.hpp"
#include "model/ane/DSparkContract.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/DraftAttention.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace richengine::model::ane {

// Derived fp16 shadow rings for one fixed-shape ANE DSpark artifact. The
// canonical bf16 rings stay in CompositeStateStorage; these tensors are
// runtime-only derived state and are never serialized with a conversation.
//
// Artifact tensor order is layer-major:
//   keys   [layer][lane][head][slot][dim]
//   values [layer][lane][head][dim][slot]
class DSparkShadows final {
public:
  DSparkShadows(metal::MetalBackend &backend,
                std::shared_ptr<StateAllocationTracker> tracker,
                const DSparkGeometry &geometry);
  ~DSparkShadows();
  DSparkShadows(const DSparkShadows &) = delete;
  DSparkShadows &operator=(const DSparkShadows &) = delete;

  [[nodiscard]] const DSparkGeometry &geometry() const noexcept {
    return geometry_;
  }
  [[nodiscard]] const metal::MetalBuffer &keys() const noexcept {
    return keys_;
  }
  [[nodiscard]] const metal::MetalBuffer &values() const noexcept {
    return values_;
  }
  // One layer's fixed-width artifact rows, covering every lane.
  [[nodiscard]] metal::MetalBuffer layerKeys(uint32_t layer) const;
  [[nodiscard]] metal::MetalBuffer layerValues(uint32_t layer) const;
  // One lane of one layer, used by single-sequence prefill updates.
  [[nodiscard]] metal::MetalBuffer laneKeys(uint32_t layer,
                                            uint32_t lane) const;
  [[nodiscard]] metal::MetalBuffer laneValues(uint32_t layer,
                                              uint32_t lane) const;

  [[nodiscard]] bool dirty(uint32_t lane) const;
  void markDirty(uint32_t lane);
  void markAllDirty();
  // Called only after the rebuild command is known successful. Encode alone
  // must never clean a lane: cancellation leaves the shadow contents stale.
  void markClean(uint32_t lane);

  void addPrefillUpdate(metal::CommandGraph &graph, uint32_t layer,
                        uint32_t lane, metal::MetalBuffer sourceKeys,
                        metal::MetalBuffer sourceValues, uint32_t tokens,
                        uint32_t startPosition,
                        ops::DraftAttentionShape shape) const;
  void addCommitUpdate(
      metal::CommandGraph &graph, uint32_t layer,
      std::span<const metal::MetalBuffer> sourceKeys,
      std::span<const metal::MetalBuffer> sourceValues,
      metal::MetalBuffer retainedCounts,
      std::span<const uint32_t> startPositions,
      ops::DraftAttentionShape shape,
      uint32_t queryRows = RICHENGINE_DRAFT_QUERY_ROWS) const;
  // Rebuilds every lane of one layer from its authoritative rings. The
  // caller tracks completion and then calls markClean per rebuilt lane.
  void addRebuild(metal::CommandGraph &graph, uint32_t layer,
                  std::span<const metal::MetalBuffer> sourceKeys,
                  std::span<const metal::MetalBuffer> sourceValues,
                  ops::DraftAttentionShape shape) const;

  [[nodiscard]] uint64_t tensorBytes() const noexcept;
  [[nodiscard]] uint64_t allocatedBytes() const noexcept {
    return actualAllocatedBytes_;
  }

private:
  void requireLayerLane(uint32_t layer, uint32_t lane) const;
  void requireShape(ops::DraftAttentionShape shape) const;

  std::shared_ptr<StateAllocationTracker> tracker_;
  DSparkGeometry geometry_;
  metal::MetalBuffer keys_;
  metal::MetalBuffer values_;
  std::vector<uint8_t> dirty_;
  uint64_t actualAllocatedBytes_ = 0;
};

} // namespace richengine::model::ane
