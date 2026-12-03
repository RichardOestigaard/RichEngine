#pragma once

#include "metal/MetalBackend.hpp"
#include "model/DFlashDraft.hpp"
#include "model/Model.hpp"
#include "model/StateLayout.hpp"
#include "model/SlotFile.hpp"
#include "ops/PagedKv.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace richengine::model {

struct GdnParityBuffers final {
  metal::MetalBuffer stateBase;
  std::vector<metal::MetalBuffer> convolutionLayers;
  std::vector<metal::MetalBuffer> recurrentLayers;
};

class GdnCell final {
public:
  ~GdnCell();
  GdnCell(const GdnCell &) = delete;
  GdnCell &operator=(const GdnCell &) = delete;

  [[nodiscard]] const GdnParityBuffers &buffers() const noexcept {
    return buffers_;
  }

  // A lane's cell when `cached` is false; a cached state's smaller cell,
  // whose recurrent regions hold codec bytes rather than the running
  // matrix, when true.
  [[nodiscard]] bool cached() const noexcept { return cached_; }

private:
  GdnCell(metal::MetalBackend &backend,
              std::shared_ptr<StateAllocationTracker> tracker,
              GdnStateLayout layout,
              std::string_view label, bool cached = false);

  std::shared_ptr<StateAllocationTracker> tracker_;
  GdnParityBuffers buffers_;
  uint64_t actualAllocatedBytes_ = 0;
  bool cached_ = false;

  friend class CompositeStateStorage;
};

struct LogicalLengths final {
  uint64_t targetTokens = 0;
  uint64_t draftBase = 0;
  uint32_t draftLength = 0;

  [[nodiscard]] uint64_t draftEnd() const noexcept {
    return draftBase + draftLength;
  }
  [[nodiscard]] bool
  hasCompleteDraftWindow(uint32_t draftCapacity) const noexcept {
    return draftCapacity && draftEnd() == targetTokens &&
           draftLength == std::min<uint64_t>(targetTokens, draftCapacity);
  }

  bool operator==(const LogicalLengths &) const = default;
};

struct LaneMetadata final {
  uint64_t requestId = 0;
  uint32_t activeParity = 0;
  LogicalLengths lengths;

  [[nodiscard]] bool assigned() const noexcept { return requestId != 0; }
};

class CompositeStateStorage;

// One GDN cell plus one draft ring: the buffers a cached state occupies.
struct CachedStateBuffers final {
  std::shared_ptr<GdnCell> gdn;
  std::shared_ptr<DFlashDraftRing> draft;
};

// Free buffers available for reuse: a lane takes two cells and a ring, a
// cached state one of each. Both return them here; idle buffers are released
// only by reclaim.
struct StateBufferPool final {
  std::vector<std::shared_ptr<GdnCell>> cells;
  // Cached-state cells (codec layout) pool apart from the lanes': a lane
  // never reuses one, a cached state never a lane's.
  std::vector<std::shared_ptr<GdnCell>> cachedCells;
  std::vector<std::shared_ptr<DFlashDraftRing>> rings;
  // Cleared when the storage goes away; late returns then just free.
  bool open = true;
};

// One copy of a state on its way to disk, in a buffer of the backend's like
// every other: resident, and set aside by the memory plan. The write reads
// this copy, so the state's own buffers return to the pool as soon as it is
// taken.
struct StateStaging final {
  metal::MetalBuffer buffer;

  [[nodiscard]] std::span<std::byte> bytes() const {
    return {static_cast<std::byte *>(buffer.contents()), buffer.sizeBytes()};
  }
};

// A copy of one lane's committed state, either in RAM (a pooled GDN cell and
// draft ring, returned to the pool when the last reference drops) or on disk
// (one slot of the state file). It cannot be rebuilt from KV pages of either
// format; nothing mutable is exposed.
class CompositeStateImpl final : public CompositeState {
public:
  ~CompositeStateImpl() override;
  CompositeStateImpl(const CompositeStateImpl &) = delete;
  CompositeStateImpl &operator=(const CompositeStateImpl &) = delete;

  [[nodiscard]] uint64_t bytes() const noexcept override {
    return bytes_;
  }
  [[nodiscard]] uint64_t residentBytes() const noexcept override {
    return disk_ ? 0 : bytes();
  }
  [[nodiscard]] bool canOffload() const noexcept override {
    return !disk_ && file_ && file_->writable();
  }
  [[nodiscard]] std::unique_ptr<StateOffload>
  offload(std::function<void()> completion) const override;
  [[nodiscard]] std::unique_ptr<StateOffload>
  persist(std::function<void()> completion) const override;
  void label(std::vector<std::byte> label) const override;

private:
  CompositeStateImpl(std::shared_ptr<StateBufferPool> pool,
                     CachedStateBuffers buffers, CompositeStateLayout layout,
                     LogicalLengths lengths,
                     std::shared_ptr<SlotFile> file,
                     std::shared_ptr<StateStaging> staging);
  CompositeStateImpl(CompositeStateLayout layout, LogicalLengths lengths,
                     uint64_t bytes, std::shared_ptr<SlotFile> file,
                     std::shared_ptr<SlotFile::Slot> disk);
  // Copies the spans of one state into staging and starts the write that
  // carries them to disk; the ticket's state() is the disk copy. Null when
  // the tier cannot admit another state. The engine starts one state write
  // at a time (StateCache::startWrite), so the staging copy is free here.
  [[nodiscard]] static std::unique_ptr<StateOffload>
  write(const std::shared_ptr<SlotFile> &file,
        const std::shared_ptr<StateStaging> &staging,
        const std::vector<std::span<std::byte>> &spans,
        CompositeStateLayout layout, LogicalLengths lengths, uint64_t bytes,
        std::function<void()> completion);

  std::shared_ptr<StateBufferPool> pool_;
  CachedStateBuffers buffers_;
  CompositeStateLayout layout_;
  LogicalLengths lengths_;
  uint64_t bytes_ = 0;
  std::shared_ptr<SlotFile> file_;
  std::shared_ptr<StateStaging> staging_;
  std::shared_ptr<SlotFile::Slot> disk_;

  friend class CompositeStateStorage;
};

// Live cells keep their buffers; only idle buffers may be reclaimed.
class CompositeStateStorage final {
public:
  // The file, when given, holds one state per slot and shares the cache's
  // disk budget.
  CompositeStateStorage(metal::MetalBackend &backend,
                   metal::AllocationAdmission admitAllocation,
                   CompositeStateLayout layout,
                   std::shared_ptr<SlotFile> file);

  ~CompositeStateStorage();
  CompositeStateStorage(const CompositeStateStorage &) = delete;
  CompositeStateStorage &operator=(const CompositeStateStorage &) = delete;

  // Whether cached states of this layout code the recurrent matrix as
  // int8: the default, unless RICHENGINE_CACHED_STATES=exact or the layout
  // does not code evenly. Whoever sizes a stored state from the layout
  // (the slot file, a record check) picks the same mode.
  [[nodiscard]] static bool cachesInt8(const CompositeStateLayout &layout) noexcept;
  // What one stored state of the layout occupies in that mode
  // (CompositeStateLayout::cachedBytes or exactBytes).
  [[nodiscard]] static uint64_t storedBytes(const CompositeStateLayout &layout) noexcept {
    return cachesInt8(layout) ? layout.cachedBytes() : layout.exactBytes();
  }

  [[nodiscard]] const LaneMetadata &metadata(uint32_t lane) const;
  // An assigned lane's buffers, read through the cells and the ring it
  // holds: current() is the GDN cell its next transition reads, next() the
  // one that transition writes, draft() its draft ring. swapParity()
  // exchanges current and next.
  [[nodiscard]] const GdnParityBuffers &current(uint32_t lane) const;
  [[nodiscard]] const GdnParityBuffers &next(uint32_t lane) const;
  [[nodiscard]] const std::vector<DFlashDraftRingLayer> &draft(uint32_t lane) const;

  // Activation takes pooled buffers and asks the governor once for all the
  // pool lacks, together with `extraBytes` for what else the request's start
  // allocates (`allocateExtra`, run first in the same admission). A start is
  // only useful whole, so a refusal allocates nothing, leaves the pool as it
  // was and retains its cause. Activation resets the logical lengths; a
  // lane that starts from length zero clears its current cell with
  // clearForColdStart before its first transition. Release returns the
  // lane's buffers to the pool.
  [[nodiscard]] metal::AllocationResult
  tryActivateLane(uint32_t lane, uint64_t requestId, uint64_t extraBytes = 0,
                  const std::function<void()> &allocateExtra = {});
  void releaseLane(uint32_t lane, uint64_t requestId);
  // A lane that starts at length zero without a restore reads zero recurrent
  // state; its first transition overwrites the other parity.
  void clearForColdStart(uint32_t lane);

  // Returns one pooled buffer to macOS, a cell before a ring, keeping one
  // lane's cells and ring when keepLane: what a reclaim step for a denied
  // allocation releases. Zero when none is left to give. Active lanes and
  // cached states are never moved or reclaimed.
  [[nodiscard]] uint64_t releaseOneIdle(bool keepLane) noexcept;
  [[nodiscard]] uint32_t idleCells() const noexcept;
  [[nodiscard]] uint32_t idleRings() const noexcept;
  // What activating a lane lacks in the idle pool, in cached states: each
  // holds one GDN cell and one draft ring, a lane two cells and a ring.
  [[nodiscard]] uint32_t statesToActivate() const noexcept;

  // Hot-path metadata operations; neither performs a buffer copy.
  void updateLengths(uint32_t lane, LogicalLengths lengths);
  void swapParity(uint32_t lane);

  // Copies committed state into a pooled or newly admitted cache slot while
  // the lane retains its own cells. Returns nullptr on capacity pressure,
  // with nothing allocated; dropping a cached state makes its slot available
  // for retry.
  [[nodiscard]] std::shared_ptr<const CompositeStateImpl>
  snapshot(uint32_t lane);
  // A pooled cell + ring a decode step's capture dispatch writes its
  // boundary state into; null when the pool has none free and the governor
  // denies new ones. makeCaptured wraps them once the step commits (or to
  // return them to the pool when the step's rows fell short).
  [[nodiscard]] std::optional<CachedStateBuffers> acquireCapture();
  // Copies the lane's live draft ring into a capture's ring. The ring is
  // indexed by absolute position, so the copy holds every slot a window
  // ending at the capture boundary reads.
  void captureDraftRing(uint32_t lane, CachedStateBuffers &buffers);
  [[nodiscard]] std::shared_ptr<const CompositeState>
  makeCaptured(CachedStateBuffers buffers, LogicalLengths lengths);
  [[nodiscard]] bool canSnapshotToDisk() const noexcept {
    return file_ && file_->writable();
  }
  // Writes the lane's committed state to the disk tier from its own cells,
  // taking no cache slot; the ticket carries the disk copy. Null without a
  // tier that accepts writes, or when the quota cannot admit another state.
  [[nodiscard]] std::unique_ptr<StateOffload>
  snapshotToDisk(uint32_t lane, std::function<void()> completion);
  // Restores `state` into the lane's current cell, and into its draft ring
  // when restoreDraftState. A RAM state is copied now, runs `committed` and
  // returns null; a disk state returns the read, whose finish() runs it.
  [[nodiscard]] std::unique_ptr<StateRestore> beginRestore(
      uint32_t lane, const CompositeState &state, bool restoreDraftState,
      std::function<void()> completion, std::function<void()> committed);
  // Takes back the disk copy of a state at `tokens` that an earlier process
  // recorded in a persistent tier's file. A cached state holds a complete
  // draft window, so its lengths follow from its boundary.
  [[nodiscard]] std::shared_ptr<const CompositeState> adopt(const SlotRecord &record,
                                                            uint32_t tokens);

  [[nodiscard]] uint64_t actualAllocatedBytes() const noexcept {
    return allocations_->bytes.load(std::memory_order_relaxed);
  }
  // The buffer a state's write to the disk tier stages through; zero without
  // a tier.
  [[nodiscard]] uint64_t stagingBytes() const noexcept {
    return staging_ ? staging_->buffer.sizeBytes() : 0;
  }
  [[nodiscard]] CompositeStateLayout layout() const noexcept { return layout_; }

private:
  struct Buffers final {
    std::array<std::shared_ptr<GdnCell>,
               CompositeStateLayout::kLaneGdnCells>
        gdn;
    std::shared_ptr<DFlashDraftRing> draft;
  };
  struct Lane final {
    LaneMetadata metadata;
    Buffers cells;
  };

  [[nodiscard]] Lane &lane(uint32_t index);
  [[nodiscard]] const Lane &lane(uint32_t index) const;
  void validateLengths(const LogicalLengths &lengths,
                       bool cacheSnapshot) const;
  static void requireAssigned(const Lane &lane);
  // `cells` GDN cells and a draft ring: the pool's buffers, and one
  // admission for everything the pool lacks and for the caller's extra. A
  // refusal allocates nothing and takes nothing from the pool.
  [[nodiscard]] metal::AllocationResult
  acquire(uint32_t cells, std::string_view label, Buffers &buffers,
          uint64_t extraBytes = 0,
          const std::function<void()> &allocateExtra = {}, bool cached = false);
  // The bytes of the cells and the ring the pool lacks of that.
  [[nodiscard]] uint64_t missingBytes(uint32_t cells, bool cached = false) const noexcept;
  void restore(uint32_t lane, const CompositeStateImpl &state,
               bool restoreDraftState);
  void restoreLengths(uint32_t lane, LogicalLengths lengths, bool restoreDraft);
  [[nodiscard]] std::shared_ptr<const CompositeStateImpl>
  snapshot(uint32_t lane, LogicalLengths lengths);

  metal::MetalBackend &backend_;
  metal::AllocationAdmission admitAllocation_;
  CompositeStateLayout layout_;
  std::shared_ptr<StateAllocationTracker> allocations_;
  std::shared_ptr<StateBufferPool> pool_;
  std::array<Lane, ExecutionLimits::maximumBatchWidth> lanes_;
  std::shared_ptr<SlotFile> file_;
  std::shared_ptr<StateStaging> staging_;
  // Cached states hold the recurrent matrix as int8 codes (RICHENGINE_
  // CACHED_STATES; "exact" keeps the running layout, as does a layout that
  // does not code evenly).
  bool cachedInt8_ = false;
};

} // namespace richengine::model
