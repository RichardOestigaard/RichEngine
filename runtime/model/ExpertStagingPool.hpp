#pragma once

// Shared host staging for predictive expert reads. Unlike the per-layer
// host cache, one bounded pool is shared by every streamed MoE layer. A
// staging slot owns the complete arena-consumable plane slices of one
// (layer, expert) pair, so adoption is a byte copy with no repacking.
//
// Exact demand joins speculation only at piece granularity. Once routing is
// authoritative the untaken tail is halted; pieces already copied are adopted
// at once, only pieces already in flight are waited for, and untaken or failed
// pieces are read in the foreground. Copying uses dedicated worker threads so
// adoption overlaps foreground reads of the remaining pieces. Host memory is
// the first implementation;
// the same piece/ownership contract is intended for a future shared GPU
// staging buffer and repack/copy kernel.

#include "model/PackedExpertStore.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>

namespace richengine::model {

class ExpertStagingPool final {
  struct Entry;

public:
  struct Options final {
    // Total staging reservation. The derived slot count is bytes / expert
    // footprint; one pool is shared by every layer.
    uint64_t bytes = 0;
    // memcpy workers used for staged-piece adoption.
    uint32_t copyWorkers = 4;
    // Background reader-pool concurrency of each expert's speculative batch.
    // Four mirrors the upstream ahead reader share.
    uint32_t readReaders = 4;
    // Speculative read granularity. 512 KiB mirrors upstream's ahead pieces:
    // exact demand may adopt completed pieces without joining or waiting for
    // an incomplete neighboring piece of the same plane region.
    uint64_t pieceBytes = uint64_t{512} << 10;
    // Defensive bound on metadata size when bytes is very large.
    uint32_t maximumSlots = 512;
  };

  struct CopyJob final {
    std::span<const uint8_t> source;
    std::span<uint8_t> destination;
  };

  // Completion handle of a group of adoption memcpys. Destruction waits, so
  // an exception in exact staging cannot leave a worker writing into a slot
  // after that slot is released for reuse.
  class CopyTicket final {
  public:
    ~CopyTicket();
    CopyTicket(const CopyTicket &) = delete;
    CopyTicket &operator=(const CopyTicket &) = delete;
    void wait();

  private:
    friend class ExpertStagingPool;
    explicit CopyTicket(size_t count);
    void finishOne() noexcept;

    std::atomic<size_t> remaining_;
    std::mutex mutex_;
    std::condition_variable changed_;
  };

  // A pinned view of one staged expert. The pin prevents slot reuse until
  // every adoption copy sourced from it has been queued and waited for by
  // exact staging. Completion checks are non-blocking and piece granular.
  class Claim final {
  public:
    ~Claim();
    Claim(const Claim &) = delete;
    Claim &operator=(const Claim &) = delete;
    // Whole-region helpers remain for diagnostic callers. Piece helpers are
    // the exact-demand path: a piece is adoptable precisely when its own
    // background read task ended successfully.
    [[nodiscard]] bool complete(uint32_t region) const noexcept;
    [[nodiscard]] std::span<const uint8_t> bytes(uint32_t region) const noexcept;
    [[nodiscard]] uint32_t pieceCount(uint32_t region) const noexcept;
    [[nodiscard]] bool completePiece(uint32_t region, uint32_t piece) const noexcept;
    [[nodiscard]] std::span<const uint8_t> bytesPiece(uint32_t region,
                                                       uint32_t piece) const noexcept;
    // Exact piece ownership after retirement. Complete means the piece's
    // speculative read ended successfully. Reading means it was already taken
    // when the batch was halted, so exact demand may wait for just this piece.
    // Untaken and failed pieces remain foreground demand; untracked pieces are
    // outside this entry's read map.
    enum class PieceState : uint8_t {
      Complete,
      Reading,
      Untaken,
      Failed,
      Untracked,
    };
    [[nodiscard]] PieceState pieceState(uint32_t region,
                                        uint32_t piece) const noexcept;
    // Waits for one already-taken piece. Untaken, ended, and untracked pieces
    // return immediately; failure remains visible through pieceState().
    void waitPiece(uint32_t region, uint32_t piece) const noexcept;

  private:
    friend class ExpertStagingPool;
    explicit Claim(std::shared_ptr<ExpertStagingPool::Entry> entry);
    std::shared_ptr<ExpertStagingPool::Entry> entry_;
  };

  ExpertStagingPool(
      const std::array<uint64_t, kPackedExpertRegions> &regionBytes,
      Options options);
  ~ExpertStagingPool();
  ExpertStagingPool(const ExpertStagingPool &) = delete;
  ExpertStagingPool &operator=(const ExpertStagingPool &) = delete;

  [[nodiscard]] uint32_t capacity() const noexcept { return capacity_; }
  [[nodiscard]] uint64_t slotBytes() const noexcept { return slotStride_; }
  [[nodiscard]] uint64_t pieceBytes() const noexcept { return options_.pieceBytes; }
  [[nodiscard]] const std::array<uint64_t, kPackedExpertRegions> &
  regionBytes() const noexcept {
    return regionBytes_;
  }

  // Starts speculative whole-region reads for ranked ids in order, filling
  // free slots and returning how many experts were newly queued. Existing
  // entries are not duplicated; capacity pressure truncates the ranked tail.
  // `targetStep` zero is the legacy unscoped same-step prediction. Nonzero
  // horizon entries are rejected once exact routing for their target step has
  // already retired the layer. When `startedOut` is non-null it receives the
  // experts whose entries were newly queued, in admission order. This is a
  // hint and never throws to its caller.
  uint32_t start(uint32_t layer, std::shared_ptr<PackedExpertStore> store,
                 std::span<const uint32_t> ids,
                 uint64_t expectedEpoch = UINT64_MAX,
                 uint64_t targetStep = 0,
                 std::vector<uint32_t> *startedOut = nullptr) noexcept;

  // Free slots after opportunistic retirement pruning. This is a sizing
  // hint for predictive admission, not a reservation.
  [[nodiscard]] uint32_t freeCapacity() noexcept;

  // Retires one entry regardless of its target step. Exact demand uses this
  // when a future-targeted prediction becomes authoritative earlier than its
  // predictor expected; retirement is still non-blocking and piece-safe.
  void retireExpert(uint32_t layer, uint32_t expert) noexcept;

  // Updates one live entry's target exactly. R3's unified admission uses it
  // when two predictor families name the same bytes for different deadlines;
  // legacy retarget() below keeps its monotonic horizon-only semantics.
  bool setTargetStep(uint32_t layer, uint32_t expert,
                     uint64_t targetStep) noexcept;

  // Marks still-live entries re-predicted for a later step. Retirement of the
  // current step then releases only entries the temporal predictor did not
  // renew, while renewed bytes remain available for both current adoption and
  // their later target. Returns how many entries were retargeted.
  uint32_t retarget(uint32_t layer, std::span<const uint32_t> ids,
                    uint64_t targetStep) noexcept;

  // Per-layer retirement epoch. Prediction captures it when encoded and
  // passes it back to start(); exact routing's retireLayer() invalidates any
  // late callback for that layer, replacing the arena race token that
  // slot-decoupled staging no longer uses.
  [[nodiscard]] uint64_t layerEpoch(uint32_t layer) noexcept;

  // Exact routing for a layer is known. Entries targeting that step (or
  // unscoped legacy entries) become retireable and their untaken speculative
  // tails are halted. Entries tagged for a later step survive. `exactStep`
  // zero is the legacy unscoped form and retires every entry of the layer.
  // Already-taken reads finish in the background; exact demand never waits.
  void retireLayer(uint32_t layer, uint64_t exactStep = 0) noexcept;

  // Reclaims retired entries whose taken writes have ended and which no
  // adoption claim pins. Exact staging calls this after publishing demand;
  // start() also prunes before filling free capacity.
  void pruneRetired() noexcept;

  // Pins the entry if present. Completion state is read from the underlying
  // batch non-blockingly when the caller asks, so a piece that finished since
  // the prediction was queued remains adoptable even after retirement.
  [[nodiscard]] std::shared_ptr<Claim> claim(uint32_t layer,
                                             uint32_t expert) noexcept;

  // Queues independent memcpys on the pool's copy workers. Spans must remain
  // valid until the ticket is waited for; the exact-staging caller owns both
  // the pinned source claims and the arena destination slots.
  [[nodiscard]] std::shared_ptr<CopyTicket> enqueueCopies(
      const std::vector<CopyJob> &jobs);

private:
  using EntryPtr = std::shared_ptr<Entry>;

  [[nodiscard]] static uint64_t key(uint32_t layer, uint32_t expert) noexcept {
    return (uint64_t{layer} << 32) | expert;
  }
  [[nodiscard]] static uint64_t pieceKey(uint32_t region, uint32_t piece) noexcept {
    return (uint64_t{region} << 32) | piece;
  }
  void pruneLocked() noexcept;
  [[nodiscard]] static bool writesEnded(const Entry &entry) noexcept;
  void copyMain() noexcept;

  const std::array<uint64_t, kPackedExpertRegions> regionBytes_;
  std::array<uint64_t, kPackedExpertRegions> regionOffsets_{};
  std::array<uint32_t, kPackedExpertRegions> regionOrder_{};
  uint64_t slotStride_ = 0;
  uint32_t capacity_ = 0;
  Options options_;
  std::unique_ptr<uint8_t[]> storage_;

  std::mutex mutex_;
  std::unordered_map<uint64_t, EntryPtr> entries_;
  std::unordered_map<uint32_t, uint64_t> layerEpochs_;
  // Highest exact decode-step number retired for each layer. Zero means no
  // step-targeted retirement yet; legacy unscoped retirements do not raise it.
  std::unordered_map<uint32_t, uint64_t> layerSteps_;
  std::vector<uint32_t> freeSlots_;

  std::mutex copyMutex_;
  std::condition_variable copyWake_;
  std::deque<std::function<void()>> copyJobs_;
  bool copyStopping_ = false;
  std::vector<std::thread> copyWorkers_;
};

} // namespace richengine::model
