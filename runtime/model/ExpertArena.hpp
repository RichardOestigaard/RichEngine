#pragma once

// One MoE block's streamed routed experts on the device: a bounded arena of
// expert slots laid out in chunks (model::ExpertChunkLayout), a slot table
// (expert -> slot) and a chunk address table (chunk -> region GPU addresses)
// the expert kernels read, and the slot management (model::ExpertSlotRecycler)
// that decides which expert a missing one evicts. model::PackedExpertStore
// supplies the bytes; stage() reads them straight into the slots, so the
// arena needs no GPU command of its own — its buffers are Shared, which the
// CPU writes and the GPU reads.
//
// The production port of the staged qwen4 reference's device side
// (runtime/qwen4/model/ExpertStore.cpp + ops::ExpertChunks). The packed
// Q8_0 slabs copy verbatim: an expert's file slice is the byte range the
// kernels read at local slot * rows of its chunk's region, so no repacking
// kernel is needed (the staged reference's moe_expert_load exists because
// its GGUF sources needed repacking).
//
// Bound today: Qwen4Exp's prefill MoE blocks bind slotTable() and
// chunkAddresses() through ops::MoE's route-first split
// (MoE::addRouting/addGgufGather/addGgufPasses/addCombine), staging the
// routed union between flushed submissions. Verify and decode still run
// the resident ops::MoE::add — their submissions drop a graph's event
// steps, so they have no host sync point for the union yet.

#include "model/ExpertChunkLayout.hpp"
#include "model/ExpertSlotRecycler.hpp"
#include "model/PackedExpertStore.hpp"
#include "metal/MetalBackend.hpp"

#include <atomic>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace richengine::model {

class PackedExpertStore;
class ExpertStagingPool;

struct ExpertArenaStageTiming final {
  uint64_t mutexWaitNanoseconds = 0;
  uint64_t mutexHoldNanoseconds = 0;
  uint64_t claimNanoseconds = 0;
  uint64_t storeNanoseconds = 0;
  uint64_t copyNanoseconds = 0;
  uint64_t publishNanoseconds = 0;
  uint32_t requestedExperts = 0;
  uint32_t residentHits = 0;
  uint32_t missingExperts = 0;
  uint32_t storeHitExperts = 0;
  uint32_t storeReadExperts = 0;
  // Exact demand reconciled against device-slot readahead: adopted counts a
  // predicted expert exact routing asked for; published counts one whose
  // direct bytes completed successfully and became the demand slot.
  uint32_t readaheadAdoptedExperts = 0;
  uint32_t readaheadPublishedExperts = 0;
  // Exact-demand hits whose first resident bytes came from readahead. This
  // is the consumption counter: unlike published, wrong speculative writes
  // that are later evicted without use do not count.
  uint32_t readaheadDemandHits = 0;
  // Unconsumed speculative residents reclaimed because this exact batch
  // otherwise needed an ARC victim. These are victims, but never demand-proven
  // victims; they are the first replacement class under the round-8 policy.
  uint32_t speculativeVictimReclaims = 0;
  // Shared-staging adoption. Pieces already complete are adopted without
  // waiting; pieces already in flight when speculation halted are joined one
  // at a time, while untaken and failed pieces stay foreground demand.
  uint32_t stagingAdoptedExperts = 0;
  uint32_t stagingPresentExperts = 0;
  uint32_t stagingAdoptedPieces = 0;
  uint64_t stagingAdoptedBytes = 0;
  uint32_t stagingJoinedPieces = 0;
  uint64_t stagingJoinedBytes = 0;
  uint64_t stagingWaitNanoseconds = 0;
  // Demand-proven residents evicted only to restore the speculative reserve
  // after correct speculation migrated into demand residency. This replaces
  // the victim exact demand would have needed without the readahead hit; it
  // must not be an additional wrong-preference cost.
  uint64_t copyBytes = 0;
  // Measurement-only mincore coverage of this stage's destination slots,
  // sampled after claims and before any write. Page-rounded coverage can
  // slightly exceed the logical slots at unaligned span ends.
  uint64_t stageDestinationScannedBytes = 0;
  uint64_t stageDestinationIncoreBytes = 0;
  uint32_t stageDestinationSlots = 0;
  uint32_t stageDestinationErrors = 0;
};

// One device-readahead placement attempt's victim behavior. Demand-resident
// evictions must remain zero: speculation may use truly free slots or slots
// already owned by unconsumed speculation, never an exact-demand resident.
struct ExpertArenaReadaheadPlacement final {
  uint32_t startedExperts = 0;
  uint32_t freeSlotClaims = 0;
  uint32_t speculativeSlotReuses = 0;
  uint32_t noSlotTruncations = 0;
  uint32_t demandResidentEvictions = 0;
};

struct ExpertArenaOptions final {
  // The device budget of every chunk's buffers together. With `slots` 0 the
  // arena holds as many slots as fit, at most `experts`.
  uint64_t bytes = 0;
  // The backend's largest buffer (capabilities.maxBufferLengthBytes).
  uint64_t largestBuffer = 0;
  // The block's routed experts (512 for Qwen3.8-Flash-Next).
  uint32_t experts = 0;
  // The slots the arena holds; 0 derives them from `bytes`.
  uint32_t slots = 0;
  // The floor's slots; 0 takes kExpertFloorShare of them.
  uint32_t floor = 0;
  // An elastic chunk's bytes; 0 takes kExpertElasticChunkBytes.
  uint64_t elasticChunkBytes = 0;
  // High slots reserved exclusively for device readahead. Zero keeps the
  // historical unified-cache behavior. When nonzero exact demand is limited
  // to the low slots, so wrong speculation can never evict demand-proven
  // residency there; consumed hits inside the small reserve may be recycled
  // after every unconsumed speculative resident.
  uint32_t speculativeSlots = 0;
  // Host-pressure waterfill. `bytes` remains the maximum capacity, while exact
  // demand starts with waterfillInitialBytes and the active slot ceiling grows
  // only when demand misses and host availability clears the watermarks. Lazy
  // chunk materialization makes the inactive ceiling cheap; exact demand that
  // cannot fit otherwise always receives the slots it needs.
  bool waterfill = false;
  bool waterfillProactive = false;
  uint64_t waterfillInitialBytes = 0;
  uint32_t waterfillMinimumSlots = 192;
  uint64_t waterfillFreezeAvailableBytes = uint64_t{8} << 30;
  uint64_t waterfillFullAvailableBytes = uint64_t{14} << 30;
  // Hot host availability for growth decisions: no future compression credit
  // and no compressor-occupied bytes. The freeze/full watermarks are denominated
  // in that conservative figure.
  std::function<std::optional<uint64_t>()> hostAvailableMemory;
};

struct ExpertArenaWaterfillStats final {
  uint32_t activeSlots = 0;
  uint32_t capacitySlots = 0;
  uint32_t minimumSlots = 0;
  uint64_t growthEvents = 0;
  uint64_t grownSlots = 0;
  uint64_t mandatoryGrownSlots = 0;
  uint64_t frozenSamples = 0;
  uint64_t hostAvailableBytes = 0;
  uint64_t releaseEvents = 0;
  uint64_t releasedChunks = 0;
  uint64_t releasedBytes = 0;
  uint64_t compactionMovedExperts = 0;
  uint64_t compactionEvictedExperts = 0;
  uint64_t releaseDeferred = 0;
};

struct ExpertArenaContentionStats final {
  uint64_t slotLookupCalls = 0;
  uint64_t slotLookupWaitNanoseconds = 0;
  uint64_t slotLookupMaxNanoseconds = 0;
};

// Measurement-only physical residency of the materialized chunk backing.
// materializedBytes is logical chunk payload; scannedBytes is its page-aligned
// mincore coverage. incoreBytes is the resident part of that coverage.
struct ExpertArenaPhysicalStats final {
  uint64_t materializedBytes = 0;
  uint64_t scannedBytes = 0;
  uint64_t incoreBytes = 0;
  uint32_t materializedChunks = 0;
  uint32_t failedChunks = 0;
  uint64_t samples = 0;
  uint64_t commandInFlightSkips = 0;
  uint64_t mutexBusySkips = 0;
  bool commandInFlight = false;
  bool mutexBusy = false;

  [[nodiscard]] double incoreRatio() const noexcept {
    return scannedBytes ? double(incoreBytes) / double(scannedBytes) : 0.0;
  }
};

class ExpertArena final {
public:
  // `planes` is the per-slot bytes of each projection's plane0, plane1 and
  // meta ([projection][plane], the PackedExpertTable's region order); it
  // must equal the table's per-expert slice bytes. Throws
  // std::invalid_argument when the geometry disagrees or no slot fits.
  ExpertArena(metal::MetalBackend &backend, const ExpertSlotPlanes &planes,
              const PackedExpertTable &table, const ExpertArenaOptions &options);
  ~ExpertArena();
  ExpertArena(const ExpertArena &) = delete;
  ExpertArena &operator=(const ExpertArena &) = delete;

  [[nodiscard]] const ExpertChunkLayout &layout() const noexcept { return layout_; }
  void setMaterializedAccounting(
      std::shared_ptr<std::atomic<uint64_t>> accounting) {
    materializedAccounting_ = std::move(accounting);
  }
  [[nodiscard]] const ExpertSlotPlanes &planes() const noexcept { return planes_; }
  // Expert-major memory: every slot is one contiguous span of spanBytes()
  // holding the nine region slices in file order, planeOffset(r) bytes in.
  [[nodiscard]] uint64_t spanBytes() const noexcept { return spanBytes_; }
  [[nodiscard]] uint64_t planeOffset(uint32_t region) const noexcept {
    return planeOffsets_[region];
  }
  [[nodiscard]] uint32_t experts() const noexcept { return table_.experts; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept { return allocatedBytes_; }
  // Slots exact demand may claim. This is below layout().slots when the high
  // speculative reserve is enabled.
  [[nodiscard]] uint32_t demandSlots() const noexcept { return speculativeFirstSlot_; }
  [[nodiscard]] uint32_t speculativeSlots() const noexcept {
    return layout_.slots - speculativeFirstSlot_;
  }
  // The exact-demand slots currently admitted by waterfill. Without the
  // option this equals demandSlots(); callers sizing exact batches must use
  // this rather than capacity so pressure does not force mandatory growth.
  [[nodiscard]] uint32_t activeDemandSlots() const;
  // Dynamic exact-demand waterfill state. Without the option activeSlots
  // equals capacitySlots and the counters stay zero.
  [[nodiscard]] ExpertArenaWaterfillStats waterfillStats() const;
  // Pressure-driven waterfill release. These entry points are for the
  // engine's command-free memory-control pass: they compact exact-demand
  // residents below the highest grown chunk, retire speculative ownership
  // there, release that chunk's Metal backing, and leave the lazy-restore
  // path to rematerialize it if later demand grows again. Both return the
  // released backing bytes. They are noops unless waterfill is enabled.
  uint64_t releaseAboveFloor();
  uint64_t releaseToFloor();
  // Measurement-only mutex contention counters, enabled by
  // RICHENGINE_EXPERT_CONTENTION=1. Zeroed otherwise.
  [[nodiscard]] ExpertArenaContentionStats contentionStats() const noexcept;
  // Measurement-only physical residency. physicalStats scans only at a
  // command-free, uncontended point and updates the cached aggregate;
  // cachedPhysicalStats never scans or blocks.
  [[nodiscard]] ExpertArenaPhysicalStats physicalStats() const noexcept;
  [[nodiscard]] ExpertArenaPhysicalStats cachedPhysicalStats() const noexcept;

  // The device slot of `expert`, or UINT32_MAX while it holds none.
  [[nodiscard]] uint32_t slotOf(uint32_t expert) const;
  // Pins every already-resident id against replacement by exact load `load`
  // without making missing ids resident. The asynchronous decode encoder uses
  // this before splitting one exact union across batches; device-side hit
  // passes may then read the grouping-time snapshot while misses stage.
  void protectDemand(std::span<const uint32_t> ids, uint64_t load);

  // Experimental prediction-informed replacement. `scores` is a dense
  // per-expert next-step need vector for this arena's layer, indexed by the
  // expert id the recycler uses as its key. A null vector or scan below two
  // leaves strict ARC replacement intact. The arena retains the immutable
  // vector; publication is serialized with staging through the same mutex.
  void setBeladyVictimScores(
      std::shared_ptr<const std::vector<float>> scores, uint32_t scan);

  // The slot table the expert kernels read: experts entries of uint32, the
  // global slot of each resident expert, UINT32_MAX for the rest.
  [[nodiscard]] const metal::MetalBuffer &slotTable() const noexcept { return slotTable_; }
  // Always-coherent residency image used by device-side streamed grouping.
  // Unlike slotTable(), whose multi-round ownership is workload-specific,
  // this table tracks slotOfExpert_ on every publication and eviction.
  [[nodiscard]] const metal::MetalBuffer &residencyTable() const noexcept {
    return residencyTable_;
  }
  // The split-stage tables, one hit/miss pair per asynchronous batch.
  // hitSlotTable publishes the already resident experts before missing
  // slices read; missSlotTable publishes only the newly arrived experts
  // afterward. A hits pass followed by a misses pass therefore covers each
  // routed tile exactly once. Separate batch tables keep a later batch's
  // publication (especially an empty overprovisioned batch) from rewriting
  // the table an earlier batch's passes still read.
  static constexpr uint32_t kMaxSplitTableBatches = 4;
  [[nodiscard]] const metal::MetalBuffer &hitSlotTable(
      uint32_t batch = 0) const noexcept {
    return hitSlotTables_[batch];
  }
  [[nodiscard]] const metal::MetalBuffer &missSlotTable(
      uint32_t batch = 0) const noexcept {
    return missSlotTables_[batch];
  }
  // Rounds mode: the first chunk of a batch's missing experts, published
  // when the chunk's reads complete ahead of the remainder. Empty unless
  // the stage split the batch's reads.
  [[nodiscard]] const metal::MetalBuffer &missChunkSlotTable(
      uint32_t batch = 0) const noexcept {
    return missChunkSlotTables_[batch];
  }
  // The chunk address table: chunks * kExpertChunkAddresses uint64 GPU
  // addresses — chunk c's entries from c * kExpertChunkAddresses are the
  // gate's, up's and down's plane0, plane1 and meta regions, a format
  // without plane1 holding its meta region's address in plane1's entry.
  [[nodiscard]] const metal::MetalBuffer &chunkAddresses() const noexcept { return chunkAddresses_; }
  // Chunk `chunk`'s region of projection `z`, plane `p` (0..2, empty planes
  // have no buffer): the GPU-visible bytes its slots occupy.
  [[nodiscard]] const metal::MetalBuffer &region(uint32_t chunk, uint32_t z,
                                                 uint32_t p) const;

  // Makes every id of `ids` resident: hits touch their slots before misses
  // claim slots (so one load cannot evict itself), reads missing slices
  // straight into place and returns the global slot of each id in order.
  // Throws PackedExpertError when the arena cannot hold the step's distinct
  // experts or a read fails. Stages are serialized; call before the command
  // that routes them is submitted. No read may run concurrently with the
  // GPU passes that use earlier slots. `currentOnly` publishes exactly this
  // batch in slotTable(); multi-round callers need that contract so their
  // repeated tile grids neither recompute earlier rounds nor compute later
  // rounds early. The default retains the whole-residency table used by
  // cache-conditional routing.
  std::vector<uint32_t> stage(PackedExpertStore &store,
                              std::span<const uint32_t> ids, uint64_t load,
                              PackedExpertUse use,
                              ExpertArenaStageTiming *timing = nullptr,
                              bool currentOnly = false);

  // The decode pipeline's split stage. Claims are made up front; the hits
  // table is then published and `hitsPublished` is invoked, missing slices
  // read while that hits pass runs, and finally the misses table and the
  // complete resident table publish together. The same eviction ordering
  // rules as stage() apply: one stage of an arena at a time, and no read may
  // race a GPU pass that uses the slots being overwritten.
  std::vector<uint32_t> stageSplit(
      PackedExpertStore &store, std::span<const uint32_t> ids, uint64_t load,
      PackedExpertUse use, const std::function<void()> &hitsPublished,
      ExpertArenaStageTiming *timing = nullptr, bool currentOnly = false,
      uint32_t tableIndex = 0, ExpertStagingPool *stagingPool = nullptr,
      uint32_t stagingLayer = 0, bool stagingFinalBatch = true,
      uint64_t stagingStep = 0,
      const std::function<void()> &chunkPublished = nullptr,
      const std::function<void()> &earlyPublished = nullptr);

  // Device-slot readahead, after upstream ExpertStore's startAhead pattern
  // but without a repack staging copy: predicted experts read straight into
  // claimed slots. prepareReadahead() is called while the producing command
  // is encoded; the eventual GPU-completion callback passes the returned
  // token to startReadahead(). Exact demand invalidates unconsumed tokens and
  // adopts, finishes, or retires the reads under the arena mutex. A predicted
  // expert becomes visible in slotOfExpert_ only after every one of its whole
  // slices completed, so no partially written expert is ever published.
  [[nodiscard]] uint64_t prepareReadahead();
  bool startReadahead(std::shared_ptr<PackedExpertStore> store,
                      std::span<const uint32_t> ids, uint64_t token,
                      ExpertArenaReadaheadPlacement *placement = nullptr) noexcept;

private:
  struct ReadaheadJob;
  static bool readaheadAllEnded(const ReadaheadJob &job) noexcept;
  static bool readaheadWritesEnded(const ReadaheadJob &job) noexcept;
  static bool readaheadSucceeded(const ReadaheadJob &job) noexcept;
  void discardReadaheadLocked(ReadaheadJob &job);
  void publishReadaheadLocked(ReadaheadJob &job);
  void publishResidentLocked(uint32_t expert, uint32_t slot) noexcept;
  void clearResidentLocked(uint32_t expert) noexcept;
  // Claims through the exact-demand recycler. When enabled and dense scores
  // are installed, replacement scans a bounded cold victim window by those
  // scores; otherwise this is exactly recycler_->claim().
  [[nodiscard]] uint32_t claimDemandSlotLocked(uint32_t expert, uint64_t load,
                                               bool allowBelady);
  // Decayed exact-use evidence for victim scoring. One decode-step load
  // decays the prior trace once, then each distinct routed expert receives
  // one unit. This captures reuse beyond the one-step temporal horizon.
  void noteDemandUseLocked(std::span<const uint32_t> distinct,
                           uint64_t load);
  // Raises or lowers the exact-demand slot ceiling toward the host-memory
  // watermark. Lowering the ceiling still cannot release memory by itself:
  // command-free release compacts residents and detaches whole chunks.
  // `requiredSlots` is exact-demand capacity correctness requires regardless
  // of host pressure; `missingSlots` is the opportunistic growth signal.
  void updateWaterfillLocked(uint32_t requiredSlots, uint32_t missingSlots);
  // Waterfill release helpers. Every one runs with mutex_ held and never
  // touches a chunk whose slots still have owners or unresolved readahead.
  [[nodiscard]] bool chunkEmptyLocked(uint32_t chunk) const noexcept;
  uint64_t releaseEmptyChunkLocked(uint32_t chunk);
  uint64_t releaseEmptyChunksLocked(uint32_t maximumChunks);
  bool retireReadaheadAboveLocked(uint32_t firstSlot);
  void dropSpeculativeAboveLocked(uint32_t firstSlot);
  [[nodiscard]] bool demandReadaheadInFlightLocked() const noexcept;
  bool compactDemandLocked(uint32_t slots);
  uint64_t releaseAboveFloorLocked();
  static constexpr uint64_t kDemandProtectionTag = uint64_t{1} << 63;
  // Returns one completed speculative slot. In reserved mode the search is
  // limited to the high reserve and prefers never-consumed speculation; the
  // second pass may recycle a consumed hit inside that fixed reserve. In
  // legacy unified mode the slot is returned to the recycler and only
  // never-consumed speculation qualifies. Exact-demand residents outside the
  // reserve are never victims here.
  std::optional<uint32_t> reclaimSpeculativeSlotLocked(uint64_t load = 0);
  [[nodiscard]] bool reservedSpeculativeSlot(uint32_t slot) const noexcept {
    return slot >= speculativeFirstSlot_;
  }
  std::optional<uint32_t> claimReservedSpeculativeSlotLocked(uint64_t load);
  void releaseReservedSpeculativeSlotLocked(uint32_t slot);
  void touchReservedSpeculativeSlotLocked(uint32_t slot);
  // Copies an exact-consumed speculative hit into the demand recycler. The
  // copy is host memory only and is much cheaper than rereading the expert;
  // it frees the small reserve for further speculation while letting ARC
  // learn the demand-proven resident. Failure leaves the valid reserve hit
  // in place.
  std::optional<uint32_t> migrateSpeculativeHitLocked(uint32_t expert,
                                                       uint32_t slot,
                                                       uint64_t load);
  // Prunes finished speculation. Returns experts whose complete direct reads
  // were published into residency during this prune.
  uint32_t pruneReadaheadLocked();
  void reconcileReadaheadLocked(PackedExpertStore &store,
                                std::span<const uint32_t> ids, uint64_t load,
                                uint32_t *adoptedOut = nullptr,
                                uint32_t *publishedOut = nullptr);
  // Measurement-only target-slot mincore, with mutex_ already held. The
  // scan is page-granular and never touches residency or replacement state.
  void sampleStageDestinationResidencyLocked(
      std::span<const uint32_t> slots, ExpertArenaStageTiming &timing) const noexcept;
  PackedExpertTable table_;
  ExpertSlotPlanes planes_;
  ExpertChunkLayout layout_;
  ExpertArenaOptions options_;
  uint64_t allocatedBytes_ = 0;

  metal::MetalBackend *backend_ = nullptr;
  // Lazily materialized chunk bytes, shared with the model weights record so
  // the boot memory audit counts them in the target category as they appear
  // rather than as unclassified runtime growth.
  std::shared_ptr<std::atomic<uint64_t>> materializedAccounting_;
  std::vector<metal::MetalBuffer> regions_; // one expert-major buffer per chunk
  // Lazy chunk materialization: chunks are reserved without memory at boot
  // and restored on the first slot claim, so wired physical pages track the
  // working set rather than capacity. Empty while the mode is off.
  std::vector<uint8_t> chunkMaterialized_;
  void ensureChunkMaterializedLocked(uint32_t slot);
  std::array<uint64_t, kPackedExpertRegions> planeOffsets_{};
  uint64_t spanBytes_ = 0;
  metal::MetalBuffer slotTable_;
  metal::MetalBuffer residencyTable_;
  std::array<metal::MetalBuffer, kMaxSplitTableBatches> hitSlotTables_;
  std::array<metal::MetalBuffer, kMaxSplitTableBatches> missSlotTables_;
  std::array<metal::MetalBuffer, kMaxSplitTableBatches> missChunkSlotTables_;
  metal::MetalBuffer chunkAddresses_;

  std::optional<ExpertSlotRecycler> recycler_;
  // Monotonic exact-demand waterfill. The recycler may be smaller than the
  // low demand capacity while inactive high slots remain only reserved virtual
  // memory; resize() appends them to its free list without moving residents.
  uint32_t waterfillActiveSlots_ = 0;
  uint32_t waterfillMinimumSlots_ = 0;
  uint64_t waterfillGrowthEvents_ = 0;
  uint64_t waterfillGrownSlots_ = 0;
  uint64_t waterfillMandatoryGrownSlots_ = 0;
  uint64_t waterfillFrozenSamples_ = 0;
  uint64_t waterfillHostAvailableBytes_ = 0;
  uint64_t waterfillReleaseEvents_ = 0;
  uint64_t waterfillReleasedChunks_ = 0;
  uint64_t waterfillReleasedBytes_ = 0;
  uint64_t waterfillCompactionMovedExperts_ = 0;
  uint64_t waterfillCompactionEvictedExperts_ = 0;
  uint64_t waterfillReleaseDeferred_ = 0;
  std::vector<uint32_t> slotOfExpert_; // experts entries, UINT32_MAX empty
  std::vector<uint32_t> expertOfSlot_; // layout_.slots entries, UINT32_MAX free
  // One byte per expert: resident bytes first came from device readahead and
  // exact demand has not yet consumed them. Cleared on first exact hit or
  // eviction, so demand-use is counted at most once per speculative load.
  std::vector<uint8_t> readaheadResident_;
  // Per-slot exact-union protection tokens for the small speculative reserve.
  // Low demand slots already use the recycler's load pin; reserve slots live
  // outside it and need this separate exact-generation guard.
  std::vector<uint64_t> demandProtection_;
  std::vector<uint64_t> addresses_;    // chunks * kExpertChunkAddresses
  // In-flight direct-slot predictions. expertOfSlot_ owns their claimed
  // slots immediately, while slotOfExpert_ publishes them only after every
  // slice completed; exact demand pins unresolved slots for its load rather
  // than evicting memory still being written.
  std::unordered_map<uint32_t, std::shared_ptr<ReadaheadJob>> readahead_;
  uint64_t readaheadToken_ = 0;
  uint64_t readaheadLoad_ = uint64_t{1} << 62;
  uint32_t readaheadVictimCursor_ = 0;
  // The high static readahead reserve. speculativeFirstSlot_ equals
  // layout_.slots in legacy unified mode. The order vector is small and acts
  // as a recency list: allocation/reuse appends, exact consumption moves a
  // slot to the back, and victim selection scans from the front.
  uint32_t speculativeFirstSlot_ = 0;
  std::vector<uint32_t> speculativeFree_;
  std::vector<uint32_t> speculativeOrder_;
  // Same-layer next-step need scores for pseudo-Belady replacement. Null in
  // every default configuration; only qwen4exp's env-gated route callback
  // installs it. Guarded by mutex_ like the residency tables it influences.
  std::shared_ptr<const std::vector<float>> beladyVictimScores_;
  uint32_t beladyVictimScan_ = 0;
  // Decayed exact-demand use trace, indexed like the recycler keys. The
  // trace is victim evidence only; it never changes routing or expert bytes.
  std::vector<float> demandUseScores_;
  uint64_t demandUseLoad_ = 0;

  // Dense per-stage scratch. Expert ids are already small dense integers,
  // so generation-stamped arrays replace per-stage hash-table allocation;
  // the arena mutex serializes every use, and a new generation makes stale
  // entries unreachable after an exception.
  struct StageScratch final {
    static constexpr uint32_t kEmpty = UINT32_MAX;
    uint32_t generation = 0;
    std::vector<uint32_t> claimedStamp;
    std::vector<uint32_t> claimedSlot;
    std::vector<uint32_t> missingStamp;
    std::vector<uint32_t> missingIndex;
    std::vector<uint32_t> distinctStamp;
    std::vector<uint32_t> distinct;

    void begin(uint32_t experts) {
      if (claimedStamp.size() != experts || claimedSlot.size() != experts ||
          missingStamp.size() != experts || missingIndex.size() != experts ||
          distinctStamp.size() != experts) {
        claimedStamp.assign(experts, 0);
        claimedSlot.assign(experts, kEmpty);
        missingStamp.assign(experts, 0);
        missingIndex.assign(experts, 0);
        distinctStamp.assign(experts, 0);
        generation = 0;
      }
      if (++generation == 0) {
        std::fill(claimedStamp.begin(), claimedStamp.end(), 0);
        std::fill(missingStamp.begin(), missingStamp.end(), 0);
        std::fill(distinctStamp.begin(), distinctStamp.end(), 0);
        generation = 1;
      }
      distinct.clear();
    }

    bool markDistinct(uint32_t expert) {
      if (distinctStamp[expert] == generation) return false;
      distinctStamp[expert] = generation;
      distinct.push_back(expert);
      return true;
    }

    void claim(uint32_t expert, uint32_t slot) {
      claimedStamp[expert] = generation;
      claimedSlot[expert] = slot;
    }

    [[nodiscard]] uint32_t claimed(uint32_t expert) const {
      return claimedStamp[expert] == generation ? claimedSlot[expert] : kEmpty;
    }

    [[nodiscard]] bool hasMissingIndex(uint32_t expert) const {
      return missingStamp[expert] == generation;
    }

    [[nodiscard]] uint32_t missingAt(uint32_t expert) const {
      return missingIndex[expert];
    }

    void setMissingIndex(uint32_t expert, uint32_t index) {
      missingStamp[expert] = generation;
      missingIndex[expert] = index;
    }
  };
  StageScratch stageScratch_;
  mutable std::atomic<uint64_t> slotLookupCalls_{0};
  mutable std::atomic<uint64_t> slotLookupWaitNanoseconds_{0};
  mutable std::atomic<uint64_t> slotLookupMaxNanoseconds_{0};
  // Last completed physical-residency scan. Atomics keep reporting off the
  // arena mutex; their values are measurement snapshots, not synchronized
  // accounting state.
  mutable std::atomic<uint64_t> physicalMaterializedBytes_{0};
  mutable std::atomic<uint64_t> physicalScannedBytes_{0};
  mutable std::atomic<uint64_t> physicalIncoreBytes_{0};
  mutable std::atomic<uint64_t> physicalMaterializedChunks_{0};
  mutable std::atomic<uint64_t> physicalFailedChunks_{0};
  mutable std::atomic<uint64_t> physicalSamples_{0};
  mutable std::atomic<uint64_t> physicalCommandInFlightSkips_{0};
  mutable std::atomic<uint64_t> physicalMutexBusySkips_{0};
  mutable std::mutex mutex_;
};

} // namespace richengine::model
