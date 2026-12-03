#pragma once

#include "engine/cache/KvPool.hpp"
#include "engine/cache/KvTier.hpp"
#include "engine/cache/StateCache.hpp"
#include "metal/MetalBackend.hpp"
#include "model/Model.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace richengine::engine {

struct CacheLookup final {
  uint32_t kvBoundary = 0;
  std::optional<CompositeStateLease> state;
  // The matched KV ends at a branch point past the state: another branch
  // goes on below the deepest matched block and holds a state there. Zero
  // at a chain end or inside a dead tail, where this request's own deeper
  // states shadow any junction.
  uint32_t junctionBoundary = 0;
  // A matched block deeper than the state once held a reusable state that
  // is gone from both tiers.
  bool lostState = false;

  [[nodiscard]] uint32_t resumeBoundary() const noexcept {
    return state ? state->boundary() : 0;
  }
};

struct CacheLookupSnapshot final {
  // KV blocks scheduling probes hashed: admission work between commands.
  uint64_t probeHashedBlocks = 0;
  uint64_t kvHitTokens = 0;
  // Lookups whose state came from disk.
  uint64_t stateDiskHits = 0;
  // Lookups that matched KV past their state at a branch point.
  uint64_t lazyJunctions = 0;
  // Lookups that matched KV where a reusable state used to be.
  uint64_t lostStateMisses = 0;
  // Tokens past the available state on those lookups: the recompute the
  // missing state imposed, before any later suspension replay.
  uint64_t lostStateTokens = 0;
};

// Lifetime victim accounting for cache reclamation. KV bytes count the
// resident page selected, even when its memory returns only once its write
// lands; write bytes count the demotion that preserving it caused.
struct CacheVictimSnapshot final {
  uint64_t ordinaryKvVictims = 0;
  uint64_t inUseKvVictims = 0;
  uint64_t kvVictimBytes = 0;
  uint64_t kvVictimWriteBytes = 0;
  // Disk copies dropped to admit another copy or dropped with a victim's
  // subtree. State and KV copies share the count; the bytes are KV pages
  // only, whose slot size is exact.
  uint64_t diskCopyVictims = 0;
  uint64_t kvDiskCopyVictimBytes = 0;
};

struct KvTierSnapshot final {
  // The disk quota shared by KV pages and states, its current use, and the
  // bytes its files occupy on disk.
  uint64_t capacityBytes = 0;
  uint64_t usedBytes = 0;
  uint64_t fileBytes = 0;
  uint64_t readBytes = 0;
  uint64_t writtenBytes = 0;
  // Slot punch-hole operations the volume refused.
  uint64_t unlinkFailures = 0;
  uint64_t demotions = 0;
  uint64_t demotionFailures = 0;
  // Demotions the tier had no room for; the leaf stayed and the requester
  // waited.
  uint64_t demotionsRefused = 0;
  uint64_t restores = 0;
  uint64_t restoreFailures = 0;
  // KV pages a persistent tier wrote while they stayed in RAM (persist).
  uint64_t copies = 0;
  uint64_t copyFailures = 0;
  // Pages whose demotion is in flight.
  uint32_t pendingPages = 0;
  uint32_t diskBlocks = 0;
  uint64_t diskBytes = 0;
};

// What a start took back from a persistent tier: the states and KV blocks
// the cache holds afterwards, and their bytes.
struct CacheAdoption final {
  uint32_t states = 0;
  uint32_t blocks = 0;
  uint64_t bytes = 0;
  // Records left behind, damaged, incomplete or of no state, and copies
  // given up for the quota.
  uint32_t dropped = 0;
};

struct CacheSnapshot final {
  KvPoolSnapshot pool;
  StateCacheSnapshot stateCache;
  KvTierSnapshot kvTier;
  CacheLookupSnapshot lookup;
  CacheVictimSnapshot victim;
  uint32_t activeRequests = 0;
  // The longest emptying of one extent by moving its pages, re-pointing the
  // cached blocks and requests on them included.
  double extentCompactMaxMilliseconds = 0.0;
  // A persistent tier, and what the start took back from it.
  bool persistent = false;
  CacheAdoption adoption;
};

enum class TokenAdmissionFailure : uint8_t {
  None,
  // The pool could not grow by an extent; allocationFailure says why.
  Denied,
  // A transfer in flight (a KV demotion, a KV restore or the one state write)
  // holds what the request needs; retry when it lands.
  Pending,
};

struct TokenAdmission final {
  TokenAdmissionFailure failure = TokenAdmissionFailure::None;
  uint32_t additionalPages = 0;
  uint32_t availablePages = 0;
  metal::AllocationFailure allocationFailure = metal::AllocationFailure::None;

  [[nodiscard]] bool granted() const noexcept {
    return failure == TokenAdmissionFailure::None;
  }
};

struct PageTableView final {
  std::span<const uint32_t> pages;
  // The sliding-window unit parallel to pages: one physical page per logical
  // block in the first packed-window layout. Empty for linear storage.
  std::span<const uint32_t> windowPages;
  // Keeps pages alive past the request's next mutation; null only when the
  // caller must not hold the view (never produced by pageTable()).
  std::shared_ptr<const std::vector<uint32_t>> owner;
  std::shared_ptr<const std::vector<uint32_t>> windowOwner;
  uint64_t revision = 0;
  uint32_t firstChanged = 0;
};

struct CacheReclaimResult final {
  bool madeProgress = false;
  // Bytes of the KV extents the step released.
  uint64_t reclaimedBytes = 0;
  // Nothing was reclaimed, but a transfer in flight (a KV demotion, a KV
  // restore or the one state write) holds what the next reclaim needs.
  // Retry when it lands rather than treating the cache as empty.
  bool pending = false;
  // The step evicted a state from RAM. That frees nothing by itself: the
  // state's buffers return to the model's pool, which reclaimIdleState gives
  // back to the host.
  bool evictedState = false;
};

// What a reclaim step does with memory. KeepExtents: extents stay
// allocated, and the pages a victim frees are reused. ReleaseExtents: free
// pages return as extents first, and an extent a victim empties is
// released. ReusePages, while the host refuses growth: extents stay, and
// only what gives pages goes, KV leaves, and a state only where it sits on
// the leaf that goes next; its buffers would give no page otherwise.
enum class CacheReclaimMode { KeepExtents, ReleaseExtents, ReusePages };

// The highest class a reclaim step may take (the class rule). Ordinary:
// checkpoints, ordinary states and KV, for growth that can wait or yield
// instead: a start a resident lane holds back, and the lane that would
// yield first (Engine::laneToYield) while another lane is resident. InUse:
// after all of those, the states unfinished requests use and the KV they
// restore through, for other running work (any other resident lane, or a
// start no resident lane precedes) and for pressure passes.
enum class ReclaimClass : uint8_t { Ordinary, InUse };

// Whether the caller can wait for KV memory a step leaves to come back.
// CanWait (growth and pressure passes): a KV leaf a state needs is written
// first, and its page returns when the copy lands. Immediate (a snapshot
// between commands): only leaves whose page frees now go, through their disk
// copy or erased; a leaf that needs a demotion is passed over. What happens
// to a state is the caller's StateCache::Unwritten.
enum class ReclaimTiming : uint8_t { CanWait, Immediate };

// What one step of room for a state's snapshot gave: a recycled state's
// buffers, which the snapshot takes as they are, or the bytes of a released
// extent, which the snapshot has to allocate and which may be fewer than a
// state needs.
struct StateRoom final {
  bool made = false;
  uint64_t extentBytes = 0;
  explicit operator bool() const noexcept { return made; }
};

// KV restores a request waits for before it can run.
enum class KvRestoreStatus : uint8_t { None, Pending, Failed };

// A slot an earlier process left in a persistent tier's file: its label
// (KvBlockLabel or StateLabel), and how to take it back, which only what
// the cache keeps is.
struct PersistedKv final {
  std::vector<std::byte> label;
  std::function<std::shared_ptr<KvDiskSlot>()> adopt;
};
struct PersistedState final {
  std::vector<std::byte> label;
  // The disk copy of a state at that many tokens.
  std::function<std::shared_ptr<const CompositeState>(uint32_t tokens)> adopt;
};

} // namespace richengine::engine
