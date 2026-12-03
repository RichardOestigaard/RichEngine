// Memory reclaim, preemption, and lane suspension under pressure.
#include "engine/Engine.hpp"
#include "AwakeClock.hpp"
#include "Env.hpp"
#include "TestConfig.hpp"
#include "Tuning.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <utility>

namespace richengine::engine {

bool Engine::preemptBelow(RequestPriority priority, double now) {
  // The lane that yields first has the lowest priority of all residents.
  Request *const victim = laneToYield();
  if (!victim || victim->request.priority <= priority)
    return false;
  suspendLane(*victim, kvCapacity(victim->request.id), metal::AllocationFailure::None,
              StateFailure::ConcurrencyLimit, now);
  // What the lane held is free: an earlier failure may fit now.
  allocationFailed_ = false;
  ++counters_.prioritySuspensions;
  signalResourceProgress();
  return true;
}

bool Engine::anotherResident(uint64_t requestId) const {
  return std::any_of(requests_.begin(), requests_.end(), [&](const auto &entry) {
    return entry.first != requestId && entry.second.lane;
  });
}

Engine::Verdict Engine::judge(const Denial &denial, uint64_t requestId) const {
  if (denial.pending)
    return Verdict::Wait;
  // Pages held by resident lanes come back when they finish, and memory the
  // host refuses when its pressure lifts; only a lane that cannot fit on its
  // own has hit the capacity.
  if (anotherResident(requestId) ||
      denial.allocationFailure == metal::AllocationFailure::HostPressure)
    return Verdict::Yield;
  return Verdict::Fail;
}

bool Engine::growthPaused() const {
  return config_.growthPaused && config_.growthPaused();
}

// The reclaim step for a lane's state the engine's limit refused. The pooled
// buffers a lane starts from stay for its activation to take: idle model
// memory beyond them goes first (a pooled buffer, else the idle vision
// arena, else one rebuildable cache entry), then one empty extent, or else
// one victim of the cache with the extent it empties.
// A host refusal comes to neither step but to the reuse path (allocate()):
// the pressure controller owns that shrink, and evicting for an allocator
// that refuses all the same would drain the cache before macOS can
// acknowledge any reclaimed bytes.
CacheReclaimResult Engine::reclaimForState(ReclaimClass upTo) {
  if (reclaimIdleState(true))
    return {true, 0};
  const CacheReclaimResult reclaimed =
      cache_.reclaimOne(CacheReclaimMode::ReleaseExtents, upTo);
  if (reclaimed.madeProgress)
    signalResourceProgress();
  return reclaimed;
}

// The reclaim step for KV pages the engine's limit refused. Allocated extents
// stay for the pages to reuse; idle state memory goes first, then the cache
// gives up what covers the shortfall in one step.
CacheReclaimResult Engine::reclaimForKv(uint32_t pages, ReclaimClass upTo) {
  if (reclaimIdleState(false))
    return {true, 0};
  const CacheReclaimResult reclaimed =
      cache_.reclaimForPages(pages, CacheReclaimMode::KeepExtents, upTo);
  if (reclaimed.madeProgress)
    signalResourceProgress();
  return reclaimed;
}

bool Engine::reclaimIdleState(bool keepLane) noexcept {
  if (!model_.reclaimIdleState(keepLane, model::IdleMemory::BuffersThenCaches))
    return false;
  signalResourceProgress();
  return true;
}

// While growth is paused a lane short of state buffers takes a cached
// state's, as a request short of pages takes idle cached pages below:
// evicting the state returns its cell and ring to the pool the lane draws
// from, and nothing is allocated. A state goes only when those in RAM cover
// what the pool lacks; otherwise the cache survives, and the request grows
// if it is in service and waits if it is not.
CacheReclaimResult Engine::reuseCachedStateWhilePaused(ReclaimClass upTo) {
  if (reclaimIdleState(true))
    return {true, 0};
  const uint32_t lacked = model_.statesToActivate();
  if (!lacked || cache_.evictableStates(upTo) < lacked)
    return {};
  const CacheReclaimResult reused = cache_.reclaimStateForLane(upTo);
  if (reused.madeProgress)
    signalResourceProgress();
  return reused;
}

// Host pressure pauses growth, and the pressure controller owns the shrink.
// Extents that stay allocated are outside that accounting: a request short
// of pages takes idle cached pages before it grows or waits. Cache is only
// evicted when the pages the request's class may take can actually cover
// the shortfall: never those a request holds, nor, for a start a resident
// lane holds back, the idle KV that states in use restore through
// (Cache::reusablePages). Otherwise it survives for later hits, and the
// request grows if it is in service and waits if it is not. Only KV goes: a
// state's buffers give no page while the host refuses growth, unless the
// state sits on the leaf that goes next (CacheReclaimMode::ReusePages). A
// reclaim that must wait for the transfer in flight makes the request wait
// with it, as it does without the pause. Idle model state goes first, but
// not the pooled buffers the next lane starts from: they would not let this
// request grow, and the paced pass keeps them for the next one.
CacheReclaimResult Engine::reuseCachedPagesWhilePaused(const TokenAdmission &admission,
                                                       ReclaimClass upTo) {
  if (reclaimIdleState(true))
    return {true, 0};
  if (cache_.reusablePages(upTo) < admission.additionalPages)
    return {};
  const CacheReclaimResult reused =
      cache_.reclaimForPages(admission.additionalPages, CacheReclaimMode::ReusePages, upTo);
  if (reused.madeProgress)
    signalResourceProgress();
  return reused;
}

void Engine::suspendLane(Request &active, uint64_t workEnd, metal::AllocationFailure failure,
                         StateFailure reason, double now) {
  if (!active.lane || scheduler_.suspended(active.request.id)) {
    throw std::logic_error("request cannot be suspended");
  }
  vacateLane(active, true);
  active.resumeKvTargetTokens = workEnd;
  active.replayTokens = static_cast<uint32_t>(active.exactTokens.size());
  scheduler_.suspendForResources(active.request.id);
  deferResourceRetry(active, now, {.allocationFailure = failure}, reason);
}

void Engine::suspendForGrowth(Request &active, uint64_t workEnd,
                              metal::AllocationFailure failure, double now) {
  suspendLane(active, workEnd, failure, StateFailure::MemoryPressure, now);
  // Without its lane it waits for the memory of every lane resident now,
  // also those admitted while it waited to grow.
  active.resourceWait.admittedBefore = admissions_;
  // Resident lanes drain before admission resumes. Growth the host refused
  // resumes when its pressure lifts; any other limit only once memory is
  // freed, so it counts as a failure the drain waits out.
  drainEndMilliseconds_ = now + resourceWaitTimeoutMilliseconds_;
  allocationFailed_ = failure != metal::AllocationFailure::HostPressure;
  ++counters_.resourceSuspensions;
}

MemoryReclaimResult Engine::reclaimMemory(const MemoryReclaimDirective &directive) {
  if (!pending_.empty())
    throw std::logic_error("memory reclaim requested while a command is in flight");
  if (cache_.pollTransfers())
    signalResourceProgress();

  const bool keep = !directive.critical;
  uint64_t released = 0;
  // A reclaim step may free memory that stays in the engine, pages of an
  // extent that stays or buffers that refill the lane's footprint, and a
  // waiting request may fit in it all the same.
  bool reclaimed = false;
  // Pages whose copies are being written count toward the target. A
  // critical directive has none: it takes everything it may.
  const auto targetUnmet = [&] {
    return directive.critical || released + cache_.pendingBytes() < directive.targetBytes;
  };
  // Evicted states park their buffers in the model's pool, which a pass
  // returns to the host at once, or uses to refill the buffers it keeps.
  const auto releaseIdle = [&] {
    while (const uint64_t idle = model_.reclaimIdleState(keep, model::IdleMemory::Buffers))
      released += idle;
  };
  releaseIdle();
  // Caches the model can rebuild go only toward a byte target or under
  // critical pressure: an untargeted pass keeps the embedding rows and the
  // vision encoder.
  const auto reclaimModelCaches = [&] {
    while (targetUnmet()) {
      const uint64_t cache =
          model_.reclaimIdleState(keep, model::IdleMemory::BuffersThenCaches);
      if (!cache)
        break;
      released += cache;
    }
  };
  reclaimModelCaches();
  if (directive.critical) {
    const CacheReclaimResult evicted = cache_.evictAll();
    reclaimed = evicted.madeProgress;
    released += evicted.reclaimedBytes;
    releaseIdle();
  } else {
    // Even a zero-byte directive releases completely empty KV extents.
    released += cache_.releaseEmptyExtents(keep);
    while (targetUnmet()) {
      const CacheReclaimResult step =
          cache_.reclaimOne(CacheReclaimMode::ReleaseExtents, ReclaimClass::InUse,
                            directive.keepResumePoint, keep);
      if (!step.madeProgress)
        break;
      reclaimed = true;
      released += step.reclaimedBytes;
      releaseIdle();
    }
  }
  // Image rows only an evicted state held are ordinary cache entries now.
  reclaimModelCaches();
  if (released || reclaimed)
    signalResourceProgress();
  if (!directive.critical && !directive.targetBytes)
    return {released, ReclaimOutcome::Untargeted};
  if (!targetUnmet())
    return {released, ReclaimOutcome::Met};
  return {released, cache_.transfersInFlight() ? ReclaimOutcome::Pending
                                               : ReclaimOutcome::Exhausted};
}

} // namespace richengine::engine
