// Lane ending, finalization, and terminal-request sweeping.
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

bool Engine::inFlight(uint64_t id) const {
  return std::any_of(
      pending_.begin(), pending_.end(), [id](const Pending &pending) {
        return std::any_of(pending.plan.items.begin(), pending.plan.items.end(),
                           [id](const BatchItem &item) {
                             return item.requestId == id;
                           });
      });
}

void Engine::settle(Request &active, LaneEnd end) {
  if (active.finalized)
    return;
  if (active.restore || inFlight(active.request.id)) {
    if (!active.pendingEnd)
      active.pendingEnd = std::move(end);
    if (!active.restore)
      for (Pending &pending : pending_)
        pending.ticket->abandonMask(active.request.id);
    else if (active.restore->ticket)
      active.restore->ticket->cancel();
    return;
  }
  if (end.outcome == LaneOutcome::Cancelled)
    finish(active, EngineFinishReason::Cancelled, {});
  else
    finishFailure(active, std::move(end));
}

Engine::LaneEnd Engine::deadlineEnd() {
  return {LaneOutcome::DeadlineExceeded, std::string(kDeadlineExceededMessage)};
}

Engine::LaneEnd Engine::capacityExhausted(std::string_view what,
                                          metal::AllocationFailure failure,
                                          std::string_view detail) {
  std::string message = "could not allocate " + std::string(what) + ": " +
                        metal::allocationFailureName(failure);
  if (!detail.empty())
    message += " (" + std::string(detail) + ")";
  // A lone lane judge failed: only other limits fit it.
  message += "; the request does not fit in the memory this server may use, even after "
             "every cached prefix was evicted: restart the server with a larger "
             "--max-memory or a smaller --max-context";
  return {LaneOutcome::CapacityExhausted, std::move(message)};
}

void Engine::finish(Request &active, EngineFinishReason reason,
                    std::span<const float> optionLogits) {
  if (reason == EngineFinishReason::Cancelled) {
    scheduler_.cancel(active.request.id);
  }
  active.finalized = true;
  const auto completionTokens =
      static_cast<uint32_t>(active.exactTokens.size() - active.promptTokens);
  events_.completed(active.request.id, reason, active.promptTokens,
                    completionTokens, active.draftedTokens,
                    active.acceptedDraftTokens, optionLogits);
  if (reason == EngineFinishReason::Cancelled) {
    ++counters_.cancelled;
  } else {
    ++counters_.completed;
  }
  // SuffixReplay: leave a resumable state at the generation's last full
  // page, so a follow-up turn sharing this conversation resumes there
  // instead of replaying every generated token through the recurrent
  // layers. snapshot() captures committed state at its own page-aligned
  // boundary, so the publication matches the block it names. Best effort:
  // a missing block or a pool without a free cell leaves nothing.
  if (active.lane && tuning().suffixReplay) {
    const uint32_t boundary = static_cast<uint32_t>(active.exactTokens.size()) /
                              KvCache::pageTokens * KvCache::pageTokens;
    if (boundary) {
      try {
        const uint64_t block = cache_.blockAt(active.request.id, boundary);
        // snapshot() requires the lane's committed length to be
        // page-aligned, so only an end on the boundary can publish here;
        // mid-reply boundaries are covered by the decode-time capture
        // (ModelBatchItem::stateCapture, published in apply()).
        if (block && boundary == active.exactTokens.size() &&
            !cache_.reuseCompositeState(block, false)) {
          std::shared_ptr<const CompositeState> state =
              model_.snapshot(active.request.id);
          if (state)
            cache_.publishCompositeState(block, std::move(state), false);
        }
      } catch (const std::exception &) {
      }
    }
  }
  release(active);
}

void Engine::finishFailure(Request &active, LaneEnd end) {
  scheduler_.fail(active.request.id);
  active.finalized = true;
  events_.failed(active.request.id, end.outcome, std::move(end.message));
  ++counters_.failed;
  release(active);
}

void Engine::vacateLane(Request &active, bool keepContinuation) {
  const uint64_t id = active.request.id;
  discardPendingStateBoundaries(active);
  scheduler_.setPrefillBoundary(id, std::nullopt);
  if (keepContinuation)
    model_.suspend(id);
  else
    model_.end(id);
  cache_.endRequest(id);
  active.lane.reset();
}

void Engine::release(Request &active) {
  active.resourceWait = {};
  active.maskRequestedMilliseconds.reset();
  if (active.lane || scheduler_.suspended(active.request.id)) {
    // A resident lane gives its memory back: what failed for want of it may
    // fit now, so the recovery drain ends and the next attempt finds out.
    if (active.lane)
      allocationFailed_ = false;
    vacateLane(active, false);
    signalResourceProgress();
  }
  // Every end comes here; this request's use of its replay point ends,
  // after endRequest, so that the point is stamped newer than its KV tail.
  active.replayPoint.reset();
}

void Engine::sweepTerminal() {
  for (auto iterator = requests_.begin(); iterator != requests_.end();) {
    const uint64_t id = iterator->first;
    Request &active = iterator->second;
    // Scheduler::expireDeadlines is the only source of a Failed phase on an
    // unfinalized request.
    if (scheduler_.phase(id) == Phase::Failed && !active.finalized)
      settle(active, deadlineEnd());
    if (!active.finalized) {
      ++iterator;
      continue;
    }
    scheduler_.remove(id);
    iterator = requests_.erase(iterator);
  }
}

Engine::Request &Engine::request(uint64_t id) {
  auto found = requests_.find(id);
  if (found == requests_.end())
    throw std::out_of_range("unknown request");
  return found->second;
}

} // namespace richengine::engine
