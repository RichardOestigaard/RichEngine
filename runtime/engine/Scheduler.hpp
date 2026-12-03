#pragma once

#include "engine/Types.hpp"
#include "model/Model.hpp"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace richengine::engine {

enum class Phase : uint8_t {
  Queued,
  WaitingResources,
  WaitingPrefix,
  Prefill,
  Decode,
  WaitingMask,
  Completed,
  Cancelled,
  Failed,
};

struct RequestSpec final {
  uint64_t id = 0;
  RequestPriority priority = RequestPriority::Normal;
  // Tokens to prefill: the prompt, and after resumeFromResources the
  // replayed history.
  uint32_t prefillTokens = 0;
  double deadlineMilliseconds = 0.0;
  // A TokenMask lane never packs into a decode command with lanes of another
  // mode: one would put the whole batch on the constrained split ticket and
  // its host mask round trip, so free lanes batch separately.
  ConstraintMode constraint = ConstraintMode::None;
};

struct PrefillAdmission final {
  uint64_t requestId = 0;
  uint32_t cachedTokens = 0;
};

struct SchedulerSnapshot final {
  uint32_t queued = 0;
  uint32_t waitingResources = 0;
  uint32_t waitingPrefix = 0;
  uint32_t prefilling = 0;
  uint32_t decoding = 0;
  uint32_t waitingMask = 0;
  uint32_t terminal = 0;
  uint64_t prefillBatches = 0;
  uint64_t prefillRows = 0;
  uint64_t decodeBatches = 0;
  std::array<uint64_t, model::ExecutionLimits::maximumBatchWidth>
      prefillBatchesByWidth{};
  std::array<uint64_t, model::ExecutionLimits::maximumBatchWidth>
      decodeBatchesByWidth{};
};

[[nodiscard]] constexpr uint32_t
normalizedSchedulerWidth(uint32_t width) noexcept {
  constexpr uint32_t physical = model::ExecutionLimits::maximumBatchWidth;
  return width && width < physical ? width : physical;
}

// One single-owner policy for the specialized backend. Prefill packs the
// shortest remaining sequences first into an actual-row budget, with a bound
// on how often later arrivals may overtake a lane; decode dispatches every
// ready lane immediately up to the compiled physical width.
class Scheduler final {
public:
  // Decode time owed for each unit of time a prefill runs while requests of
  // equal or higher priority decode; zero alternates one command of each kind.
  explicit Scheduler(
      double decodeShare,
      uint32_t widthLimit = model::ExecutionLimits::maximumBatchWidth) noexcept
      : decodeShare_(decodeShare),
        maximumOvertakes_(normalizedSchedulerWidth(widthLimit) - 1) {}

  // Whether a TokenMask request's decode masks come from the host
  // (model::Model::decodeUsesHostMask). Unset, every TokenMask lane counts
  // as host-masked — the pre-probe packing behavior. Only consulted under
  // RICHENGINE_MIXED_DECODE_PACK.
  std::function<bool(uint64_t)> hostMaskProbe;

  void submit(RequestSpec request);
  void observePrefill(uint32_t rows, double wallMilliseconds);
  void deferAdmission(uint64_t requestId);
  void waitForResources(uint64_t requestId);
  void waitForPrefix(uint64_t requestId);
  void resourcesReady(uint64_t requestId, uint32_t alreadyProcessed);
  void suspendForResources(uint64_t requestId);
  void resumeFromResources(uint64_t requestId, uint32_t alreadyProcessed,
                           uint32_t replayTokens);
  void maskReady(uint64_t requestId);
  void cancel(uint64_t requestId);
  void fail(uint64_t requestId);
  void remove(uint64_t requestId);

  // A sparse-state materialization point can stop one sequence without
  // padding or shortening any peer in the same packed command. The boundary
  // must lie past the request's progress; complete() consumes a boundary its
  // command reached.
  void setPrefillBoundary(uint64_t requestId,
                          std::optional<uint32_t> absoluteTokens);

  [[nodiscard]] bool expireDeadlines(double nowMilliseconds);
  [[nodiscard]] std::vector<uint64_t> admissionOrder() const;
  // Preview the dispatch row budget before allocating new lanes.
  [[nodiscard]] std::vector<uint64_t>
  prefillAdmissionOrder(std::span<const PrefillAdmission> candidates,
                        uint32_t widthLimit =
                            model::ExecutionLimits::maximumBatchWidth) const;
  // The highest priority among requests that prefill or decode. A waiting
  // request of a lower priority cannot be in prefillAdmissionOrder's result
  // while it lasts: the plan takes one tier, the highest among resident
  // prefill lanes and candidates, and is dropped when a higher tier decodes.
  [[nodiscard]] std::optional<RequestPriority> highestRunnablePriority() const noexcept;
  // The next command, planned without the excluded lanes: those that wait
  // for memory on its way back and cannot run before it lands. None while
  // the next prefill unit waits for a decoder among them whose gap the
  // unit would hold a second unit of (waitsForDecoders).
  [[nodiscard]] std::optional<BatchPlan> next(std::span<const uint64_t> excluded,
                                              double now = 0.0);
  // The command behind a committed one (the submit-ahead ring): plans
  // against promptPlanned, so a continuation chunk starts where the
  // in-flight one ends.
  [[nodiscard]] std::optional<BatchPlan> nextAhead(std::span<const uint64_t> excluded,
                                                   double now = 0.0);
  // When the next prefill unit's wait for decoders whose memory lands ends
  // (waitsForDecoders); none where no unit waits.
  [[nodiscard]] std::optional<double> waitsUntil() const noexcept;
  // The excluded lanes are those the plan was made without: blocked, not
  // passed over, so they lose nothing to it.
  void commit(const BatchPlan &plan, std::span<const uint64_t> excluded);
  // A prefill unit, ended at `now`, bounds the next unit's wait for
  // decoders whose memory lands (waitsForDecoders).
  void complete(const BatchPlan &plan, std::span<const StepResult> results,
                double wallMilliseconds, bool representativePrefillTiming,
                double now = 0.0);

  [[nodiscard]] Phase phase(uint64_t requestId) const;
  // Suspended by suspendForResources and not resumed since; a terminal
  // phase keeps it until remove(), so the engine can end the request's
  // continuation.
  [[nodiscard]] bool suspended(uint64_t requestId) const;
  // The request's place in submission order.
  [[nodiscard]] uint64_t submissionOrder(uint64_t requestId) const;
  [[nodiscard]] uint32_t promptProcessed(uint64_t requestId) const;
  [[nodiscard]] SchedulerSnapshot snapshot() const noexcept;

private:
  struct Request final {
    RequestSpec spec;
    Phase phase = Phase::Queued;
    // Rows the completed commands reached. promptPlanned additionally counts
    // the rows of commands committed and not yet completed (the submit-ahead
    // ring); planning reads it so a follow-on chunk starts where the
    // in-flight one ends.
    uint32_t promptProcessed = 0;
    uint32_t promptPlanned = 0;
    std::optional<uint32_t> prefillBoundary;
    // Set by suspendForResources: the request comes back through
    // resumeFromResources, never through resourcesReady.
    bool suspended = false;
    DecodeStage decodeStage = DecodeStage::Regular;
    uint64_t order = 0;
    uint64_t lastDecodeDispatch = 0;
    // Consecutive prefill commands that served a later arrival while this
    // lane received no rows. Reset whenever the lane is served.
    uint32_t overtaken = 0;
  };

  struct PrefillRequestView final {
    const Request *request = nullptr;
    uint32_t promptProcessed = 0;
  };

  // A committed, not yet completed batch: the submit-ahead ring holds at
  // most two — a running command and the chunk planned behind it.
  struct Active final {
    BatchPlan plan;
    std::vector<uint64_t> excluded;
  };

  [[nodiscard]] Request &get(uint64_t requestId);
  [[nodiscard]] const Request &get(uint64_t requestId) const;
  [[nodiscard]] static bool terminal(Phase phase) noexcept;
  [[nodiscard]] static bool byPriorityThenOrder(const Request *a,
                                                const Request *b) noexcept;
  [[nodiscard]] std::optional<BatchPlan>
  nextPrefill(std::span<const uint64_t> excluded) const;
  [[nodiscard]] std::optional<BatchPlan>
  nextDecode(std::span<const uint64_t> excluded) const;
  [[nodiscard]] std::optional<BatchPlan>
  planPrefill(std::vector<PrefillRequestView> ready,
              uint32_t widthLimit =
                  model::ExecutionLimits::maximumBatchWidth) const;
  // Whether `prefill`, which runs as no decode can, holds for a decoder
  // among the excluded whose memory lands: one of its priority or a higher
  // that has not decoded since the last prefill unit began, owed decode
  // time the wait stands in for.
  [[nodiscard]] bool waitsForDecoders(const BatchPlan &prefill,
                                      std::span<const uint64_t> excluded,
                                      double now);
  // The rows the lane can take in one command: up to its prompt's end or its
  // next state boundary.
  [[nodiscard]] static uint32_t dispatchRemaining(const PrefillRequestView &view) noexcept;
  [[nodiscard]] uint32_t
  prefillBudget(const PrefillRequestView &leader,
                std::span<const PrefillRequestView> ready) const;
  // Debt is owed only to requests that decode or wait for a mask: once the
  // last one leaves, a later decoder starts without it.
  void dropStaleDecodeDebt() noexcept;

  std::unordered_map<uint64_t, Request> requests_;
  std::deque<Active> active_;
  uint64_t order_ = 0;
  uint64_t decodeDispatchOrder_ = 0;
  double prefillMillisecondsPerToken_ = 0.0;
  double decodeShare_;
  uint32_t maximumOvertakes_ = 0;
  // Decode time that prefill still owes the lanes that decoded beside it
  // (not those waiting for a mask): equal-priority decode runs until its
  // commands' wall time, and the time a prefill unit waited for decoders
  // whose memory lands (waitsForDecoders), have worked it off.
  double decodeDebtMilliseconds_ = 0.0;
  // When the next prefill unit's wait for decoders whose memory lands ends
  // at the latest: the end of the last prefill unit and the time it took,
  // capped (complete). A time, set as that unit ends, so the wait ends by
  // itself, and once for a unit.
  double waitEndMilliseconds_ = 0.0;
  // When the wait in force began, negative while none is: what it took of
  // the debt comes off as the wait ends.
  double waitBeginMilliseconds_ = -1.0;
  // The decode dispatch order when the last prefill unit committed: a lane
  // whose last decode dispatch is no later has not decoded since.
  uint64_t prefillDispatchOrder_ = 0;
  std::optional<WorkKind> lastCommittedKind_;
  SchedulerSnapshot counters_;
};

} // namespace richengine::engine
