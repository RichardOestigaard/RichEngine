#include "Env.hpp"
#include "engine/Engine.hpp"
#include "engine/Bootstrap.hpp"
#include "Json.hpp"
#include "engine/RuntimeResources.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "model/Runtime.hpp"
#include "model/WeightStore.hpp"
#include "PrefillWork.hpp"
#include "TranscriptPrompts.hpp"

#include <algorithm>
#include <iterator>
#include <map>
#include <array>
#include <charconv>
#include <chrono>
#include <thread>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef RICHENGINE_BUILD_ID
#error "backend_benchmark requires the production RICHENGINE_BUILD_ID"
#endif

using namespace richengine;
using namespace richengine::engine;
using richengine::benchmark::expectedDraftContextRows;

namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::time_point value) {
  return std::chrono::duration<double, std::milli>(value.time_since_epoch())
      .count();
}

// Benchmark-only width control. The engine's RICHENGINE_MAX_BATCH_WIDTH
// narrows admission; this knob narrows which compiled widths the benchmark
// exercises, so a width-8 binary can A/B runtime caps without running wider
// warmups or requests than the cap.
uint32_t benchmarkDecodeWidthLimit() {
  const uint32_t physical = model::ExecutionLimits::maximumBatchWidth;
  const char *text = std::getenv("RICHENGINE_BENCHMARK_MAX_WIDTH");
  if (!text || !*text)
    return physical;
  char *end = nullptr;
  const unsigned long parsed = std::strtoul(text, &end, 10);
  if (end == text || *end != '\0' || parsed == 0)
    return physical;
  return static_cast<uint32_t>(std::min<unsigned long>(parsed, physical));
}

struct Observation final {
  std::string cacheStatus;
  uint32_t matchedTokens = 0;
  std::vector<uint32_t> outputTokens;
  std::optional<Clock::time_point> firstToken;
  bool completed = false;
  EngineFinishReason finishReason = EngineFinishReason::Length;
  std::string failure;
};

struct BatchObservation final {
  WorkKind kind = WorkKind::Decode;
  uint32_t width = 0;
  uint32_t inputTokens = 0;
  uint32_t outputTokens = 0;
  uint32_t draftedTokens = 0;
  uint32_t acceptedDraftTokens = 0;
};

class Events final : public EngineEventSink {
public:
  void batchCompleted(WorkKind kind, uint32_t width, uint32_t inputTokens,
                      uint32_t outputTokens,
                      uint32_t draftedTokens, uint32_t acceptedDraftTokens,
                      double, double) override {
    lastBatch_ = {kind, width, inputTokens, outputTokens, draftedTokens,
                  acceptedDraftTokens};
    ++batchSequence_;
  }

  void started(uint64_t requestId, uint32_t matchedTokens,
               uint32_t) override {
    Observation &value = observations_[requestId];
    value.cacheStatus = matchedTokens ? "prefix_hit" : "miss";
    value.matchedTokens = matchedTokens;
  }

  void tokens(uint64_t requestId, std::span<const uint32_t> values) override {
    Observation &value = observations_[requestId];
    if (!value.firstToken)
      value.firstToken = Clock::now();
    value.outputTokens.insert(value.outputTokens.end(), values.begin(),
                              values.end());
  }

  void maskRequested(uint64_t, std::span<const uint32_t>) override {
    throw std::logic_error("unconstrained benchmark requested a token mask");
  }

  void completed(uint64_t requestId, EngineFinishReason reason, uint32_t,
                 uint32_t, uint32_t, uint32_t,
                 std::span<const float>) override {
    Observation &value = observations_[requestId];
    value.completed = true;
    value.finishReason = reason;
  }

  void failed(uint64_t requestId, LaneOutcome outcome,
              std::string message) override {
    observations_[requestId].failure =
        std::string(laneOutcomeWire(outcome).code) + ":" + message;
  }

  [[nodiscard]] const Observation &get(uint64_t requestId) const {
    auto found = observations_.find(requestId);
    if (found == observations_.end())
      throw std::logic_error("request produced no events");
    return found->second;
  }

  [[nodiscard]] uint64_t batchSequence() const noexcept {
    return batchSequence_;
  }

  [[nodiscard]] const BatchObservation &lastBatch() const noexcept {
    return lastBatch_;
  }

private:
  std::unordered_map<uint64_t, Observation> observations_;
  BatchObservation lastBatch_;
  uint64_t batchSequence_ = 0;
};

struct Measurement final {
  std::string scenario;
  uint32_t sample = 0;
  uint32_t promptTokens = 0;
  std::string cacheStatus;
  uint32_t matchedTokens = 0;
  double wallMilliseconds = 0.0;
  double ttftMilliseconds = 0.0;
  double prefillGpuMilliseconds = 0.0;
  double decodeGpuMilliseconds = 0.0;
  uint64_t targetPrefillRows = 0;
  uint64_t draftContextRows = 0;
  uint64_t draftContextRowsAvoided = 0;
  uint64_t draftStateRestoreSkipped = 0;
  uint64_t junctionMaterializations = 0;
  std::vector<uint32_t> outputTokens;
  std::optional<bool> coldOutputMatch;
};

struct DecodeThroughputMeasurement final {
  uint32_t width = 0;
  uint32_t sample = 0;
  uint32_t outputTokens = 0;
  uint64_t decodeOutputTokens = 0;
  uint64_t decodeBatches = 0;
  uint64_t fullWidthDecodeBatches = 0;
  uint64_t narrowDecodeBatches = 0;
  uint64_t fullWidthOutputTokens = 0;
  uint64_t draftedTokens = 0;
  uint64_t acceptedDraftTokens = 0;
  double requestWallMilliseconds = 0.0;
  double prefillWallMilliseconds = 0.0;
  double prefillGpuMilliseconds = 0.0;
  double decodeWallMilliseconds = 0.0;
  double decodeGpuMilliseconds = 0.0;
  double aggregateRequestWallTokensPerSecond = 0.0;
  double aggregateDecodeWallTokensPerSecond = 0.0;
  double aggregateGpuTokensPerSecond = 0.0;
  double outputTokensPerLaneBatch = 0.0;
  double draftAcceptanceRate = 0.0;
  std::vector<uint32_t> firstLaneOutputTokens;
};

uint64_t tokenSequenceHash(std::span<const uint32_t> tokens) noexcept {
  uint64_t hash = 1469598103934665603ULL;
  for (uint32_t token : tokens) {
    for (uint32_t shift = 0; shift != 32; shift += 8) {
      hash ^= static_cast<uint8_t>(token >> shift);
      hash *= 1099511628211ULL;
    }
  }
  return hash;
}

// JSONL is intentional: every flushed line is independently readable, so a
// crash during a long 128K run preserves all completed samples.
class ProgressJournal final {
public:
  ProgressJournal(const std::filesystem::path &path, uint32_t samples)
      : output_(path, std::ios::out | std::ios::trunc) {
    if (!output_)
      throw std::runtime_error("cannot open benchmark progress journal");
    output_ << std::setprecision(10)
            << "{\"event\":\"started\",\"build_id\":\""
            << RICHENGINE_BUILD_ID << "\",\"samples_requested\":" << samples
            << "}\n";
    flush();
  }

  void identity(std::string_view value) {
    output_ << "{\"event\":\"identity\",\"identity\":" << value << "}\n";
    flush();
  }

  void begin(std::string_view phase, std::string_view scenario, uint32_t sample,
             uint32_t promptTokens = 0, uint32_t width = 0,
             std::optional<uint64_t> inputTokenHash = std::nullopt) {
    output_ << "{\"event\":\"begin\",\"phase\":\"" << phase
            << "\",\"scenario\":\"" << scenario << "\",\"sample\":"
            << sample << ",\"prompt_tokens\":" << promptTokens
            << ",\"width\":" << width;
    if (inputTokenHash)
      output_ << ",\"input_token_hash\":\"" << *inputTokenHash << '"';
    output_ << "}\n";
    flush();
    std::cerr << "backend-benchmark: start phase=" << phase
              << " scenario=" << scenario << " sample=" << sample
              << " prompt_tokens=" << promptTokens << " width=" << width
              << '\n';
  }

  void complete(std::string_view kind, std::string_view scenario,
                uint32_t sample, uint32_t promptTokens, uint32_t width,
                double wallMilliseconds, double gpuMilliseconds,
                double ttftMilliseconds, std::string_view cacheStatus = {},
                uint32_t matchedTokens = 0, uint64_t targetRows = 0,
                uint64_t draftRows = 0,
                std::optional<uint64_t> decodeBatches = std::nullopt,
                std::optional<uint64_t> draftedTokens = std::nullopt,
                std::optional<uint64_t> acceptedDraftTokens = std::nullopt,
                std::optional<uint64_t> inputTokenHash = std::nullopt,
                std::span<const uint32_t> outputTokens = {},
                std::span<const uint32_t> prefillBatchRows = {}) {
    output_ << "{\"event\":\"complete\",\"kind\":\"" << kind
            << "\",\"scenario\":\"" << scenario << "\",\"sample\":"
            << sample << ",\"prompt_tokens\":" << promptTokens
            << ",\"width\":" << width << ",\"wall_ms\":"
            << wallMilliseconds << ",\"gpu_ms\":" << gpuMilliseconds
            << ",\"ttft_ms\":" << ttftMilliseconds
            << ",\"cache_status\":\"" << cacheStatus
            << "\",\"matched_tokens\":" << matchedTokens
            << ",\"target_prefill_rows\":" << targetRows
            << ",\"draft_context_rows\":" << draftRows;
    if (decodeBatches)
      output_ << ",\"decode_batches\":" << *decodeBatches;
    if (draftedTokens)
      output_ << ",\"drafted_tokens\":" << *draftedTokens;
    if (acceptedDraftTokens)
      output_ << ",\"accepted_draft_tokens\":" << *acceptedDraftTokens;
    if (inputTokenHash) {
      output_ << ",\"input_token_hash\":\"" << *inputTokenHash
              << "\",\"output_token_hash\":\"" << tokenSequenceHash(outputTokens)
              << "\",\"output_tokens\":[";
      for (size_t index = 0; index < outputTokens.size(); ++index) {
        if (index)
          output_ << ',';
        output_ << outputTokens[index];
      }
      output_ << "],\"prefill_batch_rows\":[";
      for (size_t index = 0; index < prefillBatchRows.size(); ++index) {
        if (index)
          output_ << ',';
        output_ << prefillBatchRows[index];
      }
      output_ << ']';
    }
    output_ << "}\n";
    flush();
    std::cerr << "backend-benchmark: done kind=" << kind
              << " scenario=" << scenario << " sample=" << sample
              << " wall_ms=" << wallMilliseconds
              << " gpu_ms=" << gpuMilliseconds
              << " ttft_ms=" << ttftMilliseconds << '\n';
  }

  void finish(size_t failureCount) {
    output_ << "{\"event\":\"finished\",\"result\":\""
            << (failureCount ? "fail" : "pass")
            << "\",\"performance_failure_count\":" << failureCount
            << "}\n";
    flush();
  }

  void fail() noexcept {
    try {
      output_ << "{\"event\":\"finished\",\"result\":\"fail\"}\n";
      flush();
    } catch (...) {
    }
  }

private:
  void flush() {
    output_.flush();
    if (!output_)
      throw std::runtime_error("cannot write benchmark progress journal");
  }

  std::ofstream output_;
};

class Driver final {
public:
  Driver(engine::Engine &engine, Events &events)
      : engine_(engine), events_(events) {
    // A failing scenario destroys Driver before Engine drains its outstanding
    // command. The completion callback must keep its own wake state alive.
    engine_.setCompletionNotifier([wake = wake_] {
      {
        std::lock_guard lock(wake->mutex);
        wake->notified = true;
      }
      wake->condition.notify_one();
    });
  }

  void untilIdle(
      const std::function<void(const BatchObservation &)> &observer =
          {}) {
    const auto deadline = Clock::now() + std::chrono::hours(2);
    uint64_t observedBatchSequence = events_.batchSequence();
    while (!drained()) {
      if (engine_.tick(milliseconds(Clock::now()))) {
        const uint64_t sequence = events_.batchSequence();
        if (sequence != observedBatchSequence) {
          // RICHENGINE_DISPATCH_PROFILE's synchronous submits let a tick
          // finish more than one batch; only the last is observable then.
          if (sequence != observedBatchSequence + 1 &&
              !envFlag("RICHENGINE_DISPATCH_PROFILE"))
            throw std::logic_error("benchmark skipped a completed batch");
          observedBatchSequence = sequence;
          if (observer)
            observer(events_.lastBatch());
        }
        continue;
      }
      if (Clock::now() >= deadline)
        throw std::runtime_error("backend benchmark timed out");
      auto wakeup = deadline;
      if (auto next = engine_.nextWakeupMilliseconds()) {
        wakeup = std::min(wakeup, Clock::time_point{
            std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double, std::milli>(*next))});
      }
      std::unique_lock lock(wake_->mutex);
      wake_->condition.wait_until(lock, wakeup, [this] {
        if (!wake_->notified)
          return false;
        wake_->notified = false;
        return true;
      });
    }
  }

private:
  struct WakeState final {
    std::mutex mutex;
    std::condition_variable condition;
    bool notified = false;
  };

  // Every submitted request has ended and no command is in flight.
  [[nodiscard]] bool drained() const {
    const engine::EngineSnapshot counts = engine_.snapshot();
    return counts.submitted ==
               counts.completed + counts.cancelled + counts.failed &&
           !engine_.commandInFlight();
  }

  engine::Engine &engine_;
  Events &events_;
  std::shared_ptr<WakeState> wake_ = std::make_shared<WakeState>();
};

std::vector<uint32_t> prompt(uint32_t length, uint64_t salt,
                             uint32_t vocabulary = 200100) {
  std::vector<uint32_t> result(length);
  uint64_t state = salt ^ 0x9e3779b97f4a7c15ULL;
  for (uint32_t &token : result) {
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    token = 100 + static_cast<uint32_t>((state >> 17) % (vocabulary - 100));
  }
  return result;
}

// What each lookup of a cache check found, for its failure: under host
// memory pressure the engine evicts the cached prefixes the checks reuse.
std::string lookups(
    std::initializer_list<std::reference_wrapper<const Measurement>> requests,
    uint32_t expectedTokens) {
  std::string found;
  for (const Measurement &request : requests) {
    found += request.scenario + "=" + request.cacheStatus + "/" +
             std::to_string(request.matchedTokens) + " out=";
    for (uint32_t token : request.outputTokens)
      found += std::to_string(token) + ",";
    found += " ";
  }
  return found + "(expected a " + std::to_string(expectedTokens) +
         "-token hit)";
}

Measurement runRequest(engine::Engine &engine, Driver &driver,
                       model::RuntimeModel &executor, Events &events,
                       ProgressJournal *progress, uint64_t requestId,
                       std::string scenario, uint32_t sample,
                       std::vector<uint32_t> tokens,
                       uint32_t maxNewTokens = 1) {
  const uint32_t promptTokens = static_cast<uint32_t>(tokens.size());
  const uint64_t inputTokenHash = tokenSequenceHash(tokens);
  if (progress)
    progress->begin("prefill", scenario, sample, promptTokens, 0, inputTokenHash);
  EngineRequest request;
  request.id = requestId;
  request.prompt = std::move(tokens);
  request.maxNewTokens = maxNewTokens;
  request.sampling.temperature = 0.0F;
  request.sampling.topP = 1.0F;
  request.deadlineMilliseconds =
      milliseconds(Clock::now() + std::chrono::hours(2));

  const model::ModelTelemetry before = executor.telemetry();
  const engine::EngineSnapshot engineBefore = engine.snapshot();
  std::vector<uint32_t> prefillBatchRows;
  prefillBatchRows.reserve(
      promptTokens / model::ExecutionLimits::prefillTokenBudget + 3);
  const auto began = Clock::now();
  engine.submit(std::move(request));
  driver.untilIdle([&](const BatchObservation &batch) {
    if (batch.kind == WorkKind::Prefill)
      prefillBatchRows.push_back(batch.inputTokens);
  });
  const auto ended = Clock::now();
  const model::ModelTelemetry after = executor.telemetry();
  const engine::EngineSnapshot engineAfter = engine.snapshot();
  const Observation &observed = events.get(requestId);
  if (!observed.completed || !observed.failure.empty()) {
    throw std::runtime_error("request failed: " + observed.failure);
  }

  Measurement result;
  result.scenario = std::move(scenario);
  result.sample = sample;
  result.promptTokens = promptTokens;
  result.cacheStatus = observed.cacheStatus;
  result.matchedTokens = observed.matchedTokens;
  result.wallMilliseconds = milliseconds(ended) - milliseconds(began);
  result.ttftMilliseconds =
      observed.firstToken
          ? milliseconds(*observed.firstToken) - milliseconds(began)
          : result.wallMilliseconds;
  result.prefillGpuMilliseconds =
      (after.totalPrefillGpuSeconds - before.totalPrefillGpuSeconds) * 1000.0;
  result.decodeGpuMilliseconds =
      (after.totalDecodeGpuSeconds - before.totalDecodeGpuSeconds) * 1000.0;
  result.targetPrefillRows = after.targetPrefillRows - before.targetPrefillRows;
  result.draftContextRows =
      after.draftContextRowsActive + after.draftContextRowsMaterialization -
      before.draftContextRowsActive - before.draftContextRowsMaterialization;
  result.draftContextRowsAvoided =
      after.draftContextRowsAvoided - before.draftContextRowsAvoided;
  result.draftStateRestoreSkipped =
      after.draftStateRestoreSkipped - before.draftStateRestoreSkipped;
  result.junctionMaterializations = engineAfter.junctionMaterializations -
                                    engineBefore.junctionMaterializations;
  result.outputTokens = observed.outputTokens;
  if (progress) {
    progress->complete(
        "request", result.scenario, result.sample, result.promptTokens, 0,
        result.wallMilliseconds,
        result.prefillGpuMilliseconds + result.decodeGpuMilliseconds,
        result.ttftMilliseconds, result.cacheStatus, result.matchedTokens,
        result.targetPrefillRows, result.draftContextRows,
        std::nullopt, std::nullopt, std::nullopt, inputTokenHash,
        result.outputTokens, prefillBatchRows);
  }
  return result;
}

// One reclaim pass evicts every unpinned entry and releases the extents it
// empties.
void evictAllCache(engine::Cache &resources) {
  static_cast<void>(resources.evictAll());
  const engine::CacheSnapshot snapshot = resources.snapshot();
  if (snapshot.stateCache.entries || snapshot.pool.pagesPrefix)
    throw std::logic_error("native benchmark cache did not drain");
}

// Evicts every cached state, one at a time, and leaves the KV graph intact.
void evictAllCompositeState(engine::Cache &resources) {
  while (resources.snapshot().stateCache.entries) {
    if (!resources.reclaimStateForLane(engine::ReclaimClass::InUse).madeProgress)
      throw std::logic_error("native benchmark state cache made no progress");
  }
}

DecodeThroughputMeasurement
runDecodeThroughput(engine::Engine &engine, Driver &driver,
                    model::RuntimeModel &executor, Events &events,
                    ProgressJournal *progress, uint64_t &requestId,
                    uint32_t width, uint32_t sample,
                    std::span<const uint32_t> tokens) {
  if (!width || width > model::ExecutionLimits::maximumBatchWidth) {
    throw std::invalid_argument("invalid decode throughput width");
  }
  if (progress)
    progress->begin("decode_throughput", "decode", sample, tokens.size(), width);

  // The lanes share one prompt. The first request to reach a Page32 boundary
  // publishes the composite state there and splits its prefill around it, so
  // it would start decoding one command after the deduplicated lanes. Warm
  // the prefix with a one-token request; every lane then resumes from the
  // published prefix in a single packed prefill and decodes in lockstep.
  {
    EngineRequest warm;
    warm.id = requestId++;
    warm.prompt.assign(tokens.begin(), tokens.end());
    warm.maxNewTokens = 1;
    warm.sampling.temperature = 0.0F;
    warm.sampling.topP = 1.0F;
    warm.deadlineMilliseconds =
        milliseconds(Clock::now() + std::chrono::hours(2));
    engine.submit(std::move(warm));
    driver.untilIdle();
    const Observation &observed = events.get(requestId - 1);
    if (!observed.completed || !observed.failure.empty()) {
      throw std::runtime_error("decode throughput warm-up failed: " +
                               observed.failure);
    }
  }

  const model::ModelTelemetry telemetryBefore =
      executor.telemetry();
  const engine::SchedulerSnapshot schedulerBefore = engine.snapshot().scheduler;
  std::vector<uint64_t> requestIds;
  requestIds.reserve(width);
  uint64_t decodeBatches = 0;
  uint64_t fullWidthDecodeBatches = 0;
  uint64_t narrowDecodeBatches = 0;
  uint64_t decodeOutputTokens = 0;
  uint64_t fullWidthOutputTokens = 0;
  uint64_t draftedTokens = 0;
  uint64_t acceptedDraftTokens = 0;
  bool narrowBatch = false;
  bool narrowWarned = false;
  bool narrowFailed = false;
  const auto began = Clock::now();
  for (uint32_t lane = 0; lane < width; ++lane) {
    EngineRequest request;
    request.id = requestId++;
    request.prompt.assign(tokens.begin(), tokens.end());
    request.maxNewTokens = 64;
    request.sampling.temperature = 0.0F;
    request.sampling.topP = 1.0F;
    request.deadlineMilliseconds =
        milliseconds(began + std::chrono::hours(2));
    requestIds.push_back(request.id);
    engine.submit(std::move(request));
  }
  driver.untilIdle([&](const BatchObservation &batch) {
    if (batch.kind != WorkKind::Decode)
      return;
    ++decodeBatches;
    decodeOutputTokens += batch.outputTokens;
    draftedTokens += batch.draftedTokens;
    acceptedDraftTokens += batch.acceptedDraftTokens;
    if (batch.width > width) {
      fprintf(stderr, "batch.width=%u exceeds request width %u\n",
              batch.width, width);
      narrowFailed = true;
      return;
    }
    if (batch.width != width) {
      ++narrowDecodeBatches;
      // A model whose decode path cannot co-batch splits the request —
      // tolerated, but recorded so the throughput report is honest.
      if (!narrowWarned) {
        narrowWarned = true;
        fprintf(stderr, "note: model did not co-batch to width %u\n", width);
      }
      narrowBatch = true;
      return;
    }
    ++fullWidthDecodeBatches;
    fullWidthOutputTokens += batch.outputTokens;
  });
  const auto ended = Clock::now();
  const model::ModelTelemetry telemetryAfter = executor.telemetry();
  const engine::SchedulerSnapshot schedulerAfter = engine.snapshot().scheduler;

  uint32_t completedTokens = 0;
  const Observation *reference = nullptr;
  for (uint64_t id : requestIds) {
    const Observation &observed = events.get(id);
    if (!observed.completed || !observed.failure.empty() ||
        observed.outputTokens.size() != 64) {
      std::string tokens;
      for (uint32_t t : observed.outputTokens)
        tokens += " " + std::to_string(t);
      throw std::runtime_error(
          "decode throughput request did not produce exactly 64 tokens "
          "(id=" + std::to_string(id) + " completed=" +
          std::to_string(observed.completed ? 1 : 0) +
          " finish=" + std::to_string(static_cast<int>(observed.finishReason)) +
          " tokens=" + std::to_string(observed.outputTokens.size()) +
          " cache=" + observed.cacheStatus + "/" +
          std::to_string(observed.matchedTokens) +
          " failure=[" + observed.failure + "] all=" + tokens + ")");
    }
    if (reference && reference->outputTokens != observed.outputTokens) {
      fprintf(stderr, "width=%u lane-id=%llu tokens differ\n", width,
              static_cast<unsigned long long>(id));
      for (size_t i = 0; i < observed.outputTokens.size(); ++i) {
        if (reference->outputTokens[i] != observed.outputTokens[i]) {
          fprintf(stderr, " first diff at %zu: %u vs %u\n", i,
                  reference->outputTokens[i], observed.outputTokens[i]);
          for (uint64_t rid : requestIds) {
            const Observation &o = events.get(rid);
            fprintf(stderr, "  id=%llu completed=%d size=%zu first8=",
                    static_cast<unsigned long long>(rid),
                    static_cast<int>(o.completed), o.outputTokens.size());
            for (size_t j = 0; j < std::min<size_t>(8, o.outputTokens.size()); ++j)
              fprintf(stderr, "%u ", o.outputTokens[j]);
            fprintf(stderr, " failure=[%s]\n", o.failure.c_str());
          }
          break;
        }
      }
      throw std::runtime_error("decode throughput lanes diverged");
    }
    reference = &observed;
    completedTokens += static_cast<uint32_t>(observed.outputTokens.size());
  }

  if (narrowFailed)
    throw std::runtime_error("physical width accounting mismatch");
  for (uint32_t candidate = 1;
       candidate <= model::ExecutionLimits::maximumBatchWidth; ++candidate) {
    const uint64_t delta =
        schedulerAfter.decodeBatchesByWidth[candidate - 1] -
        schedulerBefore.decodeBatchesByWidth[candidate - 1];
    // Narrower deltas are tolerated only once a narrow batch was observed
    // — a model that can't co-batch leaves counters at widths < width.
    const bool accounted =
        candidate == width
            ? (delta || narrowBatch)
            : (candidate > width ? !delta : (!delta || narrowBatch));
    if (!accounted)
      throw std::runtime_error("physical width accounting mismatch");
  }

  DecodeThroughputMeasurement result;
  result.width = width;
  result.sample = sample;
  result.outputTokens = completedTokens;
  result.decodeOutputTokens = decodeOutputTokens;
  result.decodeBatches = decodeBatches;
  result.fullWidthDecodeBatches = fullWidthDecodeBatches;
  result.narrowDecodeBatches = narrowDecodeBatches;
  result.draftedTokens = draftedTokens;
  result.acceptedDraftTokens = acceptedDraftTokens;
  result.requestWallMilliseconds = milliseconds(ended) - milliseconds(began);
  result.prefillWallMilliseconds =
      (telemetryAfter.totalPrefillWallSeconds -
       telemetryBefore.totalPrefillWallSeconds) *
      1000.0;
  result.prefillGpuMilliseconds =
      (telemetryAfter.totalPrefillGpuSeconds -
       telemetryBefore.totalPrefillGpuSeconds) *
      1000.0;
  result.decodeWallMilliseconds =
      (telemetryAfter.totalDecodeWallSeconds -
       telemetryBefore.totalDecodeWallSeconds) *
      1000.0;
  result.decodeGpuMilliseconds =
      (telemetryAfter.totalDecodeGpuSeconds -
       telemetryBefore.totalDecodeGpuSeconds) *
      1000.0;
  if (!(result.requestWallMilliseconds > 0.0) ||
      !(result.prefillWallMilliseconds > 0.0) ||
      !(result.prefillGpuMilliseconds > 0.0) ||
      !(result.decodeWallMilliseconds > 0.0) ||
      !(result.decodeGpuMilliseconds > 0.0)) {
    throw std::runtime_error("decode throughput timing is not positive");
  }
  result.aggregateRequestWallTokensPerSecond =
      static_cast<double>(completedTokens) * 1000.0 /
      result.requestWallMilliseconds;
  result.aggregateDecodeWallTokensPerSecond =
      static_cast<double>(decodeOutputTokens) * 1000.0 /
      result.decodeWallMilliseconds;
  result.aggregateGpuTokensPerSecond =
      static_cast<double>(decodeOutputTokens) * 1000.0 /
      result.decodeGpuMilliseconds;
  if (!result.decodeBatches || !decodeOutputTokens ||
      decodeOutputTokens > completedTokens) {
    throw std::runtime_error("decode throughput work accounting is invalid");
  }
  // A lane reports what verify could have accepted — its offered proposals
  // clamped to the draft's trained stride — so the batch total only has the
  // compiled ceiling, not an exact per-lane product.
  if (draftedTokens > uint64_t{width} * decodeBatches *
                          model::ExecutionLimits::draftProposalTokens ||
      acceptedDraftTokens > draftedTokens) {
    throw std::runtime_error("decode throughput DFlash accounting is invalid");
  }
  result.outputTokensPerLaneBatch =
      fullWidthDecodeBatches
          ? static_cast<double>(fullWidthOutputTokens) /
                static_cast<double>(width * fullWidthDecodeBatches)
          : 0.0;
  result.draftAcceptanceRate =
      result.draftedTokens
          ? static_cast<double>(result.acceptedDraftTokens) /
                static_cast<double>(result.draftedTokens)
          : 0.0;
  result.firstLaneOutputTokens = reference->outputTokens;
  if (getenv("RICHENGINE_DUMP_TOKENS")) {
    fprintf(stderr, "width=%u tokens:", width);
    for (uint32_t t : reference->outputTokens)
      fprintf(stderr, " %u", t);
    fprintf(stderr, "\n");
  }
  if (progress) {
    progress->complete("decode_throughput", "B" + std::to_string(width),
                       sample, tokens.size(), width,
                       result.requestWallMilliseconds,
                       result.prefillGpuMilliseconds +
                           result.decodeGpuMilliseconds,
                       0.0, {}, 0, 0, 0,
                       result.decodeBatches, result.draftedTokens,
                       result.acceptedDraftTokens);
  }
  return result;
}

void emitMeasurement(const Measurement &value, bool first) {
  if (!first)
    std::cout << ',';
  std::cout << "{\"scenario\":\"" << value.scenario
            << "\",\"sample\":" << value.sample
            << ",\"prompt_tokens\":" << value.promptTokens
            << ",\"target_prefill_rows\":" << value.targetPrefillRows
            << ",\"cache_status\":\"" << value.cacheStatus
            << "\",\"matched_tokens\":" << value.matchedTokens
            << ",\"wall_ms\":" << value.wallMilliseconds
            << ",\"ttft_ms\":" << value.ttftMilliseconds
            << ",\"prefill_gpu_ms\":" << value.prefillGpuMilliseconds
            << ",\"decode_gpu_ms\":" << value.decodeGpuMilliseconds
            << ",\"draft_context_rows\":" << value.draftContextRows
            << ",\"draft_context_rows_avoided\":"
            << value.draftContextRowsAvoided
            << ",\"draft_state_restore_skipped\":"
            << value.draftStateRestoreSkipped
            << ",\"junction_materializations\":"
            << value.junctionMaterializations << ",\"output_tokens\":[";
  for (size_t index = 0; index < value.outputTokens.size(); ++index) {
    if (index)
      std::cout << ',';
    std::cout << value.outputTokens[index];
  }
  std::cout << ']';
  if (value.coldOutputMatch)
    std::cout << ",\"cold_output_match\":"
              << (*value.coldOutputMatch ? "true" : "false");
  std::cout << '}';
}

uint32_t parseSamples(std::string_view value) {
  uint64_t parsed = 0;
  for (char character : value) {
    if (character < '0' || character > '9')
      throw std::invalid_argument("samples must be a positive integer");
    parsed = parsed * 10 + static_cast<uint64_t>(character - '0');
    if (parsed > 100)
      throw std::invalid_argument("samples must not exceed 100");
  }
  if (!parsed)
    throw std::invalid_argument("samples must be a positive integer");
  return static_cast<uint32_t>(parsed);
}

// A context limit, as serve's --max-context: a positive token count.
uint32_t parseMaxContext(std::string_view value) {
  uint32_t tokens = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), tokens);
  if (error != std::errc{} || end != value.data() + value.size() || !tokens)
    throw std::invalid_argument("--max-context takes a positive token count");
  return tokens;
}

// --ane-ffn-minimum-rows: the least rows of a chunk the prefill FFN's Neural
// Engine split takes, a positive count.
uint32_t parseAneFfnMinimumRows(std::string_view value) {
  uint32_t rows = 0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), rows);
  if (error != std::errc{} || end != value.data() + value.size() || !rows)
    throw std::invalid_argument("--ane-ffn-minimum-rows takes a positive row count");
  return rows;
}

// --ane-ffn-share: the prefill FFN's Neural Engine share, in [0, 1).
double parseAneFfnShare(std::string_view value) {
  double share = 0.0;
  const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), share);
  if (error != std::errc{} || end != value.data() + value.size() || !(share >= 0.0 && share < 1.0))
    throw std::invalid_argument("--ane-ffn-share takes a share in [0, 1)");
  return share;
}

// --kv-format: the KV cache's format, as serve's --kv-format.
kv::Format parseKvFormat(std::string_view value) {
  for (const kv::Format format : {kv::Format::Int4, kv::Format::Int8, kv::Format::BFloat16,
                                  kv::Format::Float8E4M3})
    if (kv::formatName(format) == value) return format;
  throw std::invalid_argument("--kv-format takes int4, int8, bf16 or fp8e4m3");
}

double median(std::vector<double> values) {
  if (values.empty())
    throw std::invalid_argument("cannot take the median of no samples");
  std::sort(values.begin(), values.end());
  const size_t middle = values.size() / 2;
  return values.size() & 1 ? values[middle]
                           : (values[middle - 1] + values[middle]) / 2.0;
}

// The aggregate wall decode throughput of each sample at one width.
std::vector<double> decodeWallThroughputs(
    std::span<const DecodeThroughputMeasurement> measurements,
    uint32_t width) {
  std::vector<double> values;
  for (const DecodeThroughputMeasurement &measurement : measurements) {
    if (measurement.width == width)
      values.push_back(measurement.aggregateDecodeWallTokensPerSecond);
  }
  if (values.empty())
    throw std::invalid_argument("no decode throughput samples at this width");
  return values;
}

// The scenarios one run measures: decode, partial and context by default, or
// the comma-separated set --scenario names. exact measures the context
// lengths as repeated restores instead, so it excludes context.
struct BenchmarkScenarios final {
  bool decode = true;
  bool partial = true;
  // The short scenario; short is a keyword.
  bool shortPrompts = false;
  bool context = true;
  bool exact = false;
  // Greedy answers to the transcript prompts (TranscriptPrompts.hpp) —
  // their tokens move with any change in the target's arithmetic.
  bool transcripts = false;
  // Decode throughput against a live history: 32K/64K/128K prompts warmed
  // into the cache, then 64 tokens decoded on top.
  bool longDecode = false;
  // Resumes of a cached prefix re-reading a few rows, as a conversation's
  // next turn does.
  bool resume = false;
};

BenchmarkScenarios parseScenarios(std::string_view value) {
  BenchmarkScenarios selected{false, false, false, false, false, false, false, false};
  for (;;) {
    const size_t comma = value.find(',');
    const std::string_view name = value.substr(0, comma);
    bool *scenario = name == "decode"    ? &selected.decode
                     : name == "partial" ? &selected.partial
                     : name == "short"   ? &selected.shortPrompts
                     : name == "context" ? &selected.context
                     : name == "exact"   ? &selected.exact
                     : name == "transcripts" ? &selected.transcripts
                     : name == "longdecode" ? &selected.longDecode
                     : name == "resume"      ? &selected.resume
                                         : nullptr;
    if (!scenario)
      throw std::invalid_argument("unknown benchmark scenario");
    if (*scenario)
      throw std::invalid_argument("benchmark scenario named twice");
    *scenario = true;
    if (comma == std::string_view::npos)
      break;
    value.remove_prefix(comma + 1);
  }
  if (selected.context && selected.exact)
    throw std::invalid_argument("exact and context scenarios exclude each other");
  return selected;
}

} // namespace

int main(int argc, char **argv) {
  std::unique_ptr<ProgressJournal> progress;
  try {
    if (argc < 3) {
      std::cerr << "usage: backend-benchmark METALLIB MODEL_ROOT "
                   "[--samples COUNT] [--progress PATH] "
                   "[--scenario NAME[,NAME...]] [--ane-ffn-share SHARE "
                   "[--ane-ffn-minimum-rows ROWS]] [--max-context TOKENS] "
                   "[--kv-format FORMAT]\n"
                   "  NAME: decode, partial, short, context, exact, "
                   "transcripts, longdecode or resume "
                   "(default: decode,partial,context)\n"
                   "  SHARE: the prefill FFN's Neural Engine share in [0, 1) "
                   "to run instead of calibrating one (0: GPU alone)\n"
                   "  ROWS: the least rows of a chunk that share takes "
                   "(default: 512)\n"
                   "  TOKENS: the context the engine serves, as serve's "
                   "--max-context (default: what memory holds)\n"
                   "  FORMAT: the KV cache's format, as serve's --kv-format "
                   "(default: int8, the format the published numbers run)\n";
      return 2;
    }
    uint32_t samples = 1;
    BenchmarkScenarios selected;
    std::optional<std::filesystem::path> progressPath;
    std::optional<double> aneFfnShare;
    std::optional<uint32_t> aneFfnMinimumRows;
    uint32_t maxContext = 0;
    kv::Format kvFormat = kv::Format::Int8;
    for (int index = 3; index < argc; index += 2) {
      if (index + 1 >= argc)
        throw std::invalid_argument("benchmark option requires a value");
      const std::string_view option(argv[index]);
      if (option == "--samples") {
        samples = parseSamples(argv[index + 1]);
      } else if (option == "--progress") {
        progressPath = std::filesystem::path(argv[index + 1]);
      } else if (option == "--scenario") {
        selected = parseScenarios(argv[index + 1]);
      } else if (option == "--ane-ffn-share") {
        aneFfnShare = parseAneFfnShare(argv[index + 1]);
      } else if (option == "--ane-ffn-minimum-rows") {
        aneFfnMinimumRows = parseAneFfnMinimumRows(argv[index + 1]);
      } else if (option == "--max-context") {
        maxContext = parseMaxContext(argv[index + 1]);
      } else if (option == "--kv-format") {
        kvFormat = parseKvFormat(argv[index + 1]);
      } else {
        throw std::invalid_argument("unknown benchmark option");
      }
    }
    if (progressPath)
      progress = std::make_unique<ProgressJournal>(*progressPath, samples);

    engine::RuntimeBootstrapConfig bootstrapConfig;
    auto &config = bootstrapConfig.resources;
    config.metallibPath = std::filesystem::path(argv[1]);
    config.modelRoot = std::filesystem::path(argv[2]);
    config.model = model::inspectModelPackage(config.modelRoot);
    config.buildId = RICHENGINE_BUILD_ID;
    config.aneFfn = engine::AneFfnSetting::fromGiven(aneFfnShare, aneFfnMinimumRows);
    config.kvFormat = kvFormat;
    bootstrapConfig.nativeLoop.engine.maxContext = maxContext;
    const std::string modelRoot = config.modelRoot.string();
    const auto &capabilities = config.model.capabilities;
    const uint32_t draftWindow = config.model.draft.draftWindow();
    // Prompt token ids stay inside the model's vocabulary; the verbatim
    // decode prompt's chat tokens (248045+) must reach the model unchanged
    // or the remap produces a different, harder decode task than upstream's.
    const uint32_t promptVocabulary = capabilities.vocabularySize;
    // Complete production warmup and memory audit before measuring. Retry
    // host-capacity refusals while memory from the previous engine settles.
    std::unique_ptr<engine::RuntimeBootstrap> bootstrap;
    const auto memoryDeadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(180);
    bool waitingAnnounced = false;
    while (!bootstrap) {
      try {
        bootstrap = engine::RuntimeBootstrap::start(
            bootstrapConfig, [](std::span<const uint8_t>) {},
            []() -> std::string {
              throw std::logic_error("benchmark does not accept native status requests");
            });
      } catch (const engine::RuntimeBootstrapError &error) {
        if (error.report().resourceFailure !=
                engine::RuntimeResourceFailure::HostCapacity ||
            std::chrono::steady_clock::now() >= memoryDeadline)
          throw;
        if (!waitingAnnounced) {
          std::cerr << "backend-benchmark: waiting for host memory to settle "
                       "before loading the model\n";
          waitingAnnounced = true;
        }
        std::this_thread::sleep_for(std::chrono::seconds(2));
      }
    }
    if (!bootstrap->nativeLoop().ready() ||
        !bootstrap->nativeLoop().engineHealthy() ||
        bootstrap->nativeLoop().commandInFlight())
      throw std::runtime_error("benchmark production bootstrap did not finish idle and ready");
    // Non-owning borrows. This scope never feeds or ticks the bootstrap loop;
    // its Engine stays empty. The later benchmark Engine is the sole request
    // driver and is destroyed before the bootstrap owner/model/shared cache.
    auto *resources = &bootstrap->resources();
    // The Neural Engine split startup calibrated, or the one given.
    const double ranAneFfnShare = resources->aneFfnShare();
    const uint32_t ranAneFfnMinimumRows = resources->aneFfnMinimumRows();
    auto *executor = &bootstrap->modelRuntime();
    const auto &cacheIdentity = resources->cacheIdentity();
    const std::string identity =
        "{\"model_root\":" + json::quote(modelRoot) +
        ",\"loaded_model_layout_sha256\":" +
        json::quote(cacheIdentity.modelLayoutSha256) + ",\"device\":" +
        json::quote(resources->backend().capabilities().deviceName) + "}";
    if (progress)
      progress->identity(identity);

    // These warmups run after serving began, and widths 2-4 each add a lane.
    // Like a start's warmup, what they allocate is memory a request in
    // service needs (MemoryGovernor::setServing): unmarked, the host's
    // margins refuse a lane the plan holds, and the run fails. The governor
    // is not serving here, so the mark clears after the warmups.
    resources->memoryGovernor().setServing(true);
    if (progress)
      progress->begin("warmup", "prefill_2048", 0,
                      model::ExecutionLimits::prefillTokenBudget);
    const model::WarmupStepResult prefillWarmup =
        executor->warmupPrefill(model::ExecutionLimits::prefillTokenBudget);
    const double prefillWarmupGpuMilliseconds =
        executor->telemetry().lastPrefillGpuSeconds * 1000.0;
    if (progress) {
      progress->complete("prefill_warmup", "prefill_2048", 0,
                         model::ExecutionLimits::prefillTokenBudget, 0,
                         prefillWarmup.wallSeconds * 1000.0,
                         prefillWarmupGpuMilliseconds, 0.0);
    }
    std::array<double, model::ExecutionLimits::maximumBatchWidth>
        decodeWarmupWall{};
    std::array<double, model::ExecutionLimits::maximumBatchWidth>
        decodeWarmupGpu{};
    std::vector<std::string> performanceFailures;
    const uint32_t benchmarkWidthLimit = benchmarkDecodeWidthLimit();
    for (uint32_t width = 1; width <= benchmarkWidthLimit; ++width) {
      decodeWarmupWall[width - 1] =
          executor->warmupDecodeBatch(width).wallSeconds * 1000.0;
      decodeWarmupGpu[width - 1] =
          executor->telemetry().lastDecodeGpuSeconds * 1000.0;
    }
    resources->memoryGovernor().setServing(false);

    Events events;
    engine::EngineConfig engineConfig;
    engineConfig.maxContext = bootstrap->nativeLoop().snapshot().maximumContextTokens;
    engineConfig.vocabularySize = capabilities.vocabularySize;
    engine::connectToGovernor(engineConfig, resources->memoryGovernor());
    engine::Engine engine(engineConfig, resources->cache(),
                                  *executor, events);
    Driver driver(engine, events);

    // All four widths receive the same production-token payload. Different
    // batch kernels may round differently; report their actual output hashes
    // and acceptance counts rather than require a batch-invariant transcript.
    // Historical throughput is intentionally not embedded here: frequency
    // state changes it materially even on one Mac.
    // This executable characterizes one source identity and checks internal
    // invariants; a source-regression claim requires a separately captured
    // baseline report and an explicit comparison outside this process.
    constexpr std::array<uint32_t, 39> decodeThroughputPrompt{
        248045, 846,   198,   2427, 38453, 494,   220,   16,
        11,     4237,  1754,  1324, 321,   1141,  6163,  803,
        383,    264,   491,   1500, 13,    14569, 2980,  488,
        5372,   220,   17,    15,   15,    13,    248046, 198,
        248045, 74455, 198,   248068, 271,  248069, 271};
    // SHA-256 of the verbatim prompt array as little-endian u32 bytes. The
    // remap below rewrites out-of-vocabulary ids, so the hash of the prompt
    // actually measured is computed after it; the constant stays as a
    // self-check for the case where no token is remapped.
    constexpr std::string_view decodeThroughputPromptSha256 =
        "8c9bac848ac2e727f235beda84f06bac1a9320cc7a014d72da24263d07a3d982";
    std::vector<uint32_t> decodePrompt(decodeThroughputPrompt.begin(),
                                       decodeThroughputPrompt.end());
    bool decodePromptRemapped = false;
    for (uint32_t &token : decodePrompt)
      if (token >= promptVocabulary && !getenv("DBG_NOREMAP")) {
        token = 100 + token % (promptVocabulary - 100);
        decodePromptRemapped = true;
      }
    // Tokenizers that reserve a wide special-id band (nemotron's 0-999)
    // turn the fixed payload into control tokens; the model then ends the
    // turn immediately. DBG_NOSPECIAL remaps ids under 1024 into the
    // ordinary range so the throughput shape is still exercised.
    if (getenv("DBG_NOSPECIAL")) {
      for (uint32_t &token : decodePrompt)
        if (token < 1024) {
          token += 1024;
          decodePromptRemapped = true;
        }
    }
    const std::string decodePromptSha256 = model::weightDigest(
        std::span<const uint8_t>(
            reinterpret_cast<const uint8_t *>(decodePrompt.data()),
            decodePrompt.size() * sizeof(uint32_t)));
    if (!decodePromptRemapped &&
        decodePromptSha256 != decodeThroughputPromptSha256)
      performanceFailures.push_back(
          "verbatim decode prompt no longer hashes to its recorded SHA-256");
    std::vector<DecodeThroughputMeasurement> decodeThroughput;
    decodeThroughput.reserve(model::ExecutionLimits::maximumBatchWidth * samples);
    uint64_t requestId = 1;
    if (selected.decode) {
      // RICHENGINE_DISPATCH_PROFILE: per-pipeline GPU seconds over the
      // decode samples, for kernel-level step-cost breakdowns.
      const bool dispatchProfile = envFlag("RICHENGINE_DISPATCH_PROFILE");
      if (dispatchProfile)
        metal::BackendInstrumentation::setDispatchProfiling(
            resources->backend(), true);
      std::map<uint32_t, std::map<std::string, std::pair<double, uint64_t>>>
          profileByWidth;
      for (uint32_t sample = 0; sample < samples; ++sample) {
        for (uint32_t offset = 0; offset < benchmarkWidthLimit; ++offset) {
          const uint32_t width = 1 + (sample + offset) % benchmarkWidthLimit;
          evictAllCache(resources->cache());
          if (dispatchProfile)
            static_cast<void>(
                metal::BackendInstrumentation::takeDispatchProfile(
                    resources->backend()));
          decodeThroughput.push_back(runDecodeThroughput(
              engine, driver, *executor, events, progress.get(), requestId,
              width, sample, decodePrompt));
          if (dispatchProfile) {
            for (const auto &entry :
                 metal::BackendInstrumentation::takeDispatchProfile(
                     resources->backend())) {
              auto &slot = profileByWidth[width][entry.pipelineName];
              slot.first += entry.gpuSeconds;
              ++slot.second;
            }
          }
        }
      }
      if (dispatchProfile) {
        metal::BackendInstrumentation::setDispatchProfiling(
            resources->backend(), false);
        for (const auto &[width, byPipeline] : profileByWidth) {
          std::vector<std::pair<std::string, std::pair<double, uint64_t>>> ranked(
              byPipeline.begin(), byPipeline.end());
          std::sort(ranked.begin(), ranked.end(),
                    [](const auto &a, const auto &b) {
                      return a.second.first > b.second.first;
                    });
          double total = 0.0;
          for (const auto &[name, entry] : ranked) total += entry.first;
          fprintf(stderr,
                  "dispatch-profile width %u gpu-seconds per pipeline "
                  "(%.4f total):\n",
                  width, total);
          for (const auto &[name, entry] : ranked)
            fprintf(stderr, "  %9.4f x%-3llu %9.6f/disp  %s\n", entry.first,
                    static_cast<unsigned long long>(entry.second),
                    entry.second ? entry.first / entry.second : 0.0,
                    name.c_str());
        }
      }
      // A wider batch must not lose aggregate throughput beyond the small
      // inversion structural tile quantization causes. B2's 16-row lanes
      // fill the staged GGUF decode tile exactly at 32 rows; B3's 48 rows
      // pad to the same 64-row staged tile, so a saturating model (LFM2.5
      // on M5 Pro) decodes three lanes at the padded cost of four rows
      // each and B3 deterministically inverts 3-7% below B2 — measured at
      // 3.0-6.6% across width4 validation runs, against a within-width
      // sample spread under 0.5%. That inversion is documented expected
      // behavior, not a regression, so the gate compares per-width medians
      // with an 8% relative tolerance: wide enough to pass the structural
      // inversion, narrow enough to catch a genuine collapse — disabling
      // the staged tile measured B3 62% below B2. The abba noise floor is
      // not the right scale here: the inversion is deterministic, not
      // noise. How far widths scale beyond this is for a comparison with
      // a baseline build.
      constexpr double kDecodeWidthInversionTolerance = 0.08;
      const double b2Median = median(decodeWallThroughputs(decodeThroughput, 2));
      const double b3Median = median(decodeWallThroughputs(decodeThroughput, 3));
      if (b3Median < b2Median * (1.0 - kDecodeWidthInversionTolerance)) {
        performanceFailures.push_back(
            "B3 aggregate decode throughput fell below B2 (median " +
            std::to_string(b3Median) + " vs " + std::to_string(b2Median) +
            " tokens/s, beyond the tile-quantization tolerance)");
      }
      // Experimental widths above production's four lanes need a separate
      // catastrophic-collapse gate. Throughput need not scale linearly — a
      // wide step rereads weights — but a width that cannot even beat one
      // lane is never a serving configuration. Width4 is covered by the
      // B2/B3 gate above instead.
      if (benchmarkWidthLimit > 4) {
        const std::vector<double> b1 =
            decodeWallThroughputs(decodeThroughput, 1);
        for (uint32_t width = 5; width <= benchmarkWidthLimit; ++width) {
          const std::vector<double> wide =
              decodeWallThroughputs(decodeThroughput, width);
          if (*std::max_element(wide.begin(), wide.end()) <
              *std::min_element(b1.begin(), b1.end())) {
            performanceFailures.push_back(
                "B" + std::to_string(width) +
                " aggregate decode throughput fell below B1");
          }
        }
      }
      // Nor may a B3 step take longer than a B1 step and a B2 step, which
      // would decode the three lanes sooner apart. Every width is timed over
      // its own run of steps here. A warmup command is not comparable across
      // widths: it follows one setup prefill per lane, so where sustained
      // load lowers the GPU clock (an M3 Max in Low Power Mode) a wider one
      // runs at a lower clock.
      const auto stepGpuMilliseconds = [&](uint32_t width) {
        std::vector<double> values;
        for (const DecodeThroughputMeasurement &measurement : decodeThroughput) {
          if (measurement.width == width)
            values.push_back(measurement.decodeGpuMilliseconds /
                             static_cast<double>(measurement.decodeBatches));
        }
        return median(std::move(values));
      };
      if (stepGpuMilliseconds(3) >
          stepGpuMilliseconds(1) + stepGpuMilliseconds(2)) {
        performanceFailures.push_back(
            "a B3 decode step takes longer than a B1 step and a B2 step");
      }
    }

    // Decode throughput against a live history: each length's prompt is
    // warmed into the cache, then one lane decodes 64 tokens on top. The
    // lengths are Page32 multiples, so the timed request's whole prompt is
    // a published prefix and it prefills no rows — the decode figures are
    // history-depth clean. The warm request's cold fill is reported as the
    // length's prefill.
    constexpr std::array<uint32_t, 3> longDecodeLengths{32768, 65536, 131072};
    std::vector<std::pair<uint32_t, DecodeThroughputMeasurement>> longDecode;
    std::vector<uint32_t> skippedLongDecodeLengths;
    if (selected.longDecode) {
      for (uint32_t length : longDecodeLengths) {
        // The warm request's token plus the timed request's 64 must fit.
        if (uint64_t{length} + 65 > engineConfig.maxContext) {
          skippedLongDecodeLengths.push_back(length);
          continue;
        }
        for (uint32_t sample = 0; sample < samples; ++sample) {
          evictAllCache(resources->cache());
          // End with the chat-formatted decode prompt: a bare synthetic
          // prompt can drive the model to EOS inside the 64-token window.
          std::vector<uint32_t> longPrompt = prompt(
              length - static_cast<uint32_t>(decodePrompt.size()),
              (uint64_t{length} << 32 | sample) ^ 0x4c4f4e474458ULL,
              promptVocabulary);
          longPrompt.insert(longPrompt.end(), decodePrompt.begin(),
                            decodePrompt.end());
          const model::ModelTelemetry prefillBefore = executor->telemetry();
          DecodeThroughputMeasurement result = runDecodeThroughput(
              engine, driver, *executor, events, progress.get(), requestId,
              /*width*/ 1, sample, longPrompt);
          const model::ModelTelemetry prefillAfter = executor->telemetry();
          // The run's prefill is the warm request's cold fill of `length`
          // tokens; subtract the timed request's (near-empty) share.
          result.prefillWallMilliseconds =
              (prefillAfter.totalPrefillWallSeconds -
               prefillBefore.totalPrefillWallSeconds) *
                  1000.0 -
              result.prefillWallMilliseconds;
          result.prefillGpuMilliseconds =
              (prefillAfter.totalPrefillGpuSeconds -
               prefillBefore.totalPrefillGpuSeconds) *
                  1000.0 -
              result.prefillGpuMilliseconds;
          longDecode.emplace_back(length, std::move(result));
        }
      }
    }

    constexpr std::array<uint32_t, 4> lengths{2048, 10000, 50000, 128000};
    // The rolling request, a length's longest, appends this many tokens.
    constexpr uint32_t rollingSuffixTokens = 256;
    std::vector<Measurement> measurements;
    // Lengths the memory plan cannot hold, on a Mac with less memory.
    std::vector<uint32_t> skippedLengths;
    // Greedy answers to the transcript requests (TranscriptPrompts.hpp):
    // their tokens move with any arithmetic change, so the scenarios print
    // each case's output hash and tokens for a comparison across builds.
    if (selected.transcripts) {
      constexpr std::array<std::pair<uint32_t, uint32_t>, 8> transcriptCases{
          {{0, 0}, {1, 0}, {2, 0}, {3, 0}, {4, 0}, {5, 0}, {0, 8192}, {3, 16384}}};
      for (uint32_t sample = 0; sample < samples; ++sample) {
        for (uint32_t index = 0; index < transcriptCases.size(); ++index) {
          const auto [request, context] = transcriptCases[index];
          std::vector<uint32_t> tokens = prompt(context, uint64_t{index} << 32 | 0x5452414e53ULL);
          const std::span<const uint32_t> question = benchmark::kTranscriptPrompts[request];
          tokens.insert(tokens.end(), question.begin(), question.end());
          evictAllCache(resources->cache());
          Measurement result =
              runRequest(engine, driver, *executor, events, progress.get(), requestId++,
                         "transcript_" + std::to_string(index), sample, std::move(tokens), 512);
          if (result.cacheStatus != "miss")
            throw std::runtime_error("transcript request " + std::to_string(index) +
                                     " was not a cold miss: " + result.cacheStatus);
          measurements.push_back(std::move(result));
        }
      }
    }

    for (uint32_t length : selected.context || selected.exact
                               ? std::span<const uint32_t>{lengths}
                               : std::span<const uint32_t>{}) {
      // Every request generates at least one token beyond its prompt.
      if (length + (selected.exact ? 0 : rollingSuffixTokens) >=
          engineConfig.maxContext) {
        skippedLengths.push_back(length);
        continue;
      }
      // Repeat short contexts for timing; run the costly 50K/128K cases once.
      const uint32_t lengthSamples =
          !selected.exact && length <= 10000 ? samples : 1;
      for (uint32_t sample = 0; sample < lengthSamples; ++sample) {
        evictAllCache(resources->cache());
        // Every cache prompt ends with the chat-formatted decode prompt so the
        // answer request below produces a real multi-block greedy answer.
        std::vector<uint32_t> cold = prompt(
            length - static_cast<uint32_t>(decodePrompt.size()),
            uint64_t{length} << 32 | sample, promptVocabulary);
        cold.insert(cold.end(), decodePrompt.begin(), decodePrompt.end());
        Measurement coldResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "cold", sample, cold);
        Measurement exactResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "exact", sample, cold);
        const uint32_t expectedBoundary =
            ((length - 1) / kv::kPageTokens) *
            kv::kPageTokens;
        if (coldResult.cacheStatus != "miss" ||
            exactResult.cacheStatus != "prefix_hit" ||
            exactResult.matchedTokens != expectedBoundary) {
          throw std::runtime_error("cold/exact cache oracle failed: " +
                                   lookups({coldResult, exactResult},
                                           expectedBoundary));
        }
        // Cache reuse changes chunking and reduction order. Output agreement
        // is diagnostic; the runtime/Metal oracles validate state and numerics.
        exactResult.coldOutputMatch = coldResult.outputTokens == exactResult.outputTokens;
        if (selected.exact) {
          // Retain one cold seed and every hit, including the first. Repeated
          // long-context restore timing must not require repeated cold prefill.
          for (uint32_t hit = 0; hit < samples; ++hit) {
            if (hit)
              exactResult = runRequest(engine, driver, *executor, events,
                                       progress.get(), requestId++, "exact", hit, cold);
            if (exactResult.cacheStatus != "prefix_hit" ||
                exactResult.matchedTokens != expectedBoundary ||
                exactResult.targetPrefillRows != length - expectedBoundary)
              throw std::runtime_error("repeated exact cache oracle failed: " +
                                       lookups({exactResult}, expectedBoundary));
            exactResult.coldOutputMatch = coldResult.outputTokens == exactResult.outputTokens;
            if (exactResult.ttftMilliseconds * 2 >= coldResult.ttftMilliseconds)
              performanceFailures.push_back("repeated exact TTFT did not improve twofold");
            measurements.push_back(std::move(exactResult));
          }
          measurements.push_back(std::move(coldResult));
          continue;
        }
        // An agent turn appends the previous answer and a new message. The
        // continuation must reuse the prompt; its actual restoration boundary
        // and agreement with a cold evaluation are reported separately.
        constexpr uint32_t answerTokens = 96;
        Measurement answerResult = runRequest(
            engine, driver, *executor, events, progress.get(), requestId++,
            "answer", sample, cold, answerTokens);
        std::vector<uint32_t> continuation = cold;
        continuation.insert(continuation.end(),
                            answerResult.outputTokens.begin(),
                            answerResult.outputTokens.end());
        std::vector<uint32_t> turn =
            prompt(64, (uint64_t{length} << 32 | sample) ^ 0x5a5a5a5aULL,
                   promptVocabulary);
        continuation.insert(continuation.end(), turn.begin(), turn.end());
        Measurement continuationResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "continuation", sample, continuation);
        if (answerResult.cacheStatus != "prefix_hit" ||
            answerResult.outputTokens.size() <=
                kv::kPageTokens) {
          throw std::runtime_error(
              "answer did not reuse its prompt or stopped after " +
              std::to_string(answerResult.outputTokens.size()) + " tokens: " +
              lookups({coldResult, exactResult, answerResult},
                      expectedBoundary));
        }
        std::vector<uint32_t> rolling = cold;
        std::vector<uint32_t> suffix =
            prompt(rollingSuffixTokens,
                   (uint64_t{length} << 32 | sample) ^ 0xa5a5a5a5ULL,
                   promptVocabulary);
        rolling.insert(rolling.end(), suffix.begin(), suffix.end());
        Measurement rollingResult =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "rolling", sample, std::move(rolling));
        evictAllCache(resources->cache());
        std::vector<uint32_t> rollingReference = cold;
        rollingReference.insert(rollingReference.end(), suffix.begin(),
                                suffix.end());
        Measurement rollingCold = runRequest(
            engine, driver, *executor, events, progress.get(), requestId++,
            "rolling_cold", sample, std::move(rollingReference));
        if (rollingResult.cacheStatus != "prefix_hit" ||
            rollingCold.cacheStatus != "miss" ||
            rollingResult.matchedTokens != expectedBoundary) {
          throw std::runtime_error("rolling cache oracle failed: " +
                                   lookups({rollingResult, rollingCold},
                                           expectedBoundary));
        }
        rollingResult.coldOutputMatch = rollingResult.outputTokens == rollingCold.outputTokens;
        evictAllCache(resources->cache());
        Measurement continuationCold = runRequest(
            engine, driver, *executor, events, progress.get(), requestId++,
            "continuation_cold", sample, std::move(continuation));
        if (continuationResult.cacheStatus != "prefix_hit" ||
            continuationCold.cacheStatus != "miss") {
          throw std::runtime_error(
              "continuation cache status oracle failed: hit=" +
              continuationResult.cacheStatus +
              " cold=" + continuationCold.cacheStatus);
        }
        continuationResult.coldOutputMatch =
            continuationResult.outputTokens == continuationCold.outputTokens;
        if (coldResult.draftContextRows != expectedDraftContextRows(
                length, engine::kPrefillCheckpointTokens, draftWindow)) {
          throw std::runtime_error(
              "cold prefill performed unnecessary draft-context work");
        }
        if (exactResult.ttftMilliseconds * 2.0 >=
            coldResult.ttftMilliseconds) {
          performanceFailures.push_back(
              std::to_string(length) + "-token exact sample " +
              std::to_string(sample) +
              " did not improve TTFT by at least two times");
        }
        measurements.push_back(std::move(coldResult));
        measurements.push_back(std::move(exactResult));
        measurements.push_back(std::move(rollingResult));
        measurements.push_back(std::move(rollingCold));
        measurements.push_back(std::move(answerResult));
        measurements.push_back(std::move(continuationResult));
        measurements.push_back(std::move(continuationCold));
      }
    }

    // A 4K suffix rebuilds the windows required by its recovery boundaries.
    // Compare against the same prompt evaluated cold, then recreate its 10K
    // prefix so the second evaluation is a real partial state-backed hit.
    if (selected.partial) {
      std::vector<uint32_t> partialBase = prompt(10000, 0x5041525449414cULL, promptVocabulary);
      std::vector<uint32_t> partialPrompt = partialBase;
      std::vector<uint32_t> partialSuffix = prompt(4096, 0x535546464958ULL, promptVocabulary);
      partialPrompt.insert(partialPrompt.end(), partialSuffix.begin(),
                           partialSuffix.end());
      for (uint32_t sample = 0; sample < samples; ++sample) {
        evictAllCache(resources->cache());
        Measurement partialCold =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "partial_4k_cold", sample, partialPrompt);
        evictAllCache(resources->cache());
        Measurement partialSeed =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "partial_4k_seed", sample, partialBase);
        Measurement partialHit =
            runRequest(engine, driver, *executor, events, progress.get(),
                       requestId++, "partial_4k_hit", sample, partialPrompt);
        const uint32_t partialBoundary =
            ((partialBase.size() - 1) / kv::kPageTokens) *
            kv::kPageTokens;
        const uint64_t expectedPartialRows = expectedDraftContextRows(
            partialPrompt.size(), engine::kPrefillCheckpointTokens, draftWindow,
            partialBoundary);
        if (partialSeed.cacheStatus != "miss" ||
            partialHit.cacheStatus != "prefix_hit" ||
            partialHit.matchedTokens != partialBoundary ||
            partialHit.draftStateRestoreSkipped != 1 ||
            partialHit.draftContextRows != expectedPartialRows) {
          throw std::runtime_error(
              "4K partial-hit draft-window oracle failed: seed_status=" +
              partialSeed.cacheStatus + " hit_status=" +
              partialHit.cacheStatus +
              " matched=" + std::to_string(partialHit.matchedTokens) +
              " expected_matched=" + std::to_string(partialBoundary) +
              " restore_skipped=" +
              std::to_string(partialHit.draftStateRestoreSkipped) +
              " draft_rows=" + std::to_string(partialHit.draftContextRows) +
              " expected_draft_rows=" +
              std::to_string(expectedPartialRows));
        }
        partialHit.coldOutputMatch = partialCold.outputTokens == partialHit.outputTokens;
        measurements.push_back(std::move(partialCold));
        measurements.push_back(std::move(partialSeed));
        measurements.push_back(std::move(partialHit));
      }
    }

    // Resumes of a cached prefix that re-read a few rows, as a conversation's
    // next turn does from the replay state of the turn before: a seed of a
    // page and one token keeps its state at the page boundary, so a prompt of
    // the seed and `suffix` more tokens re-reads suffix + 1 rows over the
    // context of that boundary, 2K and 32K. Each context is seeded once; a
    // resume's own states lie past the seed's last token, where the next
    // resume's tokens differ.
    if (selected.resume) {
      constexpr std::array<uint32_t, 2> resumeContexts{2048, 32768};
      constexpr std::array<uint32_t, 8> resumeSuffixes{4, 19, 31, 32, 35, 47, 55, 63};
      for (const uint32_t context : resumeContexts) {
        // The longest resume, and the token it generates, past what the
        // memory plan holds on a Mac with less memory.
        if (context + 1 + resumeSuffixes.back() + 1 >= engineConfig.maxContext) {
          skippedLengths.push_back(context);
          continue;
        }
        const std::vector<uint32_t> seed =
            prompt(context + 1, uint64_t{context} << 32 | 0x524553554dULL, promptVocabulary);
        evictAllCache(resources->cache());
        const Measurement seeded =
            runRequest(engine, driver, *executor, events, progress.get(), requestId++,
                       "resume_seed_" + std::to_string(context), 0, seed);
        if (seeded.cacheStatus != "miss")
          throw std::runtime_error("resume seed was not a cold miss: " + seeded.cacheStatus);
        for (uint32_t sample = 0; sample < samples; ++sample)
          for (const uint32_t suffix : resumeSuffixes) {
            std::vector<uint32_t> tokens = seed;
            const std::vector<uint32_t> more =
                prompt(suffix, (uint64_t{suffix} << 40) ^ (uint64_t{sample} << 32) ^ context ^ 0x5355464658ULL,
                       promptVocabulary);
            tokens.insert(tokens.end(), more.begin(), more.end());
            Measurement result = runRequest(engine, driver, *executor, events, progress.get(), requestId++,
                                            "resume_" + std::to_string(context) + "_r" + std::to_string(suffix + 1),
                                            sample, std::move(tokens));
            if (result.cacheStatus != "prefix_hit" || result.matchedTokens != context)
              throw std::runtime_error("resume of " + std::to_string(suffix + 1) + " rows matched " +
                                       std::to_string(result.matchedTokens) + " tokens: " + result.cacheStatus);
            measurements.push_back(std::move(result));
          }
      }
    }

    // Cold prefills whose first chunk holds these rows, around where the
    // prefill FFN's Neural Engine split starts and where its program's
    // functions step (ops::AneFfn): a cold prompt prefills up to its replay
    // point, the last 32-token page boundary before its last token, then the
    // rest, so a prompt of rows + 1 tokens runs a chunk of those rows and one
    // of a row. Each prompt is unique and runs on an empty cache.
    if (selected.shortPrompts) {
      constexpr std::array<uint32_t, 8> shortRows{480, 512, 544, 640, 672, 1024, 1536, 2016};
      for (uint32_t sample = 0; sample < samples; ++sample) {
        for (uint32_t rows : shortRows) {
          evictAllCache(resources->cache());
          Measurement result = runRequest(
              engine, driver, *executor, events, progress.get(), requestId++, "short", sample,
              prompt(rows + 1, (uint64_t{rows} << 32 | sample) ^ 0x53484f5254ULL, promptVocabulary));
          if (result.cacheStatus != "miss")
            throw std::runtime_error("short prompt of a " + std::to_string(rows) +
                                     "-row chunk was not a cold miss: " + result.cacheStatus);
          measurements.push_back(std::move(result));
        }
      }
    }

    // A request lazily materializes a KV junction where its match ends past
    // its state at a branch point: another branch goes on below and holds a
    // state there, and the junction lies a draft window or more past the
    // state the request resumes from. Two prompts share a 7K prefix and then
    // diverge. State eviction deliberately leaves the Page32 graph intact.
    if (selected.context) {
      evictAllCache(resources->cache());
      const std::vector<uint32_t> lazyShared = prompt(7168, 0x4c415a594b56ULL, promptVocabulary);
      const auto lazyBranch = [&](uint64_t salt) {
        std::vector<uint32_t> branch = lazyShared;
        const std::vector<uint32_t> tail = prompt(2048, salt, promptVocabulary);
        branch.insert(branch.end(), tail.begin(), tail.end());
        return branch;
      };
      const std::vector<uint32_t> lazyPrompt = lazyBranch(0x4c415a5941ULL);
      Measurement lazySeed =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_seed", 0, lazyPrompt);
      evictAllCompositeState(resources->cache());
      // The repeat's match ends where its own chain does, so it plans no
      // junction: it replays the prompt and rebuilds its replay point, which
      // the next repeat restores.
      Measurement lazyChainEnd =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_chain_end", 0, lazyPrompt);
      Measurement lazyRepeat =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_repeat", 0, lazyPrompt);
      const uint32_t lazyReplayBoundary =
          ((lazyPrompt.size() - 1) / kv::kPageTokens) * kv::kPageTokens;
      if (lazySeed.cacheStatus != "miss" ||
          lazyChainEnd.cacheStatus != "miss" ||
          lazyChainEnd.junctionMaterializations != 0 ||
          lazyRepeat.matchedTokens != lazyReplayBoundary ||
          lazyRepeat.junctionMaterializations != 0) {
        throw std::runtime_error(
            "chain-end KV junction oracle failed: junctions=" +
            std::to_string(lazyChainEnd.junctionMaterializations) + "," +
            std::to_string(lazyRepeat.junctionMaterializations) + " " +
            lookups({lazySeed, lazyChainEnd, lazyRepeat}, lazyReplayBoundary));
      }
      // The other branch's match ends at the shared prefix, above the first
      // branch's replay point: it materializes the junction there, and a
      // third branch off the prefix restores from it.
      Measurement lazyMaterialize =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_materialize", 0,
                     lazyBranch(0x4c415a5942ULL));
      Measurement lazyReuse =
          runRequest(engine, driver, *executor, events, progress.get(),
                     requestId++, "lazy_reuse", 0, lazyBranch(0x4c415a5943ULL));
      const auto lazyBranchPoint = static_cast<uint32_t>(lazyShared.size());
      if (lazyMaterialize.junctionMaterializations != 1 ||
          lazyReuse.matchedTokens != lazyBranchPoint ||
          lazyReuse.junctionMaterializations != 0) {
        throw std::runtime_error(
            "branch KV junction oracle failed: junctions=" +
            std::to_string(lazyMaterialize.junctionMaterializations) + "," +
            std::to_string(lazyReuse.junctionMaterializations) + " " +
            lookups({lazyMaterialize, lazyReuse}, lazyBranchPoint));
      }
      lazyChainEnd.coldOutputMatch = lazySeed.outputTokens == lazyChainEnd.outputTokens;
      lazyRepeat.coldOutputMatch = lazySeed.outputTokens == lazyRepeat.outputTokens;
      measurements.push_back(std::move(lazySeed));
      measurements.push_back(std::move(lazyChainEnd));
      measurements.push_back(std::move(lazyRepeat));
      measurements.push_back(std::move(lazyMaterialize));
      measurements.push_back(std::move(lazyReuse));
    }

    // Shortest form that reads back as the same share.
    std::array<char, 32> share{};
    const auto written = std::to_chars(share.data(), share.data() + share.size(), ranAneFfnShare);
    std::cout << "{\"schema_version\":2,\"build_id\":\"" << RICHENGINE_BUILD_ID
              << "\",\"identity\":" << identity
              << ",\"ane_ffn_share\":" << std::string_view(share.data(), written.ptr - share.data())
              << ",\"ane_ffn_minimum_rows\":" << ranAneFfnMinimumRows
              << ",\"geometry\":{\"prefill_rows\":"
              << model::ExecutionLimits::prefillTokenBudget
              << ",\"verify_rows\":" << model::ExecutionLimits::targetVerifyRows
              << ",\"batch_width\":" << model::ExecutionLimits::maximumBatchWidth
              << ",\"kv_block_tokens\":"
              << kv::kPageTokens
              << "},\"warmup\":{\"prefill_2048_wall_ms\":"
              << prefillWarmup.wallSeconds * 1000.0
              << ",\"prefill_2048_gpu_ms\":"
              << prefillWarmupGpuMilliseconds
              << ",\"decode_wall_ms\":[";
    for (size_t index = 0; index < benchmarkWidthLimit; ++index) {
      if (index)
        std::cout << ',';
      std::cout << decodeWarmupWall[index];
    }
    std::cout << "],\"decode_gpu_ms\":[";
    for (size_t index = 0; index < benchmarkWidthLimit; ++index) {
      if (index)
        std::cout << ',';
      std::cout << decodeWarmupGpu[index];
    }
    std::cout << "]},\"decode_throughput\":{\"prompt_tokens\":"
              << decodePrompt.size()
              << ",\"prompt_sha256\":\"" << decodePromptSha256
              << "\",\"output_tokens_per_lane\":64,\"samples\":[";
    for (size_t index = 0; index < decodeThroughput.size(); ++index) {
      if (index)
        std::cout << ',';
      const DecodeThroughputMeasurement &value = decodeThroughput[index];
      std::cout << "{\"width\":" << value.width
                << ",\"sample\":" << value.sample
                << ",\"output_tokens\":" << value.outputTokens
                << ",\"decode_output_tokens\":" << value.decodeOutputTokens
                << ",\"decode_batches\":" << value.decodeBatches
                << ",\"full_width_decode_batches\":"
                << value.fullWidthDecodeBatches
                << ",\"narrow_decode_batches\":"
                << value.narrowDecodeBatches
                << ",\"per_lane_request_latency_ms\":"
                << (value.requestWallMilliseconds / 64.0)
                << ",\"per_lane_decode_latency_ms\":"
                << (value.decodeWallMilliseconds / 64.0)
                << ",\"drafted_tokens\":" << value.draftedTokens
                << ",\"accepted_draft_tokens\":"
                << value.acceptedDraftTokens
                << ",\"output_tokens_per_lane_batch\":"
                << value.outputTokensPerLaneBatch
                << ",\"draft_acceptance_rate\":"
                << value.draftAcceptanceRate
                << ",\"output_token_hash\":\""
                << tokenSequenceHash(value.firstLaneOutputTokens) << '"'
                << ",\"request_wall_ms\":"
                << value.requestWallMilliseconds
                << ",\"prefill_wall_ms\":"
                << value.prefillWallMilliseconds
                << ",\"prefill_gpu_ms\":"
                << value.prefillGpuMilliseconds
                << ",\"decode_wall_ms\":" << value.decodeWallMilliseconds
                << ",\"decode_gpu_ms\":"
                << value.decodeGpuMilliseconds
                << ",\"aggregate_request_wall_tokens_per_second\":"
                << value.aggregateRequestWallTokensPerSecond
                << ",\"aggregate_decode_wall_tokens_per_second\":"
                << value.aggregateDecodeWallTokensPerSecond
                << ",\"aggregate_gpu_tokens_per_second\":"
                << value.aggregateGpuTokensPerSecond << '}';
    }
    // The context the engine served, the automatic one whatever split the
    // round ran (engine::AneFfnOutcome::context) unless --max-context gave
    // it, and the one its memory plan holds without the Neural Engine split,
    // and its elastic state/KV budget and the split's.
    const engine::EngineMemoryBreakdown &plan = resources->memoryPlan().breakdown();
    std::cout << "]},\"long_decode\":{\"context_lengths\":[";
    for (size_t index = 0; index < longDecodeLengths.size(); ++index)
      std::cout << (index ? "," : "") << longDecodeLengths[index];
    std::cout << "],\"output_tokens_per_lane\":64,\"skipped_lengths\":[";
    for (size_t index = 0; index < skippedLongDecodeLengths.size(); ++index)
      std::cout << (index ? "," : "") << skippedLongDecodeLengths[index];
    std::cout << "],\"samples\":[";
    for (size_t index = 0; index < longDecode.size(); ++index) {
      if (index)
        std::cout << ',';
      const auto &[length, value] = longDecode[index];
      std::cout << "{\"context_tokens\":" << length
                << ",\"sample\":" << value.sample
                << ",\"prefill_wall_ms\":" << value.prefillWallMilliseconds
                << ",\"prefill_gpu_ms\":" << value.prefillGpuMilliseconds
                << ",\"prefill_tokens_per_second\":"
                << (value.prefillWallMilliseconds > 0.0
                        ? length * 1000.0 / value.prefillWallMilliseconds
                        : 0.0)
                << ",\"decode_wall_ms\":" << value.decodeWallMilliseconds
                << ",\"decode_gpu_ms\":" << value.decodeGpuMilliseconds
                << ",\"decode_output_tokens\":" << value.decodeOutputTokens
                << ",\"decode_batches\":" << value.decodeBatches
                << ",\"decode_wall_tokens_per_second\":"
                << value.aggregateDecodeWallTokensPerSecond
                << ",\"gpu_tokens_per_second\":"
                << value.aggregateGpuTokensPerSecond
                << ",\"draft_acceptance_rate\":" << value.draftAcceptanceRate
                << ",\"output_token_hash\":\""
                << tokenSequenceHash(value.firstLaneOutputTokens) << "\"}";
    }
    std::cout << "]},\"max_context_tokens\":" << engineConfig.maxContext
              << ",\"no_ane_context_tokens\":" << resources->aneFfnOutcome().contextWithout
              << ",\"dynamic_budget_bytes\":" << plan.dynamicBudgetBytes
              << ",\"ane_ffn_bytes\":" << plan.aneFfnBytes
              << ",\"skipped_context_lengths\":[";
    for (size_t index = 0; index < skippedLengths.size(); ++index)
      std::cout << (index ? "," : "") << skippedLengths[index];
    std::cout << "],\"measurements\":[";
    for (size_t index = 0; index < measurements.size(); ++index)
      emitMeasurement(measurements[index], index == 0);
    const engine::EngineSnapshot snapshot = engine.snapshot();
    std::cout << "],\"performance_pass\":"
              << (performanceFailures.empty() ? "true" : "false")
              << ",\"performance_failures\":[";
    for (size_t index = 0; index < performanceFailures.size(); ++index) {
      if (index)
        std::cout << ',';
      std::cout << '"' << performanceFailures[index] << '"';
    }
    std::cout << "],\"final\":{\"cache_hits\":" << snapshot.cacheHits
              << ",\"cold_misses\":" << snapshot.coldMisses
              << ",\"reused_tokens\":" << snapshot.reusedTokens
              << ",\"kv_pages_cache\":" << snapshot.resources.pool.pagesPrefix
              << ",\"state_entries\":" << snapshot.resources.stateCache.entries
              << "}}\n";
    if (progress)
      progress->finish(performanceFailures.size());
    return performanceFailures.empty() ? 0 : 1;
  } catch (const std::exception &error) {
    if (progress)
      progress->fail();
    std::cerr << "backend-benchmark: " << error.what() << '\n';
    return 1;
  }
}
