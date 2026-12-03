// PackedExpertStore.cpp: the bounded host cache of a block's routed experts.

#include "model/PackedExpertStore.hpp"

#include "AwakeClock.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace richengine::model {
namespace {

using Clock = AwakeClock;

uint64_t nanosecondsSince(Clock::time_point start) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

// Cache key of (region, expert): regions are few, experts below 2^32.
uint64_t sliceKey(uint32_t region, uint32_t expert) noexcept {
  return (uint64_t{region} << 32) | expert;
}

struct CacheEntry {
  std::shared_ptr<uint8_t[]> bytes;
  std::list<uint64_t>::iterator recency;
};

// A slice read in flight: its destination and its cache key.
struct ReadJob {
  uint32_t region;
  uint32_t expert;
  std::unique_ptr<uint8_t[]> bytes;
};

struct PrefetchJob final {
  uint32_t region;
  uint32_t expert;
};

// One contiguous cover read of a prediction. Expert-major sidecars hold every
// region of an expert back to back, so a whole expert normally forms one part;
// partially cached or non-contiguous layouts split at their gaps.
struct PrefetchReadPart final {
  uint64_t offset = 0;
  uint64_t bytes = 0;
  std::vector<size_t> jobs;
};

// One background prediction batch. Its slices vector is the handoff used by
// exact demand: a slice is published there before its file read starts, and
// Batch::ended orders that write for the demand thread. This lets demand join
// a read already in flight instead of issuing a duplicate SSD read.
struct PrefetchBatchState final {
  std::shared_ptr<SsdReaders::Batch> batch;
  std::shared_ptr<std::vector<PrefetchJob>> jobs;
  std::shared_ptr<std::vector<std::shared_ptr<uint8_t[]>>> slices;
  std::shared_ptr<std::vector<PrefetchReadPart>> parts;
  std::shared_ptr<std::vector<size_t>> taskOfJob;
  std::unordered_map<uint64_t, size_t> indexOf;
  std::atomic<bool> halted{false};
  std::atomic<bool> retired{false};
  // Measurement-only accounting behind RICHENGINE_EXPERT_PREFETCH_TRACE.
  // Bytes count when a speculative read completes, whether exact demand later
  // consumes the slice or retirement drops it.
  std::atomic<uint64_t> readBytes{0};
  std::atomic<uint64_t> completedSlices{0};
  std::atomic<bool> traceReported{false};
};

bool expertPrefetchTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_PREFETCH_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

void tracePrefetchBatch(const PackedExpertTable &table,
                        const std::shared_ptr<PrefetchBatchState> &state,
                        const char *reason) {
  if (!expertPrefetchTraceEnabled() || !state || !state->batch) return;
  bool expected = false;
  if (!state->traceReported.compare_exchange_strong(
          expected, true, std::memory_order_acq_rel))
    return;
  const size_t slash = table.name.find_last_of('/');
  const char *name = slash == std::string::npos ? table.name.c_str() : table.name.c_str() + slash + 1;
  fprintf(stderr,
          "expert-prefetch-batch table=%s reason=%s jobs=%zu taken=%zu "
          "completed=%llu kib=%.1f\n",
          name, reason, state->jobs ? state->jobs->size() : 0,
          state->batch->taken(),
          static_cast<unsigned long long>(
              state->completedSlices.load(std::memory_order_acquire)),
          double(state->readBytes.load(std::memory_order_acquire)) / 1024.0);
}

bool expertPrefetchMergeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_PREFETCH_MERGE");
    return !value || !*value || std::string_view(value) != "0";
  }();
  return enabled;
}

bool expertReadTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_READ_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Measurement gate for upstream-style speculative-slice retention. Demand
// still consumes and removes every slice it uses, so a correct prediction
// never duplicates device-arena residency. With retention enabled, however,
// completed wrong predictions remain in the bounded LRU host cache instead
// of being dropped at layer retirement; a later exact routing can consume
// them without a second SSD read. The cache byte bound remains authoritative.
[[nodiscard]] // Measurement gate: keep a retired prediction batch installed instead of
// stopping its unread tail at exact routing. Exact demand still runs in the
// foreground ahead of it; the speculative tail resumes only in otherwise idle
// SSD windows. The next fresher prediction for the same layer remains the
// replacement point that bounds the tail.
[[nodiscard]] bool expertPrefetchKeepWrongEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_PREFETCH_KEEP_WRONG");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

bool expertPrefetchRetainEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_PREFETCH_RETAIN");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Measurement-only global SSD occupancy timeline. Unlike the per-batch read
// trace, this union clock crosses exact-demand batches, direct device-slot
// readahead, layer boundaries and decode-step boundaries. It answers the
// overlap question directly: when is every expert reader idle?
[[nodiscard]] bool expertSsdTimelineEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_SSD_TIMELINE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

[[nodiscard]] bool expertSsdSliceTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_SSD_SLICES");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

[[nodiscard]] uint64_t expertSsdTraceUs() {
  // AwakeClock and Metal's command-buffer timestamps both follow mach uptime,
  // so SSD, host-stage and GPU trace lines share one epoch. Durations never
  // cross sleep in these measurements; correctness never depends on them.
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
      AwakeClock::now().time_since_epoch()).count());
}

struct ExpertSsdTimeline final {
  void begin() {
    const uint64_t now = expertSsdTraceUs();
    const std::lock_guard lock(mutex);
    if (!seen) {
      seen = true;
      zeroSince = now;
    }
    if (active++ == 0) {
      const uint64_t idle = now - zeroSince;
      if (busySegments)
        fprintf(stderr,
                "expert-ssd-timeline type=idle start-us=%llu end-us=%llu idle-us=%llu\n",
                static_cast<unsigned long long>(zeroSince),
                static_cast<unsigned long long>(now),
                static_cast<unsigned long long>(idle));
      totalIdleMicroseconds += idle;
      ++idleGaps;
      busySince = now;
      deepest = 1;
    } else {
      deepest = std::max(deepest, active);
    }
  }

  void end() {
    const uint64_t now = expertSsdTraceUs();
    const std::lock_guard lock(mutex);
    if (!active) return;
    --active;
    if (active) return;
    const uint64_t busy = now - busySince;
    ++busySegments;
    totalBusyMicroseconds += busy;
    fprintf(stderr,
            "expert-ssd-timeline type=busy start-us=%llu end-us=%llu busy-us=%llu max-active=%u\n",
            static_cast<unsigned long long>(busySince),
            static_cast<unsigned long long>(now),
            static_cast<unsigned long long>(busy),
            deepest);
    zeroSince = now;
  }

  std::mutex mutex;
  uint32_t active = 0;
  uint32_t deepest = 0;
  uint64_t zeroSince = 0;
  uint64_t busySince = 0;
  uint64_t idleGaps = 0;
  uint64_t busySegments = 0;
  uint64_t totalIdleMicroseconds = 0;
  uint64_t totalBusyMicroseconds = 0;
  bool seen = false;
};

ExpertSsdTimeline &expertSsdTimeline() {
  static ExpertSsdTimeline *timeline = new ExpertSsdTimeline;
  return *timeline;
}

[[nodiscard]] uint32_t expertTableLayer(const std::string &name) {
  const size_t at = name.rfind("layer-");
  if (at == std::string::npos) return UINT32_MAX;
  const char *begin = name.c_str() + at + 6;
  char *end = nullptr;
  const unsigned long layer = std::strtoul(begin, &end, 10);
  return end != begin ? static_cast<uint32_t>(layer) : UINT32_MAX;
}

// RAII pairing is required even when a reader throws: an unmatched begin
// would make the global SSD appear busy forever. Slice lines are separately
// opt-in because steady decode can emit tens of thousands per second.
std::atomic<uint64_t> zeroCopyFlushes{0};
std::atomic<uint64_t> bounceFlushes{0};
class ExpertSsdReadScope final {
public:
  ExpertSsdReadScope(const char *kind, uint32_t layer, uint64_t sequence,
                     uint64_t bytes)
      : enabled_(expertSsdTimelineEnabled()), kind_(kind), layer_(layer),
        sequence_(sequence), bytes_(bytes) {
    if (!enabled_) return;
    start_ = expertSsdTraceUs();
    expertSsdTimeline().begin();
  }
  ~ExpertSsdReadScope() {
    if (!enabled_) return;
    const uint64_t end = expertSsdTraceUs();
    expertSsdTimeline().end();
    if (expertSsdSliceTraceEnabled())
      fprintf(stderr,
              "expert-ssd-slice kind=%s layer=%u seq=%llu start-us=%llu end-us=%llu bytes=%llu\n",
              kind_, layer_, static_cast<unsigned long long>(sequence_),
              static_cast<unsigned long long>(start_),
              static_cast<unsigned long long>(end),
              static_cast<unsigned long long>(bytes_));
  }
  ExpertSsdReadScope(const ExpertSsdReadScope &) = delete;
  ExpertSsdReadScope &operator=(const ExpertSsdReadScope &) = delete;
private:
  bool enabled_ = false;
  const char *kind_ = "demand";
  uint32_t layer_ = UINT32_MAX;
  uint64_t sequence_ = 0;
  uint64_t bytes_ = 0;
  uint64_t start_ = 0;
};

struct DirectReadEvent final {
  uint64_t startNs = 0;
  uint64_t endNs = 0;
  uint32_t bytes = 0;
};

// Read-level timing of one direct batch, active only behind
// RICHENGINE_EXPERT_READ_TRACE. The events answer whether the batch's wall
// time is read service parallelized poorly, a ramp, or a small-read tail.
struct DirectReadTrace final {
  void begin() {
    const uint32_t active = active_.fetch_add(1, std::memory_order_acq_rel) + 1;
    uint32_t widest = widestActive_.load(std::memory_order_acquire);
    while (active > widest &&
           !widestActive_.compare_exchange_weak(widest, active,
                                                std::memory_order_acq_rel)) {
    }
  }

  void end(uint64_t beginNs, uint64_t now, uint32_t bytes) {
    serviceNs_.fetch_add(now - beginNs, std::memory_order_relaxed);
    active_.fetch_sub(1, std::memory_order_acq_rel);
    const std::lock_guard lock(mutex_);
    events_.push_back({beginNs, now, bytes});
  }

  std::atomic<uint32_t> active_{0};
  std::atomic<uint32_t> widestActive_{0};
  std::atomic<uint64_t> serviceNs_{0};
  mutable std::mutex mutex_;
  std::vector<DirectReadEvent> events_;
};

void printDirectReadTrace(PackedExpertUse use, uint32_t experts, size_t jobs,
                          uint64_t readBytes, uint64_t wallNs,
                          const DirectReadTrace &trace, unsigned concurrency) {
  std::vector<DirectReadEvent> events;
  {
    const std::lock_guard lock(trace.mutex_);
    events = trace.events_;
  }
  if (events.empty() || !wallNs) return;
  std::vector<uint64_t> latencies;
  latencies.reserve(events.size());
  std::vector<std::pair<uint64_t, int32_t>> points;
  points.reserve(events.size() * 2);
  uint64_t widestLargeEnd = 0;
  for (const DirectReadEvent &event : events) {
    latencies.push_back(event.endNs - event.startNs);
    points.emplace_back(event.startNs, 1);
    points.emplace_back(event.endNs, -1);
    if (event.bytes >= (128u << 10)) widestLargeEnd = std::max(widestLargeEnd, event.endNs);
  }
  std::sort(latencies.begin(), latencies.end());
  std::sort(points.begin(), points.end(), [](const auto &a, const auto &b) {
    if (a.first != b.first) return a.first < b.first;
    return a.second < b.second;
  });
  std::array<uint64_t, 80> activeNs{};
  uint64_t at = 0;
  int32_t active = 0;
  for (const auto &[time, delta] : points) {
    if (time > at && active >= 0 && active < int32_t(activeNs.size()))
      activeNs[size_t(active)] += time - at;
    at = std::max(at, time);
    active += delta;
  }
  const auto activeShare = [&](unsigned level) {
    uint64_t ns = 0;
    for (unsigned count = level; count < activeNs.size(); ++count) ns += activeNs[count];
    return 100.0 * double(ns) / double(wallNs);
  };
  const auto percentile = [&](double fraction) {
    const size_t index = std::min(latencies.size() - 1,
                                  size_t(double(latencies.size()) * fraction));
    return double(latencies[index]) / 1000.0;
  };
  const double serviceNs = double(trace.serviceNs_.load(std::memory_order_relaxed));
  fprintf(stderr,
          "expert-read-batch use=%s experts=%u jobs=%zu kib=%.1f wall-us=%.1f "
          "bw-gbps=%.2f service-us=%.1f avgq=%.2f maxq=%u q24=%.1f q32=%.1f "
          "read-us-p50=%.1f read-us-p90=%.1f read-us-max=%.1f small-tail-us=%.1f\n",
          use == PackedExpertUse::Prefill ? "prefill" : "decode", experts, jobs,
          double(readBytes) / 1024.0, double(wallNs) / 1000.0,
          double(readBytes) / (double(wallNs) / 1e9) / 1e9, serviceNs / 1000.0,
          serviceNs / double(wallNs), trace.widestActive_.load(std::memory_order_acquire),
          activeShare(std::min(concurrency * 3 / 4, concurrency)), activeShare(concurrency),
          percentile(0.50), percentile(0.90), percentile(0.999),
          widestLargeEnd < wallNs ? double(wallNs - widestLargeEnd) / 1000.0 : 0.0);
}

} // namespace

uint64_t PackedExpertTable::expertBytes() const noexcept {
  uint64_t bytes = 0;
  for (const PackedExpertRegion &region : regions) bytes += region.sliceBytes;
  return bytes;
}

void PackedExpertTable::validate() const {
  if (!experts) throw std::invalid_argument("a packed expert table has no experts");
  bool any = false;
  for (const PackedExpertRegion &region : regions) {
    if (!region.sliceBytes) continue;
    any = true;
    if (region.regionBytes != uint64_t{experts} * region.sliceBytes)
      throw std::invalid_argument("a packed expert region does not hold its experts' slices");
  }
  if (!any) throw std::invalid_argument("a packed expert table has no regions");
}

PackedExpertTable
packedExpertTable(std::string name, const ops::QuantizedSegment &gate,
                  const ops::QuantizedSegment &up,
                  const ops::QuantizedSegment &down, uint32_t experts) {
  if (!experts) throw std::invalid_argument("a packed expert table has no experts");
  if (gate.isFloat() || up.isFloat() || down.isFloat())
    throw std::invalid_argument("routed expert segments must be quantized");
  if (!gate.outputSize || !up.outputSize || !down.outputSize ||
      gate.outputSize % experts || up.outputSize % experts ||
      down.outputSize % experts)
    throw std::invalid_argument("routed expert segments do not hold whole experts");
  PackedExpertTable table;
  table.name = std::move(name);
  table.experts = experts;
  const ops::QuantizedSegment *segments[3] = {&gate, &up, &down};
  for (uint32_t z = 0; z < kPackedExpertProjections; ++z) {
    const ops::QuantizedSegment &segment = *segments[z];
    const QuantFormat &format = segment.format();
    const uint64_t rows = segment.outputSize / experts;
    const uint64_t groups = segment.inputSize / 32;
    if (segment.inputSize % 32 || groups % format.meta_groups)
      throw std::invalid_argument("routed expert segment inputs are not whole quant groups");
    const uint64_t slices[3] = {
        rows * groups * format.plane0_bytes,
        rows * groups * format.plane1_bytes,
        rows * (groups / format.meta_groups) * format.meta_bytes,
    };
    const metal::MetalBuffer *planes[3] = {&segment.plane0, &segment.plane1,
                                            &segment.meta};
    for (uint32_t p = 0; p < kPackedExpertPlanes; ++p) {
      PackedExpertRegion &region = table.regions[z * kPackedExpertPlanes + p];
      region.sliceBytes = slices[p];
      region.regionBytes = region.sliceBytes * experts;
      if (!region.sliceBytes) continue;
      const metal::MetalBuffer &plane = *planes[p];
      if (!plane || plane.sizeBytes() < region.regionBytes)
        throw std::invalid_argument("a routed expert plane does not hold its experts' slices");
      region.offset = plane.offsetBytes();
    }
  }
  table.validate();
  return table;
}

struct PackedExpertStore::Impl {
  Impl(PackedExpertTable table, std::unique_ptr<RowReader> reader,
       PackedExpertStoreOptions options)
      : table(std::move(table)), reader(std::move(reader)),
        options(std::move(options)) {
    this->table.validate();
    if (!this->options.readers)
      throw std::invalid_argument("a packed expert store needs SSD readers");
    // Every slice must fit the cache, one expert's slices must fit it
    // together, and every region must end inside the file the metadata came
    // from.
    if (this->table.expertBytes() > this->options.cacheBytes)
      throw std::invalid_argument("a packed expert is larger than the cache");
    const uint64_t fileBytes = this->reader->size();
    for (const PackedExpertRegion &region : this->table.regions) {
      if (!region.sliceBytes) continue;
      if (region.sliceBytes > this->options.cacheBytes)
        throw std::invalid_argument("a packed expert slice is larger than the cache");
      const uint64_t stride = region.expertStride ? region.expertStride
                                                  : region.sliceBytes;
      const uint64_t extent =
          uint64_t{this->table.experts - 1} * stride + region.sliceBytes;
      if (region.offset > fileBytes || extent > fileBytes - region.offset)
        throw std::invalid_argument("a packed expert region ends past its file");
    }
    stats.table = this->table.name;
    stats.tableBytes = uint64_t{this->table.experts} * this->table.expertBytes();
    stats.cacheBytes = this->options.cacheBytes;
  }

  PackedExpertTable table;
  std::unique_ptr<RowReader> reader;
  PackedExpertStoreOptions options;

  std::mutex mutex;
  // The cache: key -> entry, and the recency list, most recent first.
  std::unordered_map<uint64_t, CacheEntry> cache;
  std::list<uint64_t> recency;
  uint64_t cachedBytes_ = 0;
  uint64_t load_ = 0;

  // The prefetch in flight, if any; its jobs stay alive with it.
  std::shared_ptr<PrefetchBatchState> prefetchState;
  std::mutex prefetchMutex;
  std::atomic<uint64_t> prefetchEpoch_{0};

  // Background direct reads started for device-slot readahead. They are
  // tracked weakly so destruction can stop any batch whose owner disappeared
  // before the row reader and reader pool it uses.
  std::mutex directMutex;
  std::vector<std::weak_ptr<SsdReaders::Batch>> directBatches;

  PackedExpertStats stats;
  std::atomic<uint64_t> demandSequence{0};
  std::atomic<uint64_t> readaheadSequence{0};
  bool poisoned = false;
  std::string failure;

  // Whether every region's slice of `expert` is cached; touches the hits.
  bool cached(uint32_t expert, bool touch) {
    for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
      const PackedExpertRegion &region = table.regions[r];
      if (!region.sliceBytes) continue;
      const uint64_t key = sliceKey(r, expert);
      auto it = cache.find(key);
      if (it == cache.end()) return false;
      if (touch) {
        recency.erase(it->second.recency);
        recency.push_front(key);
        it->second.recency = recency.begin();
      }
    }
    return true;
  }

  void evictOne() {
    // The least recently used slice goes; entries of one expert evict
    // independently, so a hot expert's planes stay together by recency.
    const uint64_t key = recency.back();
    recency.pop_back();
    auto it = cache.find(key);
    if (it != cache.end()) {
      cachedBytes_ -= table.regions[uint32_t(key >> 32)].sliceBytes;
      cache.erase(it);
      ++stats.evictions;
    }
  }

  // Inserts a read slice into the cache, evicting as a stage would.
  void insert(uint32_t region, uint32_t expert, std::shared_ptr<uint8_t[]> bytes) {
    const uint64_t key = sliceKey(region, expert);
    if (cache.find(key) != cache.end()) return;
    const uint64_t sliceBytes = table.regions[region].sliceBytes;
    while (cachedBytes_ + sliceBytes > options.cacheBytes && !recency.empty()) evictOne();
    if (cachedBytes_ + sliceBytes > options.cacheBytes)
      throw PackedExpertError("a packed expert slice is larger than the cache");
    recency.push_front(key);
    cache.emplace(key, CacheEntry{std::move(bytes), recency.begin()});
    cachedBytes_ += sliceBytes;
    stats.readBytes += sliceBytes;
    stats.cachedSlices = cache.size();
    stats.cachedBytes = cachedBytes_;
  }

  // Removes one cache entry whose bytes the caller has already shared. Exact
  // demand consumes predictive slices: once copied into an arena slot, keeping
  // another host copy resident only inflates the offload footprint.
  std::shared_ptr<uint8_t[]> consume(uint64_t key) {
    auto it = cache.find(key);
    if (it == cache.end()) return nullptr;
    std::shared_ptr<uint8_t[]> bytes = it->second.bytes;
    recency.erase(it->second.recency);
    cachedBytes_ -= table.regions[uint32_t(key >> 32)].sliceBytes;
    cache.erase(it);
    stats.cachedSlices = cache.size();
    stats.cachedBytes = cachedBytes_;
    return bytes;
  }

  void clearCache() {
    cache.clear();
    recency.clear();
    cachedBytes_ = 0;
    stats.cachedSlices = 0;
    stats.cachedBytes = 0;
  }
};

PackedExpertStore::PackedExpertStore(PackedExpertTable table,
                                     std::unique_ptr<RowReader> reader,
                                     PackedExpertStoreOptions options)
    : impl_(std::make_unique<Impl>(std::move(table), std::move(reader),
                                   std::move(options))) {}

PackedExpertStore::~PackedExpertStore() {
  std::vector<std::shared_ptr<SsdReaders::Batch>> direct;
  {
    const std::lock_guard lock(impl_->directMutex);
    for (const std::weak_ptr<SsdReaders::Batch> &weak : impl_->directBatches)
      if (std::shared_ptr<SsdReaders::Batch> batch = weak.lock())
        direct.push_back(std::move(batch));
    impl_->directBatches.clear();
  }
  // A direct task names this store's reader. No destination owner may still
  // be stopping its batch while the store dies; this defence also covers
  // owner destruction order bugs.
  for (const std::shared_ptr<SsdReaders::Batch> &batch : direct)
    impl_->options.readers->stop(*batch);

  std::shared_ptr<PrefetchBatchState> state;
  {
    const std::lock_guard lock(impl_->prefetchMutex);
    state = impl_->prefetchState;
    impl_->prefetchState.reset();
  }
  // A read in progress finishes first: its tasks still name this store.
  if (state && state->batch) {
    state->retired.store(true, std::memory_order_release);
    impl_->options.readers->finish(*state->batch);
    tracePrefetchBatch(impl_->table, state, "destructed");
  }
}

const PackedExpertTable &PackedExpertStore::table() const noexcept { return impl_->table; }

uint64_t PackedExpertStore::committedBytes() const noexcept {
  return impl_->options.cacheBytes;
}

PackedExpertSlices PackedExpertStore::stage(std::span<const uint32_t> ids,
                                            PackedExpertUse use,
                                            PackedExpertStageResult *resultOut) {
  const auto start = Clock::now();
  Impl &s = *impl_;
  PackedExpertSlices result(ids.size());
  PackedExpertStageResult stage;
  {
    const std::lock_guard lock(s.mutex);
    if (s.poisoned) throw PackedExpertError(s.failure);
    // Distinct ids, first-seen order.
    std::vector<uint32_t> unique;
    unique.reserve(ids.size());
    std::unordered_map<uint32_t, uint32_t> slotOf;
    for (uint32_t id : ids) {
      if (id >= s.table.experts)
        throw std::invalid_argument("a packed expert id is past the table");
      if (!slotOf.count(id)) {
        slotOf.emplace(id, static_cast<uint32_t>(unique.size()));
        unique.push_back(id);
      }
    }
    stage.uniqueExperts = static_cast<uint32_t>(unique.size());
    // Which experts need which slices.
    std::vector<uint32_t> missing;
    for (uint32_t expert : unique) {
      const bool hit = s.cached(expert, true);
      stage.hitExperts += hit;
      stage.readExperts += !hit;
      if (!hit) missing.push_back(expert);
    }
    // The slices to read, in runs bounded so a stage's read buffers stay a
    // fraction of the cache beside it. flush() runs with s.mutex held: the
    // batch's tasks only read into their own job buffers and never take it,
    // and the inserts run after finish() on this thread.
    std::vector<ReadJob> pending;
    const auto flush = [&]() {
      if (pending.empty()) return;
      const auto jobs = std::make_shared<std::vector<ReadJob>>(std::move(pending));
      pending.clear();
      const std::shared_ptr<SsdReaders::Batch> batch =
          s.options.readers->runBatch(jobs->size(), [&](size_t i) {
            const ReadJob &job = (*jobs)[i];
            const PackedExpertRegion &region = s.table.regions[job.region];
            s.reader->read(packedExpertSliceOffset(region, job.expert),
                           std::span<uint8_t>(job.bytes.get(), region.sliceBytes));
          });
      s.options.readers->finish(*batch);
      if (const std::exception_ptr failure = batch->failure())
        std::rethrow_exception(failure);
      for (ReadJob &job : *jobs)
        s.insert(job.region, job.expert, std::move(job.bytes));
    };
    try {
      s.reader->checkUnchanged();
      uint64_t runBytes = 0;
      const uint64_t runBound = std::max<uint64_t>(s.options.cacheBytes / 2, 64 << 20);
      for (uint32_t expert : missing) {
        for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
          const PackedExpertRegion &region = s.table.regions[r];
          if (!region.sliceBytes) continue;
          const uint64_t key = sliceKey(r, expert);
          if (auto it = s.cache.find(key); it != s.cache.end()) {
            // Partial eviction leaves an expert with old cached slices beside
            // its missing ones. Those slices are inputs to this stage too:
            // without touching them, inserting the missing slices may evict
            // them before the answer is assembled below.
            s.recency.erase(it->second.recency);
            s.recency.push_front(key);
            it->second.recency = s.recency.begin();
            continue;
          }
          if (runBytes && runBytes + region.sliceBytes > runBound) {
            flush();
            runBytes = 0;
          }
          ReadJob job{r, expert,
                      std::make_unique<uint8_t[]>(region.sliceBytes)};
          runBytes += region.sliceBytes;
          pending.push_back(std::move(job));
        }
      }
      flush();
      s.reader->checkUnchanged();
    } catch (...) {
      s.poisoned = true;
      s.failure = "a packed expert read failed";
      s.stats.poisoned = true;
      s.stats.failure = s.failure;
      throw PackedExpertError(s.failure);
    }
    // Answer in request order; repeats share the cached slices.
    for (size_t i = 0; i < ids.size(); ++i) {
      const uint32_t expert = ids[i];
      for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
        const PackedExpertRegion &region = s.table.regions[r];
        result[i][r] = nullptr;
        if (!region.sliceBytes) continue;
        auto it = s.cache.find(sliceKey(r, expert));
        if (it == s.cache.end())
          throw PackedExpertError("a staged packed expert slice is not cached");
        result[i][r] = it->second.bytes.get();
      }
    }
    PackedExpertStats::Use &useStats =
        s.stats.uses[static_cast<uint8_t>(use)];
    ++useStats.stages;
    useStats.requestedExperts += ids.size();
    useStats.uniqueExperts += stage.uniqueExperts;
    useStats.hitExperts += stage.hitExperts;
    useStats.readExperts += stage.readExperts;
  }
  stage.nanoseconds = nanosecondsSince(start);
  if (resultOut) *resultOut = stage;
  return result;
}

void PackedExpertStore::readDirect(
    std::span<const uint32_t> ids, PackedExpertUse use,
    const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
    PackedExpertStageResult *resultOut) {
  readDirectRegions(ids, use, destination, {}, resultOut);
}

void PackedExpertStore::readDirectRegions(
    std::span<const uint32_t> ids, PackedExpertUse use,
    const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
    const std::function<bool(uint32_t, uint32_t)> &needed,
    PackedExpertStageResult *resultOut) {
  readDirectImpl(ids, use, destination, needed, {}, 0, resultOut);
}

void PackedExpertStore::readDirectPieces(
    std::span<const uint32_t> ids, PackedExpertUse use,
    const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
    const std::function<bool(uint32_t, uint32_t, uint64_t, uint64_t)> &needed,
    uint64_t pieceBytes, PackedExpertStageResult *resultOut,
    std::function<void()> earlyComplete) {
  readDirectImpl(ids, use, destination, {}, needed, pieceBytes, resultOut,
                 std::move(earlyComplete));
}

static bool expertProgressiveEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PROGRESSIVE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

void PackedExpertStore::readDirectImpl(
    std::span<const uint32_t> ids, PackedExpertUse use,
    const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
    const std::function<bool(uint32_t, uint32_t)> &regionNeeded,
    const std::function<bool(uint32_t, uint32_t, uint64_t, uint64_t)>
        &pieceNeeded,
    uint64_t pieceBytes, PackedExpertStageResult *resultOut,
    std::function<void()> earlyComplete) {
  const auto start = Clock::now();
  Impl &s = *impl_;
  PackedExpertStageResult stage;
  struct DirectJob final {
    uint32_t region;
    uint32_t expert;
    uint64_t sliceOffset;
    uint32_t bytes;
    std::shared_ptr<uint8_t[]> cached;
    size_t prefetchIndex = ~size_t{0};
  };
  std::vector<DirectJob> jobs;
  uint64_t readBytes = 0;
  {
    std::unique_lock lock(s.mutex);
    if (s.poisoned) throw PackedExpertError(s.failure);
    std::unordered_set<uint32_t> seen;
    std::vector<uint32_t> unique;
    for (uint32_t expert : ids) {
      if (expert >= s.table.experts)
        throw std::invalid_argument("a packed expert id is past the table");
      if (!seen.insert(expert).second) continue;
      unique.push_back(expert);
    }
    // Expert slices of one region are contiguous in expert order. Issue the
    // reads region-major and sorted. Whole slices outperform smaller pieces:
    // the large planes already reach the drive's efficient request sizes,
    // while splitting them only adds service-time overhead.
    std::sort(unique.begin(), unique.end());
    stage.uniqueExperts = static_cast<uint32_t>(unique.size());
    std::array<uint32_t, kPackedExpertRegions> order{};
    for (uint32_t r = 0; r < kPackedExpertRegions; ++r) order[r] = r;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      return s.table.regions[a].sliceBytes > s.table.regions[b].sliceBytes;
    });
    if (pieceNeeded && (!pieceBytes || pieceBytes > UINT32_MAX))
      throw std::invalid_argument("a direct expert piece size is invalid");
    const auto rangeNeeded = [&](uint32_t expert, uint32_t region,
                                 uint64_t offset, uint64_t bytes) {
      if (regionNeeded && !regionNeeded(expert, region)) return false;
      if (pieceNeeded && !pieceNeeded(expert, region, offset, bytes))
        return false;
      return true;
    };
    const auto anyRangeNeeded = [&](uint32_t expert, uint32_t r) {
      const uint64_t bytes = s.table.regions[r].sliceBytes;
      if (!bytes) return false;
      if (!pieceNeeded)
        return rangeNeeded(expert, r, 0, bytes);
      for (uint64_t offset = 0; offset < bytes; offset += pieceBytes) {
        const uint64_t piece = std::min(pieceBytes, bytes - offset);
        if (rangeNeeded(expert, r, offset, piece)) return true;
      }
      return false;
    };
    // A predictive prefetch is only a host-cache hint. Demand consumes every
    // completed slice it can use, joins slices already being read, and reads
    // only the remainder itself. In the default short-horizon mode untaken
    // prefetch tasks are halted first: once exact routing is known, speculative
    // lower-priority bytes must not compete with the demand batch or duplicate
    // it. The keep-wrong measurement leaves them queued behind foreground
    // demand so they can populate the future-use host cache in idle windows.
    std::shared_ptr<PrefetchBatchState> prefetch;
    {
      const std::lock_guard prefetchLock(s.prefetchMutex);
      prefetch = s.prefetchState;
    }
    if (prefetch && prefetch->batch &&
        !prefetch->halted.exchange(true, std::memory_order_acq_rel))
      s.options.readers->halt(*prefetch->batch);

    std::unordered_map<uint64_t, size_t> pendingPrefetch;
    std::unordered_map<uint64_t, std::shared_ptr<uint8_t[]>> cachedSlices;
    for (uint32_t expert : unique) {
      for (uint32_t r : order) {
        const PackedExpertRegion &region = s.table.regions[r];
        if (!region.sliceBytes) continue;
        if (!anyRangeNeeded(expert, r)) continue;
        const uint64_t key = sliceKey(r, expert);
        if (std::shared_ptr<uint8_t[]> cached = s.consume(key)) {
          cachedSlices.emplace(key, std::move(cached));
          continue;
        }
        if (!prefetch || !prefetch->batch) continue;
        const auto at = prefetch->indexOf.find(key);
        if (at == prefetch->indexOf.end()) continue;
        const size_t index = at->second;
        const size_t task = prefetch->taskOfJob && index < prefetch->taskOfJob->size()
                                ? (*prefetch->taskOfJob)[index]
                                : index;
        if (task < prefetch->batch->claimed()) {
          if (prefetch->batch->ended(task)) {
            if (!prefetch->batch->failed(task) && (*prefetch->slices)[index])
              cachedSlices.emplace(key, (*prefetch->slices)[index]);
          } else {
            pendingPrefetch.emplace(key, index);
          }
        }
      }
    }
    lock.unlock();

    for (uint32_t expert : unique) {
      bool anyRead = false;
      for (uint32_t r : order) {
        const PackedExpertRegion &region = s.table.regions[r];
        if (!region.sliceBytes) continue;
        if (!anyRangeNeeded(expert, r)) continue;
        const uint64_t key = sliceKey(r, expert);
        if (!cachedSlices.count(key) && !pendingPrefetch.count(key))
          anyRead = true;
      }
      if (anyRead) ++stage.readExperts;
      else ++stage.hitExperts;
    }
    for (uint32_t r : order) {
      const PackedExpertRegion &region = s.table.regions[r];
      if (!region.sliceBytes) continue;
      for (uint32_t expert : unique) {
        const uint64_t key = sliceKey(r, expert);
        std::shared_ptr<uint8_t[]> cached;
        if (auto it = cachedSlices.find(key); it != cachedSlices.end())
          cached = it->second;
        size_t prefetchIndex = ~size_t{0};
        if (!cached) {
          if (auto it = pendingPrefetch.find(key); it != pendingPrefetch.end())
            prefetchIndex = it->second;
        }
        for (uint64_t offset = 0; offset < region.sliceBytes;) {
          const uint64_t bytes = pieceNeeded
              ? std::min(pieceBytes, region.sliceBytes - offset)
              : region.sliceBytes;
          if (rangeNeeded(expert, r, offset, bytes)) {
            if (!cached && prefetchIndex == ~size_t{0}) readBytes += bytes;
            jobs.push_back({r, expert, offset, static_cast<uint32_t>(bytes),
                            cached, prefetchIndex});
          }
          offset += bytes;
        }
      }
    }
    // Never let a joined speculative tail serialize the reads exact routing
    // still needs. Demand-read slices claim the readers first, completed
    // prefetch copies follow, and the few in-flight joins run last. The joins
    // can only wait for tasks already taken before the halt, so they cannot
    // deadlock the reader pool.
    std::stable_sort(jobs.begin(), jobs.end(), [](const DirectJob &a, const DirectJob &b) {
      const unsigned rankA = a.cached ? 1u : a.prefetchIndex != ~size_t{0} ? 2u : 0u;
      const unsigned rankB = b.cached ? 1u : b.prefetchIndex != ~size_t{0} ? 2u : 0u;
      return rankA < rankB;
    });
    std::atomic<uint64_t> usefulPrefetchBytes{0};
    std::atomic<uint64_t> usefulPrefetchSlices{0};
    try {
      s.reader->checkUnchanged();
      const auto held = std::make_shared<std::vector<DirectJob>>(std::move(jobs));
      // Group fresh whole-slice reads of one projection of one expert into a
      // single task: the expert-major sidecar layout places them contiguously,
      // so the reader serves the group with one large transfer instead of up
      // to three small ones. Small scattered transfers, not byte volume, cap
      // the drive. Cache copies and prefetch joins stay individual tasks.
      struct DirectTask final {
        std::vector<size_t> jobs;
        bool merged = false;
      };
      std::vector<DirectTask> tasks;
      size_t earlyCount = 0;
      {
        std::unordered_map<uint32_t, std::vector<size_t>> expertGroups;
        std::vector<std::pair<uint32_t, size_t>> singles;
        for (size_t i = 0; i < held->size(); ++i) {
          const DirectJob &job = (*held)[i];
          const bool fresh =
              !job.cached && job.prefetchIndex == ~size_t{0};
          if (fresh) {
            expertGroups[job.expert].push_back(i);
          } else {
            singles.push_back({job.cached ? 1u : 2u, i});
          }
        }
        // Merge-group granularity: the layout decides what is contiguous and
        // the cap keeps one expert's span from serializing on a single
        // reader. Chunks break only at job boundaries, so a cap of a few
        // hundred KiB still reaches the drive's efficient transfer sizes.
        uint64_t mergeCap = uint64_t{2048} << 10;  // v3cap matrix x2: beats 448/896 quality+long+short
        if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_MERGE_KB")) {
          char *end = nullptr;
          const unsigned long parsed = std::strtoul(value, &end, 10);
          if (end != value && *end == '\0' && parsed)
            mergeCap = uint64_t{parsed} << 10;
        }
        for (auto &[expert, members] : expertGroups) {
          std::sort(members.begin(), members.end(), [&](size_t a, size_t b) {
            const DirectJob &ja = (*held)[a];
            const DirectJob &jb = (*held)[b];
            return packedExpertSliceOffset(s.table.regions[ja.region], ja.expert) +
                       ja.sliceOffset <
                   packedExpertSliceOffset(s.table.regions[jb.region], jb.expert) +
                       jb.sliceOffset;
          });
          uint64_t chunkBytes = 0;
          bool open = false;
          bool chunkDown = false;
          const bool progressive = expertProgressiveEnabled();
          const auto isDown = [&](const DirectJob &job) {
            return progressive && job.region >= 2 * kPackedExpertPlanes;
          };
          for (const size_t i : members) {
            const DirectJob &job = (*held)[i];
            if (!open || (chunkBytes && chunkBytes + job.bytes > mergeCap) ||
                isDown(job) != chunkDown) {
              tasks.push_back({{}, true});
              chunkBytes = 0;
              open = true;
              chunkDown = isDown(job);
            }
            tasks.back().jobs.push_back(i);
            chunkBytes += job.bytes;
          }
        }
        // Merged fresh reads run first, then cache copies, then prefetch
        // joins, mirroring the previous whole-batch rank ordering.
        std::stable_sort(singles.begin(), singles.end());
        // Region-progressive ordering: non-down (gate/up) tasks claim the
        // readers first so their bytes land a fraction of the read window
        // ahead of the down projection. Correctness requires the early
        // completion signal to cover every gate/up byte, cache copies and
        // prefetch joins included, so singles partition by region too.
        const bool progressiveOrder = expertProgressiveEnabled();
        const auto jobIsDown = [&](size_t i) {
          return progressiveOrder &&
                 (*held)[i].region >= 2 * kPackedExpertPlanes;
        };
        const auto taskIsDown = [&](const DirectTask &task) {
          return jobIsDown(task.jobs.front());
        };
        std::vector<DirectTask> earlyTasks, lateTasks;
        for (DirectTask &task : tasks) {
          if (taskIsDown(task)) lateTasks.push_back(std::move(task));
          else earlyTasks.push_back(std::move(task));
        }
        std::vector<DirectTask> earlySingles, lateSingles;
        for (const auto &[rank, i] : singles) {
          if (jobIsDown(i)) lateSingles.push_back({{i}, false});
          else earlySingles.push_back({{i}, false});
        }
        tasks.clear();
        for (DirectTask &task : earlyTasks) tasks.push_back(std::move(task));
        for (DirectTask &task : earlySingles) tasks.push_back(std::move(task));
        earlyCount = tasks.size();
        for (DirectTask &task : lateTasks) tasks.push_back(std::move(task));
        for (DirectTask &task : lateSingles) tasks.push_back(std::move(task));
      }
      const auto heldTasks = std::make_shared<std::vector<DirectTask>>(std::move(tasks));
      std::shared_ptr<DirectReadTrace> trace;
      if (expertReadTraceEnabled()) {
        trace = std::make_shared<DirectReadTrace>();
        trace->events_.reserve(held->size());
      }
      const auto readStart = Clock::now();
      const uint64_t demandSequence =
          s.demandSequence.fetch_add(1, std::memory_order_relaxed) + 1;
      const uint32_t timelineLayer = expertTableLayer(s.table.name);
      const uint64_t demandStartUs = expertSsdTraceUs();

      // Zero early tasks: every byte is a down read or there is nothing to
      // read; fire at once so the GPU never waits on a signal that cannot come.
      if (earlyComplete && !earlyCount) {
        earlyComplete();
        earlyComplete = nullptr;
      }
      std::function<void()> fireEarly;
      if (earlyComplete) {
        auto earlyLeft = std::make_shared<std::atomic<size_t>>(earlyCount);
        fireEarly = [earlyFn = std::move(earlyComplete), earlyLeft]() {
          if (earlyLeft->fetch_sub(1, std::memory_order_acq_rel) == 1) earlyFn();
        };
      }
      const std::shared_ptr<SsdReaders::Batch> batch = s.options.readers->runBatch(
          heldTasks->size(), [this, held, heldTasks, &destination, trace, readStart,
                              prefetch, demandSequence, timelineLayer, fireEarly,
                              earlyCount, &usefulPrefetchBytes,
                              &usefulPrefetchSlices](size_t i) {
            // RAII: the early-completion count drops exactly once per early
            // task, even when its read throws.
            const struct EarlyFire final {
              std::function<void()> fn;
              ~EarlyFire() { if (fn) fn(); }
            } earlyFire{fireEarly && i < earlyCount ? std::function<void()>(fireEarly) : nullptr};
            const DirectTask &task = (*heldTasks)[i];
            if (task.merged) {
              // One transfer for the contiguous file cover of the group's
              // slices, then memory-copy the slices to their planes. The
              // layout decides contiguity: tightly interleaved expert-major
              // spans merge whole projections, while scattered layouts fall
              // back to per-slice reads below. Small scattered transfers,
              // not byte volume, cap the drive; the copy is memory-speed.
              struct Part final {
                uint64_t at = 0;
                const DirectJob *job = nullptr;
              };
              std::vector<Part> parts;
              parts.reserve(task.jobs.size());
              for (const size_t j : task.jobs) {
                const DirectJob &job = (*held)[j];
                const PackedExpertRegion &region = impl_->table.regions[job.region];
                std::span<uint8_t> slice = destination(job.expert, job.region);
                if (slice.size() != region.sliceBytes)
                  throw PackedExpertError("a direct expert-slice destination is the wrong size");
                parts.push_back(
                    {packedExpertSliceOffset(region, job.expert) + job.sliceOffset, &job});
              }
              std::sort(parts.begin(), parts.end(),
                        [](const Part &a, const Part &b) { return a.at < b.at; });
              uint64_t runBegin = 0, runEnd = 0;
              const auto flush = [&](size_t lo, size_t hi) {
                const uint64_t bytes = runEnd - runBegin;
                ExpertSsdReadScope ssdScope("demand", timelineLayer, demandSequence, bytes);
                // Zero copy where the run's destinations are contiguous in
                // memory in file order — the expert-major arena's slot spans
                // qualify — so the cover read lands straight in the slots.
                uint8_t *direct = nullptr;
                {
                  uint8_t *expect = nullptr;
                  bool contiguous = true;
                  for (size_t p = lo; p < hi && contiguous; ++p) {
                    const Part &part = parts[p];
                    std::span<uint8_t> slice = destination(part.job->expert, part.job->region);
                    uint8_t *at = slice.data() + part.job->sliceOffset;
                    if (!expect) {
                      direct = at;
                    } else if (at != expect) {
                      contiguous = false;
                      break;
                    }
                    expect = at + part.job->bytes;
                  }
                  if (contiguous && expect && uint64_t(expect - direct) != bytes)
                    contiguous = false;
                  if (!contiguous) direct = nullptr;
                }
                {
                  const uint64_t total = zeroCopyFlushes.load(std::memory_order_relaxed) +
                                         bounceFlushes.load(std::memory_order_relaxed);
                  if (total && total % 4096 == 0)
                    fprintf(stderr, "expert-flush zero-copy-share=%.2f total=%llu\n",
                            double(zeroCopyFlushes.load(std::memory_order_relaxed)) / double(total),
                            (unsigned long long)total);
                }
                if (direct) {
                  zeroCopyFlushes.fetch_add(1, std::memory_order_relaxed);
                  impl_->reader->read(runBegin, {direct, static_cast<size_t>(bytes)});
                  return;
                }
                bounceFlushes.fetch_add(1, std::memory_order_relaxed);
                thread_local std::vector<uint8_t> bounce;
                if (bounce.size() < bytes) bounce.resize(bytes);
                impl_->reader->read(runBegin, {bounce.data(), static_cast<size_t>(bytes)});
                for (size_t p = lo; p < hi; ++p) {
                  const Part &part = parts[p];
                  std::span<uint8_t> slice = destination(part.job->expert, part.job->region);
                  std::memcpy(slice.data() + part.job->sliceOffset,
                              bounce.data() + (part.at - runBegin), part.job->bytes);
                }
              };
              size_t runLo = 0;
              for (size_t p = 0; p < parts.size(); ++p) {
                if (p && parts[p].at != runEnd) {
                  flush(runLo, p);
                  runLo = p;
                }
                if (p == runLo) {
                  runBegin = parts[p].at;
                  runEnd = parts[p].at + parts[p].job->bytes;
                } else {
                  runEnd = std::max(runEnd, parts[p].at + parts[p].job->bytes);
                }
              }
              flush(runLo, parts.size());
              return;
            }
            const DirectJob &job = (*held)[task.jobs.front()];
            const PackedExpertRegion &region = impl_->table.regions[job.region];
            uint64_t traceBegin = 0;
            if (trace) {
              traceBegin = nanosecondsSince(readStart);
              trace->begin();
            }
            std::span<uint8_t> slice = destination(job.expert, job.region);
            if (slice.size() != region.sliceBytes ||
                job.sliceOffset > slice.size() || job.bytes > slice.size() - job.sliceOffset)
              throw PackedExpertError("a direct expert-slice destination is the wrong size");
            std::span<uint8_t> bytes = slice.subspan(static_cast<size_t>(job.sliceOffset),
                                                     job.bytes);
            if (job.cached) {
              usefulPrefetchBytes.fetch_add(job.bytes, std::memory_order_relaxed);
              usefulPrefetchSlices.fetch_add(1, std::memory_order_relaxed);
              std::memcpy(bytes.data(), job.cached.get() + job.sliceOffset,
                          job.bytes);
            } else {
              std::shared_ptr<uint8_t[]> joined;
              const size_t prefetchTask =
                  job.prefetchIndex != ~size_t{0} && prefetch &&
                          prefetch->taskOfJob &&
                          job.prefetchIndex < prefetch->taskOfJob->size()
                      ? (*prefetch->taskOfJob)[job.prefetchIndex]
                      : job.prefetchIndex;
              if (job.prefetchIndex != ~size_t{0} && prefetch &&
                  prefetch->batch &&
                  prefetch->batch->ended(prefetchTask)) {
                // Never spin-wait for an in-flight prefetch piece here: the
                // wait sits inside the demand batch, so every foreground
                // reader idles behind one speculative read's queue position.
                // An unfinished piece is read fresh below instead; a finished
                // one is adopted for free.
                if (!prefetch->batch->failed(prefetchTask) &&
                    (*prefetch->slices)[job.prefetchIndex])
                  joined = (*prefetch->slices)[job.prefetchIndex];
              }
              if (joined) {
                usefulPrefetchBytes.fetch_add(job.bytes, std::memory_order_relaxed);
                usefulPrefetchSlices.fetch_add(1, std::memory_order_relaxed);
                std::memcpy(bytes.data(), joined.get() + job.sliceOffset,
                            job.bytes);
              } else {
                ExpertSsdReadScope ssdScope("demand", timelineLayer,
                                            demandSequence, job.bytes);
                impl_->reader->read(
                    packedExpertSliceOffset(region, job.expert) +
                        job.sliceOffset,
                    bytes);
              }
            }
            if (trace) trace->end(traceBegin, nanosecondsSince(readStart), job.bytes);
          });
      s.options.readers->finish(*batch);
      if (const std::exception_ptr failure = batch->failure())
        std::rethrow_exception(failure);
      s.reader->checkUnchanged();
      if (expertSsdTimelineEnabled())
        fprintf(stderr,
                "expert-ssd-batch kind=demand layer=%u seq=%llu use=%s start-us=%llu end-us=%llu jobs=%zu read-kib=%.1f\n",
                timelineLayer, static_cast<unsigned long long>(demandSequence),
                use == PackedExpertUse::Prefill ? "prefill" : "decode",
                static_cast<unsigned long long>(demandStartUs),
                static_cast<unsigned long long>(expertSsdTraceUs()), held->size(),
                double(readBytes) / 1024.0);
      if (trace)
        printDirectReadTrace(use, stage.uniqueExperts, held->size(), readBytes,
                             nanosecondsSince(readStart), *trace,
                             s.options.readers->readers() + 1);
    } catch (...) {
      lock.lock();
      s.poisoned = true;
      s.failure = "a packed expert read failed";
      s.stats.poisoned = true;
      s.stats.failure = s.failure;
      throw PackedExpertError(s.failure);
    }
    lock.lock();
    s.stats.readBytes += readBytes;
    s.stats.prefetchUsefulBytes += usefulPrefetchBytes.load(std::memory_order_relaxed);
    s.stats.prefetchUsefulSlices += usefulPrefetchSlices.load(std::memory_order_relaxed);
    PackedExpertStats::Use &useStats =
        s.stats.uses[static_cast<uint8_t>(use)];
    ++useStats.stages;
    useStats.requestedExperts += ids.size();
    useStats.uniqueExperts += stage.uniqueExperts;
    useStats.hitExperts += stage.hitExperts;
    useStats.readExperts += stage.readExperts;
  }
  stage.nanoseconds = nanosecondsSince(start);
  if (resultOut) *resultOut = stage;
}

std::shared_ptr<SsdReaders::Batch> PackedExpertStore::startDirectRead(
    std::span<const PackedExpertDirectSlice> slices, unsigned readers) {
  Impl &s = *impl_;
  {
    const std::lock_guard lock(s.mutex);
    if (s.poisoned) throw PackedExpertError(s.failure);
  }
  auto held = std::make_shared<std::vector<PackedExpertDirectSlice>>();
  held->reserve(slices.size());
  for (const PackedExpertDirectSlice &slice : slices) {
    if (slice.expert >= s.table.experts || slice.region >= kPackedExpertRegions)
      throw std::invalid_argument("a direct expert-slice read is past the table");
    const PackedExpertRegion &region = s.table.regions[slice.region];
    if (!region.sliceBytes || slice.destination.empty() ||
        slice.sliceOffset > region.sliceBytes ||
        slice.destination.size() > region.sliceBytes - slice.sliceOffset)
      throw std::invalid_argument("a direct expert-slice destination is the wrong size");
    held->push_back(slice);
  }
  if (!readers) throw std::invalid_argument("a direct expert-slice read needs readers");
  const uint64_t readaheadSequence =
      s.readaheadSequence.fetch_add(1, std::memory_order_relaxed) + 1;
  const uint32_t timelineLayer = expertTableLayer(s.table.name);
  uint64_t readBytes = 0;
  for (const PackedExpertDirectSlice &slice : *held)
    readBytes += slice.destination.size();
  const uint64_t readaheadStartUs = expertSsdTraceUs();
  if (expertSsdTimelineEnabled())
    fprintf(stderr,
            "expert-ssd-batch kind=readahead-start layer=%u seq=%llu start-us=%llu jobs=%zu read-kib=%.1f\n",
            timelineLayer, static_cast<unsigned long long>(readaheadSequence),
            static_cast<unsigned long long>(readaheadStartUs), held->size(),
            double(readBytes) / 1024.0);
  std::shared_ptr<SsdReaders::Batch> batch = s.options.readers->start(
      held->size(),
      [this, held, timelineLayer, readaheadSequence](size_t index) {
        const PackedExpertDirectSlice &slice = (*held)[index];
        const PackedExpertRegion &region = impl_->table.regions[slice.region];
        ExpertSsdReadScope ssdScope("readahead", timelineLayer,
                                    readaheadSequence, slice.destination.size());
        impl_->reader->read(
            packedExpertSliceOffset(region, slice.expert) +
                slice.sliceOffset,
            slice.destination);
      },
      readers,
      [timelineLayer, readaheadSequence, readaheadStartUs, readBytes](const SsdReaders::Batch &) {
        if (!expertSsdTimelineEnabled()) return;
        fprintf(stderr,
                "expert-ssd-batch kind=readahead-complete layer=%u seq=%llu start-us=%llu end-us=%llu read-kib=%.1f\n",
                timelineLayer, static_cast<unsigned long long>(readaheadSequence),
                static_cast<unsigned long long>(readaheadStartUs),
                static_cast<unsigned long long>(expertSsdTraceUs()),
                double(readBytes) / 1024.0);
      });
  {
    const std::lock_guard lock(s.directMutex);
    std::erase_if(s.directBatches, [](const std::weak_ptr<SsdReaders::Batch> &weak) {
      return weak.expired();
    });
    s.directBatches.push_back(batch);
  }
  return batch;
}

void PackedExpertStore::haltDirectRead(SsdReaders::Batch &batch) {
  impl_->options.readers->halt(batch);
}

void PackedExpertStore::resumeDirectRead(
    const std::shared_ptr<SsdReaders::Batch> &batch) {
  impl_->options.readers->resume(batch);
}

void PackedExpertStore::finishDirectRead(SsdReaders::Batch &batch) {
  impl_->options.readers->finish(batch);
}

void PackedExpertStore::stopDirectRead(SsdReaders::Batch &batch) {
  impl_->options.readers->stop(batch);
}

void PackedExpertStore::checkSourceUnchanged() {
  impl_->reader->checkUnchanged();
}

void PackedExpertStore::prefetch(std::span<const uint32_t> ids,
                                 uint64_t expectedEpoch) {
  Impl &s = *impl_;
  if (expectedEpoch != UINT64_MAX &&
      expectedEpoch != s.prefetchEpoch_.load(std::memory_order_acquire))
    return;
  {
    const std::lock_guard lock(s.mutex);
    if (s.poisoned) return; // the next stage reports it
  }
  // Distinct valid ids not wholly cached, then their missing slices, bounded
  // by prefetchSlices.
  std::vector<PrefetchJob> jobs;
  {
    const std::lock_guard lock(s.mutex);
    std::unordered_set<uint32_t> seen;
    const uint64_t bound = s.options.prefetchSlices;
    for (uint32_t id : ids) {
      if (id >= s.table.experts || !seen.insert(id).second) continue;
      if (s.cached(id, false)) continue;
      s.stats.prefetchRequestedExperts += 1;
      s.stats.prefetchRequestedBytes += s.table.expertBytes();
      for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
        const PackedExpertRegion &region = s.table.regions[r];
        if (!region.sliceBytes || region.sliceBytes > s.options.cacheBytes)
          continue;
        if (s.cache.find(sliceKey(r, id)) == s.cache.end())
          jobs.push_back({r, id});
      }
      if (bound && jobs.size() >= bound) break;
    }
  }
  if (jobs.empty()) return;

  // Replace the older hint batch without completing its unread tail. Taken
  // slices finish and remain usable through their state; untaken bytes are
  // lower-ranked speculation and are precisely what saturation should drop.
  std::shared_ptr<PrefetchBatchState> previous;
  {
    const std::lock_guard lock(s.prefetchMutex);
    previous = s.prefetchState;
    s.prefetchState.reset();
  }
  if (previous && previous->batch) {
    // Replacement is not retirement: the already-taken slices may still be
    // exactly what the next token routes. Let those few tasks publish, but
    // drop every untaken speculative tail before starting the fresher order.
    s.options.readers->stop(*previous->batch);
    tracePrefetchBatch(s.table, previous, "replaced");
  }

  auto state = std::make_shared<PrefetchBatchState>();
  state->jobs = std::make_shared<std::vector<PrefetchJob>>(std::move(jobs));
  state->slices = std::make_shared<std::vector<std::shared_ptr<uint8_t[]>>>(
      state->jobs->size());
  for (size_t i = 0; i < state->jobs->size(); ++i) {
    const PrefetchJob &job = (*state->jobs)[i];
    state->indexOf.emplace(sliceKey(job.region, job.expert), i);
  }
  state->parts = std::make_shared<std::vector<PrefetchReadPart>>();
  state->taskOfJob =
      std::make_shared<std::vector<size_t>>(state->jobs->size(), ~size_t{0});
  {
    // Only the physical expert-major span layout can merge slices. A compacted
    // sidecar exposes a logical expanded table whose regions are not physically
    // contiguous; its slices keep the one-read fallback.
    uint64_t spanStride = 0;
    uint64_t spanCover = 0;
    bool expertMajor = true;
    for (const PackedExpertRegion &region : s.table.regions) {
      if (!region.sliceBytes) continue;
      if (!region.expertStride ||
          (spanStride && region.expertStride != spanStride))
        expertMajor = false;
      spanStride = region.expertStride;
      spanCover += region.sliceBytes;
    }
    expertMajor = expertMajor && spanStride && spanCover == spanStride &&
                  expertPrefetchMergeEnabled();
    std::vector<std::pair<uint32_t, std::vector<size_t>>> expertGroups;
    for (size_t i = 0; i < state->jobs->size(); ++i) {
      const PrefetchJob &job = (*state->jobs)[i];
      if (expertGroups.empty() || expertGroups.back().first != job.expert)
        expertGroups.push_back({job.expert, {}});
      expertGroups.back().second.push_back(i);
    }
    for (const auto &[expert, members] : expertGroups) {
      (void)expert;
      std::vector<size_t> ordered = members;
      std::sort(ordered.begin(), ordered.end(), [&](size_t a, size_t b) {
        const PrefetchJob &ja = (*state->jobs)[a];
        const PrefetchJob &jb = (*state->jobs)[b];
        return packedExpertSliceOffset(s.table.regions[ja.region], ja.expert) <
               packedExpertSliceOffset(s.table.regions[jb.region], jb.expert);
      });
      size_t begin = 0;
      while (begin < ordered.size()) {
        size_t end = begin + 1;
        const auto offsetOf = [&](size_t jobIndex) {
          const PrefetchJob &job = (*state->jobs)[jobIndex];
          return packedExpertSliceOffset(s.table.regions[job.region], job.expert);
        };
        uint64_t runEnd = offsetOf(ordered[begin]) +
                          s.table.regions[(*state->jobs)[ordered[begin]].region].sliceBytes;
        if (expertMajor) {
          while (end < ordered.size() && offsetOf(ordered[end]) == runEnd) {
            runEnd += s.table.regions[(*state->jobs)[ordered[end]].region].sliceBytes;
            ++end;
          }
        }
        PrefetchReadPart part;
        part.offset = offsetOf(ordered[begin]);
        part.bytes = runEnd - part.offset;
        part.jobs.assign(ordered.begin() + ptrdiff_t(begin),
                         ordered.begin() + ptrdiff_t(end));
        const size_t task = state->parts->size();
        for (const size_t jobIndex : part.jobs)
          (*state->taskOfJob)[jobIndex] = task;
        state->parts->push_back(std::move(part));
        begin = end;
      }
    }
  }
  try {
    // The batch must not own the state that owns the batch: a shared capture
    // here is a reference cycle, and every retired speculative slice would
    // stay resident forever. The store stops or finishes the batch before it
    // releases the state, so a raw capture cannot be used after destruction.
    PrefetchBatchState *taskState = state.get();
    const uint64_t prefetchSequence =
        s.readaheadSequence.fetch_add(1, std::memory_order_relaxed) + 1;
    const uint32_t timelineLayer = expertTableLayer(s.table.name);
    state->batch = s.options.readers->start(
        state->parts->size(),
        [this, taskState, prefetchSequence, timelineLayer](size_t i) {
          Impl &s = *impl_;
          const PrefetchReadPart &part = (*taskState->parts)[i];
          try {
            ExpertSsdReadScope ssdScope("prefetch", timelineLayer,
                                        prefetchSequence, part.bytes);
            if (part.jobs.size() == 1) {
              const size_t jobIndex = part.jobs.front();
              const PrefetchJob &job = (*taskState->jobs)[jobIndex];
              const PackedExpertRegion &region = s.table.regions[job.region];
              auto bytes = std::make_shared<uint8_t[]>(region.sliceBytes);
              s.reader->read(part.offset,
                             std::span<uint8_t>(bytes.get(), region.sliceBytes));
              (*taskState->slices)[jobIndex] = bytes;
            } else {
              std::vector<RowReader::ReadSpan> spans;
              spans.reserve(part.jobs.size());
              for (const size_t jobIndex : part.jobs) {
                const PrefetchJob &job = (*taskState->jobs)[jobIndex];
                const PackedExpertRegion &region = s.table.regions[job.region];
                const uint64_t at = packedExpertSliceOffset(region, job.expert);
                if (at < part.offset || region.sliceBytes > part.bytes ||
                    at - part.offset > part.bytes - region.sliceBytes)
                  throw PackedExpertError("a merged expert prefetch slice is outside its cover");
                auto bytes = std::make_shared<uint8_t[]>(region.sliceBytes);
                spans.push_back({at, std::span<uint8_t>(bytes.get(), region.sliceBytes)});
                (*taskState->slices)[jobIndex] = bytes;
              }
              s.reader->readSpans(spans);
            }
            taskState->readBytes.fetch_add(part.bytes,
                                           std::memory_order_relaxed);
            taskState->completedSlices.fetch_add(part.jobs.size(),
                                                 std::memory_order_relaxed);
          } catch (...) {
            // A prefetch is a hint: failed slices are dropped, counted, and
            // exact demand remains authoritative.
            const std::lock_guard lock(s.mutex);
            s.stats.prefetchDroppedExperts += part.jobs.size();
            throw;
          }
          const std::lock_guard lock(s.mutex);
          s.stats.prefetchReadBytes += part.bytes;
          for (const size_t jobIndex : part.jobs) {
            const PrefetchJob &job = (*taskState->jobs)[jobIndex];
            if (!taskState->retired.load(std::memory_order_acquire))
              s.insert(job.region, job.expert, (*taskState->slices)[jobIndex]);
            ++s.stats.prefetchReadExperts;
          }
        },
        std::min<unsigned>(s.options.readers->readers(),
                           s.options.prefetchReaders ? s.options.prefetchReaders : 8));
  } catch (...) {
    return; // a prefetch that cannot start is no failure
  }

  bool stale = false;
  {
    const std::lock_guard lock(s.prefetchMutex);
    if (expectedEpoch != UINT64_MAX &&
        expectedEpoch != s.prefetchEpoch_.load(std::memory_order_acquire)) {
      stale = true;
    } else {
      s.prefetchState = state;
    }
  }
  if (stale) {
    state->retired.store(true, std::memory_order_release);
    s.options.readers->stop(*state->batch);
    tracePrefetchBatch(s.table, state, "stale");
  }
}

uint64_t PackedExpertStore::prefetchEpoch() const noexcept {
  return impl_->prefetchEpoch_.load(std::memory_order_acquire);
}

void PackedExpertStore::retirePrefetches() {
  Impl &s = *impl_;
  s.prefetchEpoch_.fetch_add(1, std::memory_order_acq_rel);
  if (expertPrefetchKeepWrongEnabled()) {
    // Exact routing is authoritative, but it is not evidence that every
    // unrouted prediction is worthless: routed experts recur strongly over
    // the next decode steps. Leave the batch installed so exact demand may
    // still join it and the foreground-priority reader pool may resume its
    // unread tail only after demand drains. The next prediction for this
    // layer replaces and bounds it. Since retired is never set, every
    // completed slice publishes into the bounded LRU cache.
    std::shared_ptr<PrefetchBatchState> kept;
    {
      const std::lock_guard lock(s.prefetchMutex);
      kept = s.prefetchState;
    }
    if (kept && kept->batch) {
      // Exact demand has drained by the time retirement runs. Reopen the
      // halted tail behind the foreground-priority queue; the next exact
      // batch can halt it again without ever waiting on an untaken task.
      kept->halted.store(false, std::memory_order_release);
      s.options.readers->resume(kept->batch);
    }
    tracePrefetchBatch(s.table, kept, "kept");
    return;
  }
  std::shared_ptr<PrefetchBatchState> state;
  {
    const std::lock_guard lock(s.prefetchMutex);
    state = s.prefetchState;
    s.prefetchState.reset();
  }
  if (state && state->batch) {
    const bool retain = expertPrefetchRetainEnabled();
    // With retention, let the few slices readers had already taken publish
    // into the bounded LRU cache before the hint is retired. Their SSD cost
    // was already paid; dropping them would only make a later exact routing
    // buy the same bytes again. Without retention, keep the historical
    // memory-bound behavior and suppress those inserts before stopping.
    if (!retain) state->retired.store(true, std::memory_order_release);
    s.options.readers->stop(*state->batch);
    if (retain) state->retired.store(true, std::memory_order_release);
    tracePrefetchBatch(s.table, state, "retired");
  }
  if (!expertPrefetchRetainEnabled()) {
    const std::lock_guard lock(s.mutex);
    s.clearCache();
  }
}

void PackedExpertStore::drainPrefetch() {
  Impl &s = *impl_;
  std::shared_ptr<PrefetchBatchState> state;
  {
    const std::lock_guard lock(s.prefetchMutex);
    state = s.prefetchState;
    s.prefetchState.reset();
  }
  if (state && state->batch) {
    s.options.readers->finish(*state->batch);
    tracePrefetchBatch(s.table, state, "drained");
  }
}

PackedExpertStats PackedExpertStore::stats() const {
  const std::lock_guard lock(impl_->mutex);
  return impl_->stats;
}

} // namespace richengine::model
