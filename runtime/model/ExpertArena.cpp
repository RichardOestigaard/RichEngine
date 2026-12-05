// ExpertArena.cpp: the device side of a block's streamed routed experts.

#include "model/ExpertArena.hpp"
#include "model/ExpertStagingPool.hpp"
#include "engine/memory/MemoryTelemetry.hpp"
#include "AwakeClock.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

#include <cerrno>
#include <sys/mman.h>

namespace richengine::model {
namespace {

constexpr uint32_t kNoSlot = std::numeric_limits<uint32_t>::max();

struct BeladyVictimScoreContext final {
  const float *scores = nullptr;
  uint32_t count = 0;
  const float *useScores = nullptr;
  float useWeight = 0.0F;
};

[[nodiscard]] bool expertChunkMlockEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_MLOCK");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Waterfill chunks are elastic physical memory: pressure releases whole
// materialized chunks at command-free points, while exact demand lazily
// restores them later. Default-on; zero keeps the historical monotonic
// footprint for comparison and rollback.
[[nodiscard]] bool expertWaterfillReleaseEnabled() {
  static const bool enabled = [] {
    const char *value =
        std::getenv("RICHENGINE_QWEN4_EXPERT_WATERFILL_RELEASE");
    return !value || !*value || std::string_view(value) != "0";
  }();
  return enabled;
}

float beladyVictimScore(uint64_t key, const void *opaque) {
  const auto *context = static_cast<const BeladyVictimScoreContext *>(opaque);
  const float temporal =
      key < context->count ? context->scores[static_cast<size_t>(key)] : 0.0F;
  const float use =
      context->useScores && key < context->count
          ? context->useScores[static_cast<size_t>(key)]
          : 0.0F;
  return temporal + context->useWeight * use;
}

float demandUseDecay() {
  static const float decay = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_FREQ_DECAY");
    return value ? static_cast<float>(std::atof(value)) : 0.95F;
  }();
  return decay;
}

float demandUseWeight() {
  static const float weight = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_FREQ_WEIGHT");
    return value ? static_cast<float>(std::atof(value)) : 0.0F;
  }();
  return weight;
}

// Diagnostic split-table override for qwen4exp correctness isolation:
// "hit" publishes the whole batch in the hit table and no misses, "miss"
// keeps the hit table empty and publishes the whole batch as misses. The
// default exact partition is unchanged. The hit form is meaningful only
// with the serialized split gate, which delays the hit pass until the miss
// bytes are complete.
enum class SplitTableMode : uint8_t { Exact, Hit, Miss };

SplitTableMode splitTableMode() {
  static const SplitTableMode mode = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_SPLIT_TABLE_MODE");
    if (!value) return SplitTableMode::Exact;
    const std::string_view mode(value);
    if (mode == "hit") return SplitTableMode::Hit;
    if (mode == "miss") return SplitTableMode::Miss;
    return SplitTableMode::Exact;
  }();
  return mode;
}

uint64_t nanosecondsSince(AwakeClock::time_point start) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      AwakeClock::now() - start)
                      .count());
}

bool expertContentionEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_CONTENTION");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Stage-destination mincore is measurement-only and rides the existing
// qwen4exp stage-trace gate, so production staging has no added syscall.
bool expertStageResidencyEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGE_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

void recordMax(std::atomic<uint64_t> &atomic, uint64_t value) {
  uint64_t observed = atomic.load(std::memory_order_relaxed);
  while (observed < value &&
         !atomic.compare_exchange_weak(observed, value,
                                       std::memory_order_relaxed)) {
  }
}

bool splitTableValidateEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_SPLIT_TABLE_VALIDATE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

bool splitTableTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_SPLIT_TABLE_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// The legacy unified-cache speculative capacity partition. Exact asynchronous
// batches already reserve eight victim-margin slots, so at most that many
// speculative slots can coexist with a capacity-sized exact union. Static
// reserve mode instead uses its physical high-slot count as the budget. The
// environment override remains measurement-only.
uint32_t readaheadSlotLimit() {
  static const uint32_t limit = [] {
    uint32_t slots = 8;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_READAHEAD_SLOTS")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && !*end && parsed)
        slots = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64));
    }
    return slots;
  }();
  return limit;
}

uint64_t tableFingerprint(const uint32_t *table, uint32_t experts) {
  uint64_t hash = 1469598103934665603ull;
  for (uint32_t expert = 0; expert < experts; ++expert) {
    hash ^= table[expert];
    hash *= 1099511628211ull;
  }
  return hash;
}

void printIdList(const char *name, const std::vector<uint32_t> &ids) {
  fprintf(stderr, "%s=[", name);
  for (size_t index = 0; index < ids.size(); ++index)
    fprintf(stderr, "%s%u", index ? "," : "", ids[index]);
  fprintf(stderr, "]");
}

} // namespace

ExpertArena::ExpertArena(metal::MetalBackend &backend,
                         const ExpertSlotPlanes &planes,
                         const PackedExpertTable &table,
                         const ExpertArenaOptions &options)
    : table_(table), planes_(planes), options_(options) {
  if (!options_.experts || table_.experts != options_.experts)
    throw std::invalid_argument("an expert arena's table and options disagree on experts");
  if (!options_.largestBuffer) throw std::invalid_argument("an expert arena needs the largest buffer");
  // The slot planes are the table's per-expert slices, region by region.
  uint64_t slotBytes = 0;
  for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
    for (uint32_t p = 0; p < kPackedExpertPlanes; ++p) {
      const uint64_t slice = table_.regions[z * kPackedExpertPlanes + p].sliceBytes;
      if (planes_[z][p] != slice)
        throw std::invalid_argument("an expert arena's planes are not the table's slices");
      slotBytes += planes_[z][p];
    }
  if (!slotBytes) throw std::invalid_argument("an expert arena has no expert bytes");
  uint32_t slots = options_.slots;
  if (!slots) {
    slots = static_cast<uint32_t>(std::min<uint64_t>(
        options_.bytes / slotBytes, options_.experts));
  }
  slots = std::min(slots, options_.experts);
  if (!slots) throw std::invalid_argument("an expert arena holds no slot");
  uint32_t waterfillInitialSlots = slots;
  if (options_.waterfill) {
    uint64_t initialBytes = options_.waterfillInitialBytes;
    if (!initialBytes)
      initialBytes = std::min(options_.bytes, uint64_t{384} << 20);
    const uint32_t byteSlots = static_cast<uint32_t>(
        std::min<uint64_t>(initialBytes / slotBytes, slots));
    const uint32_t minimumSlots =
        std::min(slots, options_.waterfillMinimumSlots);
    waterfillInitialSlots =
        std::min(slots, std::max(byteSlots, minimumSlots));
  }
  const uint32_t floor =
      options_.waterfill ? waterfillInitialSlots
                         : options_.floor ? options_.floor
                                          : static_cast<uint32_t>(uint64_t{slots} * kExpertFloorShare);
  layout_ = streamedExpertChunkLayout(planes_, slots, floor, 1,
                                      options_.largestBuffer,
                                      options_.elasticChunkBytes
                                          ? options_.elasticChunkBytes
                                          : kExpertElasticChunkBytes);
  // Expert-major memory: one Shared buffer per chunk holding every slot as
  // one contiguous span of the nine region slices in the sidecar's file
  // order, so a whole expert reads straight into its slot with no copy.
  // planeOffset(r) accumulates the slice sizes in ascending region order,
  // exactly the sidecar's compactCursor order; an empty plane's offset is
  // the next region's, which reproduces the plane1-is-meta convention.
  spanBytes_ = slotBytes;
  uint64_t cursor = 0;
  for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
    planeOffsets_[r] = cursor;
    cursor += planes_[r / kPackedExpertPlanes][r % kPackedExpertPlanes];
  }
  if (cursor != spanBytes_)
    throw std::invalid_argument("expert arena plane offsets do not span the slot");
  backend_ = &backend;
  const char *lazyEnv = std::getenv("RICHENGINE_QWEN4_EXPERT_LAZY_CHUNKS");
  const bool lazyChunks = !lazyEnv || lazyEnv[0] != '0';
  chunkMaterialized_.assign(size_t{layout_.chunks}, lazyChunks ? 0 : 1);
  regions_.reserve(size_t{layout_.chunks});
  for (uint32_t c = 0; c < layout_.chunks; ++c) {
    const uint32_t held = layout_.held(c);
    const uint64_t bytes = uint64_t{held} * spanBytes_;
    const std::string label = "expert-chunk-" + std::to_string(c);
    metal::MetalBuffer buffer =
        lazyChunks
            ? backend.reserveBuffer(bytes, metal::BufferStorage::Shared, label)
            : backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
    allocatedBytes_ += buffer.allocatedBytes();
    regions_.push_back(std::move(buffer));
  }
  // The chunk address table: every region entry is the chunk's base plus the
  // plane's offset inside a slot span; the kernels add the uniform span
  // stride per slot, landing on the same bytes the sidecar reads.
  addresses_.assign(size_t{layout_.chunks} * kExpertChunkAddresses, 0);
  for (uint32_t c = 0; c < layout_.chunks; ++c)
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
      for (uint32_t p = 0; p < kPackedExpertPlanes; ++p) {
        const uint32_t r = z * kPackedExpertPlanes + p;
        addresses_[size_t{c} * kExpertChunkAddresses + r] =
            regions_[c].gpuAddress() + planeOffsets_[r];
      }
  chunkAddresses_ = backend.allocateBuffer(
      addresses_.size() * sizeof(uint64_t), metal::BufferStorage::Shared,
      "expert-chunk-addresses");
  allocatedBytes_ += chunkAddresses_.allocatedBytes();
  std::memcpy(chunkAddresses_.contents(), addresses_.data(),
              addresses_.size() * sizeof(uint64_t));
  slotTable_ = backend.allocateBuffer(size_t{table_.experts} * sizeof(uint32_t),
                                      metal::BufferStorage::Shared,
                                      "expert-slot-table");
  allocatedBytes_ += slotTable_.allocatedBytes();
  residencyTable_ = backend.allocateBuffer(
      size_t{table_.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
      "expert-residency-table");
  allocatedBytes_ += residencyTable_.allocatedBytes();
  auto *slotsOut = static_cast<uint32_t *>(slotTable_.contents());
  std::fill(slotsOut, slotsOut + table_.experts, kNoSlot);
  auto *residencyOut = static_cast<uint32_t *>(residencyTable_.contents());
  std::fill(residencyOut, residencyOut + table_.experts, kNoSlot);
  for (uint32_t batch = 0; batch < kMaxSplitTableBatches; ++batch) {
    hitSlotTables_[batch] = backend.allocateBuffer(
        size_t{table_.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
        "expert-hit-slot-table-" + std::to_string(batch));
    allocatedBytes_ += hitSlotTables_[batch].allocatedBytes();
    missSlotTables_[batch] = backend.allocateBuffer(
        size_t{table_.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
        "expert-miss-slot-table-" + std::to_string(batch));
    allocatedBytes_ += missSlotTables_[batch].allocatedBytes();
    missChunkSlotTables_[batch] = backend.allocateBuffer(
        size_t{table_.experts} * sizeof(uint32_t), metal::BufferStorage::Shared,
        "expert-miss-chunk-slot-table-" + std::to_string(batch));
    allocatedBytes_ += missChunkSlotTables_[batch].allocatedBytes();
    auto *chunkOut = static_cast<uint32_t *>(missChunkSlotTables_[batch].contents());
    std::fill(chunkOut, chunkOut + table_.experts, kNoSlot);
    auto *hitsOut = static_cast<uint32_t *>(hitSlotTables_[batch].contents());
    auto *missesOut = static_cast<uint32_t *>(missSlotTables_[batch].contents());
    std::fill(hitsOut, hitsOut + table_.experts, kNoSlot);
    std::fill(missesOut, missesOut + table_.experts, kNoSlot);
  }
  // A nonzero reserve is physical, not proactive: exact demand's recycler
  // covers only the low slots, while readahead owns the high slots. This
  // preserves the asynchronous victim-margin capacity exactly but removes
  // the steady-state need for speculation to evict demand-proven residents
  // merely to find a place. At least one low slot always remains exact.
  const uint32_t reserved =
      std::min(options_.speculativeSlots, slots > 1 ? slots - 1 : 0);
  speculativeFirstSlot_ = layout_.slots - reserved;
  waterfillMinimumSlots_ =
      std::min(speculativeFirstSlot_, options_.waterfillMinimumSlots);
  waterfillActiveSlots_ = options_.waterfill
      ? std::min(waterfillInitialSlots, speculativeFirstSlot_)
      : speculativeFirstSlot_;
  recycler_.emplace(waterfillActiveSlots_);
  speculativeFree_.reserve(reserved);
  for (uint32_t slot = speculativeFirstSlot_; slot < layout_.slots; ++slot)
    speculativeFree_.push_back(slot);
  slotOfExpert_.assign(table_.experts, kNoSlot);
  demandUseScores_.assign(table_.experts, 0.0F);
  expertOfSlot_.assign(layout_.slots, kNoSlot);
  demandProtection_.assign(layout_.slots, 0);
  readaheadResident_.assign(table_.experts, 0);
}

struct ExpertArena::ReadaheadJob final {
  uint32_t expert = 0;
  uint32_t slot = 0;
  uint64_t load = 0;
  std::shared_ptr<PackedExpertStore> store;
  std::vector<PackedExpertDirectSlice> slices;
  std::shared_ptr<SsdReaders::Batch> batch;
  bool retired = false;
};

ExpertArena::~ExpertArena() {
  std::vector<std::shared_ptr<ReadaheadJob>> jobs;
  {
    const std::lock_guard lock(mutex_);
    jobs.reserve(readahead_.size());
    for (const auto &[expert, job] : readahead_) {
      (void)expert;
      jobs.push_back(job);
    }
    readahead_.clear();
  }
  // The tasks write these regions. Stop them before the Metal buffers they
  // name can leave with the arena.
  for (const std::shared_ptr<ReadaheadJob> &job : jobs)
    if (job && job->store && job->batch)
      job->store->stopDirectRead(*job->batch);
}

bool ExpertArena::readaheadAllEnded(const ReadaheadJob &job) noexcept {
  if (!job.batch) return false;
  for (size_t index = 0; index < job.slices.size(); ++index)
    if (!job.batch->ended(index)) return false;
  return true;
}

bool ExpertArena::readaheadWritesEnded(const ReadaheadJob &job) noexcept {
  if (!job.batch) return true;
  if (!job.retired) return readaheadAllEnded(job);
  // halt() lowers taken() to the tasks readers had already taken. Untaken
  // tasks never write; exactly the taken prefix must have ended before the
  // slot may be reused.
  const size_t taken = std::min(job.batch->taken(), job.slices.size());
  for (size_t index = 0; index < taken; ++index)
    if (!job.batch->ended(index)) return false;
  return true;
}

bool ExpertArena::readaheadSucceeded(const ReadaheadJob &job) noexcept {
  if (!readaheadAllEnded(job)) return false;
  for (size_t index = 0; index < job.slices.size(); ++index)
    if (job.batch->failed(index)) return false;
  return true;
}

void ExpertArena::discardReadaheadLocked(ReadaheadJob &job) {
  // The slot was never published. Once every write into it has ended, the
  // partial bytes become unreachable by returning the slot to the recycler.
  if (job.slot >= expertOfSlot_.size() ||
      expertOfSlot_[job.slot] != job.expert)
    return;
  expertOfSlot_[job.slot] = kNoSlot;
  if (job.expert < slotOfExpert_.size() &&
      slotOfExpert_[job.expert] == kNoSlot) {
    if (speculativeFirstSlot_ < layout_.slots &&
        reservedSpeculativeSlot(job.slot))
      releaseReservedSpeculativeSlotLocked(job.slot);
    else
      recycler_->free(job.slot);
  }
}

void ExpertArena::publishResidentLocked(uint32_t expert, uint32_t slot) noexcept {
  if (expert >= slotOfExpert_.size()) return;
  slotOfExpert_[expert] = slot;
  if (residencyTable_.contents())
    static_cast<uint32_t *>(residencyTable_.contents())[expert] = slot;
}

void ExpertArena::publishReadaheadLocked(ReadaheadJob &job) {
  if (job.expert >= slotOfExpert_.size() ||
      job.slot >= expertOfSlot_.size() ||
      expertOfSlot_[job.slot] != job.expert)
    return;
  publishResidentLocked(job.expert, job.slot);
  readaheadResident_[job.expert] = 1;
  // Do not promote unconsumed speculation into ARC's frequent list. It was
  // already inserted as a recent claim; exact demand's first hit is the only
  // event that proves value and may promote it. Keeping wrong predictions cold
  // is what lets them carry no victim cost.
}

void ExpertArena::noteDemandUseLocked(
    std::span<const uint32_t> distinct, uint64_t load) {
  if (demandUseWeight() <= 0.0F || demandUseScores_.empty()) return;
  if (load != demandUseLoad_) {
    const float decay = demandUseDecay();
    if (decay < 1.0F)
      for (float &score : demandUseScores_) score *= decay;
    demandUseLoad_ = load;
  }
  for (const uint32_t expert : distinct)
    if (expert < demandUseScores_.size()) demandUseScores_[expert] += 1.0F;
}

void ExpertArena::clearResidentLocked(uint32_t expert) noexcept {
  if (expert >= slotOfExpert_.size()) return;
  publishResidentLocked(expert, kNoSlot);
  readaheadResident_[expert] = 0;
}

void ExpertArena::setBeladyVictimScores(
    std::shared_ptr<const std::vector<float>> scores, uint32_t scan) {
  const std::lock_guard lock(mutex_);
  beladyVictimScores_ = std::move(scores);
  beladyVictimScan_ = scan;
}

uint32_t ExpertArena::activeDemandSlots() const {
  const std::lock_guard lock(mutex_);
  return recycler_ ? recycler_->size() : 0;
}

ExpertArenaWaterfillStats ExpertArena::waterfillStats() const {
  const std::lock_guard lock(mutex_);
  ExpertArenaWaterfillStats stats;
  stats.activeSlots = recycler_ ? recycler_->size() : 0;
  stats.capacitySlots = speculativeFirstSlot_;
  stats.minimumSlots = waterfillMinimumSlots_;
  stats.growthEvents = waterfillGrowthEvents_;
  stats.grownSlots = waterfillGrownSlots_;
  stats.mandatoryGrownSlots = waterfillMandatoryGrownSlots_;
  stats.frozenSamples = waterfillFrozenSamples_;
  stats.hostAvailableBytes = waterfillHostAvailableBytes_;
  stats.releaseEvents = waterfillReleaseEvents_;
  stats.releasedChunks = waterfillReleasedChunks_;
  stats.releasedBytes = waterfillReleasedBytes_;
  stats.compactionMovedExperts = waterfillCompactionMovedExperts_;
  stats.compactionEvictedExperts = waterfillCompactionEvictedExperts_;
  stats.releaseDeferred = waterfillReleaseDeferred_;
  return stats;
}

void ExpertArena::updateWaterfillLocked(uint32_t requiredSlots,
                                        uint32_t missingSlots) {
  if (!options_.waterfill || !recycler_) return;
  const uint32_t capacity = speculativeFirstSlot_;
  const uint32_t active = recycler_->size();
  if (!capacity) return;

  const uint32_t mandatory = std::min(capacity, requiredSlots);
  const uint32_t minimum = std::min(waterfillMinimumSlots_, capacity);
  uint32_t target = std::max(minimum, mandatory);

  std::optional<uint64_t> available;
  if (options_.hostAvailableMemory) {
    try {
      available = options_.hostAvailableMemory();
    } catch (...) {
      available = std::nullopt;
    }
  }
  if (available) {
    waterfillHostAvailableBytes_ = *available;
    uint64_t freeze = options_.waterfillFreezeAvailableBytes;
    uint64_t full = options_.waterfillFullAvailableBytes;
    if (full <= freeze) full = freeze + 1;
    if (*available <= freeze) {
      ++waterfillFrozenSamples_;
    } else if (*available >= full) {
      target = capacity;
    } else {
      // Linear host-memory waterfill between the minimum safe cache and the
      // tier's capacity. The estimate is hot availability: compression credit
      // and compressor-held bytes are already excluded, while the freeze/full
      // marks still leave headroom against non-compressor paging and foreign
      // allocations; they are deliberately far above the machine reserve.
      const double fraction =
          double(*available - freeze) / double(full - freeze);
      const uint32_t spanning = capacity > minimum ? capacity - minimum : 0;
      target = minimum + static_cast<uint32_t>(double(spanning) * fraction);
    }
  }

  // Opportunistic growth is demand-driven unless proactive mode is enabled.
  // Exact demand too large for the ceiling always grows it, regardless of
  // pressure, because serving correctness outranks cache economics.
  if (!options_.waterfillProactive && !missingSlots && target > active)
    target = active;
  target = std::max(target, mandatory);
  target = std::min(capacity, target);

  if (target < active) {
    // High slots are claimed in ascending order, so unused water is normally
    // a suffix. Retire only that free suffix: recycling a resident would not
    // release its already-materialized chunk and needlessly destroy reuse.
    for (uint32_t slot = active; slot-- > target;) {
      if (slot < expertOfSlot_.size() && expertOfSlot_[slot] != kNoSlot) {
        target = slot + 1;
        break;
      }
    }
  }
  if (target == active) return;

  const uint32_t mandatoryGrowth =
      target > active && mandatory > active ? mandatory - active : 0;
  const bool growth = target > active;
  recycler_->resize(target);
  waterfillActiveSlots_ = target;
  if (growth) {
    ++waterfillGrowthEvents_;
    waterfillGrownSlots_ += target - active;
    waterfillMandatoryGrownSlots_ += mandatoryGrowth;
  }
}

void ExpertArena::ensureChunkMaterializedLocked(uint32_t slot) {
  if (chunkMaterialized_.empty()) return;
  const uint32_t chunk = layout_.chunkOf(slot);
  if (chunkMaterialized_[chunk]) return;
  backend_->restoreMemory(regions_[chunk]);
  if (expertChunkMlockEnabled() &&
      mlock(regions_[chunk].contents(), regions_[chunk].allocatedBytes()) != 0) {
    static bool reported = false;
    if (!reported) {
      reported = true;
      std::fprintf(stderr, "qwen4expert-mlock failed errno=%d\n", errno);
    }
  }
  allocatedBytes_ += regions_[chunk].allocatedBytes();
  if (materializedAccounting_)
    materializedAccounting_->fetch_add(regions_[chunk].allocatedBytes(),
                                       std::memory_order_relaxed);
  for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
    for (uint32_t p = 0; p < kPackedExpertPlanes; ++p) {
      const uint32_t r = z * kPackedExpertPlanes + p;
      addresses_[size_t{chunk} * kExpertChunkAddresses + r] =
          regions_[chunk].gpuAddress() + planeOffsets_[r];
    }
  std::memcpy(static_cast<uint8_t *>(chunkAddresses_.contents()) +
                  size_t{chunk} * kExpertChunkAddresses * sizeof(uint64_t),
              addresses_.data() + size_t{chunk} * kExpertChunkAddresses,
              kExpertChunkAddresses * sizeof(uint64_t));
  chunkMaterialized_[chunk] = 1;
}

bool ExpertArena::chunkEmptyLocked(uint32_t chunk) const noexcept {
  if (chunk >= layout_.chunks) return false;
  const uint32_t first = layout_.first(chunk);
  const uint32_t end = layout_.first(chunk + 1);
  for (uint32_t slot = first; slot < end; ++slot)
    if (slot < expertOfSlot_.size() && expertOfSlot_[slot] != kNoSlot)
      return false;
  return true;
}

uint64_t ExpertArena::releaseEmptyChunkLocked(uint32_t chunk) {
  if (chunk < layout_.floorChunks || chunk >= layout_.chunks ||
      chunk >= chunkMaterialized_.size() || !chunkMaterialized_[chunk] ||
      !chunkEmptyLocked(chunk))
    return 0;
  const uint64_t bytes = regions_[chunk].allocatedBytes();
  if (!bytes) {
    chunkMaterialized_[chunk] = 0;
    return 0;
  }
  if (expertChunkMlockEnabled() && regions_[chunk].contents())
    static_cast<void>(::munlock(regions_[chunk].contents(), bytes));
  try {
    backend_->releaseMemory(regions_[chunk]);
  } catch (...) {
    // A concurrent submission makes the backing unsafe to detach. Compaction
    // state remains correct; the next command-free pass can try again.
    ++waterfillReleaseDeferred_;
    return 0;
  }
  allocatedBytes_ -= bytes;
  if (materializedAccounting_)
    materializedAccounting_->fetch_sub(bytes, std::memory_order_relaxed);
  for (uint32_t r = 0; r < kExpertChunkAddresses; ++r)
    addresses_[size_t{chunk} * kExpertChunkAddresses + r] = 0;
  std::memset(static_cast<uint8_t *>(chunkAddresses_.contents()) +
                  size_t{chunk} * kExpertChunkAddresses * sizeof(uint64_t),
              0, kExpertChunkAddresses * sizeof(uint64_t));
  chunkMaterialized_[chunk] = 0;
  ++waterfillReleaseEvents_;
  ++waterfillReleasedChunks_;
  waterfillReleasedBytes_ += bytes;
  return bytes;
}

uint64_t ExpertArena::releaseEmptyChunksLocked(uint32_t maximumChunks) {
  uint64_t released = 0;
  uint32_t count = 0;
  for (uint32_t chunk = layout_.chunks;
       chunk > layout_.floorChunks && count < maximumChunks;) {
    --chunk;
    const uint64_t bytes = releaseEmptyChunkLocked(chunk);
    if (!bytes) continue;
    released += bytes;
    ++count;
  }
  return released;
}

bool ExpertArena::retireReadaheadAboveLocked(uint32_t firstSlot) {
  // Speculative direct writes own their slots until every taken slice ends.
  // Pressure may discard them, but only after stop() drains the taken prefix;
  // releasing or compacting earlier would write into memory Metal no longer
  // owns. Untaken slices never write.
  for (const auto &[expert, held] : readahead_) {
    (void)expert;
    if (held->slot < firstSlot || !held->batch) continue;
    try {
      held->store->stopDirectRead(*held->batch);
    } catch (...) {
      return false;
    }
    held->retired = true;
  }
  for (auto it = readahead_.begin(); it != readahead_.end();) {
    ReadaheadJob &job = *it->second;
    if (job.slot < firstSlot) {
      ++it;
      continue;
    }
    if (!readaheadWritesEnded(job)) return false;
    discardReadaheadLocked(job);
    it = readahead_.erase(it);
  }
  return true;
}

void ExpertArena::dropSpeculativeAboveLocked(uint32_t firstSlot) {
  // Completed reserve residents are cache only. Exact-demand residents live
  // in the recycler and compactDemandLocked() handles them; reserve slots do
  // not, so pressure explicitly forfeits their speculative bytes here.
  for (uint32_t slot = firstSlot; slot < layout_.slots; ++slot) {
    if (!reservedSpeculativeSlot(slot) || slot >= expertOfSlot_.size())
      continue;
    const uint32_t expert = expertOfSlot_[slot];
    if (expert == kNoSlot || readahead_.count(expert)) continue;
    clearResidentLocked(expert);
    expertOfSlot_[slot] = kNoSlot;
    releaseReservedSpeculativeSlotLocked(slot);
  }
}

bool ExpertArena::demandReadaheadInFlightLocked() const noexcept {
  // Reserved mode keeps direct speculation outside exact-demand slots. The
  // legacy unified experiment can place unresolved writes inside the recycler;
  // compaction cannot move or evict those slots safely, so it defers until
  // exact demand reconciles or retires them.
  for (const auto &[expert, job] : readahead_) {
    (void)expert;
    if (!reservedSpeculativeSlot(job->slot)) return true;
  }
  return false;
}

bool ExpertArena::compactDemandLocked(uint32_t slots) {
  if (!recycler_ || recycler_->size() <= slots) return false;
  // Compact mutates the recycler irrevocably. Materialize every destination
  // chunk first so an allocation failure cannot leave ownership and bytes
  // half-moved; in the common steady state these lower chunks already exist.
  const uint32_t chunksNeeded =
      slots ? layout_.chunkOf(slots - 1) + 1 : 0;
  for (uint32_t chunk = 0; chunk < chunksNeeded; ++chunk)
    if (!chunkMaterialized_[chunk])
      ensureChunkMaterializedLocked(layout_.first(chunk));

  uint64_t movedExperts = 0;
  uint64_t evictedExperts = 0;
  recycler_->compact(
      slots,
      [&](uint32_t slot) {
        if (slot < expertOfSlot_.size()) {
          const uint32_t expert = expertOfSlot_[slot];
          if (expert != kNoSlot) clearResidentLocked(expert);
          expertOfSlot_[slot] = kNoSlot;
        }
        if (slot < demandProtection_.size()) demandProtection_[slot] = 0;
        ++evictedExperts;
      },
      [&](uint32_t from, uint32_t to) {
        const uint32_t expert = from < expertOfSlot_.size()
                                    ? expertOfSlot_[from]
                                    : kNoSlot;
        if (expert == kNoSlot)
          throw std::logic_error("expert compaction moved an empty slot");
        const uint32_t fromChunk = layout_.chunkOf(from);
        const uint32_t fromLocal = from - layout_.first(fromChunk);
        const uint32_t toChunk = layout_.chunkOf(to);
        const uint32_t toLocal = to - layout_.first(toChunk);
        std::memmove(static_cast<uint8_t *>(regions_[toChunk].contents()) +
                         uint64_t{toLocal} * spanBytes_,
                     static_cast<const uint8_t *>(regions_[fromChunk].contents()) +
                         uint64_t{fromLocal} * spanBytes_,
                     static_cast<size_t>(spanBytes_));
        expertOfSlot_[to] = expert;
        expertOfSlot_[from] = kNoSlot;
        publishResidentLocked(expert, to);
        if (to < demandProtection_.size() && from < demandProtection_.size()) {
          demandProtection_[to] = demandProtection_[from];
          demandProtection_[from] = 0;
        }
        ++movedExperts;
      });
  waterfillActiveSlots_ = slots;
  waterfillCompactionMovedExperts_ += movedExperts;
  waterfillCompactionEvictedExperts_ += evictedExperts;
  return true;
}

uint64_t ExpertArena::releaseAboveFloorLocked() {
  if (layout_.chunks <= layout_.floorChunks) return 0;
  if (backend_->commandInFlight()) {
    ++waterfillReleaseDeferred_;
    return 0;
  }
  static_cast<void>(pruneReadaheadLocked());
  if (const uint64_t bytes = releaseEmptyChunksLocked(1)) return bytes;

  uint32_t victim = layout_.chunks;
  for (uint32_t chunk = layout_.chunks; chunk-- > layout_.floorChunks;) {
    if (chunkMaterialized_[chunk]) {
      victim = chunk;
      break;
    }
  }
  if (victim == layout_.chunks) return 0;
  const uint32_t boundary = layout_.first(victim);
  if (!retireReadaheadAboveLocked(boundary)) {
    ++waterfillReleaseDeferred_;
    return 0;
  }
  dropSpeculativeAboveLocked(boundary);
  if (demandReadaheadInFlightLocked()) {
    ++waterfillReleaseDeferred_;
    return 0;
  }
  if (recycler_ && recycler_->size() > boundary)
    compactDemandLocked(boundary);
  return releaseEmptyChunksLocked(1);
}

uint64_t ExpertArena::releaseAboveFloor() {
  if (!options_.waterfill || !expertWaterfillReleaseEnabled()) return 0;
  const std::lock_guard lock(mutex_);
  return releaseAboveFloorLocked();
}

uint64_t ExpertArena::releaseToFloor() {
  if (!options_.waterfill || !expertWaterfillReleaseEnabled()) return 0;
  const std::lock_guard lock(mutex_);
  uint64_t released = 0;
  const uint32_t attempts = layout_.chunks - layout_.floorChunks;
  for (uint32_t attempt = 0; attempt < attempts; ++attempt) {
    const uint64_t bytes = releaseAboveFloorLocked();
    if (!bytes) break;
    released += bytes;
  }
  return released;
}

uint32_t ExpertArena::claimDemandSlotLocked(uint32_t expert, uint64_t load,
                                            bool allowBelady) {
  if (allowBelady && beladyVictimScan_ > 1 && beladyVictimScores_ &&
      !beladyVictimScores_->empty()) {
    // One dense indexed load per scanned candidate. The vector is immutable
    // and the arena mutex owns both this pointer and victim publication, so
    // replacement performs no allocation, sorting, or prediction-table scan.
    BeladyVictimScoreContext context{
        beladyVictimScores_->data(),
        static_cast<uint32_t>(
            std::min<size_t>(beladyVictimScores_->size(), table_.experts)),
        demandUseScores_.data(), demandUseWeight()};
    return recycler_->claimScored(expert, load, false, beladyVictimScan_,
                                  beladyVictimScore, &context);
  }
  return recycler_->claim(expert, load, false);
}

std::optional<uint32_t> ExpertArena::reclaimSpeculativeSlotLocked(uint64_t load) {
  if (speculativeFirstSlot_ < layout_.slots) {
    // Pass zero prefers wrong or never-consumed speculation. Pass one accepts
    // a consumed speculative hit. The latter is bounded to the small static
    // reserve; it can never cascade into the demand-proven low-slot cache.
    for (uint32_t pass = 0; pass < 2; ++pass) {
      for (auto it = speculativeOrder_.begin(); it != speculativeOrder_.end();
           ++it) {
        const uint32_t slot = *it;
        const uint32_t held = slot < expertOfSlot_.size()
                                  ? expertOfSlot_[slot]
                                  : kNoSlot;
        if (held == kNoSlot || held >= readaheadResident_.size() ||
            readahead_.count(held))
          continue;
        if (load && slot < demandProtection_.size() &&
            demandProtection_[slot] == load)
          continue;
        const bool unconsumed = readaheadResident_[held] != 0;
        if (pass == 0 && !unconsumed) continue;
        if (pass == 1 && load) {
          // A correct hit is more valuable than a wrong speculative resident,
          // but discarding it also wastes bytes already read. Migrate lazily
          // only now that reserve replacement is necessary; the victim this
          // migration chooses is the victim exact demand would have needed if
          // the prediction had missed. If migration cannot claim, fall through
          // and discard the reserve copy instead of failing speculation.
          if (migrateSpeculativeHitLocked(held, slot, load)) return slot;
        }
        clearResidentLocked(held);
        expertOfSlot_[slot] = kNoSlot;
        speculativeOrder_.erase(it);
        return slot;
      }
    }
    return std::nullopt;
  }

  const uint32_t slots = static_cast<uint32_t>(expertOfSlot_.size());
  if (!slots) return std::nullopt;
  for (uint32_t n = 0; n < slots; ++n) {
    const uint32_t slot = (readaheadVictimCursor_ + n) % slots;
    const uint32_t held = expertOfSlot_[slot];
    if (held == kNoSlot || held >= readaheadResident_.size() ||
        !readaheadResident_[held] || readahead_.count(held))
      continue;
    recycler_->free(slot);
    clearResidentLocked(held);
    expertOfSlot_[slot] = kNoSlot;
    readaheadVictimCursor_ = (slot + 1) % slots;
    return slot;
  }
  return std::nullopt;
}

std::optional<uint32_t> ExpertArena::claimReservedSpeculativeSlotLocked(uint64_t load) {
  if (speculativeFirstSlot_ >= layout_.slots) return std::nullopt;
  std::optional<uint32_t> slot;
  if (!speculativeFree_.empty()) {
    slot = speculativeFree_.back();
    speculativeFree_.pop_back();
  } else {
    slot = reclaimSpeculativeSlotLocked(load);
  }
  if (slot) speculativeOrder_.push_back(*slot);
  return slot;
}

void ExpertArena::releaseReservedSpeculativeSlotLocked(uint32_t slot) {
  const auto found = std::find(speculativeOrder_.begin(),
                               speculativeOrder_.end(), slot);
  if (found != speculativeOrder_.end()) speculativeOrder_.erase(found);
  if (std::find(speculativeFree_.begin(), speculativeFree_.end(), slot) ==
      speculativeFree_.end())
    speculativeFree_.push_back(slot);
}

void ExpertArena::touchReservedSpeculativeSlotLocked(uint32_t slot) {
  const auto found = std::find(speculativeOrder_.begin(),
                               speculativeOrder_.end(), slot);
  if (found != speculativeOrder_.end()) {
    speculativeOrder_.erase(found);
    speculativeOrder_.push_back(slot);
  }
}

std::optional<uint32_t> ExpertArena::migrateSpeculativeHitLocked(
    uint32_t expert, uint32_t slot, uint64_t load) {
  if (!reservedSpeculativeSlot(slot) || slot >= expertOfSlot_.size() ||
      expertOfSlot_[slot] != expert)
    return std::nullopt;
  uint32_t demandSlot;
  try {
    demandSlot = claimDemandSlotLocked(expert, load, true);
  } catch (...) {
    return std::nullopt;
  }
  const uint32_t evicted = expertOfSlot_[demandSlot];
  if (evicted != kNoSlot) clearResidentLocked(evicted);

  const uint32_t sourceChunk = layout_.chunkOf(slot);
  const uint32_t sourceLocal = slot - layout_.first(sourceChunk);
  const uint32_t demandChunk = layout_.chunkOf(demandSlot);
  const uint32_t demandLocal = demandSlot - layout_.first(demandChunk);
  std::memcpy(static_cast<uint8_t *>(regions_[demandChunk].contents()) +
                  uint64_t{demandLocal} * spanBytes_,
              static_cast<const uint8_t *>(regions_[sourceChunk].contents()) +
                  uint64_t{sourceLocal} * spanBytes_,
              static_cast<size_t>(spanBytes_));
  ensureChunkMaterializedLocked(demandSlot);
  expertOfSlot_[demandSlot] = expert;
  expertOfSlot_[slot] = kNoSlot;
  publishResidentLocked(expert, demandSlot);
  // The caller owns the now-empty reserve slot. In particular lazy
  // replacement immediately reuses it, so it must not also enter the free list.
  const auto found = std::find(speculativeOrder_.begin(),
                               speculativeOrder_.end(), slot);
  if (found != speculativeOrder_.end()) speculativeOrder_.erase(found);
  return demandSlot;
}

uint32_t ExpertArena::pruneReadaheadLocked() {
  uint32_t published = 0;
  for (auto it = readahead_.begin(); it != readahead_.end();) {
    ReadaheadJob &job = *it->second;
    if (job.retired) {
      if (!readaheadWritesEnded(job)) {
        ++it;
        continue;
      }
      discardReadaheadLocked(job);
      it = readahead_.erase(it);
      continue;
    }
    if (!readaheadAllEnded(job)) {
      ++it;
      continue;
    }
    if (readaheadSucceeded(job)) {
      try {
        job.store->checkSourceUnchanged();
        publishReadaheadLocked(job);
        ++published;
      } catch (...) {
        // Exact demand's own read performs the poisoning source check. A
        // speculative batch alone never poisons the store.
        discardReadaheadLocked(job);
      }
    } else {
      discardReadaheadLocked(job);
    }
    it = readahead_.erase(it);
  }
  return published;
}

void ExpertArena::reconcileReadaheadLocked(
    PackedExpertStore &store, std::span<const uint32_t> ids, uint64_t load,
    uint32_t *adoptedOut, uint32_t *publishedOut) {
  // A prediction callback that lost the race to exact routing must not claim
  // or evict slots after demand placement has begun.
  ++readaheadToken_;
  if (publishedOut) *publishedOut += pruneReadaheadLocked();
  else (void)pruneReadaheadLocked();
  if (readahead_.empty()) return;

  std::unordered_set<uint32_t> demanded;
  demanded.reserve(ids.size());
  for (const uint32_t expert : ids) demanded.insert(expert);

  std::vector<std::shared_ptr<ReadaheadJob>> jobs;
  jobs.reserve(readahead_.size());
  for (const auto &[expert, job] : readahead_) {
    (void)expert;
    jobs.push_back(job);
  }

  // Halt wrong predictions before waiting on any of them. Upstream's stage
  // does the same: speculation takes no new pieces once exact routing is
  // known, while demanded pieces may finish ahead of the background queue.
  // The unordered map pass below otherwise waited on wrong experts before it
  // even began finishing a demanded one.
  for (const std::shared_ptr<ReadaheadJob> &held : jobs) {
    ReadaheadJob &job = *held;
    if (!readahead_.count(job.expert) || demanded.count(job.expert) ||
        job.retired)
      continue;
    job.store->haltDirectRead(*job.batch);
    job.retired = true;
  }

  // Adopt demanded predictions in exact-routing order. finish() promotes the
  // remainder of one expert's batch ahead of background speculation; wrong
  // predictions are never finished on the demand path.
  std::unordered_set<uint32_t> adopted;
  adopted.reserve(ids.size());
  for (const uint32_t expert : ids) {
    if (!adopted.insert(expert).second) continue;
    const auto found = readahead_.find(expert);
    if (found == readahead_.end() || found->second->retired) continue;
    ReadaheadJob &job = *found->second;
    if (adoptedOut) ++*adoptedOut;
    try {
      job.store->finishDirectRead(*job.batch);
      job.store->checkSourceUnchanged();
    } catch (...) {
      // A failed or source-invalid prediction is never published. Demand
      // below treats the expert as an ordinary miss and reads it again.
    }
    if (&*job.store == &store && readaheadSucceeded(job)) {
      publishReadaheadLocked(job);
      if (publishedOut) ++*publishedOut;
    } else {
      discardReadaheadLocked(job);
    }
    readahead_.erase(expert);
  }

  // Retired writes whose taken tasks already finished can leave now. Do not
  // wait for the rest yet: exact demand can usually claim enough other slots,
  // and those writes end while demand placement continues.
  if (publishedOut) *publishedOut += pruneReadaheadLocked();
  else (void)pruneReadaheadLocked();

  // Capacity is the exception. Direct-slot speculation owns arena slots,
  // unlike upstream's separate staging places. If unresolved wrong writes plus
  // this exact union cannot fit at once, only then does demand wait for the
  // writes it must reclaim; otherwise stopping them here would serialize the
  // critical path behind speculation that exact routing no longer needs.
  uint32_t unresolvedWrongSlots = 0;
  std::unordered_set<uint32_t> wrongSlots;
  for (const auto &[expert, held] : readahead_) {
    (void)expert;
    if (held->retired && !readaheadWritesEnded(*held) &&
        wrongSlots.insert(held->slot).second)
      ++unresolvedWrongSlots;
  }
  std::unordered_set<uint32_t> distinctDemand;
  distinctDemand.reserve(ids.size());
  for (const uint32_t expert : ids)
    if (expert < table_.experts) distinctDemand.insert(expert);
  if (uint64_t{distinctDemand.size()} + unresolvedWrongSlots > layout_.slots) {
    for (const std::shared_ptr<ReadaheadJob> &held : jobs) {
      ReadaheadJob &job = *held;
      if (!readahead_.count(job.expert) || !job.retired) continue;
      try {
        job.store->stopDirectRead(*job.batch);
      } catch (...) {
      }
    }
    if (publishedOut) *publishedOut += pruneReadaheadLocked();
    else (void)pruneReadaheadLocked();
  }

  // Writes still unresolved stay claimed and are pinned for this exact load,
  // so demand can never overwrite bytes a reader is still writing.
  for (const auto &[expert, job] : readahead_) {
    (void)expert;
    // Pin unresolved writes without promoting them. A wrong prediction must
    // not become frequent merely because exact routing had to avoid its bytes.
    // Reserved slots live outside the exact recycler and are already excluded
    // from its victim walk by construction.
    if (!reservedSpeculativeSlot(job->slot)) recycler_->pin(job->slot, load);
  }
}

uint64_t ExpertArena::prepareReadahead() {
  const std::lock_guard lock(mutex_);
  pruneReadaheadLocked();
  return ++readaheadToken_;
}

bool ExpertArena::startReadahead(std::shared_ptr<PackedExpertStore> store,
                                 std::span<const uint32_t> ids,
                                 uint64_t token,
                                 ExpertArenaReadaheadPlacement *placement) noexcept {
  try {
    if (!store) return false;
    const std::lock_guard lock(mutex_);
    if (token != readaheadToken_) return false;
    pruneReadaheadLocked();
    const uint64_t load = ++readaheadLoad_;
    // Never recycle a slot another prediction is still writing. Completed
    // predictions were published or discarded by prune above; these touches
    // protect only unresolved writes and only for this readahead claim load.
    for (const auto &[expert, job] : readahead_) {
      (void)expert;
      // Pin only. Reordering or promoting unfinished speculation would make
      // wrong reads compete with demand-proven residents in later replacement.
      if (!reservedSpeculativeSlot(job->slot)) recycler_->pin(job->slot, load);
    }

    bool started = false;
    const bool reservedMode = speculativeFirstSlot_ < layout_.slots;
    // Legacy unified mode retains the bounded victim-margin policy. Reserved
    // mode needs no occupancy accounting: the physical high slots themselves
    // are the bound, and exact demand can never claim or be evicted from them.
    uint32_t speculativeSlots = static_cast<uint32_t>(readahead_.size());
    for (const uint8_t resident : readaheadResident_)
      speculativeSlots += resident != 0;
    const uint32_t reservedLimit =
        layout_.slots - speculativeFirstSlot_;
    const uint32_t speculativeBudget =
        reservedMode ? reservedLimit
                     : std::min(layout_.slots, readaheadSlotLimit());
    uint32_t reservedStarts = 0;
    std::unordered_set<uint32_t> seen;
    for (const uint32_t expert : ids) {
      if (expert >= table_.experts || !seen.insert(expert).second) continue;
      if (slotOfExpert_[expert] != kNoSlot || readahead_.count(expert))
        continue;

      uint32_t slot = kNoSlot;
      bool recycledSpeculation = false;
      if (reservedMode) {
        if (reservedStarts >= speculativeBudget) {
          if (placement) ++placement->noSlotTruncations;
          break;
        }
        const bool freeSlot = !speculativeFree_.empty();
        const std::optional<uint32_t> claimed =
            claimReservedSpeculativeSlotLocked(load);
        if (!claimed) {
          if (placement) ++placement->noSlotTruncations;
          break;
        }
        slot = *claimed;
        recycledSpeculation = !freeSlot;
        if (placement) {
          if (freeSlot) ++placement->freeSlotClaims;
          else ++placement->speculativeSlotReuses;
        }
        ++reservedStarts;
      } else {
        if (speculativeSlots >= speculativeBudget) {
          if (placement) ++placement->noSlotTruncations;
          break;
        }
        try {
          // Victim order is explicit where speculation can cheaply prove it:
          // truly free capacity first, then a completed speculative resident
          // exact routing never consumed. Only after those are exhausted may a
          // high-confidence prediction use ARC's ordinary victim margin below.
          if (!recycler_->hasFree()) {
            recycledSpeculation = reclaimSpeculativeSlotLocked().has_value();
            if (placement && recycledSpeculation)
              ++placement->speculativeSlotReuses;
          }
          if (recycler_->hasFree()) {
            if (!recycledSpeculation && placement) ++placement->freeSlotClaims;
            slot = recycler_->claimFree(expert, load, false);
          } else {
            // The asynchronous exact batch already leaves an eight-slot victim
            // margin. Once free and wrong-speculative capacity is exhausted, a
            // high-confidence prediction may use that margin through ARC, but
            // only after every completed wrong speculative slot has been
            // preferred above. The eviction is accounted below from the slot's
            // previous owner; in-flight writes are pinned and cannot be taken.
            slot = claimDemandSlotLocked(expert, load, true);
          }
        } catch (...) {
          // Predictions are opportunistic. Capacity pressure simply truncates
          // the ordered list; exact demand remains authoritative.
          if (placement) ++placement->noSlotTruncations;
          break;
        }
      }
      const uint32_t evicted = expertOfSlot_[slot];
      if (evicted != kNoSlot) {
        if (placement && (evicted >= readaheadResident_.size() ||
                          !readaheadResident_[evicted]))
          ++placement->demandResidentEvictions;
        clearResidentLocked(evicted);
      }
      ensureChunkMaterializedLocked(slot);
      expertOfSlot_[slot] = expert;

      auto job = std::make_shared<ReadaheadJob>();
      job->expert = expert;
      job->slot = slot;
      job->load = load;
      job->store = store;
      const uint32_t chunk = layout_.chunkOf(slot);
      const uint32_t local = slot - layout_.first(chunk);
      std::array<uint32_t, kPackedExpertRegions> order{};
      for (uint32_t r = 0; r < kPackedExpertRegions; ++r) order[r] = r;
      std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return table_.regions[a].sliceBytes > table_.regions[b].sliceBytes;
      });
      for (const uint32_t r : order) {
        const uint64_t sliceBytes = table_.regions[r].sliceBytes;
        if (!sliceBytes) continue;
        uint8_t *destination = static_cast<uint8_t *>(regions_[chunk].contents()) +
                               uint64_t{local} * spanBytes_ + planeOffsets_[r];
        job->slices.push_back(
            {expert, r, {destination, static_cast<size_t>(sliceBytes)}});
      }
      try {
        // Four readers per expert mirror upstream startAhead. Because each
        // expert is its own oldest-first background batch, exact demand can
        // finish only the experts it actually routes.
        job->batch = store->startDirectRead(job->slices, 4);
      } catch (...) {
        discardReadaheadLocked(*job);
        continue;
      }
      readahead_.emplace(expert, std::move(job));
      if (!recycledSpeculation) ++speculativeSlots;
      if (placement) ++placement->startedExperts;
      started = true;
    }
    return started;
  } catch (...) {
    return false;
  }
}

const metal::MetalBuffer &ExpertArena::region(uint32_t chunk, uint32_t,
                                              uint32_t) const {
  // Expert-major memory has one buffer per chunk; callers wanting region
  // slices add planeOffset(z * kPackedExpertPlanes + p) inside a slot span.
  return regions_[chunk];
}

ExpertArenaContentionStats ExpertArena::contentionStats() const noexcept {
  ExpertArenaContentionStats stats;
  stats.slotLookupCalls = slotLookupCalls_.load(std::memory_order_relaxed);
  stats.slotLookupWaitNanoseconds =
      slotLookupWaitNanoseconds_.load(std::memory_order_relaxed);
  stats.slotLookupMaxNanoseconds =
      slotLookupMaxNanoseconds_.load(std::memory_order_relaxed);
  return stats;
}

ExpertArenaPhysicalStats ExpertArena::physicalStats() const noexcept {
  ExpertArenaPhysicalStats stats;
  if (!backend_ || backend_->commandInFlight()) {
    stats.commandInFlight = true;
    physicalCommandInFlightSkips_.fetch_add(1, std::memory_order_relaxed);
    return stats;
  }
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    stats.mutexBusy = true;
    physicalMutexBusySkips_.fetch_add(1, std::memory_order_relaxed);
    return stats;
  }
  for (uint32_t chunk = 0; chunk < layout_.chunks; ++chunk) {
    const bool materialized =
        chunkMaterialized_.empty() || chunkMaterialized_[chunk];
    if (!materialized || chunk >= regions_.size() ||
        !regions_[chunk].contents())
      continue;
    const uint64_t bytes = regions_[chunk].sizeBytes();
    stats.materializedBytes += bytes;
    ++stats.materializedChunks;
    const engine::MemoryResidencySample sample =
        engine::sampleMemoryResidency(regions_[chunk].contents(), bytes);
    if (!sample.valid()) {
      ++stats.failedChunks;
      continue;
    }
    stats.scannedBytes += sample.bytes;
    stats.incoreBytes += sample.incoreBytes;
  }
  stats.samples = physicalSamples_.load(std::memory_order_relaxed) + 1;
  physicalMaterializedBytes_.store(stats.materializedBytes,
                                   std::memory_order_relaxed);
  physicalScannedBytes_.store(stats.scannedBytes, std::memory_order_relaxed);
  physicalIncoreBytes_.store(stats.incoreBytes, std::memory_order_relaxed);
  physicalMaterializedChunks_.store(stats.materializedChunks,
                                    std::memory_order_relaxed);
  physicalFailedChunks_.store(stats.failedChunks, std::memory_order_relaxed);
  physicalSamples_.store(stats.samples, std::memory_order_relaxed);
  return stats;
}

ExpertArenaPhysicalStats ExpertArena::cachedPhysicalStats() const noexcept {
  ExpertArenaPhysicalStats stats;
  stats.materializedBytes =
      physicalMaterializedBytes_.load(std::memory_order_relaxed);
  stats.scannedBytes = physicalScannedBytes_.load(std::memory_order_relaxed);
  stats.incoreBytes = physicalIncoreBytes_.load(std::memory_order_relaxed);
  stats.materializedChunks = static_cast<uint32_t>(
      physicalMaterializedChunks_.load(std::memory_order_relaxed));
  stats.failedChunks = static_cast<uint32_t>(
      physicalFailedChunks_.load(std::memory_order_relaxed));
  stats.samples = physicalSamples_.load(std::memory_order_relaxed);
  stats.commandInFlightSkips =
      physicalCommandInFlightSkips_.load(std::memory_order_relaxed);
  stats.mutexBusySkips =
      physicalMutexBusySkips_.load(std::memory_order_relaxed);
  return stats;
}

uint32_t ExpertArena::slotOf(uint32_t expert) const {
  const bool instrumented = expertContentionEnabled();
  const auto waitStart = instrumented ? AwakeClock::now()
                                      : AwakeClock::time_point{};
  mutex_.lock();
  if (instrumented) {
    const uint64_t wait = nanosecondsSince(waitStart);
    slotLookupCalls_.fetch_add(1, std::memory_order_relaxed);
    slotLookupWaitNanoseconds_.fetch_add(wait, std::memory_order_relaxed);
    recordMax(slotLookupMaxNanoseconds_, wait);
  }
  const std::lock_guard lock(mutex_, std::adopt_lock);
  return expert < slotOfExpert_.size() ? slotOfExpert_[expert] : kNoSlot;
}

void ExpertArena::protectDemand(std::span<const uint32_t> ids, uint64_t load) {
  const std::lock_guard lock(mutex_);
  const uint64_t reserveToken = load | kDemandProtectionTag;
  for (const uint32_t expert : ids) {
    if (expert >= slotOfExpert_.size()) continue;
    const uint32_t held = slotOfExpert_[expert];
    if (held == kNoSlot) continue;
    if (reservedSpeculativeSlot(held)) {
      touchReservedSpeculativeSlotLocked(held);
      if (held < demandProtection_.size())
        demandProtection_[held] = reserveToken;
    } else {
      recycler_->touch(held, load, false);
    }
  }
}

void ExpertArena::sampleStageDestinationResidencyLocked(
    std::span<const uint32_t> slots, ExpertArenaStageTiming &timing) const noexcept {
  if (!expertStageResidencyEnabled()) return;
  for (const uint32_t slot : slots) {
    if (slot == kNoSlot || slot >= layout_.slots) continue;
    const uint32_t chunk = layout_.chunkOf(slot);
    if (chunk >= regions_.size() || !regions_[chunk].contents()) {
      ++timing.stageDestinationErrors;
      continue;
    }
    const uint32_t local = slot - layout_.first(chunk);
    uint8_t *address = static_cast<uint8_t *>(regions_[chunk].contents()) +
                       uint64_t{local} * spanBytes_;
    const engine::MemoryResidencySample sample =
        engine::sampleMemoryResidency(address, spanBytes_);
    ++timing.stageDestinationSlots;
    if (!sample.valid()) {
      ++timing.stageDestinationErrors;
      continue;
    }
    timing.stageDestinationScannedBytes += sample.bytes;
    timing.stageDestinationIncoreBytes += sample.incoreBytes;
  }
}

std::vector<uint32_t> ExpertArena::stage(PackedExpertStore &store,
                                         std::span<const uint32_t> ids,
                                         uint64_t load,
                                         PackedExpertUse use,
                                         ExpertArenaStageTiming *timingOut,
                                         bool currentOnly) {
  const auto stageStart = AwakeClock::now();
  ExpertArenaStageTiming timing{};
  timing.requestedExperts = static_cast<uint32_t>(ids.size());
  const auto mutexWaitStart = AwakeClock::now();
  mutex_.lock();
  timing.mutexWaitNanoseconds = nanosecondsSince(mutexWaitStart);
  const auto mutexHoldStart = AwakeClock::now();
  const std::lock_guard lock(mutex_, std::adopt_lock);
  stageScratch_.begin(table_.experts);
  reconcileReadaheadLocked(store, ids, load, &timing.readaheadAdoptedExperts,
                           &timing.readaheadPublishedExperts);
  std::vector<uint32_t> slots(ids.size(), kNoSlot);
  std::vector<uint32_t> missing;
  std::vector<uint32_t> missingSlots;
  missing.reserve(ids.size());
  // Touch every hit before claiming any miss. Claiming as the ids are first
  // scanned can evict a resident expert that appears later in the same
  // union: it is not pinned yet, even though this load is about to use it.
  // Reserve hits are tracked directly through slotOfExpert_ and the reserve's
  // recency list; they migrate lazily only under reserve replacement pressure.
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint32_t expert = ids[i];
    if (expert >= table_.experts)
      throw std::invalid_argument("an expert id is past the arena's table");
    stageScratch_.markDistinct(expert);
    const uint32_t held = slotOfExpert_[expert];
    if (held != kNoSlot) {
      if (readaheadResident_[expert]) {
        ++timing.readaheadDemandHits;
        readaheadResident_[expert] = 0;
      }
      if (reservedSpeculativeSlot(held)) {
        touchReservedSpeculativeSlotLocked(held);
      } else {
        recycler_->touch(held, load, false);
      }
      slots[i] = held;
      ++timing.residentHits;
      continue;
    }
    if (!stageScratch_.hasMissingIndex(expert)) {
      stageScratch_.setMissingIndex(expert, static_cast<uint32_t>(missing.size()));
      missing.push_back(expert);
      missingSlots.push_back(kNoSlot);
    }
  }
  noteDemandUseLocked(stageScratch_.distinct, load);
  updateWaterfillLocked(static_cast<uint32_t>(stageScratch_.distinct.size()),
                        static_cast<uint32_t>(missing.size()));
  // Correct reserve hits intentionally stay in the reserve until replacement
  // pressure. That uses the reserve as extra residency without the proactive
  // demand victim cost that made earlier reserve replenishment uneconomic.
  for (size_t i = 0; i < missing.size(); ++i) {
    const uint32_t expert = missing[i];
    uint32_t fresh;
    try {
      // Exact demand owns all but the speculative reserve. Once the free
      // list falls to that reserve, ARC chooses a demand victim instead of
      // consuming capacity predictions can use. Speculative residents are
      // pinned for this load, so they are outside ARC's victim walk here.
      fresh = claimDemandSlotLocked(expert, load,
                                    use == PackedExpertUse::Decode);
    } catch (const std::exception &) {
      throw PackedExpertError(
          "the expert arena cannot hold the step's distinct experts");
    }
    // The claim may have evicted the slot's previous expert: it is no
    // longer resident.
    const uint32_t evicted = expertOfSlot_[fresh];
    if (evicted != kNoSlot) clearResidentLocked(evicted);
    ensureChunkMaterializedLocked(fresh);
    expertOfSlot_[fresh] = expert;
    stageScratch_.claim(expert, fresh);
    missingSlots[i] = fresh;
  }
  for (size_t i = 0; i < ids.size(); ++i) {
    if (slots[i] != kNoSlot) continue;
    const uint32_t claimedSlot = stageScratch_.claimed(ids[i]);
    if (claimedSlot == kNoSlot)
      throw std::logic_error("claimed expert lost its arena slot");
    slots[i] = claimedSlot;
  }
  timing.missingExperts = static_cast<uint32_t>(missing.size());
  timing.claimNanoseconds = nanosecondsSince(stageStart);
  if (missing.empty()) {
    if (timingOut) *timingOut = timing;
    return slots;
  }
  // Read every slice straight into its final slot region: chunk c, local
  // slot l, region r's bytes at l * planes[z][p] of the region's Shared
  // buffer. The slots were all claimed above, so no read can evict another
  // expert of this batch. No expert publishes until every read completes; a
  // partial failure therefore never leaves a valid-looking partial expert.
  const uint64_t expertBytes = store.table().expertBytes();
  const auto destination = [&](uint32_t expert,
                               uint32_t r) -> std::span<uint8_t> {
    const uint32_t slot = stageScratch_.claimed(expert);
    if (slot == kNoSlot)
      throw std::logic_error("claimed expert lost its destination slot");
    const uint32_t chunk = layout_.chunkOf(slot);
    const uint32_t local = slot - layout_.first(chunk);
    const uint64_t sliceBytes = table_.regions[r].sliceBytes;
    uint8_t *dst = static_cast<uint8_t *>(regions_[chunk].contents()) +
                   uint64_t{local} * spanBytes_ + planeOffsets_[r];
    return {dst, static_cast<size_t>(sliceBytes)};
  };
  sampleStageDestinationResidencyLocked(missingSlots, timing);
  try {
    const auto storeStart = AwakeClock::now();
    PackedExpertStageResult storeResult;
    store.readDirect(missing, use, destination, &storeResult);
    timing.storeNanoseconds += nanosecondsSince(storeStart);
    timing.storeHitExperts += storeResult.hitExperts;
    timing.storeReadExperts += storeResult.readExperts;
    for (size_t i = 0; i < missing.size(); ++i) {
      publishResidentLocked(missing[i], missingSlots[i]);
      recycler_->touch(missingSlots[i], load, false);
    }
  } catch (...) {
    // No failed expert published. Give every claimed slot back; bytes a
    // partial read wrote there are unreachable once the slot is reused.
    for (size_t j = 0; j < missing.size(); ++j) {
      if (slotOfExpert_[missing[j]] == kNoSlot) {
        recycler_->free(missingSlots[j]);
        expertOfSlot_[missingSlots[j]] = kNoSlot;
      }
      clearResidentLocked(missing[j]);
    }
    throw;
  }
  // Publish the slot table. Multi-round expert passes repeat the whole tile
  // grid for every staged batch, so their table must name exactly the batch
  // being computed. Publishing every resident expert breaks that ownership:
  // an earlier round's tile is recomputed (its final output doubles as the
  // gate scratch on the way) and a later round's tile can be computed before
  // its round. Those recomputations are not bit-stable in the staged tile
  // kernels. Cache-conditional routing instead needs the whole-residency
  // table, which remains the default.
  const auto publishStart = AwakeClock::now();
  auto *table = static_cast<uint32_t *>(slotTable_.contents());
  if (currentOnly) {
    for (uint32_t expert = 0; expert < table_.experts; ++expert)
      table[expert] = kNoSlot;
    for (const uint32_t expert : ids)
      table[expert] = slotOfExpert_[expert];
  } else {
    for (uint32_t expert = 0; expert < table_.experts; ++expert)
      table[expert] = slotOfExpert_[expert];
  }
  timing.publishNanoseconds = nanosecondsSince(publishStart);
  timing.copyBytes = uint64_t{timing.missingExperts} * expertBytes;
  timing.mutexHoldNanoseconds = nanosecondsSince(mutexHoldStart);
  if (timingOut) *timingOut = timing;
  return slots;
}

static bool expertProgressiveArenaEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PROGRESSIVE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

std::vector<uint32_t> ExpertArena::stageSplit(
    PackedExpertStore &store, std::span<const uint32_t> ids, uint64_t load,
    PackedExpertUse use, const std::function<void()> &hitsPublished,
    ExpertArenaStageTiming *timingOut, bool currentOnly, uint32_t tableIndex,
    ExpertStagingPool *stagingPool, uint32_t stagingLayer,
    bool stagingFinalBatch, uint64_t stagingStep,
    const std::function<void()> &chunkPublished,
    const std::function<void()> &earlyPublished) {
  if (tableIndex >= kMaxSplitTableBatches)
    throw std::invalid_argument("an expert split batch is past its tables");
  const auto stageStart = AwakeClock::now();
  ExpertArenaStageTiming timing{};
  timing.requestedExperts = static_cast<uint32_t>(ids.size());
  const auto mutexWaitStart = AwakeClock::now();
  mutex_.lock();
  timing.mutexWaitNanoseconds = nanosecondsSince(mutexWaitStart);
  const auto mutexHoldStart = AwakeClock::now();
  const std::lock_guard lock(mutex_, std::adopt_lock);
  stageScratch_.begin(table_.experts);
  reconcileReadaheadLocked(store, ids, load, &timing.readaheadAdoptedExperts,
                           &timing.readaheadPublishedExperts);
  if (ids.empty()) {
    if (stagingPool) stagingPool->retireLayer(stagingLayer, stagingStep);
    // An overprovisioned asynchronous batch still executes its statically
    // encoded passes. Keep both of its own tables empty so those passes
    // write nothing; earlier batches' tables are not touched.
    auto *emptyHits = static_cast<uint32_t *>(hitSlotTables_[tableIndex].contents());
    auto *emptyMisses = static_cast<uint32_t *>(missSlotTables_[tableIndex].contents());
    auto *emptyFull = static_cast<uint32_t *>(slotTable_.contents());
    std::fill(emptyHits, emptyHits + table_.experts, kNoSlot);
    std::fill(emptyMisses, emptyMisses + table_.experts, kNoSlot);
    if (currentOnly) std::fill(emptyFull, emptyFull + table_.experts, kNoSlot);
    if (chunkPublished) {
      auto *emptyChunk = static_cast<uint32_t *>(missChunkSlotTables_[tableIndex].contents());
      std::fill(emptyChunk, emptyChunk + table_.experts, kNoSlot);
    }
    hitsPublished();
    if (chunkPublished) chunkPublished();
    if (earlyPublished) earlyPublished();
    timing.mutexHoldNanoseconds = nanosecondsSince(mutexHoldStart);
    if (timingOut) *timingOut = timing;
    return {};
  }
  std::vector<uint32_t> slots(ids.size(), kNoSlot);
  std::vector<uint32_t> missing;
  std::vector<uint32_t> missingSlots;
  missing.reserve(ids.size());
  std::vector<std::shared_ptr<ExpertStagingPool::Claim>> stagingClaims;
  // Reserve hits are tracked directly through slotOfExpert_ and the reserve's
  // recency list; they migrate lazily only under reserve replacement pressure.
  for (size_t i = 0; i < ids.size(); ++i) {
    const uint32_t expert = ids[i];
    if (expert >= table_.experts)
      throw std::invalid_argument("an expert id is past the arena's table");
    stageScratch_.markDistinct(expert);
    const uint32_t held = slotOfExpert_[expert];
    if (held != kNoSlot) {
      if (readaheadResident_[expert]) {
        ++timing.readaheadDemandHits;
        readaheadResident_[expert] = 0;
      }
      if (reservedSpeculativeSlot(held)) {
        touchReservedSpeculativeSlotLocked(held);
      } else {
        recycler_->touch(held, load, false);
      }
      slots[i] = held;
      ++timing.residentHits;
      continue;
    }
    if (!stageScratch_.hasMissingIndex(expert)) {
      stageScratch_.setMissingIndex(expert, static_cast<uint32_t>(missing.size()));
      missing.push_back(expert);
      missingSlots.push_back(kNoSlot);
    }
  }
  noteDemandUseLocked(stageScratch_.distinct, load);
  updateWaterfillLocked(static_cast<uint32_t>(stageScratch_.distinct.size()),
                        static_cast<uint32_t>(missing.size()));
  if (stagingPool) {
    // Pin exact-demand staging entries before retiring them. Retirement makes
    // complete entries pruneable, so claiming only after the layer-level halt
    // can lose the bytes to a concurrent pruning admission. Per-expert
    // retirement then halts each untaken tail while the pin is already held;
    // the layer retirement below covers every speculative entry demand did
    // not need.
    stagingClaims.assign(missing.size(), nullptr);
    for (size_t i = 0; i < missing.size(); ++i) {
      stagingClaims[i] = stagingPool->claim(stagingLayer, missing[i]);
      if (stagingClaims[i]) stagingPool->retireExpert(stagingLayer, missing[i]);
    }
    // Exact routing is now authoritative for every entry of this layer. Taken
    // pieces still finish in the background; only untaken tails are halted.
    stagingPool->retireLayer(stagingLayer, stagingStep);
  }
  // Correct reserve hits intentionally stay in the reserve until replacement
  // pressure. That uses the reserve as extra residency without the proactive
  // demand victim cost that made earlier reserve replenishment uneconomic.
  for (size_t i = 0; i < missing.size(); ++i) {
    const uint32_t expert = missing[i];
    uint32_t fresh;
    try {
      // Unresolved speculative writes are pinned for this load. Completed
      // wrong speculation is not: it stays in ARC's cold victim class, so
      // ordinary exact replacement can consume it before demand-proven
      // residents.
      try {
        fresh = claimDemandSlotLocked(expert, load,
                                      use == PackedExpertUse::Decode);
      } catch (const std::exception &) {
        // Capacity is the only reason exact demand may consume a wrong,
        // completed speculative slot. This is not the ordinary victim path:
        // demand residents remain preferred whenever any unpinned one exists.
        if (speculativeFirstSlot_ < layout_.slots ||
            !reclaimSpeculativeSlotLocked(load | kDemandProtectionTag))
          throw;
        ++timing.speculativeVictimReclaims;
        fresh = claimDemandSlotLocked(expert, load,
                                      use == PackedExpertUse::Decode);
      }
    } catch (const std::exception &) {
      throw PackedExpertError(
          "the expert arena cannot hold the step's distinct experts");
    }
    const uint32_t evicted = expertOfSlot_[fresh];
    if (evicted != kNoSlot) clearResidentLocked(evicted);
    ensureChunkMaterializedLocked(fresh);
    expertOfSlot_[fresh] = expert;
    stageScratch_.claim(expert, fresh);
    missingSlots[i] = fresh;
  }
  for (size_t i = 0; i < ids.size(); ++i) {
    if (slots[i] != kNoSlot) continue;
    const uint32_t claimedSlot = stageScratch_.claimed(ids[i]);
    if (claimedSlot == kNoSlot)
      throw std::logic_error("claimed expert lost its arena slot");
    slots[i] = claimedSlot;
  }
  timing.missingExperts = static_cast<uint32_t>(missing.size());
  // Publish the pre-read table. Newly claimed experts are absent from
  // slotOfExpert_ until their bytes complete, while slots evicted by those
  // claims have already been removed. The hits pass therefore sees exactly
  // the experts whose bytes are valid, never a slot being overwritten.
  auto *hitTable = static_cast<uint32_t *>(hitSlotTables_[tableIndex].contents());
  const SplitTableMode tableMode = splitTableMode();
  for (uint32_t expert = 0; expert < table_.experts; ++expert)
    hitTable[expert] = kNoSlot;
  for (const uint32_t expert : ids) {
    if (tableMode == SplitTableMode::Miss) break;
    if (tableMode == SplitTableMode::Hit) {
      const uint32_t held = slotOfExpert_[expert];
      hitTable[expert] = held != kNoSlot ? held
                                          : stageScratch_.claimed(expert);
    } else {
      hitTable[expert] = slotOfExpert_[expert];
    }
  }
  timing.claimNanoseconds = nanosecondsSince(stageStart);
  static const uint32_t roundsConfig = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ROUNDS");
    if (!value || !*value) return 1u;
    const int parsed = atoi(value);
    return parsed > 1 ? static_cast<uint32_t>(parsed) : 1u;
  }();
  hitsPublished();

  // Region-progressive publication: the miss slot assignments are final at
  // claim time, so the table can go out before the bytes. The GPU's events,
  // not the write timing, order every consumer. With the table visible, the
  // miss compaction and gate/up passes only need the early-completion event.
  const bool progressive = earlyPublished != nullptr && !missing.empty() &&
                           expertProgressiveArenaEnabled();
  if (missing.empty() && earlyPublished) earlyPublished();
  if (earlyPublished && !expertProgressiveArenaEnabled()) {
    // Disabled: the graph waits stageReady as before; the event is inert but
    // fire it for uniform signal accounting.
  }
  bool missTableEarly = false;
  if (progressive) {
    const bool splitRoundsPre = roundsConfig >= 2 &&
                                static_cast<bool>(chunkPublished) &&
                                missing.size() >= 4;
    if (!splitRoundsPre) {
      auto *missTableE =
          static_cast<uint32_t *>(missSlotTables_[tableIndex].contents());
      for (uint32_t expert = 0; expert < table_.experts; ++expert)
        missTableE[expert] = kNoSlot;
      if (tableMode == SplitTableMode::Miss) {
        for (size_t i = 0; i < ids.size(); ++i)
          missTableE[ids[i]] = slots[i];
      } else if (tableMode == SplitTableMode::Exact) {
        for (size_t i = 0; i < missing.size(); ++i)
          missTableE[missing[i]] = missingSlots[i];
      }
      missTableEarly = true;
    }
  }
  // The early event means every gate/up byte is valid: SSD reads of non-down
  // regions done (bit 1) and adoption copies drained (bit 2). Whichever side
  // finishes second fires it.
  auto earlyState = std::make_shared<std::atomic<unsigned>>(0);
  const auto tryFireEarly = [earlyState, earlyPublished](unsigned bit) {
    if (!earlyPublished) return;
    const unsigned old = earlyState->fetch_or(bit, std::memory_order_acq_rel);
    if ((old | bit) == 3u && old != 3u) earlyPublished();
  };

  const uint64_t expertBytes = store.table().expertBytes();
  const bool splitRounds = roundsConfig >= 2 && static_cast<bool>(chunkPublished) &&
                           missing.size() >= 4;
  const size_t chunkBoundary = splitRounds ? missing.size() / 2 : 0;
  if (!missing.empty()) {
    const auto destination = [&](uint32_t expert,
                                 uint32_t r) -> std::span<uint8_t> {
      const uint32_t slot = stageScratch_.claimed(expert);
      if (slot == kNoSlot)
        throw std::logic_error("claimed expert lost its destination slot");
      const uint32_t chunk = layout_.chunkOf(slot);
      const uint32_t local = slot - layout_.first(chunk);
      const uint64_t sliceBytes = table_.regions[r].sliceBytes;
      uint8_t *dst = static_cast<uint8_t *>(regions_[chunk].contents()) +
                     uint64_t{local} * spanBytes_ + planeOffsets_[r];
      return {dst, static_cast<size_t>(sliceBytes)};
    };
    sampleStageDestinationResidencyLocked(missingSlots, timing);
    std::vector<std::shared_ptr<ExpertStagingPool::CopyTicket>> copyTickets;
    const auto waitCopyTickets = [&] {
      for (const std::shared_ptr<ExpertStagingPool::CopyTicket> &ticket : copyTickets)
        if (ticket) ticket->wait();
      copyTickets.clear();
    };
    try {
      // Piece-level adoption from the shared staging pool. Retirement has
      // halted every untaken tail. Complete pieces are copied immediately;
      // pieces already claimed by readers are the only speculative work exact
      // demand joins, one piece at a time. Untaken, failed, or untracked
      // pieces remain set in the foreground demand batch. Claims pin their
      // slots until every copy ticket drains.
      std::vector<uint32_t> foregroundMasks(missing.size(), 0);
      for (size_t i = 0; i < missing.size(); ++i)
        for (uint32_t r = 0; r < kPackedExpertRegions; ++r)
          if (table_.regions[r].sliceBytes)
            foregroundMasks[i] |= uint32_t{1} << r;
      uint64_t stagingPieceBytes = 0;
      uint32_t maxPieces = 0;
      std::vector<uint8_t> foregroundPieces;
      size_t foregroundPieceStride = 0;
      const auto foregroundPiece = [&](size_t i, uint32_t region,
                                       uint32_t piece) -> uint8_t & {
        return foregroundPieces[i * foregroundPieceStride +
                                size_t{region} * maxPieces + piece];
      };
      if (stagingPool) {
        stagingPieceBytes = stagingPool->pieceBytes();
        if (!stagingPieceBytes)
          throw PackedExpertError("expert staging has an invalid piece size");
        for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
          const uint64_t sliceBytes = table_.regions[r].sliceBytes;
          if (!sliceBytes) continue;
          const uint32_t pieces = static_cast<uint32_t>(
              (sliceBytes + stagingPieceBytes - 1) / stagingPieceBytes);
          maxPieces = std::max(maxPieces, pieces);
        }
        foregroundPieceStride = size_t{kPackedExpertRegions} * maxPieces;
        foregroundPieces.assign(missing.size() * foregroundPieceStride,
                                uint8_t{1});
        struct ReadingPiece final {
          size_t missingIndex = 0;
          uint32_t expert = 0;
          uint32_t region = 0;
          uint32_t piece = 0;
          std::shared_ptr<ExpertStagingPool::Claim> claim;
        };
        std::vector<ReadingPiece> readingPieces;
        std::vector<ExpertStagingPool::CopyJob> readyCopies;
        static const bool joinReading = [] {
          const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_TAKEOVER_OFF");
          return !value || !*value || std::string_view(value) == "0";
        }();
        const auto queueAdoption = [&](size_t i, uint32_t expert, uint32_t r,
                                       uint32_t piece,
                                       const std::shared_ptr<ExpertStagingPool::Claim> &claim,
                                       std::vector<ExpertStagingPool::CopyJob> &copies,
                                       bool joined) {
          const uint64_t sliceBytes = table_.regions[r].sliceBytes;
          foregroundPiece(i, r, piece) = 0;
          const uint64_t offset = uint64_t{piece} * stagingPieceBytes;
          const uint64_t bytes =
              std::min(stagingPieceBytes, sliceBytes - offset);
          copies.push_back({claim->bytesPiece(r, piece),
                            destination(expert, r).subspan(
                                static_cast<size_t>(offset),
                                static_cast<size_t>(bytes))});
          ++timing.stagingAdoptedPieces;
          timing.stagingAdoptedBytes += bytes;
          if (joined) {
            ++timing.stagingJoinedPieces;
            timing.stagingJoinedBytes += bytes;
          }
        };
        for (size_t i = 0; i < missing.size(); ++i) {
          const uint32_t expert = missing[i];
          const std::shared_ptr<ExpertStagingPool::Claim> &claim =
              stagingClaims[i];
          if (!claim) continue;
          ++timing.stagingPresentExperts;
          for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
            const uint64_t sliceBytes = table_.regions[r].sliceBytes;
            if (!sliceBytes) continue;
            const uint32_t pieces = static_cast<uint32_t>(
                (sliceBytes + stagingPieceBytes - 1) / stagingPieceBytes);
            for (uint32_t piece = 0; piece < pieces; ++piece) {
              using PieceState = ExpertStagingPool::Claim::PieceState;
              const PieceState state = claim->pieceState(r, piece);
              if (state == PieceState::Complete) {
                queueAdoption(i, expert, r, piece, claim, readyCopies, false);
              } else if (joinReading && state == PieceState::Reading) {
                readingPieces.push_back({i, expert, r, piece, claim});
              }
            }
          }
        }
        if (!readyCopies.empty())
          copyTickets.push_back(stagingPool->enqueueCopies(readyCopies));

        // Wait only for pieces already taken before the halt. They run
        // concurrently on the readers, so this is closer to their maximum
        // remaining latency than their sum; no foreground reader is occupied
        // while the control thread waits. Late-successful pieces join the
        // adoption copies, while failures stay foreground demand.
        const auto joinStart = AwakeClock::now();
        std::vector<ExpertStagingPool::CopyJob> joinedCopies;
        for (const ReadingPiece &waiting : readingPieces) {
          waiting.claim->waitPiece(waiting.region, waiting.piece);
          if (!waiting.claim->completePiece(waiting.region, waiting.piece))
            continue;
          queueAdoption(waiting.missingIndex, waiting.expert, waiting.region,
                        waiting.piece, waiting.claim, joinedCopies, true);
        }
        timing.stagingWaitNanoseconds += nanosecondsSince(joinStart);
        if (!joinedCopies.empty())
          copyTickets.push_back(stagingPool->enqueueCopies(joinedCopies));

        for (size_t i = 0; i < missing.size(); ++i) {
          if (!stagingClaims[i]) continue;
          bool completeExpert = true;
          for (uint32_t r = 0; r < kPackedExpertRegions && completeExpert; ++r) {
            const uint64_t sliceBytes = table_.regions[r].sliceBytes;
            if (!sliceBytes) continue;
            const uint32_t pieces = static_cast<uint32_t>(
                (sliceBytes + stagingPieceBytes - 1) / stagingPieceBytes);
            for (uint32_t piece = 0; piece < pieces; ++piece) {
              if (!foregroundPiece(i, r, piece)) continue;
              completeExpert = false;
              break;
            }
          }
          if (completeExpert) ++timing.stagingAdoptedExperts;
        }
      }
      const auto storeStart = AwakeClock::now();
      PackedExpertStageResult storeResult;
      const auto readSpan = [&](std::span<const uint32_t> spanIds) {
        if (stagingPool) {
          const auto neededPiece = [&](uint32_t expert, uint32_t region,
                                       uint64_t offset, uint64_t bytes) {
            (void)bytes;
            if (!stageScratch_.hasMissingIndex(expert)) return true;
            const uint32_t piece =
                static_cast<uint32_t>(offset / stagingPieceBytes);
            return foregroundPiece(stageScratch_.missingAt(expert), region,
                                   piece) != 0;
          };
          store.readDirectPieces(spanIds, use, destination, neededPiece,
                                 stagingPieceBytes, &storeResult,
                                 progressive && !splitRounds
                                     ? std::function<void()>([tryFireEarly] {
                                         tryFireEarly(1);
                                       })
                                     : nullptr);
        } else {
          const auto needed = [&](uint32_t expert, uint32_t region) {
            if (!stageScratch_.hasMissingIndex(expert)) return true;
            return (foregroundMasks[stageScratch_.missingAt(expert)] &
                    (uint32_t{1} << region)) != 0;
          };
          store.readDirectRegions(spanIds, use, destination, needed, &storeResult);
        }
      };
      const auto publishResidents = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; ++i) {
          publishResidentLocked(missing[i], missingSlots[i]);
          recycler_->touch(missingSlots[i], load, false);
        }
      };
      if (splitRounds) {
        // Rounds: the first chunk's bytes complete, publish and signal ahead
        // of the remainder so the GPU's first miss pass overlaps the second
        // chunk's reads. Adoption copies cover both chunks and drain before
        // either publishes; chunk slots are disjoint, so the later writes
        // never race the earlier pass.
        readSpan(std::span<const uint32_t>(missing.data(), chunkBoundary));
        if (!copyTickets.empty()) {
          const auto copyStart = AwakeClock::now();
          waitCopyTickets();
          timing.copyNanoseconds += nanosecondsSince(copyStart);
        }
        publishResidents(0, chunkBoundary);
        auto *chunkTable = static_cast<uint32_t *>(
            missChunkSlotTables_[tableIndex].contents());
        for (uint32_t expert = 0; expert < table_.experts; ++expert)
          chunkTable[expert] = kNoSlot;
        for (size_t i = 0; i < chunkBoundary; ++i)
          chunkTable[missing[i]] = missingSlots[i];
        chunkPublished();
        readSpan(std::span<const uint32_t>(missing.data() + chunkBoundary,
                                           missing.size() - chunkBoundary));
        if (progressive) {
          tryFireEarly(1);
          tryFireEarly(2);
        }
      } else {
        readSpan(std::span<const uint32_t>(missing.data(), missing.size()));
        if (!copyTickets.empty()) {
          const auto copyStart = AwakeClock::now();
          waitCopyTickets();
          timing.copyNanoseconds += nanosecondsSince(copyStart);
        }
        if (progressive) {
          // Without the store-level early callback (no staging pool) bit 1
          // only completes here, with every read done: correct, not early.
          tryFireEarly(1);
          tryFireEarly(2);
        }
      }
      timing.storeNanoseconds += nanosecondsSince(storeStart);
      timing.storeHitExperts += storeResult.hitExperts;
      timing.storeReadExperts += storeResult.readExperts;
      publishResidents(splitRounds ? chunkBoundary : 0, missing.size());
    } catch (...) {
      // Adoption copies target these slots. Drain them before the slots are
      // released for reuse; the copy workers never need the arena mutex.
      waitCopyTickets();
      for (size_t j = 0; j < missing.size(); ++j) {
        if (slotOfExpert_[missing[j]] == kNoSlot) {
          recycler_->free(missingSlots[j]);
          expertOfSlot_[missingSlots[j]] = kNoSlot;
        }
        clearResidentLocked(missing[j]);
      }
      throw;
    }
  }
  // Split batches share one exact union. Entries demanded by a later batch
  // are not pinned yet, so only the final batch may reclaim retired staging.
  if (stagingPool && stagingFinalBatch) stagingPool->pruneRetired();

  // The second pass must not repeat the hits: its table contains only the
  // experts whose bytes this stage has just published. The complete table
  // remains the cache state the next stage and the synchronous path use.
  const auto publishStart = AwakeClock::now();
  auto *missTable = static_cast<uint32_t *>(missSlotTables_[tableIndex].contents());
  auto *fullTable = static_cast<uint32_t *>(slotTable_.contents());
  for (uint32_t expert = 0; expert < table_.experts; ++expert) {
    fullTable[expert] = currentOnly ? kNoSlot : slotOfExpert_[expert];
    if (!missTableEarly) missTable[expert] = kNoSlot;
  }
  if (currentOnly)
    for (const uint32_t expert : ids)
      fullTable[expert] = slotOfExpert_[expert];
  if (tableMode == SplitTableMode::Miss && !missTableEarly) {
    for (const uint32_t expert : ids)
      missTable[expert] = slotOfExpert_[expert];
  } else if (tableMode == SplitTableMode::Exact) {
    if (!missTableEarly)
      for (size_t i = 0; i < missing.size(); ++i) {
        if (splitRounds && i < chunkBoundary) continue;
        missTable[missing[i]] = missingSlots[i];
      }
  }

  if (tableMode == SplitTableMode::Exact &&
      (splitTableValidateEnabled() || splitTableTraceEnabled())) {
    std::unordered_set<uint32_t> batchIds;
    std::unordered_set<uint32_t> missingIds;
    batchIds.reserve(ids.size());
    missingIds.reserve(missing.size());
    for (const uint32_t expert : ids) batchIds.insert(expert);
    for (const uint32_t expert : missing) missingIds.insert(expert);
    uint32_t mismatches = 0;
    if (splitTableValidateEnabled()) {
      for (uint32_t expert = 0; expert < table_.experts; ++expert) {
        const uint32_t hit = hitTable[expert];
        const uint32_t miss = missTable[expert];
        const bool inBatch = batchIds.count(expert) != 0;
        const bool wasMissing = missingIds.count(expert) != 0;
        const uint32_t expected = inBatch ? slotOfExpert_[expert] : kNoSlot;
        const uint32_t expectedHit = inBatch && !wasMissing ? expected : kNoSlot;
        const uint32_t expectedMiss = wasMissing ? expected : kNoSlot;
        if (hit == kNoSlot && miss == kNoSlot && !inBatch) continue;
        if (hit == expectedHit && miss == expectedMiss &&
            (hit == kNoSlot || miss == kNoSlot))
          continue;
        if (++mismatches <= 4)
          fprintf(stderr,
                  "split-table-mismatch table=%s batch=%u expert=%u hit=%u want-hit=%u miss=%u want-miss=%u resident=%u in-batch=%u was-missing=%u\n",
                  table_.name.c_str(), tableIndex, expert, hit, expectedHit,
                  miss, expectedMiss, slotOfExpert_[expert], inBatch ? 1u : 0u,
                  wasMissing ? 1u : 0u);
      }
      if (mismatches)
        fprintf(stderr, "split-table-mismatch-summary table=%s batch=%u mismatches=%u\n",
                table_.name.c_str(), tableIndex, mismatches);
    }
    if (splitTableTraceEnabled()) {
      std::vector<uint32_t> hitIds;
      std::vector<uint32_t> missIds;
      for (const uint32_t expert : ids) {
        if (hitTable[expert] != kNoSlot) hitIds.push_back(expert);
        if (missTable[expert] != kNoSlot) missIds.push_back(expert);
      }
      fprintf(stderr,
              "split-table-trace table=%s batch=%u ids=%zu hash=%llx hit-hash=%llx miss-hash=%llx ",
              table_.name.c_str(), tableIndex, ids.size(),
              static_cast<unsigned long long>(
                  tableFingerprint(fullTable, table_.experts)),
              static_cast<unsigned long long>(
                  tableFingerprint(hitTable, table_.experts)),
              static_cast<unsigned long long>(
                  tableFingerprint(missTable, table_.experts)));
      printIdList("hits", hitIds);
      fprintf(stderr, " ");
      printIdList("misses", missIds);
      fprintf(stderr, "\n");
    }
  }
  if (chunkPublished && !splitRounds) {
    auto *chunkTable = static_cast<uint32_t *>(missChunkSlotTables_[tableIndex].contents());
    for (uint32_t expert = 0; expert < table_.experts; ++expert)
      chunkTable[expert] = kNoSlot;
    chunkPublished();
  }
  timing.publishNanoseconds = nanosecondsSince(publishStart);
  timing.copyBytes = uint64_t{timing.missingExperts} * expertBytes;
  timing.mutexHoldNanoseconds = nanosecondsSince(mutexHoldStart);
  if (timingOut) *timingOut = timing;
  return slots;
}

} // namespace richengine::model
