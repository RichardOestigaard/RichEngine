#include "model/ExpertStagingPool.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace richengine::model {

struct ExpertStagingPool::Entry final {
  uint32_t layer = 0;
  uint32_t expert = 0;
  uint32_t slot = 0;
  std::shared_ptr<PackedExpertStore> store;
  std::shared_ptr<SsdReaders::Batch> batch;
  std::unordered_map<uint64_t, int> taskOfPiece;
  std::array<uint64_t, kPackedExpertRegions> offsets{};
  std::array<uint64_t, kPackedExpertRegions> sizes{};
  std::atomic<uint32_t> pins{0};
  uint8_t *storageBase = nullptr;
  uint64_t pieceBytes = 0;
  // Zero is the legacy unscoped same-step generation. Nonzero values are the
  // decode-step number whose exact routing may retire this horizon entry.
  uint64_t targetStep = 0;
  bool retired = false;
  bool halted = false;
};

ExpertStagingPool::CopyTicket::CopyTicket(size_t count) : remaining_(count) {}

ExpertStagingPool::CopyTicket::~CopyTicket() { wait(); }

void ExpertStagingPool::CopyTicket::wait() {
  std::unique_lock lock(mutex_);
  changed_.wait(lock, [&] {
    return remaining_.load(std::memory_order_acquire) == 0;
  });
}

void ExpertStagingPool::CopyTicket::finishOne() noexcept {
  const size_t remaining =
      remaining_.fetch_sub(1, std::memory_order_acq_rel) - 1;
  {
    // Every finisher enters the ticket mutex after its memcpy. A waiter
    // therefore synchronizes with every copy, not merely the final one.
    const std::lock_guard lock(mutex_);
  }
  if (!remaining) changed_.notify_all();
}

ExpertStagingPool::Claim::Claim(std::shared_ptr<Entry> entry)
    : entry_(std::move(entry)) {
  entry_->pins.fetch_add(1, std::memory_order_acq_rel);
}

ExpertStagingPool::Claim::~Claim() {
  entry_->pins.fetch_sub(1, std::memory_order_acq_rel);
}

uint32_t ExpertStagingPool::Claim::pieceCount(uint32_t region) const noexcept {
  if (!entry_ || region >= kPackedExpertRegions || !entry_->sizes[region] ||
      !entry_->pieceBytes)
    return 0;
  return static_cast<uint32_t>((entry_->sizes[region] + entry_->pieceBytes - 1) /
                               entry_->pieceBytes);
}

bool ExpertStagingPool::Claim::completePiece(uint32_t region,
                                             uint32_t piece) const noexcept {
  if (!entry_ || region >= kPackedExpertRegions || !entry_->batch ||
      piece >= pieceCount(region))
    return false;
  const auto task = entry_->taskOfPiece.find(pieceKey(region, piece));
  if (task == entry_->taskOfPiece.end() || task->second < 0) return false;
  const size_t index = static_cast<size_t>(task->second);
  return entry_->batch->ended(index) && !entry_->batch->failed(index);
}

bool ExpertStagingPool::Claim::complete(uint32_t region) const noexcept {
  const uint32_t pieces = pieceCount(region);
  if (!pieces) return false;
  for (uint32_t piece = 0; piece < pieces; ++piece)
    if (!completePiece(region, piece)) return false;
  return true;
}

ExpertStagingPool::Claim::PieceState ExpertStagingPool::Claim::pieceState(
    uint32_t region, uint32_t piece) const noexcept {
  if (!entry_ || region >= kPackedExpertRegions || !entry_->batch ||
      piece >= pieceCount(region))
    return PieceState::Untracked;
  const auto task = entry_->taskOfPiece.find(pieceKey(region, piece));
  if (task == entry_->taskOfPiece.end() || task->second < 0)
    return PieceState::Untracked;
  const size_t index = static_cast<size_t>(task->second);
  if (entry_->batch->ended(index))
    return entry_->batch->failed(index) ? PieceState::Failed
                                        : PieceState::Complete;
  return index < entry_->batch->claimed() ? PieceState::Reading
                                          : PieceState::Untaken;
}

void ExpertStagingPool::Claim::waitPiece(uint32_t region,
                                         uint32_t piece) const noexcept {
  try {
    if (!entry_ || region >= kPackedExpertRegions || !entry_->batch ||
        piece >= pieceCount(region))
      return;
    const auto task = entry_->taskOfPiece.find(pieceKey(region, piece));
    if (task == entry_->taskOfPiece.end() || task->second < 0) return;
    const size_t index = static_cast<size_t>(task->second);
    if (!entry_->batch->ended(index) && index < entry_->batch->claimed())
      entry_->batch->waitEnded(index);
  } catch (...) {
  }
}

std::span<const uint8_t> ExpertStagingPool::Claim::bytesPiece(
    uint32_t region, uint32_t piece) const noexcept {
  if (!entry_ || region >= kPackedExpertRegions || !entry_->pieceBytes ||
      piece >= pieceCount(region))
    return {};
  const uint64_t offset = uint64_t{piece} * entry_->pieceBytes;
  const uint64_t bytes =
      std::min(entry_->pieceBytes, entry_->sizes[region] - offset);
  const Entry &entry = *entry_;
  return {reinterpret_cast<const uint8_t *>(entry.storageBase) +
              entry.offsets[region] + offset,
          static_cast<size_t>(bytes)};
}

std::span<const uint8_t> ExpertStagingPool::Claim::bytes(
    uint32_t region) const noexcept {
  if (!entry_ || region >= kPackedExpertRegions || !entry_->sizes[region])
    return {};
  // The pool storage is stable for the pool's lifetime, and the claim pin
  // prevents this slot's reassignment while the claim exists.
  const Entry &entry = *entry_;
  return {reinterpret_cast<const uint8_t *>(entry.storageBase) +
              entry.offsets[region],
          static_cast<size_t>(entry.sizes[region])};
}

ExpertStagingPool::ExpertStagingPool(
    const std::array<uint64_t, kPackedExpertRegions> &regionBytes,
    Options options)
    : regionBytes_(regionBytes), options_(options) {
  uint64_t cursor = 0;
  constexpr uint64_t alignment = 256;
  for (uint32_t r = 0; r < kPackedExpertRegions; ++r) {
    cursor = (cursor + alignment - 1) / alignment * alignment;
    if (!regionBytes_[r]) {
      regionOffsets_[r] = 0;
      continue;
    }
    regionOffsets_[r] = cursor;
    cursor += regionBytes_[r];
  }
  slotStride_ = (cursor + alignment - 1) / alignment * alignment;
  if (!slotStride_)
    throw std::invalid_argument("an expert staging pool needs nonzero regions");
  if (!options_.bytes)
    throw std::invalid_argument("an expert staging pool needs a byte budget");
  if (!options_.pieceBytes || options_.pieceBytes > UINT32_MAX)
    throw std::invalid_argument("an expert staging pool piece size is invalid");
  const uint64_t fit = options_.bytes / slotStride_;
  capacity_ = static_cast<uint32_t>(
      std::min<uint64_t>(fit, options_.maximumSlots));
  if (!capacity_)
    throw std::invalid_argument(
        "an expert staging pool's byte budget holds no expert");
  storage_ = std::make_unique<uint8_t[]>(slotStride_ * capacity_);
  freeSlots_.reserve(capacity_);
  for (uint32_t slot = 0; slot < capacity_; ++slot)
    freeSlots_.push_back(capacity_ - 1 - slot);
  for (uint32_t r = 0; r < kPackedExpertRegions; ++r) regionOrder_[r] = r;
  std::sort(regionOrder_.begin(), regionOrder_.end(), [&](uint32_t a, uint32_t b) {
    return regionBytes_[a] > regionBytes_[b];
  });
  const uint32_t workers = std::max<uint32_t>(1, options_.copyWorkers);
  copyWorkers_.reserve(workers);
  for (uint32_t worker = 0; worker < workers; ++worker)
    copyWorkers_.emplace_back([this] { copyMain(); });
}

ExpertStagingPool::~ExpertStagingPool() {
  std::vector<EntryPtr> entries;
  {
    const std::lock_guard lock(mutex_);
    entries.reserve(entries_.size());
    for (const auto &[unused, entry] : entries_) {
      (void)unused;
      entries.push_back(entry);
    }
    entries_.clear();
  }
  for (const EntryPtr &entry : entries) {
    if (!entry || !entry->batch || !entry->store) continue;
    try {
      entry->store->stopDirectRead(*entry->batch);
    } catch (...) {
    }
  }
  {
    const std::lock_guard lock(copyMutex_);
    copyStopping_ = true;
  }
  copyWake_.notify_all();
  for (std::thread &worker : copyWorkers_)
    if (worker.joinable()) worker.join();
}

bool ExpertStagingPool::writesEnded(const Entry &entry) noexcept {
  if (!entry.batch) return true;
  const size_t claimed = entry.batch->claimed();
  const size_t count = entry.taskOfPiece.size();
  const size_t bound = std::min(claimed, count);
  for (size_t task = 0; task < bound; ++task)
    if (!entry.batch->ended(task)) return false;
  return true;
}

namespace {
// Experiment: instead of retiring horizon entries when their target step's
// exact demand passes, keep them as a churn L2 — expert bytes are static, so
// a completed entry stays valid for later steps' reuse until capacity
// eviction. Off by default.
[[nodiscard]] bool stagingPersistenceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGING_PERSIST");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}
} // namespace

void ExpertStagingPool::pruneLocked() noexcept {
  for (auto it = entries_.begin(); it != entries_.end();) {
    Entry &entry = *it->second;
    if (!entry.retired || entry.pins.load(std::memory_order_acquire) ||
        !writesEnded(entry)) {
      ++it;
      continue;
    }
    freeSlots_.push_back(entry.slot);
    it = entries_.erase(it);
  }
}

uint32_t ExpertStagingPool::start(
    uint32_t layer, std::shared_ptr<PackedExpertStore> store,
    std::span<const uint32_t> ids, uint64_t expectedEpoch,
    uint64_t targetStep, std::vector<uint32_t> *startedOut) noexcept {
  if (!store || ids.empty()) return 0;
  uint32_t started = 0;
  try {
    const std::lock_guard lock(mutex_);
    if (expectedEpoch != UINT64_MAX &&
        layerEpochs_[layer] != expectedEpoch)
      return 0;
    if (targetStep) {
      const auto retiredAt = layerSteps_.find(layer);
      if (retiredAt != layerSteps_.end() && retiredAt->second >= targetStep)
        return 0;
    }
    pruneLocked();
    std::unordered_set<uint32_t> local;
    for (const uint32_t expert : ids) {
      if (!local.insert(expert).second) continue;
      const uint64_t entryKey = key(layer, expert);
      const auto existing = entries_.find(entryKey);
      if (existing != entries_.end()) {
        // Immediate horizon launches can re-predict an expert before the
        // current step's retirement. Renewing its target preserves the bytes
        // for the later step instead of discarding and rereading them.
        Entry &entry = *existing->second;
        if (targetStep && entry.targetStep && !entry.retired &&
            entry.targetStep < targetStep)
          entry.targetStep = targetStep;
        continue;
      }
      if (freeSlots_.empty()) {
        pruneLocked();
        if (freeSlots_.empty() && stagingPersistenceEnabled()) {
          // Capacity eviction of the stalest unpinned completed entry.
          for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            Entry &victim = *it->second;
            if (victim.pins.load(std::memory_order_acquire) ||
                !writesEnded(victim))
              continue;
            if (victim.batch && victim.store && !victim.halted) {
              try { victim.store->haltDirectRead(*victim.batch); } catch (...) {}
              victim.halted = true;
            }
            freeSlots_.push_back(victim.slot);
            entries_.erase(it);
            break;
          }
        }
        if (freeSlots_.empty()) break;
      }
      const uint32_t slot = freeSlots_.back();
      freeSlots_.pop_back();

      auto entry = std::make_shared<Entry>();
      entry->layer = layer;
      entry->expert = expert;
      entry->slot = slot;
      entry->store = store;
      entry->targetStep = targetStep;
      entry->pieceBytes = options_.pieceBytes;
      entry->offsets = regionOffsets_;
      entry->sizes = regionBytes_;
      uint8_t *base = storage_.get() + uint64_t{slot} * slotStride_;
      entry->storageBase = base;
      std::vector<PackedExpertDirectSlice> slices;
      bool fits = true;
      for (const uint32_t region : regionOrder_) {
        const uint64_t bytes = store->table().regions[region].sliceBytes;
        if (bytes > regionBytes_[region]) {
          fits = false;
          break;
        }
        if (!bytes) {
          entry->sizes[region] = 0;
          continue;
        }
        entry->sizes[region] = bytes;
        for (uint64_t offset = 0, piece = 0; offset < bytes;
             offset += options_.pieceBytes, ++piece) {
          const uint64_t pieceBytes =
              std::min(options_.pieceBytes, bytes - offset);
          entry->taskOfPiece.emplace(pieceKey(region, static_cast<uint32_t>(piece)),
                                     static_cast<int>(slices.size()));
          slices.push_back({expert, region,
                            {base + regionOffsets_[region] + offset,
                             static_cast<size_t>(pieceBytes)},
                            offset});
        }
      }
      if (!fits) {
        freeSlots_.push_back(slot);
        continue;
      }
      try {
        entries_.emplace(entryKey, entry);
      } catch (...) {
        freeSlots_.push_back(slot);
        continue;
      }
      try {
        entry->batch = store->startDirectRead(slices, options_.readReaders);
      } catch (...) {
        entries_.erase(entryKey);
        freeSlots_.push_back(slot);
        continue;
      }
      ++started;
      if (startedOut) startedOut->push_back(expert);
    }
  } catch (...) {
  }
  return started;
}

uint32_t ExpertStagingPool::freeCapacity() noexcept {
  try {
    const std::lock_guard lock(mutex_);
    pruneLocked();
    return static_cast<uint32_t>(freeSlots_.size());
  } catch (...) {
    return 0;
  }
}

void ExpertStagingPool::retireExpert(uint32_t layer, uint32_t expert) noexcept {
  try {
    const std::lock_guard lock(mutex_);
    const auto found = entries_.find(key(layer, expert));
    if (found == entries_.end()) return;
    Entry &entry = *found->second;
    entry.retired = true;
    if (!entry.halted && entry.batch && entry.store) {
      try {
        entry.store->haltDirectRead(*entry.batch);
      } catch (...) {
      }
      entry.halted = true;
    }
  } catch (...) {
  }
}

bool ExpertStagingPool::setTargetStep(uint32_t layer, uint32_t expert,
                                      uint64_t targetStep) noexcept {
  try {
    const std::lock_guard lock(mutex_);
    const auto found = entries_.find(key(layer, expert));
    if (found == entries_.end()) return false;
    Entry &entry = *found->second;
    if (entry.retired) return false;
    entry.targetStep = targetStep;
    return true;
  } catch (...) {
    return false;
  }
}

uint32_t ExpertStagingPool::retarget(
    uint32_t layer, std::span<const uint32_t> ids,
    uint64_t targetStep) noexcept {
  if (!targetStep || ids.empty()) return 0;
  uint32_t retargeted = 0;
  try {
    const std::lock_guard lock(mutex_);
    const auto retiredAt = layerSteps_.find(layer);
    if (retiredAt != layerSteps_.end() && retiredAt->second >= targetStep)
      return 0;
    for (const uint32_t expert : ids) {
      const auto found = entries_.find(key(layer, expert));
      if (found == entries_.end()) continue;
      Entry &entry = *found->second;
      // Retired entries may be incomplete because retirement halted their
      // tails. They are left for pruning rather than silently resurrected;
      // only still-live speculation can carry its target forward.
      if (entry.retired || !entry.targetStep || entry.targetStep >= targetStep)
        continue;
      entry.targetStep = targetStep;
      ++retargeted;
    }
  } catch (...) {
  }
  return retargeted;
}

uint64_t ExpertStagingPool::layerEpoch(uint32_t layer) noexcept {
  try {
    const std::lock_guard lock(mutex_);
    return layerEpochs_[layer];
  } catch (...) {
    return 0;
  }
}

void ExpertStagingPool::retireLayer(uint32_t layer, uint64_t exactStep) noexcept {
  try {
    const std::lock_guard lock(mutex_);
    ++layerEpochs_[layer];
    if (exactStep) {
      uint64_t &retiredStep = layerSteps_[layer];
      retiredStep = std::max(retiredStep, exactStep);
    }
    for (const auto &[unused, held] : entries_) {
      (void)unused;
      Entry &entry = *held;
      if (entry.layer != layer) continue;
      // Step zero is the legacy unscoped retirement. A real exact-step
      // retirement leaves later-targeted horizon entries live; targetStep 0
      // remains the legacy same-step generation and always retires.
      if (exactStep && entry.targetStep > exactStep) continue;
      if (stagingPersistenceEnabled() && !entry.retired)
        continue; // persistent L2: entries leave only through capacity eviction
      entry.retired = true;
      if (!entry.halted && entry.batch && entry.store) {
        try {
          entry.store->haltDirectRead(*entry.batch);
        } catch (...) {
        }
        entry.halted = true;
      }
    }
  } catch (...) {
  }
}

void ExpertStagingPool::pruneRetired() noexcept {
  try {
    const std::lock_guard lock(mutex_);
    pruneLocked();
  } catch (...) {
  }
}

std::shared_ptr<ExpertStagingPool::Claim> ExpertStagingPool::claim(
    uint32_t layer, uint32_t expert) noexcept {
  try {
    const std::lock_guard lock(mutex_);
    const auto found = entries_.find(key(layer, expert));
    if (found == entries_.end()) return nullptr;
    return std::shared_ptr<Claim>(new Claim(found->second));
  } catch (...) {
    return nullptr;
  }
}

std::shared_ptr<ExpertStagingPool::CopyTicket>
ExpertStagingPool::enqueueCopies(const std::vector<CopyJob> &jobs) {
  if (jobs.empty()) return nullptr;
  for (const CopyJob &job : jobs)
    if (job.source.size() != job.destination.size())
      throw std::invalid_argument("an expert staging copy size mismatched");
  auto ticket = std::shared_ptr<CopyTicket>(new CopyTicket(jobs.size()));
  auto held = std::make_shared<std::vector<CopyJob>>(jobs);
  size_t queued = 0;
  try {
    const std::lock_guard lock(copyMutex_);
    if (copyStopping_) throw std::logic_error("expert staging copy pool stopped");
    for (size_t index = 0; index < held->size(); ++index) {
      copyJobs_.push_back([held, index, ticket] {
        const CopyJob &job = (*held)[index];
        std::memcpy(job.destination.data(), job.source.data(), job.source.size());
        ticket->finishOne();
      });
      ++queued;
    }
  } catch (...) {
    // Jobs never queued would otherwise keep the ticket nonzero forever.
    for (size_t missing = queued; missing < jobs.size(); ++missing)
      ticket->finishOne();
    throw;
  }
  copyWake_.notify_all();
  return ticket;
}

void ExpertStagingPool::copyMain() noexcept {
  for (;;) {
    std::function<void()> job;
    {
      std::unique_lock lock(copyMutex_);
      copyWake_.wait(lock, [&] {
        return !copyJobs_.empty() || copyStopping_;
      });
      if (copyJobs_.empty()) return;
      job = std::move(copyJobs_.front());
      copyJobs_.pop_front();
    }
    try {
      job();
    } catch (...) {
      // Copy jobs are size-validated memcpys. If an internal invariant still
      // failed, exact demand's reads remain authoritative: the arena slot is
      // never published after an exception in stageSplit.
    }
  }
}

} // namespace richengine::model
