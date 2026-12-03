#include "model/ExpertSlotRecycler.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace richengine::model {
namespace {

constexpr uint32_t kNone = UINT32_MAX;

} // namespace

void ExpertSlotRecycler::KeyIndex::reserve(uint32_t keys) {
  const size_t buckets = std::bit_ceil(std::max<size_t>(2, 2 * size_t{keys}));
  std::vector<uint64_t> heldKeys = std::move(keys_);
  std::vector<uint32_t> heldValues = std::move(values_);
  keys_.assign(buckets, 0);
  values_.assign(buckets, kAbsent);
  shift_ = static_cast<uint32_t>(64 - std::countr_zero(buckets));
  for (size_t bucket = 0; bucket < heldValues.size(); ++bucket)
    if (heldValues[bucket] != kAbsent) insert(heldKeys[bucket], heldValues[bucket]);
}

uint32_t ExpertSlotRecycler::KeyIndex::find(uint64_t key) const noexcept {
  if (values_.empty()) return kAbsent;
  size_t bucket = home(key);
  while (values_[bucket] != kAbsent && keys_[bucket] != key) bucket = next(bucket);
  return values_[bucket];
}

void ExpertSlotRecycler::KeyIndex::insert(uint64_t key, uint32_t value) noexcept {
  size_t bucket = home(key);
  while (values_[bucket] != kAbsent) bucket = next(bucket);
  keys_[bucket] = key;
  values_[bucket] = value;
}

void ExpertSlotRecycler::KeyIndex::erase(uint64_t key) noexcept {
  if (values_.empty()) return;
  size_t hole = home(key);
  while (values_[hole] != kAbsent && keys_[hole] != key) hole = next(hole);
  if (values_[hole] == kAbsent) return;
  // Each key after the hole in its run moves into it unless its home lies
  // after the hole, up to the key: probing from its home would not reach it.
  for (size_t bucket = next(hole); values_[bucket] != kAbsent; bucket = next(bucket)) {
    const size_t from = home(keys_[bucket]);
    const bool homeAfterHole = hole <= bucket ? hole < from && from <= bucket : hole < from || from <= bucket;
    if (homeAfterHole) continue;
    keys_[hole] = keys_[bucket];
    values_[hole] = values_[bucket];
    hole = bucket;
  }
  values_[hole] = kAbsent;
}

void ExpertSlotRecycler::KeyIndex::clear() noexcept { std::ranges::fill(values_, kAbsent); }

void ExpertSlotRecycler::Links::unlink(Order &order, uint32_t at) noexcept {
  (previous[at] == kNone ? order.head : next[previous[at]]) = next[at];
  (next[at] == kNone ? order.tail : previous[next[at]]) = previous[at];
  --order.count;
}

void ExpertSlotRecycler::Links::append(Order &order, uint32_t at) noexcept {
  previous[at] = order.tail;
  next[at] = kNone;
  (order.tail == kNone ? order.head : next[order.tail]) = at;
  order.tail = at;
  ++order.count;
}

void ExpertSlotRecycler::Links::prepend(Order &order, uint32_t at) noexcept {
  next[at] = order.head;
  previous[at] = kNone;
  (order.head == kNone ? order.tail : previous[order.head]) = at;
  order.head = at;
  ++order.count;
}

void ExpertSlotRecycler::Links::replace(Order &order, uint32_t at, uint32_t by) noexcept {
  previous[by] = previous[at];
  next[by] = next[at];
  (previous[at] == kNone ? order.head : next[previous[at]]) = by;
  (next[at] == kNone ? order.tail : previous[next[at]]) = by;
}

ExpertSlotRecycler::ExpertSlotRecycler(uint32_t slots) { resize(slots); }

void ExpertSlotRecycler::unlink(uint32_t slot) {
  links_.unlink(slots(List(list_[slot])), slot);
  list_[slot] = Free;
}

void ExpertSlotRecycler::append(uint32_t slot, List list) {
  list_[slot] = list;
  links_.append(slots(list), slot);
}

void ExpertSlotRecycler::prepend(uint32_t slot, List list) {
  list_[slot] = list;
  links_.prepend(slots(list), slot);
}

uint32_t ExpertSlotRecycler::oldest(List list, uint64_t load) const {
  uint32_t slot = list == Recent ? recent_.head : frequent_.head;
  while (slot != kNone && lastLoad_[slot] == load) slot = links_.next[slot];
  return slot;
}

void ExpertSlotRecycler::addGhost(uint64_t key, List list) {
  // ARC keeps |B1| + |B2| at most the slots: a ghost's claim drops it before
  // a slot is recycled, and a recycling past the target drops one first.
  if (freeGhosts_.empty()) throw std::logic_error("a slot recycler holds more ghosts than slots");
  const uint32_t ghost = freeGhosts_.back();
  freeGhosts_.pop_back();
  ghostKey_[ghost] = key;
  ghostList_[ghost] = list;
  ghostLinks_.append(ghosts(list), ghost);
  ghostOf_.insert(key, ghost);
}

void ExpertSlotRecycler::dropGhost(uint32_t ghost) {
  ghostLinks_.unlink(ghosts(List(ghostList_[ghost])), ghost);
  ghostOf_.erase(ghostKey_[ghost]);
  freeGhosts_.push_back(ghost);
}

void ExpertSlotRecycler::keepGhosts(uint32_t slots) {
  while (recentGhosts_.count && recent_.count + recentGhosts_.count > slots) dropGhost(recentGhosts_.head);
  while (recentGhosts_.count + frequentGhosts_.count > slots)
    dropGhost(frequentGhosts_.count ? frequentGhosts_.head : recentGhosts_.head);
  // As many places below `slots` are free as ghosts lie past it.
  std::erase_if(freeGhosts_, [slots](uint32_t ghost) { return ghost >= slots; });
  for (Order *order : {&recentGhosts_, &frequentGhosts_}) {
    for (uint32_t ghost = order->head; ghost != kNone;) {
      const uint32_t next = ghostLinks_.next[ghost];
      if (ghost >= slots) {
        const uint32_t place = freeGhosts_.back();
        freeGhosts_.pop_back();
        ghostKey_[place] = ghostKey_[ghost];
        ghostList_[place] = ghostList_[ghost];
        ghostLinks_.replace(*order, ghost, place);
        ghostOf_.erase(ghostKey_[ghost]);
        ghostOf_.insert(ghostKey_[place], place);
      }
      ghost = next;
    }
  }
}

void ExpertSlotRecycler::forgetGhosts() {
  recentGhosts_ = frequentGhosts_ = {};
  ghostOf_.clear();
  freeGhosts_.clear();
  for (uint32_t ghost = static_cast<uint32_t>(ghostKey_.size()); ghost-- > 0;) freeGhosts_.push_back(ghost);
}

void ExpertSlotRecycler::evict(uint32_t slot, bool ghost) {
  const List list = List(list_[slot]);
  unlink(slot);
  slotOf_.erase(key_[slot]);
  if (ghost && !scan_[slot]) addGhost(key_[slot], list);
  scan_[slot] = 0;
}

uint32_t ExpertSlotRecycler::selectScoredVictim(
    uint64_t load, bool preferRecent, uint32_t victimScan,
    VictimScoreFn victimScore, const void *scoreContext) const {
  // Scored replacement scans a merged cold prefix of both residency lists.
  // Each list is already coldest at its head; the monotonic touch order only
  // resolves their relative age. Skipping a pinned slot does not allocate,
  // and ties deliberately keep the first (oldest) zero-scored victim.
  const auto unpinned = [&](uint32_t slot) {
    while (slot != kNone && lastLoad_[slot] == load) slot = links_.next[slot];
    return slot;
  };
  uint32_t recentSlot = unpinned(recent_.head);
  uint32_t frequentSlot = unpinned(frequent_.head);
  uint32_t best = kNone;
  float bestScore = 0.0F;
  for (uint32_t scanned = 0;
       scanned < victimScan && (recentSlot != kNone || frequentSlot != kNone);
       ++scanned) {
    bool takeRecent;
    if (recentSlot == kNone) {
      takeRecent = false;
    } else if (frequentSlot == kNone) {
      takeRecent = true;
    } else if (touchOrder_[recentSlot] == touchOrder_[frequentSlot]) {
      takeRecent = preferRecent;
    } else {
      takeRecent = touchOrder_[recentSlot] < touchOrder_[frequentSlot];
    }
    const uint32_t slot = takeRecent ? recentSlot : frequentSlot;
    const float score = victimScore(key_[slot], scoreContext);
    if (best == kNone || score < bestScore) {
      best = slot;
      bestScore = score;
    }
    if (takeRecent) {
      recentSlot = unpinned(links_.next[recentSlot]);
    } else {
      frequentSlot = unpinned(links_.next[frequentSlot]);
    }
  }
  return best;
}

uint32_t ExpertSlotRecycler::replace(uint64_t load, bool frequentGhost,
                                     uint32_t victimScan,
                                     VictimScoreFn victimScore,
                                     const void *scoreContext) {
  const bool fromRecent =
      recent_.count && (recent_.count > target_ || (frequentGhost && recent_.count == target_));
  uint32_t slot = kNone;
  if (victimScore && victimScan > 1) {
    slot = selectScoredVictim(load, fromRecent, victimScan, victimScore,
                              scoreContext);
  } else {
    slot = oldest(fromRecent ? Recent : Frequent, load);
    if (slot == kNone) slot = oldest(fromRecent ? Frequent : Recent, load);
  }
  if (slot == kNone) throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
  evict(slot, true);
  return slot;
}

std::optional<uint32_t> ExpertSlotRecycler::find(uint64_t key) const noexcept {
  const uint32_t slot = slotOf_.find(key);
  if (slot == KeyIndex::kAbsent) return std::nullopt;
  return slot;
}

void ExpertSlotRecycler::touch(uint32_t slot, uint64_t load, bool chunk) {
  lastLoad_[slot] = load;
  touchOrder_[slot] = ++touchClock_;
  // A scan moves nothing; another use makes a key of T1 frequent.
  if (chunk) return;
  unlink(slot);
  scan_[slot] = 0;
  append(slot, Frequent);
}

uint32_t ExpertSlotRecycler::claimFree(uint64_t key, uint64_t load, bool chunk) {
  if (free_.empty())
    throw std::runtime_error("a slot recycler has no free slot");
  const uint32_t ghost = ghostOf_.find(key);
  if (ghost != KeyIndex::kAbsent) dropGhost(ghost);
  const uint32_t slot = free_.back();
  free_.pop_back();
  key_[slot] = key;
  lastLoad_[slot] = load;
  touchOrder_[slot] = ++touchClock_;
  scan_[slot] = chunk;
  slotOf_.insert(key, slot);
  if (chunk) prepend(slot, Recent);
  else append(slot, Recent);
  return slot;
}

uint32_t ExpertSlotRecycler::claimImpl(uint64_t key, uint64_t load, bool chunk,
                                       uint32_t victimScan,
                                       VictimScoreFn victimScore,
                                       const void *scoreContext) {
  const uint64_t slots = size();
  const uint32_t ghost = ghostOf_.find(key);
  const List gaveUp = ghost == KeyIndex::kAbsent ? Free : List(ghostList_[ghost]);
  const auto freeAvailable = [&] { return !free_.empty(); };
  const auto take = [&](bool frequentGhost) {
    if (!freeAvailable())
      return replace(load, frequentGhost, victimScan, victimScore,
                     scoreContext);
    const uint32_t slot = free_.back();
    free_.pop_back();
    return slot;
  };
  uint32_t slot = kNone;
  bool frequent = false;
  if (!chunk && gaveUp != Free) {
    // The list that gave the key up lately grows its share; then the key
    // stops being a ghost before a slot is recycled, which may add one.
    const Order &mine = ghosts(gaveUp), &other = ghosts(gaveUp == Recent ? Frequent : Recent);
    const uint64_t step = std::max<uint64_t>(1, other.count / mine.count);
    target_ = gaveUp == Recent ? std::min<uint64_t>(slots, target_ + step) : target_ > step ? target_ - step : 0;
    ++ghostHits_;
    dropGhost(ghost);
    slot = take(gaveUp == Frequent);
    frequent = true;
  } else {
    if (gaveUp != Free) dropGhost(ghost);
    if (!freeAvailable()) {
      const uint64_t recent = recent_.count + recentGhosts_.count;
      const uint64_t all = recent + frequent_.count + frequentGhosts_.count;
      if (recent >= slots) {
        if (recent_.count < slots && recentGhosts_.count) {
          dropGhost(recentGhosts_.head);
          slot = replace(load, false, victimScan, victimScore, scoreContext);
        } else {
          // T1 holds every slot: its victim leaves no ghost. Scored
          // replacement still applies; only the ghost accounting differs.
          slot = victimScore && victimScan > 1
                     ? selectScoredVictim(load, true, victimScan, victimScore,
                                          scoreContext)
                     : oldest(Recent, load);
          if (slot == kNone) throw std::runtime_error("a slot recycler holds fewer slots than one load's keys");
          evict(slot, false);
        }
      } else {
        if (all >= 2 * slots && frequentGhosts_.count) dropGhost(frequentGhosts_.head);
        slot = replace(load, false, victimScan, victimScore, scoreContext);
      }
    } else {
      slot = take(false);
    }
  }
  key_[slot] = key;
  lastLoad_[slot] = load;
  touchOrder_[slot] = ++touchClock_;
  scan_[slot] = chunk;
  slotOf_.insert(key, slot);
  if (frequent) append(slot, Frequent);
  else if (chunk) prepend(slot, Recent);
  else append(slot, Recent);
  return slot;
}

uint32_t ExpertSlotRecycler::claim(uint64_t key, uint64_t load, bool chunk) {
  return claimImpl(key, load, chunk);
}

uint32_t ExpertSlotRecycler::claimScored(uint64_t key, uint64_t load,
                                         bool chunk, uint32_t victimScan,
                                         VictimScoreFn victimScore,
                                         const void *scoreContext) {
  return claimImpl(key, load, chunk, victimScan, victimScore, scoreContext);
}

void ExpertSlotRecycler::free(uint32_t slot) {
  if (list_[slot] != Free) {
    unlink(slot);
    slotOf_.erase(key_[slot]);
    free_.push_back(slot);
  }
  scan_[slot] = 0;
  lastLoad_[slot] = 0;
  touchOrder_[slot] = 0;
}

void ExpertSlotRecycler::reset() {
  recent_ = frequent_ = {};
  slotOf_.clear();
  forgetGhosts();
  target_ = 0;
  free_.clear();
  for (uint32_t slot = size(); slot-- > 0;) free_.push_back(slot);
  std::ranges::fill(list_, uint8_t{Free});
  std::ranges::fill(scan_, uint8_t{0});
  std::ranges::fill(lastLoad_, 0);
  std::ranges::fill(touchOrder_, uint64_t{0});
  touchClock_ = 0;
}

void ExpertSlotRecycler::resize(uint32_t slots) {
  const uint32_t held = size();
  const bool fewer = slots < held;
  if (fewer) {
    for (uint32_t slot = slots; slot < held; ++slot)
      if (list_[slot] != Free) evict(slot, false);
    std::erase_if(free_, [slots](uint32_t slot) { return slot >= slots; });
    target_ = std::min<uint64_t>(target_, slots);
    keepGhosts(slots);
  }
  list_.resize(slots, Free);
  scan_.resize(slots, 0);
  links_.previous.resize(slots);
  links_.next.resize(slots);
  key_.resize(slots);
  lastLoad_.resize(slots, 0);
  touchOrder_.resize(slots, 0);
  for (uint32_t slot = slots; slot-- > held;) free_.push_back(slot);
  slotOf_.reserve(slots);
  // As many ghosts as slots: more add free ones.
  ghostKey_.resize(slots);
  ghostList_.resize(slots);
  ghostLinks_.previous.resize(slots);
  ghostLinks_.next.resize(slots);
  if (!fewer)
    for (uint32_t ghost = slots; ghost-- > held;) freeGhosts_.push_back(ghost);
  ghostOf_.reserve(slots);
}

void ExpertSlotRecycler::compact(uint32_t slots, const std::function<void(uint32_t)> &evicted,
                           const std::function<void(uint32_t, uint32_t)> &moved) {
  const uint32_t held = size();
  if (slots > held) throw std::invalid_argument("a slot recycler compacts to more slots than it holds");
  uint32_t past = 0;
  for (uint32_t slot = slots; slot < held; ++slot) past += list_[slot] != Free;
  std::erase_if(free_, [slots](uint32_t slot) { return slot >= slots; });
  // REPLACE's choice: T1's least recently used slot while T1 holds more than
  // its target, else T2's; a victim below the slots frees one there, and one
  // past them takes a key less to move.
  while (past > free_.size()) {
    const bool fromRecent = recent_.count > target_;
    uint32_t slot = fromRecent ? recent_.head : frequent_.head;
    if (slot == kNone) slot = fromRecent ? frequent_.head : recent_.head;
    evict(slot, false);
    lastLoad_[slot] = 0;
    if (slot < slots) free_.push_back(slot);
    else --past;
    evicted(slot);
  }
  // The lowest free slot first, here and for the claims after.
  std::ranges::sort(free_, std::ranges::greater{});
  for (uint32_t from = slots; from < held; ++from) {
    if (list_[from] == Free) continue;
    const uint32_t to = free_.back();
    free_.pop_back();
    const List list = List(list_[from]);
    links_.replace(this->slots(list), from, to);
    list_[to] = list;
    list_[from] = Free;
    key_[to] = key_[from];
    lastLoad_[to] = lastLoad_[from];
    touchOrder_[to] = touchOrder_[from];
    scan_[to] = scan_[from];
    scan_[from] = 0;
    slotOf_.erase(key_[to]);
    slotOf_.insert(key_[to], to);
    moved(from, to);
  }
  resize(slots);
}

} // namespace richengine::model
