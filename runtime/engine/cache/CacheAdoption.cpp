// CacheAdoption.cpp: persistent-tier adoption, restore-point copying and
// state publication.

#include "engine/cache/Cache.hpp"

#include "AwakeClock.hpp"
#include "engine/cache/DiskLabels.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace richengine::engine {

CacheAdoption Cache::adopt(std::vector<PersistedKv> blocks, std::vector<PersistedState> states) {
  if (!persistent_)
    throw std::logic_error("a cache takes back copies only from a persistent tier");
  if (!requests_.empty() || kv_.diskBlocks() || states_.snapshot().entries)
    throw std::logic_error("a cache takes back copies only before anything else is in it");
  CacheAdoption result;
  // Every block's label by id. A parent's id is lower than its children's,
  // so a chain resolves in id order and a cycle cannot form.
  struct Recorded final {
    KvBlockLabel label;
    size_t index = 0;
    // Tokens up to and including the block; zero while its chain is broken.
    uint32_t tokens = 0;
    bool needed = false;
  };
  std::map<uint64_t, Recorded> recorded;
  // New ids continue after every id a record names, taken back or not: a
  // record whose clearing a crash lost must never name a block of this
  // process.
  uint64_t highestId = 0;
  for (size_t index = 0; index < blocks.size(); ++index) {
    const auto label = decodeLabel<KvBlockLabel>(blocks[index].label);
    if (label)
      highestId = std::max(highestId, label->id);
    if (!label || !label->id || label->parent >= label->id ||
        !recorded.emplace(label->id, Recorded{*label, index}).second)
      ++result.dropped;
  }
  for (auto &[id, block] : recorded) {
    if (!block.label.parent) {
      block.tokens = KvCache::pageTokens;
    } else if (auto parent = recorded.find(block.label.parent);
               parent != recorded.end() && parent->second.tokens) {
      block.tokens = parent->second.tokens + KvCache::pageTokens;
    }
  }
  // A state comes back with its whole chain; a block only for a state.
  std::vector<std::pair<StateLabel, size_t>> kept;
  for (size_t index = 0; index < states.size(); ++index) {
    const auto label = decodeLabel<StateLabel>(states[index].label);
    if (label)
      highestId = std::max(highestId, label->block);
    const auto block = label ? recorded.find(label->block) : recorded.end();
    if (block == recorded.end() || !block->second.tokens ||
        block->second.tokens != label->tokens) {
      ++result.dropped;
      continue;
    }
    kept.emplace_back(*label, index);
    for (auto above = block; above != recorded.end() && !above->second.needed;
         above = recorded.find(above->second.label.parent))
      above->second.needed = true;
  }
  // A record its file refuses, or whose key another block took, stays
  // behind like a damaged one, and so does everything below it.
  uint64_t lastUsed = 0;
  std::unordered_set<uint64_t> adopted;
  for (auto &[id, block] : recorded) {
    std::shared_ptr<KvDiskSlot> slot;
    if (block.needed && (!block.label.parent || adopted.contains(block.label.parent))) {
      try {
        slot = blocks[block.index].adopt();
      } catch (const std::invalid_argument &) {
      }
    }
    if (!slot || !kv_.adoptDiskBlock(id, block.label.parent, block.label.tokens,
                                     {block.label.imagesLo, block.label.imagesHi},
                                     std::move(slot), block.label.lastUsed)) {
      ++result.dropped;
      continue;
    }
    adopted.insert(id);
    lastUsed = std::max(lastUsed, block.label.lastUsed);
  }
  // A block holds one state; a second record for it is a stale one.
  std::unordered_set<uint64_t> stated;
  for (const auto &[label, index] : kept) {
    std::shared_ptr<const CompositeState> state;
    if (adopted.contains(label.block) && stated.insert(label.block).second) {
      try {
        state = states[index].adopt(label.tokens);
      } catch (const std::invalid_argument &) {
      }
    }
    if (!state) {
      ++result.dropped;
      continue;
    }
    states_.adoptDisk(label.block, std::move(state), label.lastUsed, label.checkpoint != 0);
    lastUsed = std::max(lastUsed, label.lastUsed);
  }
  recency_.continueAfter(lastUsed);
  kv_.continueIdsAfter(highestId);
  // A lower quota than the earlier process had takes the oldest copies.
  while (diskBudget_ && diskBudget_->usedBytes() > diskBudget_->capacityBytes() &&
         freeDiskSpace(true))
    ++result.dropped;
  const StateCacheSnapshot held = states_.snapshot();
  result.states = held.entries;
  result.blocks = kv_.diskBlocks();
  result.bytes = held.diskBytes + uint64_t{result.blocks} * tier_->slotBytes();
  adoption_ = result;
  return result;
}

bool Cache::reuseCompositeState(uint64_t kvBlock, bool checkpoint) {
  return states_.reuseCompositeState(kvBlock, checkpoint);
}

bool Cache::reuseStoredState(uint64_t kvBlock, bool checkpoint) {
  return states_.reuseStoredState(kvBlock, checkpoint);
}

void Cache::publishCompositeState(uint64_t kvBlock,
                                  std::shared_ptr<const CompositeState> state,
                                  bool checkpoint) {
  states_.publishCompositeState(kvBlock, std::move(state), checkpoint);
}

void Cache::publishBranchCompositeState(
    uint64_t kvBlock, std::shared_ptr<const CompositeState> state) {
  states_.publishCompositeState(kvBlock, std::move(state), true);
  markBranchCheckpoint(kvBlock);
}

bool Cache::publishStateToDisk(uint64_t kvBlock, const StateWriter &write, bool checkpoint) {
  return states_.publishStateToDisk(kvBlock, write, checkpoint);
}

bool Cache::publishBranchStateToDisk(uint64_t kvBlock, const StateWriter &write) {
  if (!states_.publishStateToDisk(kvBlock, write, true))
    return false;
  markBranchCheckpoint(kvBlock);
  return true;
}

void Cache::markBranchCheckpoint(uint64_t kvBlock) {
  // A block in use demotes its publication to ordinary (publicationEntry):
  // the use outranks the branch class, and the state serves its siblings
  // either way. Marking it would fail fatally on the checkpoint invariant.
  if (states_.checkpointState(kvBlock))
    states_.markBranch(kvBlock);
}

StateCheckpoint Cache::checkpointState(uint64_t kvBlock) const noexcept {
  return states_.checkpointState(kvBlock);
}

bool Cache::stateResident(uint64_t kvBlock) const noexcept {
  return states_.stateResident(kvBlock);
}

bool Cache::retireCheckpointState(StateCheckpoint checkpoint) noexcept {
  return states_.retireCheckpointState(checkpoint);
}

PersistStatus Cache::persist(uint64_t block) {
  if (!persistent_)
    throw std::logic_error("only a persistent tier keeps restore points");
  if (!kv_.contains(block) || !states_.ordinary(block))
    return PersistStatus::Unneeded;
  if (!kvTierWritable())
    return PersistStatus::Refused;
  const KvCache::Chain chain = kv_.chain(block);
  // A point larger than the whole quota is never kept: making room for it
  // would give up every other copy first.
  if (diskBudget_ && uint64_t{chain.blocks.size()} * tier_->slotBytes() + states_.bytes(block) >
                         diskBudget_->capacityBytes())
    return PersistStatus::Refused;
  bool inFlight = false;
  for (size_t index = 0; index < chain.blocks.size(); ++index) {
    const uint64_t id = chain.blocks[index];
    if (kv_.slot(id)) {
      inFlight = inFlight || kv_.transferring(id);
      continue;
    }
    // Only a resident block lacks a disk copy.
    if (!restores_.empty() || copies_.size() >= kCopies || !tier_->canDemote())
      return inFlight ? PersistStatus::Started : PersistStatus::Busy;
    std::shared_ptr<KvDiskSlot> slot = acquireDiskSlot(false);
    // Making room gives up the oldest point, which may be this one: it does
    // not fit then. Otherwise its chain stays whole, as a state needs it.
    if (!slot || !states_.ordinary(block))
      return PersistStatus::Refused;
    auto transfer = tier_->demote(chain.pages[index], slot, completionNotifier_);
    if (!transfer)
      return inFlight ? PersistStatus::Started : PersistStatus::Busy;
    labelKv(id, slot);
    kv_.setSlot(id, std::move(slot));
    kv_.setTransferring(id, true);
    copies_.push_back({id, std::move(transfer)});
    inFlight = true;
  }
  const PersistStatus state = states_.persist(block);
  if (state == PersistStatus::Durable || state == PersistStatus::Busy)
    return inFlight ? PersistStatus::Started : state;
  return state;
}

uint32_t Cache::chainLength(uint64_t block) const noexcept {
  return kv_.contains(block) ? kv_.chainLength(block) : 0;
}

std::vector<uint64_t> Cache::chainBlocks(uint64_t block) const {
  return kv_.contains(block) ? kv_.chain(block).blocks : std::vector<uint64_t>{};
}

uint64_t Cache::deepestTakenBack(uint64_t block) const {
  if (!kv_.contains(block))
    return 0;
  const std::vector<uint64_t> blocks = kv_.chain(block).blocks;
  uint64_t deepest = 0;
  bool whole = true;
  for (const uint64_t id : blocks) {
    whole = whole && kv_.slot(id) != nullptr;
    if (whole && states_.onDisk(id))
      deepest = id;
  }
  return deepest;
}

bool Cache::stillTakenBack(uint64_t block) const {
  return kv_.contains(block) && kv_.slot(block) && states_.onDisk(block);
}

bool Cache::newestPoint(uint64_t block) const {
  return kv_.contains(block) && states_.ordinary(block) && !superseded(block);
}

void Cache::relabelStates() const { states_.relabel(); }

bool Cache::superseded(uint64_t block) const {
  if (!kv_.stateBelow(block))
    return false;
  uint32_t branches = 0;
  for (const uint64_t child : kv_.children(block)) {
    if (holdsOrdinaryState(child) && ++branches > 1)
      return false;
  }
  return branches == 1;
}

bool Cache::holdsOrdinaryState(uint64_t block) const {
  std::vector<uint64_t> pending{block};
  while (!pending.empty()) {
    const uint64_t id = pending.back();
    pending.pop_back();
    if (states_.ordinary(id))
      return true;
    // Only where a state lies below is there anything to find.
    if (kv_.stateBelow(id)) {
      const std::vector<uint64_t> children = kv_.children(id);
      pending.insert(pending.end(), children.begin(), children.end());
    }
  }
  return false;
}

} // namespace richengine::engine
