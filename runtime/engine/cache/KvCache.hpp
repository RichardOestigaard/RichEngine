#pragma once

#include "engine/cache/CacheRecency.hpp"
#include "engine/cache/KvPool.hpp"
#include "engine/cache/KvTier.hpp"
#include "engine/cache/RecencyOrder.hpp"
#include "model/Model.hpp"
#include "ops/PagedKv.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace richengine::engine {

struct ImageIdentity final {
  uint64_t lo = 0;
  uint64_t hi = 0;

  bool operator==(const ImageIdentity &) const = default;
};

// The spans are sorted by offset and disjoint, as Engine::submit requires.
[[nodiscard]] ImageIdentity
blockImageIdentity(uint64_t blockBegin, uint32_t blockTokens,
                   std::span<const ImageSpan> spans) noexcept;

// Content-addressed target-KV blocks across two tiers. Matching walks the
// chained full-page hashes from the root. A block holds a pool page, a disk
// slot, or both; resident blocks form a subtree at the root, so a matched
// chain is a resident prefix followed by disk-only blocks. Composite
// recurrent states are a separate sparse layer. This class owns exactly one
// prefix reference for every resident block.
class KvCache final {
public:
  static constexpr uint32_t pageTokens = kv::kPageTokens;
  static constexpr uint32_t noPage = kv::kAbsentPage;

  struct BlockMatch {
    uint64_t id = 0;
    uint32_t physicalPage = noPage;
    // The block's packed sliding-window unit pages. Empty for the ordinary
    // linear layout.
    std::vector<uint32_t> window;
  };

  // Root first; noPage marks a disk-only block.
  struct Chain final {
    std::vector<uint64_t> blocks;
    std::vector<uint32_t> pages;
    // Each block's window unit pages in block order, flattened because the
    // unit size is fixed for the cache. Empty for the ordinary layout.
    std::vector<uint32_t> window;
  };

  KvCache(KvPool &pool, CacheRecency &recency, uint32_t windowUnitPages = 0,
          uint32_t windowPages = 0)
      : pool_(pool), recency_(recency), blockOnPage_(pool.pageCount()),
        windowUnitPages_(windowUnitPages), windowPages_(windowPages) {}
  KvCache(const KvCache &) = delete;
  KvCache &operator=(const KvCache &) = delete;
  ~KvCache() noexcept;

  // Keys are the parent block, the exact tokens, and the identity of any
  // image content the rows depend on (zero for text-only blocks).
  [[nodiscard]] std::optional<BlockMatch> find(uint64_t parentBlock,
                                               std::span<const uint32_t> tokens,
                                               ImageIdentity images) const;
  // Existing content is returned as is; a disk-only block adopts the
  // writer's page, and a block in transfer keeps its own.
  [[nodiscard]] BlockMatch insert(uint64_t parentBlock,
                                  std::span<const uint32_t> tokens,
                                  uint32_t physicalPage,
                                  std::span<const uint32_t> windowPages,
                                  ImageIdentity images);
  [[nodiscard]] BlockMatch insert(uint64_t parentBlock,
                                  std::span<const uint32_t> tokens,
                                  uint32_t physicalPage,
                                  ImageIdentity images) {
    return insert(parentBlock, tokens, physicalPage, {}, images);
  }
  // Takes back a disk-only block an earlier process left in a persistent
  // tier, under its id, key and recency; a parent comes back before its
  // children. New ids continue after it. False, taking nothing, when
  // another block holds the key.
  [[nodiscard]] bool adoptDiskBlock(uint64_t blockId, uint64_t parentBlock,
                                    std::span<const uint32_t> tokens, ImageIdentity images,
                                    std::shared_ptr<KvDiskSlot> slot, uint64_t lastUsed);
  // New ids continue after this one, which an earlier process recorded.
  void continueIdsAfter(uint64_t blockId) noexcept;
  // A block's key and recency, which a persistent tier records with its copy.
  struct Key final {
    uint64_t parent = 0;
    std::span<const uint32_t> tokens;
    ImageIdentity images;
  };
  [[nodiscard]] Key key(uint64_t blockId) const;
  [[nodiscard]] uint64_t lastUsed(uint64_t blockId) const;
  // No request uses the block and no transfer moves it: it can lose a copy.
  [[nodiscard]] bool idle(uint64_t blockId) const;
  [[nodiscard]] bool transferring(uint64_t blockId) const;
  // The blocks right below this one.
  [[nodiscard]] std::vector<uint64_t> children(uint64_t blockId) const;

  void retainActive(uint64_t blockId);
  void releaseActive(uint64_t blockId) noexcept;
  void touch(uint64_t blockId) noexcept;

  [[nodiscard]] Chain chain(uint64_t blockId) const;
  [[nodiscard]] bool contains(uint64_t blockId) const noexcept;
  // The block is in the graph and not poisoned: find() can return it.
  [[nodiscard]] bool matchable(uint64_t blockId) const noexcept;
  [[nodiscard]] uint32_t chainLength(uint64_t blockId) const;
  [[nodiscard]] uint64_t generation() const noexcept { return generation_; }

  // Tiers. A block in transfer is moving between them and is neither
  // evicted nor replaced until the transfer is cleared.
  [[nodiscard]] uint32_t page(uint64_t blockId) const;
  [[nodiscard]] std::span<const uint32_t> window(uint64_t blockId) const;
  [[nodiscard]] std::shared_ptr<KvDiskSlot> slot(uint64_t blockId) const;
  [[nodiscard]] bool hasDiskChildren(uint64_t blockId) const;
  // StateCache counts each of its entries in and out, and each entry while
  // an unfinished request uses it: a state restores through the KV of its
  // own block and every block above.
  void countState(uint64_t blockId, bool added, bool inUse) noexcept;
  void countStateInUse(uint64_t blockId, bool added) noexcept;
  // Releases every unpinned window unit while no block is in use. Active
  // work keeps the whole prototype conservative; recompute adopts a missing
  // unit back from its writer. Returns the units released.
  uint32_t releaseInactiveWindowUnits() noexcept;
  // Releases one block's window unit when nothing can still read it: no
  // state-tail pins, no direct users, and every active tip at least
  // marginBlocks past it. The caller guarantees committed GPU work is
  // complete; tips only move forward, so no future attention reaches back
  // past a margin of one sliding window. Returns whether it released.
  bool releaseColdWindowUnit(uint64_t blockId, uint32_t marginBlocks) noexcept;
  // A state sits below the block. Without one, the disk-only blocks below
  // it are never read again.
  [[nodiscard]] bool stateBelow(uint64_t blockId) const;
  // A state an unfinished request uses sits below the block.
  [[nodiscard]] bool stateInUseBelow(uint64_t blockId) const;
  // StateCache notes each ordinary publication or reuse of a state at this
  // block; lookups that find the block without one report a lost state.
  void noteState(uint64_t blockId);
  [[nodiscard]] bool hadState(uint64_t blockId) const;
  // The resident pages, on the chains of these blocks (each block and every
  // block above it), that no request holds and no transfer moves; each
  // counts once. A request holds every page of its chain, so a chain's
  // count stops at the first page one holds.
  [[nodiscard]] uint32_t idlePagesOnChains(std::span<const uint64_t> blocks) const;
  // Resident, without resident children or users: its page can go.
  [[nodiscard]] bool residentLeaf(uint64_t blockId) const;
  void setTransferring(uint64_t blockId, bool transferring);
  // Publishes the block's disk copy; a resident block may drop it with null.
  void setSlot(uint64_t blockId, std::shared_ptr<KvDiskSlot> slot);
  // Returns the page of a resident leaf that has a disk copy to the pool.
  void dropPage(uint64_t blockId);
  // Gives a disk-only block a page whose content follows, by restore or from
  // the request that recomputed it. The parent must be resident.
  void adoptPage(uint64_t blockId, uint32_t page,
                 std::span<const uint32_t> windowPages);
  void adoptPage(uint64_t blockId, uint32_t page) {
    adoptPage(blockId, page, {});
  }
  // The pool moved pages: the block on each of them, if any, names the page
  // it moved to. It visits only the moved pages.
  void followPages(const KvPageMoves &moves) noexcept;
  // Abandons an unsubmitted restore at an unused leaf, keeping its disk copy.
  [[nodiscard]] bool abandonRestore(uint64_t blockId);
  // A restore that failed: the block matches nothing any more and leaves
  // once its subtree and users are gone.
  void poison(uint64_t blockId);

  // Oldest resident leaf (no resident children) that no request uses. Pass
  // the previous candidate to continue the scan without a lookup.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  evictionCandidate(uint64_t after) const;
  // Oldest unused holder of a disk copy to replace: with duplicate, a
  // resident block whose copy is redundant; otherwise a disk-only block
  // without children. Pass the previous candidate to continue the scan.
  [[nodiscard]] std::optional<CacheEvictionCandidate>
  diskCandidate(bool duplicate, uint64_t after = 0) const;
  // Oldest unused holder of a disk copy that no state needs: none sits at
  // its block or below. A disk-only one is a leaf.
  [[nodiscard]] std::optional<CacheEvictionCandidate> unneededCopy() const noexcept {
    return unneeded_.oldest();
  }
  // The blocks below a block, each after its children, visiting only that
  // subtree; empty when one of them is in transfer or active. Below a
  // resident leaf they are disk-only; below a poisoned block some may be
  // resident.
  [[nodiscard]] std::vector<uint64_t> subtree(uint64_t blockId) const;
  // Only a block without children, users or transfer can be removed. The
  // caller handles any composite state attached to it first.
  void erase(uint64_t blockId);

  // Blocks with a disk copy, resident or not; the pool counts the resident
  // blocks (KvPoolSnapshot::pagesPrefix).
  [[nodiscard]] uint32_t diskBlocks() const noexcept { return diskBlocks_; }

private:
  struct Block {
    uint64_t id = 0;
    uint64_t parent = 0;
    // Blocks come and go only as leaves, so insert and erase keep these
    // links in O(1) and subtree() never scans the whole cache.
    uint64_t firstChild = 0;
    uint64_t previousSibling = 0;
    uint64_t nextSibling = 0;
    uint64_t indexHash = 0;
    std::array<uint32_t, pageTokens> tokens{};
    ImageIdentity images;
    uint32_t page = noPage;
    std::vector<uint32_t> window;
    std::shared_ptr<KvDiskSlot> slot;
    uint32_t children = 0;
    uint32_t residentChildren = 0;
    uint32_t statesHere = 0;
    uint32_t statesBelow = 0;
    uint32_t statesInUseBelow = 0;
    uint32_t activeUsers = 0;
    // State tails that require this block's sliding-window unit.
    uint32_t windowPins = 0;
    uint32_t depth = 0;
    uint64_t lastUsed = 0;
    bool transferring = false;
    bool poisoned = false;
    bool hadState = false;
    RecencyOrder::Node ramNode;
    RecencyOrder::Node diskNode;
    RecencyOrder::Node unneededNode;
  };

  [[nodiscard]] Block &block(uint64_t blockId);
  [[nodiscard]] const Block &block(uint64_t blockId) const;
  // Places the block in the orders its state calls for.
  void reindex(Block &entry) noexcept;
  void giveDiskCopy(Block &entry, std::shared_ptr<KvDiskSlot> slot) noexcept;
  void inherit(Block &parent, uint64_t lastUsed) noexcept;
  void checkWindowPages(std::span<const uint32_t> pages) const;
  void adoptWindow(Block &entry, std::span<const uint32_t> pages);
  void releaseWindow(Block &entry) noexcept;
  void retainPages(const Block &entry);
  void releasePages(const Block &entry);
  // Applies count to every block above this one.
  template <typename Count>
  void countAbove(uint64_t blockId, const Count &count) noexcept;
  // A poisoned block leaves as soon as nothing refers to it.
  void erasePoisonedLeaf(uint64_t blockId) noexcept;

  KvPool &pool_;
  CacheRecency &recency_;
  std::unordered_map<uint64_t, Block> blocks_;
  // The resident block on each page, 0 for none. A resident block owns its
  // page: a writer whose block already exists moves onto that block's page,
  // or keeps its own while the block is in transfer.
  std::vector<uint64_t> blockOnPage_;
  std::unordered_multimap<uint64_t, uint64_t> index_;
  uint64_t nextBlockId_ = 1;
  // Bumped by every insert, erase and poison. While it is unchanged every
  // block a probe matched is still in the graph and still matches, and no
  // new block extends the match. Blocks leave leaf first and a poisoned
  // block hides those below it, so after a change a probe's chain stays
  // valid up to its first block that is no longer matchable.
  uint64_t generation_ = 1;
  RecencyOrder ramLeaves_;
  RecencyOrder duplicates_;
  RecencyOrder diskLeaves_;
  RecencyOrder unneeded_;
  uint32_t diskBlocks_ = 0;
  // Active tips by depth: the shallowest one bounds which window units
  // can still be read. Incremental so cold-unit release is O(1) instead of
  // a scan of every block per offered unit.
  std::vector<uint32_t> activeDepthCounts_;
  uint32_t activeDepthMin_ = std::numeric_limits<uint32_t>::max();
  void noteActive(uint32_t depth);
  void clearActive(uint32_t depth) noexcept;
  // idlePagesOnChains scratch, reused across admission batches.
  mutable std::unordered_set<uint64_t> idleScratch_;
  uint32_t windowUnitPages_ = 0;
  uint32_t windowPages_ = 0;
};

} // namespace richengine::engine
