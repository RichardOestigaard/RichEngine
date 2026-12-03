#pragma once

#include "engine/cache/Cache.hpp"

#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace richengine::engine {

struct WriteBehindSnapshot final {
  // Points waiting for progress, or the one being written.
  uint32_t waiting = 0;
  // Points durable once their writes landed.
  uint64_t durable = 0;
  // Points gone, replaced, or superseded before their progress made them due.
  uint64_t unneeded = 0;
  // Points the tier could not keep.
  uint64_t refused = 0;
};

// Keeps a persistent tier's restore points on disk while they stay in RAM.
// Points fall due by conversation progress, not by quiet time: an ordinary
// point is copied once it is kMinimumTokens deeper than the deepest point on
// its chain that a restart would take back (Cache::deepestTakenBack), so a
// crash loses at most about one stride even when turns arrive continuously.
// A point not yet due is kept only while it is the newest of its
// conversation; once a stride point is due its copy continues even though the
// conversation goes on. A shared/head point is due at once, however short,
// because later conversations can start from it whether or not this one does.
// Points become durable one at a time, in publication order among those due.
// While the tier has written kHourlyBytes in the last hour these writes wait;
// the writes eviction needs never do. A clean stop still flushes every
// waiting point, newest first, past the hourly limit.
class WriteBehind final {
public:
  // Kept for source compatibility with the quiet-copy design. Persistent
  // progress copying does not use it.
  static constexpr double kDelayMilliseconds = 10'000.0;
  static constexpr uint32_t kMinimumTokens = 2048;
  static constexpr uint64_t kHourlyBytes = uint64_t{128} << 30;

  explicit WriteBehind(Cache &cache);
  WriteBehind(const WriteBehind &) = delete;
  WriteBehind &operator=(const WriteBehind &) = delete;

  // A point published or reused at this block, `tokens` deep. Nothing in a
  // temporary tier. `head` marks a shared prompt head and is due at once.
  void published(uint64_t block, uint32_t tokens, double now, bool head = false);
  // Steps the points that are due. True when one became durable or was
  // given up; a write it starts wakes the engine when it lands.
  [[nodiscard]] bool run(double now);
  // At a clean stop: steps every waiting point, the newest first, due or
  // not, past the hourly limit. True once none is left.
  [[nodiscard]] bool flush();
  // When run() next has something to do that no landing write will wake it
  // for: a due point not yet stepped, or the next look at the hourly limit.
  [[nodiscard]] std::optional<double> nextWakeup() const;
  [[nodiscard]] WriteBehindSnapshot snapshot() const noexcept;

private:
  struct Point final {
    uint64_t block = 0;
    // The first time progress made the point due; infinity while not due.
    double due = std::numeric_limits<double>::infinity();
    // The chain's deepest point taken back or copying when last measured;
    // 0 for none or for a measurement to make again.
    uint64_t base = 0;
    // The point's chain, root first, cached so copying points on it can be
    // found without walking parents at every step.
    std::vector<uint64_t> chain;
    // persist() has started this point's copies. It counts as a base for
    // later points before its state and chain are whole.
    bool copying = false;
    bool head = false;
  };
  // A point falls due kMinimumTokens past its chain's deepest point a
  // restart would take back. A gone point settles at once, and one already
  // taken back settles durable without writing again.
  [[nodiscard]] bool fallsDue(Point &point) const;
  // Counts a step that settled its point; false while it is in progress.
  bool settle(uint64_t block, PersistStatus status);
  // Samples the bytes the tier has written, at most once a minute, and
  // whether the last hour's reached the limit.
  void sampleWrites(double now);

  Cache &cache_;
  uint64_t hourlyBytes_;
  std::deque<Point> waiting_;
  std::unordered_set<uint64_t> queued_;
  // (time, bytes written) samples back to the latest one at least an hour
  // old. Every write starts in a tick, so the window they span counts the
  // last hour's writes and at most a minute's from before it.
  std::deque<std::pair<double, uint64_t>> written_;
  bool limited_ = false;
  // A due point waits for its writes, or the tier's, to land.
  bool stalled_ = false;
  WriteBehindSnapshot counters_;
};

} // namespace richengine::engine
