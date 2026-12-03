#include "engine/memory/WriteBehind.hpp"

#include "TestConfig.hpp"

#include <algorithm>
#include <limits>

namespace richengine::engine {
namespace {

constexpr double kHourMilliseconds = 3'600'000.0;
constexpr double kSampleMilliseconds = 60'000.0;
constexpr double kNever = std::numeric_limits<double>::infinity();

} // namespace

WriteBehind::WriteBehind(Cache &cache)
    : cache_(cache),
      hourlyBytes_(testConfig().writeBehindHourlyBytes.value_or(kHourlyBytes)) {}

void WriteBehind::published(uint64_t block, uint32_t tokens, double now, bool head) {
  head = head && cache_.persistent();
  if (!cache_.persistent() || (tokens < kMinimumTokens && !head) || queued_.contains(block))
    return;

  // A publication that goes on from a waiting point makes it superseded.
  // Keep only one newest not-yet-due point per conversation: due points copy
  // on, heads serve other conversations, and the rest would be a backlog of
  // milestones a restart no longer needs.
  std::erase_if(waiting_, [&](const Point &point) {
    if (point.due != kNever || point.head || cache_.newestPoint(point.block))
      return false;
    queued_.erase(point.block);
    ++counters_.unneeded;
    return true;
  });

  Point point;
  point.block = block;
  point.head = head;
  if (head || fallsDue(point))
    point.due = now;
  queued_.insert(block);
  waiting_.push_back(point);
}

bool WriteBehind::fallsDue(Point &point) const {
  const uint32_t depth = cache_.chainLength(point.block);
  if (!depth || point.copying || cache_.stillTakenBack(point.block))
    return true;
  if (point.chain.empty())
    point.chain = cache_.chainBlocks(point.block);
  if (!point.base || !cache_.stillTakenBack(point.base))
    point.base = cache_.deepestTakenBack(point.block);

  // A point whose copies persist() has started is a base for the points
  // after it, as it is once those copies land. deepestTakenBack() cannot
  // know it until its whole chain and state are under way.
  uint64_t base = point.base;
  uint32_t baseDepth = base ? cache_.chainLength(base) : 0;
  for (const Point &copying : waiting_) {
    if (!copying.copying || copying.block == point.block)
      continue;
    const uint32_t copyingDepth = cache_.chainLength(copying.block);
    if (copyingDepth > baseDepth && copyingDepth <= depth &&
        copyingDepth <= point.chain.size() && point.chain[copyingDepth - 1] == copying.block) {
      base = copying.block;
      baseDepth = copyingDepth;
    }
  }
  point.base = base;
  const uint32_t progress = depth > baseDepth ? depth - baseDepth : 0;
  return uint64_t{progress} * KvCache::pageTokens >= kMinimumTokens;
}

bool WriteBehind::settle(uint64_t block, PersistStatus status) {
  if (status == PersistStatus::Started || status == PersistStatus::Busy)
    return false;
  queued_.erase(block);
  // A point that landed may be a deeper base for those waiting.
  if (status == PersistStatus::Durable)
    for (Point &point : waiting_)
      point.base = 0;
  switch (status) {
  case PersistStatus::Durable:
    ++counters_.durable;
    break;
  case PersistStatus::Unneeded:
    ++counters_.unneeded;
    break;
  case PersistStatus::Refused:
    ++counters_.refused;
    break;
  case PersistStatus::Started:
  case PersistStatus::Busy:
    break;
  }
  return true;
}

bool WriteBehind::run(double now) {
  stalled_ = false;
  if (!cache_.persistent())
    return false;
  sampleWrites(now);
  if (limited_)
    return false;
  bool settled = false;
  for (auto point = waiting_.begin(); point != waiting_.end();) {
    // Measured again: its base may have gone, or a point before it landed.
    if (!point->head)
      point->due = fallsDue(*point) ? std::min(point->due, now) : kNever;
    if (point->due > now) {
      ++point;
      continue;
    }
    const PersistStatus status = cache_.persist(point->block);
    if (status == PersistStatus::Started)
      point->copying = true;
    if (!settle(point->block, status)) {
      stalled_ = true;
      break;
    }
    point = waiting_.erase(point);
    settled = true;
  }
  return settled;
}

bool WriteBehind::flush() {
  while (!waiting_.empty()) {
    Point &point = waiting_.back();
    const PersistStatus status = cache_.persist(point.block);
    if (status == PersistStatus::Started)
      point.copying = true;
    if (!settle(point.block, status))
      return false;
    waiting_.pop_back();
  }
  return true;
}

std::optional<double> WriteBehind::nextWakeup() const {
  if (waiting_.empty() || stalled_)
    return std::nullopt;
  std::optional<double> due;
  for (const Point &point : waiting_)
    if (point.due != kNever && (!due || point.due < *due))
      due = point.due;
  if (!due)
    return std::nullopt;
  // A limit reached is looked at again with the next sample.
  if (limited_ && !written_.empty())
    return std::max(*due, written_.back().first + kSampleMilliseconds);
  return due;
}

WriteBehindSnapshot WriteBehind::snapshot() const noexcept {
  WriteBehindSnapshot result = counters_;
  result.waiting = static_cast<uint32_t>(waiting_.size());
  return result;
}

void WriteBehind::sampleWrites(double now) {
  const uint64_t written = cache_.diskWrittenBytes();
  if (written_.empty() || now - written_.back().first >= kSampleMilliseconds)
    written_.emplace_back(now, written);
  while (written_.size() > 1 && now - written_[1].first >= kHourMilliseconds)
    written_.pop_front();
  limited_ = written - written_.front().second >= hourlyBytes_;
}

} // namespace richengine::engine
