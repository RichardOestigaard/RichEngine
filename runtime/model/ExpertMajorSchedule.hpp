#pragma once

// Ordering of one over-capacity expert-major call: every already-resident
// expert first, then the misses. The routed per-expert outputs are
// independent until the final combine, so moving whole experts between
// staging batches does not change their values. Keeping the residents first
// also keeps a miss in an early batch from evicting a resident expert a later
// batch of the same call still needs.

#include <algorithm>
#include <cstdint>
#include <vector>

namespace richengine::model {

template <typename ResidentAt>
void orderExpertMajorResidentFirst(std::vector<uint32_t> &ids,
                                   ResidentAt residentAt) {
  std::stable_partition(ids.begin(), ids.end(), residentAt);
}

} // namespace richengine::model
