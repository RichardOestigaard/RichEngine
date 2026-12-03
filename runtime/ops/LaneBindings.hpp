#pragma once

#include "metal/abi/ExecutionGeometry.h"
#include "metal/CommandGraph.hpp"

#include <array>
#include <span>
#include <stdexcept>

namespace richengine::ops {

// Batched kernels bind one buffer per lane for each per-lane state tensor and
// index them by lane, so every slot must be bound even when fewer lanes run.
template <class Bindings>
inline void appendLaneBindings(Bindings &bindings,
                               std::span<const metal::MetalBuffer> first,
                               std::span<const metal::MetalBuffer> second) {
  constexpr size_t lanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
  if (first.size() != lanes || second.size() != lanes)
    throw std::invalid_argument("lane bindings must cover every lane");
  bindings.insert(bindings.end(), first.begin(), first.end());
  bindings.insert(bindings.end(), second.begin(), second.end());
}

// A per-lane buffer of each lane of `lanes` (at least one), and lane 0's in
// every slot past them, as a padded lane binds.
inline std::array<metal::MetalBuffer, RICHENGINE_MAXIMUM_BATCH_WIDTH>
laneBindings(std::span<const metal::MetalBuffer> lanes) {
  if (lanes.empty() || lanes.size() > RICHENGINE_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("lane bindings must name 1 to every lane");
  std::array<metal::MetalBuffer, RICHENGINE_MAXIMUM_BATCH_WIDTH> result;
  for (size_t lane = 0; lane < result.size(); ++lane)
    result[lane] = lanes[lane < lanes.size() ? lane : 0];
  return result;
}

template <class Bindings>
inline void appendLaneBindings(Bindings &bindings,
                               std::span<const metal::MetalBuffer> lanes) {
  const auto padded = laneBindings(lanes);
  bindings.insert(bindings.end(), padded.begin(), padded.end());
}

// One buffer bound in every lane slot: the per-lane dispatches whose grid
// never selects a lane past zero still owe every slot a binding.
template <class Bindings>
inline void appendLaneRepeat(Bindings &bindings,
                             const metal::MetalBuffer &buffer) {
  for (size_t lane = 0; lane < RICHENGINE_MAXIMUM_BATCH_WIDTH; ++lane)
    bindings.push_back(buffer);
}

} // namespace richengine::ops
