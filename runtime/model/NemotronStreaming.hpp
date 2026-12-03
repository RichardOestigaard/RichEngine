#pragma once

// Bolt's streamed-expert default policy. Kept separate from the loader so
// boot-time memory estimation and the actual weight loader choose exactly
// the same geometry.

#include "model/TargetLayout.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <unistd.h>

namespace richengine::model {

[[nodiscard]] inline bool isBoltNemotronLayout(const TargetLayout &layout) noexcept {
  return layout.arch == "nemotron" && layout.layers == 88 &&
         layout.hiddenSize == 4096 && layout.experts == 496 &&
         layout.expertsPerToken == 9 && layout.moeLatentSize == 1024;
}

[[nodiscard]] inline uint64_t hostPhysicalMemoryBytes() noexcept {
  const long pages = sysconf(_SC_PHYS_PAGES);
  const long pageSize = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || pageSize <= 0) return 0;
  return uint64_t(pages) * uint64_t(pageSize);
}

// RICHENGINE_EXPERT_OFFLOAD remains the explicit override: 0 disables
// streaming, another fraction/percentage selects that policy. Unset enables
// Bolt's measured offload40 configuration on machines with enough memory for
// the expanded expert working set. The threshold is deliberately physical,
// not the Metal budget: the arenas are lazy, but sustained decode can still
// materialize many host-backed expert slices.
[[nodiscard]] inline float nemotronExpertOffloadFraction(
    const TargetLayout &layout) noexcept {
  if (const char *value = std::getenv("RICHENGINE_EXPERT_OFFLOAD");
      value && *value) {
    char *end = nullptr;
    float fraction = std::strtof(value, &end);
    if (end == value || *end != '\0' || fraction <= 0.0F) return 0.0F;
    if (fraction > 1.0F) fraction /= 100.0F;
    return std::min(fraction, 1.0F);
  }
  constexpr uint64_t kBoltStreamingMinimumBytes = uint64_t{40} << 30;
  if (isBoltNemotronLayout(layout) &&
      hostPhysicalMemoryBytes() >= kBoltStreamingMinimumBytes)
    return 0.40F;
  return 0.0F;
}

} // namespace richengine::model
