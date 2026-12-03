#pragma once

// RICHENGINE_DECODE_I4B's direct packed-int4 Q4_0 weight layout. Presence of
// the environment variable enables both the load-time repack and the decode
// dispatch; the descriptor bit keeps the layout explicit inside the image.
#include "Env.hpp"

#include <cstdint>
#include <string_view>

namespace richengine {

inline constexpr uint32_t kGgufDescriptorI4b = 1u;
inline constexpr uint32_t kGgufDescriptorOqI4b = 2u;

[[nodiscard]] inline bool decodeI4bEnabled() {
  static const bool enabled = envFlag("RICHENGINE_DECODE_I4B");
  return enabled;
}

// The first vertical slice covers dense FFN projections only. Expert slabs,
// shared experts, attention projections and output heads keep their tiled
// GGUF planes: their kernels do not read the i4b layout.
// RICHENGINE_OQ_I4B authors 4-bit/group64 oQ projection segments in the
// hardware-native K64 scale layout instead of the staged AF4 tile layout.
[[nodiscard]] inline bool oqI4bEnabled() {
  static const bool enabled = envFlag("RICHENGINE_OQ_I4B");
  return enabled;
}

[[nodiscard]] inline bool decodeI4bProjection(std::string_view name) {
  const auto ends = [&](std::string_view suffix) {
    return name.size() >= suffix.size() && name.substr(name.size() - suffix.size()) == suffix;
  };
  return ends("ffn_gate.weight") || ends("ffn_up.weight") || ends("ffn_down.weight");
}

} // namespace richengine
