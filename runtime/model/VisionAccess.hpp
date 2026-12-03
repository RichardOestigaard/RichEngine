#pragma once

#include "QwenVision.hpp"
#include "LfmVision.hpp"
#include "NemotronVision.hpp"
#include "ops/Vision.hpp"
#include "ops/LfmVision.hpp"
#include "ops/NemotronVision.hpp"

#include <cstdint>
#include <type_traits>
#include <variant>

namespace richengine::model {

namespace detail {
using VisionVariant =
    std::variant<QwenVisionWeights, LfmVisionWeights, NemotronVisionWeights>;
}

// Uniform read access to whichever vision tower a package carries. The towers
// share their accounting fields but not their ops types; these visitors keep
// callers out of the variant without widening the runtime's encoder interface.

// The bytes the tower's loaded weight images actually allocated.
[[nodiscard]] inline uint64_t
visionAllocatedBytes(const detail::VisionVariant &vision) noexcept {
  return std::visit(
      [](const auto &weights) { return weights.actualAllocatedBytes; }, vision);
}

// The language-model hidden width of one embedding row the tower writes.
[[nodiscard]] inline uint32_t
visionOutputHiddenSize(const detail::VisionVariant &vision) noexcept {
  return std::visit(
      [](const auto &weights) { return weights.tensors.layout.outputHiddenSize; },
      vision);
}

// The encoder arena's footprint for at most `maximumPatches` in one image.
[[nodiscard]] inline uint64_t
visionScratchBytes(const detail::VisionVariant &vision, uint32_t maximumPatches) {
  return std::visit(
      [maximumPatches](const auto &weights) -> uint64_t {
        using Weights = std::decay_t<decltype(weights)>;
        if constexpr (std::is_same_v<Weights, QwenVisionWeights>) {
          return ops::Vision::scratchBytes(weights.tensors.layout, maximumPatches);
        } else if constexpr (std::is_same_v<Weights, LfmVisionWeights>) {
          return ops::LfmVision::scratchBytes(weights.tensors.layout, maximumPatches);
        } else {
          return ops::NemotronVision::scratchBytes(weights.tensors.layout,
                                                   maximumPatches);
        }
      },
      vision);
}

// Embedding rows are written in whole merger tiles. Only the Qwen encoder
// exposes the count as a class static; the LFM and Nemotron encoders validate
// their output buffers against that shared tiling directly, so the fallback
// here is the same row count rather than a family-specific guess.
[[nodiscard]] inline uint32_t
visionEmbeddingRows(const detail::VisionVariant &vision, ops::ImageGrid grid) noexcept {
  return std::visit(
      [grid](const auto &weights) -> uint32_t {
        using Weights = std::decay_t<decltype(weights)>;
        if constexpr (std::is_same_v<Weights, QwenVisionWeights>) {
          return ops::Vision::embeddingRows(grid);
        } else if constexpr (std::is_same_v<Weights, LfmVisionWeights>) {
          // ops::LfmVision has no family-static row count.
          return ops::Vision::embeddingRows(grid);
        } else {
          // ops::NemotronVision has no family-static row count either.
          return ops::Vision::embeddingRows(grid);
        }
      },
      vision);
}

} // namespace richengine::model
