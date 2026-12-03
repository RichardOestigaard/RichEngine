#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace richengine::model::ane {

// The fixed geometry a DSpark ANE backbone artifact was exported for. This
// type is deliberately independent of Metal, Objective-C and environment
// configuration so artifact compatibility can be tested in isolation.
struct DSparkGeometry {
  uint32_t lanes = 0;
  uint32_t queryRows = 0;
  uint32_t hiddenSize = 0;
  uint32_t layers = 0;
  uint32_t kvHeads = 0;
  uint32_t queryHeads = 0;
  uint32_t headDimension = 0;
  uint32_t slidingWindow = 0;
  uint32_t ringModulus = 0;
  uint32_t proposalLimit = 0;
  bool ropeInterleaved = false;

  bool operator==(const DSparkGeometry &) const = default;
};

struct DSparkArtifactContract {
  uint32_t artifactVersion = 1;
  std::string dtype;
  std::string keyLayout;
  std::string valueLayout;
  DSparkGeometry geometry;
};

inline constexpr uint32_t kDSparkArtifactVersion = 1;
inline constexpr std::string_view kDSparkArtifactDtype = "float16";
inline constexpr std::string_view kDSparkKeyLayout = "layer-lane-head-slot-dim";
inline constexpr std::string_view kDSparkValueLayout = "layer-lane-head-dim-slot";

[[nodiscard]] std::vector<std::string> validateDSparkGeometry(
    const DSparkGeometry &geometry);
void requireDSparkGeometry(const DSparkGeometry &geometry);

[[nodiscard]] std::vector<std::string> validateDSparkArtifact(
    const DSparkArtifactContract &artifact, const DSparkGeometry &expected);
void requireDSparkArtifact(const DSparkArtifactContract &artifact,
                           const DSparkGeometry &expected);

} // namespace richengine::model::ane
