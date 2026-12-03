#include "TestChecks.hpp"
#include "model/ane/DSparkContract.hpp"

#include <iostream>
#include <string>
#include <vector>

using richengine::model::ane::DSparkArtifactContract;
using richengine::model::ane::DSparkGeometry;
using richengine::model::ane::requireDSparkArtifact;
using richengine::model::ane::requireDSparkGeometry;
using richengine::model::ane::validateDSparkArtifact;
using richengine::model::ane::validateDSparkGeometry;
using richengine::test::rejects;
using richengine::test::require;

namespace {

DSparkGeometry productionGeometry() {
  return {
      .lanes = 1,
      .queryRows = 16,
      .hiddenSize = 2048,
      .layers = 5,
      .kvHeads = 8,
      .queryHeads = 32,
      .headDimension = 64,
      .slidingWindow = 2048,
      .ringModulus = 4096,
      .proposalLimit = 9,
      .ropeInterleaved = true,
  };
}

bool hasError(const std::vector<std::string> &errors, const std::string &part) {
  for (const std::string &error : errors)
    if (error.find(part) != std::string::npos)
      return true;
  return false;
}

void geometryValidation() {
  const DSparkGeometry valid = productionGeometry();
  require(validateDSparkGeometry(valid).empty(), "valid geometry was rejected");
  requireDSparkGeometry(valid);

  DSparkGeometry invalid = valid;
  invalid.queryHeads = 30;
  require(hasError(validateDSparkGeometry(invalid), "multiple of kvHeads"),
          "head grouping mismatch was accepted");

  invalid = valid;
  invalid.slidingWindow = invalid.ringModulus + 1;
  require(hasError(validateDSparkGeometry(invalid), "cannot exceed ringModulus"),
          "oversized sliding window was accepted");

  invalid = valid;
  invalid.proposalLimit = invalid.queryRows + 1;
  require(hasError(validateDSparkGeometry(invalid), "cannot exceed queryRows"),
          "oversized proposal limit was accepted");

  invalid = valid;
  invalid.lanes = 0;
  rejects([&] { requireDSparkGeometry(invalid); }, "lanes must be positive",
          "zero lanes did not throw");
}

void artifactValidation() {
  const DSparkGeometry geometry = productionGeometry();
  DSparkArtifactContract artifact{
      .artifactVersion = 1,
      .dtype = "float16",
      .keyLayout = "layer-lane-head-slot-dim",
      .valueLayout = "layer-lane-head-dim-slot",
      .geometry = geometry,
  };
  require(validateDSparkArtifact(artifact, geometry).empty(),
          "valid artifact was rejected");
  requireDSparkArtifact(artifact, geometry);

  artifact.dtype = "float32";
  require(hasError(validateDSparkArtifact(artifact, geometry), "unsupported dtype"),
          "fp32 artifact was accepted");
  artifact.dtype = "float16";
  artifact.keyLayout = "lane-head-slot-dim";
  require(hasError(validateDSparkArtifact(artifact, geometry), "unsupported key layout"),
          "wrong key layout was accepted");
  artifact.keyLayout = "layer-lane-head-slot-dim";
  artifact.artifactVersion = 2;
  rejects([&] { requireDSparkArtifact(artifact, geometry); },
          "unsupported artifact version", "artifact version 2 did not throw");

  artifact.artifactVersion = 1;
  DSparkGeometry changed = geometry;
  changed.lanes = 2;
  require(hasError(validateDSparkArtifact(artifact, changed), "does not match"),
          "lane geometry mismatch was accepted");
}

} // namespace

int main() {
  geometryValidation();
  artifactValidation();
  std::cout << "ane-dspark-contract: ok\n";
  return 0;
}
