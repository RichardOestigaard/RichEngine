#include "model/ane/DSparkContract.hpp"

#include <sstream>
#include <stdexcept>

namespace richengine::model::ane {
namespace {

void checkPositive(std::vector<std::string> &errors, const char *name,
                   uint32_t value) {
  if (!value)
    errors.push_back(std::string(name) + " must be positive");
}

[[noreturn]] void throwErrors(const std::vector<std::string> &errors) {
  std::ostringstream message;
  message << "invalid ANE DSpark contract";
  for (const std::string &error : errors)
    message << "; " << error;
  throw std::invalid_argument(message.str());
}

} // namespace

std::vector<std::string> validateDSparkGeometry(
    const DSparkGeometry &geometry) {
  std::vector<std::string> errors;
  checkPositive(errors, "lanes", geometry.lanes);
  checkPositive(errors, "queryRows", geometry.queryRows);
  checkPositive(errors, "hiddenSize", geometry.hiddenSize);
  checkPositive(errors, "layers", geometry.layers);
  checkPositive(errors, "kvHeads", geometry.kvHeads);
  checkPositive(errors, "queryHeads", geometry.queryHeads);
  checkPositive(errors, "headDimension", geometry.headDimension);
  checkPositive(errors, "slidingWindow", geometry.slidingWindow);
  checkPositive(errors, "ringModulus", geometry.ringModulus);
  checkPositive(errors, "proposalLimit", geometry.proposalLimit);
  if (geometry.kvHeads && geometry.queryHeads % geometry.kvHeads)
    errors.push_back("queryHeads must be a multiple of kvHeads");
  if (geometry.ringModulus && geometry.slidingWindow > geometry.ringModulus)
    errors.push_back("slidingWindow cannot exceed ringModulus");
  if (geometry.queryRows && geometry.proposalLimit > geometry.queryRows)
    errors.push_back("proposalLimit cannot exceed queryRows");
  return errors;
}

void requireDSparkGeometry(const DSparkGeometry &geometry) {
  if (const std::vector<std::string> errors = validateDSparkGeometry(geometry);
      !errors.empty())
    throwErrors(errors);
}

std::vector<std::string> validateDSparkArtifact(
    const DSparkArtifactContract &artifact, const DSparkGeometry &expected) {
  std::vector<std::string> errors = validateDSparkGeometry(artifact.geometry);
  if (artifact.artifactVersion != kDSparkArtifactVersion)
    errors.push_back("unsupported artifact version " +
                     std::to_string(artifact.artifactVersion));
  if (artifact.dtype != kDSparkArtifactDtype)
    errors.push_back("unsupported dtype '" + artifact.dtype + "'");
  if (artifact.keyLayout != kDSparkKeyLayout)
    errors.push_back("unsupported key layout '" + artifact.keyLayout + "'");
  if (artifact.valueLayout != kDSparkValueLayout)
    errors.push_back("unsupported value layout '" + artifact.valueLayout + "'");
  if (!(artifact.geometry == expected))
    errors.push_back("artifact geometry does not match the runtime draft");
  return errors;
}

void requireDSparkArtifact(const DSparkArtifactContract &artifact,
                           const DSparkGeometry &expected) {
  if (const std::vector<std::string> errors =
          validateDSparkArtifact(artifact, expected);
      !errors.empty())
    throwErrors(errors);
}

} // namespace richengine::model::ane
