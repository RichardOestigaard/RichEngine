#include "model/ane/DSparkPolicy.hpp"

namespace richengine::model::ane {
namespace {

std::string_view aneRejection(const DraftBackendFacts &facts) {
  if (!facts.dsparkLayout)
    return "not-dspark";
  if (!facts.greedy)
    return "sampled";
  if (!facts.unconstrained)
    return "constrained";
  if (!facts.penaltiesFree)
    return "penalized";
  if (!facts.textOnly)
    return "not-text-only";
  if (!facts.lanes)
    return "empty-batch";
  if (!facts.artifactLoaded)
    return "artifact-missing";
  if (!facts.artifactLaneSupported)
    return "lane-width-unsupported";
  if (!facts.shadowStateValid)
    return "shadow-state-invalid";
  if (!facts.transportHealthy)
    return "transport-unhealthy";
  return {};
}

DraftBackendDecision fallback(const DraftBackendFacts &facts,
                              std::string_view reason) {
  if (facts.gpuDraftAvailable || facts.gpuPredraftAvailable)
    return {DraftBackend::GpuDraft, reason};
  if (facts.ngramAvailable)
    return {DraftBackend::Ngram, reason};
  return {DraftBackend::GpuDraft, reason};
}

} // namespace

DraftBackendDecision chooseDraftBackend(const DraftBackendFacts &facts) {
  if (facts.explicitAneEnabled) {
    const std::string_view rejected = aneRejection(facts);
    if (rejected.empty())
      return {DraftBackend::AneDSpark, "ane-eligible"};
    return fallback(facts, rejected);
  }
  if (facts.gpuPredraftAvailable)
    return {DraftBackend::GpuDraft, "gpu-predraft-available"};
  if (facts.gpuDraftAvailable)
    return {DraftBackend::GpuDraft, "gpu-draft-default"};
  if (facts.ngramAvailable)
    return {DraftBackend::Ngram, "ngram-fallback"};
  return {DraftBackend::GpuDraft, "gpu-draft-only-path"};
}

std::string_view draftBackendName(DraftBackend backend) {
  switch (backend) {
  case DraftBackend::AneDSpark:
    return "ane-dspark";
  case DraftBackend::GpuDraft:
    return "gpu-draft";
  case DraftBackend::Ngram:
    return "ngram";
  }
  return "unknown";
}

} // namespace richengine::model::ane
