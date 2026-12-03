#include "TestChecks.hpp"
#include "model/ane/DSparkPolicy.hpp"

#include <iostream>

using richengine::model::ane::DraftBackend;
using richengine::model::ane::DraftBackendDecision;
using richengine::model::ane::DraftBackendFacts;
using richengine::model::ane::chooseDraftBackend;
using richengine::model::ane::draftBackendName;
using richengine::test::require;

namespace {

DraftBackendFacts eligibleFacts() {
  return {
      .explicitAneEnabled = true,
      .dsparkLayout = true,
      .greedy = true,
      .unconstrained = true,
      .penaltiesFree = true,
      .textOnly = true,
      .lanes = 1,
      .artifactLoaded = true,
      .artifactLaneSupported = true,
      .shadowStateValid = true,
      .transportHealthy = true,
      .gpuDraftAvailable = true,
      .gpuPredraftAvailable = true,
      .ngramAvailable = true,
  };
}

void requireDecision(const DraftBackendFacts &facts, DraftBackend backend,
                     std::string_view reason) {
  const DraftBackendDecision decision = chooseDraftBackend(facts);
  require(decision.backend == backend, "unexpected draft backend");
  require(decision.reason == reason, "unexpected draft backend reason");
}

} // namespace

int main() {
  requireDecision(eligibleFacts(), DraftBackend::AneDSpark, "ane-eligible");
  require(draftBackendName(DraftBackend::AneDSpark) == "ane-dspark",
          "wrong ANE backend name");

  DraftBackendFacts facts = eligibleFacts();
  facts.greedy = false;
  requireDecision(facts, DraftBackend::GpuDraft, "sampled");

  facts = eligibleFacts();
  facts.unconstrained = false;
  requireDecision(facts, DraftBackend::GpuDraft, "constrained");

  facts = eligibleFacts();
  facts.penaltiesFree = false;
  requireDecision(facts, DraftBackend::GpuDraft, "penalized");

  facts = eligibleFacts();
  facts.textOnly = false;
  requireDecision(facts, DraftBackend::GpuDraft, "not-text-only");

  facts = eligibleFacts();
  facts.lanes = 4;
  facts.artifactLaneSupported = false;
  requireDecision(facts, DraftBackend::GpuDraft, "lane-width-unsupported");

  facts = eligibleFacts();
  facts.shadowStateValid = false;
  requireDecision(facts, DraftBackend::GpuDraft, "shadow-state-invalid");

  facts = eligibleFacts();
  facts.transportHealthy = false;
  requireDecision(facts, DraftBackend::GpuDraft, "transport-unhealthy");

  facts = eligibleFacts();
  facts.artifactLoaded = false;
  facts.gpuDraftAvailable = false;
  facts.gpuPredraftAvailable = false;
  requireDecision(facts, DraftBackend::Ngram, "artifact-missing");

  facts = eligibleFacts();
  facts.explicitAneEnabled = false;
  requireDecision(facts, DraftBackend::GpuDraft, "gpu-predraft-available");

  facts.gpuPredraftAvailable = false;
  requireDecision(facts, DraftBackend::GpuDraft, "gpu-draft-default");

  facts.gpuDraftAvailable = false;
  requireDecision(facts, DraftBackend::Ngram, "ngram-fallback");

  facts.ngramAvailable = false;
  requireDecision(facts, DraftBackend::GpuDraft, "gpu-draft-only-path");

  std::cout << "ane-dspark-policy: ok\n";
  return 0;
}
