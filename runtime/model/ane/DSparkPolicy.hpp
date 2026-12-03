#pragma once

#include <cstdint>
#include <string_view>

namespace richengine::model::ane {

enum class DraftBackend {
  AneDSpark,
  GpuDraft,
  Ngram,
};

struct DraftBackendFacts {
  bool explicitAneEnabled = false;
  bool dsparkLayout = false;
  bool greedy = false;
  bool unconstrained = false;
  bool penaltiesFree = false;
  bool textOnly = false;
  uint32_t lanes = 0;
  bool artifactLoaded = false;
  bool artifactLaneSupported = false;
  bool shadowStateValid = false;
  bool transportHealthy = false;
  bool gpuDraftAvailable = true;
  bool gpuPredraftAvailable = false;
  bool ngramAvailable = false;
};

struct DraftBackendDecision {
  DraftBackend backend = DraftBackend::GpuDraft;
  std::string_view reason;
};

[[nodiscard]] DraftBackendDecision chooseDraftBackend(
    const DraftBackendFacts &facts);
[[nodiscard]] std::string_view draftBackendName(DraftBackend backend);

} // namespace richengine::model::ane
