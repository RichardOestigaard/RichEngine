#pragma once

// The chained MTP drafts' pass-count policy, shared by the draft encoders,
// their selectors and the runtime's verify-row cap. RICHENGINE_MTP_PASSES
// bisects the chain depth directly; RICHENGINE_MTP_PASS_CAP is the
// production cost ceiling the adaptive proposal budget modulates inside.

#include "Env.hpp"

#include <algorithm>
#include <cstdint>
#include <span>

namespace richengine::model {

[[nodiscard]] inline uint32_t mtpEnvironmentPassCap(uint32_t proposalLimit) {
  static const uint32_t envPasses =
      envUint("RICHENGINE_MTP_PASSES", ~uint32_t{0});
  return std::min(proposalLimit, envPasses);
}

[[nodiscard]] inline uint32_t
mtpDraftPassCount(uint32_t environmentCap, uint32_t proposalLimit,
                  std::span<const uint32_t> passLimits, uint32_t lane) {
  const uint32_t requested =
      passLimits.empty() ? proposalLimit : std::max(passLimits[lane], 1u);
  return std::min(environmentCap, requested);
}

[[nodiscard]] inline uint32_t
mtpRuntimePassLimit(uint32_t proposalLimit, bool adaptiveProposals,
                    uint32_t proposalBudget) {
  static const uint32_t passCap = envUint("RICHENGINE_MTP_PASS_CAP", 2);
  const uint32_t ceiling =
      std::min(passCap, mtpEnvironmentPassCap(proposalLimit));
  if (!ceiling) return 0;
  return adaptiveProposals ? std::clamp(proposalBudget, 1u, ceiling) : ceiling;
}

} // namespace richengine::model
