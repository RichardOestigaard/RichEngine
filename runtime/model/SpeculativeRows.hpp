#pragma once

// The chain verify's row-planning contract: a lane never offers or verifies
// rows past the tokens it may still retain. Every proposer — neural draft,
// bypass fill, n-gram chain or forced span — fits inside this envelope.
#include "metal/abi/ExecutionGeometry.h"

#include <cstdint>

namespace richengine::model {

struct SpeculativeRowPlan final {
  uint32_t proposals = 0;
  uint32_t liveRows = 0;
};

[[nodiscard]] constexpr SpeculativeRowPlan
speculativeRowPlan(uint32_t proposalBudget, uint32_t maximumRetained) noexcept {
  const uint32_t retainableProposals =
      maximumRetained ? maximumRetained - 1 : 0;
  const uint32_t blockBudget =
      proposalBudget < RICHENGINE_DRAFT_PROPOSAL_TOKENS
          ? proposalBudget
          : RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  const uint32_t proposals = blockBudget < retainableProposals
                                 ? blockBudget
                                 : retainableProposals;
  return {proposals, maximumRetained ? proposals + 1 : 0};
}

} // namespace richengine::model
