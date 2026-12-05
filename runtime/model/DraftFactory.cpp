// The draft runtime factory — the one translation unit that parses every
// draft implementation's header. The engine's encode paths program the
// draft through DraftRuntime's virtual interface, so the per-kind
// construction dispatch lives here alone.

#include "model/ModelFactory.hpp"

#include "Env.hpp"
#include "model/DFlashTwo8width.hpp"
#include "model/DFlashTwo16width.hpp"
#include "model/DFlashV1Draft.hpp"
#include "model/DSparkDraft.hpp"
#include "model/DSplineDraft.hpp"
#include "model/DraftRuntime.hpp"
#include "model/MaxwellMtpDraft.hpp"
#include "model/NemotronMtpDraft.hpp"
#include "model/Qwen4MtpDraft.hpp"
#include "model/NullDraft.hpp"

#include <type_traits>
#include <utility>
#include <variant>

namespace richengine::model {

std::unique_ptr<DraftRuntime> makeDraftRuntime(
    const DraftWeights &weights, const DFlashDraftLayout &layout,
    metal::MetalBackend &backend, const ops::ExecutionPlans &operators) {
  return std::visit(
      [&](const auto &w) -> std::unique_ptr<DraftRuntime> {
        using Weights = std::decay_t<decltype(w)>;
        if constexpr (std::is_same_v<Weights, NullDraftWeights>) {
          return std::make_unique<NullDraft>();
        } else {
          // RICHENGINE_NO_DRAFT: force non-speculative decode — the oracle
          // for verify-stride hunts.
          if (envFlag("RICHENGINE_NO_DRAFT"))
            return std::make_unique<NullDraft>();
          // DFlash2 decoders take a dedicated width pathway by trained
          // block: block-8 runs the upstream-native 8-row tile, wider
          // blocks keep the compiled sixteen.
          if constexpr (std::is_same_v<Weights, DFlashDraftWeights>) {
            if (layout.blockSize <= DFlashTwo8width::kTrainedVerifyWidth)
              return std::make_unique<DFlashTwo8width>(w, backend, operators);
            return std::make_unique<DFlashTwo16width>(w, backend, operators);
          } else if constexpr (std::is_same_v<Weights, DFlashV1DraftWeights>) {
            return std::make_unique<DFlashV1Draft>(w, backend, operators);
          } else if constexpr (std::is_same_v<Weights, DSparkDraftWeights>) {
            return std::make_unique<DSparkDraft>(w, backend, operators);
          } else if constexpr (std::is_same_v<Weights, DSplineDraftWeights>) {
            return std::make_unique<DSplineDraft>(w, backend, operators);
          } else if constexpr (std::is_same_v<Weights,
                                              MaxwellMtpDraftWeights>) {
            return std::make_unique<MaxwellMtpDraft>(w, backend, operators);
          } else if constexpr (std::is_same_v<Weights,
                                               NemotronMtpDraftWeights>) {
            return std::make_unique<NemotronMtpDraft>(w, backend, operators);
          } else {
            static_assert(
                std::is_same_v<Weights, Qwen4MtpDraftWeights>,
                "every draft weights alternative constructs its runtime");
            return std::make_unique<Qwen4MtpDraft>(w, backend, operators);
          }
        }
      },
      weights);
}

} // namespace richengine::model
