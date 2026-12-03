#pragma once

// Regime-adaptive control for Nemotron's expert lookahead. The controller
// owns policy only: the engine's memory control pass supplies pressure
// samples, and the model encoder reads the resulting hint state. Exact
// routed-demand expert staging remains authoritative in every state.

#include <atomic>
#include <cstdint>
#include <mutex>

namespace richengine::model {

inline constexpr double kExpertLookaheadEnterDwellMilliseconds = 1000.0;
inline constexpr double kExpertLookaheadExitDwellMilliseconds = 5000.0;

enum class ExpertLookaheadOverride : uint8_t {
  // Unset RICHENGINE_EXPERT_LOOKAHEAD: memory pressure decides.
  Adaptive,
  // RICHENGINE_EXPERT_LOOKAHEAD=0.
  ForcedOff,
  // RICHENGINE_EXPERT_LOOKAHEAD=1 (or another nonzero value, the historical
  // override spelling).
  ForcedOn,
};

enum class ExpertLookaheadTransition : uint8_t {
  None,
  Enabled,
  Disabled,
};

struct ExpertLookaheadSnapshot final {
  ExpertLookaheadOverride overrideMode = ExpertLookaheadOverride::Adaptive;
  bool active = false;
  bool pressure = false;
  uint64_t pressureSamples = 0;
  uint64_t enableTransitions = 0;
  uint64_t disableTransitions = 0;
  double pressureForMilliseconds = 0.0;
  double normalForMilliseconds = 0.0;
  double enterDwellMilliseconds = kExpertLookaheadEnterDwellMilliseconds;
  double exitDwellMilliseconds = kExpertLookaheadExitDwellMilliseconds;
};

// Small hysteresis controller, independently testable from the process-wide
// environment instance. Entering pressure requires a short continuous dwell
// so one noisy sample does not change decode shape; leaving it requires a
// longer continuous normal dwell so pressure oscillation does not flap the
// prefetch pipeline.
class ExpertLookaheadController final {
public:
  explicit ExpertLookaheadController(
      ExpertLookaheadOverride overrideMode =
          ExpertLookaheadOverride::Adaptive,
      double enterDwellMilliseconds =
          kExpertLookaheadEnterDwellMilliseconds,
      double exitDwellMilliseconds =
          kExpertLookaheadExitDwellMilliseconds) noexcept;

  [[nodiscard]] bool active() const noexcept;
  [[nodiscard]] ExpertLookaheadTransition
  update(bool pressure, double nowMilliseconds);
  [[nodiscard]] ExpertLookaheadSnapshot snapshot() const;

private:
  ExpertLookaheadOverride overrideMode_;
  double enterDwellMilliseconds_;
  double exitDwellMilliseconds_;
  std::atomic<bool> adaptiveActive_{false};
  mutable std::mutex mutex_;
  bool pressure_ = false;
  bool havePressureSince_ = false;
  bool haveNormalSince_ = false;
  double pressureSinceMilliseconds_ = 0.0;
  double normalSinceMilliseconds_ = 0.0;
  double pressureForMilliseconds_ = 0.0;
  double normalForMilliseconds_ = 0.0;
  uint64_t pressureSamples_ = 0;
  uint64_t enableTransitions_ = 0;
  uint64_t disableTransitions_ = 0;
};

// The process-wide controller. Its override is fixed at first use from
// RICHENGINE_EXPERT_LOOKAHEAD, matching the process lifetime of the engine.
[[nodiscard]] ExpertLookaheadController &expertLookaheadController();
[[nodiscard]] bool expertLookaheadActive() noexcept;
ExpertLookaheadTransition
updateExpertLookaheadPressure(bool pressure, double nowMilliseconds);
[[nodiscard]] ExpertLookaheadSnapshot expertLookaheadSnapshot();

// Transition and hint-allocation diagnostics. Presence with any value other
// than "0" enables them, matching the other expert-stream trace switches.
[[nodiscard]] bool expertLookaheadTraceEnabled() noexcept;

} // namespace richengine::model
