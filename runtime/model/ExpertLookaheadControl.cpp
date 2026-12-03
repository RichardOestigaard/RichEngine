#include "ExpertLookaheadControl.hpp"

#include <cstdlib>
#include <string_view>

namespace richengine::model {

namespace {

ExpertLookaheadOverride overrideFromEnvironment() {
  const char *value = std::getenv("RICHENGINE_EXPERT_LOOKAHEAD");
  if (!value || !*value) return ExpertLookaheadOverride::Adaptive;
  if (std::string_view(value) == "0") return ExpertLookaheadOverride::ForcedOff;
  return ExpertLookaheadOverride::ForcedOn;
}

} // namespace

ExpertLookaheadController::ExpertLookaheadController(
    ExpertLookaheadOverride overrideMode, double enterDwellMilliseconds,
    double exitDwellMilliseconds) noexcept
    : overrideMode_(overrideMode),
      enterDwellMilliseconds_(enterDwellMilliseconds),
      exitDwellMilliseconds_(exitDwellMilliseconds) {}

bool ExpertLookaheadController::active() const noexcept {
  if (overrideMode_ == ExpertLookaheadOverride::ForcedOn) return true;
  if (overrideMode_ == ExpertLookaheadOverride::ForcedOff) return false;
  return adaptiveActive_.load(std::memory_order_acquire);
}

ExpertLookaheadTransition
ExpertLookaheadController::update(bool pressure, double nowMilliseconds) {
  const std::lock_guard lock(mutex_);
  ++pressureSamples_;
  pressure_ = pressure;
  pressureForMilliseconds_ = 0.0;
  normalForMilliseconds_ = 0.0;

  ExpertLookaheadTransition transition = ExpertLookaheadTransition::None;
  if (pressure) {
    if (!havePressureSince_ || nowMilliseconds < pressureSinceMilliseconds_) {
      pressureSinceMilliseconds_ = nowMilliseconds;
      havePressureSince_ = true;
    }
    haveNormalSince_ = false;
    pressureForMilliseconds_ = nowMilliseconds - pressureSinceMilliseconds_;
    if (overrideMode_ == ExpertLookaheadOverride::Adaptive &&
        !adaptiveActive_.load(std::memory_order_acquire) &&
        pressureForMilliseconds_ >= enterDwellMilliseconds_) {
      adaptiveActive_.store(true, std::memory_order_release);
      ++enableTransitions_;
      transition = ExpertLookaheadTransition::Enabled;
    }
  } else {
    havePressureSince_ = false;
    // Inactive lookahead has no exit transition to dwell. Resetting the
    // normal timer here makes a later pressure episode start from a clean
    // inactive state rather than accumulating idle time.
    if (!adaptiveActive_.load(std::memory_order_acquire)) {
      haveNormalSince_ = false;
    } else {
      if (!haveNormalSince_ || nowMilliseconds < normalSinceMilliseconds_) {
        normalSinceMilliseconds_ = nowMilliseconds;
        haveNormalSince_ = true;
      }
      normalForMilliseconds_ = nowMilliseconds - normalSinceMilliseconds_;
      if (overrideMode_ == ExpertLookaheadOverride::Adaptive &&
          normalForMilliseconds_ >= exitDwellMilliseconds_) {
        adaptiveActive_.store(false, std::memory_order_release);
        ++disableTransitions_;
        transition = ExpertLookaheadTransition::Disabled;
        haveNormalSince_ = false;
        normalForMilliseconds_ = 0.0;
      }
    }
  }
  return transition;
}

ExpertLookaheadSnapshot ExpertLookaheadController::snapshot() const {
  const std::lock_guard lock(mutex_);
  return {
      overrideMode_,
      active(),
      pressure_,
      pressureSamples_,
      enableTransitions_,
      disableTransitions_,
      pressureForMilliseconds_,
      normalForMilliseconds_,
      enterDwellMilliseconds_,
      exitDwellMilliseconds_,
  };
}

ExpertLookaheadController &expertLookaheadController() {
  static ExpertLookaheadController controller(overrideFromEnvironment());
  return controller;
}

bool expertLookaheadActive() noexcept {
  return expertLookaheadController().active();
}

ExpertLookaheadTransition
updateExpertLookaheadPressure(bool pressure, double nowMilliseconds) {
  return expertLookaheadController().update(pressure, nowMilliseconds);
}

ExpertLookaheadSnapshot expertLookaheadSnapshot() {
  return expertLookaheadController().snapshot();
}

bool expertLookaheadTraceEnabled() noexcept {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_LOOKAHEAD_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

} // namespace richengine::model
