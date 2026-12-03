#pragma once

// The canvas decode's state (RuntimeDiffusion.mm), read only when the
// target is a diffusion package: the step-chunking and exit-policy knobs,
// captured once from tuning, and the shared canvas arena built lazily on
// the first canvas decode. Extracted from RuntimeImpl.hpp so the canvas
// machinery parses only where it runs.

#include "Tuning.hpp"
#include "ModelPolicy.hpp"

#include <cstdint>
#include <memory>
#include <string_view>

namespace richengine::model {

struct DiffusionCanvasArena;
struct DiffusionLaneArena;

struct DiffusionState final {
  // Canvas step chunking and exit policy:
  // RICHENGINE_CANVAS_STEPS_PER_CMD (default 2, clamped to 1..4): denoise
  // steps encoded per command buffer; the stats and argmax rings carry one
  // slot per step so a mid-chunk early exit still drains in order — the
  // extra steps past it were dead compute only. 1 restores the old
  // encode/wait-per-step loop.
  const uint32_t canvasStepsPerCmd_ = modelPolicy().canvasStepsPerCmd;
  // RICHENGINE_CANVAS_PREFIX_EXIT (default 1; "0" disables): early exit
  // judges argmax stability over the prefix bounded by the first stop
  // token, so churn past it does not hold the canvas alive.
  const bool canvasPrefixExit_ = modelPolicy().canvasPrefixExit;
  // RICHENGINE_CANVAS_COMMIT_TAIL (default 1; "0" disables): the last
  // scheduled step encodes without canvas_entropy_accept — the commit
  // reads the row-stats argmax directly.
  const bool canvasCommitTail_ = modelPolicy().canvasCommitTail;
  // RICHENGINE_CANVAS_SPECULATIVE_PREFILL (default on; "0" disables): once
  // a drained step leaves the whole-canvas argmax unchanged, the encoder
  // commit prefill is encoded ahead of the formal exit on dedicated
  // buffers and skipped later if the commit mismatches.
  const bool canvasSpecPrefill_ = modelPolicy().canvasSpecPrefill;
  // RICHENGINE_CANVAS_PROFILE ("paper"|"balanced"|"fast"): bundles the
  // speed/quality knobs below for serve's --canvas-profile. Each knob's own
  // RICHENGINE_* variable wins over the profile when set.
  const std::string_view canvasProfile_ = modelPolicy().canvasProfile;
  // RICHENGINE_CANVAS_EXIT_STABLE (default 0.9; "0" disables): the
  // fraction-settled exit — at least this share of argmax-stable rows whose
  // mean entropy is under the confidence threshold commits early. Renoised
  // rows never settle on open-ended prompts, so the paper's strict
  // whole-canvas mean is otherwise unreachable.
  const float canvasExitStable_ = modelPolicy().canvasExitStable;
  // RICHENGINE_CANVAS_EXIT_DRIFT (default 0; "1" enables): fraction-settled
  // exit without the confidence check — commits a mostly-stable canvas's
  // argmax, freezing its churning minority early.
  const bool canvasDriftExit_ = modelPolicy().canvasDriftExit;
  // RICHENGINE_CANVAS_MAX_STEPS (default 0 = the manifest's 48): caps the
  // denoising schedule. Prose canvases never settle inside 48 steps, so
  // the cap is the speed/quality dial — 24 roughly doubles throughput.
  const uint32_t canvasMaxSteps_ = modelPolicy().canvasMaxSteps;
  // RICHENGINE_CANVAS_PROBE ("notrunk"|"notail"|"nosc"): a timing probe
  // that skips the named stage of every canvas step — the trunk pass, the
  // head+row-stats+accept tail, or the self-conditioning chain. Output is
  // garbage; use with CANVAS_TIMING to attribute the per-step cost.
  const std::string_view canvasProbe_ = tuning().canvasProbe;
  // shared_ptr, not unique_ptr: the pointer's deleter binds when the arena
  // is made, so the constructor's unwind path needs no complete type.
  std::shared_ptr<DiffusionCanvasArena> canvasArena_;
};

} // namespace richengine::model
