// The system memory scope, which Metal's public headers leave out: the only
// fence under which a running kernel sees a store of the CPU. This is the
// upstream host-step memory-ordering proof applied to exact expert staging.
#pragma METAL internals : enable
#include <metal_stdlib>

using namespace metal;

constexpr constant thread_scope kSystemScope = static_cast<thread_scope>(3);

struct ExpertStageSpinParams {
  ulong value;
  ulong loads;
};

struct ExpertStageConditionalSpinParams {
  ulong value;
  uint control;
  uint spins;
  uint flags;
  uint reserved;
};

// Two device-visible ulongs share each batch's cache-line-separated buffer:
// release[0] is the staging publication generation, release[1] its
// cancellation generation. Both increase monotonically for one layer/batch;
// modular comparison accepts the current generation or a later one while
// ignoring stale cancellation left by an older step. Cancellation is never a
// data publication: it exists so teardown and fatal error paths can end a
// spin whose fallback shared event is also being released.
inline bool expert_generation_reached(ulong observed, ulong target) {
  return observed - target < (ulong(1) << 63);
}

inline bool expert_stage_released(volatile coherent(system) device const ulong *release,
                                  ulong value) {
  return expert_generation_reached(release[0], value);
}

inline bool expert_stage_cancelled(volatile coherent(system) device const ulong *release,
                                   ulong value) {
  return expert_generation_reached(release[1], value);
}

// One thread keeps the GPU awake while exact expert bytes stage on the CPU.
// The staging worker raises release[0] immediately after it signals the
// batch's stageReady event. A bounded expiry is harmless because that event
// wait, encoded at the following command boundary, remains the correctness
// dependency. release.value is also the cancellation generation token.
kernel void expert_stage_wait(volatile coherent(system) device const ulong *released [[buffer(0)]],
                              constant ExpertStageSpinParams &release [[buffer(1)]]) {
  const uint budget = max(uint(release.loads), 1u);
  for (uint n = 0; n < budget; ++n) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
    if (expert_stage_released(released, release.value)) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
      return;
    }
    if (expert_stage_cancelled(released, release.value)) return;
  }
}

// Conditional exact-staging acceleration. release.control selects the skip
// classification: control[0] for an all-resident step, control[1] for a step
// whose resident hits the unified device pass already owns. Flag bit zero
// ignores that classification and covers even an all-resident host round
// trip. The loop is always finite. Normal expiry falls through to the shared
// event encoded in the next command piece; cancellation exits early for
// teardown/error publication of the same generation.
kernel void expert_stage_wait_conditional(volatile coherent(system) device const ulong *released [[buffer(0)]],
                                          device const uint *control [[buffer(1)]],
                                          constant ExpertStageConditionalSpinParams &release [[buffer(2)]]) {
  if ((release.flags & 1u) == 0 && control[release.control != 0 ? 1 : 0] != 0)
    return;
  const uint budget = max(release.spins, 1u);
  for (uint n = 0; n < budget; ++n) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
    if (expert_stage_released(released, release.value)) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
      return;
    }
    if (expert_stage_cancelled(released, release.value)) return;
  }
}
