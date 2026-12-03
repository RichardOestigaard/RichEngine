// The system memory scope, which Metal's public headers leave out: the only
// fence under which a running kernel sees a store of the CPU. This is the
// upstream host-step memory-ordering proof applied to exact expert staging.
#pragma METAL internals : enable
#include <metal_stdlib>

using namespace metal;

constexpr constant thread_scope kSystemScope = static_cast<thread_scope>(3);

// One thread keeps the GPU awake while exact expert bytes stage on the CPU.
// The staging worker raises released[0] immediately before it signals the
// batch's stageReady event. The spin itself orders nothing — the event wait
// after it remains the correctness dependency — but an active GPU starts the
// staged pass without the idle wake-up and clock-recovery latency measured
// behind ordinary shared-event waits. release.y bounds the spin; expiry is
// harmless because the event wait still enforces staging completion.
kernel void expert_stage_wait(volatile coherent(system) device const uint *released [[buffer(0)]],
                              constant uint2 &release [[buffer(1)]]) {
  for (uint n = 0; release.y == 0 || n < release.y; ++n) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
    if (as_type<int>(released[0] - release.x) >= 0) return;
  }
}

// Conditional exact-staging acceleration. release.y selects the skip
// classification: control[0] for an all-resident step, control[1] for a step
// whose resident hits the unified device pass already owns. release.w!=0
// ignores that classification: the authoritative shared event still exists,
// so the active poll must cover even an all-resident host round trip. Otherwise
// the CPU's release store publishes the slot-table writes and this system-scope
// acquire loop orders as much of the following pass as it can observe. The
// loop is deliberately bounded: correctness is always enforced by the shared
// event wait encoded after it. An unbounded spin can survive process teardown
// forever when the CPU staging thread is killed before publishing release.z.
kernel void expert_stage_wait_conditional(volatile coherent(system) device const uint *released [[buffer(0)]],
                                          device const uint *control [[buffer(1)]],
                                          constant uint4 &release [[buffer(2)]]) {
  if (release.w == 0 && control[release.y != 0 ? 1 : 0] != 0) return;
  for (uint n = 0; release.z == 0 || n < release.z; ++n) {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
    if (as_type<int>(released[0] - release.x) >= 0) {
      atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, kSystemScope);
      return;
    }
  }
}
