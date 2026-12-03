#include "metal/abi/KernelABI.h"
#include "metal/abi/DraftAttention.h"
#include "metal/abi/StepPack.h"

// Fixed-shape input conversion for the ANE DSpark backbone. The GPU draft's
// compute tensors stay bf16/fp32; these kernels write the artifact's fp16
// copies in-place in dedicated memory, so transport binding never repacks or
// transposes data on the host.

kernel void draft_ane_embedded_fp16(
    device const bfloat *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    constant uint &elements [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  if (index < elements)
    output[index] = half(float(input[index]));
}

kernel void draft_ane_rope_fp16(
    device const float *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    constant uint &elements [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  if (index < elements)
    output[index] = half(input[index]);
}

kernel void draft_ane_zero_fp16(
    device half *output [[buffer(0)]],
    constant uint &elements [[buffer(1)]],
    uint index [[thread_position_in_grid]]) {
  if (index < elements)
    output[index] = half(0.0f);
}
kernel void draft_ane_final_bf16(
    device const half *input [[buffer(0)]],
    device bfloat *output [[buffer(1)]],
    constant uint &elements [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  if (index < elements)
    output[index] = bfloat(float(input[index]));
}


// Additive context mask. A physical ring slot is valid exactly when it is
// covered by the live logical range [start, cache_length). The range is at
// most one ring long, so it covers either one physical interval or the two
// ends of the ring after wrapping.
kernel void draft_ane_context_mask(
    device half *mask [[buffer(0)]],
    device const DecodeStepPackLane *pack [[buffer(1)]],
    constant DraftAneMaskParams &params [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  const uint ring = params.ring_modulus;
  const uint lane = index / ring;
  if (lane >= params.lanes)
    return;
  const uint slot = index - lane * ring;
  uint cache_length = params.cache_length[lane];
  if (params.device_pack)
    cache_length = pack[lane].cache_length;
  const uint window = min(params.window, ring);
  const uint start =
      cache_length >= window - 1 ? cache_length - (window - 1) : 0;
  const uint count = cache_length - start;
  const uint physical_start = start % ring;
  const uint physical_end = physical_start + count;
  bool valid = false;
  if (physical_end > ring) {
    valid = slot < physical_end - ring || slot >= physical_start;
  } else {
    valid = slot >= physical_start && slot < physical_end;
  }
  // Large finite negative, not -inf: Apple's ANE authoring rules reject
  // infinite masks, while softmax still drives this mass to zero.
  mask[index] = valid ? half(0.0f) : half(-30000.0f);
}
