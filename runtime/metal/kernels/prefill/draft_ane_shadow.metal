#include "metal/abi/KernelABI.h"
#include "metal/abi/DraftAttention.h"

// The single-sequence prefill counterpart of decode/draft_ane_shadow.metal:
// converts the rows a draft context prefill just wrote into the fp16 shadow
// ring without changing either native ring layout.
template <uint KVHeads, uint HeadDim>
inline void prefill_draft_ane_shadow_impl(
    device const bfloat *keys, device const bfloat *values,
    device half *shadow_keys, device half *shadow_values,
    constant DraftAneShadowPrefillParams &params, uint task, uint thread_index) {
  constexpr uint Window = RICHENGINE_DRAFT_SLIDING_WINDOW;
  const uint row = task / KVHeads;
  if (row >= params.tokens)
    return;
  const uint head_index = task % KVHeads;
  const uint shadow_window = params.shadow_modulus ? params.shadow_modulus : Window;
  // A compact shadow ring may alias rows separated by exactly its modulus.
  // Only the newest row in this prefill span writes such a slot.
  if (row + shadow_window < params.tokens)
    return;
  const uint logical = params.start_position + row;
  const uint slot = logical % Window;
  const uint shadow_slot = logical % shadow_window;
  device const bfloat *key =
      keys + (ulong(head_index) * Window + slot) * HeadDim;
  device const bfloat *value =
      values + ulong(head_index) * HeadDim * Window + slot;
  device half *shadow_key =
      shadow_keys + (ulong(head_index) * shadow_window + shadow_slot) * HeadDim;
  device half *shadow_value =
      shadow_values + ulong(head_index) * HeadDim * shadow_window + shadow_slot;
  if (thread_index < HeadDim) {
    shadow_key[thread_index] = half(float(key[thread_index]));
    shadow_value[ulong(thread_index) * shadow_window] =
        half(float(value[ulong(thread_index) * Window]));
  }
}

#define PREFILL_DRAFT_ANE_SHADOW_KERNEL(NAME, KV_HEADS, HEAD_DIM)            \
  kernel void NAME(                                                          \
      device const bfloat *keys [[buffer(0)]],                               \
      device const bfloat *values [[buffer(1)]],                             \
      device half *shadow_keys [[buffer(2)]],                                \
      device half *shadow_values [[buffer(3)]],                              \
      constant DraftAneShadowPrefillParams &params [[buffer(4)]],                     \
      uint task [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    prefill_draft_ane_shadow_impl<KV_HEADS, HEAD_DIM>(                       \
        keys, values, shadow_keys, shadow_values, params, task,              \
        thread_index);                                                       \
  }

PREFILL_DRAFT_ANE_SHADOW_KERNEL(prefill_draft_ane_shadow, 8, 128)
PREFILL_DRAFT_ANE_SHADOW_KERNEL(prefill_draft_ane_shadow_q16k2, 2, 128)
PREFILL_DRAFT_ANE_SHADOW_KERNEL(prefill_draft_ane_shadow_q32k8d64i, 8, 64)
PREFILL_DRAFT_ANE_SHADOW_KERNEL(prefill_draft_ane_shadow_q8k2d256, 2, 256)
PREFILL_DRAFT_ANE_SHADOW_KERNEL(prefill_draft_ane_shadow_q32k2, 2, 128)
