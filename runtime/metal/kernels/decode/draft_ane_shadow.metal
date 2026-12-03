#include "metal/abi/KernelABI.h"
#include "metal/abi/DraftAttention.h"
#include "metal/kernels/common/lane_bindings.h"

// Copies the rows a decode commit just wrote from the bf16 draft rings into
// the fp16 shadow rings an ANE DSpark artifact consumes. The artifact's K
// layout is the ring's native [head][slot][dim]; its V layout is the ring's
// native [head][dim][slot], so no transposition or repacking is needed.
template <uint KVHeads, uint HeadDim>
inline void draft_ane_shadow_commit_impl(
    RICHENGINE_LANE_PARAMS(device const bfloat *, keys),
    RICHENGINE_LANE_PARAMS(device const bfloat *, values),
    device half *shadow_keys, device half *shadow_values,
    device const uint *retained, constant DraftAneShadowCommitParams &params,
    uint group, uint thread_index) {
  constexpr uint Window = RICHENGINE_DRAFT_SLIDING_WINDOW;
  const uint rows = params.query_rows;
  const uint batch = group / (rows * KVHeads);
  const uint task = group % (rows * KVHeads);
  const uint row = task / KVHeads;
  if (row >= min(retained[batch], rows))
    return;
  const uint head_index = task % KVHeads;
  const uint shadow_window = params.shadow_modulus ? params.shadow_modulus : Window;
  const uint logical = params.start_position[batch] + row;
  const uint slot = logical % Window;
  const uint shadow_slot = logical % shadow_window;
  device const bfloat *keys_source = RICHENGINE_LANE_SELECT(batch, keys);
  device const bfloat *values_source = RICHENGINE_LANE_SELECT(batch, values);
  device const bfloat *key =
      keys_source + (ulong(head_index) * Window + slot) * HeadDim;
  device const bfloat *value =
      values_source + ulong(head_index) * HeadDim * Window + slot;
  device half *shadow_key =
      shadow_keys + (ulong(batch) * KVHeads * shadow_window * HeadDim +
                     (ulong(head_index) * shadow_window + shadow_slot) * HeadDim);
  device half *shadow_value =
      shadow_values + (ulong(batch) * KVHeads * HeadDim * shadow_window +
                       ulong(head_index) * HeadDim * shadow_window + shadow_slot);
  if (thread_index < HeadDim) {
    shadow_key[thread_index] = half(float(key[thread_index]));
    shadow_value[ulong(thread_index) * shadow_window] =
        half(float(value[ulong(thread_index) * Window]));
  }
}

#define DRAFT_ANE_SHADOW_COMMIT_KERNEL(NAME, KV_HEADS, HEAD_DIM)             \
  kernel void NAME(                                                          \
      RICHENGINE_LANE_BUFFER_ARGS(device const bfloat *, keys, 0),           \
      RICHENGINE_LANE_BUFFER_ARGS(device const bfloat *, values,             \
                                  RICHENGINE_MAXIMUM_BATCH_WIDTH),           \
      device half *shadow_keys                                               \
          [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],                    \
      device half *shadow_values                                             \
          [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],                \
      device const uint *retained                                            \
          [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],                \
      constant DraftAneShadowCommitParams &params                               \
          [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 3)]],                \
      uint group [[threadgroup_position_in_grid]],                           \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    draft_ane_shadow_commit_impl<KV_HEADS, HEAD_DIM>(                        \
        RICHENGINE_LANE_VALUES(keys), RICHENGINE_LANE_VALUES(values),        \
        shadow_keys, shadow_values, retained, params, group, thread_index);  \
  }

DRAFT_ANE_SHADOW_COMMIT_KERNEL(draft_ane_shadow_commit, 8, 128)
DRAFT_ANE_SHADOW_COMMIT_KERNEL(draft_ane_shadow_commit_q16k2, 2, 128)
DRAFT_ANE_SHADOW_COMMIT_KERNEL(draft_ane_shadow_commit_q32k8d64i, 8, 64)
DRAFT_ANE_SHADOW_COMMIT_KERNEL(draft_ane_shadow_commit_q8k2d256, 2, 256)
DRAFT_ANE_SHADOW_COMMIT_KERNEL(draft_ane_shadow_commit_q32k2, 2, 128)

// Full-ring rebuild after lane activation or state restore. The source and
// shadow layouts are identical apart from dtype, so each thread converts one
// K element and one V element at the same linear ring offset.
kernel void draft_ane_shadow_rebuild(
    RICHENGINE_LANE_BUFFER_ARGS(device const bfloat *, keys, 0),
    RICHENGINE_LANE_BUFFER_ARGS(device const bfloat *, values,
                                RICHENGINE_MAXIMUM_BATCH_WIDTH),
    device half *shadow_keys
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    device half *shadow_values
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],
    constant DraftAneShadowRebuildParams &params
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  const uint linear = group * 256 + thread_index;
  const uint lane = linear / params.elements_per_lane;
  if (lane >= params.lanes)
    return;
  const uint offset = linear - lane * params.elements_per_lane;
  device const bfloat *keys_source = RICHENGINE_LANE_SELECT(lane, keys);
  device const bfloat *values_source = RICHENGINE_LANE_SELECT(lane, values);
  const uint64_t shadow_offset = uint64_t{lane} * params.elements_per_lane + offset;
  shadow_keys[shadow_offset] = half(float(keys_source[offset]));
  shadow_values[shadow_offset] = half(float(values_source[offset]));
}
