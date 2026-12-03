#include "metal/kernels/common/paged_attention_tile.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/activation.h"

// Verify tiles process one lane's eight rows per KV head and history split.
// Verify and prefill share the device-operand page loop in paged_attention_tile.h.

// The tile one verify threadgroup owns: group.x is the KV head, group.y the
// history split and group.z the lane, whose parameters select the page table
// and the query tile. A threadgroup past its lane's split count, or whose
// lane fails the contract, is inactive and does nothing.
struct RichVerifyTile {
  device bfloat *queries;
  device const RichKvPage *page_table;
  ulong slot;
  uint kv_head;
  uint split;
  uint splits;
  uint committed_tokens;
  uint active_rows;
  bool active;
};

template <uint KVHeads, uint QueryHeadsPerKVHead,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION>
inline RichVerifyTile richengine_verify_attention_tile_at4(
    device bfloat *queries, device const RichKvPage *page_table0,
    device const RichKvPage *page_table1, device const RichKvPage *page_table2,
    device const RichKvPage *page_table3,
    constant RichVerifyAttentionParams *params, uint3 group) {
  constexpr uint D = HeadDim;
  RichVerifyTile tile{};
  uint kv_head = group.x;
  uint split = group.y;
  uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || split >= lane_params.split_count)
    return tile;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  tile.queries = queries + (ulong(batch) * KVHeads + kv_head) * group_stride;
  tile.page_table =
      batch == 0 ? page_table0
                 : (batch == 1 ? page_table1
                               : (batch == 2 ? page_table2 : page_table3));
  tile.slot =
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits + split;
  tile.kv_head = kv_head;
  tile.split = split;
  tile.splits = lane_params.split_count;
  tile.committed_tokens = lane_params.committed_tokens;
  tile.active_rows = lane_params.active_rows;
  tile.active = true;
  return tile;
}

template <uint KVHeads, uint QueryHeadsPerKVHead,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION>
inline RichVerifyTile richengine_verify_attention_tile_at(
    device bfloat *queries,
    RICHENGINE_LANE_PARAMS(device const RichKvPage *, page_table),
    constant RichVerifyAttentionParams *params, uint3 group) {
  constexpr uint D = HeadDim;
  RichVerifyTile tile{};
  uint kv_head = group.x;
  uint split = group.y;
  uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || split >= lane_params.split_count)
    return tile;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  tile.queries = queries + (ulong(batch) * KVHeads + kv_head) * group_stride;
  tile.page_table =
      RICHENGINE_LANE_SELECT(batch, page_table);
  tile.slot =
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits + split;
  tile.kv_head = kv_head;
  tile.split = split;
  tile.splits = lane_params.split_count;
  tile.committed_tokens = lane_params.committed_tokens;
  tile.active_rows = lane_params.active_rows;
  tile.active = true;
  return tile;
}

// Verify entries: one lane per group.z, eight rows, one configured history
// partition, with scratch for scores, probabilities and row statistics.
// INT8 and BF16 entries share one signature: pages are reached through the
// tables, so no entry binds KV storage.
#define PAGED_VERIFY_SPLIT_SIGNATURE(Name)                                     \
  [[max_total_threads_per_threadgroup(256)]] kernel void Name(                 \
      device bfloat *queries [[buffer(0)]],                                    \
      device bfloat *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      RICHENGINE_LANE_BUFFER_ARGS(device const RichKvPage *, page_table, 3), \
      constant RichVerifyAttentionParams *params                             \
          [[buffer(3 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]])

#define PAGED_VERIFY_SCRATCH(Group, VRows)                                     \
  constexpr uint M = Group * VRows;                                            \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[M * N];                                 \
  alignas(16) threadgroup bfloat probabilities[2 * M * N];                     \
  threadgroup float row_max[M];                                                \
  threadgroup float row_sum[M];                                                \
  threadgroup float previous_scale[M];                                         \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                            \
  const RichVerifyTile tile =                                                \
      richengine_verify_attention_tile_at4<Heads, Group, HeadDim>(           \
          queries, page_table0, page_table1, page_table2, page_table3,       \
          params, group);                                                    \
  if (!tile.active)                                                            \
    return;

#define PAGED_VERIFY_TILE_AT_WIDE(Heads, Group, HeadDim)                            \
  const RichVerifyTile tile =                                                \
      richengine_verify_attention_tile_at<Heads, Group, HeadDim>(                  \
          queries, RICHENGINE_LANE_VALUES(page_table), params, \
          group);                                                              \
  if (!tile.active)                                                            \
    return;

// Every verify split compiles at the compiled 16-row tile and at the
// block-8 draft's native 8-row tile (the _m8 name): the runtime verify
// stride picks the fused-M shape. The trailing variadic forwards the tile
// template's MPasses/Int8Queries — a q8q emission passes them, every
// existing call passes nothing.
#define PAGED_VERIFY_SPLIT(Name, Heads, Group, CacheElement, HeadDim, VRows, ...) \
  PAGED_VERIFY_SPLIT_SIGNATURE(Name) {                                         \
    PAGED_VERIFY_SCRATCH(Group, VRows)                                         \
    PAGED_VERIFY_TILE_AT_WIDE(Heads, Group, HeadDim)                                \
    richengine_paged_attention_tile<Heads, Group, VRows,                       \
                                CacheElement, HeadDim, ##__VA_ARGS__>(         \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,         \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,             \
        thread_index);                                                         \
  }
#define PAGED_VERIFY_SPLIT_BOTH(Name, Name8, Heads, Group, CacheElement, HeadDim, ...) \
  PAGED_VERIFY_SPLIT(Name, Heads, Group, CacheElement, HeadDim,                \
                     RICHENGINE_TARGET_VERIFY_ROWS, ##__VA_ARGS__)             \
  PAGED_VERIFY_SPLIT(Name8, Heads, Group, CacheElement, HeadDim, 8, ##__VA_ARGS__)

// Packed-INT4 pages feed matmul2d as native int4b operands; no staging.
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split, verify_attention_q8_split_m8, 4, 6, int8_t, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_kv4_g4, verify_attention_q8_split_kv4_g4_m8, 4, 4, int8_t, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split, verify_attention_int4_split_m8, 4, 6, RichKvPacked4, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_kv4_g4, verify_attention_int4_split_kv4_g4_m8, 4, 4, RichKvPacked4, 256)
// BF16 shares the page loop and reduction, without quantization scales.
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split, verify_attention_bf16_split_m8, 4, 6, bfloat, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_kv4_g4, verify_attention_bf16_split_kv4_g4_m8, 4, 4, bfloat, 256)
// Head-dimension variants: the dense target's KV2/Group8 of 128 (_hd128)
// and LFM2's KV8/Group4 of 64 (_hd64).

PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_hd64, verify_attention_q8_split_hd64_m8, 8, 4, int8_t, 64)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_hd64, verify_attention_int4_split_hd64_m8, 8, 4, RichKvPacked4, 64)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_hd64, verify_attention_bf16_split_hd64_m8, 8, 4, bfloat, 64)
// Granite: 3B's KV8/Group5 of 64 and 8B's KV8/Group4 of 128.
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_k8q5d64, verify_attention_q8_split_k8q5d64_m8, 8, 5, int8_t, 64)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_k8q5d64, verify_attention_int4_split_k8q5d64_m8, 8, 5, RichKvPacked4, 64)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_k8q5d64, verify_attention_bf16_split_k8q5d64_m8, 8, 5, bfloat, 64)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_k8q4d128, verify_attention_q8_split_k8q4d128_m8, 8, 4, int8_t, 128)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_k8q4d128, verify_attention_int4_split_k8q4d128_m8, 8, 4, RichKvPacked4, 128)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_k8q4d128, verify_attention_bf16_split_k8q4d128_m8, 8, 4, bfloat, 128)
// Gemma 4: the sliding layers' KV8 group-2 pages of 256 and the global
// layers' KV2 group-8 pages of 512.
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_gemma_h256, verify_attention_q8_split_gemma_h256_m8, 8, 2, int8_t, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_gemma_h256, verify_attention_int4_split_gemma_h256_m8, 8, 2, RichKvPacked4, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_gemma_h256, verify_attention_bf16_split_gemma_h256_m8, 8, 2, bfloat, 256)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_gemma_hd512, verify_attention_q8_split_gemma_hd512_m8, 2, 8, int8_t, 512)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_gemma_hd512, verify_attention_int4_split_gemma_hd512_m8, 2, 8, RichKvPacked4, 512)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_gemma_hd512, verify_attention_bf16_split_gemma_hd512_m8, 2, 8, bfloat, 512)
// LFM3's KV4 group-4 core of 128: 16 query heads.
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8_split_k4q4d128, verify_attention_q8_split_k4q4d128_m8, 4, 4, int8_t, 128)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_int4_split_k4q4d128, verify_attention_int4_split_k4q4d128_m8, 4, 4, RichKvPacked4, 128)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_bf16_split_k4q4d128, verify_attention_bf16_split_k4q4d128_m8, 4, 4, bfloat, 128)
// The q8q (_q8q) splits: each fused query row quantizes to int8 codes and
// the QK product lands as int32 (paged_attention_tile.h's Int8Queries),
// scored by the same page softmax and reduce — the partials/statistics
// contract is unchanged. Emitted for the dense INT8 layouts the planner's
// RICHENGINE_Q8Q_ATTENTION gate reaches; the M=128 layouts take the _m2
// forms below, and windowed, tree, DuoAttention and sparse keep the
// bf16-query kernels.
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8q_split, verify_attention_q8q_split_m8, 4, 6, int8_t, 256, 1, true)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8q_split_kv4_g4, verify_attention_q8q_split_kv4_g4_m8, 4, 4, int8_t, 256, 1, true)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8q_split_hd64, verify_attention_q8q_split_hd64_m8, 8, 4, int8_t, 64, 1, true)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8q_split_k8q5d64, verify_attention_q8q_split_k8q5d64_m8, 8, 5, int8_t, 64, 1, true)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8q_split_k8q4d128, verify_attention_q8q_split_k8q4d128_m8, 8, 4, int8_t, 128, 1, true)
PAGED_VERIFY_SPLIT_BOTH(verify_attention_q8q_split_k4q4d128, verify_attention_q8q_split_k4q4d128_m8, 4, 4, int8_t, 128, 1, true)
// The _a16 verify splits: the same tiles with a bfloat PV accumulator
// (paged_attention_tile.h's Accumulator, the last template argument — the
// variadic forwards MPasses/Int8Queries/Accumulator). RICHENGINE_ATTENTION_ACC16
// dispatches them on Apple10+; the Gemma, DuoAttention, tree, windowed, q8q,
// sparse and fp8 paths keep the fp32 accumulator.
PAGED_VERIFY_SPLIT(verify_attention_q8_split_m8_a16, 4, 6, int8_t, 256, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_int4_split_m8_a16, 4, 6, RichKvPacked4, 256, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_bf16_split_m8_a16, 4, 6, bfloat, 256, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_q8_split_kv4_g4_m8_a16, 4, 4, int8_t, 256, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_int4_split_kv4_g4_m8_a16, 4, 4, RichKvPacked4, 256, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_bf16_split_kv4_g4_m8_a16, 4, 4, bfloat, 256, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_q8_split_hd64_m8_a16, 8, 4, int8_t, 64, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_int4_split_hd64_m8_a16, 8, 4, RichKvPacked4, 64, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_bf16_split_hd64_m8_a16, 8, 4, bfloat, 64, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_q8_split_k8q5d64_m8_a16, 8, 5, int8_t, 64, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_int4_split_k8q5d64_m8_a16, 8, 5, RichKvPacked4, 64, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_bf16_split_k8q5d64_m8_a16, 8, 5, bfloat, 64, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_q8_split_k8q4d128_m8_a16, 8, 4, int8_t, 128, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_int4_split_k8q4d128_m8_a16, 8, 4, RichKvPacked4, 128, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_bf16_split_k8q4d128_m8_a16, 8, 4, bfloat, 128, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_q8_split_k4q4d128_m8_a16, 4, 4, int8_t, 128, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_int4_split_k4q4d128_m8_a16, 4, 4, RichKvPacked4, 128, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT(verify_attention_bf16_split_k4q4d128_m8_a16, 4, 4, bfloat, 128, 8, 1, false, bfloat)
#undef PAGED_VERIFY_SPLIT

// The _m2 hd512 verify variants run the tile in two fused-row passes
// (MP = M/2 = 32), halving the PV accumulator's ~128 fp32/thread — the M5
// per-core register/SRAM pool — plus the score/probability scratch. The
// signature, grid (kv heads, splits, lanes), threadgroup count (256), slot
// layout and the shared gemma_hd512 reduces are the plain variants'; the
// host only swaps the pipeline name.
#define PAGED_VERIFY_SCRATCH_M2(Group, VRows)                                \
  constexpr uint M = Group * VRows;                       \
  constexpr uint MP = M / 2;                                                 \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[MP * N];                              \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                  \
  threadgroup float row_max[MP];                                             \
  threadgroup float row_sum[MP];                                             \
  threadgroup float previous_scale[MP];                                      \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_SPLIT_M2(Name, Heads, Group, CacheElement, HeadDim,     \
                              VRows, ...)                                   \
  PAGED_VERIFY_SPLIT_SIGNATURE(Name) {                                       \
    PAGED_VERIFY_SCRATCH_M2(Group, VRows)                                    \
    PAGED_VERIFY_TILE_AT_WIDE(Heads, Group, HeadDim)                              \
    richengine_paged_attention_tile<Heads, Group, VRows,                     \
                                CacheElement, HeadDim, 2, ##__VA_ARGS__>(    \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,         \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,             \
        thread_index);                                                         \
  }
#define PAGED_VERIFY_SPLIT_M2_BOTH(Name, Name8, Heads, Group, CacheElement, HeadDim, ...) \
  PAGED_VERIFY_SPLIT_M2(Name, Heads, Group, CacheElement, HeadDim,              \
        RICHENGINE_TARGET_VERIFY_ROWS, ##__VA_ARGS__)              \
  PAGED_VERIFY_SPLIT_M2(Name8, Heads, Group, CacheElement, HeadDim, 8, ##__VA_ARGS__)

PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_q8_split_gemma_hd512_m2, verify_attention_q8_split_gemma_hd512_m2_m8, 2, 8, int8_t, 512)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_int4_split_gemma_hd512_m2, verify_attention_int4_split_gemma_hd512_m2_m8, 2, 8, RichKvPacked4, 512)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_bf16_split_gemma_hd512_m2, verify_attention_bf16_split_gemma_hd512_m2_m8, 2, 8, bfloat, 512)
// The kv2/g8 head-dimension-128 variants fuse M = 8 x VERIFY_ROWS rows: at
// 16 verify rows the full-M scratch overflows the 32 KB threadgroup budget,
// so they run the same two-pass halving the hd512 shapes use. The group-8
// head-dimension-256 layout (_kv2_g8) overflows the same way.
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_q8_split_hd128, verify_attention_q8_split_hd128_m8, 2, 8, int8_t, 128)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_int4_split_hd128, verify_attention_int4_split_hd128_m8, 2, 8, RichKvPacked4, 128)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_bf16_split_hd128, verify_attention_bf16_split_hd128_m8, 2, 8, bfloat, 128)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_q8_split_kv2_g8, verify_attention_q8_split_kv2_g8_m8, 2, 8, int8_t, 256)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_int4_split_kv2_g8, verify_attention_int4_split_kv2_g8_m8, 2, 8, RichKvPacked4, 256)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_bf16_split_kv2_g8, verify_attention_bf16_split_kv2_g8_m8, 2, 8, bfloat, 256)
// The q8q forms of the two M=128 layouts.
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_q8q_split_kv2_g8, verify_attention_q8q_split_kv2_g8_m8, 2, 8, int8_t, 256, true)
PAGED_VERIFY_SPLIT_M2_BOTH(verify_attention_q8q_split_hd128, verify_attention_q8q_split_hd128_m8, 2, 8, int8_t, 128, true)
// The _a16 forms of the two M=128 layouts' narrow _m8 tiles.
PAGED_VERIFY_SPLIT_M2(verify_attention_q8_split_kv2_g8_m8_a16, 2, 8, int8_t, 256, 8, false, bfloat)
PAGED_VERIFY_SPLIT_M2(verify_attention_int4_split_kv2_g8_m8_a16, 2, 8, RichKvPacked4, 256, 8, false, bfloat)
PAGED_VERIFY_SPLIT_M2(verify_attention_bf16_split_kv2_g8_m8_a16, 2, 8, bfloat, 256, 8, false, bfloat)
PAGED_VERIFY_SPLIT_M2(verify_attention_q8_split_hd128_m8_a16, 2, 8, int8_t, 128, 8, false, bfloat)
PAGED_VERIFY_SPLIT_M2(verify_attention_int4_split_hd128_m8_a16, 2, 8, RichKvPacked4, 128, 8, false, bfloat)
PAGED_VERIFY_SPLIT_M2(verify_attention_bf16_split_hd128_m8_a16, 2, 8, bfloat, 128, 8, false, bfloat)
#undef PAGED_VERIFY_SPLIT_M2

// Nemotron's KV2 group-16 core of 128 (_k2q16d128): M = 16 x VERIFY_ROWS
// = 256 fused rows at the chain tile — two more group widths beyond the
// M=128 layouts' _m2 halving. The plain and _m8 splits run the tile's
// fused-row passes in-kernel (four at the 16-row tile, two at the 8-row
// tile's M = 128, both at the hd128 layouts' MP = 64 scratch), the q8q
// and _a16 forms follow, and the chain's _r8 splits below give each pass
// its own threadgroup.
#define PAGED_VERIFY_SCRATCH_MP(Group, VRows, Passes)                        \
  constexpr uint M = Group * VRows;                                        \
  constexpr uint MP = M / Passes;                                          \
  constexpr uint N = RichKvPageTokens;                                     \
  alignas(16) threadgroup float scores[MP * N];                            \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                \
  threadgroup float row_max[MP];                                           \
  threadgroup float row_sum[MP];                                           \
  threadgroup float previous_scale[MP];                                    \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_SPLIT_MP(Name, Heads, Group, CacheElement, HeadDim,     \
                              VRows, Passes, ...)                           \
  PAGED_VERIFY_SPLIT_SIGNATURE(Name) {                                       \
    PAGED_VERIFY_SCRATCH_MP(Group, VRows, Passes)                            \
    PAGED_VERIFY_TILE_AT_WIDE(Heads, Group, HeadDim)                              \
    richengine_paged_attention_tile<Heads, Group, VRows,                    \
                                CacheElement, HeadDim, Passes,               \
                                ##__VA_ARGS__>(                              \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,                \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,           \
        thread_index, 0, 0, Passes);                                         \
  }

PAGED_VERIFY_SPLIT_MP(verify_attention_q8_split_k2q16d128, 2, 16, int8_t, 128, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_MP(verify_attention_int4_split_k2q16d128, 2, 16, RichKvPacked4, 128, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_MP(verify_attention_bf16_split_k2q16d128, 2, 16, bfloat, 128, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_MP(verify_attention_q8_split_k2q16d128_m8, 2, 16, int8_t, 128, 8, 2)
PAGED_VERIFY_SPLIT_MP(verify_attention_int4_split_k2q16d128_m8, 2, 16, RichKvPacked4, 128, 8, 2)
PAGED_VERIFY_SPLIT_MP(verify_attention_bf16_split_k2q16d128_m8, 2, 16, bfloat, 128, 8, 2)
PAGED_VERIFY_SPLIT_MP(verify_attention_q8q_split_k2q16d128, 2, 16, int8_t, 128, RICHENGINE_TARGET_VERIFY_ROWS, 4, true)
PAGED_VERIFY_SPLIT_MP(verify_attention_q8q_split_k2q16d128_m8, 2, 16, int8_t, 128, 8, 2, true)
PAGED_VERIFY_SPLIT_MP(verify_attention_q8_split_k2q16d128_m8_a16, 2, 16, int8_t, 128, 8, 2, false, bfloat)
PAGED_VERIFY_SPLIT_MP(verify_attention_int4_split_k2q16d128_m8_a16, 2, 16, RichKvPacked4, 128, 8, 2, false, bfloat)
PAGED_VERIFY_SPLIT_MP(verify_attention_bf16_split_k2q16d128_m8_a16, 2, 16, bfloat, 128, 8, 2, false, bfloat)
#undef PAGED_VERIFY_SPLIT_MP
#undef PAGED_VERIFY_SCRATCH_MP

// At 16 verify rows the kv4/g6 chain tile's M = 96 fused rows halve core
// residency on scratch and accumulator footprint. The _r2 variants run the
// tile's two fused-row passes on two threadgroups instead: group.x packs
// the KV head and the pass, each group keeps the _m2 scratch footprint and
// writes its own half of the unchanged [lane][head][split] partial slots.
// The two groups of a pair stream the same pages.
#define PAGED_VERIFY_SPLIT_R2(Name, Heads, Group, CacheElement, HeadDim,     \
                              VRows, ...)                                   \
  PAGED_VERIFY_SPLIT_SIGNATURE(Name) {                                       \
    PAGED_VERIFY_SCRATCH_M2(Group, VRows)                                    \
    const RichVerifyTile tile =                                              \
        richengine_verify_attention_tile_at<Heads, Group, HeadDim>(          \
            queries, RICHENGINE_LANE_VALUES(page_table),     \
            params, uint3(group.x >> 1, group.y, group.z));                  \
    if (!tile.active)                                                        \
      return;                                                                \
    richengine_paged_attention_tile<Heads, Group, VRows,                   \
                                CacheElement, HeadDim, 2, ##__VA_ARGS__>(    \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,         \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,             \
        thread_index, 0, group.x & 1, (group.x & 1) + 1);                    \
  }
#define PAGED_VERIFY_SPLIT_R2_BOTH(Name, Name8, Heads, Group, CacheElement, HeadDim, ...) \
  PAGED_VERIFY_SPLIT_R2(Name, Heads, Group, CacheElement, HeadDim,              \
        RICHENGINE_TARGET_VERIFY_ROWS, ##__VA_ARGS__)              \
  PAGED_VERIFY_SPLIT_R2(Name8, Heads, Group, CacheElement, HeadDim, 8, ##__VA_ARGS__)

PAGED_VERIFY_SPLIT_R2_BOTH(verify_attention_q8_split_r2, verify_attention_q8_split_r2_m8, 4, 6, int8_t, 256)
PAGED_VERIFY_SPLIT_R2_BOTH(verify_attention_int4_split_r2, verify_attention_int4_split_r2_m8, 4, 6, RichKvPacked4, 256)
PAGED_VERIFY_SPLIT_R2_BOTH(verify_attention_bf16_split_r2, verify_attention_bf16_split_r2_m8, 4, 6, bfloat, 256)
PAGED_VERIFY_SPLIT_R2_BOTH(verify_attention_q8_split_k4q4d128_r2, verify_attention_q8_split_k4q4d128_r2_m8, 4, 4, int8_t, 128)
PAGED_VERIFY_SPLIT_R2_BOTH(verify_attention_int4_split_k4q4d128_r2, verify_attention_int4_split_k4q4d128_r2_m8, 4, 4, RichKvPacked4, 128)
PAGED_VERIFY_SPLIT_R2_BOTH(verify_attention_bf16_split_k4q4d128_r2, verify_attention_bf16_split_k4q4d128_r2_m8, 4, 4, bfloat, 128)
#undef PAGED_VERIFY_SPLIT_R2

// The _r<N> generalization of the _r2 split for the other fused-M layouts:
// N fused-row passes on N threadgroups — group.x / N is the KV head, the
// remainder the pass. Emitted at the 16-row tile only; the narrow 8-row
// path keeps its own _m8 variants and tree verify its _m2 splits. The
// M=128 layouts (kv2_g8, hd128) take _r4: at _r2 their MP=64 scratch
// (~17 KB) still caps residency at one group per core, where _r4's ~8.6 KB
// admits three. The 64-96-row layouts carry _r2 and _r4 for the A/B sweep.
#define PAGED_VERIFY_SCRATCH_RP(Group, Passes)                               \
  constexpr uint M = Group * RICHENGINE_TARGET_VERIFY_ROWS;                  \
  constexpr uint MP = M / Passes;                                            \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[MP * N];                              \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                  \
  threadgroup float row_max[MP];                                             \
  threadgroup float row_sum[MP];                                             \
  threadgroup float previous_scale[MP];                                      \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_SPLIT_RP(Name, Heads, Group, CacheElement, HeadDim,    \
                              Passes, ...)                                  \
  PAGED_VERIFY_SPLIT_SIGNATURE(Name) {                                       \
    PAGED_VERIFY_SCRATCH_RP(Group, Passes)                                   \
    const RichVerifyTile tile =                                              \
        richengine_verify_attention_tile_at<Heads, Group, HeadDim>(          \
            queries, RICHENGINE_LANE_VALUES(page_table),     \
            params, uint3(group.x / Passes, group.y, group.z));              \
    if (!tile.active)                                                        \
      return;                                                                \
    const uint pass = group.x % Passes;                                      \
    richengine_paged_attention_tile<Heads, Group,                            \
        RICHENGINE_TARGET_VERIFY_ROWS, CacheElement, HeadDim, Passes, ##__VA_ARGS__>( \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,                \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,           \
        thread_index, 0, pass, pass + 1);                                    \
  }

// MP = Group x rows / Passes must stay a multiple of 8 for the PV matmul:
// kv4/g6's _r4 (MP=24 at 16 rows) disappears when verify rows drop to 8.
#if (6 * RICHENGINE_TARGET_VERIFY_ROWS / 4) % 8 == 0
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_r4, 4, 6, int8_t, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_r4, 4, 6, RichKvPacked4, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_r4, 4, 6, bfloat, 256, 4)
#endif
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_kv4_g4_r2, 4, 4, int8_t, 256, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_kv4_g4_r4, 4, 4, int8_t, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_kv4_g4_r2, 4, 4, RichKvPacked4, 256, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_kv4_g4_r4, 4, 4, RichKvPacked4, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_kv4_g4_r2, 4, 4, bfloat, 256, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_kv4_g4_r4, 4, 4, bfloat, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_kv2_g8_r4, 2, 8, int8_t, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_kv2_g8_r4, 2, 8, RichKvPacked4, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_kv2_g8_r4, 2, 8, bfloat, 256, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_hd64_r2, 8, 4, int8_t, 64, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_hd64_r4, 8, 4, int8_t, 64, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_hd64_r2, 8, 4, RichKvPacked4, 64, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_hd64_r4, 8, 4, RichKvPacked4, 64, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_hd64_r2, 8, 4, bfloat, 64, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_hd64_r4, 8, 4, bfloat, 64, 4)
// k8q5d64's MP per pass must keep a multiple-of-8 row count: M=80 admits
// _r2 (MP=40) but not _r4 (MP=20 fails matmul2d's M requirement), and at
// eight verify rows even _r2's MP=20 does not compile.
#if (5 * RICHENGINE_TARGET_VERIFY_ROWS / 2) % 8 == 0
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k8q5d64_r2, 8, 5, int8_t, 64, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k8q5d64_r2, 8, 5, RichKvPacked4, 64, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k8q5d64_r2, 8, 5, bfloat, 64, 2)
#endif
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k8q4d128_r2, 8, 4, int8_t, 128, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k8q4d128_r4, 8, 4, int8_t, 128, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k8q4d128_r2, 8, 4, RichKvPacked4, 128, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k8q4d128_r4, 8, 4, RichKvPacked4, 128, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k8q4d128_r2, 8, 4, bfloat, 128, 2)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k8q4d128_r4, 8, 4, bfloat, 128, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_hd128_r4, 2, 8, int8_t, 128, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_hd128_r4, 2, 8, RichKvPacked4, 128, 4)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_hd128_r4, 2, 8, bfloat, 128, 4)
// The M=256 chain tile (k2q16d128) splits eight ways — the _r4 layouts'
// ~8.6 KB per-pass scratch at MP = 32.
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k2q16d128_r8, 2, 16, int8_t, 128, 8)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k2q16d128_r8, 2, 16, RichKvPacked4, 128, 8)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k2q16d128_r8, 2, 16, bfloat, 128, 8)
// The q8q _rN splits the chain planner reaches: _r2 for the fused-M <= 96
// layouts, _r4 for the M=128 pair. The _r2 pass split's group.x packing is
// the RP form's Passes=2 — same grid, same per-pass partial slots.
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_r2, 4, 6, int8_t, 256, 2, true)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_kv4_g4_r2, 4, 4, int8_t, 256, 2, true)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_kv2_g8_r4, 2, 8, int8_t, 256, 4, true)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_hd64_r2, 8, 4, int8_t, 64, 2, true)
#if (5 * RICHENGINE_TARGET_VERIFY_ROWS / 2) % 8 == 0
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_k8q5d64_r2, 8, 5, int8_t, 64, 2, true)
#endif
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_k8q4d128_r2, 8, 4, int8_t, 128, 2, true)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_k4q4d128_r2, 4, 4, int8_t, 128, 2, true)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_hd128_r4, 2, 8, int8_t, 128, 4, true)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8q_split_k2q16d128_r8, 2, 16, int8_t, 128, 8, true)
// The _a16 chain splits: the same _rP pass split with a bfloat PV
// accumulator — _r2 for the fused-M <= 96 layouts, _r4 for the M=128 pair.
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_r2_a16, 4, 6, int8_t, 256, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_r2_a16, 4, 6, RichKvPacked4, 256, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_r2_a16, 4, 6, bfloat, 256, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_kv4_g4_r2_a16, 4, 4, int8_t, 256, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_kv4_g4_r2_a16, 4, 4, RichKvPacked4, 256, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_kv4_g4_r2_a16, 4, 4, bfloat, 256, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_kv2_g8_r4_a16, 2, 8, int8_t, 256, 4, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_kv2_g8_r4_a16, 2, 8, RichKvPacked4, 256, 4, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_kv2_g8_r4_a16, 2, 8, bfloat, 256, 4, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_hd128_r4_a16, 2, 8, int8_t, 128, 4, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_hd128_r4_a16, 2, 8, RichKvPacked4, 128, 4, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_hd128_r4_a16, 2, 8, bfloat, 128, 4, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k2q16d128_r8_a16, 2, 16, int8_t, 128, 8, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k2q16d128_r8_a16, 2, 16, RichKvPacked4, 128, 8, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k2q16d128_r8_a16, 2, 16, bfloat, 128, 8, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_hd64_r2_a16, 8, 4, int8_t, 64, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_hd64_r2_a16, 8, 4, RichKvPacked4, 64, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_hd64_r2_a16, 8, 4, bfloat, 64, 2, false, bfloat)
#if (5 * RICHENGINE_TARGET_VERIFY_ROWS / 2) % 8 == 0
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k8q5d64_r2_a16, 8, 5, int8_t, 64, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k8q5d64_r2_a16, 8, 5, RichKvPacked4, 64, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k8q5d64_r2_a16, 8, 5, bfloat, 64, 2, false, bfloat)
#endif
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k8q4d128_r2_a16, 8, 4, int8_t, 128, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k8q4d128_r2_a16, 8, 4, RichKvPacked4, 128, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k8q4d128_r2_a16, 8, 4, bfloat, 128, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_q8_split_k4q4d128_r2_a16, 4, 4, int8_t, 128, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_int4_split_k4q4d128_r2_a16, 4, 4, RichKvPacked4, 128, 2, false, bfloat)
PAGED_VERIFY_SPLIT_RP(verify_attention_bf16_split_k4q4d128_r2_a16, 4, 4, bfloat, 128, 2, false, bfloat)
#undef PAGED_VERIFY_SPLIT_RP
#undef PAGED_VERIFY_SCRATCH_RP

// Sliding-window variants of the two Gemma shapes: the same verify split
// plus buffer(8), the per-dispatch window in tokens (0 = full causal). The
// reduce pass needs no window; a fully masked page's statistics carry zero
// weight.
#define PAGED_VERIFY_SPLIT_SWA(Name, Heads, Group, CacheElement, HeadDim,    \
                              VRows)                                       \
  kernel void Name(                                                          \
      device bfloat *queries [[buffer(0)]],                                  \
      device bfloat *partials [[buffer(1)]],                                  \
      device float *statistics [[buffer(2)]],                                \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      constant RichVerifyAttentionParams *params [[buffer(7)]],              \
      constant uint &window_tokens [[buffer(8)]],                            \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    PAGED_VERIFY_SCRATCH(Group, VRows)                                       \
    PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                              \
    richengine_paged_attention_tile<Heads, Group, VRows,                     \
                                CacheElement, HeadDim>(                        \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,         \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,             \
        thread_index, window_tokens);                                        \
  }
#define PAGED_VERIFY_SPLIT_SWA_BOTH(Name, Name8, Heads, Group, CacheElement, HeadDim)   \
  PAGED_VERIFY_SPLIT_SWA(Name, Heads, Group, CacheElement, HeadDim,              \
        RICHENGINE_TARGET_VERIFY_ROWS)                            \
  PAGED_VERIFY_SPLIT_SWA(Name8, Heads, Group, CacheElement, HeadDim, 8)

PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_q8_split_swa_h256, verify_attention_q8_split_swa_h256_m8, 8, 2, int8_t, 256)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_int4_split_swa_h256, verify_attention_int4_split_swa_h256_m8, 8, 2, RichKvPacked4, 256)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_bf16_split_swa_h256, verify_attention_bf16_split_swa_h256_m8, 8, 2, bfloat, 256)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_q8_split_swa_hd512, verify_attention_q8_split_swa_hd512_m8, 2, 8, int8_t, 512)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_int4_split_swa_hd512, verify_attention_int4_split_swa_hd512_m8, 2, 8, RichKvPacked4, 512)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_bf16_split_swa_hd512, verify_attention_bf16_split_swa_hd512_m8, 2, 8, bfloat, 512)
// LFM3's sliding layers: the same windowed splits on the k4q4d128 core.
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_q8_split_swa_k4q4d128, verify_attention_q8_split_swa_k4q4d128_m8, 4, 4, int8_t, 128)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_int4_split_swa_k4q4d128, verify_attention_int4_split_swa_k4q4d128_m8, 4, 4, RichKvPacked4, 128)
PAGED_VERIFY_SPLIT_SWA_BOTH(verify_attention_bf16_split_swa_k4q4d128, verify_attention_bf16_split_swa_k4q4d128_m8, 4, 4, bfloat, 128)

// The windowed split's _r2 pair: group.x packs KV head and pass as the
// non-windowed variant's does; the window constant rides after params.
#define PAGED_VERIFY_SPLIT_SWA_R2(Name, Heads, Group, CacheElement, HeadDim, \
                                  VRows)                                     \
  kernel void Name(                                                          \
      device bfloat *queries [[buffer(0)]],                                  \
      device bfloat *partials [[buffer(1)]],                                  \
      device float *statistics [[buffer(2)]],                                \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      constant RichVerifyAttentionParams *params [[buffer(7)]],              \
      constant uint &window_tokens [[buffer(8)]],                            \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    PAGED_VERIFY_SCRATCH_M2(Group, VRows)                                    \
    const RichVerifyTile tile =                                              \
        richengine_verify_attention_tile_at4<Heads, Group, HeadDim>(          \
            queries, page_table0, page_table1, page_table2, page_table3,     \
            params, uint3(group.x >> 1, group.y, group.z));                  \
    if (!tile.active)                                                        \
      return;                                                                \
    richengine_paged_attention_tile<Heads, Group, VRows,                   \
                                CacheElement, HeadDim, 2>(                   \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,         \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,             \
        thread_index, window_tokens, group.x & 1, (group.x & 1) + 1);        \
  }

PAGED_VERIFY_SPLIT_SWA_R2(verify_attention_q8_split_swa_k4q4d128_r2, 4, 4, int8_t, 128, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_SPLIT_SWA_R2(verify_attention_int4_split_swa_k4q4d128_r2, 4, 4, RichKvPacked4, 128, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_SPLIT_SWA_R2(verify_attention_bf16_split_swa_k4q4d128_r2, 4, 4, bfloat, 128, RICHENGINE_TARGET_VERIFY_ROWS)
#undef PAGED_VERIFY_SPLIT_SWA_R2
#undef PAGED_VERIFY_SPLIT_SWA

// Windowed _m2 hd512 verify variants: the two-pass tile plus buffer(8), the
// per-dispatch window in tokens (0 = full causal).
#define PAGED_VERIFY_SPLIT_SWA_M2(Name, Heads, Group, CacheElement, HeadDim, \
                              VRows)                                       \
  kernel void Name(                                                          \
      device bfloat *queries [[buffer(0)]],                                  \
      device bfloat *partials [[buffer(1)]],                                  \
      device float *statistics [[buffer(2)]],                                \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      constant RichVerifyAttentionParams *params [[buffer(7)]],              \
      constant uint &window_tokens [[buffer(8)]],                            \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    PAGED_VERIFY_SCRATCH_M2(Group, VRows)                                    \
    PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                              \
    richengine_paged_attention_tile<Heads, Group, VRows,                     \
                                CacheElement, HeadDim, 2>(                   \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,         \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,             \
        thread_index, window_tokens);                                        \
  }
#define PAGED_VERIFY_SPLIT_SWA_M2_BOTH(Name, Name8, Heads, Group, CacheElement, HeadDim)   \
  PAGED_VERIFY_SPLIT_SWA_M2(Name, Heads, Group, CacheElement, HeadDim,              \
        RICHENGINE_TARGET_VERIFY_ROWS)                            \
  PAGED_VERIFY_SPLIT_SWA_M2(Name8, Heads, Group, CacheElement, HeadDim, 8)

PAGED_VERIFY_SPLIT_SWA_M2_BOTH(verify_attention_q8_split_swa_hd512_m2, verify_attention_q8_split_swa_hd512_m2_m8, 2, 8, int8_t, 512)
PAGED_VERIFY_SPLIT_SWA_M2_BOTH(verify_attention_int4_split_swa_hd512_m2, verify_attention_int4_split_swa_hd512_m2_m8, 2, 8, RichKvPacked4, 512)
PAGED_VERIFY_SPLIT_SWA_M2_BOTH(verify_attention_bf16_split_swa_hd512_m2, verify_attention_bf16_split_swa_hd512_m2_m8, 2, 8, bfloat, 512)
#undef PAGED_VERIFY_SPLIT_SWA_M2
#undef PAGED_VERIFY_SCRATCH_M2

// The DuoAttention (_duo) verify splits of the kv4 cores: a KV head whose
// bit of the per-dispatch policy's head_mask is set is a streaming head —
// its split partitions the sink's leading pages plus the trailing window's
// instead of the whole history (metal/abi/DuoAttention.h); the policy rides
// as a constant after the lane parameters. The Passes form folds P
// fused-row passes into group.x exactly like the _rP splits: group.x / P is
// the KV head, the remainder the pass. Emitted for INT8 and packed-INT4
// only.
#define PAGED_VERIFY_DUO_SCRATCH(Group, VRows, Passes)                         \
  constexpr uint M = Group * VRows;                                            \
  constexpr uint MP = M / Passes;                                              \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[MP * N];                              \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                  \
  threadgroup float row_max[MP];                                             \
  threadgroup float row_sum[MP];                                             \
  threadgroup float previous_scale[MP];                                      \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_SPLIT_DUO(Name, Heads, Group, CacheElement, VRows,      \
                               Passes, Int8Queries, Accumulator)             \
  kernel void Name(                                                          \
      device bfloat *queries [[buffer(0)]],                                  \
      device bfloat *partials [[buffer(1)]],                                  \
      device float *statistics [[buffer(2)]],                                \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      constant RichVerifyAttentionParams *params [[buffer(7)]],              \
      constant RichDuoAttentionPolicy &duo [[buffer(8)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    PAGED_VERIFY_DUO_SCRATCH(Group, VRows, Passes)                             \
    const RichVerifyTile tile =                                              \
        richengine_verify_attention_tile_at4<Heads, Group>(                   \
            queries, page_table0, page_table1, page_table2, page_table3,     \
            params, uint3(group.x / Passes, group.y, group.z));              \
    if (!tile.active)                                                        \
      return;                                                                \
    const uint pass = group.x % Passes;                                      \
    richengine_paged_attention_tile<Heads, Group, VRows,                     \
        CacheElement, RICHENGINE_KV_HEAD_DIMENSION, Passes,                  \
        Int8Queries, Accumulator>(                                           \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,                \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,           \
        thread_index, 0, pass, pass + 1, duo);                               \
  }

#define PAGED_VERIFY_SPLIT_DUO_FP(Name, Heads, Group, CacheElement, VRows,   \
                                  Passes)                                    \
  PAGED_VERIFY_SPLIT_DUO(Name, Heads, Group, CacheElement, VRows, Passes,    \
                        false, float)

PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_duo, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_duo_m8, 4, 6, int8_t, 8, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_duo_r2, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 2)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_duo, 4, 6, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_duo_m8, 4, 6, RichKvPacked4, 8, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_duo_r2, 4, 6, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 2)
// The _duo_q8q splits: INT8 queries against the INT8 pages, same page
// partitioning as the plain _duo splits.
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_duo, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 1, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_duo_m8, 4, 6, int8_t, 8, 1, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_duo_r2, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 2, true, float)
// The _duo_a16 splits: the bfloat PV accumulator of the _a16 twins.
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_duo_m8_a16, 4, 6, int8_t, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_duo_r2_a16, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 2, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_duo_m8_a16, 4, 6, RichKvPacked4, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_duo_r2_a16, 4, 6, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 2, false, bfloat)
// The _r4 pass split keeps the PV matmul's multiple-of-8 MP only where the
// plain _r4 variant compiles.
#if (6 * RICHENGINE_TARGET_VERIFY_ROWS / 4) % 8 == 0
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_duo_r4, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_duo_r4, 4, 6, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_duo_r4, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_duo_r4_a16, 4, 6, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_duo_r4_a16, 4, 6, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 4, false, bfloat)
#endif

// The kv4/g4 core's (_kv4_g4_duo) set: Ornith 1.5's full-attention layers.
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_kv4_g4_duo, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_kv4_g4_duo_m8, 4, 4, int8_t, 8, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_kv4_g4_duo_r2, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 2)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_kv4_g4_duo, 4, 4, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_kv4_g4_duo_m8, 4, 4, RichKvPacked4, 8, 1)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_kv4_g4_duo_r2, 4, 4, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 2)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_kv4_g4_duo, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 1, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_kv4_g4_duo_m8, 4, 4, int8_t, 8, 1, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_kv4_g4_duo_r2, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 2, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_kv4_g4_duo_m8_a16, 4, 4, int8_t, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_kv4_g4_duo_r2_a16, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 2, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_kv4_g4_duo_m8_a16, 4, 4, RichKvPacked4, 8, 1, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_kv4_g4_duo_r2_a16, 4, 4, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 2, false, bfloat)
#if (4 * RICHENGINE_TARGET_VERIFY_ROWS / 4) % 8 == 0
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_kv4_g4_duo_r4, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_kv4_g4_duo_r4, 4, 4, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_kv4_g4_duo_r4, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_kv4_g4_duo_r4_a16, 4, 4, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_kv4_g4_duo_r4_a16, 4, 4, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 4, false, bfloat)
#endif

// The kv2/g8 core's (_kv2_g8_duo) set: the qwen3_6moe family's
// full-attention layers (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B). Its fused
// tile is M = 8 x VERIFY_ROWS = 128 rows, so the plain and _m8 splits run
// the same internal two-pass halving the dense _m2 kernels do — scratch
// and PV accumulator registers stay at MP = M/2 — with the DuoAttention
// policy trailing like the _rP splits. The chain's _r4 splits keep the
// grid pass split instead (MP = 32), matching the dense _r4 contract.
#define PAGED_VERIFY_DUO_SCRATCH_M2(Group, VRows)                            \
  constexpr uint M = Group * VRows;                                            \
  constexpr uint MP = M / 2;                                                   \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[MP * N];                              \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                  \
  threadgroup float row_max[MP];                                             \
  threadgroup float row_sum[MP];                                             \
  threadgroup float previous_scale[MP];                                      \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_SPLIT_DUO_M2(Name, Heads, Group, CacheElement, VRows,   \
                                   Int8Queries, Accumulator)                 \
  kernel void Name(                                                          \
      device bfloat *queries [[buffer(0)]],                                  \
      device bfloat *partials [[buffer(1)]],                                  \
      device float *statistics [[buffer(2)]],                                \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      constant RichVerifyAttentionParams *params [[buffer(7)]],              \
      constant RichDuoAttentionPolicy &duo [[buffer(8)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    PAGED_VERIFY_DUO_SCRATCH_M2(Group, VRows)                                  \
    const RichVerifyTile tile =                                              \
        richengine_verify_attention_tile_at4<Heads, Group>(                   \
            queries, page_table0, page_table1, page_table2, page_table3,     \
            params, group);                                                  \
    if (!tile.active)                                                        \
      return;                                                                \
    richengine_paged_attention_tile<Heads, Group, VRows,                     \
        CacheElement, RICHENGINE_KV_HEAD_DIMENSION, 2,                       \
        Int8Queries, Accumulator>(                                           \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,                \
        tile.split, partials, statistics, tile.slot, nullptr,                \
        params[group.z].score_scale, scores,                                 \
        probabilities, row_max, row_sum, previous_scale, &rescale,           \
        thread_index, 0, 0, 2, duo);                                         \
  }

#define PAGED_VERIFY_SPLIT_DUO_M2_FP(Name, Heads, Group, CacheElement,       \
                                     VRows)                                  \
  PAGED_VERIFY_SPLIT_DUO_M2(Name, Heads, Group, CacheElement, VRows, false,  \
                           float)

PAGED_VERIFY_SPLIT_DUO_M2_FP(verify_attention_q8_split_kv2_g8_duo, 2, 8, int8_t, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_SPLIT_DUO_M2_FP(verify_attention_q8_split_kv2_g8_duo_m8, 2, 8, int8_t, 8)
PAGED_VERIFY_SPLIT_DUO_M2_FP(verify_attention_int4_split_kv2_g8_duo, 2, 8, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_SPLIT_DUO_M2_FP(verify_attention_int4_split_kv2_g8_duo_m8, 2, 8, RichKvPacked4, 8)
// The _duo_q8q splits: INT8 queries against the INT8 pages.
PAGED_VERIFY_SPLIT_DUO_M2(verify_attention_q8q_split_kv2_g8_duo, 2, 8, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, true, float)
PAGED_VERIFY_SPLIT_DUO_M2(verify_attention_q8q_split_kv2_g8_duo_m8, 2, 8, int8_t, 8, true, float)
// The _duo_a16 splits: the bfloat PV accumulator of the _a16 twins — the
// _m8 form only, like the dense _a16 entries (the chain takes _r4).
PAGED_VERIFY_SPLIT_DUO_M2(verify_attention_q8_split_kv2_g8_duo_m8_a16, 2, 8, int8_t, 8, false, bfloat)
PAGED_VERIFY_SPLIT_DUO_M2(verify_attention_int4_split_kv2_g8_duo_m8_a16, 2, 8, RichKvPacked4, 8, false, bfloat)
// The chain's _r4 pass splits, under the same multiple-of-8 MP guard as
// the kv4 cores' _r4 entries.
#if (8 * RICHENGINE_TARGET_VERIFY_ROWS / 4) % 8 == 0
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_q8_split_kv2_g8_duo_r4, 2, 8, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_DUO_FP(verify_attention_int4_split_kv2_g8_duo_r4, 2, 8, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 4)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8q_split_kv2_g8_duo_r4, 2, 8, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4, true, float)
PAGED_VERIFY_SPLIT_DUO(verify_attention_q8_split_kv2_g8_duo_r4_a16, 2, 8, int8_t, RICHENGINE_TARGET_VERIFY_ROWS, 4, false, bfloat)
PAGED_VERIFY_SPLIT_DUO(verify_attention_int4_split_kv2_g8_duo_r4_a16, 2, 8, RichKvPacked4, RICHENGINE_TARGET_VERIFY_ROWS, 4, false, bfloat)
#endif
#undef PAGED_VERIFY_SPLIT_DUO_FP
#undef PAGED_VERIFY_SPLIT_DUO
#undef PAGED_VERIFY_DUO_SCRATCH
#undef PAGED_VERIFY_SPLIT_DUO_M2_FP
#undef PAGED_VERIFY_SPLIT_DUO_M2
#undef PAGED_VERIFY_DUO_SCRATCH_M2

// The tree verify splits: RICHENGINE_TREE_VERIFY_NODES rows of a lane's comb.
// The emitted nodes occupy scratch slots committed..committed+rows-1 in row
// order; row_masks[lane*row_capacity+row] holds each row's ancestor bitmask
// over those scratch slots (history is always admitted). A row whose mask is
// zero — the spare row, or a leaf the selector did not emit — attends only
// committed history, matching the causal rows' behavior.
#define PAGED_VERIFY_TREE_SCRATCH(Group)                                       \
  constexpr uint M = Group * RICHENGINE_TREE_VERIFY_NODES;                         \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[M * N];                                 \
  alignas(16) threadgroup bfloat probabilities[2 * M * N];                     \
  threadgroup float row_max[M];                                                \
  threadgroup float row_sum[M];                                                \
  threadgroup float previous_scale[M];                                         \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_TREE_SPLIT(Name, Heads, Group, CacheElement, HeadDim)     \
  kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device bfloat *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      device const uint *row_masks [[buffer(7)]],                              \
      constant RichVerifyAttentionParams *params [[buffer(8)]],              \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    PAGED_VERIFY_TREE_SCRATCH(Group)                                           \
    PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                                \
    device const uint *lane_masks =                                            \
        row_masks + ulong(group.z) * params[group.z].row_capacity;             \
    richengine_paged_attention_tile<Heads, Group, RICHENGINE_TREE_VERIFY_NODES,        \
                                CacheElement, HeadDim>(                        \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,                  \
        tile.split, partials, statistics, tile.slot, lane_masks,             \
        params[group.z].score_scale, scores,                                   \
        probabilities,                                                         \
        row_max, row_sum, previous_scale, &rescale, thread_index);             \
  }

PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_q8_split, 4, 6, int8_t, 256)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_q8_split_kv4_g4, 4, 4, int8_t, 256)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_int4_split, 4, 6, RichKvPacked4, 256)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_int4_split_kv4_g4, 4, 4, RichKvPacked4, 256)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_bf16_split, 4, 6, bfloat, 256)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_bf16_split_kv4_g4, 4, 4, bfloat, 256)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_q8_split_hd64, 8, 4, int8_t, 64)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_int4_split_hd64, 8, 4, RichKvPacked4, 64)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_bf16_split_hd64, 8, 4, bfloat, 64)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_q8_split_k8q5d64, 8, 5, int8_t, 64)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_int4_split_k8q5d64, 8, 5, RichKvPacked4, 64)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_bf16_split_k8q5d64, 8, 5, bfloat, 64)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_q8_split_k8q4d128, 8, 4, int8_t, 128)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_int4_split_k8q4d128, 8, 4, RichKvPacked4, 128)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_bf16_split_k8q4d128, 8, 4, bfloat, 128)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_q8_split_k4q4d128, 4, 4, int8_t, 128)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_int4_split_k4q4d128, 4, 4, RichKvPacked4, 128)
PAGED_VERIFY_TREE_SPLIT(verify_tree_attention_bf16_split_k4q4d128, 4, 4, bfloat, 128)
#undef PAGED_VERIFY_TREE_SPLIT

// The Group-8 tree layouts fuse 128 rows (8 query heads x 16 tree nodes) —
// the score/probability scratch alone is 34 KB, over the 32 KB threadgroup
// limit — so they run the tile in two fused-row passes, the gemma_hd512
// verify splits' halving. The shared reduces are unchanged.
#define PAGED_VERIFY_TREE_SCRATCH_M2(Group)                                    \
  constexpr uint M = Group * RICHENGINE_TREE_VERIFY_NODES;                         \
  constexpr uint MP = M / 2;                                                 \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[MP * N];                              \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                  \
  threadgroup float row_max[MP];                                             \
  threadgroup float row_sum[MP];                                             \
  threadgroup float previous_scale[MP];                                      \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_TREE_SPLIT_M2(Name, Heads, Group, CacheElement, HeadDim)  \
  kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device bfloat *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      device const uint *row_masks [[buffer(7)]],                              \
      constant RichVerifyAttentionParams *params [[buffer(8)]],              \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    PAGED_VERIFY_TREE_SCRATCH_M2(Group)                                        \
    PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                                \
    device const uint *lane_masks =                                            \
        row_masks + ulong(group.z) * params[group.z].row_capacity;             \
    richengine_paged_attention_tile<Heads, Group, RICHENGINE_TREE_VERIFY_NODES,        \
                                CacheElement, HeadDim, 2>(                     \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,                  \
        tile.split, partials, statistics, tile.slot, lane_masks,             \
        params[group.z].score_scale, scores,                                   \
        probabilities,                                                         \
        row_max, row_sum, previous_scale, &rescale, thread_index);             \
  }

PAGED_VERIFY_TREE_SPLIT_M2(verify_tree_attention_q8_split_hd128_m2, 2, 8, int8_t, 128)
PAGED_VERIFY_TREE_SPLIT_M2(verify_tree_attention_int4_split_hd128_m2, 2, 8, RichKvPacked4, 128)
PAGED_VERIFY_TREE_SPLIT_M2(verify_tree_attention_bf16_split_hd128_m2, 2, 8, bfloat, 128)
PAGED_VERIFY_TREE_SPLIT_M2(verify_tree_attention_q8_split_kv2_g8_m2, 2, 8, int8_t, 256)
PAGED_VERIFY_TREE_SPLIT_M2(verify_tree_attention_int4_split_kv2_g8_m2, 2, 8, RichKvPacked4, 256)
PAGED_VERIFY_TREE_SPLIT_M2(verify_tree_attention_bf16_split_kv2_g8_m2, 2, 8, bfloat, 256)
// The k2q16d128 tree tile fuses 16 x TREE_VERIFY_NODES = 256 rows — the
// Group-8 layouts' _m2 halving taken two group widths further: four
// fused-row passes at MP = 64. The shared reduces are unchanged.
#define PAGED_VERIFY_TREE_SCRATCH_MP(Group, Passes)                          \
  constexpr uint M = Group * RICHENGINE_TREE_VERIFY_NODES;                   \
  constexpr uint MP = M / Passes;                                            \
  constexpr uint N = RichKvPageTokens;                                       \
  alignas(16) threadgroup float scores[MP * N];                              \
  alignas(16) threadgroup bfloat probabilities[2 * MP * N];                  \
  threadgroup float row_max[MP];                                             \
  threadgroup float row_sum[MP];                                             \
  threadgroup float previous_scale[MP];                                      \
  threadgroup atomic<uint, thread_scope_threadgroup> rescale;

#define PAGED_VERIFY_TREE_SPLIT_MP(Name, Heads, Group, CacheElement,         \
                                   HeadDim, Passes)                          \
  kernel void Name(                                                          \
      device bfloat *queries [[buffer(0)]],                                  \
      device bfloat *partials [[buffer(1)]],                                 \
      device float *statistics [[buffer(2)]],                                \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      device const uint *row_masks [[buffer(7)]],                            \
      constant RichVerifyAttentionParams *params [[buffer(8)]],              \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    PAGED_VERIFY_TREE_SCRATCH_MP(Group, Passes)                              \
    PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                              \
    device const uint *lane_masks =                                          \
        row_masks + ulong(group.z) * params[group.z].row_capacity;           \
    richengine_paged_attention_tile<Heads, Group,                            \
        RICHENGINE_TREE_VERIFY_NODES, CacheElement, HeadDim, Passes>(        \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,     \
        tile.committed_tokens, tile.active_rows, tile.splits,                \
        tile.split, partials, statistics, tile.slot, lane_masks,             \
        params[group.z].score_scale, scores,                                 \
        probabilities,                                                       \
        row_max, row_sum, previous_scale, &rescale, thread_index);           \
  }

PAGED_VERIFY_TREE_SPLIT_MP(verify_tree_attention_q8_split_k2q16d128, 2, 16, int8_t, 128, 4)
PAGED_VERIFY_TREE_SPLIT_MP(verify_tree_attention_int4_split_k2q16d128, 2, 16, RichKvPacked4, 128, 4)
PAGED_VERIFY_TREE_SPLIT_MP(verify_tree_attention_bf16_split_k2q16d128, 2, 16, bfloat, 128, 4)
#undef PAGED_VERIFY_TREE_SPLIT_MP
#undef PAGED_VERIFY_TREE_SCRATCH_MP
// LFM3's windowed tree splits: the tree tile plus buffer(9), the window in
// tokens (0 = full causal).
#define PAGED_VERIFY_TREE_SPLIT_SWA(Name, Heads, Group, CacheElement, HeadDim)   kernel void Name(                                                            \
      device bfloat *queries [[buffer(0)]],                                    \
      device bfloat *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const RichKvPage *page_table0 [[buffer(3)]],                    \
      device const RichKvPage *page_table1 [[buffer(4)]],                    \
      device const RichKvPage *page_table2 [[buffer(5)]],                    \
      device const RichKvPage *page_table3 [[buffer(6)]],                    \
      device const uint *row_masks [[buffer(7)]],                              \
      constant RichVerifyAttentionParams *params [[buffer(8)]],              \
      constant uint &window_tokens [[buffer(9)]],                            \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    PAGED_VERIFY_TREE_SCRATCH(Group)                                           \
    PAGED_VERIFY_TILE_AT(Heads, Group, HeadDim)                                \
    device const uint *lane_masks =                                            \
        row_masks + ulong(group.z) * params[group.z].row_capacity;             \
    richengine_paged_attention_tile<Heads, Group, RICHENGINE_TREE_VERIFY_NODES,        \
                                CacheElement, HeadDim>(                        \
        tile.queries, tile.page_table, params[group.z].kv, tile.kv_head,       \
        tile.committed_tokens, tile.active_rows, tile.splits,                  \
        tile.split, partials, statistics, tile.slot, lane_masks,             \
        params[group.z].score_scale, scores,                                   \
        probabilities,                                                         \
        row_max, row_sum, previous_scale, &rescale, thread_index,              \
        window_tokens);                                                        \
  }
PAGED_VERIFY_TREE_SPLIT_SWA(verify_tree_attention_q8_split_swa_k4q4d128, 4, 4, int8_t, 128)
PAGED_VERIFY_TREE_SPLIT_SWA(verify_tree_attention_int4_split_swa_k4q4d128, 4, 4, RichKvPacked4, 128)
PAGED_VERIFY_TREE_SPLIT_SWA(verify_tree_attention_bf16_split_swa_k4q4d128, 4, 4, bfloat, 128)
#undef PAGED_VERIFY_TREE_SPLIT_SWA
#undef PAGED_VERIFY_TREE_SPLIT_M2
#undef PAGED_VERIFY_TREE_SCRATCH_M2
#undef PAGED_VERIFY_TILE_AT
#undef PAGED_VERIFY_TREE_SCRATCH
#undef PAGED_VERIFY_SCRATCH
#undef PAGED_VERIFY_SPLIT_SIGNATURE

template <uint KVHeads, uint QueryHeadsPerKVHead,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION,
          uint VRows = RICHENGINE_TARGET_VERIFY_ROWS>
inline void richengine_verify_attention_reduce_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *output,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights, threadgroup float *group_values,
    RichDuoAttentionPolicy duo = {}) {
  constexpr ushort M = VRows * QueryHeadsPerKVHead;
  constexpr ushort D = HeadDim;
  uint kv_head = group.x;
  uint fused_row = group.y;
  uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= D)
    return;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  richengine_attention_reduce_row<QueryHeadsPerKVHead,
                                   VRows, HeadDim>(
      partials, statistics,
      output + (ulong(batch) * KVHeads + kv_head) * group_stride,
      lane_params.committed_tokens, lane_params.active_rows,
      lane_params.split_count,
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits, fused_row,
      thread_index, weights, group_values, 0, duo, kv_head);
}

// The reduce entries' dual variants: each name compiles at the compiled
// 16-row tile and its _m8 twin at the block-8 tile, the runtime verify
// stride's fused-M shape.
#define PAGED_VERIFY_REDUCE_ENTRY(Name, Heads, Group, HeadDim, VRows)        \
kernel void Name(                                                            \
    device const bfloat *partials [[buffer(0)]],                              \
    device const float *statistics [[buffer(1)]],                            \
    device bfloat *output [[buffer(2)]],                                     \
    constant RichVerifyAttentionParams *params [[buffer(3)]],              \
    uint3 group [[threadgroup_position_in_grid]],                            \
    uint thread_index [[thread_index_in_threadgroup]]) {                     \
  threadgroup float weights[RichVerifyMaximumSplits];                      \
  threadgroup float group_values[8];                                         \
  richengine_verify_attention_reduce_phase<Heads, Group, HeadDim, VRows>(        \
      partials, statistics, output, params, group, thread_index,           \
      weights, group_values);                                              \
}
#define PAGED_VERIFY_REDUCE_ENTRY_BOTH(Name, Name8, Heads, Group, HeadDim)        \
  PAGED_VERIFY_REDUCE_ENTRY(Name, Heads, Group, HeadDim,                   \
                            RICHENGINE_TARGET_VERIFY_ROWS)                 \
  PAGED_VERIFY_REDUCE_ENTRY(Name8, Heads, Group, HeadDim, 8)

#define PAGED_VERIFY_REDUCE_GATHER_ENTRY(Name, Heads, Group, HeadDim, VRows) \
kernel void Name(                                                            \
    device const bfloat *partials [[buffer(0)]],                              \
    device const float *statistics [[buffer(1)]],                            \
    device bfloat *hidden [[buffer(2)]],                                     \
    constant RichVerifyAttentionParams *params [[buffer(3)]],              \
    uint3 group [[threadgroup_position_in_grid]],                            \
    uint thread_index [[thread_index_in_threadgroup]]) {                     \
  threadgroup float weights[RichVerifyMaximumSplits];                      \
  threadgroup float group_values[8];                                         \
  richengine_verify_attention_reduce_gather_phase<Heads, Group, HeadDim,       \
                                                  VRows>(                    \
      partials, statistics, hidden, params, group, thread_index,           \
      weights, group_values);                                              \
}
#define PAGED_VERIFY_REDUCE_GATHER_ENTRY_BOTH(Name, Name8, Heads, Group, HeadDim) \
  PAGED_VERIFY_REDUCE_GATHER_ENTRY(Name, Heads, Group, HeadDim,            \
                                   RICHENGINE_TARGET_VERIFY_ROWS)          \
  PAGED_VERIFY_REDUCE_GATHER_ENTRY(Name8, Heads, Group, HeadDim, 8)

PAGED_VERIFY_REDUCE_ENTRY_BOTH(verify_attention_reduce, verify_attention_reduce_m8, 4, 6, RICHENGINE_KV_HEAD_DIMENSION)

PAGED_VERIFY_REDUCE_ENTRY_BOTH(verify_attention_reduce_kv4_g4, verify_attention_reduce_kv4_g4_m8, 4, 4, RICHENGINE_KV_HEAD_DIMENSION)

PAGED_VERIFY_REDUCE_ENTRY_BOTH(verify_attention_reduce_kv2_g8, verify_attention_reduce_kv2_g8_m8, 2, 8, RICHENGINE_KV_HEAD_DIMENSION)

// The reduce/gate fusion for a Plain-input out-projection
// (ops::PagedAttention::addVerify with gate buffers): each reduce thread owns
// one output element, which the gate's elementwise dispatch would read back,
// so the fused kernel scales it by sigmoid of its packed QKV gate value and
// writes the hidden row itself. The bits match verify_attention_reduce plus
// verify_attention_gate: the same bf16 attention value is the product's
// factor. `packed_qkv` is the lane's [q|gate]xQHeads + [k|v]xKVHeads rows and
// `hidden` its [row][query head][dimension] gate output.
template <uint KVHeads, uint QueryHeadsPerKVHead,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION,
          uint VRows = RICHENGINE_TARGET_VERIFY_ROWS>
inline void richengine_verify_attention_reduce_gate_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *output, device const bfloat *packed_qkv,
    device bfloat *hidden,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights, threadgroup float *group_values,
    RichDuoAttentionPolicy duo = {}) {
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  constexpr uint PackedStride = 2 * QHeads * D + 2 * KVHeads * D;
  constexpr ushort M = VRows * QueryHeadsPerKVHead;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= D)
    return;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  const bfloat value = richengine_attention_reduce_value<QueryHeadsPerKVHead,
                                                     VRows, HeadDim>(
      partials, statistics, lane_params.committed_tokens, lane_params.active_rows,
      lane_params.split_count,
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits, fused_row,
      thread_index, weights, group_values, 0, duo, kv_head);
  output[(ulong(batch) * KVHeads + kv_head) * group_stride + fused_row * D +
         thread_index] = value;
  const uint row = fused_row / QueryHeadsPerKVHead;
  if (row >= lane_params.active_rows)
    return;
  const uint query_head = kv_head * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead;
  const float gate = float(
      packed_qkv[(ulong(batch) * lane_params.row_capacity + row) * PackedStride +
                 query_head * 2 * D + D + thread_index]);
  hidden[((ulong(batch) * lane_params.row_capacity + row) * QHeads + query_head) *
             D +
         thread_index] = bfloat(float(value) * richengine_sigmoid(gate));
}

#define PAGED_VERIFY_REDUCE_GATE(Name, Heads, Group, VRows)                     \
  kernel void Name(                                                             \
      device const bfloat *partials [[buffer(0)]],                               \
      device const float *statistics [[buffer(1)]],                             \
      device bfloat *output [[buffer(2)]],                                      \
      device const bfloat *packed_qkv [[buffer(3)]],                            \
      device bfloat *hidden [[buffer(4)]],                                      \
      constant RichVerifyAttentionParams *params [[buffer(5)]],               \
      uint3 group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]]) {                      \
    threadgroup float weights[RichVerifyMaximumSplits];                       \
    threadgroup float group_values[8];                                          \
    richengine_verify_attention_reduce_gate_phase<Heads, Group,                \
                                                   RICHENGINE_KV_HEAD_DIMENSION, \
                                                   VRows>(                      \
        partials, statistics, output, packed_qkv, hidden, params, group,        \
        thread_index, weights, group_values);                                   \
  }
#define PAGED_VERIFY_REDUCE_GATE_BOTH(Name, Name8, Heads, Group)                       \
  PAGED_VERIFY_REDUCE_GATE(Name, Heads, Group,                                  \
                           RICHENGINE_TARGET_VERIFY_ROWS)                       \
  PAGED_VERIFY_REDUCE_GATE(Name8, Heads, Group, 8)

PAGED_VERIFY_REDUCE_GATE_BOTH(verify_attention_reduce_gate, verify_attention_reduce_gate_m8, 4, 6)
PAGED_VERIFY_REDUCE_GATE_BOTH(verify_attention_reduce_gate_kv4_g4, verify_attention_reduce_gate_kv4_g4_m8, 4, 4)
PAGED_VERIFY_REDUCE_GATE_BOTH(verify_attention_reduce_gate_kv2_g8, verify_attention_reduce_gate_kv2_g8_m8, 2, 8)
#undef PAGED_VERIFY_REDUCE_GATE

// MiniCPM5-MoE's head-dimension-128 form of the fused reduce/gate.
#define PAGED_VERIFY_REDUCE_GATE_HD(Name, Heads, Group, HeadDim, VRows)       \
  kernel void Name(                                                             \
      device const bfloat *partials [[buffer(0)]],                               \
      device const float *statistics [[buffer(1)]],                             \
      device bfloat *output [[buffer(2)]],                                      \
      device const bfloat *packed_qkv [[buffer(3)]],                            \
      device bfloat *hidden [[buffer(4)]],                                      \
      constant RichVerifyAttentionParams *params [[buffer(5)]],               \
      uint3 group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]]) {                      \
    threadgroup float weights[RichVerifyMaximumSplits];                       \
    threadgroup float group_values[8];                                          \
    richengine_verify_attention_reduce_gate_phase<Heads, Group, HeadDim,        \
                                                   VRows>(                      \
        partials, statistics, output, packed_qkv, hidden, params, group,        \
        thread_index, weights, group_values);                                   \
  }
#define PAGED_VERIFY_REDUCE_GATE_HD_BOTH(Name, Name8, Heads, Group, HeadDim)   \
  PAGED_VERIFY_REDUCE_GATE_HD(Name, Heads, Group, HeadDim,                     \
                              RICHENGINE_TARGET_VERIFY_ROWS)                   \
  PAGED_VERIFY_REDUCE_GATE_HD(Name8, Heads, Group, HeadDim, 8)
PAGED_VERIFY_REDUCE_GATE_HD_BOTH(verify_attention_reduce_gate_k2q16d128,
                                 verify_attention_reduce_gate_k2q16d128_m8,
                                 2, 16, 128)
#undef PAGED_VERIFY_REDUCE_GATE_HD

// The reduce entries of the head-dimension variants: their threadgroups are
// the head dimension (128 and 64), the same grids as the 256-dimension
// entries.
#define PAGED_VERIFY_REDUCE_HD(Name, Heads, Group, HeadDim, VRows)           \
  kernel void Name(                                                        \
      device const bfloat *partials [[buffer(0)]],                          \
      device const float *statistics [[buffer(1)]],                        \
      device bfloat *output [[buffer(2)]],                                 \
      constant RichVerifyAttentionParams *params [[buffer(3)]],          \
      uint3 group [[threadgroup_position_in_grid]],                        \
      uint thread_index [[thread_index_in_threadgroup]]) {                 \
    threadgroup float weights[RichVerifyMaximumSplits];                  \
    threadgroup float group_values[8];                                     \
    richengine_verify_attention_reduce_phase<Heads, Group, HeadDim, VRows>(      \
        partials, statistics, output, params, group, thread_index,         \
        weights, group_values);                                            \
  }
#define PAGED_VERIFY_REDUCE_HD_BOTH(Name, Name8, Heads, Group, HeadDim)             \
  PAGED_VERIFY_REDUCE_HD(Name, Heads, Group, HeadDim,                        \
                         RICHENGINE_TARGET_VERIFY_ROWS)                      \
  PAGED_VERIFY_REDUCE_HD(Name8, Heads, Group, HeadDim, 8)
PAGED_VERIFY_REDUCE_HD_BOTH(verify_attention_reduce_hd128, verify_attention_reduce_hd128_m8, 2, 8, 128)
PAGED_VERIFY_REDUCE_HD_BOTH(verify_attention_reduce_hd64, verify_attention_reduce_hd64_m8, 8, 4, 64)
PAGED_VERIFY_REDUCE_HD_BOTH(verify_attention_reduce_k8q5d64, verify_attention_reduce_k8q5d64_m8, 8, 5, 64)
PAGED_VERIFY_REDUCE_HD_BOTH(verify_attention_reduce_k8q4d128, verify_attention_reduce_k8q4d128_m8, 8, 4, 128)
PAGED_VERIFY_REDUCE_HD_BOTH(verify_attention_reduce_k4q4d128, verify_attention_reduce_k4q4d128_m8, 4, 4, 128)
PAGED_VERIFY_REDUCE_HD_BOTH(verify_attention_reduce_k2q16d128, verify_attention_reduce_k2q16d128_m8, 2, 16, 128)
#undef PAGED_VERIFY_REDUCE_HD

// Gemma 4's reduces: the sliding layers' KV8 group-2 of 256 (threadgroup
// 256, eight simdgroup maxima) and the global layers' KV2 group-8 of 512
// (threadgroup 512, sixteen).
PAGED_VERIFY_REDUCE_ENTRY_BOTH(verify_attention_reduce_gemma_h256, verify_attention_reduce_gemma_h256_m8, 8, 2, 256)

PAGED_VERIFY_REDUCE_ENTRY_BOTH(verify_attention_reduce_gemma_hd512, verify_attention_reduce_gemma_hd512_m8, 2, 8, 512)

// The reduce/gather fusion of the no-gate targets (dense hd128, LFM2 hd64):
// the reduce/gate kernel's structure minus the gate multiply — the same
// per-row split reduce as verify_attention_reduce_hd*, writing the bf16
// value straight into the out-projection's [row][query head][dimension]
// hidden layout. One dispatch replaces reduce plus verify_attention_gather.
// The reduced bits equal the reduce kernel's, and the gather's bf16 -> float
// -> bf16 copy is exact, so the hidden rows are bit-identical. The attention
// staging rows are not written: with no gate nothing reads them afterward.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim,
          uint VRows = RICHENGINE_TARGET_VERIFY_ROWS>
inline void richengine_verify_attention_reduce_gather_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *hidden,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights, threadgroup float *group_values) {
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  constexpr ushort M = VRows * QueryHeadsPerKVHead;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= HeadDim)
    return;
  const bfloat value =
      richengine_attention_reduce_value<QueryHeadsPerKVHead,
                                    VRows, HeadDim>(
          partials, statistics, lane_params.committed_tokens,
          lane_params.active_rows, lane_params.split_count,
          (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits,
          fused_row, thread_index, weights, group_values);
  const uint row = fused_row / QueryHeadsPerKVHead;
  if (row >= lane_params.active_rows)
    return;
  const uint query_head =
      kv_head * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead;
  hidden[((ulong(batch) * lane_params.row_capacity + row) * QHeads +
          query_head) *
             HeadDim +
         thread_index] = value;
}

#define PAGED_VERIFY_REDUCE_GATHER(Name, Heads, Group, HeadDim, VRows)     \
  kernel void Name(                                                        \
      device const bfloat *partials [[buffer(0)]],                          \
      device const float *statistics [[buffer(1)]],                        \
      device bfloat *hidden [[buffer(2)]],                                 \
      constant RichVerifyAttentionParams *params [[buffer(3)]],          \
      uint3 group [[threadgroup_position_in_grid]],                        \
      uint thread_index [[thread_index_in_threadgroup]]) {                 \
    threadgroup float weights[RichVerifyMaximumSplits];                  \
    threadgroup float group_values[8];                                     \
    richengine_verify_attention_reduce_gather_phase<Heads, Group, HeadDim,   \
                                                    VRows>(                  \
        partials, statistics, hidden, params, group, thread_index,         \
        weights, group_values);                                            \
  }
#define PAGED_VERIFY_REDUCE_GATHER_BOTH(Name, Name8, Heads, Group, HeadDim)       \
  PAGED_VERIFY_REDUCE_GATHER(Name, Heads, Group, HeadDim,                  \
                             RICHENGINE_TARGET_VERIFY_ROWS)                \
  PAGED_VERIFY_REDUCE_GATHER(Name8, Heads, Group, HeadDim, 8)
PAGED_VERIFY_REDUCE_GATHER_BOTH(verify_attention_reduce_gather_hd128, verify_attention_reduce_gather_hd128_m8, 2, 8, 128)
PAGED_VERIFY_REDUCE_GATHER_BOTH(verify_attention_reduce_gather_hd64, verify_attention_reduce_gather_hd64_m8, 8, 4, 64)
PAGED_VERIFY_REDUCE_GATHER_BOTH(verify_attention_reduce_gather_k8q5d64, verify_attention_reduce_gather_k8q5d64_m8, 8, 5, 64)
PAGED_VERIFY_REDUCE_GATHER_BOTH(verify_attention_reduce_gather_k8q4d128, verify_attention_reduce_gather_k8q4d128_m8, 8, 4, 128)
PAGED_VERIFY_REDUCE_GATHER_BOTH(verify_attention_reduce_gather_k2q16d128, verify_attention_reduce_gather_k2q16d128_m8, 2, 16, 128)
#undef PAGED_VERIFY_REDUCE_GATHER

// Gemma's fused reduce/gathers, with group_values sized to the head
// dimension's simdgroup count (hd512's sixteen).
PAGED_VERIFY_REDUCE_GATHER_ENTRY_BOTH(verify_attention_reduce_gather_gemma_h256, verify_attention_reduce_gather_gemma_h256_m8, 8, 2, 256)

PAGED_VERIFY_REDUCE_GATHER_ENTRY_BOTH(verify_attention_reduce_gather_gemma_hd512, verify_attention_reduce_gather_gemma_hd512_m8, 2, 8, 512)

// The tree reduces: a RICHENGINE_TREE_VERIFY_NODES-row tile per lane, with the
// runtime active row count deciding which rows carry splits. Rows past a
// lane's emitted nodes reduce to zeros, exactly as inactive chain rows do.
template <uint KVHeads, uint QueryHeadsPerKVHead,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION>
inline void richengine_verify_tree_attention_reduce_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *output,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights, threadgroup float *group_values) {
  constexpr ushort M = RICHENGINE_TREE_VERIFY_NODES * QueryHeadsPerKVHead;
  constexpr ushort D = HeadDim;
  uint kv_head = group.x;
  uint fused_row = group.y;
  uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= D)
    return;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  richengine_attention_reduce_row<QueryHeadsPerKVHead,
                              RICHENGINE_TREE_VERIFY_NODES, HeadDim>(
      partials, statistics,
      output + (ulong(batch) * KVHeads + kv_head) * group_stride,
      lane_params.committed_tokens, lane_params.active_rows,
      lane_params.split_count,
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits, fused_row,
      thread_index, weights, group_values);
}

#define PAGED_VERIFY_TREE_REDUCE(Name, Heads, Group, HeadDim)              \
  kernel void Name(                                                        \
      device const bfloat *partials [[buffer(0)]],                          \
      device const float *statistics [[buffer(1)]],                        \
      device bfloat *output [[buffer(2)]],                                 \
      constant RichVerifyAttentionParams *params [[buffer(3)]],          \
      uint3 group [[threadgroup_position_in_grid]],                        \
      uint thread_index [[thread_index_in_threadgroup]]) {                 \
    threadgroup float weights[RichVerifyMaximumSplits];                  \
    threadgroup float group_values[8];                                     \
    richengine_verify_tree_attention_reduce_phase<Heads, Group, HeadDim>(      \
        partials, statistics, output, params, group, thread_index,         \
        weights, group_values);                                            \
  }
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce, 4, 6, 256)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_kv4_g4, 4, 4, 256)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_kv2_g8, 2, 8, 256)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_hd128, 2, 8, 128)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_hd64, 8, 4, 64)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_k8q5d64, 8, 5, 64)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_k8q4d128, 8, 4, 128)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_k4q4d128, 4, 4, 128)
PAGED_VERIFY_TREE_REDUCE(verify_tree_attention_reduce_k2q16d128, 2, 16, 128)
#undef PAGED_VERIFY_TREE_REDUCE

// The tree reduce/gate fusion: the same per-element gate as the chain's,
// with the packed QKV and hidden row strides taken from the lane's runtime
// row count.
template <uint KVHeads, uint QueryHeadsPerKVHead>
inline void richengine_verify_tree_attention_reduce_gate_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *output, device const bfloat *packed_qkv,
    device bfloat *hidden,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights, threadgroup float *group_values) {
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  constexpr uint D = RichKvHeadDimension;
  constexpr uint PackedStride = 2 * QHeads * D + 2 * KVHeads * D;
  constexpr ushort M = RICHENGINE_TREE_VERIFY_NODES * QueryHeadsPerKVHead;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= D)
    return;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  const bfloat value = richengine_attention_reduce_value<QueryHeadsPerKVHead,
                                                     RICHENGINE_TREE_VERIFY_NODES>(
      partials, statistics, lane_params.committed_tokens, lane_params.active_rows,
      lane_params.split_count,
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits, fused_row,
      thread_index, weights, group_values);
  output[(ulong(batch) * KVHeads + kv_head) * group_stride + fused_row * D +
         thread_index] = value;
  const uint row = fused_row / QueryHeadsPerKVHead;
  if (row >= lane_params.active_rows)
    return;
  const uint query_head = kv_head * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead;
  const float gate = float(
      packed_qkv[(ulong(batch) * RICHENGINE_TREE_VERIFY_NODES + row) * PackedStride +
                 query_head * 2 * D + D + thread_index]);
  hidden[((ulong(batch) * RICHENGINE_TREE_VERIFY_NODES + row) * QHeads +
          query_head) *
             D +
         thread_index] = bfloat(float(value) * richengine_sigmoid(gate));
}

#define PAGED_VERIFY_TREE_REDUCE_GATE(Name, Heads, Group)                     \
  kernel void Name(                                                             \
      device const bfloat *partials [[buffer(0)]],                               \
      device const float *statistics [[buffer(1)]],                             \
      device bfloat *output [[buffer(2)]],                                      \
      device const bfloat *packed_qkv [[buffer(3)]],                            \
      device bfloat *hidden [[buffer(4)]],                                      \
      constant RichVerifyAttentionParams *params [[buffer(5)]],               \
      uint3 group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]]) {                      \
    threadgroup float weights[RichVerifyMaximumSplits];                       \
    threadgroup float group_values[8];                                          \
    richengine_verify_tree_attention_reduce_gate_phase<Heads, Group>(               \
        partials, statistics, output, packed_qkv, hidden, params, group,        \
        thread_index, weights, group_values);                                   \
  }

PAGED_VERIFY_TREE_REDUCE_GATE(verify_tree_attention_reduce_gate, 4, 6)
PAGED_VERIFY_TREE_REDUCE_GATE(verify_tree_attention_reduce_gate_kv4_g4, 4, 4)
PAGED_VERIFY_TREE_REDUCE_GATE(verify_tree_attention_reduce_gate_kv2_g8, 2, 8)
#undef PAGED_VERIFY_TREE_REDUCE_GATE

// LFM3's head-wise gate on the fused reduce: `gates` holds each row's
// QHeads sigmoid inputs (the gate projection's output), one scalar per
// query head — the counterpart of _reduce_gate's interleaved [q|gate]
// rows.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim, uint VRows>
inline void richengine_verify_attention_reduce_headgate_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *output, device const bfloat *gates, device bfloat *hidden,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights,
    threadgroup float *group_values) {
  constexpr uint D = HeadDim;
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  constexpr ushort M = VRows * QueryHeadsPerKVHead;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= D)
    return;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  const bfloat value = richengine_attention_reduce_value<QueryHeadsPerKVHead,
                                                     VRows, HeadDim>(
      partials, statistics, lane_params.committed_tokens, lane_params.active_rows,
      lane_params.split_count,
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits, fused_row,
      thread_index, weights, group_values);
  output[(ulong(batch) * KVHeads + kv_head) * group_stride + fused_row * D +
         thread_index] = value;
  const uint row = fused_row / QueryHeadsPerKVHead;
  if (row >= lane_params.active_rows)
    return;
  const uint query_head = kv_head * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead;
  const float gate = float(
      gates[(ulong(batch) * lane_params.row_capacity + row) * 256u +
            query_head]);
  hidden[((ulong(batch) * lane_params.row_capacity + row) * QHeads + query_head) *
             D +
         thread_index] = bfloat(float(value) * richengine_sigmoid(gate));
}

#define PAGED_VERIFY_REDUCE_HEADGATE(Name, Heads, Group, HeadDim, VRows)    \
  kernel void Name(                                                             \
      device const bfloat *partials [[buffer(0)]],                               \
      device const float *statistics [[buffer(1)]],                             \
      device bfloat *output [[buffer(2)]],                                      \
      device const bfloat *gates [[buffer(3)]],                                 \
      device bfloat *hidden [[buffer(4)]],                                      \
      constant RichVerifyAttentionParams *params [[buffer(5)]],               \
      uint3 group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]]) {                      \
    threadgroup float weights[RichVerifyMaximumSplits];                       \
    threadgroup float group_values[8];                                          \
    richengine_verify_attention_reduce_headgate_phase<Heads, Group, HeadDim, VRows>( \
        partials, statistics, output, gates, hidden, params, group,           \
        thread_index, weights, group_values);                                   \
  }
PAGED_VERIFY_REDUCE_HEADGATE(verify_attention_reduce_headgate_k4q4d128, 4, 4, 128, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_HEADGATE(verify_attention_reduce_headgate_k4q4d128_m8, 4, 4, 128, 8)
#undef PAGED_VERIFY_REDUCE_HEADGATE

// The tree variant: the lane's row capacity is RICHENGINE_TREE_VERIFY_NODES.
template <uint KVHeads, uint QueryHeadsPerKVHead, uint HeadDim>
inline void richengine_verify_tree_attention_reduce_headgate_phase(
    device const bfloat *partials, device const float *statistics,
    device bfloat *output, device const bfloat *gates, device bfloat *hidden,
    constant RichVerifyAttentionParams *params, uint3 group,
    uint thread_index, threadgroup float *weights,
    threadgroup float *group_values) {
  constexpr uint D = HeadDim;
  constexpr uint QHeads = KVHeads * QueryHeadsPerKVHead;
  constexpr ushort M = RICHENGINE_TREE_VERIFY_NODES * QueryHeadsPerKVHead;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint batch = group.z;
  constant RichVerifyAttentionParams &lane_params = params[batch];
  if (!richengine_verify_attention_contract_valid(lane_params) ||
      kv_head >= KVHeads || fused_row >= M || thread_index >= D)
    return;
  constexpr ulong group_stride =
      ulong(RICHENGINE_VERIFY_CHUNK_STRIDE) * QueryHeadsPerKVHead * D;
  const bfloat value = richengine_attention_reduce_value<QueryHeadsPerKVHead,
                                                     RICHENGINE_TREE_VERIFY_NODES,
                                                     HeadDim>(
      partials, statistics, lane_params.committed_tokens, lane_params.active_rows,
      lane_params.split_count,
      (ulong(batch) * KVHeads + kv_head) * lane_params.slot_splits, fused_row,
      thread_index, weights, group_values);
  output[(ulong(batch) * KVHeads + kv_head) * group_stride + fused_row * D +
         thread_index] = value;
  const uint row = fused_row / QueryHeadsPerKVHead;
  if (row >= lane_params.active_rows)
    return;
  const uint query_head = kv_head * QueryHeadsPerKVHead + fused_row % QueryHeadsPerKVHead;
  const float gate = float(
      gates[(ulong(batch) * RICHENGINE_TREE_VERIFY_NODES + row) * 256u +
            query_head]);
  hidden[((ulong(batch) * RICHENGINE_TREE_VERIFY_NODES + row) * QHeads +
          query_head) *
             D +
         thread_index] = bfloat(float(value) * richengine_sigmoid(gate));
}

#define PAGED_VERIFY_TREE_REDUCE_HEADGATE(Name, Heads, Group, HeadDim)      \
  kernel void Name(                                                             \
      device const bfloat *partials [[buffer(0)]],                               \
      device const float *statistics [[buffer(1)]],                             \
      device bfloat *output [[buffer(2)]],                                      \
      device const bfloat *gates [[buffer(3)]],                                 \
      device bfloat *hidden [[buffer(4)]],                                      \
      constant RichVerifyAttentionParams *params [[buffer(5)]],               \
      uint3 group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]]) {                      \
    threadgroup float weights[RichVerifyMaximumSplits];                       \
    threadgroup float group_values[8];                                          \
    richengine_verify_tree_attention_reduce_headgate_phase<Heads, Group, HeadDim>( \
        partials, statistics, output, gates, hidden, params, group,           \
        thread_index, weights, group_values);                                   \
  }
PAGED_VERIFY_TREE_REDUCE_HEADGATE(verify_tree_attention_reduce_headgate_k4q4d128, 4, 4, 128)
#undef PAGED_VERIFY_TREE_REDUCE_HEADGATE

// The DuoAttention (_duo) reduces: the chain's per-row split reduce with
// each KV head's written split count recomputed over its sink-plus-window
// page range, which the _duo splits partition. The policy constant trails
// the parameters. The kv cores only, matching the _duo split entries.
#define PAGED_VERIFY_REDUCE_DUO(Name, KVHeads, Group, VRows)                \
  kernel void Name(                                                          \
      device const bfloat *partials [[buffer(0)]],                            \
      device const float *statistics [[buffer(1)]],                          \
      device bfloat *output [[buffer(2)]],                                   \
      constant RichVerifyAttentionParams *params [[buffer(3)]],              \
      constant RichDuoAttentionPolicy &duo [[buffer(4)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    threadgroup float weights[RichVerifyMaximumSplits];                      \
    threadgroup float group_values[8];                                       \
    richengine_verify_attention_reduce_phase<KVHeads, Group,                \
        RICHENGINE_KV_HEAD_DIMENSION, VRows>(                                \
        partials, statistics, output, params, group, thread_index,           \
        weights, group_values, duo);                                         \
  }

PAGED_VERIFY_REDUCE_DUO(verify_attention_reduce_duo, 4, 6, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_DUO(verify_attention_reduce_duo_m8, 4, 6, 8)
// The kv4/g4 core's (_kv4_g4_duo) reduces: same recompute at Group 4.
PAGED_VERIFY_REDUCE_DUO(verify_attention_reduce_kv4_g4_duo, 4, 4, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_DUO(verify_attention_reduce_kv4_g4_duo_m8, 4, 4, 8)
// The kv2/g8 core's (_kv2_g8_duo) reduces at Group 8.
PAGED_VERIFY_REDUCE_DUO(verify_attention_reduce_kv2_g8_duo, 2, 8, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_DUO(verify_attention_reduce_kv2_g8_duo_m8, 2, 8, 8)
#undef PAGED_VERIFY_REDUCE_DUO

// The fused reduce/gate twin: the same per-head written-split recompute, the
// query-gate epilogue unchanged.
#define PAGED_VERIFY_REDUCE_GATE_DUO(Name, KVHeads, Group, VRows)           \
  kernel void Name(                                                          \
      device const bfloat *partials [[buffer(0)]],                            \
      device const float *statistics [[buffer(1)]],                          \
      device bfloat *output [[buffer(2)]],                                   \
      device const bfloat *packed_qkv [[buffer(3)]],                         \
      device bfloat *hidden [[buffer(4)]],                                   \
      constant RichVerifyAttentionParams *params [[buffer(5)]],              \
      constant RichDuoAttentionPolicy &duo [[buffer(6)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                          \
      uint thread_index [[thread_index_in_threadgroup]]) {                   \
    threadgroup float weights[RichVerifyMaximumSplits];                      \
    threadgroup float group_values[8];                                       \
    richengine_verify_attention_reduce_gate_phase<KVHeads, Group, VRows>(    \
        partials, statistics, output, packed_qkv, hidden, params, group,     \
        thread_index, weights, group_values, duo);                           \
  }

PAGED_VERIFY_REDUCE_GATE_DUO(verify_attention_reduce_gate_duo, 4, 6, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_GATE_DUO(verify_attention_reduce_gate_duo_m8, 4, 6, 8)
PAGED_VERIFY_REDUCE_GATE_DUO(verify_attention_reduce_gate_kv4_g4_duo, 4, 4, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_GATE_DUO(verify_attention_reduce_gate_kv4_g4_duo_m8, 4, 4, 8)
PAGED_VERIFY_REDUCE_GATE_DUO(verify_attention_reduce_gate_kv2_g8_duo, 2, 8, RICHENGINE_TARGET_VERIFY_ROWS)
PAGED_VERIFY_REDUCE_GATE_DUO(verify_attention_reduce_gate_kv2_g8_duo_m8, 2, 8, 8)
#undef PAGED_VERIFY_REDUCE_GATE_DUO
