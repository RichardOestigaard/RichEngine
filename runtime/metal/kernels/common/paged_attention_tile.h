#pragma once

#include "metal/abi/DuoAttention.h"
#include "metal/abi/PagedAttention.h"
#include "metal/kernels/common/int8_activations.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/kv_paging.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// Paged attention over INT8 or BF16 KV. INT8 has one fp32 scale per
// (token, KV head); BF16 reads the stored values directly. The preceding
// store writes current rows to their final slots; committed_tokens controls
// visibility, and the next command overwrites rejected verify rows.
//
// A threadgroup owns one KV head, query tile and history split. It processes
// the tile's GQA group as M = rows x query heads per KV head. Each split writes
// fp32 partials and statistics for a fixed-order reduce.
//
// Prefill and verify share this device-operand page loop.
constant uint RichVerifyMaximumSplits =
    RICHENGINE_VERIFY_ATTENTION_MAXIMUM_SPLITS;
constant uint RichPrefillTileRows = RICHENGINE_PREFILL_ATTENTION_TILE_ROWS;
constant uint RichPrefillMaximumSplits =
    RICHENGINE_PREFILL_ATTENTION_MAXIMUM_SPLITS;

inline bool richengine_prefill_attention_contract_valid(
    constant RichPrefillAttentionParams &params) {
  return params.rows > 0 && params.rows <= RICHENGINE_PREFILL_TOKEN_BUDGET &&
         params.chunk_stride >= params.rows &&
         params.chunk_stride <= RICHENGINE_PREFILL_TOKEN_BUDGET &&
         params.chunk_stride % RICHENGINE_TARGET_KV_BLOCK_TOKENS == 0 &&
         params.page_table_entries >=
             (params.committed_tokens + params.rows +
              RichKvPageTokens - 1) /
                 RichKvPageTokens &&
         params.kv.extent_pages > 0 && params.split_count > 0 &&
         params.split_count <= RichPrefillMaximumSplits &&
         ulong(params.committed_tokens) + params.rows <=
             ulong(RICHENGINE_MAXIMUM_PHYSICAL_KV_TOKENS);
}

inline bool richengine_verify_attention_contract_valid(
    constant RichVerifyAttentionParams &params) {
  return params.active_rows > 0 &&
         params.active_rows <= params.row_capacity &&
         params.page_table_entries >=
             (params.committed_tokens + params.active_rows +
              RichKvPageTokens - 1) /
                 RichKvPageTokens &&
         params.kv.extent_pages > 0 &&
         ulong(params.committed_tokens) + params.active_rows <=
             ulong(RICHENGINE_MAXIMUM_PHYSICAL_KV_TOKENS) &&
         params.split_count > 0 &&
         params.split_count <= RichVerifyMaximumSplits &&
         params.slot_splits >= params.split_count &&
         params.slot_splits <= RichVerifyMaximumSplits;
}

// Split and reduce derive the same balanced partition of each query tile's
// visible pages. Causal masking remains per query row inside each split.
inline uint richengine_attention_pages(uint visible_tokens) {
  return (visible_tokens + RichKvPageTokens - 1) / RichKvPageTokens;
}

inline uint richengine_attention_pages_per_split(uint pages, uint splits) {
  return (pages + splits - 1) / splits;
}

// A KV head's virtual page space under a DuoAttention policy (the _duo
// kernels): a streaming head's splits partition its admitted pages — the
// sink's leading pages, then the trailing window's — and virtual page v
// remaps to a physical page of the table (richengine_duo_page). The window's
// first page is the one covering the EARLIEST row's window start; the
// per-token mask trims each row's own window exactly, so a tile's rows share
// the one range. An unmasked head's space is the identity over every visible
// page: sink_pages 0 and window begin 0 leave the arithmetic untouched.
struct RichDuoPageRange {
  uint pages;
  uint sink_pages;
  uint window_begin_page;
};

inline RichDuoPageRange
richengine_duo_page_range(RichDuoAttentionPolicy duo, uint kv_head,
                          uint committed_tokens, uint visible_tokens) {
  const uint total = richengine_attention_pages(visible_tokens);
  if (!duo.head_mask || !((duo.head_mask >> kv_head) & 1u))
    return {total, 0, 0};
  const uint sink =
      min(richengine_attention_pages(duo.sink_tokens), total);
  const uint window_begin = committed_tokens + 1 > duo.window_tokens
                                ? committed_tokens + 1 - duo.window_tokens
                                : 0;
  const uint begin = max(window_begin / RichKvPageTokens, sink);
  return {sink + (total > begin ? total - begin : 0), sink, begin};
}

inline uint richengine_duo_page(RichDuoPageRange range, uint vpage) {
  return vpage < range.sink_pages
             ? vpage
             : range.window_begin_page + (vpage - range.sink_pages);
}

// The mapped pages whose every token every fused row of the tile admits
// untested, so their softmax tests none. [begin, end) is the trailing run:
// all its tokens are committed — below committed_tokens a row_mask bit is
// never read and every row's causal limit passes — at or past the last
// active row's window start, whose causal end is the largest and whose
// window start therefore bounds every row's. Pages below `sink` are whole
// through the mask's t < duo_sink clause instead; the page loop tests the
// duo-mapped page, whose token range is what the softmax sees. Upstream
// 1.7.1's whole-page fast path (splash_attention_whole_pages); llama.cpp's
// fa_tensor.metal likewise skips the mask of blocks it classed unmasked.
struct RichAttentionWholePages {
  uint begin;
  uint end;
  uint sink;
};

inline RichAttentionWholePages
richengine_attention_whole_pages(uint committed_tokens, uint active_rows,
                                 uint window_tokens, uint duo_sink_tokens) {
  constexpr uint N = RichKvPageTokens;
  const uint last_end = committed_tokens + active_rows;
  const uint window_begin =
      window_tokens != 0 && last_end > window_tokens
          ? last_end - window_tokens
          : 0;
  return {(window_begin + N - 1) / N, committed_tokens / N,
          min(duo_sink_tokens, committed_tokens) / N};
}

// One Page32 block of one tile: key-scaled scores become value-scaled bf16
// probabilities and the row statistics advance. Four lanes own one fused row,
// eight consecutive tokens each, so the row maximum and sum are two xor
// shuffles instead of a 32-lane reduction per row and the eight bf16
// probabilities leave as one 16-byte store. Threads past 4 x FusedRows
// (kv4_g6: simdgroups 6 and 7) only take part in the caller's barriers.
// The float4 loads need 16-byte aligned slabs (alignas in the entries) and
// the page's 32 key and value scales as float4 vectors, in device memory
// (richengine_q8_scale_index is a multiple of 32 floats and every region of an
// extent starts 64 KiB-aligned).
// Rows whose running maximum grew atomically set the shared boolean rescale
// flag. Existing threadgroup barriers separate reset, concurrent set, and
// read; relaxed atomics make the same-value writes safe without changing
// arithmetic.
// Score is float for bf16 queries and KV, int for the INT8 x INT8 product
// of the q8q kernels (int32 is exact: |sum| < 2^24 at 512 dimensions).
// query_scale is the fused row's INT8 query scale — 1.0 on the bf16 path,
// whose product is unchanged.
// Masked false is a page every row of the tile sees wholly
// (richengine_attention_whole_pages): its tokens are all admitted, untested.
template <uint QueryHeadsPerKVHead, uint RowsPerTile, bool Quantized,
          bool Masked, uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION,
          uint TokensPerLane = 8, typename Score = float>
inline void richengine_attention_page_softmax(
    threadgroup const Score *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale,
    threadgroup atomic<uint, thread_scope_threadgroup> *rescale,
    device const float4 *key_scales, device const float4 *value_scales,
    uint token_start, uint fused_row_offset,
    uint visible_tokens, uint committed_tokens, uint active_rows,
    device const uint *row_masks, uint thread_index, float qk_scale = 0.0f,
    uint window_tokens = 0, uint duo_sink_tokens = 0,
    float query_scale = 1.0f) {
  constexpr uint N = RichKvPageTokens;
  constexpr uint FusedRows = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint LanesPerRow = N / TokensPerLane;
  static_assert(N % TokensPerLane == 0 && TokensPerLane % 8 == 0,
                "each softmax lane covers whole float4 vector groups");
  static_assert(N == 32, "four lanes of eight tokens span one page");
  static_assert(LanesPerRow * FusedRows <= 256,
                "one softmax lane per thread of the 256-thread tile");
  if (thread_index >= LanesPerRow * FusedRows)
    return;
  const uint fused_row = thread_index / LanesPerRow;
  const uint column = thread_index % LanesPerRow * TokensPerLane;
  bool admitted[TokensPerLane];
  if constexpr (Masked) {
    const uint query_row =
        (fused_row_offset + fused_row) / QueryHeadsPerKVHead;
    const uint causal_end =
        committed_tokens + min(query_row, active_rows - 1) + 1;
    const uint limit = min(visible_tokens, causal_end);
    // A nonzero window_tokens admits only the last window_tokens tokens
    // ending at the row's causal end (Gemma 4's sliding-window layers); zero
    // is the full causal history. A nonzero duo_sink_tokens additionally
    // admits the first duo_sink_tokens tokens unconditionally — a
    // DuoAttention streaming head's sink range beside its trailing window.
    const uint duo_sink = duo_sink_tokens;
    const uint window_begin =
        window_tokens != 0 && causal_end > window_tokens
            ? causal_end - window_tokens
            : 0;
    // A tree lane's scratch tokens are not a prefix of its query row: the
    // row's ancestor bitmask decides which of the visible rows past the
    // committed history it attends. A null mask is the chain's causal limit.
    const uint row_mask = row_masks ? row_masks[query_row] : 0u;
    const uint token = token_start + column;
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j) {
      const uint t = token + j;
      admitted[j] = (t < duo_sink || t >= window_begin) &&
          (!row_masks ? t < limit
          : (t < committed_tokens) ||
                (t < visible_tokens && (row_mask >> (t - committed_tokens)) & 1u));
    }
  } else {
#pragma unroll
    for (uint j = 0; j < TokensPerLane; ++j)
      admitted[j] = true;
  }
  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(
          scores + fused_row * N + column);
  const uint vector = column / 4;
  float score[TokensPerLane];
  {
    float score_scale =
        qk_scale != 0.0f ? qk_scale
                         : (HeadDim == 64    ? 0.125f
                            : HeadDim == 128 ? 0.08838834764831845f
                                             : 0.0625f);
    // An INT8 query row's scale joins the same product — one rounding of
    // qk_scale * query_scale, as upstream folds it before the loop. A bf16
    // row's 1.0 leaves the scores bit-identical.
    score_scale *= query_scale;
#pragma unroll
    for (uint i = 0; i < TokensPerLane / 4; ++i) {
      float4 s = float4(scores4[i]);
      if constexpr (Quantized)
        s *= key_scales[vector + i];
      s *= score_scale;
      score[4 * i] = s.x, score[4 * i + 1] = s.y, score[4 * i + 2] = s.z,
      score[4 * i + 3] = s.w;
    }
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    score[j] = admitted[j] ? score[j] : -INFINITY;
    local_max = max(local_max, score[j]);
  }
  // The butterfly spans a row's lanes only: with sixteen tokens per lane
  // (fused rows above 64) a row covers two lanes, so the second leg would
  // leak the adjacent row's maxima and sums into this one's softmax.
#pragma unroll
  for (uint lane = 1; lane < LanesPerRow; lane <<= 1)
    local_max = max(local_max, simd_shuffle_xor(local_max, lane));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = admitted[j] ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
#pragma unroll
  for (uint lane = 1; lane < LanesPerRow; lane <<= 1)
    local_sum += simd_shuffle_xor(local_sum, lane);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  // Masked tokens stay exactly zero whatever their stored value scale holds.
  threadgroup bfloat4 *probabilities4 = reinterpret_cast<threadgroup bfloat4 *>(
      probabilities + fused_row * N + column);
#pragma unroll
  for (uint i = 0; i < TokensPerLane / 4; ++i) {
    float4 vs(1.0f);
    if constexpr (Quantized)
      vs = value_scales[vector + i];
    const float4 out(
        score[4 * i] > -INFINITY ? probability[4 * i] * vs.x : 0.0f,
        score[4 * i + 1] > -INFINITY ? probability[4 * i + 1] * vs.y : 0.0f,
        score[4 * i + 2] > -INFINITY ? probability[4 * i + 2] * vs.z : 0.0f,
        score[4 * i + 3] > -INFINITY ? probability[4 * i + 3] * vs.w : 0.0f);
    probabilities4[i] = bfloat4(out);
  }
}

// A q8q split's fused queries as INT8 codes with one scale per fused row, by
// the int8-activation rule (kernels/common/int8_activations.h): q = clamp(
// rint(x * 127 / m), -127, 127) against the row's largest magnitude m, the
// product reconstructing as code * (m / 127). A row holding an infinity or
// a NaN returns a NaN scale, whose scores go on NaN and reduce as a row of
// zeros — the bf16 path's behaviour; a row of zeros or of subnormal
// magnitudes codes to zeros with scale 0. A row's softmax lanes quantize
// it, each a share of its dimensions, so every returned scale belongs to
// the caller's own fused row and a lane never shuffles another row's. The
// lane mapping is the page softmax's — LanesPerRow per fused row, each
// lane's column inside its row — so a scale register is always its row's.
// Lanes past LanesPerRow * M rows are not softmax lanes and return 0.
template <uint M, uint HeadDim, uint LanesPerRow>
inline float richengine_attention_query_codes(device const bfloat *queries,
                                              device int8_t *codes,
                                              uint thread_index) {
  constexpr uint Quarter = HeadDim / LanesPerRow;
  static_assert(Quarter % 4 == 0 && HeadDim % LanesPerRow == 0,
                "codes store as char4 vectors");
  if (thread_index >= LanesPerRow * M)
    return 0.0f;
  const uint row = thread_index / LanesPerRow;
  const uint first = row * HeadDim + (thread_index - row * LanesPerRow) * Quarter;
  device const bfloat4 *source =
      reinterpret_cast<device const bfloat4 *>(queries + first);
  float maximum = 0.0f;
  uint finite = 1;
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i) {
    const bfloat4 query = source[i];
    finite &= !int8_activation_not_finite(query);
    const float4 value = abs(float4(query));
    maximum = max(maximum, max(max(value.x, value.y), max(value.z, value.w)));
  }
  // The lanes of one fused row are contiguous in the threadgroup, so an XOR
  // butterfly within each row's span reduces its magnitude and finiteness.
#pragma unroll
  for (uint lane = 1; lane < LanesPerRow; lane <<= 1) {
    maximum = max(maximum, simd_shuffle_xor(maximum, lane));
    finite &= simd_shuffle_xor(finite, lane);
  }
  const Int8Block block = int8_activation_block(maximum);
  device char4 *target = reinterpret_cast<device char4 *>(codes + first);
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i)
    target[i] = char4(int8_activation_code(float4(source[i]), block.inverse));
  // NaN's bits make a non-finite row's scale NaN even under fast math.
  return as_type<float>(int8_activation_bits(block.scale, finite != 0));
}

// One tile over its split's pages with the INT8 K/V and the scales consumed
// in place as device tensor operands: the prefill tile, and the verify tile
// in its direct placement, which differs only in RowsPerTile. Queries are
// KV-head-major [kv head][row][query head in group][dimension], so the tile's
// fused rows form one contiguous M x D tensor. Each page is reached through
// its table entry (kv_extent.h).
// Three barriers per page order the score store, the softmax and the
// probability reads of PV. Packed-INT4 pages take the same path: both packed
// tensors are token-major (the even element in the low nibble), so each is a
// {D, N} strides {1, D} int4b view of its slab. QK reads keys that way
// directly (NT); an int4b operand must be contiguous along its first extent,
// so PV reads the values as the NN right operand {N, K} = {D, N}. The scales
// are still consumed by the softmax epilogue, unchanged from INT8. The
// probability buffer ping-pongs between pages so a tensorop's operand reads
// — whose ordering with threadgroup writes through threadgroup_barrier is
// not documented — can never overlap the next softmax's stores (the
// probabilities parameter points at a two-page allocation).
// MPasses > 1 runs the fused rows in that many passes of MP = M / MPasses
// rows each, the fp8 tile's MP = M/2 pattern: every pass' QK/PV/softmax
// scratch and, what motivates it at hd512, PV accumulator registers shrink
// by the pass factor (M=64 x D=512 is 128 fp32 per thread — the whole M5
// per-core pool; MP=32 halves that). Row-halving is exact — every fused row
// attends independently, so each pass accumulates and stores its own rows of
// the shared [slot][M][D] partials and [slot][M]{max,sum} statistics layout.
// The reduce kernels and the workspace sizes are unchanged. A caller may
// bound the pass loop with pass_begin/pass_end: the _r2 verify splits give
// each pass its own threadgroup, so the loop runs one pass and partial
// slots still carry every fused row.
// Int8Queries selects the q8q product: queries quantize to int8 codes in the
// threadgroup's own partials slot (the bf16 partials overwrite those bytes
// only after the pass's last page) and the QK product lands as int32 scores,
// exact for |sum| < 2^24. The per-row scale then joins the softmax's score
// scale. Only INT8 pages admit it — see the static_assert.
// Accumulator is the PV running tensor's element: float keeps the fp32
// accumulation, bfloat lets matmul2d accumulate in bf16 (the _a16 kernels,
// dispatched by RICHENGINE_ATTENTION_ACC16 on Apple10+).
template <uint KVHeads, uint QueryHeadsPerKVHead, uint RowsPerTile,
          typename CacheElement,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION, uint MPasses = 1,
          bool Int8Queries = false, typename Accumulator = float>
inline void richengine_paged_attention_tile(
    device bfloat *tile_queries, device const RichKvPage *page_table,
    RichKvLayer kv, uint kv_head, uint committed_tokens, uint active_rows, uint splits,
    uint split, device bfloat *partials, device float *statistics, ulong slot,
    device const uint *row_masks, float qk_scale,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale,
    threadgroup atomic<uint, thread_scope_threadgroup> *rescale,
    uint thread_index, uint window_tokens = 0, uint pass_begin = 0,
    uint pass_end = MPasses, RichDuoAttentionPolicy duo = {}) {
  constexpr ushort M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr ushort MP = M / MPasses;
  static_assert(M % MPasses == 0, "row passes split the fused tile evenly");
  constexpr bool Packed = is_same<CacheElement, RichKvPacked4>::value;
  constexpr bool Quantized = !is_same<CacheElement, bfloat>::value;
  // The QK product's score type and the query element it consumes: int32
  // and int8 for q8q, float and bf16 otherwise.
  using Score = conditional_t<Int8Queries, int, float>;
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  static_assert(!Int8Queries || is_same<CacheElement, int8_t>::value,
                "INT8 queries take INT8 keys");
  static_assert(is_same<Accumulator, float>::value ||
                    is_same<Accumulator, bfloat>::value,
                "the PV accumulator is float or bfloat");
  constexpr ushort N = RichKvPageTokens;
  constexpr ushort D = HeadDim;
  uint visible_tokens = committed_tokens + active_rows;
  // Under a DuoAttention policy the tile's splits partition the head's
  // virtual page space — a streaming head's sink pages plus its trailing
  // window's — and each virtual page remaps to its physical page of the
  // table. An empty policy's identity range costs nothing.
  const RichDuoPageRange duo_range =
      richengine_duo_page_range(duo, kv_head, committed_tokens, visible_tokens);
  const bool duo_streaming =
      duo.head_mask != 0 && ((duo.head_mask >> kv_head) & 1u) != 0;
  uint pages = duo_range.pages;
  uint per_split = richengine_attention_pages_per_split(pages, splits);
  uint page_begin = split * per_split;
  if (page_begin >= pages)
    return;
  uint page_end = min(pages, page_begin + per_split);
  // Pages every row sees wholly take the unmasked softmax; the window and
  // sink the mask applies are the streaming head's when it streams.
  const RichAttentionWholePages whole = richengine_attention_whole_pages(
      committed_tokens, active_rows,
      duo_streaming ? duo.window_tokens : window_tokens,
      duo_streaming ? duo.sink_tokens : 0);

  // Row zero's causal end is the tile's lowest in chain, prefill and tree
  // verify alike: a tree mask selects scratch ancestors, but the window
  // still uses the same clamped row causal end and every committed token
  // precedes it. Pages below row zero's window are therefore dead for every
  // fused row. A wholly dead split leaves exactly the statistics its skipped
  // page loop would leave; the reduce detects the -inf prefix and never
  // reads this slot's partials.
  uint tile_dead_pages = 0;
  if (!duo_streaming && window_tokens != 0) {
    const uint causal_min = committed_tokens + 1;
    if (causal_min > window_tokens)
      tile_dead_pages = (causal_min - window_tokens) / N;
  }
  if (page_end <= tile_dead_pages) {
    for (uint pass = pass_begin; pass < pass_end; ++pass) {
      const uint row_offset = uint(pass) * MP;
      if (thread_index < MP) {
        statistics[(slot * M + row_offset + thread_index) * 2] = -INFINITY;
        statistics[(slot * M + row_offset + thread_index) * 2 + 1] = 0.0f;
      }
    }
    return;
  }

  threadgroup Score *score_tile =
      reinterpret_cast<threadgroup Score *>(scores);
  auto st = tensor(score_tile, dextents<int, 2>{N, MP}, array<int, 2>{1, N});
  // The probability buffer alternates by page parity: whether a tensorop's
  // operand reads are fenced by threadgroup_barrier the way plain loads are
  // is unproven, so a lingering PV read must never collide with the next
  // page's softmax writes (the callers allocate the buffer twice over).
  typedef decltype(tensor(static_cast<threadgroup bfloat *>(nullptr),
                          dextents<int, 2>{N, MP}, array<int, 2>{1, N})
                       .slice<N, MP>(0, 0)) PSliced;
  const RichKvAddressing<KVHeads, CacheElement, HeadDim> addressing(kv, kv_head);
  // QK writes a complete page score tile, the softmax applies an INT8 page's
  // key scales and PV accumulates the running output.
  constexpr auto qk_descriptor =
      matmul2d_descriptor(MP, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  // Packed PV is NN: the token-major values are the {D, N} strides {1, D}
  // right operand, contiguous along D as int4b requires.
  constexpr auto pv_descriptor =
      matmul2d_descriptor(MP, D, N, false, !Packed, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  typedef tensor<device int4b_format, dextents<int, 2>, tensor_inline>
      Packed4Tensor;

  for (uint pass = pass_begin; pass < pass_end; ++pass) {
    const uint row_offset = uint(pass) * MP;
    // q8q codes the pass's rows into this slot of the shared partials before
    // the page loop: device int8 writes must be ordered against the QK
    // tensorop's reads, so the mem_device flag joins the first barrier.
    // The rows' softmax lanes quantize them — the lanes-per-row match is
    // the page softmax's own, so each lane's scale is its own row's.
    constexpr uint QueryLanesPerRow = MP > 64 ? 2 : 4;
    device QueryElement *pass_queries;
    float query_score_scale = 1.0f;
    if constexpr (Int8Queries) {
      device int8_t *codes = reinterpret_cast<device int8_t *>(
          partials + slot * M * D + row_offset * D);
      query_score_scale = richengine_attention_query_codes<MP, HeadDim,
          QueryLanesPerRow>(tile_queries + row_offset * D, codes,
                            thread_index);
      pass_queries = codes;
    } else {
      pass_queries = tile_queries + row_offset * D;
    }
    if (thread_index < MP) {
      row_max[thread_index] = -INFINITY;
      row_sum[thread_index] = 0.0f;
    }
    threadgroup_barrier(
        Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device
                    : mem_flags::mem_threadgroup,
        memory_order_acq_rel);

    auto qt = tensor(pass_queries, dextents<int, 2>{D, MP},
                     array<int, 2>{1, D});
    auto q0 = qt.template slice<D, MP>(0, 0);
    auto running = [&] {
      if constexpr (Packed)
        return pv.template get_destination_cooperative_tensor<
            PSliced,
            decltype(Packed4Tensor(static_cast<device uchar *>(nullptr),
                                   dextents<int, 2>{D, N}, array<int, 2>{1, D})
                         .template slice<D, N>(0, 0)),
            Accumulator>();
      else
        return pv.template get_destination_cooperative_tensor<
            PSliced,
            decltype(tensor(static_cast<device CacheElement *>(nullptr),
                            dextents<int, 2>{N, D}, array<int, 2>{1, N})
                         .template slice<N, D>(0, 0)),
            Accumulator>();
    }();
    // Uniform capacity partitions the logical tile across eight 32-lane
    // groups. Equality proves no padding; otherwise only valid entries may
    // be accessed.
    const bool running_full =
        uint(running.get_capacity()) * (8u * 32u) == uint(MP) * D;
#pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (running_full || running.is_valid_element(index))
        running[index] = Accumulator(0.0f);
    }

    // Pages wholly below this pass's smallest window begin admit no token
    // for any of its rows: the masked softmax leaves the running maximum,
    // sum and output untouched, so their QK/PV work changes nothing. The
    // split's statistics epilogue still runs — an empty page range writes
    // the same -inf/0 a range of dead pages leaves behind. A streaming
    // head's virtual pages already start at its live window.
    uint dead_pages = 0;
    if (!duo_streaming && window_tokens != 0) {
      const uint query_row_min =
          min((pass * MP) / QueryHeadsPerKVHead, active_rows - 1);
      const uint causal_min = committed_tokens + query_row_min + 1;
      if (causal_min > window_tokens)
        dead_pages = (causal_min - window_tokens) / N;
    }
    for (uint vpage = max(page_begin, dead_pages); vpage < page_end; ++vpage) {
      // A streaming head's virtual page maps onto the sink's leading pages,
      // then the window's trailing ones; the mask trims tokens per row.
      const uint page = richengine_duo_page(duo_range, vpage);
      const auto tensors = addressing.page(page_table[page]);
      uint token_start = page * N;
      device const float *key_scales = tensors.key_scales;
      device const float *value_scales = tensors.value_scales;

      auto run_page = [&](auto ks, auto vs) {
        threadgroup bfloat *pbuf = probabilities + (vpage & 1) * (N * MP);
        auto pt = tensor(pbuf, dextents<int, 2>{N, MP}, array<int, 2>{1, N});
        auto p0 = pt.template slice<N, MP>(0, 0);
        auto page_scores = qk.template get_destination_cooperative_tensor<
            decltype(q0), decltype(ks), Score>();
        // One full-dimension product initializes the score CT through MPP.
        qk.run(q0, ks, page_scores);
        page_scores.store(st.template slice<N, MP>(0, 0));
        if (thread_index == 0)
          atomic_store_explicit(rescale, 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
        if ((page >= whole.begin && page < whole.end) || page < whole.sink)
          richengine_attention_page_softmax<QueryHeadsPerKVHead,
              RowsPerTile / MPasses, Quantized, false, HeadDim,
              (MP > 64 ? 16 : 8), Score>(
              score_tile, pbuf, row_max, row_sum, previous_scale, rescale,
              reinterpret_cast<device const float4 *>(key_scales),
              reinterpret_cast<device const float4 *>(value_scales), token_start,
              row_offset, visible_tokens, committed_tokens, active_rows,
              row_masks, thread_index, qk_scale,
              duo_streaming ? duo.window_tokens : window_tokens,
              duo_streaming ? duo.sink_tokens : 0, query_score_scale);
        else
          richengine_attention_page_softmax<QueryHeadsPerKVHead,
              RowsPerTile / MPasses, Quantized, true, HeadDim,
              (MP > 64 ? 16 : 8), Score>(
              score_tile, pbuf, row_max, row_sum, previous_scale, rescale,
              reinterpret_cast<device const float4 *>(key_scales),
              reinterpret_cast<device const float4 *>(value_scales), token_start,
              row_offset, visible_tokens, committed_tokens, active_rows,
              row_masks, thread_index, qk_scale,
              duo_streaming ? duo.window_tokens : window_tokens,
              duo_streaming ? duo.sink_tokens : 0, query_score_scale);
        threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
        if (atomic_load_explicit(rescale, memory_order_relaxed)) {
#pragma unroll
          for (ushort index = 0; index < running.get_capacity(); ++index) {
            if (!running_full && !running.is_valid_element(index))
              continue;
            auto coordinates = running.get_multidimensional_index(index);
            // bfloat has no *= float: the rescale widens through fp32 and
            // rounds back, the same value the fp32 accumulator rescales to.
            if constexpr (is_same<Accumulator, bfloat>::value)
              running[index] = Accumulator(
                  float(running[index]) * previous_scale[coordinates[1]]);
            else
              running[index] *= previous_scale[coordinates[1]];
          }
        }
        pv.run(p0, vs, running);
        threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      };

      if constexpr (Packed) {
        run_page(Packed4Tensor(tensors.keys, dextents<int, 2>{D, N},
                               array<int, 2>{1, D})
                     .template slice<D, N>(0, 0),
                 Packed4Tensor(tensors.values, dextents<int, 2>{D, N},
                               array<int, 2>{1, D})
                     .template slice<D, N>(0, 0));
      } else {
        run_page(
            tensor(tensors.keys, dextents<int, 2>{D, N}, array<int, 2>{1, D})
                .template slice<D, N>(0, 0),
            tensor(tensors.values, dextents<int, 2>{N, D}, array<int, 2>{1, N})
                .template slice<N, D>(0, 0));
      }
    }
    // bf16 on the bus: half the partial round-trip at ~0.2% per element —
    // inside the merge's fp64 gate; the accumulator's precision is the
    // caller's Accumulator (float, or bfloat on the _a16 kernels).
#pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index))
        continue;
      const auto coordinates = running.get_multidimensional_index(index);
      partials[slot * M * D + (row_offset + coordinates[1]) * D + coordinates[0]] =
          bfloat(running[index]);
    }
    if (thread_index < MP) {
      statistics[(slot * M + row_offset + thread_index) * 2] =
          row_max[thread_index];
      statistics[(slot * M + row_offset + thread_index) * 2 + 1] =
          row_sum[thread_index];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  }
}

// Partials are [slot][fused row][dimension]; statistics are
// [slot][fused row]{max, sum}. The callers lay slots out as
// [tile][KV head][split] (prefill) and [lane][KV head][split] (verify).
// Combines the splits of one fused row in split order. Only splits that own
// at least one page were written; the partition is recomputed here. The
// statistics are shared by all 256 output dimensions: their weights are
// computed once per row, then each lane streams one dimension of the
// partials. A row past the tile's active rows is written as zeros; a
// threadgroup owns one fused row, so it returns uniformly. The value form
// feeds richengine_attention_reduce_row and the fused verify reduce/gate, which
// scales the same bf16 result by its query gate.
template <uint QueryHeadsPerKVHead, uint RowsPerTile,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION>
inline bfloat richengine_attention_reduce_value(
    device const bfloat *partials, device const float *statistics,
    uint committed_tokens, uint active_rows,
    uint splits, ulong head_slot, uint fused_row, uint thread_index,
    threadgroup float *weights, threadgroup float *group_values,
    uint visible_tokens = 0, RichDuoAttentionPolicy duo = {},
    uint kv_head = 0) {
  constexpr uint M = RowsPerTile * QueryHeadsPerKVHead;
  constexpr uint D = HeadDim;
  constexpr uint Groups = D / 32;
  if (fused_row / QueryHeadsPerKVHead >= active_rows)
    return bfloat(0.0f);
  // The splits' partition must match the tile's: a DuoAttention streaming
  // head's splits cover only its sink-plus-window virtual pages.
  const uint pages =
      richengine_duo_page_range(duo, kv_head, committed_tokens,
                                visible_tokens ? visible_tokens
                                               : committed_tokens + active_rows)
          .pages;
  const uint per_split = richengine_attention_pages_per_split(pages, splits);
  const uint written = (pages + per_split - 1) / per_split;
  const uint lane = thread_index % 32, sg = thread_index / 32;
  // A windowed row's dead splits are a leading prefix: pages ascend and its
  // window start is fixed. Their maximum stays exactly -inf; merging one is
  // an exact no-op, and its zero terms lead the ordered sums, so dropping
  // the prefix leaves every nonzero addition in the same order. Full
  // attention's first written split is always live, making this scan a
  // no-op there. Every thread repeats it in registers — written is at most
  // 128 — rather than paying another threadgroup broadcast barrier.
  uint first_live = 0;
  while (first_live < written &&
         statistics[((head_slot + first_live) * M + fused_row) * 2] ==
             -INFINITY)
    ++first_live;
  // Threads cover the remaining written splits strided, so a head dimension
  // below the maximum split count still reduces every split.
  float maximum = -INFINITY;
  for (uint split = first_live + thread_index; split < written; split += D)
    maximum = max(maximum,
                  statistics[((head_slot + split) * M + fused_row) * 2]);
  const float group_maximum = simd_max(maximum);
  if (lane == 0) group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  const float row_maximum =
      simd_max(lane < Groups ? group_values[lane] : -INFINITY);
  for (uint split = first_live + thread_index; split < written; split += D)
    weights[split] = fast::exp(
        statistics[((head_slot + split) * M + fused_row) * 2] - row_maximum);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  // The denominator is row-invariant: one thread accumulates it in the
  // original split order — a parallel or reassociated sum changes
  // speculative acceptance on real model prompts — and the row's threads
  // read the broadcast. group_values' maxima were consumed before the
  // barrier, so slot 0 is free.
  if (thread_index == 0) {
    float sum = 0.0f;
    for (uint split = first_live; split < written; ++split)
      sum += weights[split] *
          statistics[((head_slot + split) * M + fused_row) * 2 + 1];
    group_values[0] = sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  const float denominator = group_values[0];
  float numerator = 0.0f;
  for (uint split = first_live; split < written; ++split)
    numerator += weights[split] *
        float(partials[((head_slot + split) * M + fused_row) * D + thread_index]);
  return bfloat(denominator > 0.0f ? numerator / denominator : 0.0f);
}

template <uint QueryHeadsPerKVHead, uint RowsPerTile,
          uint HeadDim = RICHENGINE_KV_HEAD_DIMENSION>
inline void richengine_attention_reduce_row(
    device const bfloat *partials, device const float *statistics,
    device bfloat *tile_output, uint committed_tokens, uint active_rows,
    uint splits, ulong head_slot, uint fused_row, uint thread_index,
    threadgroup float *weights, threadgroup float *group_values,
    uint visible_tokens = 0, RichDuoAttentionPolicy duo = {},
    uint kv_head = 0) {
  tile_output[fused_row * HeadDim + thread_index] =
      richengine_attention_reduce_value<QueryHeadsPerKVHead, RowsPerTile, HeadDim>(
          partials, statistics, committed_tokens, active_rows, splits,
          head_slot, fused_row, thread_index, weights, group_values,
          visible_tokens, duo, kv_head);
}
