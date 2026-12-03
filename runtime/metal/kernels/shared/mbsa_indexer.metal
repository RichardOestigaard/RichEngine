#include "metal/abi/Mbsa.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"

#include <metal_stdlib>

using namespace metal;

// The Maxwell MBSA indexer (metal/abi/Mbsa.h). Unlike the QSA block indexer
// there is no pooled-key pool or pending state: every token's index key
// lands in its page's index plane with its K/V row, normalized and rotated
// at store time, and a query row's route reduces each 128-token block at
// score time. mbsa_index_project fuses the project's two halves — the four
// group queries (a head each, RMS-normed and rotated as the main branch's
// are, written bf16 to the queries scratch) and the shared index key head
// (same treatment, written to the row's token slot of the index plane).
// mbsa_route turns the routes into the sparse attention's block lists: one
// threadgroup per (lane, group, tile) scores each tile row's remote-
// eligible blocks, keeps the top MBSA_REMOTE_BLOCKS, and emits the union of
// every row's prefix, remote and local blocks as ascending 4-token list
// entries (subblock << RICHENGINE_ATTENTION_BLOCK_ROW_BITS | one bit per tile
// row attending), the format the _k4q8d128 sparse splits and reduce read.

constant constexpr uint kDimension = MBSA_INDEX_DIMENSION;
constant constexpr uint kHeads = MBSA_INDEX_HEADS;
constant constexpr uint kPairs = MBSA_ROPE_PAIRS; // rotated pairs (i, i + kPairs)
constant constexpr uint kPageTokens = RICHENGINE_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kRouteBlock = MBSA_ROUTE_BLOCK;
constant constexpr uint kPrefix = MBSA_PREFIX_BLOCKS;
constant constexpr uint kLocal = MBSA_LOCAL_BLOCKS;
constant constexpr uint kRemote = MBSA_REMOTE_BLOCKS;
constant constexpr uint kRows = MBSA_ROUTE_ROWS;
constant constexpr uint kThreads = MBSA_ROUTE_THREADS;
constant constexpr uint kSub = MBSA_ROUTE_SUBBLOCKS;
constant constexpr uint kMaxBlocks = MBSA_ROUTE_MAX_BLOCKS;
constant constexpr uint kRowBits = RICHENGINE_ATTENTION_BLOCK_ROW_BITS;
constant constexpr uint kBlockTokens = RICHENGINE_ATTENTION_BLOCK_TOKENS;
// index_softmax_scale of the modeling code.
constant constexpr float kScoreScale = 0.08838834764831845f; // 128^-0.5

// Lane `lane` of a dispatch, none past its lanes.
inline bool mbsa_lane(uint lane, uint lanes) {
  return lane < min(lanes, RICHENGINE_MAXIMUM_BATCH_WIDTH);
}

// The index keys of a page's tokens, through its index-table entry: the
// extent's index plane plus the layer's index region, then the page's own
// kPageTokens rows of kDimension (the entry's low bits hold the page's index
// in its extent, as every KV entry).
inline device bfloat *mbsa_index_keys(RichKvPage entry, uint index_offset) {
  const uint index = richengine_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(richengine_kv_extent(entry, index) + index_offset) +
         ulong(index) * kPageTokens * kDimension;
}

// The inverse RMS of the threadgroup's kDimension values, one per thread.
inline float mbsa_rms_scale(float value, threadgroup float *scratch, uint lane, uint sg) {
  const float sum = simd_sum(value * value);
  if (lane == 0) scratch[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float total = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) total += scratch[g];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  return rsqrt(total / kDimension + kRmsEpsilon);
}

// Rotates the whole 128-wide head as the attention does: pairs (i, i +
// kPairs) by the table's frequency i, i < kPairs = kDimension / 2. `rotated`
// stages the normed row for the cross-half read.
inline float mbsa_rotate(float value, threadgroup float *rotated, device const float *cosine,
                         device const float *sine, uint tid) {
  rotated[tid] = value;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  float result = value;
  if (tid < kPairs) result = value * cosine[tid] - rotated[tid + kPairs] * sine[tid];
  else result = value * cosine[tid - kPairs] + rotated[tid - kPairs] * sine[tid - kPairs];
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  return result;
}

// Threadgroup (row, head, lane) of kDimension threads: heads 0..kHeads-1
// write the row's normalized, rotated group queries bf16; head kHeads writes
// the row's shared index key, normalized and rotated the same way, to the
// token's slot of the index plane. The threadgroup first dots the row's
// fp32 normed input against its head's weight rows — the projections the
// split path ran as two gguf_float dispatches into fp32 scratch — then
// applies the norm, rotation and store. The query heads' weight rows are
// query_weights[head * kDimension + output], the key head's
// key_weights[output]; the projected rows follow the lanes' (lane * rows +
// row), as do the RoPE tables'.
kernel void mbsa_index_project(device const bfloat *input [[buffer(0)]],
                               device const float *query_weights [[buffer(1)]],
                               device const float *key_weights [[buffer(2)]],
                               device const float *query_norm [[buffer(3)]],
                               device const float *key_norm [[buffer(4)]],
                               device const float *rope_cos [[buffer(5)]],
                               device const float *rope_sin [[buffer(6)]],
                               device bfloat *queries [[buffer(7)]],
                               RICHENGINE_LANE_BUFFER_ARGS(device const RichKvPage *, index_table, 8),
                               constant MbsaIndexParams &p [[buffer(8 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float rotated[kDimension];
  threadgroup float x[MBSA_INDEX_INPUT_WIDTH];
  const uint head = group.y, batch = group.z;
  if (group.x >= p.rows || !mbsa_lane(batch, p.lanes)) return;
  const ulong row = ulong(batch) * p.rows + group.x;
  const ulong table = row * kPairs;
  for (uint i = tid; i < p.input_width; i += kDimension)
    x[i] = float(input[row * p.input_width + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  // The projection: thread `tid` dots its output row of the head's weight
  // plane against the staged input — the same weight bytes the split
  // path's gguf_float read, one threadgroup-resident input row for all of
  // them.
  const uint weight_row = head == kHeads ? tid : head * kDimension + tid;
  device const float *weights =
      head == kHeads ? key_weights : query_weights;
  const float4 *x4 = reinterpret_cast<threadgroup const float4 *>(x);
  const float4 *w4 =
      reinterpret_cast<device const float4 *>(weights + ulong(weight_row) * p.input_width);
  float value = 0.0f;
  for (uint k = 0; k < p.input_width / 4; ++k) {
    const float4 xv = x4[k], wv = w4[k];
    value += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
  }
  if (head == kHeads) {
    const float scale = mbsa_rms_scale(value, scratch, lane, sg);
    const float result =
        mbsa_rotate(value * scale * key_norm[tid], rotated, rope_cos + table, rope_sin + table, tid);
    const uint position = p.first_position[batch] + group.x;
    device const RichKvPage *index_table =
        RICHENGINE_LANE_SELECT(batch, index_table);
    device bfloat *slot = mbsa_index_keys(index_table[position / kPageTokens], p.index_offset) +
                          (position % kPageTokens) * kDimension;
    slot[tid] = bfloat(result);
    return;
  }
  const float scale = mbsa_rms_scale(value, scratch, lane, sg);
  const float result =
      mbsa_rotate(value * scale * query_norm[tid], rotated, rope_cos + table, rope_sin + table, tid);
  queries[(row * kHeads + head) * kDimension + tid] = bfloat(result);
}

// A block b of the route of the row at block index `bp` is in the prefix
// ([0, kPrefix) reaching the row's own block), the local band
// ([max(bp - kLocal + 1, kPrefix), bp]), or the remote band the threadgroup
// selected into remote[r]: the three disjoint bands the modeling code
// unions.
inline bool mbsa_route_has(uint b, uint bp, threadgroup const uint *remote_row) {
  if (b <= bp) {
    if (b < kPrefix || b + kLocal > bp) return true;
    for (uint j = 0; j < kRemote; ++j)
      if (remote_row[j] == b) return true;
  }
  return false;
}

// The selection's sortable score bits: sign-flipped into unsigned order, so
// a greater key is a greater score for every fp32 bit pattern.
inline uint mbsa_sortable_score(float score) {
  const uint u = as_type<uint>(score);
  return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

// Ranked remote-candidate order: score first, ties toward the earlier block.
inline bool mbsa_candidate_before(uint a_score, uint a_block, uint b_score,
                                  uint b_block) {
  return a_score > b_score || (a_score == b_score && a_block < b_block);
}

// Threadgroup (tile, group, lane): the group's route of each of the tile's
// up-to-kRows rows, unioned into the (lane, group, tile) block list the
// _k4q8d128 splits read. A row at position p = first + r routes to the
// prefix and local blocks (arithmetic, no scoring) plus the top-kRemote of
// the eligible band [kPrefix, bp - kLocal], whose score is the largest
// q_g . k_t * kScoreScale of its kRouteBlock index keys — every eligible
// token precedes p, so the scan needs no causal mask (the sparse tile's
// causal mask covers the row's own open block's tail). Selection keeps the
// sixteen best sortable (score, block) keys, ties toward the earlier block;
// a band of at most kRemote blocks is taken whole. The emit keeps each
// block's subblocks in ascending order and none
// past the tile's history, which the splits would discard anyway.
kernel void mbsa_route(device const bfloat *queries [[buffer(0)]],
                       RICHENGINE_LANE_BUFFER_ARGS(device const RichKvPage *, index_table, 1),
                       device uint *lists [[buffer(1 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                       device uint *counts [[buffer(2 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                       constant MbsaRouteParams &p [[buffer(3 + RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
                       uint3 group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup float q[kRows * kDimension];
  threadgroup float block_best[2][kRows][8];
  threadgroup uchar emit[kMaxBlocks];
  threadgroup uint remote[kRows][kRemote];
  threadgroup uint top_score[kRows][kRemote];
  threadgroup uint top_block[kRows][kRemote];
  threadgroup uint simd_counts[kThreads / 32];
  const uint tile = group.x, head = group.y, batch = group.z;
  if (!mbsa_lane(batch, p.lanes)) return;
  const uint list_index = (p.list + batch * p.row_tiles + tile) * kHeads + head;
  const uint first_row = tile * kRows;
  const uint active = p.active_rows[batch];
  if (first_row >= active) {
    // A tile past the lane's live rows lists nothing — the splits skip it,
    // but the reduce still reads its count.
    if (tid == 0) counts[list_index] = 0;
    return;
  }
  const uint rows = min(kRows, active - first_row);
  const uint first = p.first_position[batch] + first_row;
  device const RichKvPage *index_table =
      RICHENGINE_LANE_SELECT(batch, index_table);
  // Stage the group's queries for the tile's rows (rows are kHeads heads
  // apart in the queries scratch).
  device const bfloat *qrow =
      queries + ((ulong(batch) * p.rows + first_row) * kHeads + head) * kDimension;
  // q is transposed to [dimension][row]: a thread scoring four rows of one
  // token loads their same-dimension queries as one float4 below.
  for (uint i = tid; i < kRows * kDimension; i += kThreads) {
    const uint r = i / kDimension, d = i % kDimension;
    q[d * kRows + r] =
        r < rows ? float(qrow[r * kHeads * kDimension + d]) : 0.0f;
  }
  for (uint j = tid; j < kRows * kRemote; j += kThreads) remote[j / kRemote][j % kRemote] = ~0u;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  // Remote scoring walks the tile rows' union band once, outer by 128-token
  // block. Each thread owns one token and four rows, so every key value is
  // loaded and converted once for four row dots; adjacent rows' overlapping
  // bands therefore reuse the key in registers rather than re-streaming it per
  // row. The row quartet's transposed queries are one float4 at each
  // dimension. Every row's accumulator still performs the baseline serial
  // fp32 additions in dimension order. The rows' bands differ by at most one
  // block within a tile, so the union is [kPrefix, last row's hi]; each row's
  // selector below takes exactly its own [kPrefix, hi] intersection.
  //
  // The baseline selected by repeated extraction while mutating a whole-band
  // score array. That order cannot survive this loop interchange literally.
  // It is instead replaced by the equivalent deterministic top-k stream: the
  // ranked order (sortable score bits descending, block ascending on ties) is
  // a total order over distinct blocks, so repeated extraction and insertion
  // into a sorted running top-k produce exactly the same selected set (and,
  // for a band longer than kRemote, the same ranked extraction order). No
  // score array is mutated and no row's scoring depends on another row's.
  uint kept = 0;
  const uint last_bp = (first + rows - 1) / kRouteBlock;
  if (last_bp >= kPrefix + kLocal) {
    const uint union_hi = last_bp - kLocal; // inclusive
    for (uint b = kPrefix; b <= union_hi; ++b) {
      const uint parity = b & 1;
      // Adjacent sixteen lanes cover sixteen tokens for rows 0..3; the
      // other sixteen cover the same tokens for rows 4..7. The duplicate key
      // lanes sit in the same warp instruction and coalesce, while xor
      // reductions of width at most eight never cross the row-half boundary.
      const uint token = (tid / 32) * 16 + (tid & 15);
      const uint rowbase = (tid & 16) ? kRows / 2 : 0;
      const uint t = b * kRouteBlock + token;
      device const bfloat *k =
          mbsa_index_keys(index_table[t / kPageTokens], p.index_offset) +
          (t % kPageTokens) * kDimension;
      float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
      for (uint d = 0; d < kDimension; ++d) {
        const float key = float(k[d]);
        const float4 qr = reinterpret_cast<threadgroup const float4 *>(
            q + d * kRows + rowbase)[0];
        dot0 += qr.x * key;
        dot1 += qr.y * key;
        dot2 += qr.z * key;
        dot3 += qr.w * key;
      }
      // Each row's 128 token dots sit in eight sixteen-lane halves. Their
      // maxima are comparison-only reductions of the same exact dot values;
      // the row selector combines the eight partials in a fixed order below.
      const uint slot = tid / 32;
      float best0 = dot0, best1 = dot1, best2 = dot2, best3 = dot3;
      for (uint width = 1; width < 16; width <<= 1) {
        best0 = max(best0, simd_shuffle_xor(best0, width));
        best1 = max(best1, simd_shuffle_xor(best1, width));
        best2 = max(best2, simd_shuffle_xor(best2, width));
        best3 = max(best3, simd_shuffle_xor(best3, width));
      }
      if ((lane & 15) == 0) {
        block_best[parity][rowbase + 0][slot] = best0;
        block_best[parity][rowbase + 1][slot] = best1;
        block_best[parity][rowbase + 2][slot] = best2;
        block_best[parity][rowbase + 3][slot] = best3;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
      // One fixed thread per row inserts this block into that row's running
      // top-k. The next block writes the other block_best parity, and the
      // next compute-completion barrier cannot be reached until this thread
      // has finished here, so one barrier per block is sufficient.
      if (tid < rows) {
        const uint r = tid;
        const uint bp = (first + r) / kRouteBlock;
        if (bp >= kPrefix + kLocal && b <= bp - kLocal) {
          float best = -INFINITY;
          for (uint token_part = 0; token_part < 8; ++token_part)
            best = max(best, block_best[parity][r][token_part]);
          const uint score = mbsa_sortable_score(best * kScoreScale);
          if (kept < kRemote) {
            uint at = kept++;
            while (at > 0 &&
                   mbsa_candidate_before(score, b, top_score[r][at - 1],
                                         top_block[r][at - 1])) {
              top_score[r][at] = top_score[r][at - 1];
              top_block[r][at] = top_block[r][at - 1];
              --at;
            }
            top_score[r][at] = score;
            top_block[r][at] = b;
          } else if (mbsa_candidate_before(score, b, top_score[r][kRemote - 1],
                                           top_block[r][kRemote - 1])) {
            uint at = kRemote - 1;
            while (at > 0 &&
                   mbsa_candidate_before(score, b, top_score[r][at - 1],
                                         top_block[r][at - 1])) {
              top_score[r][at] = top_score[r][at - 1];
              top_block[r][at] = top_block[r][at - 1];
              --at;
            }
            top_score[r][at] = score;
            top_block[r][at] = b;
          }
        }
      }
    }
  }
  if (tid < rows) {
    for (uint j = 0; j < kept; ++j) remote[tid][j] = top_block[tid][j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  // The union over the tile's rows: emit[b] is the row bits of 128-block b.
  // Only blocks of the row's route up to its own count; candidates stop at
  // the last row's block.
  const uint last = first + rows - 1;
  const uint candidates = last / kRouteBlock + 1;
  for (uint b = tid; b < candidates; b += kThreads) {
    uint bits = 0;
    for (uint r = 0; r < rows; ++r) {
      const uint bp = (first + r) / kRouteBlock;
      bits |= mbsa_route_has(b, bp, remote[r]) ? 1u << r : 0u;
    }
    emit[b] = uchar(bits);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  // The block-list history the splits compute for this tile: entries past
  // it would be discarded, so they are never emitted.
  const uint history = (first + rows + kBlockTokens - 1) / kBlockTokens;
  const auto subblocks = [&](uint b) -> uint {
    if (!emit[b] || b * kSub >= history) return 0u;
    return min(kSub, history - b * kSub);
  };
  // Contiguous runs per thread, a group-wide exclusive scan for the write
  // offsets, then each run's entries in ascending order (the
  // attention_block_lists pattern).
  const uint per = (candidates + kThreads - 1) / kThreads;
  const uint b0 = min(tid * per, candidates), b1 = min(b0 + per, candidates);
  uint mine = 0;
  for (uint b = b0; b < b1; ++b) mine += subblocks(b);
  const uint inclusive = simd_prefix_inclusive_sum(mine);
  if (lane == 31) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);
  uint before = inclusive - mine;
  for (uint g = 0; g < sg; ++g) before += simd_counts[g];
  device uint *list = lists + ulong(list_index) * p.list_stride;
  for (uint b = b0; b < b1; ++b) {
    const uint subs = subblocks(b);
    for (uint s = 0; s < subs; ++s) {
      if (before < p.list_stride)
        list[before] = (b * kSub + s) << kRowBits | uint(emit[b]);
      ++before;
    }
  }
  if (tid == kThreads - 1) counts[list_index] = min(before, p.list_stride);
}
