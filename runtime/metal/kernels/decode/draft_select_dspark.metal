#include "metal/abi/KernelABI.h"

inline bool top_beats(float value, uint token, float other, uint other_token) {
  return value > other || (value == other && token < other_token);
}

// Register-resident sorted top-16 insert for an entry the caller has already
// checked against the last slot; the unrolled shift keeps every index static.
inline void top16_insert(thread float (&values)[16], thread uint (&ids)[16],
                         float value, uint token) {
#pragma clang loop unroll(full)
  for (uint slot = 15; slot > 0; --slot) {
    bool here = top_beats(value, token, values[slot], ids[slot]);
    bool above = top_beats(value, token, values[slot - 1], ids[slot - 1]);
    values[slot] = here ? (above ? values[slot - 1] : value) : values[slot];
    ids[slot] = here ? (above ? ids[slot - 1] : token) : ids[slot];
  }
  bool top = top_beats(value, token, values[0], ids[0]);
  values[0] = top ? value : values[0];
  ids[0] = top ? token : ids[0];
}

// Pops the head of a register-resident sorted list of Count entries.
template <uint Count>
inline void top_pop(thread float (&values)[Count], thread uint (&ids)[Count]) {
#pragma clang loop unroll(full)
  for (uint slot = 0; slot + 1 < Count; ++slot) {
    values[slot] = values[slot + 1];
    ids[slot] = ids[slot + 1];
  }
  values[Count - 1] = -INFINITY;
  ids[Count - 1] = 0xffffffffu;
}

// The simdgroup's best list head: (value desc, id asc), so ties and the
// empty sentinel (-inf, ~0u) resolve the same way everywhere.
inline void simd_best_head(float value, uint token, thread float &best,
                           thread uint &best_token) {
  best = simd_max(value);
  best_token = simd_min(value == best ? token : 0xffffffffu);
}

// One shard of one proposal row. Threads stream their share of the shard in
// 16-byte vectors, keep the chunk in registers, and first find the 16th
// largest of the per-thread maxima: at least sixteen tokens are that large,
// so nothing below it can be in the row's top-16 and the exact sorted insert
// only runs for the few survivors. The group then pops its best sixteen in
// rank order. The (value desc, id asc) order is total, so the partial is the
// same set in the same order whatever the thread partition.
// The sharded top-16 of one (lane, position)'s logits row. row_offset is the
// logits row of proposal position zero: 1 for DFlash drafts (the anchor row
// reproduces the anchor), 0 for DSpark drafts, whose anchor row already
// predicts the next token.
inline void draft_top16_sharded_phase(
    device const float *logits, device uint *partial_ids,
    device float *partial_values, uint vocabulary, uint stride,
    uint row_offset,
    threadgroup float *maxima, threadgroup float *thresholds,
    threadgroup float *round_values, threadgroup uint *round_ids, uint group,
    uint thread_index, uint lane, uint simd_group, uint rows) {
  const uint Rows = rows;
  constexpr uint Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr uint K = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint VectorTokens = 4, ChunkVectors = 16;
  uint batch = group / (Positions * Shards);
  uint local = group % (Positions * Shards);
  uint position = local / Shards;
  uint shard = local % Shards;
  // The row stride is the head's padded vocabulary; vocabulary bounds the
  // tokens — a pad row's logit is never selected.
  ulong row_start = (ulong(batch) * Rows + position + row_offset) * stride;
  uint shard_tokens = (vocabulary + Shards - 1) / Shards;
  uint begin = min(shard * shard_tokens, vocabulary);
  uint end = min(begin + shard_tokens, vocabulary);
  // Vector loads require 16-byte alignment. Handle the shard's unaligned head
  // and tail with scalar inserts; the logits binding must also be aligned.
  uint head = uint((VectorTokens - (row_start + begin) % VectorTokens) %
                   VectorTokens);
  head = min(head, end - begin);
  uint vectors = (end - begin - head) / VectorTokens;
  uint vector_begin = begin + head;
  uint tail_begin = vector_begin + vectors * VectorTokens;
  device const float *row = logits + row_start;
  device const float4 *vector_row =
      reinterpret_cast<device const float4 *>(row + vector_begin);

  float values[K];
  uint ids[K];
  for (uint i = 0; i < K; ++i) {
    values[i] = -INFINITY;
    ids[i] = 0xffffffffu;
  }
  if (thread_index < head) {
    uint token = begin + thread_index;
    float value = row[token];
    if (top_beats(value, token, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token);
  }
  if (thread_index < end - tail_begin) {
    uint token = tail_begin + thread_index;
    float value = row[token];
    if (top_beats(value, token, values[K - 1], ids[K - 1]))
      top16_insert(values, ids, value, token);
  }

  for (uint chunk = 0; chunk < vectors; chunk += 256 * ChunkVectors) {
    float4 loaded[ChunkVectors];
    float best = -INFINITY;
    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      loaded[i] = index < vectors ? vector_row[index] : float4(0.0f);
      if (index < vectors) {
        for (uint j = 0; j < VectorTokens; ++j)
          if (loaded[i][j] > best)
            best = loaded[i][j];
      }
    }
    // The 16th largest thread maximum: the minimum over the maxima that
    // fewer than sixteen others exceed.
    maxima[thread_index] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = 0;
    for (uint other = 0; other < 256; ++other)
      above += maxima[other] > best ? 1u : 0u;
    float candidate = simd_min(above < K ? best : INFINITY);
    if (lane == 0)
      thresholds[simd_group] = candidate;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float threshold = thresholds[0];
    for (uint other = 1; other < 8; ++other)
      threshold = min(threshold, thresholds[other]);

    for (uint i = 0; i < ChunkVectors; ++i) {
      uint index = chunk + thread_index + i * 256;
      if (index >= vectors)
        continue;
      uint token = vector_begin + index * VectorTokens;
      for (uint j = 0; j < VectorTokens; ++j) {
        float value = loaded[i][j];
        if (value >= threshold &&
            top_beats(value, token + j, values[K - 1], ids[K - 1]))
          top16_insert(values, ids, value, token + j);
      }
    }
  }

  // Sixteen rounds pop the group-wide best head; the simdgroup bests
  // alternate between two slots so one barrier per round suffices.
  for (uint rank = 0; rank < K; ++rank) {
    float head_value = values[0];
    uint head_id = ids[0];
    float simd_value;
    uint simd_id;
    simd_best_head(head_value, head_id, simd_value, simd_id);
    uint slot = rank & 1;
    if (lane == 0) {
      round_values[slot * 8 + simd_group] = simd_value;
      round_ids[slot * 8 + simd_group] = simd_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = round_values[slot * 8];
    uint best_id = round_ids[slot * 8];
    for (uint other = 1; other < 8; ++other) {
      float value = round_values[slot * 8 + other];
      uint token = round_ids[slot * 8 + other];
      if (top_beats(value, token, best, best_id)) {
        best = value;
        best_id = token;
      }
    }
    if (thread_index == rank) {
      partial_ids[group * K + rank] = best_id;
      partial_values[group * K + rank] = best;
    }
    if (head_value == best && head_id == best_id)
      top_pop<K>(values, ids);
  }
}

// An anchor-first DSpark draft's anchor row already predicts the next token
// (row_offset 0); a bonus-anchor one's row 0 reproduces the anchor, like a
// DFlash draft's (row_offset 1). params.row_offset carries the dialect.
kernel void dspark_select_top16_sharded(
    device const float *logits [[buffer(0)]],
    device uint *partial_ids [[buffer(1)]],
    device float *partial_values [[buffer(2)]],
    constant DraftTop16Params &params [[buffer(3)]],
    constant uint &query_rows [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float maxima[256];
  threadgroup float thresholds[8];
  threadgroup float round_values[2][8];
  threadgroup uint round_ids[2][8];
  draft_top16_sharded_phase(logits, partial_ids, partial_values,
                            params.vocabulary, params.logits_stride,
                            params.row_offset,
                            maxima, thresholds, &round_values[0][0],
                            &round_ids[0][0], group, thread_index, lane,
                            simd_group, query_rows);
}

// The Markov edges under the walk's chosen predecessor for one lane's
// Pool/32 pool slots, accumulated over the dims in order so each edge
// rounds exactly as the retired edge-table pass's per-edge dot did. That
// pass scored every predecessor/candidate pair of the pool in advance;
// the walk only ever reads the row of the predecessor it picked, so the
// fused selectors score their own slots inline instead — a Pool-times
// smaller dot count and no table round-trip through scratch.
inline void dspark_markov_edges(
    device const uint *partial_ids, device const bfloat *markov_w1,
    device const bfloat *markov_w2, device const uint *draft_input,
    constant SelectorBatchParams &params, uint row, uint batch,
    uint position, uint predecessor_index, uint lane,
    thread float (&edges)[RICHENGINE_DSPARK_POOL / 32]) {
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Owned = Pool / 32;
  const uint previous =
      position ? partial_ids[(row - 1) * Pool + predecessor_index]
               : draft_input[batch * params.query_rows];
  // Ids come from the shard top-k and are always in range; the clamp
  // only keeps a corrupted id inside the Markov tables.
  device const bfloat *feature =
      markov_w1 + ulong(min(previous, params.vocabulary - 1u)) * params.rank;
  device const bfloat *bias_rows[Owned];
  for (uint k = 0; k < Owned; ++k) {
    const uint candidate =
        min(partial_ids[row * Pool + lane + 32 * k],
            params.vocabulary - 1u);
    bias_rows[k] = markov_w2 + ulong(candidate) * params.rank;
    edges[k] = 0.0f;
  }
  const uint Rank = params.rank;
  if ((Rank & 3u) == 0) {
    // Rank % 4 == 0 keeps every row 8-byte aligned for the vector loads.
    for (uint d4 = 0; d4 < Rank / 4; ++d4) {
      const bfloat4 f =
          reinterpret_cast<device const bfloat4 *>(feature)[d4];
      for (uint k = 0; k < Owned; ++k) {
        const bfloat4 b =
            reinterpret_cast<device const bfloat4 *>(bias_rows[k])[d4];
        edges[k] += float(b.x) * float(f.x);
        edges[k] += float(b.y) * float(f.y);
        edges[k] += float(b.z) * float(f.z);
        edges[k] += float(b.w) * float(f.w);
      }
    }
  } else {
    for (uint dim = 0; dim < Rank; ++dim) {
      const float f = float(feature[dim]);
      for (uint k = 0; k < Owned; ++k)
        edges[k] += float(bias_rows[k][dim]) * f;
    }
  }
}

// Helper-simdgroup prefetch for the fused Markov walks. The candidate rows a
// position scores depend only on that position's shard ids, fixed before the
// first pick, so the walk's serial predecessor chain does not gate them. In
// the one-simdgroup dispatch the same loads issue one position at a time deep
// inside the dependent pick chain — the kernel's dozen-plus positions cost a
// DRAM round trip each. When the dispatch runs wide, the simdgroups past the
// walking one sweep every position's candidate rows in parallel instead,
// turning the serialized latency chain into parallel streams. The touches
// write nothing and the walking simdgroup's own loads, order and arithmetic
// are unchanged bit for bit; volatile keeps the touch loads live.
inline void dspark_markov_prefetch(
    device const uint *partial_ids, device const bfloat *markov_w2,
    constant SelectorBatchParams &params, uint batch, uint lane,
    uint simd_group) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Helpers = 7 * 32;
  const uint tid = (simd_group - 1) * 32 + lane;
  const uint rank = params.rank;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    for (uint slot = tid; slot < Pool; slot += Helpers) {
      const uint candidate =
          min(partial_ids[row * Pool + slot], params.vocabulary - 1u);
      // One touch per 128-byte line of the candidate's row: bf16 elements,
      // sixty-four to a line.
      device volatile const bfloat *bias =
          markov_w2 + ulong(candidate) * rank;
      for (uint d = 0; d < rank; d += 64)
        static_cast<void>(bias[d]);
    }
  }
}

// One simdgroup per lane walks a DSpark draft's proposal positions in order:
// each position's score is its pool slot's shard score plus the edge the
// parallel edge-table pass scored for the previously chosen slot — the
// anchor's row for position zero — then the greedy or drawn pick feeds the
// next position, exactly as the serial Markov walk did. Each lane owns
// four of the pool's 128 slots. The Markov draft's own path fuses the edge
// score instead (draft_select_dspark_markov); this table walk remains for
// the DFlash pool selectors, whose edges are hidden-conditioned.
kernel void draft_select_dspark(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const float *uniforms [[buffer(2)]],
    device float *probabilities [[buffer(3)]],
    device uint *tokens [[buffer(4)]], device float *confidence [[buffer(5)]],
    constant SelectorBatchParams &params [[buffer(6)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr ulong Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr ulong Candidates = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Pool = Shards * Candidates;
  constexpr uint Owned = Pool / 32;
  device const float *tables =
      partial_values + ulong(params.lanes) * Positions * Pool +
      ulong(batch) * Positions * Pool * Pool;
  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const float temperature = sampling ? params.temperature[batch] : 1.0f;
  uint predecessor_index = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    device const float *edge =
        tables + (ulong(position) * Pool + predecessor_index) * Pool;
    float biased[Owned];
    float local_best = -INFINITY;
    uint local_slot = 0;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      biased[k] = partial_values[row * Pool + slot] + edge[slot];
      if (biased[k] > local_best) {
        local_best = biased[k];
        local_slot = slot;
      }
    }

    // Sampled softmax over the pool; the CDF order is lane-major, which is a
    // valid draw order for the same distribution.
    float weights[Owned];
    float weight_sum = 0.0f;
    const float maximum = simd_max(local_best / temperature);
    for (uint k = 0; k < Owned; ++k)
      weight_sum += weights[k] =
          fast::exp((biased[k] / temperature) - maximum);
    const float lane_prefix =
        simd_prefix_inclusive_sum(weight_sum) - weight_sum;
    const float total = simd_sum(weight_sum);
    float run = lane_prefix;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      probabilities[row * Pool + slot] = weights[k] / total;
    }

    // The largest of the position's candidate probabilities at temperature
    // 1, before the lane chooses among them (VerifyRowsParams): the top
    // biased score's share of its softmax. A greedy row's temperature is 1,
    // where biased/1 == biased and total is already the t1 mass.
    float confidence_mass = total;
    if (sampling) {
      const float top_score = simd_max(local_best);
      float t1 = 0.0f;
      for (uint k = 0; k < Owned; ++k)
        t1 += fast::exp(biased[k] - top_score);
      confidence_mass = simd_sum(t1);
    }
    if (lane == 0)
      confidence[batch * Positions + position] =
          1.0f / confidence_mass;

    uint selected;
    if (sampling) {
      const float uniform =
          uniforms[batch * RICHENGINE_SAMPLING_UNIFORMS +
                   RICHENGINE_UNIFORM_PROPOSALS + position] * total;
      // The crossing must be found by draw position (lane * Owned + k), not
      // slot: simd_min over slots would steal the draw for any later lane's
      // first slot, which is always below 32.
      uint pick = 0xffffffffu;
      for (uint k = 0; k < Owned; ++k) {
        run += weights[k];
        if (pick == 0xffffffffu && run > uniform)
          pick = lane * Owned + k;
      }
      selected = simd_min(pick);
      selected = selected == 0xffffffffu
                     ? Pool - 1
                     : selected / Owned + 32 * (selected % Owned);
    } else {
      const float top = simd_max(local_best);
      selected = simd_min(local_best == top ? local_slot : 0xffffffffu);
      if (selected == 0xffffffffu)
        selected = 0;
    }
    if (lane == 0)
      tokens[row] = partial_ids[row * Pool + selected];
    predecessor_index = selected;
  }
}

// draft_select_dspark with the Markov edge fused into the walk: each lane
// scores its own pool slots against the chosen predecessor instead of
// reading a precomputed table, so one dispatch replaces the edge pass and
// its Pool-squared scratch traffic. Same order, same picks, same outputs.
kernel void draft_select_dspark_markov(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const float *uniforms [[buffer(2)]],
    device float *probabilities [[buffer(3)]],
    device uint *tokens [[buffer(4)]], device float *confidence [[buffer(5)]],
    device const bfloat *markov_w1 [[buffer(6)]],
    device const bfloat *markov_w2 [[buffer(7)]],
    device const uint *draft_input [[buffer(8)]],
    constant SelectorBatchParams &params [[buffer(9)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Owned = Pool / 32;
  if (simd_group) {
    dspark_markov_prefetch(partial_ids, markov_w2, params, batch, lane,
                           simd_group);
    return;
  }
  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const float temperature = sampling ? params.temperature[batch] : 1.0f;
  uint predecessor_index = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    float edges[Owned];
    dspark_markov_edges(partial_ids, markov_w1, markov_w2, draft_input,
                        params, row, batch, position, predecessor_index,
                        lane, edges);
    float biased[Owned];
    float local_best = -INFINITY;
    uint local_slot = 0;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      biased[k] = partial_values[row * Pool + slot] + edges[k];
      if (biased[k] > local_best) {
        local_best = biased[k];
        local_slot = slot;
      }
    }

    // Sampled softmax over the pool; the CDF order is lane-major, which is a
    // valid draw order for the same distribution.
    float weights[Owned];
    float weight_sum = 0.0f;
    const float maximum = simd_max(local_best / temperature);
    for (uint k = 0; k < Owned; ++k)
      weight_sum += weights[k] =
          fast::exp((biased[k] / temperature) - maximum);
    const float lane_prefix =
        simd_prefix_inclusive_sum(weight_sum) - weight_sum;
    const float total = simd_sum(weight_sum);
    float run = lane_prefix;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      probabilities[row * Pool + slot] = weights[k] / total;
    }

    // The largest of the position's candidate probabilities at temperature
    // 1, before the lane chooses among them (VerifyRowsParams): the top
    // biased score's share of its softmax. A greedy row's temperature is 1,
    // where biased/1 == biased and total is already the t1 mass.
    float confidence_mass = total;
    if (sampling) {
      const float top_score = simd_max(local_best);
      float t1 = 0.0f;
      for (uint k = 0; k < Owned; ++k)
        t1 += fast::exp(biased[k] - top_score);
      confidence_mass = simd_sum(t1);
    }
    if (lane == 0)
      confidence[batch * Positions + position] =
          1.0f / confidence_mass;

    uint selected;
    if (sampling) {
      const float uniform =
          uniforms[batch * RICHENGINE_SAMPLING_UNIFORMS +
                   RICHENGINE_UNIFORM_PROPOSALS + position] * total;
      // The crossing must be found by draw position (lane * Owned + k), not
      // slot: simd_min over slots would steal the draw for any later lane's
      // first slot, which is always below 32.
      uint pick = 0xffffffffu;
      for (uint k = 0; k < Owned; ++k) {
        run += weights[k];
        if (pick == 0xffffffffu && run > uniform)
          pick = lane * Owned + k;
      }
      selected = simd_min(pick);
      selected = selected == 0xffffffffu
                     ? Pool - 1
                     : selected / Owned + 32 * (selected % Owned);
    } else {
      const float top = simd_max(local_best);
      selected = simd_min(local_best == top ? local_slot : 0xffffffffu);
      if (selected == 0xffffffffu)
        selected = 0;
    }
    if (lane == 0)
      tokens[row] = partial_ids[row * Pool + selected];
    predecessor_index = selected;
  }
}

// The DSpark confidence head (draft_conf_score, dispatched only under
// RICHENGINE_DRAFT_CONF_MIN): one simdgroup per (lane, position) scores
// the position's emitted proposal the way the checkpoint's head does —
// sigmoid of bias + weight . [final hidden | W1[predecessor]], the
// predecessor the anchor at position zero — overwriting the selector's
// top-candidate mass in the confidence block the verify-rows kernel
// reads (VerifyRowsParams::conf_min).
kernel void draft_conf_score(
    device const bfloat *hidden [[buffer(0)]],
    device const uint *proposals [[buffer(1)]],
    device const uint *draft_input [[buffer(2)]],
    device const bfloat *markov_w1 [[buffer(3)]],
    device const bfloat *weight [[buffer(4)]],
    device const bfloat *bias [[buffer(5)]],
    device float *confidence [[buffer(6)]],
    constant DraftConfScoreParams &params [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]) {
  constexpr uint Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  const uint batch = group / Positions, position = group % Positions;
  if (batch >= params.lanes)
    return;
  const uint previous =
      position ? proposals[batch * Positions + position - 1]
               : draft_input[batch * params.query_rows];
  device const bfloat *h =
      hidden +
      (ulong(batch) * params.query_rows + position) * params.hidden_size;
  device const bfloat *m =
      markov_w1 + ulong(min(previous, params.vocabulary - 1)) * params.rank;
  float sum = 0.0f;
  for (uint i = simd_lane; i < params.hidden_size; i += 32)
    sum += float(h[i]) * float(weight[i]);
  for (uint i = simd_lane; i < params.rank; i += 32)
    sum += float(m[i]) * float(weight[params.hidden_size + i]);
  sum = simd_sum(sum);
  if (simd_lane == 0)
    confidence[batch * Positions + position] =
        1.0f / (1.0f + fast::exp(-(sum + float(*bias))));
}

// draft_select_dspark plus comb-tree emission: the same chain fills
// tree_tokens/nodes rows 1..7, and lanes in tree_mask additionally record
// each position's biased runner-up under the chain's chosen predecessor as
// a sibling leaf at the fixed row 8 + position (parent = the predecessor's
// chain row), matching draft_select_tree's table layout so the shared
// tree-verify path consumes either draft kind. The pool's runner-up needs a
// second simd pass per position; sampled lanes draw the chain identically
// and emit the degenerate linear table.
kernel void draft_select_dspark_tree(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const float *uniforms [[buffer(2)]],
    device float *probabilities [[buffer(3)]],
    device uint *tokens [[buffer(4)]], device uint *tree_tokens [[buffer(5)]],
    device uint *tree_nodes [[buffer(6)]],
    device uint *tree_counts [[buffer(7)]],
    device const uint *draft_input [[buffer(8)]],
    constant SelectorBatchParams &params [[buffer(9)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr ulong Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr ulong Candidates = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Pool = Shards * Candidates;
  constexpr uint Owned = Pool / 32;
  // The comb splits the node stride in halves: chain nodes lead it, one leaf
  // per leading position follows.
  constexpr uint ChainRows = RICHENGINE_TREE_VERIFY_NODES / 2;
  device const float *tables =
      partial_values + ulong(params.lanes) * Positions * Pool +
      ulong(batch) * Positions * Pool * Pool;
  tree_tokens += batch * RICHENGINE_TREE_VERIFY_NODES;
  tree_nodes += batch * RICHENGINE_TREE_VERIFY_NODES;
  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const bool tree = (params.tree_mask & (1u << batch)) != 0 && !sampling;
  const float temperature = sampling ? params.temperature[batch] : 1.0f;
  if (lane == 0) {
    tree_tokens[0] = draft_input[batch * params.query_rows];
    tree_nodes[0] = RICHENGINE_TREE_NODE_NONE |
                    (RICHENGINE_TREE_NODE_NONE << 16);
  }
  uint predecessor_index = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    device const float *edge =
        tables + (ulong(position) * Pool + predecessor_index) * Pool;
    float biased[Owned];
    float local_best = -INFINITY;
    uint local_slot = 0;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      biased[k] = partial_values[row * Pool + slot] + edge[slot];
      if (biased[k] > local_best) {
        local_best = biased[k];
        local_slot = slot;
      }
    }

    float weights[Owned];
    float weight_sum = 0.0f;
    const float maximum = simd_max(local_best / temperature);
    for (uint k = 0; k < Owned; ++k)
      weight_sum += weights[k] =
          fast::exp((biased[k] / temperature) - maximum);
    const float lane_prefix =
        simd_prefix_inclusive_sum(weight_sum) - weight_sum;
    const float total = simd_sum(weight_sum);
    float run = lane_prefix;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      probabilities[row * Pool + slot] = weights[k] / total;
    }

    uint selected;
    uint runner = Pool;
    if (sampling) {
      const float uniform =
          uniforms[batch * RICHENGINE_SAMPLING_UNIFORMS +
                   RICHENGINE_UNIFORM_PROPOSALS + position] * total;
      uint pick = 0xffffffffu;
      for (uint k = 0; k < Owned; ++k) {
        run += weights[k];
        if (pick == 0xffffffffu && run > uniform)
          pick = lane * Owned + k;
      }
      selected = simd_min(pick);
      selected = selected == 0xffffffffu
                     ? Pool - 1
                     : selected / Owned + 32 * (selected % Owned);
    } else {
      const float top = simd_max(local_best);
      selected = simd_min(local_best == top ? local_slot : 0xffffffffu);
      if (selected == 0xffffffffu)
        selected = 0;
      if (tree) {
        // The runner-up under the chain's predecessor becomes the leaf at
        // this position's fixed row; a dead or sentinel pool slot leaves a
        // NONE node the accept walk skips.
        float local_second = -INFINITY;
        uint second_slot = 0;
        for (uint k = 0; k < Owned; ++k) {
          const uint slot = lane + 32 * k;
          if (slot != selected && biased[k] > local_second) {
            local_second = biased[k];
            second_slot = slot;
          }
        }
        const float second = simd_max(local_second);
        runner = simd_min(local_second == second ? second_slot : Pool);
      }
    }
    if (lane == 0) {
      const uint chain_row = position + 1;
      const uint token = partial_ids[row * Pool + selected];
      if (!tree || chain_row < ChainRows) {
        tree_tokens[chain_row] = token;
        tree_nodes[chain_row] =
            (chain_row - 1) | (chain_row << 8) | (position << 16);
      }
      tokens[row] = token;
      const uint leaf_row = ChainRows + position;
      const uint leaf_token =
          runner < Pool ? partial_ids[row * Pool + runner] : 0xffffffffu;
      if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES &&
          leaf_token < params.vocabulary) {
        // The leaf's parent is the chain row that was this position's
        // predecessor (row 0 for position 0, row p for position p).
        tree_tokens[leaf_row] = leaf_token;
        tree_nodes[leaf_row] = position | (chain_row << 8) | (position << 16);
      } else if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES) {
        tree_tokens[leaf_row] = 0;
        tree_nodes[leaf_row] = RICHENGINE_TREE_NODE_NONE |
                               (RICHENGINE_TREE_NODE_NONE << 8) |
                               (RICHENGINE_TREE_NODE_NONE << 16);
      }
    }
    predecessor_index = selected;
  }
  if (lane == 0) {
    if (1 + Positions < RICHENGINE_TREE_VERIFY_NODES) {
      tree_tokens[RICHENGINE_TREE_VERIFY_NODES - 1] = 0;
      tree_nodes[RICHENGINE_TREE_VERIFY_NODES - 1] =
          RICHENGINE_TREE_NODE_NONE | (RICHENGINE_TREE_NODE_NONE << 8) |
          (RICHENGINE_TREE_NODE_NONE << 16);
    }
    tree_counts[batch] = min(ulong(1) + Positions,
                             ulong(RICHENGINE_TREE_VERIFY_NODES));
  }
}

// draft_select_dspark_tree with the Markov edge fused into the walk: same
// chain, same comb leaves, one dispatch instead of the edge-table pass —
// the tree variant for DSpark Markov drafts (the DFlash pool tree still
// rides the table kernel above).
kernel void draft_select_dspark_markov_tree(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const float *uniforms [[buffer(2)]],
    device float *probabilities [[buffer(3)]],
    device uint *tokens [[buffer(4)]], device uint *tree_tokens [[buffer(5)]],
    device uint *tree_nodes [[buffer(6)]],
    device uint *tree_counts [[buffer(7)]],
    device const uint *draft_input [[buffer(8)]],
    device const bfloat *markov_w1 [[buffer(9)]],
    device const bfloat *markov_w2 [[buffer(10)]],
    constant SelectorBatchParams &params [[buffer(11)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Owned = Pool / 32;
  if (simd_group) {
    dspark_markov_prefetch(partial_ids, markov_w2, params, batch, lane,
                           simd_group);
    return;
  }
  // The comb splits the node stride in halves: chain nodes lead it, one leaf
  // per leading position follows.
  constexpr uint ChainRows = RICHENGINE_TREE_VERIFY_NODES / 2;
  tree_tokens += batch * RICHENGINE_TREE_VERIFY_NODES;
  tree_nodes += batch * RICHENGINE_TREE_VERIFY_NODES;
  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const bool tree = (params.tree_mask & (1u << batch)) != 0 && !sampling;
  const float temperature = sampling ? params.temperature[batch] : 1.0f;
  if (lane == 0) {
    tree_tokens[0] = draft_input[batch * params.query_rows];
    tree_nodes[0] = RICHENGINE_TREE_NODE_NONE |
                    (RICHENGINE_TREE_NODE_NONE << 16);
  }
  uint predecessor_index = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    float edges[Owned];
    dspark_markov_edges(partial_ids, markov_w1, markov_w2, draft_input,
                        params, row, batch, position, predecessor_index,
                        lane, edges);
    float biased[Owned];
    float local_best = -INFINITY;
    uint local_slot = 0;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      biased[k] = partial_values[row * Pool + slot] + edges[k];
      if (biased[k] > local_best) {
        local_best = biased[k];
        local_slot = slot;
      }
    }

    float weights[Owned];
    float weight_sum = 0.0f;
    const float maximum = simd_max(local_best / temperature);
    for (uint k = 0; k < Owned; ++k)
      weight_sum += weights[k] =
          fast::exp((biased[k] / temperature) - maximum);
    const float lane_prefix =
        simd_prefix_inclusive_sum(weight_sum) - weight_sum;
    const float total = simd_sum(weight_sum);
    float run = lane_prefix;
    for (uint k = 0; k < Owned; ++k) {
      const uint slot = lane + 32 * k;
      probabilities[row * Pool + slot] = weights[k] / total;
    }

    uint selected;
    uint runner = Pool;
    if (sampling) {
      const float uniform =
          uniforms[batch * RICHENGINE_SAMPLING_UNIFORMS +
                   RICHENGINE_UNIFORM_PROPOSALS + position] * total;
      uint pick = 0xffffffffu;
      for (uint k = 0; k < Owned; ++k) {
        run += weights[k];
        if (pick == 0xffffffffu && run > uniform)
          pick = lane * Owned + k;
      }
      selected = simd_min(pick);
      selected = selected == 0xffffffffu
                     ? Pool - 1
                     : selected / Owned + 32 * (selected % Owned);
    } else {
      const float top = simd_max(local_best);
      selected = simd_min(local_best == top ? local_slot : 0xffffffffu);
      if (selected == 0xffffffffu)
        selected = 0;
      if (tree) {
        // The runner-up under the chain's predecessor becomes the leaf at
        // this position's fixed row; a dead or sentinel pool slot leaves a
        // NONE node the accept walk skips.
        float local_second = -INFINITY;
        uint second_slot = 0;
        for (uint k = 0; k < Owned; ++k) {
          const uint slot = lane + 32 * k;
          if (slot != selected && biased[k] > local_second) {
            local_second = biased[k];
            second_slot = slot;
          }
        }
        const float second = simd_max(local_second);
        runner = simd_min(local_second == second ? second_slot : Pool);
      }
    }
    if (lane == 0) {
      const uint chain_row = position + 1;
      const uint token = partial_ids[row * Pool + selected];
      if (!tree || chain_row < ChainRows) {
        tree_tokens[chain_row] = token;
        tree_nodes[chain_row] =
            (chain_row - 1) | (chain_row << 8) | (position << 16);
      }
      tokens[row] = token;
      const uint leaf_row = ChainRows + position;
      const uint leaf_token =
          runner < Pool ? partial_ids[row * Pool + runner] : 0xffffffffu;
      if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES &&
          leaf_token < params.vocabulary) {
        // The leaf's parent is the chain row that was this position's
        // predecessor (row 0 for position 0, row p for position p).
        tree_tokens[leaf_row] = leaf_token;
        tree_nodes[leaf_row] = position | (chain_row << 8) | (position << 16);
      } else if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES) {
        tree_tokens[leaf_row] = 0;
        tree_nodes[leaf_row] = RICHENGINE_TREE_NODE_NONE |
                               (RICHENGINE_TREE_NODE_NONE << 8) |
                               (RICHENGINE_TREE_NODE_NONE << 16);
      }
    }
    predecessor_index = selected;
  }
  if (lane == 0) {
    if (1 + Positions < RICHENGINE_TREE_VERIFY_NODES) {
      tree_tokens[RICHENGINE_TREE_VERIFY_NODES - 1] = 0;
      tree_nodes[RICHENGINE_TREE_VERIFY_NODES - 1] =
          RICHENGINE_TREE_NODE_NONE | (RICHENGINE_TREE_NODE_NONE << 8) |
          (RICHENGINE_TREE_NODE_NONE << 16);
    }
    tree_counts[batch] = min(ulong(1) + Positions,
                             ulong(RICHENGINE_TREE_VERIFY_NODES));
  }
}
