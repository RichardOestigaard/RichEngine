#include "metal/abi/KernelABI.h"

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

// Merges the eight shard partials of one row into the simdgroup's lanes: each
// lane holds four consecutive entries of one shard's sorted list and sixteen
// rounds pop the simdgroup-wide best into rank order, lane `rank` keeping it.
inline void top16_merge_shards(device const uint *partial_ids,
                               device const float *partial_values,
                               uint row, uint lane, thread float &value,
                               thread uint &token) {
  constexpr uint K = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr uint Entries = Shards * K / 32;
  uint origin = row * Shards * K + lane * Entries;
  float values[Entries];
  uint ids[Entries];
  for (uint i = 0; i < Entries; ++i) {
    values[i] = partial_values[origin + i];
    ids[i] = partial_ids[origin + i];
  }
  value = -INFINITY;
  token = 0xffffffffu;
  for (uint rank = 0; rank < K; ++rank) {
    float best;
    uint best_id;
    simd_best_head(values[0], ids[0], best, best_id);
    if (lane == rank) {
      value = best;
      token = best_id;
    }
    if (values[0] == best && ids[0] == best_id)
      top_pop<Entries>(values, ids);
  }
}

// One group per proposal row. Simdgroup 0 merges its candidates and unary
// scores; simdgroup 1 merges the preceding row (the anchor for row 0). The
// remaining simdgroups score the 16 x 16 predecessor/candidate edge table in
// fixed per-lane reduction order. The table follows the shard partials in
// partial-values scratch.
kernel void draft_select_edges(
    device const uint *partial_ids [[buffer(0)]],
    device float *partial_values [[buffer(1)]],
    device uint *candidates [[buffer(2)]],
    device float *unary [[buffer(3)]],
    device const bfloat *hidden [[buffer(4)]],
    device const bfloat *predecessor_codebook [[buffer(5)]],
    device const bfloat *successor_codebook [[buffer(6)]],
    device const uint *draft_input [[buffer(7)]],
    constant SelectorBatchParams &params [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint Rows = params.query_rows;
  constexpr uint Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr uint Candidates = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  uint batch = row / Positions;
  uint position = row % Positions;
  threadgroup uint successors[Candidates];
  threadgroup uint predecessors[Candidates];
  if (simd_group == 0) {
    float value;
    uint token;
    top16_merge_shards(partial_ids, partial_values, row, lane, value, token);
    if (lane < Candidates) {
      candidates[row * Candidates + lane] = token;
      unary[row * Candidates + lane] = value;
      successors[lane] = token;
    }
  } else if (simd_group == 1) {
    // The anchor comes from the lane's packed draft input (row 0 of its
    // query stride), not the parameter block: a GPU-chained predraft's
    // anchor is written there by draft_predraft_pack after this dispatch
    // was encoded, while every host path stages the same token.
    uint token = draft_input[batch * params.query_rows];
    if (position > 0) {
      float value;
      top16_merge_shards(partial_ids, partial_values, row - 1, lane, value,
                         token);
    }
    if (lane < Candidates)
      predecessors[lane] = token;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  // One task is one predecessor and eight of the sixteen candidates, so a
  // simdgroup issues all its codebook loads at once instead of one cold row
  // per edge.
  constexpr uint TaskCandidates = 8, Dims = Rank / 32;
  uint tasks = (position > 0 ? Candidates : 1) * (Candidates / TaskCandidates);
  device float *table = partial_values +
                        ulong(params.lanes) * Positions * Shards * Candidates +
                        ulong(row) * Candidates * Candidates;
  // Positions past the live block's last row read the next lane's
  // selector-hidden; dead positions' picks are discarded downstream, so
  // clamping the source row inside the lane is free and bounds-safe.
  device const bfloat *row_hidden =
      hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
  for (uint task = simd_group; task < tasks; task += threads / 32) {
    uint predecessor_index = task / (Candidates / TaskCandidates);
    uint first_candidate =
        task % (Candidates / TaskCandidates) * TaskCandidates;
    // Ids are produced by the top-k selection and are always in range; the
    // clamp only keeps a corrupted id inside the codebooks.
    uint safe_predecessor =
        min(predecessors[predecessor_index], params.vocabulary - 1u);
    float context[Dims];
    float successor[TaskCandidates][Dims];
    for (uint i = 0; i < Dims; ++i) {
      uint dim = lane + i * 32;
      context[i] = float(predecessor_codebook[safe_predecessor * Rank + dim]) *
                   float(row_hidden[dim]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      uint safe_candidate =
          min(successors[first_candidate + j], params.vocabulary - 1u);
      for (uint i = 0; i < Dims; ++i)
        successor[j][i] =
            float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      float score = 0.0f;
      for (uint i = 0; i < Dims; ++i)
        score += context[i] * successor[j][i];
      score = simd_sum(score);
      if (lane == 0)
        table[predecessor_index * Candidates + first_candidate + j] = score;
    }
  }
}

// The pool-wide variant of draft_select_edges: the same hidden-conditioned
// codebook edge, but over every shard partial slot (the 128-entry pool the
// merged top-16 truncates away), matching the DSpark table shape
// so the shared pool walk consumes either draft kind. No merge is needed —
// predecessors and successors are read straight from the shard partials,
// with the anchor as position zero's only predecessor. A simdgroup still
// takes one predecessor's eight-candidate slice per task so the dot rounds
// in the same fixed per-lane order as the merged table's.
kernel void dflash_select_pool_edges(
    device const uint *partial_ids [[buffer(0)]],
    device float *partial_values [[buffer(1)]],
    device const bfloat *hidden [[buffer(2)]],
    device const bfloat *predecessor_codebook [[buffer(3)]],
    device const bfloat *successor_codebook [[buffer(4)]],
    device const uint *draft_input [[buffer(5)]],
    constant SelectorBatchParams &params [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint Rows = params.query_rows;
  constexpr uint Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr uint Candidates = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Pool = Shards * Candidates;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint TaskCandidates = 8, Dims = Rank / 32;
  const uint batch = row / Positions;
  const uint position = row % Positions;
  device float *table = partial_values +
                        ulong(params.lanes) * Positions * Pool +
                        ulong(row) * Pool * Pool;
  device const bfloat *row_hidden =
      hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
  const uint tasks = (position ? Pool : 1u) * (Pool / TaskCandidates);
  for (uint task = simd_group; task < tasks; task += threads / 32) {
    const uint predecessor_index = task / (Pool / TaskCandidates);
    const uint first_candidate =
        task % (Pool / TaskCandidates) * TaskCandidates;
    const uint previous =
        position ? partial_ids[(row - 1) * Pool + predecessor_index]
                 : draft_input[batch * params.query_rows];
    const uint safe_predecessor = min(previous, params.vocabulary - 1u);
    float context[Dims];
    float successor[TaskCandidates][Dims];
    for (uint i = 0; i < Dims; ++i) {
      uint dim = lane + i * 32;
      context[i] = float(predecessor_codebook[safe_predecessor * Rank + dim]) *
                   float(row_hidden[dim]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      const uint safe_candidate =
          min(partial_ids[row * Pool + first_candidate + j],
              params.vocabulary - 1u);
      for (uint i = 0; i < Dims; ++i)
        successor[j][i] =
            float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
    }
    for (uint j = 0; j < TaskCandidates; ++j) {
      float score = 0.0f;
      for (uint i = 0; i < Dims; ++i)
        score += context[i] * successor[j][i];
      score = simd_sum(score);
      if (lane == 0)
        table[predecessor_index * Pool + first_candidate + j] = score;
    }
  }
}

// The merged walk's inline edge row: the chosen predecessor's dot against
// one candidate, partitioned over the simdgroup exactly as the edge-table
// pass computed it — lane strides the rank in 32-lane tiles accumulating in
// dim order, then simd_sum. The inputs are the same bf16 reads, so the edge
// rounds bit for bit as draft_select_edges's table entry did; the table
// pass simply computed the row for every predecessor while the walk only
// ever reads the chosen one's.
inline void dflash_edge_dot(device const bfloat *predecessor_codebook,
                            device const bfloat *row_hidden, uint safe_predecessor,
                            uint lane, thread float (&context)[RICHENGINE_DRAFT_SELECTOR_RANK / 32]) {
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Dims = Rank / 32;
  for (uint i = 0; i < Dims; ++i) {
    const uint dim = lane + i * 32;
    context[i] = float(predecessor_codebook[safe_predecessor * Rank + dim]) *
                 float(row_hidden[dim]);
  }
}

// draft_select_edges + draft_select_dflash fused into one dispatch: the
// simdgroups of each lane's group first merge the position rows' shard
// partials cooperatively into threadgroup memory (and the candidates/unary
// outputs, exactly as the edge pass's simdgroup 0 did), then simdgroup 0
// walks the positions scoring only the chosen predecessor's edge row inline
// while the remaining simdgroups prefetch the positions' successor codebook
// and hidden rows ahead of the serial pick chain. Every score rounds in the
// table pass's multiply and simd reduction order and the pick logic is the
// scalar walk's unchanged, so tokens, probabilities and confidences are bit
// identical to the two-dispatch path; the anchor still comes from the
// packed draft input, which no dispatch between them writes.
kernel void draft_select_dflash_fused(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device uint *candidates [[buffer(2)]],
    device float *unary [[buffer(3)]],
    device const bfloat *hidden [[buffer(4)]],
    device const bfloat *predecessor_codebook [[buffer(5)]],
    device const bfloat *successor_codebook [[buffer(6)]],
    device const uint *draft_input [[buffer(7)]],
    device const float *uniforms [[buffer(8)]],
    device uint *tokens [[buffer(9)]], device float *q_probs [[buffer(10)]],
    device float *confidence [[buffer(11)]],
    constant SelectorBatchParams &params [[buffer(12)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  const uint Rows = params.query_rows;
  constexpr uint Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Candidates = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Dims = Rank / 32;
  threadgroup float merged_values[Positions][Candidates];
  threadgroup uint merged_tokens[Positions][Candidates];

  // The merges carry no pick dependence, so every simdgroup merges its
  // positions before the walk starts instead of the walking simdgroup
  // serializing them into the dependent chain.
  for (uint position = simd_group; position < Positions;
       position += simd_groups) {
    const uint row = batch * Positions + position;
    float value;
    uint token;
    top16_merge_shards(partial_ids, partial_values, row, lane, value, token);
    if (lane < Candidates) {
      merged_values[position][lane] = value;
      merged_tokens[position][lane] = token;
      candidates[row * Candidates + lane] = token;
      unary[row * Candidates + lane] = value;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  if (simd_group) {
    // Prefetch the rows the walk's serial chain will wait on: the merged
    // candidates' successor codebook rows and each position's hidden row.
    // The touches write nothing; volatile keeps the loads live.
    const uint helpers = (simd_groups - 1) * 32;
    const uint tid = (simd_group - 1) * 32 + lane;
    constexpr uint Lines = Rank / 64;
    for (uint position = 0; position < Positions; ++position) {
      device volatile const bfloat *h =
          hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
      for (uint d = tid; d < Lines; d += helpers)
        static_cast<void>(h[d * 64]);
      for (uint index = tid; index < Candidates * Lines; index += helpers) {
        const uint candidate =
            min(merged_tokens[position][index / Lines], params.vocabulary - 1u);
        device volatile const bfloat *row =
            successor_codebook + ulong(candidate) * Rank;
        static_cast<void>(row[(index % Lines) * 64]);
      }
    }
    return;
  }

  uniforms += batch * RICHENGINE_SAMPLING_UNIFORMS;
  tokens += batch * Positions;
  q_probs += batch * Positions * Candidates;
  confidence += batch * Positions;

  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const bool dmtp = params.dmtp != 0;
  uint predecessor_token = 0;
  if (dmtp) {
    // The native MTP token occupies draft input row 1 and is proposal 0 by
    // contract. Greedy v1 has no calibrated native-proposal q; confidence 1
    // is the deliberately conservative row-budget input documented for v1.
    predecessor_token = draft_input[batch * params.query_rows + 1u];
    if (lane == 0) {
      tokens[0] = predecessor_token;
      confidence[0] = 1.0f;
      for (uint i = 0; i < Candidates; ++i)
        q_probs[i] = 0.0f;
    }
  }
  for (uint position = dmtp ? 1u : 0u; position < Positions; ++position) {
    const uint source = dmtp ? position - 1u : position;
    const uint previous =
        position && !dmtp ? predecessor_token :
        dmtp ? predecessor_token : draft_input[batch * params.query_rows];
    device const bfloat *row_hidden =
        hidden + (ulong(batch) * Rows + min(source + 1, Rows - 1)) * Rank;
    // Ids are produced by the top-k selection and are always in range; the
    // clamp only keeps a corrupted id inside the codebooks.
    const uint safe_predecessor = min(previous, params.vocabulary - 1u);
    float context[Dims];
    dflash_edge_dot(predecessor_codebook, row_hidden,
                    safe_predecessor, lane, context);
    float edges[Candidates];
    for (uint j = 0; j < Candidates; ++j) {
      const uint safe_candidate =
          min(merged_tokens[source][j], params.vocabulary - 1u);
      float successor[Dims];
      for (uint i = 0; i < Dims; ++i)
        successor[i] =
            float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
      float score = 0.0f;
      for (uint i = 0; i < Dims; ++i)
        score += context[i] * successor[i];
      edges[j] = simd_sum(score);
    }
    float scores[Candidates];
    for (uint i = 0; i < Candidates; ++i)
      scores[i] = merged_values[source][i] + edges[i];
    // The largest of the position's candidate probabilities at temperature
    // 1, before the lane chooses among them (VerifyRowsParams).
    float best = scores[0];
    for (uint i = 1; i < Candidates; ++i)
      best = max(best, scores[i]);
    float mass = 0.0f;
    for (uint i = 0; i < Candidates; ++i)
      mass += exp(scores[i] - best);
    if (lane == 0)
      confidence[position] = 1.0f / mass;
    uint selected = 0;
    if (sampling) {
      // `best` already is max(scores): the temperature-1 confidence pass
      // computed it.
      const float maximum = best;
      float raw[Candidates];
      float sum = 0.0f;
      for (uint i = 0; i < Candidates; ++i) {
        raw[i] = exp((scores[i] - maximum) / params.temperature[batch]);
        sum += raw[i];
      }
      float cumulative = 0.0f;
      selected = Candidates - 1;
      for (uint i = 0; i < Candidates; ++i) {
        const float probability = raw[i] / sum;
        if (lane == 0)
          q_probs[position * Candidates + i] = probability;
        cumulative += probability;
        if (selected == Candidates - 1 &&
            cumulative > uniforms[RICHENGINE_UNIFORM_PROPOSALS + position]) {
          selected = i;
        }
      }
    } else {
      for (uint i = 1; i < Candidates; ++i) {
        if (scores[i] > scores[selected])
          selected = i;
      }
    }
    predecessor_token = merged_tokens[source][selected];
    if (lane == 0)
      tokens[position] = predecessor_token;
  }
}

// One thread per lane walks the seven positions: the score of a candidate is
// its unary score plus the edge from the previously chosen candidate, read
// from the table draft_select_edges left in the partial-values scratch.
kernel void draft_select_dflash(
    device const uint *candidates [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *partial_values [[buffer(2)]],
    device const float *uniforms [[buffer(3)]],
    device uint *tokens [[buffer(4)]], device float *q_probs [[buffer(5)]],
    device float *confidence [[buffer(6)]],
    constant SelectorBatchParams &params [[buffer(7)]],
    uint batch [[thread_position_in_grid]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr ulong Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr ulong Candidates = RICHENGINE_DRAFT_CANDIDATES;
  candidates += batch * Positions * Candidates;
  unary += batch * Positions * Candidates;
  device const float *tables = partial_values +
                               params.lanes * Positions * Shards * Candidates +
                               batch * Positions * Candidates * Candidates;
  uniforms += batch * RICHENGINE_SAMPLING_UNIFORMS;
  tokens += batch * Positions;
  q_probs += batch * Positions * Candidates;
  confidence += batch * Positions;

  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  uint predecessor_index = 0;
  for (uint position = 0; position < Positions; ++position) {
    device const float *edges =
        tables + (position * Candidates + predecessor_index) * Candidates;
    float scores[Candidates];
    for (uint i = 0; i < Candidates; ++i)
      scores[i] = unary[position * Candidates + i] + edges[i];
    // The largest of the position's candidate probabilities at temperature
    // 1, before the lane chooses among them (VerifyRowsParams).
    float best = scores[0];
    for (uint i = 1; i < Candidates; ++i)
      best = max(best, scores[i]);
    float mass = 0.0f;
    for (uint i = 0; i < Candidates; ++i)
      mass += exp(scores[i] - best);
    confidence[position] = 1.0f / mass;
    uint selected = 0;
    if (sampling) {
      // `best` already is max(scores): the temperature-1 confidence pass
      // computed it.
      const float maximum = best;
      float raw[Candidates];
      float sum = 0.0f;
      for (uint i = 0; i < Candidates; ++i) {
        raw[i] = exp((scores[i] - maximum) / params.temperature[batch]);
        sum += raw[i];
      }
      float cumulative = 0.0f;
      selected = Candidates - 1;
      for (uint i = 0; i < Candidates; ++i) {
        const float probability = raw[i] / sum;
        q_probs[position * Candidates + i] = probability;
        cumulative += probability;
        if (selected == Candidates - 1 &&
            cumulative > uniforms[RICHENGINE_UNIFORM_PROPOSALS + position]) {
          selected = i;
        }
      }
    } else {
      for (uint i = 1; i < Candidates; ++i) {
        if (scores[i] > scores[selected])
          selected = i;
      }
    }
    predecessor_index = selected;
    tokens[position] = candidates[position * Candidates + selected];
  }
}

// draft_select_dflash plus tree emission: the same chain fills
// tree_tokens/nodes rows 1..RICHENGINE_DRAFT_PROPOSAL_TOKENS for a chain
// lane, while a lane in tree_mask fills a comb: the chain holds the front
// half of the node block (rows 0..Nodes/2-1) and each of its positions'
// runner-up candidate under the chain's chosen predecessor becomes a
// sibling leaf in the back half (row Nodes/2 + position, parent = the
// predecessor's chain row). tokens[] still receives the full chain so every
// chain-mode consumer is unchanged; tree_counts is 1 + Positions for a
// chain lane and fills the node stride for a tree lane.
kernel void draft_select_tree(
    device const uint *candidates [[buffer(0)]],
    device const float *unary [[buffer(1)]],
    device const float *partial_values [[buffer(2)]],
    device const float *uniforms [[buffer(3)]],
    device uint *tokens [[buffer(4)]], device float *q_probs [[buffer(5)]],
    device uint *tree_tokens [[buffer(6)]],
    device uint *tree_nodes [[buffer(7)]],
    device uint *tree_counts [[buffer(8)]],
    device const uint *draft_input [[buffer(9)]],
    constant SelectorBatchParams &params [[buffer(10)]],
    uint batch [[thread_position_in_grid]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr ulong Shards = RICHENGINE_DRAFT_SAMPLING_SHARDS;
  constexpr ulong Candidates = RICHENGINE_DRAFT_CANDIDATES;
  // The comb splits the node stride in halves: chain nodes lead it, one leaf
  // per leading position follows.
  constexpr uint ChainRows = RICHENGINE_TREE_VERIFY_NODES / 2;
  candidates += batch * Positions * Candidates;
  unary += batch * Positions * Candidates;
  device const float *tables = partial_values +
                               params.lanes * Positions * Shards * Candidates +
                               batch * Positions * Candidates * Candidates;
  uniforms += batch * RICHENGINE_SAMPLING_UNIFORMS;
  tokens += batch * Positions;
  q_probs += batch * Positions * Candidates;
  tree_tokens += batch * RICHENGINE_TREE_VERIFY_NODES;
  tree_nodes += batch * RICHENGINE_TREE_VERIFY_NODES;

  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const bool tree = (params.tree_mask & (1u << batch)) != 0 && !sampling;
  tree_tokens[0] = draft_input[batch * params.query_rows];
  tree_nodes[0] = RICHENGINE_TREE_NODE_NONE |
                  (RICHENGINE_TREE_NODE_NONE << 16);

  uint predecessor_index = 0;
  for (uint position = 0; position < Positions; ++position) {
    device const float *edges =
        tables + (position * Candidates + predecessor_index) * Candidates;
    float scores[Candidates];
    for (uint i = 0; i < Candidates; ++i)
      scores[i] = unary[position * Candidates + i] + edges[i];
    uint selected = 0;
    uint runner = Candidates;
    if (sampling) {
      float maximum = scores[0];
      for (uint i = 1; i < Candidates; ++i)
        maximum = max(maximum, scores[i]);
      float raw[Candidates];
      float sum = 0.0f;
      for (uint i = 0; i < Candidates; ++i) {
        raw[i] = exp((scores[i] - maximum) / params.temperature[batch]);
        sum += raw[i];
      }
      float cumulative = 0.0f;
      selected = Candidates - 1;
      for (uint i = 0; i < Candidates; ++i) {
        const float probability = raw[i] / sum;
        q_probs[position * Candidates + i] = probability;
        cumulative += probability;
        if (selected == Candidates - 1 &&
            cumulative > uniforms[RICHENGINE_UNIFORM_PROPOSALS + position]) {
          selected = i;
        }
      }
    } else {
      for (uint i = 1; i < Candidates; ++i) {
        if (scores[i] > scores[selected])
          selected = i;
      }
      // The runner-up under the chain's predecessor becomes the leaf at this
      // position's fixed row (8 + position); it can only matter when the
      // chain pick is rejected.
      for (uint i = 0; i < Candidates; ++i) {
        if (i != selected &&
            (runner == Candidates || scores[i] > scores[runner]))
          runner = i;
      }
    }
    const uint chain_row = position + 1;
    if (!tree || chain_row < ChainRows) {
      tree_tokens[chain_row] = candidates[position * Candidates + selected];
      tree_nodes[chain_row] = (chain_row - 1) | (chain_row << 8) |
                              (position << 16);
    }
    predecessor_index = selected;
    tokens[position] = candidates[position * Candidates + selected];
    // The runner-up under the chain's predecessor becomes the leaf in the
    // comb's back half; a chain lane's block holds chain rows instead.
    const uint leaf_row = ChainRows + position;
    if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES &&
        runner != Candidates) {
      tree_tokens[leaf_row] = candidates[position * Candidates + runner];
      // The leaf's parent is the chain node that was this position's
      // predecessor (row 0 for position 0, row p for position p).
      tree_nodes[leaf_row] = position | (chain_row << 8) | (position << 16);
    } else if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES) {
      tree_tokens[leaf_row] = 0;
      tree_nodes[leaf_row] = RICHENGINE_TREE_NODE_NONE |
                             (RICHENGINE_TREE_NODE_NONE << 8) |
                             (RICHENGINE_TREE_NODE_NONE << 16);
    }
  }
  if (1 + Positions < RICHENGINE_TREE_VERIFY_NODES) {
    tree_tokens[RICHENGINE_TREE_VERIFY_NODES - 1] = 0;
    tree_nodes[RICHENGINE_TREE_VERIFY_NODES - 1] =
        RICHENGINE_TREE_NODE_NONE | (RICHENGINE_TREE_NODE_NONE << 8) |
        (RICHENGINE_TREE_NODE_NONE << 16);
  }
  tree_counts[batch] = min(ulong(1) + Positions,
                           ulong(RICHENGINE_TREE_VERIFY_NODES));
}

// draft_select_dflash_fused plus tree emission: the same fused merge,
// inline predecessor-row edges and walk, with draft_select_tree's comb
// emission unchanged — chain rows lead the node block, each position's
// runner-up under the chain's chosen predecessor becomes its sibling leaf,
// and a chain lane's block holds chain rows alone.
kernel void draft_select_tree_fused(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device uint *candidates [[buffer(2)]],
    device float *unary [[buffer(3)]],
    device const bfloat *hidden [[buffer(4)]],
    device const bfloat *predecessor_codebook [[buffer(5)]],
    device const bfloat *successor_codebook [[buffer(6)]],
    device const uint *draft_input [[buffer(7)]],
    device const float *uniforms [[buffer(8)]],
    device uint *tokens [[buffer(9)]], device float *q_probs [[buffer(10)]],
    device uint *tree_tokens [[buffer(11)]],
    device uint *tree_nodes [[buffer(12)]],
    device uint *tree_counts [[buffer(13)]],
    constant SelectorBatchParams &params [[buffer(14)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint simd_groups [[simdgroups_per_threadgroup]]) {
  const uint Rows = params.query_rows;
  constexpr uint Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Candidates = RICHENGINE_DRAFT_CANDIDATES;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Dims = Rank / 32;
  // The comb splits the node stride in halves: chain nodes lead it, one leaf
  // per leading position follows.
  constexpr uint ChainRows = RICHENGINE_TREE_VERIFY_NODES / 2;
  threadgroup float merged_values[Positions][Candidates];
  threadgroup uint merged_tokens[Positions][Candidates];

  for (uint position = simd_group; position < Positions;
       position += simd_groups) {
    const uint row = batch * Positions + position;
    float value;
    uint token;
    top16_merge_shards(partial_ids, partial_values, row, lane, value, token);
    if (lane < Candidates) {
      merged_values[position][lane] = value;
      merged_tokens[position][lane] = token;
      candidates[row * Candidates + lane] = token;
      unary[row * Candidates + lane] = value;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup, memory_order_acq_rel);

  if (simd_group) {
    // As in the chain fusion: prefetch the positions' successor codebook and
    // hidden rows ahead of the serial pick chain; the touches write nothing.
    const uint helpers = (simd_groups - 1) * 32;
    const uint tid = (simd_group - 1) * 32 + lane;
    constexpr uint Lines = Rank / 64;
    for (uint position = 0; position < Positions; ++position) {
      device volatile const bfloat *h =
          hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
      for (uint d = tid; d < Lines; d += helpers)
        static_cast<void>(h[d * 64]);
      for (uint index = tid; index < Candidates * Lines; index += helpers) {
        const uint candidate =
            min(merged_tokens[position][index / Lines], params.vocabulary - 1u);
        device volatile const bfloat *row =
            successor_codebook + ulong(candidate) * Rank;
        static_cast<void>(row[(index % Lines) * 64]);
      }
    }
    return;
  }

  uniforms += batch * RICHENGINE_SAMPLING_UNIFORMS;
  tokens += batch * Positions;
  q_probs += batch * Positions * Candidates;
  tree_tokens += batch * RICHENGINE_TREE_VERIFY_NODES;
  tree_nodes += batch * RICHENGINE_TREE_VERIFY_NODES;

  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const bool tree = (params.tree_mask & (1u << batch)) != 0 && !sampling;
  if (lane == 0) {
    tree_tokens[0] = draft_input[batch * params.query_rows];
    tree_nodes[0] = RICHENGINE_TREE_NODE_NONE |
                    (RICHENGINE_TREE_NODE_NONE << 16);
  }

  uint predecessor_token = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint previous =
        position ? predecessor_token : draft_input[batch * params.query_rows];
    device const bfloat *row_hidden =
        hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
    const uint safe_predecessor = min(previous, params.vocabulary - 1u);
    float context[Dims];
    dflash_edge_dot(predecessor_codebook, row_hidden,
                    safe_predecessor, lane, context);
    float edges[Candidates];
    for (uint j = 0; j < Candidates; ++j) {
      const uint safe_candidate =
          min(merged_tokens[position][j], params.vocabulary - 1u);
      float successor[Dims];
      for (uint i = 0; i < Dims; ++i)
        successor[i] =
            float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
      float score = 0.0f;
      for (uint i = 0; i < Dims; ++i)
        score += context[i] * successor[i];
      edges[j] = simd_sum(score);
    }
    float scores[Candidates];
    for (uint i = 0; i < Candidates; ++i)
      scores[i] = merged_values[position][i] + edges[i];
    uint selected = 0;
    uint runner = Candidates;
    if (sampling) {
      float maximum = scores[0];
      for (uint i = 1; i < Candidates; ++i)
        maximum = max(maximum, scores[i]);
      float raw[Candidates];
      float sum = 0.0f;
      for (uint i = 0; i < Candidates; ++i) {
        raw[i] = exp((scores[i] - maximum) / params.temperature[batch]);
        sum += raw[i];
      }
      float cumulative = 0.0f;
      selected = Candidates - 1;
      for (uint i = 0; i < Candidates; ++i) {
        const float probability = raw[i] / sum;
        if (lane == 0)
          q_probs[position * Candidates + i] = probability;
        cumulative += probability;
        if (selected == Candidates - 1 &&
            cumulative > uniforms[RICHENGINE_UNIFORM_PROPOSALS + position]) {
          selected = i;
        }
      }
    } else {
      for (uint i = 1; i < Candidates; ++i) {
        if (scores[i] > scores[selected])
          selected = i;
      }
      // The runner-up under the chain's predecessor becomes the leaf at this
      // position's fixed row (8 + position); it can only matter when the
      // chain pick is rejected.
      for (uint i = 0; i < Candidates; ++i) {
        if (i != selected &&
            (runner == Candidates || scores[i] > scores[runner]))
          runner = i;
      }
    }
    predecessor_token = merged_tokens[position][selected];
    if (lane != 0)
      continue;
    const uint chain_row = position + 1;
    if (!tree || chain_row < ChainRows) {
      tree_tokens[chain_row] = merged_tokens[position][selected];
      tree_nodes[chain_row] = (chain_row - 1) | (chain_row << 8) |
                              (position << 16);
    }
    tokens[position] = predecessor_token;
    // The runner-up under the chain's predecessor becomes the leaf in the
    // comb's back half; a chain lane's block holds chain rows instead.
    const uint leaf_row = ChainRows + position;
    if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES &&
        runner != Candidates) {
      tree_tokens[leaf_row] = merged_tokens[position][runner];
      // The leaf's parent is the chain node that was this position's
      // predecessor (row 0 for position 0, row p for position p).
      tree_nodes[leaf_row] = position | (chain_row << 8) | (position << 16);
    } else if (tree && leaf_row < RICHENGINE_TREE_VERIFY_NODES) {
      tree_tokens[leaf_row] = 0;
      tree_nodes[leaf_row] = RICHENGINE_TREE_NODE_NONE |
                             (RICHENGINE_TREE_NODE_NONE << 8) |
                             (RICHENGINE_TREE_NODE_NONE << 16);
    }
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

// The pool walk's inline edge rows: every pool slot's dot against the chosen
// predecessor, the simdgroup cooperating on each slot exactly as
// dflash_select_pool_edges's tasks did — lane strides the rank accumulating
// in dim order, then simd_sum. A lane keeps only its own four slots' edges;
// every lane still participates in every slot's reduction so each rounds
// bit for bit as the table pass's entry did.
inline void dflash_pool_edges_inline(
    device const uint *partial_ids, device const bfloat *successor_codebook,
    constant SelectorBatchParams &params, uint row, uint lane,
    thread const float (&context)[RICHENGINE_DRAFT_SELECTOR_RANK / 32],
    thread float (&owned)[RICHENGINE_DSPARK_POOL / 32]) {
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Dims = Rank / 32;
  for (uint slot = 0; slot < Pool; ++slot) {
    const uint safe_candidate =
        min(partial_ids[row * Pool + slot], params.vocabulary - 1u);
    float successor[Dims];
    for (uint i = 0; i < Dims; ++i)
      successor[i] =
          float(successor_codebook[safe_candidate * Rank + lane + i * 32]);
    float score = 0.0f;
    for (uint i = 0; i < Dims; ++i)
      score += context[i] * successor[i];
    score = simd_sum(score);
    if ((slot & 31u) == lane)
      owned[slot >> 5] = score;
  }
}

// Helper-simdgroup prefetch for the fused DFlash pool walks: the pool's
// candidate rows are the shard ids, fixed before the first pick, so the
// simdgroups past the walking one sweep every position's successor rows and
// hidden rows in parallel exactly as the DSpark Markov prefetch does. The
// touches write nothing and the walking simdgroup's arithmetic is unchanged.
inline void dflash_pool_prefetch(
    device const uint *partial_ids, device const bfloat *hidden,
    device const bfloat *successor_codebook,
    constant SelectorBatchParams &params, uint batch, uint lane,
    uint simd_group) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Helpers = 7 * 32;
  const uint Rows = params.query_rows;
  const uint tid = (simd_group - 1) * 32 + lane;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    device volatile const bfloat *h =
        hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
    for (uint d = tid % 32; d < Rank / 64; d += 32)
      static_cast<void>(h[d * 64]);
    for (uint slot = tid; slot < Pool; slot += Helpers) {
      const uint candidate =
          min(partial_ids[row * Pool + slot], params.vocabulary - 1u);
      device volatile const bfloat *bias =
          successor_codebook + ulong(candidate) * Rank;
      for (uint d = 0; d < Rank; d += 64)
        static_cast<void>(bias[d]);
    }
  }
}

// dflash_select_pool_edges + draft_select_dspark fused into one dispatch:
// one simdgroup per lane walks the pool positions in order, scoring only the
// chosen predecessor's edge row inline instead of reading the precomputed
// pool-squared table; the remaining simdgroups prefetch. Same dim order,
// same reduction order, same picks, bit-identical outputs.
kernel void dflash_select_pool_fused(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const bfloat *hidden [[buffer(2)]],
    device const bfloat *predecessor_codebook [[buffer(3)]],
    device const bfloat *successor_codebook [[buffer(4)]],
    device const uint *draft_input [[buffer(5)]],
    device const float *uniforms [[buffer(6)]],
    device float *probabilities [[buffer(7)]],
    device uint *tokens [[buffer(8)]], device float *confidence [[buffer(9)]],
    constant SelectorBatchParams &params [[buffer(10)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Owned = Pool / 32;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Dims = Rank / 32;
  const uint Rows = params.query_rows;
  if (simd_group) {
    dflash_pool_prefetch(partial_ids, hidden, successor_codebook, params,
                         batch, lane, simd_group);
    return;
  }
  const bool sampling = (params.sampling_mask & (1u << batch)) != 0;
  const float temperature = sampling ? params.temperature[batch] : 1.0f;
  uint predecessor_token = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    const uint previous =
        position ? predecessor_token : draft_input[batch * params.query_rows];
    device const bfloat *row_hidden =
        hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
    const uint safe_predecessor = min(previous, params.vocabulary - 1u);
    float context[Dims];
    dflash_edge_dot(predecessor_codebook, row_hidden,
                    safe_predecessor, lane, context);
    float edges[Owned];
    dflash_pool_edges_inline(partial_ids, successor_codebook, params, row,
                             lane, context, edges);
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
    predecessor_token = partial_ids[row * Pool + selected];
    if (lane == 0)
      tokens[row] = predecessor_token;
  }
}

// dflash_select_pool_fused plus comb-tree emission: draft_select_dspark_tree's
// chain and runner-up leaf logic unchanged, the edge rows scored inline as
// in the chain fusion.
kernel void dflash_select_pool_tree_fused(
    device const uint *partial_ids [[buffer(0)]],
    device const float *partial_values [[buffer(1)]],
    device const bfloat *hidden [[buffer(2)]],
    device const bfloat *predecessor_codebook [[buffer(3)]],
    device const bfloat *successor_codebook [[buffer(4)]],
    device const uint *draft_input [[buffer(5)]],
    device const float *uniforms [[buffer(6)]],
    device float *probabilities [[buffer(7)]],
    device uint *tokens [[buffer(8)]], device uint *tree_tokens [[buffer(9)]],
    device uint *tree_nodes [[buffer(10)]],
    device uint *tree_counts [[buffer(11)]],
    constant SelectorBatchParams &params [[buffer(12)]],
    uint batch [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  constexpr ulong Positions = RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  constexpr uint Pool = RICHENGINE_DSPARK_POOL;
  constexpr uint Owned = Pool / 32;
  constexpr uint Rank = RICHENGINE_DRAFT_SELECTOR_RANK;
  constexpr uint Dims = Rank / 32;
  const uint Rows = params.query_rows;
  if (simd_group) {
    dflash_pool_prefetch(partial_ids, hidden, successor_codebook, params,
                         batch, lane, simd_group);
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
  uint predecessor_token = 0;
  for (uint position = 0; position < Positions; ++position) {
    const uint row = batch * Positions + position;
    const uint previous =
        position ? predecessor_token : draft_input[batch * params.query_rows];
    device const bfloat *row_hidden =
        hidden + (ulong(batch) * Rows + min(position + 1, Rows - 1)) * Rank;
    const uint safe_predecessor = min(previous, params.vocabulary - 1u);
    float context[Dims];
    dflash_edge_dot(predecessor_codebook, row_hidden,
                    safe_predecessor, lane, context);
    float edges[Owned];
    dflash_pool_edges_inline(partial_ids, successor_codebook, params, row,
                             lane, context, edges);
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
    predecessor_token = partial_ids[row * Pool + selected];
    if (lane == 0) {
      const uint chain_row = position + 1;
      if (!tree || chain_row < ChainRows) {
        tree_tokens[chain_row] = predecessor_token;
        tree_nodes[chain_row] =
            (chain_row - 1) | (chain_row << 8) | (position << 16);
      }
      tokens[row] = predecessor_token;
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
