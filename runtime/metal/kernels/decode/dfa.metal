#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/lane_bindings.h"

// GPU-DFA constrained decode: the host ships a compiled byte-DFA
// (CONSTRAINT_DFA) and the packed token vocabulary (VOCABULARY) once per
// request; each verify round then computes the lane's constraint admission
// on the GPU instead of waiting for a host mask response. All kernels share
// one byte-walk over the row-major Q x 256 i16 table (-1 = dead; the host
// ships only live edges, so a non-dead end state always reaches acceptance).
// The walk honors the grammar's marker rule, matching server/dfa.py's
// _walk: a per-state 256-bit mask names the edges only a special token may
// traverse — a regular token dies on a marked edge, and a special token
// dies when it takes none. The vocabulary's special-token bitset rides in
// the VOCABULARY frame.
//
// decode_dfa_mask records the walk's result per (token, row, lane) into the
// lane's DfaNextStates rows — the state the token leaves, or -1 when it is
// not admitted — which the selection kernels read in place of a bitmask
// (TargetRow::admits in decode/sampling.metal). After acceptance,
// decode_dfa_advance advances the persistent state and the forced-span pair
// tokenizes the next round's forced bytes on-device: decode_dfa_forced_bytes
// follows the single-live-byte chain behind the new anchor, and
// decode_dfa_forced_tokens greedily covers it with vocabulary tokens.
//
// A grammar-EOS token (the frame's per-lane eos set — the host contract's
// eos ids, not the engine's own stop tokens) is admitted only from a state
// the shipped accepting bitset marks — the grammar's accepting union
// free-text states — and ends the walk at the stop state, the lane's DFA
// state count, from which nothing walks further.
//
// The decode budget rule (RICHENGINE_DFA_BUDGET_OFF is its A/B opt-out):
// the mask rows also carry each lane's remaining token budget. A deeper
// row's token is the round's emission r, so the row gates it on the cost
// table's termination bound of the state it lands in fitting under the
// row's budget share — the walk must still be completable within what the
// lane may emit. The bound (the CONSTRAINT_DFA frame's optional i16 cost
// section) is the minimum byte count of an unmarked walk to acceptance: a
// single-byte token walks every unmarked edge, so the byte count never
// understates the true token cost, and over-reading only leaves a token
// the budget could have afforded. A row whose budget cannot even cover
// its own start's bound — near a budget's end, or past a 32767 sentinel
// (a marker-only continuation only special tokens may spell) — keeps the
// plain walk: admitting the grammar is better than starving the row into
// abandonment. EOS admission is untouched: it ends the output rather than
// extending it. Forced spans tokenize under the same budget in
// decode_dfa_forced_tokens.

constant constexpr uint kDfaRows = RICHENGINE_TARGET_VERIFY_ROWS + 1u;

// The dispatch lanes' transition tables, bound one per buffer index; lanes
// without a DFA rebind lane 0's and are masked out.
inline device const short *dfa_table(
    RICHENGINE_LANE_PARAMS(device const short *, table), uint lane) {
  return RICHENGINE_LANE_SELECT(lane, table);
}

// The per-lane sidecar byte sections, selected like the tables. One sidecar
// carries the accepting bitset, the marker mask (nStates * 32 bytes, bit b
// of state s marking edge (s, b) special-only) and the cost table in the
// shared Dfa.h layout, keeping the width-8 ABI inside Metal's buffer-index
// limit.
inline device const uchar *dfa_bits(
    RICHENGINE_LANE_PARAMS(device const uchar *, sidecar), uint lane,
    uint64_t offset) {
  return RICHENGINE_LANE_SELECT(lane, sidecar) + offset;
}

inline device const uchar *dfa_accepting_bits(
    RICHENGINE_LANE_PARAMS(device const uchar *, sidecar), uint lane) {
  return dfa_bits(RICHENGINE_LANE_VALUES(sidecar), lane, 0);
}

inline device const uchar *dfa_marker_bits(
    RICHENGINE_LANE_PARAMS(device const uchar *, sidecar), uint lane,
    uint states) {
  return dfa_bits(RICHENGINE_LANE_VALUES(sidecar), lane,
                  richengine_dfa_marker_offset(states));
}

// The bit naming state s an EOS-admitting state.
inline bool dfa_accepting(device const uchar *accepting, uint state) {
  return (accepting[state >> 3] >> (state & 7u)) & 1u;
}

// The bit naming state s's edge on byte b special-only.
inline bool dfa_marked(device const uchar *marker, uint state, uint byte) {
  return (marker[state * 32 + (byte >> 3)] >> (byte & 7u)) & 1u;
}

// The vocabulary-frame bit naming token a special token.
inline bool dfa_special(device const uchar *special, uint token) {
  return (special[token >> 3] >> (token & 7u)) & 1u;
}

// The bit naming token a grammar-EOS id of this lane.
inline bool dfa_eos(constant const uint *eos_ids, uint count, uint token) {
  for (uint i = 0; i < count; ++i)
    if (eos_ids[i] == token)
      return true;
  return false;
}

// The row's emission budget out of the lane's remaining tokens: row 0
// rides along, and a deeper row's token is the round's emission r, under
// the r - 1 rows before it in full acceptance. 0xffffffff (no enforced
// budget) and a spent remainder both come back whole.
inline uint dfa_row_budget(uint remaining, uint row) {
  if (remaining == 0xffffffffu || !row)
    return remaining;
  return remaining > row - 1 ? remaining - (row - 1) : 0;
}

// The marker-honoring byte walk: the state after token's bytes walked from
// state, or the dead sentinel. A regular (non-special) token dies on a
// marked edge; a special token dies when its walk takes no marked edge.
inline uint dfa_walk(device const short *table,
                     device const uchar *marker,
                     device const uchar *token_bytes,
                     device const int *token_offsets,
                     bool special, uint state, uint token) {
  if (state == RICHENGINE_DFA_DEAD_STATE)
    return state;
  const int end = token_offsets[token + 1];
  bool marked = false;
  for (int byte = token_offsets[token]; byte < end; ++byte) {
    const uint b = token_bytes[byte];
    const int next = table[state * 256 + b];
    if (next < 0)
      return RICHENGINE_DFA_DEAD_STATE;
    if (dfa_marked(marker, state, b)) {
      if (!special)
        return RICHENGINE_DFA_DEAD_STATE;
      marked = true;
    }
    state = uint(next);
  }
  if (special && !marked)
    return RICHENGINE_DFA_DEAD_STATE;
  return state;
}

// The state one committed or simulated token leaves, matching the host's
// advance_token: a grammar-EOS id is admitted only from an EOS-admitting
// state and lands on the stop state (states); anything else byte-walks
// under the marker rule, and a token with empty bytes dies.
inline uint dfa_token_state(
    device const short *table, device const uchar *marker,
    device const uchar *accepting, device const uchar *token_bytes,
    device const int *token_offsets, device const uchar *special,
    constant const uint *eos_ids, uint eos_count, uint states, uint state,
    uint token) {
  const bool live =
      state != RICHENGINE_DFA_DEAD_STATE && state < states;
  if (dfa_eos(eos_ids, eos_count, token))
    return live && dfa_accepting(accepting, state) ? states
                                                  : RICHENGINE_DFA_DEAD_STATE;
  if (!live || token_offsets[token] == token_offsets[token + 1])
    return RICHENGINE_DFA_DEAD_STATE;
  return dfa_walk(table, marker, token_bytes, token_offsets,
                  dfa_special(special, token), state, token);
}

// The per-lane cost tables in the sidecar layout: each state's u16
// termination bound (32767 = no walk a regular token can finish).
inline device const ushort *dfa_costs(
    RICHENGINE_LANE_PARAMS(device const uchar *, sidecar), uint lane,
    uint states) {
  return reinterpret_cast<device const ushort *>(
      dfa_bits(RICHENGINE_LANE_VALUES(sidecar), lane,
               richengine_dfa_cost_offset(states)));
}

// One thread per (token, row, lane): writes the state the token's byte walk
// leaves from the row's automaton state into the lane's DfaNextStates row —
// -1 when the token is not admitted — a plain store with no clear pass, so a
// row is fully rewritten each round. A row's record admits the tokens legal
// after verify input rows 0..r-1, so verify row r reads row r + 1 as in the
// host path. A grammar-EOS token admits iff the row's start state is
// EOS-admitting; it records the stop state since its emission ends the
// walk. A dead or out-of-range start writes -1 across the row. Only the
// lane's live_rows rows are written: verify selection never reads the rows
// past a lane's live verify rows, and row 0 — the anchor's row — rides
// along for free.
//
// The non-indexed pass bounds each lane's writes at the first dead proposal:
// verify row r reads mask row r + 1, and the accept walk stops at the first
// draft token the chain's byte-walk kills (row_states[p + 2] names the state
// after draft position p — dead means the proposal admits nothing and its
// rejection is unconditional), so the mask rows past that bound are never
// consulted. Each skipped row's token-0 thread writes the disabled sentinel,
// which the selection kernels read as "row unreachable" and return at once
// instead of walking a stale row; its other slots keep stale values nobody
// reads. The rows the bound keeps still write the full walk, so the
// consulted rows are identical to the unbounded pass's.
kernel void decode_dfa_mask(
    RICHENGINE_LANE_BUFFER_ARGS(device const short *, table, 0),
    RICHENGINE_LANE_BUFFER_ARGS(device const uchar *, sidecar,
                                RICHENGINE_MAXIMUM_BATCH_WIDTH),
    device const uchar *token_bytes
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    device const int *token_offsets
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],
    device const uint *row_states
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],
    device short *next_states
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 3)]],
    // Indexed mode's per-lane row indices (the truncation pass's rows):
    // each lane writes row mask_rows[lane] + 1 alone.
    device const uint *mask_rows
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 4)]],
    device const uchar *special
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 5)]],
    constant DfaMaskParams &params
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 6)]],
    uint3 gid [[thread_position_in_grid]]) {
  const uint lane = gid.z;
  const uint token = gid.x;
  if (!(params.lane_mask & (1u << lane)) || gid.y >= params.rows ||
      token >= params.vocabulary)
    return;
  uint row = gid.y;
  if (params.indexed) {
    row = mask_rows[lane] + 1;
    if (row >= kDfaRows)
      return;
  } else if (row >= params.live_rows[lane]) {
    return;
  }
  if (!params.indexed) {
    // The first dead row state bounds the consultable rows: a dead row
    // state at index i means draft position i - 1's token died — the verify
    // row at index i - 2 is the last the accept walk can consult, so mask
    // rows at or past i are never read. (The anchor's own dead row keeps
    // every position dead, bounding the write at row 1.)
    uint bound = params.live_rows[lane];
    for (uint i = 1; i < params.live_rows[lane]; ++i) {
      if (row_states[lane * kDfaRows + i] == RICHENGINE_DFA_DEAD_STATE) {
        bound = i == 1 ? 2 : i;
        break;
      }
    }
    if (row >= bound) {
      if (!token)
        next_states[(ulong(lane) * kDfaRows + row) * params.vocabulary] =
            RICHENGINE_DFA_ROW_DISABLED;
      return;
    }
  }
  const uint start = row_states[lane * kDfaRows + row];
  const uint states = params.states[lane];
  const ushort *costs =
      dfa_costs(RICHENGINE_LANE_VALUES(sidecar), lane, states);
  short next = -1;
  // The budget rule arms only where the row's share covers even the
  // row's own start state's bound — the least any continuation costs;
  // everything else stays on the plain walk (see the file header).
  bool gated = false;
  uint budget = 0;
  if (start != RICHENGINE_DFA_DEAD_STATE && start < states) {
    budget = dfa_row_budget(params.tokens_left[lane], row);
    gated = budget >= 1 + uint(costs[start]);
    if (dfa_eos(params.eos_ids[lane], params.eos_count[lane], token)) {
      // A grammar-EOS id is admitted only from an EOS-admitting state.
      if (dfa_accepting(
              dfa_accepting_bits(RICHENGINE_LANE_VALUES(sidecar), lane),
              start))
        next = short(states);
    } else if (token_offsets[token] != token_offsets[token + 1]) {
      // A token whose byte span is empty is dead by definition.
      const uint end =
          dfa_walk(dfa_table(RICHENGINE_LANE_VALUES(table), lane),
                   dfa_marker_bits(RICHENGINE_LANE_VALUES(sidecar), lane,
                                   states),
                   token_bytes, token_offsets,
                   dfa_special(special, token), start, token);
      next = end == RICHENGINE_DFA_DEAD_STATE ? -1 : short(end);
      if (gated && next >= 0) {
        const uint owed = 1 + uint(costs[uint(next)]);
        if (budget < owed)
          next = -1;
      }
    }
  }
  next_states[(ulong(lane) * kDfaRows + row) * params.vocabulary + token] =
      next;
}

// One thread per lane: the automaton state behind each of the lane's
// kDfaRows mask rows — the persistent state before the anchor, then the
// states the verify input rows leave. Input tokens are already clamped to
// the vocabulary by verify_input_tokens. The walk stops at the lane's live
// verify rows: deeper row states feed no mask row this round.
// Each row records the state the token's admission leaves by the host's
// advance_token rule, so a proposal sitting at input row r is admissible
// exactly when rows[r + 1] is not the dead sentinel — decode_dfa_truncate
// reads that as its per-row validity: a grammar-EOS id holds the walk only
// at an EOS-admitting state and lands on the stop state, an empty byte
// span dies, and any other token walks its bytes under the marker rule; a
// state outside the table admits nothing at all.
kernel void decode_dfa_chain(
    RICHENGINE_LANE_BUFFER_ARGS(device const short *, table, 0),
    device const uchar *token_bytes [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    device const int *token_offsets
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],
    device const uint *verify_input
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],
    device const uint *dfa_states
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 3)]],
    device uint *row_states
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 4)]],
    RICHENGINE_LANE_BUFFER_ARGS(device const uchar *, sidecar,
                                RICHENGINE_MAXIMUM_BATCH_WIDTH + 5),
    device const uchar *special
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 5)]],
    constant DfaWalkParams &params
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 6)]],
    uint lane [[thread_position_in_grid]]) {
  if (!(params.lane_mask & (1u << lane)))
    return;
  device const short *table =
      dfa_table(RICHENGINE_LANE_VALUES(table), lane);
  const uint states = params.states[lane];
  device const uchar *accepting =
      dfa_accepting_bits(RICHENGINE_LANE_VALUES(sidecar), lane);
  device const uchar *marker =
      dfa_marker_bits(RICHENGINE_LANE_VALUES(sidecar), lane, states);
  device uint *rows = row_states + lane * kDfaRows;
  const uint bound = params.live_rows[lane]
      ? min(params.live_rows[lane], uint(RICHENGINE_TARGET_VERIFY_ROWS))
      : uint(RICHENGINE_TARGET_VERIFY_ROWS);
  uint state = dfa_states[params.state_lanes[lane]];
  rows[0] = state;
  for (uint row = 0; row < bound; ++row) {
    const uint token = verify_input[lane * params.verify_stride + row];
    state = dfa_token_state(table, marker, accepting, token_bytes,
                            token_offsets, special, params.eos_ids[lane],
                            params.eos_count[lane], params.states[lane],
                            state, token);
    rows[row + 1] = state;
  }
}

// One thread per lane, after the unmasked argmax pass: the lane's
// truncation row T — the first proposal row whose byte-walk admission
// died (row_states[row + 2] is the dead sentinel) or whose token is not
// the row's unmasked argmax — capped by the acceptance kernel's proposal
// limit; T = limit means every proposal passed. The GPU forced-span
// prefix's rows skip the argmax check: their tokens are the byte-forced
// continuation, so the emitted token is the proposal whatever the argmax
// says, and the kernel writes it over the row's unmasked argmax so the
// acceptance prefix passes there too.
kernel void decode_dfa_truncate(
    device const uint *row_states [[buffer(0)]],
    device const uint *draft_tokens [[buffer(1)]],
    device uint *target_tokens [[buffer(2)]],
    device uint *trunc_rows [[buffer(3)]],
    constant DfaTruncParams &params [[buffer(4)]],
    uint lane [[thread_position_in_grid]]) {
  if (!(params.lane_mask & (1u << lane)))
    return;
  const uint limit =
      min(params.proposals[lane],
          min(uint(RICHENGINE_DRAFT_PROPOSAL_TOKENS),
              params.verify_stride - 1));
  const uint forced = min(params.forced[lane], limit);
  device const uint *rows = row_states + lane * kDfaRows;
  device const uint *draft =
      draft_tokens + lane * RICHENGINE_DRAFT_PROPOSAL_TOKENS;
  device uint *target = target_tokens + lane * params.verify_stride;
  uint t = limit;
  for (uint row = 0; row < limit; ++row) {
    if (rows[row + 2] == RICHENGINE_DFA_DEAD_STATE) {
      t = row;
      break;
    }
    if (row < forced) {
      target[row] = draft[row];
      continue;
    }
    if (target[row] != draft[row]) {
      t = row;
      break;
    }
  }
  trunc_rows[lane] = t;
}

// One thread per lane, after acceptance: the persistent automaton state
// advances by the tokens the step committed — the anchor plus the retained
// outputs except the last, which is the new pending anchor the next
// round's row-0 mask must admit. A committed grammar-EOS id lands on the
// stop state rather than byte-walking its spelling.
kernel void decode_dfa_advance(
    RICHENGINE_LANE_BUFFER_ARGS(device const short *, table, 0),
    device const uchar *token_bytes [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    device const int *token_offsets
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],
    device const uint *verify_input
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],
    device const uint *output_tokens
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 3)]],
    device const uint *retained
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 4)]],
    device uint *dfa_states
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 5)]],
    RICHENGINE_LANE_BUFFER_ARGS(device const uchar *, sidecar,
                                RICHENGINE_MAXIMUM_BATCH_WIDTH + 6),
    device const uchar *special
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 6)]],
    constant DfaWalkParams &params
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 7)]],
    uint lane [[thread_position_in_grid]]) {
  if (!(params.lane_mask & (1u << lane)))
    return;
  device const short *table =
      dfa_table(RICHENGINE_LANE_VALUES(table), lane);
  const uint states = params.states[lane];
  device const uchar *accepting =
      dfa_accepting_bits(RICHENGINE_LANE_VALUES(sidecar), lane);
  device const uchar *marker =
      dfa_marker_bits(RICHENGINE_LANE_VALUES(sidecar), lane, states);
  const uint state_lane = params.state_lanes[lane];
  uint state = dfa_states[state_lane];
  const uint count = min(retained[lane], params.verify_stride);
  state = dfa_token_state(table, marker, accepting, token_bytes,
                          token_offsets, special, params.eos_ids[lane],
                          params.eos_count[lane], params.states[lane],
                          state, verify_input[lane * params.verify_stride]);
  for (uint row = 0; row + 1 < count; ++row) {
    state = dfa_token_state(
        table, marker, accepting, token_bytes, token_offsets, special,
        params.eos_ids[lane], params.eos_count[lane], params.states[lane],
        state, output_tokens[lane * params.verify_stride + row]);
  }
  dfa_states[state_lane] = state;
}

// One threadgroup per DFA lane, after decode_dfa_advance: the forced byte
// span is the chain of states with exactly one live out-byte, followed from
// the state the new pending anchor leaves — dfa_states holds the pre-anchor
// state, so the kernel first walks the anchor, the last retained output.
// A grammar-EOS anchor lands on the stop state, leaving no span. The bytes
// land in the state lane's DfaForcedSpan for
// decode_dfa_forced_tokens; byte_count of 0 means no span.
kernel void decode_dfa_forced_bytes(
    RICHENGINE_LANE_BUFFER_ARGS(device const short *, table, 0),
    device const uchar *token_bytes [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    device const int *token_offsets
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],
    device const uint *output_tokens
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],
    device const uint *retained
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 3)]],
    device const uint *dfa_states
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 4)]],
    device DfaForcedSpan *forced
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 5)]],
    RICHENGINE_LANE_BUFFER_ARGS(device const uchar *, sidecar,
                                RICHENGINE_MAXIMUM_BATCH_WIDTH + 6),
    device const uchar *special
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 6)]],
    constant DfaWalkParams &params
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 7)]],
    uint lane [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (!(params.lane_mask & (1u << lane)))
    return;
  device const short *table =
      dfa_table(RICHENGINE_LANE_VALUES(table), lane);
  const uint states = params.states[lane];
  device const uchar *accepting =
      dfa_accepting_bits(RICHENGINE_LANE_VALUES(sidecar), lane);
  device const uchar *marker =
      dfa_marker_bits(RICHENGINE_LANE_VALUES(sidecar), lane, states);
  const uint state_lane = params.state_lanes[lane];
  device DfaForcedSpan &span = forced[state_lane];
  device uchar *bytes = reinterpret_cast<device uchar *>(span.bytes);
  threadgroup uint tg_state = 0;
  threadgroup uint tg_base = 0;
  threadgroup uint tg_byte = 0;
  threadgroup uint tg_count = 0;
  threadgroup uint tg_parts[8];
  if (thread_index == 0) {
    const uint count = max(min(retained[lane], params.verify_stride), 1u);
    const uint anchor =
        output_tokens[lane * params.verify_stride + count - 1];
    tg_state = dfa_token_state(
        table, marker, accepting, token_bytes, token_offsets, special,
        params.eos_ids[lane], params.eos_count[lane], states,
        dfa_states[state_lane], anchor);
    tg_base = tg_state;
    tg_count = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  while (tg_count < RICHENGINE_DFA_FORCED_BYTES) {
    const uint q = tg_state;
    if (q == RICHENGINE_DFA_DEAD_STATE || q >= params.states[lane])
      break;
    // The first 256 threads test one out-byte each; every thread sums the
    // eight simdgroup shares, so the chain's break is decided uniformly.
    const uint live =
        thread_index < 256 && table[q * 256 + thread_index] >= 0 ? 1u : 0u;
    const uint part = simd_sum(live);
    if (!simd_lane && simd_group < 8)
      tg_parts[simd_group] = part;
    // A racing write only happens when several bytes are live, and the
    // value is read back only when exactly one is.
    if (live)
      tg_byte = thread_index;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint count = 0;
    for (uint g = 0; g < 8; ++g)
      count += tg_parts[g];
    if (count != 1)
      break;
    if (thread_index == 0) {
      bytes[tg_count] = uchar(tg_byte);
      tg_state = uint(table[q * 256 + tg_byte]);
      ++tg_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (thread_index == 0) {
    span.byte_count = tg_count;
    span.base_state = tg_base;
  }
}

// One threadgroup per DFA lane: greedily tokenizes the lane's forced byte
// span — at each slot the longest vocabulary token whose bytes continue the
// span, lowest id on ties — checking each emitted token still walks live
// from the evolving state under the marker rule. The tokens go to the
// state lane's DfaForcedSpan, and to the dispatch lane's ProposedTokens for
// any same-round reader; the next constrained round's draft stage adopts
// the span from DfaForcedSpan.
kernel void decode_dfa_forced_tokens(
    RICHENGINE_LANE_BUFFER_ARGS(device const short *, table, 0),
    device const uchar *token_bytes [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH)]],
    device const int *token_offsets
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 1)]],
    device DfaForcedSpan *forced
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 2)]],
    device uint *proposed
        [[buffer(RICHENGINE_MAXIMUM_BATCH_WIDTH + 3)]],
    RICHENGINE_LANE_BUFFER_ARGS(device const uchar *, sidecar,
                                RICHENGINE_MAXIMUM_BATCH_WIDTH + 4),
    device const uchar *special
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 4)]],
    constant DfaWalkParams &params
        [[buffer(2 * RICHENGINE_MAXIMUM_BATCH_WIDTH + 5)]],
    uint lane [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  if (!(params.lane_mask & (1u << lane)))
    return;
  device const short *table =
      dfa_table(RICHENGINE_LANE_VALUES(table), lane);
  device const uchar *marker =
      dfa_marker_bits(RICHENGINE_LANE_VALUES(sidecar), lane,
                      params.states[lane]);
  const uint state_lane = params.state_lanes[lane];
  device DfaForcedSpan &span = forced[state_lane];
  device const uchar *bytes =
      reinterpret_cast<device const uchar *>(span.bytes);
  const uint total = min(span.byte_count, uint(RICHENGINE_DFA_FORCED_BYTES));
  threadgroup uint tg_state = 0;
  threadgroup uint tg_offset = 0;
  threadgroup uint tg_count = 0;
  threadgroup uint tg_len = 0;
  threadgroup uint sg_len[32];
  threadgroup uint sg_id[32];
  if (thread_index == 0) {
    tg_state = span.base_state;
    tg_offset = 0;
    tg_count = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A span is the next round's guaranteed proposals, so its slot count is
  // also capped under what the lane may still emit: a span past the budget
  // would overdraw it row by row on auto-accept.
  const uint remaining = params.tokens_left[lane];
  const uint spanCap = min(uint(RICHENGINE_DRAFT_PROPOSAL_TOKENS),
                           remaining == 0xffffffffu
                               ? uint(RICHENGINE_DRAFT_PROPOSAL_TOKENS)
                               : remaining);
  for (uint slot = 0; slot < spanCap; ++slot) {
    const uint offset = tg_offset;
    const uint q = tg_state;
    if (offset >= total || q == RICHENGINE_DFA_DEAD_STATE ||
        q >= params.states[lane])
      break;
    // The slot's token: the longest whose bytes prefix-match the remaining
    // span, ties to the lowest id, so every run tokenizes identically.
    const uint remaining = total - offset;
    uint best_len = 0;
    uint best_id = 0xffffffffu;
    for (uint token = thread_index; token < params.vocabulary;
         token += 1024) {
      const int begin = token_offsets[token];
      const uint len = uint(token_offsets[token + 1] - begin);
      if (!len || len > remaining || len < best_len)
        continue;
      bool prefix = true;
      for (uint i = 0; i < len; ++i)
        prefix = prefix && bytes[offset + i] == token_bytes[begin + i];
      if (prefix && (len > best_len || (len == best_len && token < best_id))) {
        best_len = len;
        best_id = token;
      }
    }
    const uint group_len = simd_max(best_len);
    const uint group_id =
        simd_min(best_len == group_len ? best_id : 0xffffffffu);
    if (!simd_lane) {
      sg_len[simd_group] = group_len;
      sg_id[simd_group] = group_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0) {
      uint len = 0;
      uint id = 0xffffffffu;
      for (uint g = 0; g < 32; ++g) {
        if (sg_len[g] > len || (sg_len[g] == len && sg_id[g] < id)) {
          len = sg_len[g];
          id = sg_id[g];
        }
      }
      // The span's bytes are the automaton's own single-live chain, so the
      // token's walk can only die on a corrupt table or the marker rule;
      // end the span there.
      if (len) {
        const uint next =
            dfa_walk(table, marker, token_bytes, token_offsets,
                     dfa_special(special, id), q, id);
        if (next == RICHENGINE_DFA_DEAD_STATE) {
          len = 0;
        } else {
          span.token_ids[tg_count] = id;
          proposed[lane * RICHENGINE_DRAFT_PROPOSAL_TOKENS + tg_count] = id;
          ++tg_count;
          tg_offset = offset + len;
          tg_state = next;
        }
      }
      tg_len = len;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tg_len)
      break;
  }
  if (thread_index == 0) {
    span.tokens = tg_count;
    span.consumed = tg_offset;
  }
}

// RICHENGINE_GPU_DECODE_GRID: one thread packs decode_dfa_mask's
// MTLDispatchThreadgroupsIndirectArguments — {vocabulary groups, row span,
// lanes} — and consumes each forced-span lane's DfaForcedSpan, which the
// previous round's decode_dfa_forced_* derived on-device. A span lane's
// live rows are its capped span length + 1, the same arithmetic the host
// applies when it consumes the span for the direct dispatch; a lane whose
// span was already cleared falls back to the encoded live_rows snapshot,
// so the indirect launch is byte-identical to the host-computed one.
kernel void decode_dfa_mask_grid(
    device DfaForcedSpan *forced [[buffer(0)]],
    device uint *grid [[buffer(1)]],
    constant DfaMaskGridParams &params [[buffer(2)]]) {
  uint rows = 0;
  for (uint lane = 0; lane < params.lanes; ++lane) {
    uint live = params.live_rows[lane];
    if (params.gpu_span_lanes & (1u << lane)) {
      device DfaForcedSpan &span = forced[params.state_lanes[lane]];
      const uint tokens = span.tokens;
      if (tokens) {
        live = min(tokens,
                   min(uint(RICHENGINE_DRAFT_PROPOSAL_TOKENS),
                       params.maximum_retained[lane] - 1)) +
               1;
      }
      span.tokens = 0;
    }
    rows = max(rows, min(live + 1, kDfaRows));
  }
  grid[0] = params.vocabulary_groups;
  grid[1] = rows;
  grid[2] = params.lanes;
}

// RICHENGINE_DFA_MERGE: one thread per named lane, between the draft pass
// and the verify input of the same command. Applies the state lane's
// pending forced span over the draft's own proposals — the same tokens and
// the same cap the split path's host apply writes after the draft command
// completes — then clears the span so a later round cannot reapply it.
kernel void decode_dfa_span_apply(
    device DfaForcedSpan *forced [[buffer(0)]],
    device uint *proposed [[buffer(1)]],
    constant DfaSpanApplyParams &params [[buffer(2)]],
    uint lane [[thread_position_in_grid]]) {
  if (!(params.lane_mask & (1u << lane)))
    return;
  device DfaForcedSpan &span = forced[params.state_lanes[lane]];
  const uint count =
      min(span.tokens, min(uint(RICHENGINE_DRAFT_PROPOSAL_TOKENS),
                           params.maximum_retained[lane] - 1));
  for (uint i = 0; i < count; ++i)
    proposed[lane * RICHENGINE_DRAFT_PROPOSAL_TOKENS + i] =
        span.token_ids[i];
  span.tokens = 0;
}
