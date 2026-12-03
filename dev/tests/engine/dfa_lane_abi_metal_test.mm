// Width-aware DFA lane ABI correctness: every physical lane receives a
// distinct transition table and accepting/marker/cost sidecar, then the
// chain, mask, advance and forced-span kernels are compared with a host
// oracle. Lanes 4-7 are the width-8 regression surface: an ABI that keeps
// selecting lanes 0-3 fails their mask rows, persistent states and spans.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/Dfa.h"
#include "ops/KernelNames.hpp"
#include "ops/LaneBindings.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using richengine::metal::BufferBinding;
using richengine::metal::BufferStorage;
using richengine::metal::ComputeDispatch;
using richengine::metal::DispatchSize;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::test::require;

constexpr uint32_t kLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
constexpr uint32_t kStates = 5;
constexpr uint32_t kVocabulary = 96;
constexpr uint32_t kEosToken = 72;
constexpr uint32_t kVerifyStride = 4;
constexpr uint32_t kRows = RICHENGINE_TARGET_VERIFY_ROWS + 1;

static_assert(kLanes == 4 || kLanes == 8, "lane ABI test expects width 4 or 8");

struct LaneDfa {
  std::vector<int16_t> table;
  std::vector<uint8_t> accepting;
  std::vector<uint8_t> marker;
  std::vector<int16_t> costs;
};

struct Vocabulary {
  std::vector<uint8_t> bytes;
  std::vector<int32_t> offsets;
  std::vector<uint8_t> special;
};

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, const char *label) {
  return backend.allocateBuffer(bytes, BufferStorage::Shared, label);
}

template <class T> T *contents(const MetalBuffer &buffer) {
  return static_cast<T *>(buffer.contents());
}

void setBit(std::vector<uint8_t> &bits, uint32_t bit) {
  bits[bit >> 3] |= uint8_t{1} << (bit & 7);
}

Vocabulary makeVocabulary() {
  Vocabulary result;
  result.offsets.reserve(kVocabulary + 1);
  result.offsets.push_back(0);
  for (uint32_t token = 0; token < kVocabulary; ++token) {
    if (token < 64) {
      result.bytes.push_back(uint8_t(token));
    } else if (token >= 64 && token < 72) {
      const uint32_t lane = token - 64;
      result.bytes.push_back(uint8_t(32 + lane));
      result.bytes.push_back(uint8_t(48 + lane));
    } else if (token >= 80 && token < 88) {
      result.bytes.push_back(uint8_t(40 + token - 80));
    }
    result.offsets.push_back(static_cast<int32_t>(result.bytes.size()));
  }
  result.special.assign((kVocabulary + 7) / 8, 0);
  for (uint32_t token = 80; token < 88; ++token)
    setBit(result.special, token);
  return result;
}

LaneDfa laneDfa(uint32_t lane) {
  LaneDfa dfa;
  dfa.table.assign(kStates * 256, int16_t{-1});
  const auto edge = [&](uint32_t state, uint32_t byte, uint32_t next) {
    dfa.table[state * 256 + byte] = static_cast<int16_t>(next);
  };
  edge(0, lane, 1);
  edge(1, 16 + lane, 2);
  edge(2, 32 + lane, 3);
  edge(3, 48 + lane, 4);
  // A special-only alternate edge into the same first state. Its byte differs
  // per lane, so a sidecar selected from another lane flips both directions
  // of the marker rule.
  edge(0, 40 + lane, 1);
  // Half the physical lanes carry a genuinely different termination-cost
  // table: a shortcut makes their state-0 bound one while their ordinary
  // chain still costs four bytes. Width 4 therefore checks lanes 2-3 and
  // width 8 checks lanes 2-7 rather than trusting a uniform cost table.
  if (lane >= 2)
    edge(0, 56 + lane, 4);

  dfa.accepting.assign((kStates + 7) / 8, 0);
  setBit(dfa.accepting, 4);
  dfa.marker.assign(kStates * 32, 0);
  setBit(dfa.marker, 0 * 256 + 40 + lane);
  if (lane >= 2)
    dfa.costs = {1, 3, 2, 1, 0};
  else
    dfa.costs = {4, 3, 2, 1, 0};
  return dfa;
}

std::vector<uint8_t> sidecarBytes(const LaneDfa &dfa) {
  std::vector<uint8_t> bytes(richengine_dfa_sidecar_bytes(kStates), 0);
  std::memcpy(bytes.data(), dfa.accepting.data(), dfa.accepting.size());
  std::memcpy(bytes.data() + richengine_dfa_marker_offset(kStates),
              dfa.marker.data(), dfa.marker.size());
  std::memcpy(bytes.data() + richengine_dfa_cost_offset(kStates),
              dfa.costs.data(), dfa.costs.size() * sizeof(int16_t));
  return bytes;
}

std::vector<BufferBinding> bindingsOf(
    const std::vector<MetalBuffer> &buffers) {
  std::vector<BufferBinding> bindings;
  bindings.reserve(buffers.size());
  for (uint32_t index = 0; index < buffers.size(); ++index)
    bindings.push_back({index, buffers[index], true});
  return bindings;
}

void dispatch(MetalBackend &backend, std::string_view kernel,
              const std::vector<MetalBuffer> &buffers, const void *params,
              uint64_t paramsBytes, DispatchSize threadgroups,
              DispatchSize threads = {1, 1, 1}) {
  ComputeDispatch dispatch;
  dispatch.pipelineName = std::string(kernel);
  dispatch.buffers = bindingsOf(buffers);
  dispatch.bytes = {{static_cast<uint32_t>(buffers.size()), params, paramsBytes}};
  dispatch.threadgroups = threadgroups;
  dispatch.threadsPerThreadgroup = threads;
  static_cast<void>(backend.submit(dispatch));
}

bool specialToken(uint32_t token) {
  return token >= 80 && token < 88;
}

bool marked(const LaneDfa &dfa, uint32_t state, uint32_t byte) {
  return (dfa.marker[state * 32 + (byte >> 3)] >> (byte & 7)) & 1;
}

int32_t oracleWalk(const LaneDfa &dfa, const Vocabulary &vocabulary,
                   uint32_t state, uint32_t token) {
  if (token == kEosToken)
    return state < kStates && ((dfa.accepting[state >> 3] >> (state & 7)) & 1)
               ? int32_t{kStates}
               : -1;
  if (state >= kStates ||
      vocabulary.offsets[token] == vocabulary.offsets[token + 1])
    return -1;
  const bool special = specialToken(token);
  bool tookMarked = false;
  for (int32_t offset = vocabulary.offsets[token];
       offset < vocabulary.offsets[token + 1]; ++offset) {
    const uint32_t byte = vocabulary.bytes[offset];
    if (marked(dfa, state, byte)) {
      if (!special)
        return -1;
      tookMarked = true;
    }
    const int16_t next = dfa.table[state * 256 + byte];
    if (next < 0)
      return -1;
    state = static_cast<uint32_t>(next);
  }
  if (special && !tookMarked)
    return -1;
  return static_cast<int32_t>(state);
}

uint32_t rowBudget(uint32_t remaining, uint32_t row) {
  if (remaining == 0xffffffffu || !row)
    return remaining;
  return remaining > row - 1 ? remaining - (row - 1) : 0;
}

int32_t oracleMaskNext(const LaneDfa &dfa, const Vocabulary &vocabulary,
                       uint32_t start, uint32_t row, uint32_t remaining,
                       uint32_t token) {
  if (start >= kStates)
    return -1;
  const uint32_t budget = rowBudget(remaining, row);
  const bool gated = budget >= 1 + static_cast<uint32_t>(dfa.costs[start]);
  int32_t next = oracleWalk(dfa, vocabulary, start, token);
  if (token != kEosToken && gated && next >= 0 &&
      budget < 1 + static_cast<uint32_t>(dfa.costs[next]))
    next = -1;
  return next;
}

struct Fixture {
  explicit Fixture(MetalBackend &backend) : vocabulary(makeVocabulary()) {
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      lanes[lane] = laneDfa(lane);
      tables[lane] = shared(backend, lanes[lane].table.size() * sizeof(int16_t),
                            "dfa-lane-table");
      std::memcpy(tables[lane].contents(), lanes[lane].table.data(),
                  lanes[lane].table.size() * sizeof(int16_t));
      const std::vector<uint8_t> sidecar = sidecarBytes(lanes[lane]);
      sidecars[lane] = shared(backend, sidecar.size(), "dfa-lane-sidecar");
      std::memcpy(sidecars[lane].contents(), sidecar.data(), sidecar.size());
    }
    tokenBytes = shared(backend, vocabulary.bytes.size(), "dfa-token-bytes");
    tokenOffsets = shared(backend, vocabulary.offsets.size() * sizeof(int32_t),
                          "dfa-token-offsets");
    special = shared(backend, vocabulary.special.size(), "dfa-token-special");
    std::memcpy(tokenBytes.contents(), vocabulary.bytes.data(),
                vocabulary.bytes.size());
    std::memcpy(tokenOffsets.contents(), vocabulary.offsets.data(),
                vocabulary.offsets.size() * sizeof(int32_t));
    std::memcpy(special.contents(), vocabulary.special.data(),
                vocabulary.special.size());
  }

  Vocabulary vocabulary;
  std::array<LaneDfa, kLanes> lanes;
  std::array<MetalBuffer, kLanes> tables;
  std::array<MetalBuffer, kLanes> sidecars;
  MetalBuffer tokenBytes;
  MetalBuffer tokenOffsets;
  MetalBuffer special;
};

DfaWalkParams walkParams() {
  DfaWalkParams params{};
  params.verify_stride = kVerifyStride;
  params.lane_mask = (uint32_t{1} << kLanes) - 1;
  params.vocabulary = kVocabulary;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    params.tokens_left[lane] = 0xffffffffu;
    params.states[lane] = kStates;
    params.state_lanes[lane] = lane;
    params.live_rows[lane] = kVerifyStride;
    params.eos_count[lane] = 1;
    params.eos_ids[lane][0] = kEosToken;
  }
  return params;
}

void appendSharedWalkBuffers(std::vector<MetalBuffer> &bindings,
                             const Fixture &fixture,
                             const MetalBuffer &verifyInput,
                             const MetalBuffer &outputTokens,
                             const MetalBuffer &retained,
                             const MetalBuffer &dfaStates) {
  bindings.insert(bindings.end(), {fixture.tokenBytes, fixture.tokenOffsets,
                                   verifyInput, outputTokens, retained,
                                   dfaStates});
}

void testChain(MetalBackend &backend, const Fixture &fixture) {
  MetalBuffer verifyInput = shared(
      backend, kLanes * kVerifyStride * sizeof(uint32_t), "dfa-chain-input");
  MetalBuffer dfaStates =
      shared(backend, kLanes * sizeof(uint32_t), "dfa-chain-states");
  MetalBuffer rowStates = shared(
      backend, kLanes * kRows * sizeof(uint32_t), "dfa-chain-rows");
  auto *input = contents<uint32_t>(verifyInput);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    input[lane * kVerifyStride + 0] = lane;
    input[lane * kVerifyStride + 1] = 16 + lane;
    input[lane * kVerifyStride + 2] = 32 + lane;
    input[lane * kVerifyStride + 3] = 48 + lane;
  }
  std::memset(dfaStates.contents(), 0, dfaStates.sizeBytes());
  std::memset(rowStates.contents(), 0xAA, rowStates.sizeBytes());

  DfaWalkParams params = walkParams();
  std::vector<MetalBuffer> bindings;
  richengine::ops::appendLaneBindings(bindings, fixture.tables);
  bindings.insert(bindings.end(), {
      fixture.tokenBytes, fixture.tokenOffsets, verifyInput, dfaStates,
      rowStates});
  richengine::ops::appendLaneBindings(bindings, fixture.sidecars);
  bindings.push_back(fixture.special);
  dispatch(backend, richengine::ops::kDecodeDfaChain, bindings, &params,
           sizeof(params), {kLanes, 1, 1});

  const auto *rows = contents<uint32_t>(rowStates);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    for (uint32_t row = 0; row <= kVerifyStride; ++row) {
      require(rows[lane * kRows + row] == row,
              "dfa chain row state mismatch");
    }
  }
}

void testMask(MetalBackend &backend, const Fixture &fixture) {
  MetalBuffer rowStates = shared(
      backend, kLanes * kRows * sizeof(uint32_t), "dfa-mask-rows");
  MetalBuffer nextStates = shared(
      backend, uint64_t{kLanes} * kRows * kVocabulary * sizeof(int16_t),
      "dfa-mask-next");
  MetalBuffer trunc = shared(backend, kLanes * sizeof(uint32_t), "dfa-mask-trunc");
  auto *rows = contents<uint32_t>(rowStates);
  std::memset(rows, 0xFF, rowStates.sizeBytes());
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    rows[lane * kRows] = 0;
    rows[lane * kRows + 1] = 4;
  }
  std::memset(nextStates.contents(), 0x55, nextStates.sizeBytes());
  std::memset(trunc.contents(), 0, trunc.sizeBytes());

  DfaMaskParams params{};
  params.vocabulary = kVocabulary;
  params.rows = 2;
  params.lane_mask = (uint32_t{1} << kLanes) - 1;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    params.tokens_left[lane] = 2;
    params.eos_count[lane] = 1;
    params.eos_ids[lane][0] = kEosToken;
    params.states[lane] = kStates;
    params.live_rows[lane] = 2;
  }
  std::vector<MetalBuffer> bindings;
  richengine::ops::appendLaneBindings(bindings, fixture.tables);
  richengine::ops::appendLaneBindings(bindings, fixture.sidecars);
  bindings.insert(bindings.end(), {fixture.tokenBytes, fixture.tokenOffsets,
                                   rowStates, nextStates, trunc,
                                   fixture.special});
  dispatch(backend, richengine::ops::kDecodeDfaMask, bindings, &params,
           sizeof(params), {1, 2, kLanes}, {256, 1, 1});

  const auto *next = contents<int16_t>(nextStates);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    for (uint32_t row = 0; row < 2; ++row) {
      const uint32_t start = rows[lane * kRows + row];
      for (uint32_t token = 0; token < kVocabulary; ++token) {
        const int32_t expected = oracleMaskNext(
            fixture.lanes[lane], fixture.vocabulary, start, row, 2, token);
        const size_t index =
            (size_t{lane} * kRows + row) * kVocabulary + token;
        require(next[index] == expected,
                "dfa mask next-state mismatch");
      }
    }
  }
}

void testAdvanceAndForced(MetalBackend &backend, const Fixture &fixture) {
  MetalBuffer verifyInput = shared(
      backend, kLanes * kVerifyStride * sizeof(uint32_t), "dfa-advance-input");
  MetalBuffer outputTokens = shared(
      backend, kLanes * kVerifyStride * sizeof(uint32_t), "dfa-advance-output");
  MetalBuffer retained =
      shared(backend, kLanes * sizeof(uint32_t), "dfa-advance-retained");
  MetalBuffer dfaStates =
      shared(backend, kLanes * sizeof(uint32_t), "dfa-advance-states");
  MetalBuffer forced = shared(
      backend, kLanes * sizeof(DfaForcedSpan), "dfa-forced-spans");
  MetalBuffer proposed = shared(
      backend, kLanes * RICHENGINE_DRAFT_PROPOSAL_TOKENS * sizeof(uint32_t),
      "dfa-forced-proposed");

  auto *input = contents<uint32_t>(verifyInput);
  auto *output = contents<uint32_t>(outputTokens);
  auto *kept = contents<uint32_t>(retained);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    input[lane * kVerifyStride] = lane;
    output[lane * kVerifyStride] = 16 + lane;
    kept[lane] = 1;
  }
  std::memset(dfaStates.contents(), 0, dfaStates.sizeBytes());
  std::memset(forced.contents(), 0, forced.sizeBytes());
  std::memset(proposed.contents(), 0xAA, proposed.sizeBytes());

  DfaWalkParams params = walkParams();
  std::vector<MetalBuffer> bindings;
  richengine::ops::appendLaneBindings(bindings, fixture.tables);
  appendSharedWalkBuffers(bindings, fixture, verifyInput, outputTokens,
                          retained, dfaStates);
  richengine::ops::appendLaneBindings(bindings, fixture.sidecars);
  bindings.push_back(fixture.special);
  dispatch(backend, richengine::ops::kDecodeDfaAdvance, bindings, &params,
           sizeof(params), {kLanes, 1, 1});
  const auto *states = contents<uint32_t>(dfaStates);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    require(states[lane] == 1, "dfa advance persistent state mismatch");

  std::vector<MetalBuffer> byteBindings;
  richengine::ops::appendLaneBindings(byteBindings, fixture.tables);
  byteBindings.insert(byteBindings.end(), {
      fixture.tokenBytes, fixture.tokenOffsets, outputTokens, retained,
      dfaStates, forced});
  richengine::ops::appendLaneBindings(byteBindings, fixture.sidecars);
  byteBindings.push_back(fixture.special);
  dispatch(backend, richengine::ops::kDecodeDfaForcedBytes, byteBindings,
           &params, sizeof(params), {kLanes, 1, 1}, {1024, 1, 1});

  const auto *spans = contents<DfaForcedSpan>(forced);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    require(spans[lane].base_state == 2, "dfa forced base state mismatch");
    require(spans[lane].byte_count == 2, "dfa forced byte count mismatch");
    const auto *bytes = reinterpret_cast<const uint8_t *>(spans[lane].bytes);
    require(bytes[0] == 32 + lane && bytes[1] == 48 + lane,
            "dfa forced bytes mismatch");
  }

  std::vector<MetalBuffer> tokenBindings;
  richengine::ops::appendLaneBindings(tokenBindings, fixture.tables);
  tokenBindings.insert(tokenBindings.end(), {fixture.tokenBytes,
                                             fixture.tokenOffsets, forced,
                                             proposed});
  richengine::ops::appendLaneBindings(tokenBindings, fixture.sidecars);
  tokenBindings.push_back(fixture.special);
  dispatch(backend, richengine::ops::kDecodeDfaForcedTokens, tokenBindings,
           &params, sizeof(params), {kLanes, 1, 1}, {1024, 1, 1});

  const auto *proposals = contents<uint32_t>(proposed);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    require(spans[lane].tokens == 1, "dfa forced token count mismatch");
    require(spans[lane].consumed == 2, "dfa forced consumed mismatch");
    require(spans[lane].token_ids[0] == 64 + lane,
            "dfa forced span token mismatch");
    require(proposals[lane * RICHENGINE_DRAFT_PROPOSAL_TOKENS] == 64 + lane,
            "dfa forced proposal mismatch");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: dfa-lane-abi METALLIB");
    MetalBackend backend(argv[1]);
    Fixture fixture(backend);
    testChain(backend, fixture);
    testMask(backend, fixture);
    testAdvanceAndForced(backend, fixture);
    std::cout << "dfa_lane_abi_metal_test(width=" << kLanes << "): PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "dfa_lane_abi_metal_test(width=" << kLanes
              << "): FAIL: " << error.what() << '\n';
    return 1;
  }
}
