// Width-aware lane ABI correctness of the MTP/NMTP draft ring bindings and
// the LFM conv state lanes: every physical lane's per-lane buffers carry
// distinct sentinel rows, then the kernels' outputs are checked against a
// host oracle. Lanes 4-7 are the width-8 regression surface: an ABI that
// keeps selecting lanes 0-3 writes their rows into the wrong ring or state
// buffer and every check below fails. The conv half drives ops::LfmConv so
// the host binding construction is covered with the kernel selection.
#include "TestChecks.hpp"
#include "metal/MetalBackend.hpp"
#include "metal/abi/LfmConv.h"
#include "metal/abi/Mtp.h"
#include "metal/abi/Nmtp.h"
#include "ops/LfmConv.hpp"
#include "ops/LaneBindings.hpp"
#include "tuning/LinearNumerics.hpp"

#import <Foundation/Foundation.h>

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
using richengine::metal::CommandGraph;
using richengine::metal::ComputeDispatch;
using richengine::metal::DispatchSize;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::ops::tuning::bf16ToFloat;
using richengine::ops::tuning::floatToBf16;
using richengine::test::require;

constexpr uint32_t kLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
static_assert(kLanes == 4 || kLanes == 8, "lane ABI test expects width 4 or 8");

MetalBuffer shared(MetalBackend &backend, uint64_t bytes, const char *label) {
  return backend.allocateBuffer(bytes, BufferStorage::Shared, label);
}

template <class T> T *contents(const MetalBuffer &buffer) {
  return static_cast<T *>(buffer.contents());
}

std::vector<BufferBinding> bindingsOf(
    const std::vector<MetalBuffer> &buffers) {
  std::vector<BufferBinding> bindings;
  bindings.reserve(buffers.size());
  for (uint32_t index = 0; index < buffers.size(); ++index)
    bindings.push_back({index, buffers[index], true});
  return bindings;
}

// Raw kernel dispatch with the parameter record bound right after the last
// buffer — every lane-ABI kernel's parameter index is its buffer count.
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

// The ring value layout of the mtp/nmtp stores: head dim d of ring slot
// `slot` sits at (d / 4) * 4 * ring + (d % 4) * ring + slot.
uint32_t ringValueIndex(uint32_t dim, uint32_t slot, uint32_t ring) {
  return (dim / 4) * 4 * ring + (dim % 4) * ring + slot;
}

// ---------------------------------------------------------------------------
// mtp_kv_store / nmtp_kv_store mode 1: the commit rows' ring placement.
// Values are raw copies and checked exactly; keys are normed/rotated in the
// maxwell kernel, so only their placement (written slots nonzero, every
// other slot zero) is checked there — the nemotron store copies keys raw
// and is checked exactly.
// ---------------------------------------------------------------------------

struct KvStoreFixture {
  static constexpr uint32_t kStride = 2;
  static constexpr uint32_t kHeadDim = 128;
  static constexpr uint32_t kRing = 8;
  static constexpr uint32_t kRows = kLanes * kStride;

  std::vector<MetalBuffer> ringKeys;    // one per physical lane
  std::vector<MetalBuffer> ringValues;
  MetalBuffer keys;                     // [rows][headDim] bf16
  MetalBuffer values;
  MetalBuffer retained;
  MetalBuffer positions;

  KvStoreFixture(MetalBackend &backend) {
    keys = shared(backend, kRows * kHeadDim * 2, "lane-kv keys");
    values = shared(backend, kRows * kHeadDim * 2, "lane-kv values");
    retained = shared(backend, kLanes * 4, "lane-kv retained");
    positions = shared(backend, kLanes * 4, "lane-kv positions");
    auto *k = contents<uint16_t>(keys);
    auto *v = contents<uint16_t>(values);
    // Small integers: exact in bf16, distinct per (row, dim).
    for (uint32_t row = 0; row < kRows; ++row)
      for (uint32_t d = 0; d < kHeadDim; ++d) {
        k[row * kHeadDim + d] = floatToBf16(float(1 + (row % 3)));
        v[row * kHeadDim + d] = floatToBf16(float(1 + row * 4 + (d % 4)));
      }
    auto *kept = contents<uint32_t>(retained);
    for (uint32_t lane = 0; lane < kLanes; ++lane) kept[lane] = kStride;
    std::memset(positions.contents(), 0, positions.sizeBytes());
    for (uint32_t lane = 0; lane < kLanes; ++lane) {
      ringKeys.push_back(shared(backend, kRing * kHeadDim * 2, "lane ring keys"));
      ringValues.push_back(shared(backend, kRing * kHeadDim * 2, "lane ring values"));
      std::memset(ringKeys[lane].contents(), 0, ringKeys[lane].sizeBytes());
      std::memset(ringValues[lane].contents(), 0, ringValues[lane].sizeBytes());
    }
  }

  // Lane `lane`'s row `pos` commits slot startPositions[lane] + pos.
  static uint32_t slot(uint32_t lane, uint32_t pos) {
    return (lane + pos) % kRing;
  }
};

void checkValueRings(const KvStoreFixture &fixture, const char *what) {
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const auto *ring = contents<uint16_t>(fixture.ringValues[lane]);
    for (uint32_t pos = 0; pos < KvStoreFixture::kStride; ++pos) {
      const uint32_t row = lane * KvStoreFixture::kStride + pos;
      const uint32_t slot = KvStoreFixture::slot(lane, pos);
      for (uint32_t d = 0; d < KvStoreFixture::kHeadDim; ++d) {
        const uint16_t got = ring[ringValueIndex(d, slot, KvStoreFixture::kRing)];
        const uint16_t expected = floatToBf16(float(1 + row * 4 + (d % 4)));
        require(got == expected, what);
      }
    }
    // Slots no row of this lane commits stay zero.
    for (uint32_t slot = 0; slot < KvStoreFixture::kRing; ++slot) {
      bool committed = false;
      for (uint32_t pos = 0; pos < KvStoreFixture::kStride; ++pos)
        committed |= KvStoreFixture::slot(lane, pos) == slot;
      if (committed) continue;
      for (uint32_t d = 0; d < KvStoreFixture::kHeadDim; ++d)
        require(ring[ringValueIndex(d, slot, KvStoreFixture::kRing)] == 0,
                what);
    }
  }
}

void testMtpKvStore(MetalBackend &backend) {
  KvStoreFixture fixture(backend);
  MtpKvStoreParams params{};
  params.rows = KvStoreFixture::kRows;
  params.lanes = kLanes;
  params.heads = 1;
  params.kvHeads = 1;
  params.headDim = KvStoreFixture::kHeadDim;
  params.rotaryPairs = KvStoreFixture::kHeadDim / 2;
  params.ropeTheta = 10000.0f;
  params.ring = KvStoreFixture::kRing;
  params.mode = 1;
  params.stride = KvStoreFixture::kStride;
  params.rmsEps = 1e-6f;
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    params.startPositions[lane] = lane;

  // outQueries (slot 7) is dead in commit mode; the keys input doubles as
  // the placeholder, the way the production commit binds it. The norms are
  // unit fp32 rows so the normed keys stay exact small values.
  MetalBuffer norm = shared(backend, KvStoreFixture::kHeadDim * 4, "lane-kv norm");
  auto *nw = contents<float>(norm);
  for (uint32_t d = 0; d < KvStoreFixture::kHeadDim; ++d) nw[d] = 1.0f;
  std::vector<MetalBuffer> bindings =
      {fixture.keys, fixture.keys, fixture.values, norm,
       norm, fixture.positions, fixture.retained, fixture.keys};
  richengine::ops::appendLaneBindings(bindings, fixture.ringKeys);
  richengine::ops::appendLaneBindings(bindings, fixture.ringValues);
  dispatch(backend, "mtp_kv_store", bindings, &params, sizeof(params),
           {KvStoreFixture::kRows, 1, 1}, {32, 1, 1});

  checkValueRings(fixture, "mtp kv store value ring mismatch");
  // Key slots the lane commits hold normed+rotated rows (nonzero), every
  // other slot stays zero.
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const auto *ring = contents<uint16_t>(fixture.ringKeys[lane]);
    for (uint32_t slot = 0; slot < KvStoreFixture::kRing; ++slot) {
      bool committed = false;
      for (uint32_t pos = 0; pos < KvStoreFixture::kStride; ++pos)
        committed |= KvStoreFixture::slot(lane, pos) == slot;
      uint32_t nonzero = 0;
      for (uint32_t d = 0; d < KvStoreFixture::kHeadDim; ++d)
        nonzero += ring[slot * KvStoreFixture::kHeadDim + d] != 0;
      if (committed)
        require(nonzero == KvStoreFixture::kHeadDim,
                "mtp kv store key ring slot unwritten");
      else
        require(nonzero == 0, "mtp kv store key ring slot clobbered");
    }
  }
}

void testNmtpKvStore(MetalBackend &backend) {
  KvStoreFixture fixture(backend);
  NmtpKvStoreParams params{};
  params.rows = KvStoreFixture::kRows;
  params.kvHeads = 1;
  params.headDim = KvStoreFixture::kHeadDim;
  params.ring = KvStoreFixture::kRing;
  params.mode = 1;
  params.stride = KvStoreFixture::kStride;
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    params.startPositions[lane] = lane;

  std::vector<MetalBuffer> bindings =
      {fixture.keys, fixture.values, fixture.positions, fixture.retained};
  richengine::ops::appendLaneBindings(bindings, fixture.ringKeys);
  richengine::ops::appendLaneBindings(bindings, fixture.ringValues);
  dispatch(backend, "nmtp_kv_store", bindings, &params, sizeof(params),
           {KvStoreFixture::kRows, 1, 1}, {32, 1, 1});

  checkValueRings(fixture, "nmtp kv store value ring mismatch");
  // NoPE and norm-free: the keys are raw copies of the input rows.
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const auto *ring = contents<uint16_t>(fixture.ringKeys[lane]);
    for (uint32_t pos = 0; pos < KvStoreFixture::kStride; ++pos) {
      const uint32_t row = lane * KvStoreFixture::kStride + pos;
      const uint32_t slot = KvStoreFixture::slot(lane, pos);
      for (uint32_t d = 0; d < KvStoreFixture::kHeadDim; ++d)
        require(ring[slot * KvStoreFixture::kHeadDim + d] ==
                    floatToBf16(float(1 + (row % 3))),
                "nmtp kv store key ring mismatch");
    }
  }
}

// ---------------------------------------------------------------------------
// mtp_attention with one live ring position per lane: the softmax of a
// single score is exactly one, so the output row is the lane ring's slot-0
// value row exactly — a lane misbinding reads another lane's ring.
// ---------------------------------------------------------------------------

void testMtpAttention(MetalBackend &backend) {
  constexpr uint32_t kHeadDim = 128;
  constexpr uint32_t kRing = 8;
  MetalBuffer queries = shared(backend, kLanes * kHeadDim * 2, "lane-attn q");
  MetalBuffer out = shared(backend, kLanes * kHeadDim * 2 + 64, "lane-attn out");
  MetalBuffer positions = shared(backend, kLanes * 4, "lane-attn pos");
  std::vector<MetalBuffer> ringKeys, ringValues;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    ringKeys.push_back(shared(backend, kRing * kHeadDim * 2, "lane-attn rk"));
    ringValues.push_back(shared(backend, kRing * kHeadDim * 2, "lane-attn rv"));
    std::memset(ringKeys[lane].contents(), 0, ringKeys[lane].sizeBytes());
    std::memset(ringValues[lane].contents(), 0, ringValues[lane].sizeBytes());
    auto *v = contents<uint16_t>(ringValues[lane]);
    // Slot 0's row: distinct small integers per (lane, dim).
    for (uint32_t d = 0; d < kHeadDim; ++d)
      v[ringValueIndex(d, 0, kRing)] = floatToBf16(float(1 + lane * 4 + (d % 4)));
  }
  auto *pos = contents<uint32_t>(positions);
  for (uint32_t lane = 0; lane < kLanes; ++lane) pos[lane] = 1;
  std::memset(queries.contents(), 0, queries.sizeBytes());
  std::memset(out.contents(), 0, out.sizeBytes());

  MtpAttentionParams params{};
  params.lanes = 1;
  params.heads = 1;
  params.kvHeads = 1;
  params.headDim = kHeadDim;
  params.ring = kRing;
  params.posStride = 1;
  params.pass = 0;

  std::vector<MetalBuffer> bindings = {queries};
  richengine::ops::appendLaneBindings(bindings, ringKeys);
  richengine::ops::appendLaneBindings(bindings, ringValues);
  bindings.insert(bindings.end(), {positions, out});
  dispatch(backend, "mtp_attention", bindings, &params, sizeof(params),
           {kLanes, 1, 1}, {32, 1, 1});

  const auto *rows = contents<uint16_t>(out);
  for (uint32_t lane = 0; lane < kLanes; ++lane)
    // Dims 0-5 of the batch-1 row are the kernel's RICHENGINE_MTP_DUMP
    // debug scratch, written by every batch's head-0 group.
    for (uint32_t d = 6; d < kHeadDim; ++d)
      require(rows[lane * kHeadDim + d] ==
                  floatToBf16(float(1 + lane * 4 + (d % 4))),
              "mtp attention lane ring mismatch");
}

// ---------------------------------------------------------------------------
// mtp_anchor_commit: a straight per-lane copy of each lane's last retained
// captured row into its own anchor buffer.
// ---------------------------------------------------------------------------

void testMtpAnchorCommit(MetalBackend &backend) {
  constexpr uint32_t kWidth = 64;
  constexpr uint32_t kSourceStride = 3;
  MetalBuffer captured =
      shared(backend, kLanes * kSourceStride * kWidth * 2, "lane-anchor src");
  MetalBuffer retained = shared(backend, kLanes * 4, "lane-anchor retained");
  std::vector<MetalBuffer> anchors;
  auto *src = contents<uint16_t>(captured);
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    for (uint32_t row = 0; row < kSourceStride; ++row)
      for (uint32_t i = 0; i < kWidth; ++i)
        src[(lane * kSourceStride + row) * kWidth + i] =
            floatToBf16(float(1 + lane * 8 + row * 2 + (i % 2)));
    anchors.push_back(shared(backend, kWidth * 2, "lane-anchor dst"));
    std::memset(anchors[lane].contents(), 0, anchors[lane].sizeBytes());
    contents<uint32_t>(retained)[lane] = 2;
  }

  MtpAnchorParams params{};
  params.width = kWidth;
  params.sourceStride = kSourceStride;
  params.lanes = kLanes;
  std::vector<MetalBuffer> bindings = {captured, retained};
  richengine::ops::appendLaneBindings(bindings, anchors);
  dispatch(backend, "mtp_anchor_commit", bindings, &params, sizeof(params),
           {kLanes, 1, 1}, {256, 1, 1});

  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    const auto *dst = contents<uint16_t>(anchors[lane]);
    for (uint32_t i = 0; i < kWidth; ++i)
      require(dst[i] == floatToBf16(float(1 + lane * 8 + 1 * 2 + (i % 2))),
              "mtp anchor commit lane mismatch");
  }
}

// ---------------------------------------------------------------------------
// The LFM conv state lanes through ops::LfmConv: small-integer rows make
// every product and sum exact in fp32 and bf16, so the oracle is exact.
// taps = 3, depth 2, one conv layer.
// ---------------------------------------------------------------------------

struct ConvCase {
  uint32_t dimension;
  uint32_t rows;
};

void runConvCase(MetalBackend &backend, ConvCase config) {
  constexpr uint32_t kTaps = 3;
  constexpr uint32_t kDepth = kTaps - 1;
  const uint32_t dim = config.dimension;
  const uint32_t rows = config.rows;
  const uint32_t lanes = kLanes;
  const uint64_t stateLayerBytes = uint64_t{kDepth} * dim * 2;

  auto alloc = [&](uint64_t bytes, const char *label) {
    return shared(backend, bytes, label);
  };
  MetalBuffer packed = alloc(uint64_t{lanes} * rows * 3 * dim * 2, "conv packed");
  MetalBuffer weights = alloc(uint64_t{dim} * kTaps * 2, "conv weights");
  MetalBuffer mixed = alloc(uint64_t{lanes} * rows * dim * 2, "conv mixed");
  MetalBuffer output = alloc(uint64_t{lanes} * rows * dim * 2, "conv output");
  MetalBuffer retained = alloc(lanes * 4, "conv retained");
  std::array<MetalBuffer, kLanes> current, next;
  for (uint32_t lane = 0; lane < kLanes; ++lane) {
    current[lane] = alloc(stateLayerBytes, "conv current");
    next[lane] = alloc(stateLayerBytes, "conv next");
    std::memset(next[lane].contents(), 0, stateLayerBytes);
  }

  // Small integers, distinct per lane: B and x in [1, 3], C in [1, 2],
  // weights in [1, 2] — every conv sum stays far inside bf16's exact range.
  auto *p = contents<uint16_t>(packed);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t d = 0; d < dim; ++d) {
        const uint64_t base = (uint64_t{lane} * rows + row) * 3 * dim;
        p[base + d] = floatToBf16(float(1 + (lane + row + d) % 2));         // B
        p[base + dim + d] = floatToBf16(float(1 + (lane + d) % 2));         // C
        p[base + 2 * dim + d] = floatToBf16(float(1 + (row + d) % 2));      // x
      }
  auto *w = contents<uint16_t>(weights);
  for (uint32_t d = 0; d < dim; ++d)
    for (uint32_t tap = 0; tap < kTaps; ++tap)
      w[d * kTaps + tap] = floatToBf16(float(1 + (d + tap) % 2));
  std::vector<std::vector<uint16_t>> stateRows(lanes);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    stateRows[lane].assign(kDepth * dim, 0);
    auto *st = contents<uint16_t>(current[lane]);
    for (uint32_t i = 0; i < kDepth * dim; ++i) {
      // The FIFO's carried bx rows, distinct per lane.
      const uint16_t value = floatToBf16(float(2 + lane * 4 + (i % 3)));
      st[i] = value;
      stateRows[lane][i] = value;
    }
    contents<uint32_t>(retained)[lane] = 1 + lane % rows;
  }
  std::memset(mixed.contents(), 0, mixed.sizeBytes());
  std::memset(output.contents(), 0, output.sizeBytes());

  richengine::ops::LfmConvShape shape{};
  shape.dimension = dim;
  shape.taps = kTaps;
  shape.packedWidth = 3 * dim;

  CommandGraph verify;
  richengine::ops::LfmConvVerifyBuffers verifyBuffers{};
  verifyBuffers.packed = packed;
  verifyBuffers.weights = weights;
  verifyBuffers.currentStates = current;
  verifyBuffers.mixed = mixed;
  verifyBuffers.output = output;
  static_cast<void>(richengine::ops::LfmConv::addVerify(
      verify, verifyBuffers, shape, lanes, rows, 0, stateLayerBytes,
      richengine::ops::LinearInput::Plain, false));
  static_cast<void>(backend.submitCommand(verify.dispatches()));

  // Host oracle: bx = b*x, conv = sum_tap w . source, output = c*conv —
  // every value an exact small integer.
  const auto bxOf = [&](uint32_t lane, uint32_t row, uint32_t d) {
    return float(1 + (lane + row + d) % 2) * float(1 + (row + d) % 2);
  };
  const auto *outRows = contents<uint16_t>(output);
  const auto *mixedRows = contents<uint16_t>(mixed);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t row = 0; row < rows; ++row)
      for (uint32_t d = 0; d < dim; ++d) {
        float conv = 0.0f;
        for (uint32_t tap = 0; tap < kTaps; ++tap) {
          const int position = int(row) + int(tap) - int(kDepth);
          const float weight = float(1 + (d + tap) % 2);
          float source;
          if (position < 0)
            source = bf16ToFloat(
                stateRows[lane][uint32_t(position + int(kDepth)) * dim + d]);
          else
            source = bxOf(lane, uint32_t(position), d);
          conv += weight * source;
        }
        const float c = float(1 + (lane + d) % 2);
        const uint64_t index = (uint64_t{lane} * rows + row) * dim + d;
        require(bf16ToFloat(outRows[index]) == c * conv,
                "conv verify output lane mismatch");
        require(bf16ToFloat(mixedRows[index]) == bxOf(lane, row, d),
                "conv verify mixed lane mismatch");
      }

  // The commit: each lane's new FIFO is the last depth elements of its
  // retained stream [state | bx].
  CommandGraph commit;
  richengine::ops::LfmConvCommitBuffers commitBuffers{};
  commitBuffers.mixed = mixed;
  commitBuffers.retainedCounts = retained;
  commitBuffers.currentStates = current;
  commitBuffers.nextStates = next;
  richengine::ops::LfmConv::addCommit(commit, commitBuffers, shape, lanes,
                                      rows, 0, stateLayerBytes, 1,
                                      uint64_t{lanes} * rows * dim * 2, false);
  static_cast<void>(backend.submitCommand(commit.dispatches()));

  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const uint32_t kept = 1 + lane % rows;
    const auto *fifo = contents<uint16_t>(next[lane]);
    for (uint32_t wpos = 0; wpos < kDepth; ++wpos)
      for (uint32_t d = 0; d < dim; ++d) {
        const uint32_t index = kept + wpos;
        float expected;
        if (index < kDepth)
          expected = bf16ToFloat(stateRows[lane][index * dim + d]);
        else
          expected = bxOf(lane, index - kDepth, d);
        require(bf16ToFloat(fifo[wpos * dim + d]) == expected,
                "conv commit fifo lane mismatch");
      }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("usage: lane-bindings METALLIB");
    MetalBackend backend(argv[1]);
    testMtpKvStore(backend);
    testNmtpKvStore(backend);
    testMtpAttention(backend);
    testMtpAnchorCommit(backend);
    runConvCase(backend, {8, 4});    // scalar verify, v4 commit
    runConvCase(backend, {128, 4});  // the v4 verify tile
    std::cout << "lane_bindings_metal_test(width=" << kLanes << "): PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "lane_bindings_metal_test(width=" << kLanes
              << "): FAIL: " << error.what() << '\n';
    return 1;
  }
}
