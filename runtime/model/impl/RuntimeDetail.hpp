#pragma once

// Runtime implementation details shared across Runtime.mm, RuntimeEncode.mm
// and RuntimeNgram.mm: the opt-in state-hash diagnostic, the deferred batch
// ticket and the prefill step's tensor views. Extracted from RuntimeImpl.hpp
// verbatim; namespace detail is preserved so no reference changes.

#include "model/Runtime.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/TargetModel.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/PagedKv.hpp"

#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace richengine::model {
namespace detail {

// xxHash64, used only by the opt-in RICHENGINE_STATE_HASH diagnostic. The
// state regions are large (qwen4exp's recurrent cells are tens of megabytes),
// so the byte-at-a-time FNV probes elsewhere in this file are too slow here.
inline uint64_t stateHashRotl(uint64_t value, uint32_t bits) noexcept {
  return (value << bits) | (value >> (64 - bits));
}

inline uint64_t stateHashRead64(const uint8_t *at) noexcept {
  uint64_t value;
  std::memcpy(&value, at, sizeof(value));
  return value;
}

inline uint32_t stateHashRead32(const uint8_t *at) noexcept {
  uint32_t value;
  std::memcpy(&value, at, sizeof(value));
  return value;
}

inline uint64_t stateHashRound(uint64_t accumulator, uint64_t input) noexcept {
  constexpr uint64_t prime1 = 11400714785074694791ull;
  constexpr uint64_t prime2 = 14029467366897019727ull;
  accumulator += input * prime2;
  accumulator = stateHashRotl(accumulator, 31);
  return accumulator * prime1;
}

inline uint64_t stateHashMerge(uint64_t hash, uint64_t value) noexcept {
  constexpr uint64_t prime1 = 11400714785074694791ull;
  constexpr uint64_t prime4 = 9650029242287828579ull;
  hash ^= stateHashRound(0, value);
  return hash * prime1 + prime4;
}

inline uint64_t stateHash64(const void *data, size_t bytes,
                            uint64_t seed = 0) noexcept {
  if (!data)
    return bytes ? 0 : 0x9e3779b97f4a7c15ull;
  constexpr uint64_t prime1 = 11400714785074694791ull;
  constexpr uint64_t prime2 = 14029467366897019727ull;
  constexpr uint64_t prime3 = 1609587929392839161ull;
  constexpr uint64_t prime4 = 9650029242287828579ull;
  constexpr uint64_t prime5 = 2870177450012600261ull;
  const auto *at = static_cast<const uint8_t *>(data);
  const auto *const end = at + bytes;
  uint64_t hash;
  if (bytes >= 32) {
    uint64_t v1 = seed + prime1 + prime2;
    uint64_t v2 = seed + prime2;
    uint64_t v3 = seed;
    uint64_t v4 = seed - prime1;
    do {
      v1 = stateHashRound(v1, stateHashRead64(at));
      at += 8;
      v2 = stateHashRound(v2, stateHashRead64(at));
      at += 8;
      v3 = stateHashRound(v3, stateHashRead64(at));
      at += 8;
      v4 = stateHashRound(v4, stateHashRead64(at));
      at += 8;
    } while (end - at >= 32);
    hash = stateHashRotl(v1, 1) + stateHashRotl(v2, 7) +
           stateHashRotl(v3, 12) + stateHashRotl(v4, 18);
    hash = stateHashMerge(hash, v1);
    hash = stateHashMerge(hash, v2);
    hash = stateHashMerge(hash, v3);
    hash = stateHashMerge(hash, v4);
  } else {
    hash = seed + prime5;
  }
  hash += bytes;
  while (end - at >= 8) {
    uint64_t lane = stateHashRead64(at) * prime2;
    lane = stateHashRotl(lane, 31) * prime1;
    hash ^= lane;
    hash = stateHashRotl(hash, 27) * prime1 + prime4;
    at += 8;
  }
  if (end - at >= 4) {
    hash ^= uint64_t{stateHashRead32(at)} * prime1;
    hash = stateHashRotl(hash, 23) * prime2 + prime3;
    at += 4;
  }
  while (at != end) {
    hash ^= uint64_t{*at++} * prime5;
    hash = stateHashRotl(hash, 11) * prime1;
  }
  hash ^= hash >> 33;
  hash *= prime2;
  hash ^= hash >> 29;
  hash *= prime3;
  hash ^= hash >> 32;
  return hash;
}

inline uint64_t stateHashCombine(uint64_t combined, uint64_t part) noexcept {
  return combined ^ (part + 0x9e3779b97f4a7c15ull + (combined << 6) +
                     (combined >> 2));
}

inline void stateHashPrefixedRows(uint64_t &hash, std::span<std::byte> bytes,
                                  uint64_t rows, uint64_t rowStride,
                                  uint64_t prefixBytes) noexcept {
  if (!rows || !rowStride || !prefixBytes)
    return;
  if (rowStride > bytes.size() || rows > bytes.size() / rowStride ||
      prefixBytes > rowStride)
    return;
  for (uint64_t row = 0; row < rows; ++row) {
    hash = stateHashCombine(
        hash, stateHash64(bytes.data() + row * rowStride, prefixBytes));
  }
}

struct KvStateHashes final {
  uint64_t table = 0;
  uint64_t valid = 0;
  uint64_t full = 0;
  uint64_t indexValid = 0;
  uint64_t indexFull = 0;
  uint32_t pages = 0;
};

// Hash the pages a committed length can read two ways: only their valid
// token prefix, and their whole page bytes. A valid/full split separates real
// attention-input corruption from stale bytes beyond the open tail.
inline KvStateHashes hashKvState(kv::PageStorage &pages,
                                 std::span<const uint32_t> table,
                                 uint64_t committedTokens) noexcept {
  KvStateHashes result;
  const uint64_t used64 =
      (committedTokens + kv::kPageTokens - 1) / kv::kPageTokens;
  const size_t used = static_cast<size_t>(
      std::min<uint64_t>(used64, table.size()));
  result.pages = static_cast<uint32_t>(used);
  for (size_t pageIndex = 0; pageIndex < used; ++pageIndex)
    result.table = stateHashCombine(
        result.table, stateHash64(&table[pageIndex], sizeof(uint32_t)));
  const kv::Layout layout = pages.layout();
  for (size_t pageIndex = 0; pageIndex < used; ++pageIndex) {
    const uint64_t begin = uint64_t{pageIndex} * kv::kPageTokens;
    const uint64_t valid64 =
        committedTokens > begin ? committedTokens - begin : 0;
    const uint32_t validTokens = static_cast<uint32_t>(
        std::min<uint64_t>(valid64, kv::kPageTokens));
    std::vector<std::span<std::byte>> spans;
    std::vector<std::span<std::byte>> indexSpans;
    try {
      spans = pages.spans(table[pageIndex]);
      indexSpans = pages.indexSpans(table[pageIndex]);
    } catch (...) {
      continue;
    }
    size_t cursor = 0;
    for (uint32_t layer = 0; layer < layout.attentionLayers; ++layer) {
      const uint64_t dataBytes = layout.dataBytesPerLayerPageAt(layer);
      const uint64_t scaleBytes = layout.scaleBytesPerLayerPageAt(layer);
      const uint32_t heads = layout.kvHeadsAt(layer);
      const uint32_t dimension = layout.headDimensionAt(layer);
      for (uint32_t tensor = RICHENGINE_KV_KEYS;
           tensor <= RICHENGINE_KV_VALUE_SCALES; ++tensor) {
        const uint64_t tensorBytes =
            tensor % 2 ? scaleBytes : dataBytes;
        if (!tensorBytes)
          continue;
        if (cursor >= spans.size())
          return result;
        const std::span<std::byte> span = spans[cursor++];
        result.full = stateHashCombine(
            result.full, stateHash64(span.data(), span.size()));
        if (!validTokens)
          continue;
        if (tensor % 2) {
          const uint64_t rowStride = heads ? tensorBytes / heads : 0;
          stateHashPrefixedRows(result.valid, span, heads, rowStride,
                                uint64_t{validTokens} * sizeof(float));
        } else {
          const bool tokenMajor =
              tensor == RICHENGINE_KV_KEYS || layout.valuesTokenMajor;
          const uint64_t rows =
              tokenMajor ? heads : uint64_t{heads} * dimension;
          const uint64_t rowStride = rows ? tensorBytes / rows : 0;
          const uint64_t prefix =
              (uint64_t{validTokens} * rowStride + kv::kPageTokens - 1) /
              kv::kPageTokens;
          stateHashPrefixedRows(result.valid, span, rows, rowStride, prefix);
        }
      }
    }
    for (std::span<std::byte> span : indexSpans) {
      result.indexFull = stateHashCombine(
          result.indexFull, stateHash64(span.data(), span.size()));
      if (!validTokens || !layout.indexDimension)
        continue;
      const uint64_t rows =
          layout.indexPerToken
              ? validTokens
              : validTokens / RICHENGINE_ATTENTION_BLOCK_TOKENS;
      const uint64_t bytes = rows * layout.indexDimension * sizeof(uint16_t);
      if (bytes <= span.size())
        result.indexValid = stateHashCombine(
            result.indexValid, stateHash64(span.data(), bytes));
    }
  }
  return result;
}

// A batch ticket whose completion runs on wait(): the deferred tickets
// Runtime::Impl returns across Runtime.mm, RuntimeEncode.mm and
// RuntimeNgram.mm.
class DeferredMetalTicket final : public ModelBatchTicket {
public:
  // Runs once the command has completed, and may add work of its own to its
  // timing, as a rerun of the command does.
  using Completion = std::function<std::vector<ModelStepResult>(metal::CommandTiming &)>;

  DeferredMetalTicket(metal::CommandTicket ticket, Completion completion,
                      bool representativePrefillTiming = true)
      : ticket_(std::move(ticket)), completion_(std::move(completion)),
        representativePrefillTiming_(representativePrefillTiming) {}

  bool ready() const noexcept override { return ticket_.ready(); }

  std::vector<ModelStepResult> wait() override {
    if (!completion_) {
      throw std::logic_error("Metal ticket was already consumed");
    }
    metal::CommandTiming timing = ticket_.wait();
    const double commandSeconds = timing.wallSeconds;
    Completion completion = std::move(completion_);
    std::vector<ModelStepResult> results = completion(timing);
    wallMilliseconds_ = timing.wallSeconds * 1000.0;
    // Work the completion added takes wall time, but is no sample of the
    // command's rows.
    if (timing.wallSeconds != commandSeconds)
      representativePrefillTiming_ = false;
    return results;
  }

  double wallMilliseconds() const noexcept override {
    return wallMilliseconds_;
  }
  bool prefillTimingIsRepresentative() const noexcept override {
    return representativePrefillTiming_;
  }

private:
  metal::CommandTicket ticket_;
  Completion completion_;
  double wallMilliseconds_ = 0.0;
  bool representativePrefillTiming_;
};

// Step `step`'s views of an arena's tensors as that step's prefill reads
// them: each step's own of the step tensors (prefillStepTensor), the
// shared ones' whole buffers.
inline TargetModelPrefillBuffers prefillBuffers(const PrefillArena &arena,
                                                uint32_t step) {
  auto p = [&](PrefillTensor tensor) { return arena.get(tensor, step); };
  TargetModelPrefillBuffers buffers;
  // Prefill plans read plain bf16 rows; the input and sums slots hold a
  // GGUF chunk's packed plane and exponent bytes (ops::LinearGguf.cpp).
  buffers.linearScratch = {.input = p(PrefillTensor::LinearPacked),
                           .sums = p(PrefillTensor::LinearExponents),
                           .partials = p(PrefillTensor::LinearPartials),
                           .counters = p(PrefillTensor::LinearCounters),
                           .rotated = p(PrefillTensor::LinearRotated),
                           .i8codes = p(PrefillTensor::I8Codes),
                           .i8codesLo = p(PrefillTensor::I8CodesLo),
                           .i8params = p(PrefillTensor::I8Params),
                           .i8paramsLo = p(PrefillTensor::I8ParamsLo)};
  buffers.hidden = {p(PrefillTensor::Hidden0), p(PrefillTensor::Hidden1)};
  buffers.normalized = p(PrefillTensor::Normalized);
  buffers.captured = p(PrefillTensor::Captured);
  buffers.gdnPacked = p(PrefillTensor::GdnPacked);
  buffers.gdnQueries = p(PrefillTensor::GdnQueries);
  buffers.gdnKeys = p(PrefillTensor::GdnKeys);
  buffers.gdnValues = p(PrefillTensor::GdnValues);
  buffers.gdnDecay = p(PrefillTensor::GdnDecay);
  buffers.gdnBeta = p(PrefillTensor::GdnBeta);
  buffers.gdnPostConv = p(PrefillTensor::GdnPostConv);
  buffers.recurrent = p(PrefillTensor::Recurrent);
  buffers.gdnHidden = p(PrefillTensor::GdnHidden);
  buffers.gdnOutput = p(PrefillTensor::GdnOutput);
  buffers.denseGateScratch = p(PrefillTensor::GateIntermediate);
  buffers.denseIntermediate = p(PrefillTensor::Intermediate);
  buffers.fullPacked = p(PrefillTensor::FullPacked);
  buffers.fullQueries = p(PrefillTensor::FullQueries);
  buffers.fullAttention = p(PrefillTensor::FullAttention);
  buffers.attentionPartials = p(PrefillTensor::AttentionPartials);
  buffers.attentionStatistics = p(PrefillTensor::AttentionStatistics);
  buffers.attentionHidden = p(PrefillTensor::AttentionHidden);
  buffers.attentionOutput = p(PrefillTensor::AttentionOutput);
  buffers.projectionSums = p(PrefillTensor::ProjectionSums);
  buffers.downProjectionSums = p(PrefillTensor::DownProjectionSums);
  buffers.ropeCos = p(PrefillTensor::RopeCos);
  buffers.ropeSin = p(PrefillTensor::RopeSin);
  buffers.ropeCosAlt = p(PrefillTensor::RopeCosAlt);
  buffers.ropeSinAlt = p(PrefillTensor::RopeSinAlt);
  buffers.zeroResidual = p(PrefillTensor::ZeroResidual);
  buffers.moeLatentRows = p(PrefillTensor::MoeLatentRows);
  buffers.moeLatentOutput = p(PrefillTensor::MoeLatentOutput);
  buffers.moeZeroLatent = p(PrefillTensor::MoeZeroLatent);
  buffers.chunkKeys = p(PrefillTensor::ChunkKeys);
  buffers.chunkValues = p(PrefillTensor::ChunkValues);
  buffers.gdnChunkScratch = p(PrefillTensor::GdnChunkScratch);
  buffers.moe = arena.moeScratch();
  return buffers;
}

} // namespace detail
} // namespace richengine::model
