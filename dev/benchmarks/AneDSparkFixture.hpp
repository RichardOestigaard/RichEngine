#pragma once

// Fixed-shape buffer fixture shared by the DSpark ANE transport benchmark
// and its future focused tests. Values are deterministic but nonzero; the
// fixture prices transport, not model quality.
#include "metal/MetalBackend.hpp"
#include "model/ane/DSparkContract.hpp"

#include <cstdint>
#include <cstring>

namespace richengine::benchmark {

struct AneDSparkBuffers final {
  metal::MetalBuffer embedded;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer contextMask;
  metal::MetalBuffer blockMask;
  metal::MetalBuffer contextKeys;
  metal::MetalBuffer contextValues;
  metal::MetalBuffer finalHidden;
};

inline uint64_t elements(const model::ane::DSparkGeometry &g,
                         const char *tensor) {
  const uint64_t lanes = g.lanes, rows = g.queryRows;
  if (!std::strcmp(tensor, "embedded") || !std::strcmp(tensor, "final_hidden"))
    return lanes * rows * g.hiddenSize;
  if (!std::strcmp(tensor, "rope_cos") || !std::strcmp(tensor, "rope_sin"))
    return lanes * rows * (g.headDimension / 2);
  if (!std::strcmp(tensor, "context_mask")) return lanes * g.ringModulus;
  if (!std::strcmp(tensor, "block_mask")) return lanes * rows * rows;
  return uint64_t{g.layers} * lanes * g.kvHeads * g.ringModulus * g.headDimension;
}

inline void fillHalfs(const metal::MetalBuffer &buffer, uint64_t count, uint32_t seed) {
  auto *values = static_cast<_Float16 *>(buffer.contents());
  for (uint64_t index = 0; index < count; ++index) {
    const uint32_t mixed = seed * 1664525u + uint32_t(index) * 1013904223u;
    const int32_t small = int32_t((mixed >> 8) & 0xff) - 128;
    values[index] = _Float16(float(small) / 1024.0f);
  }
}

inline AneDSparkBuffers allocateAneDSparkBuffers(
    metal::MetalBackend &backend, const model::ane::DSparkGeometry &geometry) {
  const auto allocate = [&](const char *tensor) {
    return backend.allocateBuffer(elements(geometry, tensor) * sizeof(_Float16),
                                  metal::BufferStorage::Shared, tensor);
  };
  AneDSparkBuffers buffers{allocate("embedded"),    allocate("rope_cos"),
                           allocate("rope_sin"),     allocate("context_mask"),
                           allocate("block_mask"),   allocate("context_keys"),
                           allocate("context_values"), allocate("final_hidden")};
  fillHalfs(buffers.embedded, elements(geometry, "embedded"), 1);
  fillHalfs(buffers.ropeCos, elements(geometry, "rope_cos"), 2);
  fillHalfs(buffers.ropeSin, elements(geometry, "rope_sin"), 3);
  fillHalfs(buffers.contextMask, elements(geometry, "context_mask"), 4);
  fillHalfs(buffers.blockMask, elements(geometry, "block_mask"), 5);
  fillHalfs(buffers.contextKeys, elements(geometry, "context_keys"), 6);
  fillHalfs(buffers.contextValues, elements(geometry, "context_values"), 7);
  std::memset(buffers.finalHidden.contents(), 0, buffers.finalHidden.sizeBytes());
  return buffers;
}

inline model::ane::DSparkGeometry productionAneDSparkGeometry() {
  return {.lanes = 1,
          .queryRows = 16,
          .hiddenSize = 2048,
          .layers = 5,
          .kvHeads = 8,
          .queryHeads = 32,
          .headDimension = 64,
          .slidingWindow = 2048,
          .ringModulus = 2048,
          .proposalLimit = 9,
          .ropeInterleaved = true};
}

} // namespace richengine::benchmark
