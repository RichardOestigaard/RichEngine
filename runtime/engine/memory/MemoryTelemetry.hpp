#pragma once

// Measurement-only host memory telemetry. The Mach snapshots are cheap
// counter reads; the residency helpers use mincore and are intended for
// throttled measurement paths, not serving policy.

#include <cstdint>
#include <optional>

namespace richengine::engine {

struct HostVmSnapshot final {
  uint64_t pageSize = 0;
  uint64_t compressions = 0;
  uint64_t decompressions = 0;
  uint64_t swapins = 0;
  uint64_t swapouts = 0;
  uint64_t pageins = 0;
  uint64_t pageouts = 0;
  uint64_t faults = 0;
  uint64_t reactivations = 0;
  uint64_t compressorPageCount = 0;
  uint64_t totalUncompressedPagesInCompressor = 0;
  uint64_t wireCount = 0;
  uint64_t freeCount = 0;
};

[[nodiscard]] std::optional<HostVmSnapshot> queryHostVmSnapshot() noexcept;

struct ProcessMemorySnapshot final {
  uint64_t residentSize = 0;
  uint64_t compressed = 0;
  uint64_t physFootprint = 0;
};

[[nodiscard]] std::optional<ProcessMemorySnapshot>
queryProcessMemorySnapshot() noexcept;

struct MemoryResidencySample final {
  // Page-aligned bytes covered by the query. This can slightly exceed the
  // logical span at unaligned ends; ratio math uses pages, not this rounding.
  uint64_t bytes = 0;
  uint64_t pages = 0;
  uint64_t incorePages = 0;
  uint64_t incoreBytes = 0;
  uint64_t errors = 0;

  [[nodiscard]] bool valid() const noexcept { return pages != 0; }
  [[nodiscard]] double incoreRatio() const noexcept {
    return pages ? double(incorePages) / double(pages) : 0.0;
  }
  [[nodiscard]] uint64_t nonresidentBytes() const noexcept {
    return incoreBytes < bytes ? bytes - incoreBytes : 0;
  }
};

// Residency of the page coverage of [address, address + bytes). Empty,
// null, unmapped, or failed spans return an invalid zero sample.
[[nodiscard]] MemoryResidencySample
sampleMemoryResidency(const void *address, uint64_t bytes) noexcept;

// Sparse residency probe: one page at offset zero and then every strideBytes
// through the span. Used for large weight images where a full mincore bitmap
// would measure detail the campaign does not need.
[[nodiscard]] MemoryResidencySample
probeMemoryResidency(const void *address, uint64_t bytes,
                     uint64_t strideBytes) noexcept;

} // namespace richengine::engine
