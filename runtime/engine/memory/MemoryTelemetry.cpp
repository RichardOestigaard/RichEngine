#include "engine/memory/MemoryTelemetry.hpp"

#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/task_info.h>
#include <mach/vm_statistics.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace richengine::engine {
namespace {

[[nodiscard]] uint64_t telemetryPageSize() noexcept {
  static const uint64_t pageSize = [] {
    const long value = sysconf(_SC_PAGESIZE);
    return value > 0 ? static_cast<uint64_t>(value) : uint64_t{4096};
  }();
  return pageSize;
}

[[nodiscard]] uint64_t alignDown(uint64_t value, uint64_t alignment) noexcept {
  return alignment ? value - value % alignment : value;
}

[[nodiscard]] uint64_t alignUpSaturating(uint64_t value,
                                         uint64_t alignment) noexcept {
  if (!alignment) return value;
  const uint64_t remainder = value % alignment;
  if (!remainder) return value;
  const uint64_t add = alignment - remainder;
  return value <= std::numeric_limits<uint64_t>::max() - add
             ? value + add
             : std::numeric_limits<uint64_t>::max();
}

} // namespace

std::optional<HostVmSnapshot> queryHostVmSnapshot() noexcept {
  mach_port_t host = mach_host_self();
  vm_size_t pageSize = 0;
  vm_statistics64_data_t statistics{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const kern_return_t pageResult = host_page_size(host, &pageSize);
  const kern_return_t statisticsResult =
      pageResult == KERN_SUCCESS
          ? host_statistics64(host, HOST_VM_INFO64,
                              reinterpret_cast<host_info64_t>(&statistics),
                              &count)
          : pageResult;
  mach_port_deallocate(mach_task_self(), host);
  if (statisticsResult != KERN_SUCCESS || !pageSize) return std::nullopt;

  HostVmSnapshot snapshot;
  snapshot.pageSize = pageSize;
  snapshot.compressions = statistics.compressions;
  snapshot.decompressions = statistics.decompressions;
  snapshot.swapins = statistics.swapins;
  snapshot.swapouts = statistics.swapouts;
  snapshot.pageins = statistics.pageins;
  snapshot.pageouts = statistics.pageouts;
  snapshot.faults = statistics.faults;
  snapshot.reactivations = statistics.reactivations;
  snapshot.compressorPageCount = statistics.compressor_page_count;
  snapshot.totalUncompressedPagesInCompressor =
      statistics.total_uncompressed_pages_in_compressor;
  snapshot.wireCount = statistics.wire_count;
  snapshot.freeCount = statistics.free_count;
  return snapshot;
}

std::optional<ProcessMemorySnapshot> queryProcessMemorySnapshot() noexcept {
  task_vm_info_data_t information{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO,
                reinterpret_cast<task_info_t>(&information), &count) !=
      KERN_SUCCESS)
    return std::nullopt;
  ProcessMemorySnapshot snapshot;
  snapshot.residentSize = information.resident_size;
  snapshot.compressed = information.compressed;
  snapshot.physFootprint = information.phys_footprint;
  return snapshot;
}

MemoryResidencySample sampleMemoryResidency(const void *address,
                                            uint64_t bytes) noexcept {
  MemoryResidencySample sample;
  if (!address || !bytes) return sample;
  const uint64_t pageSize = telemetryPageSize();
  const uint64_t base = reinterpret_cast<uint64_t>(address);
  if (base > std::numeric_limits<uint64_t>::max() - bytes) return sample;
  const uint64_t begin = alignDown(base, pageSize);
  const uint64_t end = alignUpSaturating(base + bytes, pageSize);
  if (end <= begin) return sample;
  const uint64_t span = end - begin;
  const uint64_t pages = span / pageSize;
  if (!pages || pages > std::numeric_limits<size_t>::max()) return sample;
  try {
    std::vector<char> flags(static_cast<size_t>(pages), 0);
    if (mincore(reinterpret_cast<const void *>(begin),
                static_cast<size_t>(span), flags.data()) != 0) {
      sample.errors = 1;
      return sample;
    }
    sample.bytes = span;
    sample.pages = pages;
    for (const char flag : flags)
      if (flag & MINCORE_INCORE) ++sample.incorePages;
    sample.incoreBytes =
        sample.incorePages <= std::numeric_limits<uint64_t>::max() / pageSize
            ? sample.incorePages * pageSize
            : std::numeric_limits<uint64_t>::max();
  } catch (...) {
    sample.errors = 1;
  }
  return sample;
}

MemoryResidencySample probeMemoryResidency(const void *address, uint64_t bytes,
                                           uint64_t strideBytes) noexcept {
  MemoryResidencySample sample;
  if (!address || !bytes || !strideBytes) return sample;
  const uint64_t pageSize = telemetryPageSize();
  const uint64_t base = reinterpret_cast<uint64_t>(address);
  if (base > std::numeric_limits<uint64_t>::max() - bytes) return sample;

  for (uint64_t offset = 0; offset < bytes;) {
    const uint64_t probe = alignDown(base + offset, pageSize);
    char flag = 0;
    if (mincore(reinterpret_cast<const void *>(probe),
                static_cast<size_t>(pageSize), &flag) == 0) {
      ++sample.pages;
      if (flag & MINCORE_INCORE) ++sample.incorePages;
    } else {
      ++sample.errors;
    }
    if (bytes - offset <= strideBytes) break;
    offset += strideBytes;
  }
  sample.bytes = sample.pages * pageSize;
  sample.incoreBytes = sample.incorePages * pageSize;
  return sample;
}

} // namespace richengine::engine
