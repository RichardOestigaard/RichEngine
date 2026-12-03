#include "model/GgufExpertStream.hpp"

#include "model/GgufImage.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/GgufPreparation.hpp"
#include "model/WeightLayout.hpp"
#include "metal/MetalBackend.hpp"
#include "AwakeClock.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/stat.h>
#include <sys/uio.h>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <vector>

namespace richengine::model {
namespace {

constexpr uint32_t kStreamVersion = 3;
constexpr uint64_t kStreamDataOffset = 4096;
constexpr char kStreamMagic[8] = {'R', 'E', 'X', 'P', 'R', 'T', '0', '1'};

struct DiskHeader final {
  char magic[8];
  uint32_t version = 0;
  uint32_t layer = 0;
  uint32_t experts = 0;
  uint32_t expertWidth = 0;
  uint32_t latentSize = 0;
  uint32_t upFormat = 0;
  uint32_t downFormat = 0;
  uint32_t projections = 2;
  uint32_t gateFormat = 0;
  uint64_t sourceBytes = 0;
  uint64_t regionBytesTotal = 0;   // compact bytes after kStreamDataOffset
  PackedExpertRegion regions[kPackedExpertRegions]; // expanded logical layout
  uint32_t validExpertWidth = 0;
  uint32_t compacted = 0;
  uint64_t expandedBytesTotal = 0; // expanded bytes after kStreamDataOffset
  PackedExpertRegion compactRegions[kPackedExpertRegions];
  uint8_t reserved[32] = {};
};
static_assert(sizeof(DiskHeader) < kStreamDataOffset);

bool endsWith(const std::string &value, std::string_view suffix) {
  return value.size() >= suffix.size() &&
         value.compare(value.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Whether newly generated sidecars omit padding. Defaults on: compacting is
// the storage format that round ten validated. Setting this to 0 writes an
// uncompressed version-2 sidecar for the padded-storage A/B; ensure* notices
// the mode mismatch and regenerates atomically.
bool compactSidecarStorageEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_COMPACT");
    return !value || std::string_view(value) != "0";
  }();
  return enabled;
}

bool compactInPlaceExpansionEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_COMPACT_INPLACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// The stronger compact-read experiment: one positional scatter-read places
// every compact segment at its final expanded offset. Only the padding gaps
// need host writes; the valid payload never makes the in-place memmove trip.
bool compactScatterReadEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_COMPACT_SCATTER");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

void printCompactExpansionTraceSummary();

bool compactExpansionTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_COMPACT_TRACE");
    const bool on = value && *value && std::string_view(value) != "0";
    if (on) std::atexit(printCompactExpansionTraceSummary);
    return on;
  }();
  return enabled;
}

uint64_t compactTraceNow() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          AwakeClock::now().time_since_epoch()).count());
}

enum class CompactReadMode : uint32_t { Bounce = 0, InPlace = 1, Scatter = 2 };
constexpr uint32_t kCompactReadModes = 3;

const char *compactReadModeName(CompactReadMode mode) {
  switch (mode) {
  case CompactReadMode::Bounce: return "bounce";
  case CompactReadMode::InPlace: return "inplace";
  case CompactReadMode::Scatter: return "scatter";
  }
  return "unknown";
}

struct CompactModeTrace final {
  std::atomic<uint64_t> slices{0};
  std::atomic<uint64_t> readNs{0};
  std::atomic<uint64_t> copyNs{0};
  std::atomic<uint64_t> zeroNs{0};
  std::atomic<uint64_t> compactBytes{0};
  std::atomic<uint64_t> expandedBytes{0};
  std::atomic<uint64_t> copiedBytes{0};
  std::atomic<uint64_t> zeroedBytes{0};
  std::atomic<uint64_t> segments{0};
  std::atomic<uint64_t> syscalls{0};
  std::atomic<uint64_t> ioVectors{0};
};

struct CompactExpansionTrace final {
  CompactModeTrace modes[kCompactReadModes];
};

CompactExpansionTrace &compactExpansionTrace() {
  static CompactExpansionTrace *trace = new CompactExpansionTrace;
  return *trace;
}

void printCompactModeTrace(CompactReadMode mode, const CompactModeTrace &modeStats) {
  const uint64_t slices = modeStats.slices.load(std::memory_order_relaxed);
  if (!slices) return;
  const double mib = 1024.0 * 1024.0;
  const uint64_t readNs = modeStats.readNs.load(std::memory_order_relaxed);
  const uint64_t copyNs = modeStats.copyNs.load(std::memory_order_relaxed);
  const uint64_t zeroNs = modeStats.zeroNs.load(std::memory_order_relaxed);
  fprintf(stderr,
          "expert-compact-trace mode=%s slices=%llu read-us=%.1f copy-us=%.1f "
          "zero-us=%.1f us-per-slice=%.1f/%.1f/%.1f compact-mib=%.1f "
          "expanded-mib=%.1f copied-mib=%.1f zeroed-mib=%.1f segments=%llu "
          "syscalls=%llu iovecs=%llu\n",
          compactReadModeName(mode), static_cast<unsigned long long>(slices),
          double(readNs) / 1000.0, double(copyNs) / 1000.0,
          double(zeroNs) / 1000.0, double(readNs) / (1000.0 * slices),
          double(copyNs) / (1000.0 * slices),
          double(zeroNs) / (1000.0 * slices),
          double(modeStats.compactBytes.load(std::memory_order_relaxed)) / mib,
          double(modeStats.expandedBytes.load(std::memory_order_relaxed)) / mib,
          double(modeStats.copiedBytes.load(std::memory_order_relaxed)) / mib,
          double(modeStats.zeroedBytes.load(std::memory_order_relaxed)) / mib,
          static_cast<unsigned long long>(
              modeStats.segments.load(std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              modeStats.syscalls.load(std::memory_order_relaxed)),
          static_cast<unsigned long long>(
              modeStats.ioVectors.load(std::memory_order_relaxed)));
}

void printCompactExpansionTraceSummary() {
  if (!compactExpansionTraceEnabled()) return;
  for (uint32_t mode = 0; mode < kCompactReadModes; ++mode)
    printCompactModeTrace(static_cast<CompactReadMode>(mode),
                          compactExpansionTrace().modes[mode]);
}

void compactTraceAdd(CompactReadMode mode, uint64_t readNs, uint64_t copyNs,
                     uint64_t zeroNs, uint64_t compactBytes,
                     uint64_t expandedBytes, uint64_t copiedBytes,
                     uint64_t zeroedBytes, uint64_t segments,
                     uint64_t syscalls, uint64_t ioVectors) {
  if (!compactExpansionTraceEnabled()) return;
  CompactModeTrace &modeStats =
      compactExpansionTrace().modes[static_cast<uint32_t>(mode)];
  modeStats.readNs.fetch_add(readNs, std::memory_order_relaxed);
  modeStats.copyNs.fetch_add(copyNs, std::memory_order_relaxed);
  modeStats.zeroNs.fetch_add(zeroNs, std::memory_order_relaxed);
  modeStats.compactBytes.fetch_add(compactBytes, std::memory_order_relaxed);
  modeStats.expandedBytes.fetch_add(expandedBytes, std::memory_order_relaxed);
  modeStats.copiedBytes.fetch_add(copiedBytes, std::memory_order_relaxed);
  modeStats.zeroedBytes.fetch_add(zeroedBytes, std::memory_order_relaxed);
  modeStats.segments.fetch_add(segments, std::memory_order_relaxed);
  modeStats.syscalls.fetch_add(syscalls, std::memory_order_relaxed);
  modeStats.ioVectors.fetch_add(ioVectors, std::memory_order_relaxed);
  const uint64_t slices =
      modeStats.slices.fetch_add(1, std::memory_order_relaxed) + 1;
  if (slices % 256) return;
  printCompactModeTrace(mode, modeStats);
}

const gguf::Repack &findRepack(const gguf::Image &plan, std::string_view suffix) {
  for (const gguf::Repack &repack : plan.repacks) {
    if (!repack.sources.empty() && endsWith(repack.sources.front().name, suffix))
      return repack;
  }
  throw GgufError("full layer image misses routed expert repack: " + std::string(suffix));
}

struct RepackGeometry final {
  uint32_t format = 0;
  uint32_t experts = 0;
  uint32_t expertRows = 0;
  GgufPlaneBytes planes{};
};

RepackGeometry repackGeometry(const gguf::Repack &repack, uint32_t experts) {
  if (!repack.rows || !experts || repack.rows % experts ||
      repack.format >= GGUF_FMT_COUNT)
    throw GgufError("routed expert repack has inconsistent geometry");
  RepackGeometry geometry;
  geometry.format = repack.format;
  geometry.experts = experts;
  geometry.expertRows = static_cast<uint32_t>(repack.rows / experts);
  geometry.planes = ggufPlaneBytes(kQuantFormats[repack.format], repack.rows,
                                   repack.columns);
  return geometry;
}


// One contiguous copy between a compact expert-plane slice and its expanded
// padded form. Offsets are within one expert's slice.
struct CompactSegment final {
  uint64_t compactOffset = 0;
  uint64_t expandedOffset = 0;
  uint64_t bytes = 0;
};

// A zeroed hole in the expanded padded form.
struct CompactGap final {
  uint64_t expandedOffset = 0;
  uint64_t bytes = 0;
};

struct CompactPlaneLayout final {
  uint64_t expandedBytes = 0;
  uint64_t compactBytes = 0;
  std::vector<CompactSegment> segments;
  std::vector<CompactGap> gaps;
};

uint64_t planeBytesAt(const GgufPlaneBytes &bytes, uint32_t plane) {
  switch (plane) {
  case 0: return bytes.plane0;
  case 1: return bytes.plane1;
  case 2: return bytes.meta;
  default: throw GgufError("invalid expert plane");
  }
}

// The engine-native plane layout is [row tile][column unit][256 rows]. Zero
// padding occupies trailing rows, trailing column units, or both. The compact
// representation is the same traversal with wholly invalid cells removed; a
// boundary unit stays stored when the logical width cuts through it. This
// keeps compact bytes sequential per expert while making expansion a short
// sorted list of contiguous copies; invalid bytes are zero-filled in the
// destination rather than stored.
CompactPlaneLayout compactPlaneLayout(uint32_t formatId, uint32_t plane,
                                      uint64_t rows, uint64_t validRows,
                                      uint64_t columns,
                                      uint64_t validColumns) {
  if (formatId >= GGUF_FMT_COUNT || plane >= kPackedExpertPlanes)
    throw GgufError("compacted expert plane has an invalid format");
  const QuantFormat &format = kQuantFormats[formatId];
  uint64_t unitBytes = 0;
  uint64_t unitColumns = 32;
  if (plane == 0) {
    unitBytes = format.plane0_bytes;
  } else if (plane == 1) {
    unitBytes = format.plane1_bytes;
  } else {
    unitBytes = format.meta_bytes;
    unitColumns = 32ull * format.meta_groups;
  }
  CompactPlaneLayout layout;
  if (!unitBytes) return layout;
  if (!rows || rows % QUANT_TILE_ROWS || validRows > rows ||
      !columns || columns % unitColumns || validColumns > columns)
    throw GgufError("compacted expert plane geometry is not unit aligned");
  const uint64_t units = columns / unitColumns;
  // A logical width can end inside a wide meta unit (qwen4exp's 640 inside
  // the 256-column Q4_K/Q6_K meta unit). Keep that boundary unit stored: its
  // padding bytes are zeros from the padded reference, so expansion remains
  // exact while only the wholly invalid trailing units are omitted.
  const uint64_t validUnits =
      validColumns ? (validColumns - 1) / unitColumns + 1 : 0;
  layout.expandedBytes = planeBytesAt(ggufPlaneBytes(format, rows, columns), plane);

  uint64_t compactOffset = 0;
  const auto append = [&](uint64_t expandedOffset, uint64_t bytes) {
    if (!bytes) return;
    if (!layout.segments.empty()) {
      CompactSegment &last = layout.segments.back();
      if (last.compactOffset + last.bytes == compactOffset &&
          last.expandedOffset + last.bytes == expandedOffset) {
        last.bytes += bytes;
        compactOffset += bytes;
        return;
      }
    }
    layout.segments.push_back({compactOffset, expandedOffset, bytes});
    compactOffset += bytes;
  };

  for (uint64_t tile = 0; tile < rows / QUANT_TILE_ROWS; ++tile) {
    const uint64_t tileRow = tile * QUANT_TILE_ROWS;
    const uint64_t validInTile =
        validRows > tileRow
            ? std::min<uint64_t>(QUANT_TILE_ROWS, validRows - tileRow)
            : 0;
    for (uint64_t unit = 0; unit < validUnits; ++unit) {
      if (!validInTile) break;
      const uint64_t expandedOffset =
          quant_tile_index(static_cast<uint32_t>(tileRow),
                           static_cast<uint32_t>(unit),
                           static_cast<uint32_t>(units)) *
          unitBytes;
      append(expandedOffset, validInTile * unitBytes);
    }
  }
  layout.compactBytes = compactOffset;
  if (layout.compactBytes > layout.expandedBytes)
    throw GgufError("compacted expert plane exceeds its expanded plane");

  // The expanded form is the valid segment union plus these holes. Keeping
  // the holes explicit lets the scatter reader zero exactly the padding and
  // gives the tracer a precise moved-versus-zeroed byte split.
  uint64_t expandedCursor = 0;
  uint64_t compactCursorCheck = 0;
  for (const CompactSegment &segment : layout.segments) {
    if (segment.compactOffset != compactCursorCheck ||
        segment.expandedOffset < expandedCursor ||
        segment.expandedOffset < segment.compactOffset)
      throw GgufError("compacted expert plane segments are not ordered");
    if (segment.expandedOffset > expandedCursor)
      layout.gaps.push_back(
          {expandedCursor, segment.expandedOffset - expandedCursor});
    expandedCursor = segment.expandedOffset + segment.bytes;
    compactCursorCheck = segment.compactOffset + segment.bytes;
  }
  if (expandedCursor > layout.expandedBytes ||
      compactCursorCheck != layout.compactBytes)
    throw GgufError("compacted expert plane segments exceed their plane");
  if (expandedCursor < layout.expandedBytes)
    layout.gaps.push_back(
        {expandedCursor, layout.expandedBytes - expandedCursor});
  return layout;
}

// qwen4exp's full-image repack sources reveal the logical intermediate width:
// gate/up carry that many valid rows per expert before their zero-row run,
// while down's native source row width converts back through its quant block.
uint32_t inferValidExpertWidth(const gguf::Repack &up,
                               const gguf::Repack &down,
                               uint32_t paddedWidth) {
  if (up.sources.empty() || down.sources.empty())
    throw GgufError("routed expert repack misses its sources");
  // Bolt's resident image keeps each routed tensor as one unpadded source
  // run. Only qwen4exp's padded-expert plan splits every expert into a
  // logical row run plus zero rows; an unpadded run's valid width is simply
  // the already tile-aligned storage width.
  if (up.sources.size() == 1 && up.sources.front().rows == up.rows &&
      down.sources.size() == 1 && down.sources.front().rows == down.rows)
    return paddedWidth;
  const uint64_t gateUpWidth = up.sources.front().rows;
  const QuantFormat &downFormat = kQuantFormats[down.format];
  const uint64_t rowBytes = down.sources.front().rowBytes;
  if (!rowBytes || rowBytes % downFormat.block_bytes)
    throw GgufError("routed down expert rows are not native-block aligned");
  const uint64_t downWidth =
      rowBytes / downFormat.block_bytes * downFormat.block_elements;
  if (!gateUpWidth || gateUpWidth != downWidth || gateUpWidth > paddedWidth)
    throw GgufError("routed expert logical width is inconsistent");
  return static_cast<uint32_t>(gateUpWidth);
}

void writeAll(int fd, const void *bytes, uint64_t size, uint64_t offset,
              const std::filesystem::path &path) {
  const uint8_t *at = static_cast<const uint8_t *>(bytes);
  uint64_t done = 0;
  while (done < size) {
    const ssize_t wrote = pwrite(fd, at + done, size - done, offset + done);
    if (wrote <= 0) {
      const int error = errno;
      throw GgufError("cannot write expert-stream sidecar " + path.string() + ": " +
                      std::strerror(error));
    }
    done += static_cast<uint64_t>(wrote);
  }
}

class OutputFile final {
public:
  OutputFile(const std::filesystem::path &path) : path_(path) {
    fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd_ < 0)
      throw GgufError("cannot create expert-stream sidecar " + path.string() + ": " +
                      std::strerror(errno));
  }
  ~OutputFile() {
    if (fd_ >= 0) ::close(fd_);
  }
  int get() const { return fd_; }
  void close() {
    if (fd_ >= 0 && ::close(fd_) != 0)
      throw GgufError("cannot close expert-stream sidecar " + path_.string() + ": " +
                      std::strerror(errno));
    fd_ = -1;
  }
private:
  std::filesystem::path path_;
  int fd_ = -1;
};

void writeSidecar(const metal::MetalBuffer &image, const gguf::Image &plan,
                  uint64_t sourceBytes, const std::filesystem::path &path,
                  uint32_t layer) {
  const gguf::Repack &up = findRepack(plan, "ffn_up_exps.weight");
  const gguf::Repack &down = findRepack(plan, "ffn_down_exps.weight");
  const gguf::Repack *gate = nullptr;
  for (const gguf::Repack &repack : plan.repacks)
    if (!repack.sources.empty() && endsWith(repack.sources.front().name, "ffn_gate_exps.weight"))
      gate = &repack;
  // Up is [experts * width, input]; down is [experts * input, width]. The
  // input width is Bolt's latent width or qwen4exp's hidden size. Expert
  // widths are whole 256-row quant tiles (qwen4exp pads 640 to 768), so
  // each expert's expanded plane slices are contiguous and expert-major.
  const uint32_t width = static_cast<uint32_t>(down.columns);
  const uint32_t input = static_cast<uint32_t>(up.columns);
  if (!width || width % QUANT_TILE_ROWS || !input || up.rows % width ||
      down.rows % input)
    throw GgufError("streamed expert geometry is not tile aligned");
  const uint32_t experts = static_cast<uint32_t>(up.rows / width);
  if (!experts || experts > 4096 || down.rows / input != experts)
    throw GgufError("streamed expert count is invalid");
  if (gate && (gate->rows != up.rows || gate->columns != up.columns))
    throw GgufError("streamed gate/up expert shapes differ");
  const uint32_t validWidth = inferValidExpertWidth(up, down, width);

  RepackGeometry upGeometry = repackGeometry(up, experts);
  RepackGeometry downGeometry = repackGeometry(down, experts);
  RepackGeometry gateGeometry;
  if (gate) gateGeometry = repackGeometry(*gate, experts);
  for (const RepackGeometry &geometry : {upGeometry, downGeometry, gateGeometry})
    if (geometry.experts && geometry.expertRows % QUANT_TILE_ROWS)
      throw GgufError("streamed expert rows do not divide into whole tiles");

  DiskHeader header{};
  std::memcpy(header.magic, kStreamMagic, sizeof header.magic);
  header.version = kStreamVersion;
  header.layer = layer;
  header.experts = experts;
  header.expertWidth = width;
  header.latentSize = input;
  header.upFormat = up.format;
  header.downFormat = down.format;
  header.projections = gate ? 3 : 2;
  header.gateFormat = gate ? gate->format : 0;
  header.sourceBytes = sourceBytes;
  header.validExpertWidth = validWidth;
  header.compacted = compactSidecarStorageEnabled() && validWidth != width;

  std::array<CompactPlaneLayout, kPackedExpertRegions> layouts;
  uint64_t expandedCursor = kStreamDataOffset;
  uint64_t compactCursor = 0;
  const auto region = [&](uint32_t projection, uint32_t plane, uint64_t bytes,
                          uint32_t format) {
    if (!bytes) return;
    const uint32_t index = projection * kPackedExpertPlanes + plane;
    const uint64_t rows = projection == 2 ? input : width;
    const uint64_t validRows = projection == 2 ? input : validWidth;
    const uint64_t columns = projection == 2 ? width : input;
    const uint64_t validColumns = projection == 2 ? validWidth : input;
    CompactPlaneLayout layout = compactPlaneLayout(
        format, plane, rows, validRows, columns, validColumns);
    if (layout.expandedBytes * experts != bytes)
      throw GgufError("streamed expert plane does not divide into whole experts");
    layouts[index] = std::move(layout);

    expandedCursor = alignWeightOffset(expandedCursor);
    PackedExpertRegion &expanded = header.regions[index];
    expanded.offset = expandedCursor;
    expanded.regionBytes = bytes;
    expanded.sliceBytes = bytes / experts;
    expandedCursor += bytes;

    // Version 3 physical layout is expert-major: every expert's slices sit
    // back to back in region order inside one contiguous span, so demand can
    // read a whole expert with one large transfer instead of nine small
    // scattered ones. The regions carry each slice's absolute offset within
    // expert zero's span and the whole span as their expert stride.
    PackedExpertRegion &compact = header.compactRegions[index];
    compact.offset = kStreamDataOffset + compactCursor;
    compact.sliceBytes = header.compacted ? layouts[index].compactBytes
                                          : layouts[index].expandedBytes;
    compact.regionBytes = compact.sliceBytes * experts;
    compactCursor += compact.sliceBytes;
  };
  if (gate) {
    region(0, 0, gateGeometry.planes.plane0, gate->format);
    region(0, 1, gateGeometry.planes.plane1, gate->format);
    region(0, 2, gateGeometry.planes.meta, gate->format);
  }
  region(1, 0, upGeometry.planes.plane0, up.format);
  region(1, 1, upGeometry.planes.plane1, up.format);
  region(1, 2, upGeometry.planes.meta, up.format);
  region(2, 0, downGeometry.planes.plane0, down.format);
  region(2, 1, downGeometry.planes.plane1, down.format);
  region(2, 2, downGeometry.planes.meta, down.format);
  const uint64_t spanBytes = compactCursor;
  for (PackedExpertRegion &compact : header.compactRegions)
    if (compact.sliceBytes) compact.expertStride = spanBytes;
  header.regionBytesTotal = spanBytes * experts;
  header.expandedBytesTotal = expandedCursor - kStreamDataOffset;

  std::error_code error;
  std::filesystem::create_directories(path.parent_path(), error);
  if (error)
    throw GgufError("cannot create expert-stream directory: " + error.message());
  const std::filesystem::path temporary = path.string() + ".tmp";
  std::filesystem::remove(temporary, error);
  try {
    OutputFile output(temporary);
    writeAll(output.get(), &header, sizeof header, 0, temporary);
    const uint8_t *base = static_cast<const uint8_t *>(image.contents());
    if (!base) throw GgufError("temporary expert image is not host visible");
    struct ProjectionSource final {
      const gguf::Repack *repack;
      const RepackGeometry *geometry;
      uint32_t projection;
    };
    std::vector<ProjectionSource> projections;
    if (gate) projections.push_back({gate, &gateGeometry, 0});
    projections.push_back({&up, &upGeometry, 1});
    projections.push_back({&down, &downGeometry, 2});
    // One expert's span is assembled contiguously in memory and written with
    // a single pwrite: experts are the unit of every later read, so the file
    // body is 512 whole-expert writes rather than thousands of slice writes.
    std::vector<uint8_t> span(spanBytes);
    for (uint32_t expert = 0; expert < experts; ++expert) {
      for (const ProjectionSource &source : projections) {
        const gguf::Repack &repack = *source.repack;
        const RepackGeometry &geometry = *source.geometry;
        const uint64_t offsets[3] = {repack.plane0, repack.plane1, repack.meta};
        const uint64_t sizes[3] = {geometry.planes.plane0, geometry.planes.plane1,
                                   geometry.planes.meta};
        for (uint32_t plane = 0; plane < 3; ++plane) {
          if (!sizes[plane]) continue;
          const uint32_t index = source.projection * kPackedExpertPlanes + plane;
          const PackedExpertRegion &expanded = header.regions[index];
          const PackedExpertRegion &compact = header.compactRegions[index];
          if (!expanded.offset || offsets[plane] + sizes[plane] > image.sizeBytes())
            throw GgufError("streamed expert plane is outside its temporary image");
          uint8_t *out = span.data() + (compact.offset - kStreamDataOffset);
          const uint8_t *from =
              base + offsets[plane] + uint64_t{expert} * expanded.sliceBytes;
          if (!header.compacted) {
            std::memcpy(out, from, compact.sliceBytes);
            continue;
          }
          const CompactPlaneLayout &layout = layouts[index];
          for (const CompactSegment &segment : layout.segments)
            std::memcpy(out + segment.compactOffset,
                        from + segment.expandedOffset, segment.bytes);
        }
      }
      writeAll(output.get(), span.data(), spanBytes,
               kStreamDataOffset + uint64_t{expert} * spanBytes, temporary);
    }
    if (::fsync(output.get()) != 0)
      throw GgufError(std::string("cannot sync expert-stream sidecar: ") +
                      std::strerror(errno));
    output.close();
    std::filesystem::rename(temporary, path, error);
    if (error)
      throw GgufError("cannot install expert-stream sidecar: " + error.message());
  } catch (...) {
    std::error_code ignored;
    std::filesystem::remove(temporary, ignored);
    throw;
  }
}

bool expertStreamPageCacheEnabled() {
  static const bool enabled = [] {
    // Off since the expert-major span layout: whole-expert demand reads are
    // large contiguous transfers, which the cache cluster layer fragments
    // into small device requests, and arena residency already covers reuse.
    // Validation 2026-11-29 v3mx matrix, interleaved x2: quality 28.4/28.9
    // vs cache-on 25.0/25.7 tok/s. "1" restores the cache for A/B.
    const char *value = std::getenv("RICHENGINE_EXPERT_STREAM_PAGECACHE");
    return value && std::string_view(value) == "1";
  }();
  return enabled;
}

size_t scatterIoVectorLimit() {
  static const size_t limit = [] {
    const long systemLimit = sysconf(_SC_IOV_MAX);
    if (systemLimit < 1) return size_t{256};
    // 1024 is the useful upper end of contemporary macOS; larger vectors only
    // grow the per-thread scratch without changing the one-call common case.
    return std::min<size_t>(static_cast<size_t>(systemLimit), 1024);
  }();
  return limit;
}

// Reads the compact segments of one slice straight to their expanded offsets.
// The compact ranges are contiguous in the file, so one positional readv is
// normally enough even though their destinations have padding gaps. Short
// reads resume at the exact vector element they reached.
void readCompactScatter(int descriptor, uint64_t offset,
                        std::span<uint8_t> destination,
                        const std::vector<CompactSegment> &segments,
                        uint64_t *syscallCount, uint64_t *ioVectorCount) {
  thread_local std::vector<iovec> vectors;
  const size_t vectorLimit = scatterIoVectorLimit();
  if (vectors.capacity() < vectorLimit) vectors.reserve(vectorLimit);
  size_t first = 0;
  uint64_t firstSkip = 0;
  while (first < segments.size()) {
    vectors.clear();
    size_t index = first;
    uint64_t skip = firstSkip;
    uint64_t chunkBytes = 0;
    while (index < segments.size() && vectors.size() < vectorLimit) {
      const CompactSegment &segment = segments[index];
      const uint64_t length = segment.bytes - skip;
      vectors.push_back({destination.data() + segment.expandedOffset + skip,
                         static_cast<size_t>(length)});
      chunkBytes += length;
      ++index;
      skip = 0;
    }
    if (segments[first].compactOffset >
            std::numeric_limits<uint64_t>::max() - firstSkip ||
        segments[first].compactOffset + firstSkip >
            std::numeric_limits<uint64_t>::max() - offset)
      throw std::overflow_error("compact expert scatter-read offset overflow");
    const uint64_t at =
        offset + segments[first].compactOffset + firstSkip;
    if (at > static_cast<uint64_t>(std::numeric_limits<off_t>::max()))
      throw std::overflow_error("compact expert scatter-read offset overflow");
    ssize_t count;
    do {
      count = preadv(descriptor, vectors.data(),
                     static_cast<int>(vectors.size()), static_cast<off_t>(at));
    } while (count < 0 && errno == EINTR);
    if (count < 0)
      throw std::system_error(errno, std::generic_category(),
                              "scatter-read compact expert bytes");
    if (!count) throw std::runtime_error("truncated compact expert sidecar");
    if (syscallCount) ++*syscallCount;
    if (ioVectorCount) *ioVectorCount += vectors.size();

    uint64_t consumed = static_cast<uint64_t>(count);
    if (consumed > chunkBytes)
      throw std::runtime_error("compact expert scatter-read overflow");
    while (consumed) {
      const uint64_t length = segments[first].bytes - firstSkip;
      if (consumed < length) {
        firstSkip += consumed;
        break;
      }
      consumed -= length;
      ++first;
      firstSkip = 0;
    }
  }
}

struct CompactCpuTrace final {
  uint64_t copyNs = 0;
  uint64_t zeroNs = 0;
  uint64_t copiedBytes = 0;
  uint64_t zeroedBytes = 0;
};

// Timing stays outside these tiny operations: one clock pair per expansion
// phase instead of two per segment. Byte accounting is a pair of integer adds
// either way and lets the trace separate copy traffic from padding traffic.
void compactCopyBytes(uint8_t *destination, const uint8_t *source,
                      uint64_t bytes, CompactCpuTrace *trace) {
  std::memcpy(destination, source, static_cast<size_t>(bytes));
  trace->copiedBytes += bytes;
}

void compactMoveBytes(uint8_t *destination, const uint8_t *source,
                      uint64_t bytes, CompactCpuTrace *trace) {
  std::memmove(destination, source, static_cast<size_t>(bytes));
  trace->copiedBytes += bytes;
}

void compactZeroBytes(uint8_t *destination, uint64_t bytes,
                      CompactCpuTrace *trace) {
  if (!bytes) return;
  std::memset(destination, 0, static_cast<size_t>(bytes));
  trace->zeroedBytes += bytes;
}


// A logical expanded-file reader over a compact sidecar. PackedExpertStore
// continues to address expert slices in the padded layout. Whole-slice reads
// normally expand through a thread-local bounce buffer. The opt-in in-place
// path instead performs one contiguous compact SSD read directly into the
// destination, expands it backwards in place, and zeroes only the padding gaps.
class GgufCompactExpertRowReader final : public RowReader {
public:
  explicit GgufCompactExpertRowReader(GgufExpertStreamFile file)
      : file_(std::move(file)), logicalBytes_(file_.source->bytes()) {
    if (!file_.compaction.enabled) return;
    logicalBytes_ = file_.compaction.expandedFileBytes;
    for (uint32_t index = 0; index < kPackedExpertRegions; ++index) {
      const PackedExpertRegion &expanded = file_.table.regions[index];
      if (!expanded.sliceBytes) continue;
      const uint32_t projection = index / kPackedExpertPlanes;
      const uint32_t plane = index % kPackedExpertPlanes;
      const uint64_t rows = projection == 2 ? file_.latentSize : file_.expertWidth;
      const uint64_t validRows =
          projection == 2 ? file_.latentSize : file_.compaction.validExpertWidth;
      const uint64_t columns = projection == 2 ? file_.expertWidth : file_.latentSize;
      const uint64_t validColumns =
          projection == 2 ? file_.compaction.validExpertWidth : file_.latentSize;
      CompactPlaneLayout layout = compactPlaneLayout(
          file_.compaction.formats[projection], plane, rows, validRows, columns,
          validColumns);
      const PackedExpertRegion &compact = file_.compaction.regions[index];
      if (layout.expandedBytes != expanded.sliceBytes ||
          layout.compactBytes != compact.sliceBytes)
        throw GgufError("compacted expert-stream slice geometry mismatch: " +
                        file_.table.name);
      layouts_[index] = std::move(layout);
    }
  }

  void read(uint64_t offset, std::span<uint8_t> bytes) override {
    while (!bytes.empty()) {
      const uint32_t index = regionOf(offset);
      const PackedExpertRegion &expanded = file_.table.regions[index];
      const uint64_t within = offset - expanded.offset;
      const uint64_t expert = within / expanded.sliceBytes;
      const uint64_t sliceOffset = within % expanded.sliceBytes;
      if (expert >= file_.experts)
        throw GgufError("compacted expert-stream read is past its table");
      const size_t amount = static_cast<size_t>(std::min<uint64_t>(
          bytes.size(), expanded.sliceBytes - sliceOffset));
      readSlicePart(index, expert, sliceOffset, bytes.subspan(0, amount));
      offset += amount;
      bytes = bytes.subspan(amount);
    }
  }

  void checkUnchanged() override { file_.source->checkUnchanged(); }
  [[nodiscard]] uint64_t size() const override { return logicalBytes_; }

private:
  uint32_t regionOf(uint64_t offset) const {
    for (uint32_t index = 0; index < kPackedExpertRegions; ++index) {
      const PackedExpertRegion &region = file_.table.regions[index];
      if (!region.sliceBytes) continue;
      if (offset >= region.offset && offset - region.offset < region.regionBytes)
        return index;
    }
    throw GgufError("compacted expert-stream read is outside its regions");
  }

  void readSlicePart(uint32_t index, uint64_t expert, uint64_t sliceOffset,
                     std::span<uint8_t> bytes) {
    const PackedExpertRegion &expanded = file_.table.regions[index];
    const PackedExpertRegion &compact = file_.compaction.regions[index];
    if (!compact.sliceBytes || sliceOffset > expanded.sliceBytes ||
        bytes.size() > expanded.sliceBytes - sliceOffset)
      throw GgufError("compacted expert-stream slice read is out of bounds");
    if (compact.sliceBytes > std::numeric_limits<size_t>::max() ||
        expanded.sliceBytes > std::numeric_limits<size_t>::max())
      throw GgufError("compacted expert-stream slice exceeds host memory");
    const uint64_t compactAt = packedExpertSliceOffset(compact, static_cast<uint32_t>(expert));
    if (!file_.compaction.enabled) {
      // Uncompacted spans store whole expanded slices; only the placement is
      // expert-major, so a part read is a positional copy range.
      file_.source->readData(compactAt + sliceOffset, bytes);
      return;
    }
    const bool wholeSlice = !sliceOffset && bytes.size() == expanded.sliceBytes;
    const CompactPlaneLayout &layout = layouts_[index];
    CompactCpuTrace cpu;
    uint64_t readNs = 0;
    uint64_t syscalls = 0;
    uint64_t ioVectors = 0;
    CompactReadMode mode = CompactReadMode::Bounce;

    if (wholeSlice && compactScatterReadEnabled()) {
      mode = CompactReadMode::Scatter;
      const bool timed = compactExpansionTraceEnabled();
      uint64_t start = timed ? compactTraceNow() : 0;
      // Scatter is the strongest form of the in-place experiment: the kernel
      // writes every valid compact segment at its final arena offset, so no
      // user-space payload move remains at all. The padding holes are still
      // explicit memsets; they are 16.7% of qwen4exp's expanded bytes, while
      // memmove expansion can touch most of the valid down-projection bytes.
      if (file_.source->dataOffset() >
          std::numeric_limits<uint64_t>::max() - compactAt)
        throw GgufError("compacted expert-stream read offset overflow");
      readCompactScatter(file_.source->descriptor(),
                         file_.source->dataOffset() + compactAt, bytes,
                         layout.segments, &syscalls, &ioVectors);
      if (timed) readNs = compactTraceNow() - start;
      const uint64_t zeroStart = timed ? compactTraceNow() : 0;
      for (const CompactGap &gap : layout.gaps)
        compactZeroBytes(bytes.data() + gap.expandedOffset, gap.bytes, &cpu);
      if (timed) cpu.zeroNs = compactTraceNow() - zeroStart;
      compactTraceAdd(mode, readNs, cpu.copyNs, cpu.zeroNs, compact.sliceBytes,
                      expanded.sliceBytes, cpu.copiedBytes, cpu.zeroedBytes,
                      layout.segments.size(), syscalls, ioVectors);
      return;
    }

    if (wholeSlice && compactInPlaceExpansionEnabled()) {
      mode = CompactReadMode::InPlace;
      const bool timed = compactExpansionTraceEnabled();
      const uint64_t start = timed ? compactTraceNow() : 0;
      // Whole-slice reads are the production path. Read the compact plane
      // directly into the destination, then expand backwards in place. Every
      // expanded segment offset is at or after its compact offset. Moving the
      // highest segment first cannot overwrite any lower unmoved source:
      // compact segments are contiguous, so that lower source ends no later
      // than the moving segment's compact offset. Expanded segments do not
      // overlap, so later lower moves cannot overwrite the relocated data.
      file_.source->readData(
          compactAt, {bytes.data(), static_cast<size_t>(compact.sliceBytes)});
      if (timed) readNs = compactTraceNow() - start;
      expandInPlace(index, bytes, &cpu);
      compactTraceAdd(mode, readNs, cpu.copyNs, cpu.zeroNs, compact.sliceBytes,
                      expanded.sliceBytes, cpu.copiedBytes, cpu.zeroedBytes,
                      layout.segments.size(), 1, 0);
      return;
    }

    const bool timed = compactExpansionTraceEnabled();
    const uint64_t start = timed ? compactTraceNow() : 0;
    thread_local std::vector<uint8_t> bounce;
    if (bounce.size() < compact.sliceBytes) bounce.resize(compact.sliceBytes);
    file_.source->readData(
        compactAt, {bounce.data(), static_cast<size_t>(compact.sliceBytes)});
    if (timed) readNs = compactTraceNow() - start;
    expandFromBounce(index, sliceOffset, bytes, bounce, &cpu);
    compactTraceAdd(mode, readNs, cpu.copyNs, cpu.zeroNs, compact.sliceBytes,
                    expanded.sliceBytes, cpu.copiedBytes, cpu.zeroedBytes,
                    layout.segments.size(), 1, 0);
  }

  void expandFromBounce(uint32_t index, uint64_t sliceOffset,
                        std::span<uint8_t> bytes,
                        const std::vector<uint8_t> &bounce,
                        CompactCpuTrace *cpu) {
    const CompactPlaneLayout &layout = layouts_[index];
    const uint64_t begin = sliceOffset;
    const uint64_t end = begin + bytes.size();
    const bool timed = compactExpansionTraceEnabled();

    // The bounce is immutable, so copies and zeroes may be split into two
    // phases. Besides fewer branches in either loop, this gives the tracer a
    // cheap whole-phase copy/zero time split instead of per-segment clocks.
    uint64_t phaseStart = timed ? compactTraceNow() : 0;
    for (const CompactSegment &segment : layout.segments) {
      const uint64_t segmentEnd = segment.expandedOffset + segment.bytes;
      if (segmentEnd <= begin) continue;
      if (segment.expandedOffset >= end) break;
      const uint64_t overlapBegin = std::max(begin, segment.expandedOffset);
      const uint64_t overlapEnd = std::min(end, segmentEnd);
      const uint64_t compactSource =
          segment.compactOffset + (overlapBegin - segment.expandedOffset);
      compactCopyBytes(bytes.data() + (overlapBegin - begin),
                       bounce.data() + compactSource,
                       overlapEnd - overlapBegin, cpu);
    }
    if (timed) cpu->copyNs = compactTraceNow() - phaseStart;

    phaseStart = timed ? compactTraceNow() : 0;
    for (const CompactGap &gap : layout.gaps) {
      const uint64_t gapEnd = gap.expandedOffset + gap.bytes;
      if (gapEnd <= begin) continue;
      if (gap.expandedOffset >= end) break;
      const uint64_t overlapBegin = std::max(begin, gap.expandedOffset);
      const uint64_t overlapEnd = std::min(end, gapEnd);
      compactZeroBytes(bytes.data() + (overlapBegin - begin),
                       overlapEnd - overlapBegin, cpu);
    }
    if (timed) cpu->zeroNs = compactTraceNow() - phaseStart;
  }

  void expandInPlace(uint32_t index, std::span<uint8_t> bytes,
                     CompactCpuTrace *cpu) {
    const CompactPlaneLayout &layout = layouts_[index];
    const bool timed = compactExpansionTraceEnabled();
    uint64_t phaseStart = timed ? compactTraceNow() : 0;
    for (auto it = layout.segments.rbegin(); it != layout.segments.rend(); ++it) {
      if (it->expandedOffset == it->compactOffset) continue;
      // Up-projection row padding usually shifts a segment by at least its
      // own length, so the faster non-overlapping copy applies. Down-projection
      // column padding often shifts by less than a tile segment; those keep
      // memmove's overlap-safe backward copy.
      if (it->expandedOffset >= it->compactOffset + it->bytes)
        compactCopyBytes(bytes.data() + it->expandedOffset,
                         bytes.data() + it->compactOffset, it->bytes, cpu);
      else
        compactMoveBytes(bytes.data() + it->expandedOffset,
                         bytes.data() + it->compactOffset, it->bytes, cpu);
    }
    if (timed) cpu->copyNs = compactTraceNow() - phaseStart;
    phaseStart = timed ? compactTraceNow() : 0;
    for (const CompactGap &gap : layout.gaps)
      compactZeroBytes(bytes.data() + gap.expandedOffset, gap.bytes, cpu);
    if (timed) cpu->zeroNs = compactTraceNow() - phaseStart;
  }

  GgufExpertStreamFile file_;
  std::array<CompactPlaneLayout, kPackedExpertRegions> layouts_;
  uint64_t logicalBytes_ = 0;
};

} // namespace

std::filesystem::path ggufExpertStreamPath(const std::filesystem::path &ggufPath,
                                           uint32_t layer) {
  const std::filesystem::path root =
      ggufPath.parent_path().parent_path() / ".packed" / "gguf-nvfp4-v1" /
      "expert-stream";
  return root / ("layer-" + std::to_string(layer) + ".bin");
}

GgufExpertStreamFile openGgufExpertStream(const std::filesystem::path &path,
                                          uint32_t layer,
                                          uint64_t sourceBytes) {
  std::unique_ptr<WeightSource> source;
  try {
    source = std::make_unique<WeightSource>(path, !expertStreamPageCacheEnabled());
  } catch (const std::system_error &error) {
    if (error.code() == std::errc::no_such_file_or_directory ||
        error.code() == std::errc::not_a_directory)
      throw GgufError("expert-stream sidecar is absent: " + path.string());
    throw;
  }
  if (source->bytes() < kStreamDataOffset)
    throw GgufError("expert-stream sidecar is truncated: " + path.string());
  DiskHeader header{};
  readWeightBytes(source->descriptor(), 0,
                  {reinterpret_cast<uint8_t *>(&header), sizeof header});
  if (std::memcmp(header.magic, kStreamMagic, sizeof header.magic) ||
      header.version != kStreamVersion || header.layer != layer ||
      header.sourceBytes != sourceBytes || !header.experts ||
      (header.projections != 2 && header.projections != 3))
    throw GgufError("expert-stream sidecar header mismatch: " + path.string());
  GgufExpertStreamCompaction compaction;
  compaction.enabled = header.compacted != 0;
  compaction.validExpertWidth = header.validExpertWidth;
  compaction.expandedFileBytes = kStreamDataOffset + header.expandedBytesTotal;
  compaction.formats = {header.gateFormat, header.upFormat, header.downFormat};
  std::copy(std::begin(header.compactRegions), std::end(header.compactRegions),
            compaction.regions.begin());

  PackedExpertTable table;
  table.name = path.string();
  table.experts = header.experts;
  // Version-3 files are physically expert-major. A compacted file exposes
  // the expanded logical table through GgufCompactExpertRowReader; an
  // uncompacted file is read directly and must therefore use the physical
  // span regions. Using the legacy expanded region-major table there makes
  // every slice extent larger than the expert-major file.
  if (compaction.enabled)
    std::copy(std::begin(header.regions), std::end(header.regions),
              table.regions.begin());
  else
    std::copy(std::begin(header.compactRegions), std::end(header.compactRegions),
              table.regions.begin());
  table.validate();
  if (compaction.enabled &&
      (!compaction.validExpertWidth ||
       compaction.validExpertWidth > header.expertWidth))
    throw GgufError("expert-stream compact geometry mismatch: " + path.string());

  // Version 3 stores expert-major spans: the file regions carry the slices'
  // absolute offsets within expert zero's span, one shared expert stride of
  // the whole span, and the body is experts whole spans.
  uint64_t sliceTotal = 0;
  uint64_t stride = 0;
  uint64_t spanCover = 0;
  for (const PackedExpertRegion &region : compaction.regions) {
    if (!region.sliceBytes) continue;
    if (region.regionBytes != uint64_t{header.experts} * region.sliceBytes ||
        !region.expertStride || region.offset < kStreamDataOffset)
      throw GgufError("expert-stream sidecar region is inconsistent: " +
                      path.string());
    if (stride && region.expertStride != stride)
      throw GgufError("expert-stream sidecar span strides differ: " + path.string());
    stride = region.expertStride;
    sliceTotal += region.sliceBytes;
    spanCover = std::max(spanCover,
                         region.offset - kStreamDataOffset + region.sliceBytes);
  }
  if (sliceTotal != stride || spanCover != stride ||
      kStreamDataOffset + uint64_t{header.experts} * stride > source->bytes())
    throw GgufError("expert-stream sidecar spans are outside its file: " +
                    path.string());
  for (const PackedExpertRegion &region : table.regions) {
    if (!region.sliceBytes) continue;
    if (region.offset < kStreamDataOffset ||
        region.regionBytes != uint64_t{header.experts} * region.sliceBytes)
      throw GgufError("expert-stream sidecar region is inconsistent: " +
                      path.string());
  }
  return {std::move(source), std::move(table), layer, header.experts,
          header.expertWidth, header.latentSize, std::move(compaction)};
}

std::unique_ptr<RowReader>
openGgufExpertStreamReader(const GgufExpertStreamFile &file) {
  return std::make_unique<GgufCompactExpertRowReader>(file);
}

void ensureGgufExpertStream(metal::MetalBackend &backend,
                            const WeightSource &source,
                            const gguf::Image &fullLayerPlan,
                            const std::filesystem::path &path,
                            uint32_t layer, uint64_t sourceBytes) {
  const uint64_t identityBytes = sourceBytes ? sourceBytes : source.bytes();
  try {
    const GgufExpertStreamFile existing =
        openGgufExpertStream(path, layer, identityBytes);
    const bool useful =
        existing.compaction.validExpertWidth != existing.expertWidth;
    if (existing.compaction.enabled ==
        (compactSidecarStorageEnabled() && useful))
      return;
    // A compaction-mode A/B reuses neither layout. Regeneration remains
    // atomic, so readers never observe a half-written sidecar.
  } catch (const std::exception &) {
    // Absent, stale and corrupt sidecars all regenerate. Corruption is not
    // always GgufError: a truncated read or invalid table can escape as the
    // standard exception WeightSource/PackedExpertTable raise. Generation is
    // atomic, so a partial file never survives as valid input.
  }
  metal::MetalBuffer image = backend.allocateBuffer(
      fullLayerPlan.bytes, metal::BufferStorage::Shared, "gguf expert migration");
  writeGgufImage(backend, source, image, fullLayerPlan);
  source.checkUnchanged();
  writeSidecar(image, fullLayerPlan, identityBytes, path, layer);
}

} // namespace richengine::model
