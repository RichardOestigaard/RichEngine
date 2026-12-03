#include "model/GgufPreparation.hpp"
#include "AwakeClock.hpp"

#include "metal/abi/GgufRepack.h"
#include "model/Bfloat16.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/WeightImages.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace richengine::model {
namespace {

// A chunk's rows, columns and row bytes are within the staging bound, so they
// fit the repack kernel's 32-bit parameters; its planes' distances are checked
// where it is repacked.
static_assert(kGgufRepackStagingBytes <= std::numeric_limits<uint32_t>::max());

// The source row image row `row` of `rows` is read from.
uint64_t sourceRow(const gguf::TensorRows &rows, uint64_t row) {
  const gguf::RowOrder &order = rows.order;
  if (row < order.from) return rows.first + row;
  if (order.rotaryInterleaved) {
    if (!order.headRows || order.headRows % 2)
      throw GgufError("invalid weight row permutation");
    const uint64_t head = (row - order.from) / order.headRows;
    const uint64_t dim = (row - order.from) % order.headRows;
    const uint64_t half = order.headRows / 2;
    const uint64_t source = order.from + head * order.headRows +
                            2 * (dim % half) + (dim >= half ? 1 : 0);
    if (source >= rows.rows) throw GgufError("weight row permutation is out of bounds");
    return rows.first + source;
  }
  if (!order.headRows || !order.keyHeads || !order.valueHeadsPerKey)
    throw GgufError("invalid weight row permutation");
  const uint64_t head = (row - order.from) / order.headRows;
  const uint64_t source = order.from +
      ((head % order.valueHeadsPerKey) * order.keyHeads + head / order.valueHeadsPerKey) * order.headRows +
      (row - order.from) % order.headRows;
  if (source >= rows.rows) throw GgufError("weight row permutation is out of bounds");
  return rows.first + source;
}

void requireRange(uint64_t offset, uint64_t bytes, uint64_t available) {
  if (offset > available || bytes > available - offset)
    throw GgufError("prepared weight section is out of bounds");
}

// Image rows [first, first + count) of `rows`, bytes [column, column + span)
// of each, row r at `to + r * destStride` (destStride 0: back to back at
// span). Consecutive source rows are read together only when the destination
// keeps them contiguous too — a column-padded repack row (destStride past
// span, qwen4exp's 640-wide expert intermediate in its 768-wide tiles) must
// land row by row or the rows pack contiguously and every row past the
// first reads the next row's leading bytes.
void readRows(const WeightSource &source, const gguf::TensorRows &rows, uint64_t first,
              uint64_t count, uint64_t column, uint64_t span, uint8_t *to, uint64_t destStride = 0) {
  const WeightSource &input = rows.file ? *rows.file : source;
  if (!destStride) destStride = span;
  if (destStride < span) throw GgufError("prepared weight row stride is invalid");
  if (first > rows.rows || count > rows.rows - first || column > rows.rowBytes || span > rows.rowBytes - column)
    throw GgufError("prepared weight rows are out of bounds");
  for (uint64_t row = 0; row < count;) {
    const uint64_t start = sourceRow(rows, first + row);
    uint64_t run = 1;
    if (span == rows.rowBytes)
      while (row + run < count && sourceRow(rows, first + row + run) == start + run) ++run;
    if (!rows.zeros) {
      if (destStride == span) {
        input.readData(rows.offset + start * rows.rowBytes + column, {to + row * destStride, run * span});
      } else {
        // The contiguous source rows land a padded stride apart: one
        // contiguous read into a bounce buffer, then scatter row by row.
        std::vector<uint8_t> bounce(run * span);
        input.readData(rows.offset + start * rows.rowBytes + column, {bounce.data(), run * span});
        for (uint64_t r = 0; r < run; ++r)
          std::memcpy(to + (row + r) * destStride, bounce.data() + r * span, span);
      }
    } else {
      for (uint64_t r = 0; r < run; ++r) std::memset(to + (row + r) * destStride, 0, span);
    }
    row += run;
  }
}

// Writes the bf16 values `count` F32 values equal: the kernels read these
// tensors as bf16, and loading never rounds a weight.
void narrowToBfloat16(const uint8_t *values, uint64_t count, uint8_t *to, const std::string &name) {
  for (uint64_t i = 0; i < count; ++i) {
    float value;
    std::memcpy(&value, values + 4 * i, 4);
    const std::optional<uint16_t> narrowed = exactBfloat16(value);
    if (!narrowed) throw GgufError(name + " is not bf16-exact; it needs an F32 path");
    std::memcpy(to + 2 * i, &*narrowed, 2);
  }
}

// The rounding F32 -> bf16 narrow for the copies that opt into it (LFM2's
// shortconv taps, whose QAD values do not narrow exactly).
void roundToBfloat16(const uint8_t *values, uint64_t count, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    uint32_t value;
    std::memcpy(&value, values + 4 * i, 4);
    const uint16_t narrowed = static_cast<uint16_t>(
        (value + 0x8000u + ((value >> 16) & 1u)) >> 16);
    std::memcpy(to + 2 * i, &narrowed, 2);
  }
}

// Writes the F32 values `count` BF16 values equal.
void widenToFloat32(const uint8_t *values, uint64_t count, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    uint16_t value;
    std::memcpy(&value, values + 2 * i, 2);
    const uint32_t widened = uint32_t{value} << 16;
    std::memcpy(to + 4 * i, &widened, 4);
  }
}

// Writes the F32 values `count` F16 values equal, exactly.
void widenF16ToFloat32(const uint8_t *values, uint64_t count, uint8_t *to) {
  for (uint64_t i = 0; i < count; ++i) {
    uint16_t half;
    std::memcpy(&half, values + 2 * i, 2);
    const uint32_t sign = uint32_t{half & 0x8000u} << 16;
    const uint32_t exponent = (half >> 10) & 0x1f, fraction = half & 0x3ff;
    uint32_t bits;
    if (!exponent) {
      if (!fraction) {
        bits = sign;
      } else {
        uint32_t e = 112, f = fraction;
        while (!(f & 0x400)) { f <<= 1; --e; }
        bits = sign | (e << 23) | ((f & 0x3ff) << 13);
      }
    } else if (exponent == 0x1f) {
      bits = sign | 0x7f800000u | (fraction << 13);
    } else {
      bits = sign | ((exponent + 112) << 23) | (fraction << 13);
    }
    std::memcpy(to + 4 * i, &bits, 4);
  }
}

// Destination bytes of source bytes: halved when narrowed, doubled when widened.
uint64_t copiedBytes(const gguf::Copy &copy, uint64_t sourceBytes) {
  switch (copy.conversion) {
  case gguf::Conversion::NarrowToBfloat16: return sourceBytes / 2;
  case gguf::Conversion::RoundToBfloat16: return sourceBytes / 2;
  case gguf::Conversion::WidenToFloat32: return sourceBytes * 2;
  case gguf::Conversion::WidenF16ToFloat32: return sourceBytes * 2;
  case gguf::Conversion::None: break;
  }
  return sourceBytes;
}

uint64_t copyBytes(const gguf::Copy &copy) {
  return copiedBytes(copy, copy.source.rows * copy.source.rowBytes);
}

// The tasks that write a copy into image, each of whole rows within
// kLoadStepBytes or, for a wider row, a piece of whole values of one row: a
// copy as stored reads in place, a converted one through its thread's
// staging.
void addCopyTasks(const WeightSource &source, uint8_t *image, const gguf::Copy &copy,
                  std::vector<std::function<void(std::vector<uint8_t> &)>> &tasks) {
  const gguf::TensorRows &rows = copy.source;
  const uint64_t span = std::min<uint64_t>(rows.rowBytes, kLoadStepBytes & ~uint64_t{3});
  const uint64_t batch = span == rows.rowBytes ? kLoadStepBytes / rows.rowBytes : 1;
  for (uint64_t first = 0; first < rows.rows; first += batch) {
    const uint64_t count = std::min(batch, rows.rows - first);
    for (uint64_t column = 0; column < rows.rowBytes; column += span) {
      const uint64_t width = std::min(span, rows.rowBytes - column);
      uint8_t *to = image + copy.destination + copiedBytes(copy, first * rows.rowBytes + column);
      tasks.push_back([&source, &copy, first, count, column, width, to](std::vector<uint8_t> &staging) {
        const gguf::TensorRows &rows = copy.source;
        if (copy.conversion == gguf::Conversion::None) {
          readRows(source, rows, first, count, column, width, to);
          return;
        }
        if (staging.size() < count * width) staging.resize(count * width);
        readRows(source, rows, first, count, column, width, staging.data());
        if (copy.conversion == gguf::Conversion::NarrowToBfloat16)
          narrowToBfloat16(staging.data(), count * width / 4, to, rows.name);
        else if (copy.conversion == gguf::Conversion::RoundToBfloat16)
          roundToBfloat16(staging.data(), count * width / 4, to);
        else if (copy.conversion == gguf::Conversion::WidenF16ToFloat32)
          widenF16ToFloat32(staging.data(), count * width / 2, to);
        else
          widenToFloat32(staging.data(), count * width / 2, to);
      });
    }
  }
}

// The plane0, plane1 and meta bytes of a [rows, columns] tensor in format.
std::array<uint64_t, 3> planeBytes(const QuantFormat &format, uint64_t rows, uint64_t columns) {
  const GgufPlaneBytes bytes = ggufPlaneBytes(format, rows, columns);
  return {bytes.plane0, bytes.plane1, bytes.meta};
}

// Where a repack's plane0, plane1 and meta start in the image.
std::array<uint64_t, 3> planeOffsets(const gguf::Repack &repack) {
  return {repack.plane0, repack.plane1, repack.meta};
}

// The rows and columns of one repack step and its staging: complete rows
// where they fit, so one read and one submission cover many plane tiles;
// very wide rows split within the same bound.
struct RepackChunk {
  uint64_t rows = 0, columns = 0, inputBytes = 0;
};

RepackChunk repackChunk(const gguf::Repack &repack) {
  const QuantFormat &format = kQuantFormats[repack.format];
  RepackChunk chunk;
  chunk.columns = std::min<uint64_t>(repack.columns,
      kGgufRepackStagingBytes / (QUANT_TILE_ROWS * ggufRowBytes(format, kGgufBlockColumns)) * kGgufBlockColumns);
  if (!chunk.columns) throw GgufError("weight row exceeds the repack staging");
  const uint64_t tileBytes = QUANT_TILE_ROWS * ggufRowBytes(format, chunk.columns);
  chunk.rows = chunk.columns == repack.columns
      ? std::min<uint64_t>(repack.rows, kGgufRepackStagingBytes / tileBytes * QUANT_TILE_ROWS)
      : QUANT_TILE_ROWS;
  chunk.inputBytes = chunk.rows * ggufRowBytes(format, chunk.columns);
  return chunk;
}

// RICHENGINE_REPACK_TIMING=1 logs the read/kernel split of each writeRepack.
using Clock = richengine::AwakeClock;

bool timingEnabled() { return std::getenv("RICHENGINE_REPACK_TIMING") != nullptr; }

double elapsed(Clock::time_point begin) {
  return std::chrono::duration<double>(Clock::now() - begin).count();
}

// A repack's plan within an image of imageBytes: its format, tile-aligned
// shape, sources of its row width and planes inside the image.
void requireRepack(const gguf::Repack &repack, uint64_t imageBytes) {
  if (repack.format >= GGUF_FMT_COUNT || !repack.rows || repack.rows % QUANT_TILE_ROWS || !repack.columns ||
      repack.columns % quant_register_unit(repack.format))
    throw GgufError("invalid prepared weight repack");
  const QuantFormat &format = kQuantFormats[repack.format];
  const uint64_t rowBytes = ggufRowBytes(format, repack.columns);
  uint64_t sourceRows = 0;
  for (const gguf::TensorRows &rows : repack.sources) {
    // A source may cover fewer input columns than the destination tensor;
    // the rest are zero padding (qwen4exp's 640-wide expert intermediate
    // padded to the kernels' 768-wide tiles). Padding is supported only
    // when the repack is not column-split, which these narrow expert rows
    // never are.
    if (rows.rowBytes > rowBytes) throw GgufError("invalid prepared weight source size");
    sourceRows += rows.rows;
  }
  if (sourceRows > repack.rows) throw GgufError("invalid prepared weight source size");
  // A format without plane1 has an empty plane1 at offset 0.
  const auto offsets = planeOffsets(repack);
  const auto sizes = planeBytes(format, repack.rows, repack.columns);
  for (size_t plane = 0; plane < sizes.size(); ++plane) requireRange(offsets[plane], sizes[plane], imageBytes);
}

// A chunk of an image's GPU writes: `stage` reads its rows into a staging
// buffer's host bytes on the load threads, and the dispatch of `pipeline`
// writes them from there into the image, the staging buffer bound at index
// `input` beside `buffers`.
struct GpuChunk {
  std::function<void(uint8_t *host)> stage;
  std::string pipeline;
  uint32_t input = 0;
  std::vector<metal::BufferBinding> buffers;
  uint32_t paramsIndex = 0;
  std::vector<uint8_t> params;
  uint64_t items = 0;
};

// The rows a load thread reads at once into a chunk's staging. A chunk is
// at most kGgufRepackStagingBytes, so this sets how many reads a chunk keeps
// in flight: 4 MiB reads left small tensors at 2-3 in flight. Upstream
// measured cold loads by read size (M5 Max, internal SSD; 27B checkpoint,
// then 27B UD-Q4_K_M GGUF): 4 MiB 4.49, 4.59 / 4.87, 4.69 s; 2 MiB 3.82,
// 3.86 / 4.25, 4.11; 1 MiB 3.57, 3.39 / 3.69, 3.83; 512 KiB 3.59, 3.63 /
// 3.85, 3.92; 256 KiB 4.08, 4.12 / 4.23, 4.24.
constexpr uint64_t kChunkReadBytes = 1 << 20;

template <class Params>
std::vector<uint8_t> paramBytes(const Params &params) {
  std::vector<uint8_t> bytes(sizeof(params));
  std::memcpy(bytes.data(), &params, sizeof(params));
  return bytes;
}

// A repack's chunks: threads read a chunk's rows into the staging, and the
// GPU writes their planes in place into image.
void addRepackChunks(metal::MetalBackend &backend, const WeightSource &source, const metal::MetalBuffer &image,
                     const gguf::Repack &repack, const RepackChunk &chunk, std::vector<GpuChunk> &chunks) {
  const QuantFormat &format = kQuantFormats[repack.format];
  const auto offsets = planeOffsets(repack);
  for (uint64_t firstRow = 0; firstRow < repack.rows; firstRow += chunk.rows) {
    const uint64_t rows = std::min(chunk.rows, repack.rows - firstRow);
    for (uint64_t firstColumn = 0; firstColumn < repack.columns; firstColumn += chunk.columns) {
      const uint64_t columns = std::min(chunk.columns, repack.columns - firstColumn);
      const uint64_t chunkRowBytes = ggufRowBytes(format, columns);
      const uint64_t column = ggufRowBytes(format, firstColumn);
      // A plane is [rows / QUANT_TILE_ROWS][units][QUANT_TILE_ROWS] tiles and
      // a chunk starts on a tile: after the planes of the rows above it and,
      // in its tile rows, of the columns before it. The kernel writes plane1
      // and meta at their distances from plane0, which the planner placed
      // after it; a format without plane1 writes none.
      const auto lengths = planeBytes(format, rows, columns);
      const auto above = planeBytes(format, firstRow, repack.columns);
      const auto before = planeBytes(format, QUANT_TILE_ROWS, firstColumn);
      std::array<uint64_t, 3> at;
      for (size_t plane = 0; plane < at.size(); ++plane) at[plane] = offsets[plane] + above[plane] + before[plane];
      const uint64_t extent = at[2] + lengths[2] - at[0];
      if ((lengths[1] && at[1] < at[0]) || at[2] < at[0] || extent > std::numeric_limits<uint32_t>::max())
        throw GgufError("a repack's planes do not follow its plane0 within 4 GiB");
      GgufRepackParams params{};
      params.rows = static_cast<uint32_t>(rows);
      params.input_size = static_cast<uint32_t>(columns);
      params.fmt = repack.format;
      params.src_row_bytes = static_cast<uint32_t>(chunkRowBytes);
      params.dst_plane1 = lengths[1] ? static_cast<uint32_t>(at[1] - at[0]) : 0;
      params.dst_meta = static_cast<uint32_t>(at[2] - at[0]);
      params.scale = repack.scale;
      // The sources' rows in image order, then zero rows, a task for each
      // run of rows within kChunkReadBytes.
      if (columns != repack.columns)
        for (const gguf::TensorRows &sourceRows : repack.sources)
          if (sourceRows.rowBytes != chunkRowBytes)
            throw GgufError("padded weight rows cannot split their repack columns");
      const auto stage = [&source, &repack, firstRow, rows, column, chunkRowBytes](uint8_t *host) {
        std::memset(host, 0, rows * chunkRowBytes);
        struct Read {
          const gguf::TensorRows *tensor;
          uint64_t first, count;
          uint8_t *to;
        };
        std::vector<Read> reads;
        const uint64_t batch = std::max<uint64_t>(1, kChunkReadBytes / chunkRowBytes);
        uint64_t start = 0;
        for (const gguf::TensorRows &tensor : repack.sources) {
          const uint64_t begin = std::max(firstRow, start), end = std::min(firstRow + rows, start + tensor.rows);
          for (uint64_t row = begin; row < end; row += batch)
            reads.push_back(
                {&tensor, row - start, std::min(batch, end - row), host + (row - firstRow) * chunkRowBytes});
          start += tensor.rows;
        }
        parallelFor(reads.size(), [&](size_t index, unsigned) {
          const Read &read = reads[index];
          const uint64_t width = std::min(chunkRowBytes, read.tensor->rowBytes - std::min(column, read.tensor->rowBytes));
          if (width)
            readRows(source, *read.tensor, read.first, read.count, column, width, read.to,
                     chunkRowBytes);
        });
        if (start < firstRow + rows) {
          const uint64_t zero = std::max(start, firstRow);
          std::memset(host + (zero - firstRow) * chunkRowBytes, 0, (firstRow + rows - zero) * chunkRowBytes);
        }
      };
      if (repack.i4b) {
        // Direct planes are K-major: even a one-row chunk touches the whole
        // plane pitch, so bind plane0 through the end of the adjacent meta
        // plane. The kernel receives the global row/column position and the
        // full padded row count.
        const auto total = planeBytes(format, repack.rows, repack.columns);
        const uint64_t directExtent = offsets[2] + total[2] - offsets[0];
        if (directExtent > std::numeric_limits<uint32_t>::max())
          throw GgufError("an i4b repack's planes exceed 4 GiB");
        GgufRepackI4bParams direct{};
        direct.rows = static_cast<uint32_t>(rows);
        direct.input_size = static_cast<uint32_t>(columns);
        direct.first_row = static_cast<uint32_t>(firstRow);
        direct.first_column = static_cast<uint32_t>(firstColumn);
        direct.output_rows = static_cast<uint32_t>(repack.rows);
        direct.src_row_bytes = static_cast<uint32_t>(chunkRowBytes);
        direct.dst_meta = static_cast<uint32_t>(offsets[2] - offsets[0]);
        chunks.push_back({stage, "gguf_repack_q40_i4b", 0,
                          {{1, backend.view(image, offsets[0], directExtent)}}, 2,
                          paramBytes(direct), rows / 2 * (columns / 32)});
        continue;
      }
      // One thread per row and 32-column group, rounded up to whole
      // threadgroups: an odd number of 64-row tiles by an odd number of
      // 64-column spans leaves half a threadgroup, which the kernel bounds.
      chunks.push_back({stage, "gguf_repack", 0, {{1, backend.view(image, at[0], extent)}}, 2, paramBytes(params),
                        rows * (columns / 32)});
    }
  }
}

} // namespace

void writeGgufImage(metal::MetalBackend &backend, const WeightSource &source, const metal::MetalBuffer &image,
                    const gguf::Image &plan) {
  const std::span<uint8_t> destination = contentsOf(image);
  if (destination.size() != plan.bytes) throw GgufError("GGUF image size differs from its plan");
  std::vector<std::pair<uint64_t, uint64_t>> extents;
  for (const gguf::Fill &fill : plan.fills) extents.emplace_back(fill.offset, fill.bytes.size());
  for (const gguf::Copy &copy : plan.copies) {
    if (!copy.source.rows || !copy.source.rowBytes ||
        (copy.conversion != gguf::Conversion::None && copy.source.rowBytes % 4))
      throw GgufError("invalid prepared weight copy");
    extents.emplace_back(copy.destination, copyBytes(copy));
  }
  std::vector<RepackChunk> chunks;
  uint64_t staging = 0;
  for (const gguf::Repack &repack : plan.repacks) {
    requireRepack(repack, plan.bytes);
    const auto offsets = planeOffsets(repack);
    const auto sizes = planeBytes(kQuantFormats[repack.format], repack.rows, repack.columns);
    for (size_t plane = 0; plane < sizes.size(); ++plane) extents.emplace_back(offsets[plane], sizes[plane]);
    chunks.push_back(repackChunk(repack));
    staging = std::max(staging, chunks.back().inputBytes);
  }
  zeroUnwritten(destination, std::move(extents));
  for (const gguf::Fill &fill : plan.fills)
    std::memcpy(destination.data() + fill.offset, fill.bytes.data(), fill.bytes.size());
  // Copies keep their source precision and never pass through a
  // quantization operation.
  std::vector<std::function<void(std::vector<uint8_t> &)>> tasks;
  for (const gguf::Copy &copy : plan.copies) addCopyTasks(source, destination.data(), copy, tasks);
  std::vector<std::vector<uint8_t>> copyStaging(loadThreads());
  parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](copyStaging[thread]); });
  if (plan.repacks.empty()) return;
  std::vector<GpuChunk> gpuChunks;
  for (size_t i = 0; i < plan.repacks.size(); ++i)
    addRepackChunks(backend, source, image, plan.repacks[i], chunks[i], gpuChunks);
  // Two staging buffers serve every repack of the image, one while a
  // single chunk has nothing to overlap.
  std::array<metal::MetalBuffer, 2> inputs;
  for (size_t i = 0; i < std::min<size_t>(2, gpuChunks.size()); ++i)
    inputs[i] = backend.allocateBuffer(staging, metal::BufferStorage::Shared, "load/rows");
  double stageSeconds = 0;
  const bool timing = timingEnabled();
  const auto pipelineBegin = timing ? Clock::now() : Clock::time_point{};
  pipelineChunks(
      gpuChunks.size(),
      [&](size_t index, unsigned buffer) {
        const auto stageBegin = timing ? Clock::now() : Clock::time_point{};
        gpuChunks[index].stage(static_cast<uint8_t *>(inputs[buffer].contents()));
        if (timing) stageSeconds += elapsed(stageBegin);
      },
      [&](size_t index, unsigned buffer) {
        const GpuChunk &chunk = gpuChunks[index];
        metal::InlineVector<metal::BufferBinding, metal::kInlineBufferBindings>
            buffers;
        for (const metal::BufferBinding &binding : chunk.buffers)
          buffers.push_back(binding);
        buffers.push_back({chunk.input, inputs[buffer]});
        const metal::ComputeDispatch dispatch{chunk.pipeline,
                                              std::move(buffers),
                                              {{chunk.paramsIndex, chunk.params.data(), chunk.params.size()}},
                                              {(chunk.items + 255) / 256, 1, 1},
                                              {256, 1, 1}};
        return backend.submitCommandAsync(std::span<const metal::ComputeDispatch>(&dispatch, 1));
      });
  if (timing)
    std::fprintf(stderr, "writeRepack: staged %.3fs pipeline %.3fs\n", stageSeconds, elapsed(pipelineBegin));
}

} // namespace richengine::model
