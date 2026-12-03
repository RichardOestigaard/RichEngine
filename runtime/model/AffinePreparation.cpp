#include "DecodeI4b.hpp"
#include "model/AffinePreparation.hpp"
#include "model/AffineToBlock.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/OqWrite.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <sys/stat.h>
#ifdef __APPLE__
#include <libproc.h>
#include <unistd.h>
#endif
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace richengine::model::affine {
namespace {

// Bytes per row of a 64-column group: codes, scales, biases.
std::array<uint32_t, 3> groupBytes(const Section &section) { return {8 * section.bits, 2, 2}; }

// Bytes per row of a 64-column group of a BF16 weight.
constexpr uint32_t kBfloat16GroupBytes = kQ4GroupElements * kBFloat16Bytes;

// Rows [firstRow, firstRow + rows) and groups [firstGroup, firstGroup +
// groups) of one field of experts [firstExpert, firstExpert + experts),
// which one task converts.
struct Step {
  uint32_t firstExpert = 0, experts = 1, field = 0;
  uint32_t firstRow = 0, rows = 0;
  uint32_t firstGroup = 0, groups = 0;
};

// The steps of one field, unit bytes per row of a group, each within
// kLoadStepBytes: whole experts at once, when their rows are those of a single
// part and fit, or per expert as many whole 256-row tiles as fit, or a tile
// in pieces of its groups.
std::vector<Step> steps(const Section &section, uint32_t field, uint32_t unit) {
  const uint32_t groups = section.columns / kQ4GroupElements;
  const uint64_t expertBytes = uint64_t(section.rows) * groups * unit;
  std::vector<Step> result;
  if (section.experts > 1 && section.parts.size() == 1 && section.parts.front().rows == section.rows &&
      expertBytes <= kLoadStepBytes) {
    const auto experts = static_cast<uint32_t>(kLoadStepBytes / expertBytes);
    for (uint32_t first = 0; first < section.experts; first += experts)
      result.push_back({first, std::min(experts, section.experts - first), field, 0, section.rows, 0, groups});
    return result;
  }
  const uint64_t tileBytes = uint64_t(kQ4StorageN) * groups * unit;
  const uint32_t rows = kQ4StorageN * static_cast<uint32_t>(std::max<uint64_t>(1, kLoadStepBytes / tileBytes));
  const uint32_t stepGroups = tileBytes <= kLoadStepBytes
      ? groups
      : static_cast<uint32_t>(std::max<uint64_t>(1, kLoadStepBytes / (uint64_t(kQ4StorageN) * unit)));
  for (uint32_t expert = 0; expert < section.experts; ++expert)
    for (uint32_t firstRow = 0; firstRow < section.rows; firstRow += rows)
      for (uint32_t firstGroup = 0; firstGroup < groups; firstGroup += stepGroups)
        result.push_back({expert, 1, field, firstRow, std::min(rows, section.rows - firstRow), firstGroup,
                          std::min(stepGroups, groups - firstGroup)});
  return result;
}

// Reads a step into input, its experts one after another, unit bytes per row
// of a group: each part's rows as stored, rows past the parts zero. Whole
// experts, and a step of whole rows of one, are read at once, as they are
// contiguous in the source.
void gatherRows(const Section &section, const Step &step, uint32_t unit, uint8_t *input) {
  const uint32_t groups = section.columns / kQ4GroupElements;
  const uint64_t rowBytes = uint64_t(step.groups) * unit;
  const uint64_t sourceRowBytes = uint64_t(groups) * unit;
  if (step.experts > 1) {
    const ProjectionPart &part = section.parts.front();
    if (!part.expertStride) {
      part.fields[step.field].tensor->read(uint64_t(step.firstExpert) * part.rows * sourceRowBytes,
                                           {input, uint64_t(step.experts) * part.rows * sourceRowBytes});
      return;
    }
    uint8_t *to = input;
    // A strided part's experts are not contiguous in the source: each one's
    // rows are its window of the source's per-expert block.
    for (uint32_t e = step.firstExpert; e < step.firstExpert + step.experts; ++e) {
      const uint64_t offset =
          (uint64_t(e) * part.expertStride + part.expertOffset) * sourceRowBytes;
      part.fields[step.field].tensor->read(offset, {to, uint64_t(part.rows) * sourceRowBytes});
      to += uint64_t(part.rows) * sourceRowBytes;
    }
    return;
  }
  uint32_t partStart = 0;
  for (const auto &part : section.parts) {
    const uint32_t begin = std::max(step.firstRow, partStart);
    const uint32_t end = std::min(step.firstRow + step.rows, partStart + part.rows);
    if (begin < end) {
      const SourceTensor &tensor = *part.fields[step.field].tensor;
      const uint64_t sourceRow = part.expertStride
          ? uint64_t(step.firstExpert) * part.expertStride + part.expertOffset + begin - partStart
          : uint64_t(step.firstExpert) * part.rows + begin - partStart;
      const uint64_t offset = sourceRow * sourceRowBytes +
                              uint64_t(step.firstGroup) * unit;
      uint8_t *to = input + (begin - step.firstRow) * rowBytes;
      if (step.groups == groups) {
        tensor.read(offset, {to, (end - begin) * rowBytes});
      } else {
        for (uint32_t row = 0; row < end - begin; ++row)
          tensor.read(offset + row * sourceRowBytes, {to + row * rowBytes, rowBytes});
      }
    }
    partStart += part.rows;
  }
  if (step.firstRow + step.rows > partStart) {
    const uint32_t gathered = std::max(step.firstRow, partStart) - step.firstRow;
    std::memset(input + gathered * rowBytes, 0, (step.rows - gathered) * rowBytes);
  }
}

// Transposes 256 rows of `groups` groups of Unit bytes, rowBytes apart, into
// `groups` groups of 256 rows.
template <uint32_t Unit> void transposeTile(const uint8_t *rows, uint64_t rowBytes, uint32_t groups, uint8_t *to) {
  for (uint32_t group = 0; group < groups; ++group)
    for (uint32_t row = 0; row < kQ4StorageN; ++row)
      std::memcpy(to + (uint64_t(group) * kQ4StorageN + row) * Unit, rows + row * rowBytes + uint64_t(group) * Unit,
                  Unit);
}

// Reorders a step of a projection's field into the field's [rows / 256]
// [groups][256] tiles of unit bytes, the first expert's at `field` and each
// later one's a whole expert after it; rows past the parts are zero.
void writeProjectionStep(const Section &section, const Step &step, uint32_t unit, uint8_t *field,
                         std::vector<uint8_t> &input) {
  const uint32_t groups = section.columns / kQ4GroupElements;
  const uint64_t rowBytes = uint64_t(step.groups) * unit;
  const uint64_t expertRowBytes = uint64_t(step.rows) * rowBytes;
  if (input.size() < step.experts * expertRowBytes) input.resize(step.experts * expertRowBytes);
  gatherRows(section, step, unit, input.data());
  // Scales and biases, 4-bit and 8-bit codes.
  if (unit != 2 && unit != 32 && unit != 64) throw std::logic_error("unsupported affine group bytes");
  const auto transpose = unit == 2 ? transposeTile<2> : unit == 32 ? transposeTile<32> : transposeTile<64>;
  for (uint32_t expert = 0; expert < step.experts; ++expert) {
    uint8_t *expertField = field + uint64_t(expert) * (section.bytes / section.experts);
    for (uint32_t tile = 0; tile < step.rows / kQ4StorageN; ++tile)
      transpose(input.data() + expert * expertRowBytes + uint64_t(tile) * kQ4StorageN * rowBytes, rowBytes,
                step.groups,
                expertField +
                    (uint64_t(step.firstRow / kQ4StorageN + tile) * groups + step.firstGroup) * kQ4StorageN * unit);
  }
}

float bfloat16Value(const uint8_t *bytes) {
  uint16_t bits;
  std::memcpy(&bits, bytes, sizeof bits);
  return std::bit_cast<float>(uint32_t(bits) << 16);
}

// An IEEE binary16 value as float.
float halfValue(const uint8_t *bytes) {
  uint16_t bits;
  std::memcpy(&bits, bytes, sizeof bits);
  const uint32_t mantissa = bits & 0x3FF;
  const uint32_t exponent = (bits >> 10) & 0x1F;
  float value;
  if (exponent == 0x1F)
    value = mantissa ? std::numeric_limits<float>::quiet_NaN()
                     : std::numeric_limits<float>::infinity();
  else if (!exponent)
    value = std::ldexp(static_cast<float>(mantissa), -24);
  else
    value = std::ldexp(static_cast<float>(mantissa + 1024),
                       static_cast<int>(exponent) - 25);
  return bits & 0x8000 ? -value : value;
}

// The BF16 nearest a finite value, ties to even.
uint16_t nearestBfloat16(float value) {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  return static_cast<uint16_t>((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

// A group of 64 BF16 weights as MLX's affine quantization rounds it to 4 bits
// (mlx.core.quantize, its Metal kernel), in float: the range runs from the
// minimum to the maximum or 0, whichever is greater, the end of the range
// farther from zero is the bias, the scale is adjusted so that 0 falls on a
// code unless that code is 0, each code is round((w - bias) / scale), halves
// away from zero, clamped to [0, 15], and scale and bias are stored as BF16.
// The loops have no early exit, so they vectorize; the sign of a zero
// minimum or maximum, which the order of a vector reduction may change, does
// not reach any output.

// Quantizes a step of a BF16 projection into its codes, scales and biases at
// fields, each in [rows / 256][groups][256] tiles of its group bytes.
void writeQuantizedStep(const Section &section, const Step &step, const std::array<uint8_t *, 3> &fields,
                        std::vector<uint8_t> &input) {
  const uint32_t groups = section.columns / kQ4GroupElements;
  const auto unit = groupBytes(section);
  const uint64_t rowBytes = uint64_t(step.groups) * kBfloat16GroupBytes;
  if (input.size() < step.rows * rowBytes) input.resize(step.rows * rowBytes);
  gatherRows(section, step, kBfloat16GroupBytes, input.data());
  for (uint32_t row = 0; row < step.rows; ++row) {
    const uint32_t sourceRow = step.firstRow + row;
    for (uint32_t group = 0; group < step.groups; ++group) {
      const uint64_t at = (uint64_t(sourceRow / kQ4StorageN) * groups + step.firstGroup + group) * kQ4StorageN +
                          sourceRow % kQ4StorageN;
      uint16_t scale, bias;
      quantizeGroup(input.data() + row * rowBytes + uint64_t(group) * kBfloat16GroupBytes, fields[0] + at * unit[0],
                    scale, bias);
      std::memcpy(fields[1] + at * unit[1], &scale, sizeof scale);
      std::memcpy(fields[2] + at * unit[2], &bias, sizeof bias);
    }
  }
}

// float(-exp(double(A_log))) of a BF16, F16 or F32 vector into destination.
void writeDecay(const Section &section, uint8_t *destination, std::vector<uint8_t> &input) {
  const SourceTensor &tensor = *section.input.tensor;
  if (input.size() < tensor.bytes) input.resize(tensor.bytes);
  tensor.read(0, {input.data(), tensor.bytes});
  for (uint64_t i = 0; i < section.bytes / sizeof(float); ++i) {
    float logarithm;
    if (tensor.dtype == "BF16") logarithm = bfloat16Value(input.data() + i * kBFloat16Bytes);
    else if (tensor.dtype == "F16") logarithm = halfValue(input.data() + i * kBFloat16Bytes);
    else std::memcpy(&logarithm, input.data() + i * 4, 4);
    const auto value = static_cast<float>(-std::exp(static_cast<double>(logarithm)));
    if (!std::isfinite(value)) throw std::runtime_error("non-finite GDN decay");
    std::memcpy(destination + i * sizeof(float), &value, sizeof value);
  }
}

} // namespace

void quantizeGroup(const uint8_t *weights, uint8_t *codes, uint16_t &scale, uint16_t &bias) {
  std::array<float, kQ4GroupElements> w;
  bool finite = true;
  for (size_t i = 0; i < w.size(); ++i) {
    w[i] = bfloat16Value(weights + i * kBFloat16Bytes);
    finite &= std::isfinite(w[i]);
  }
  if (!finite) throw std::runtime_error("non-finite weight in a BF16 projection");
  float minimum = w[0], maximum = w[0];
  for (float value : w) {
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  maximum = std::max(0.0F, maximum);
  const bool minimumEdge = std::fabs(minimum) > std::fabs(maximum);
  float step = std::max((maximum - minimum) / 15.0F, 1e-7F);
  if (!minimumEdge) step = -step;
  const float edge = minimumEdge ? minimum : maximum;
  const float q0 = std::round(edge / step);
  float offset = 0.0F;
  if (q0 != 0.0F) {
    step = edge / q0;
    offset = edge;
  }
  std::array<uint8_t, kQ4GroupElements> code;
  for (size_t i = 0; i < w.size(); ++i)
    code[i] = static_cast<uint8_t>(std::clamp(std::round((w[i] - offset) / step), 0.0F, 15.0F));
  for (size_t i = 0; i < w.size(); i += 2) codes[i / 2] = static_cast<uint8_t>(code[i] | code[i + 1] << 4);
  scale = nearestBfloat16(step);
  bias = nearestBfloat16(offset);
}

namespace {

void writeImage(std::span<uint8_t> destination, const Image &image, metal::MetalBackend *backend,
                const metal::MetalBuffer *buffer) {
  if (destination.size() != image.bytes) throw std::invalid_argument("affine image destination size differs");
  const auto header = weightFileHeader(image.magic, image.layer, image.type);
  std::vector<std::pair<uint64_t, uint64_t>> extents{{0, header.size()}};
  for (const Section &section : image.sections) extents.emplace_back(section.offset, section.bytes);
  zeroUnwritten(destination, std::move(extents));
  std::memcpy(destination.data(), header.data(), header.size());
  // Every task writes bytes of its own and stages through its thread's
  // buffer; a Block section whose parts are stored planes writes its tiles
  // on the GPU instead, staged through writeBlockGpuChunks' buffers.
  std::vector<std::function<void(std::vector<uint8_t> &)>> tasks;
  std::vector<BlockGpuChunk> gpuChunks;
  for (const Section &section : image.sections) {
    uint8_t *const at = destination.data() + section.offset;
    const uint64_t fieldRows = uint64_t(section.rows) * (section.columns / kQ4GroupElements);
    switch (section.kind) {
    case SectionKind::Copy:
      if (section.input.dtypes.front() == "BF16" &&
          section.input.tensor->dtype == "F16") {
        // An fp16 oMLX source's float tensors: each element narrows to
        // the bf16 the image format keeps (OqWrite.cpp's metaValue rounds
        // the same way).
        for (uint64_t from = 0; from < section.bytes; from += kLoadStepBytes) {
          const uint64_t bytes = std::min(kLoadStepBytes, section.bytes - from);
          tasks.push_back([&section, at, from, bytes](std::vector<uint8_t> &input) {
            input.resize(bytes);
            section.input.tensor->read(from, {input.data(), bytes});
            for (uint64_t i = 0; i + sizeof(uint16_t) <= bytes; i += sizeof(uint16_t)) {
              const uint16_t value = nearestBfloat16(halfValue(input.data() + i));
              std::memcpy(at + from + i, &value, sizeof value);
            }
          });
        }
        break;
      }
      for (uint64_t from = 0; from < section.bytes; from += kLoadStepBytes) {
        const uint64_t bytes = std::min(kLoadStepBytes, section.bytes - from);
        tasks.push_back([&section, at, from, bytes](std::vector<uint8_t> &) {
          section.input.tensor->read(from, {at + from, bytes});
        });
      }
      break;
    case SectionKind::Decay:
      tasks.push_back([&section, at](std::vector<uint8_t> &input) { writeDecay(section, at, input); });
      break;
    case SectionKind::Projection:
    case SectionKind::OqAffine: {
      // OqAffine leads the same planes with a 16 KiB descriptor block marking
      // them ggml::kAffineQ4 so the oQ reader picks them by type.
      const uint64_t planes = section.kind == SectionKind::OqAffine
                                  ? kWeightFileAlignment : 0;
      if (planes) {
        for (const ProjectionPart &part : section.parts)
          for (size_t index = 1; index < part.fields.size(); ++index)
            if (!part.fields[index].tensor ||
                part.fields[index].tensor->dtype != "BF16")
              throw WeightStoreError(
                  "oQ affine tiles store BF16 scales and biases");
        tasks.push_back([&section, at](std::vector<uint8_t> &) {
          GgufTensorDescriptor descriptor{};
          descriptor.type = ggml::kAffineQ4;
          descriptor.outputSize = static_cast<uint32_t>(section.rows);
          descriptor.inputSize = section.columns;
          std::memcpy(at, &descriptor, sizeof descriptor);
          std::memset(at + sizeof descriptor, 0,
                      kWeightFileAlignment - sizeof descriptor);
        });
      }
      // Each expert's fields follow one another; field is expert 0's.
      const auto unit = groupBytes(section);
      const uint64_t planeBytes = section.bytes - planes;
      uint8_t *field = at + planes;
      for (uint32_t index = 0; index < unit.size(); ++index) {
        for (const Step &step : steps(section, index, unit[index]))
          tasks.push_back([&section, step, unit = unit[index],
                           field = field + uint64_t(step.firstExpert) * (planeBytes / section.experts)](
                              std::vector<uint8_t> &input) { writeProjectionStep(section, step, unit, field, input); });
        field += fieldRows * unit[index];
      }
      break;
    }
    case SectionKind::Block:
      if (backend && buffer && blockStoredPlanes(section))
        addBlockGpuTasks(section, at, tasks, gpuChunks);
      else
        addBlockTasks(section, at, tasks);
      break;
    case SectionKind::Oq:
      oq::addTasks(section, at, tasks);
      break;
    case SectionKind::Quantize: {
      const auto unit = groupBytes(section);
      const std::array<uint8_t *, 3> fields{at, at + fieldRows * unit[0], at + fieldRows * (unit[0] + unit[1])};
      for (const Step &step : steps(section, 0, kBfloat16GroupBytes))
        tasks.push_back([&section, step, fields](std::vector<uint8_t> &input) {
          writeQuantizedStep(section, step, fields, input);
        });
      break;
    }
    }
  }
  if (gpuChunks.empty()) {
    std::vector<std::vector<uint8_t>> staging(loadThreads());
    parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](staging[thread]); });
    return;
  }
  // The CPU writes ride the load threads while this thread stages the GPU
  // chunks' planes and submits their dispatches (submissions stay on the
  // backend's one thread).
  std::exception_ptr taskFailure;
  std::thread workers([&] {
    try {
      std::vector<std::vector<uint8_t>> staging(loadThreads());
      parallelFor(tasks.size(), [&](size_t index, unsigned thread) { tasks[index](staging[thread]); });
    } catch (...) {
      taskFailure = std::current_exception();
    }
  });
  try {
    writeBlockGpuChunks(*backend, *buffer, gpuChunks);
  } catch (...) {
    workers.join();
    throw;
  }
  workers.join();
  if (taskFailure) std::rethrow_exception(taskFailure);
}

} // namespace

void writeAffineImage(std::span<uint8_t> destination, const Image &image) {
  writeImage(destination, image, nullptr, nullptr);
}

void writeAffineImage(metal::MetalBackend &backend, const metal::MetalBuffer &buffer, const Image &image) {
  writeImage(contentsOf(buffer), image, &backend, &buffer);
}

namespace {

bool digestName(const std::string &name) {
  if (name.size() != 40 && name.size() != 64) return false;
  for (const unsigned char c : name)
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  return true;
}

// One shard's contribution to the stamp. Owned assemblies link each shard
// to .blobs/<content digest>, whose basename is the digest the store
// already verified; a legacy or direct source, whose filename is not that
// digest, keeps the size-and-mtime identity it always had.
std::string shardStamp(const std::filesystem::path &path) {
  std::error_code error;
  const std::filesystem::path link = std::filesystem::read_symlink(path, error);
  if (!error && digestName(link.filename().string()))
    return path.filename().string() + " digest " + link.filename().string() + "\n";
  error.clear();
  return path.filename().string() + " stat " +
         std::to_string(std::filesystem::file_size(path, error)) + " " +
         std::to_string(static_cast<long long>(
             std::filesystem::last_write_time(path, error).time_since_epoch().count())) +
         "\n";
}

} // namespace

std::string packedStamp(const std::filesystem::path &directory,
                        const std::vector<Image> &images) {
  std::string stamp;
  std::vector<std::filesystem::path> shards;
  for (const auto &entry : std::filesystem::directory_iterator(directory))
    if (entry.path().extension() == ".safetensors")
      shards.push_back(entry.path());
  std::sort(shards.begin(), shards.end());
  // A thin assembly's shard list persists when the payload symlinks are
  // dropped. The installer writes the exact shard stamp lines, so the key is
  // identical before and after the drop.
  std::ifstream persisted(directory / "packed-sources");
  if (persisted) {
    std::ostringstream lines;
    lines << persisted.rdbuf();
    stamp += lines.str();
  } else {
    for (const std::filesystem::path &path : shards) stamp += shardStamp(path);
  }
  // RICHENGINE_OQ_I4B's direct 4-bit planes intentionally reuse the legacy
  // AF4 byte counts after storing bf16 scale/bias meta. Byte size therefore
  // cannot distinguish the two plane layouts; the authoring mode is part of
  // the cache key.
  stamp += oqI4bEnabled() ? "oq-i4b\n" : "oq-staged\n";
  for (const Image &image : images) {
    stamp += image.name + " " + image.magic + " " + std::to_string(image.layer) +
             " " + std::to_string(image.type) + " " + std::to_string(image.bytes);
    // The section kinds: a plan's layout may change at the same byte sizes.
    for (const Section &section : image.sections)
      stamp += " " + std::to_string(static_cast<uint32_t>(section.kind));
    stamp += "\n";
  }
  return stamp;
}

namespace {

std::filesystem::path sharedPackedCacheRoot() {
  // The server exports RICHENGINE_PACKED_CACHE_ROOT so its configured cache
  // location reaches the engine. Direct engine invocations use the same
  // per-user default; an explicitly empty value keeps the legacy in-package
  // behavior only for writes, while old in-package caches remain readable.
  if (const char *configured = std::getenv("RICHENGINE_PACKED_CACHE_ROOT"))
    return *configured ? std::filesystem::path(configured) : std::filesystem::path();
  const char *home = std::getenv("HOME");
  if (!home || !*home) return {};
  const std::filesystem::path user(home);
#ifdef __APPLE__
  return user / "Library/Caches/RichEngine/packed";
#else
  if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg)
    return std::filesystem::path(xdg) / "RichEngine/packed";
  return user / ".cache/RichEngine/packed";
#endif
}

std::filesystem::path sharedPackedCacheDirectory(
    const std::filesystem::path &sourceDirectory,
    const std::vector<Image> &images) {
  const std::filesystem::path root = sharedPackedCacheRoot();
  if (root.empty()) return {};
  return root / weightDigest(packedStamp(sourceDirectory, images));
}

// The assembly using a shared cache entry, when sourceDirectory is one
// assembly's target directory. The packed-cache garbage collector keeps an
// entry while one of these markers names a live assembly.
std::string packedOwnerName(const std::filesystem::path &sourceDirectory) {
  const std::filesystem::path assembly = sourceDirectory.parent_path();
  if (assembly.parent_path().filename() != ".resolved") return {};
  const std::string name = assembly.filename().string();
  return digestName(name) && name.size() == 64 ? name : std::string();
}

std::string engineFingerprint() {
#ifdef __APPLE__
  char executable[PROC_PIDPATHINFO_MAXSIZE];
  if (proc_pidpath(getpid(), executable, sizeof(executable)) <= 0) return {};
  struct stat binary {};
  if (stat(executable, &binary)) return {};
  const uint64_t binaryNs = uint64_t(binary.st_mtimespec.tv_sec) * 1000000000ull +
                            uint64_t(binary.st_mtimespec.tv_nsec);
  std::string fingerprint = std::to_string(binary.st_size) + ":" + std::to_string(binaryNs) + ":";
  struct stat metallib {};
  const std::filesystem::path metal = std::filesystem::path(executable).parent_path() / "richengine.metallib";
  if (!stat(metal.c_str(), &metallib)) {
    const uint64_t metalNs = uint64_t(metallib.st_mtimespec.tv_sec) * 1000000000ull +
                             uint64_t(metallib.st_mtimespec.tv_nsec);
    fingerprint += std::to_string(metallib.st_size) + ":" + std::to_string(metalNs);
  }
  return fingerprint;
#else
  return {};
#endif
}

void registerPackedMarker(const std::filesystem::path &cacheDirectory,
                          const std::filesystem::path &sourceDirectory,
                          const char *kind) {
  const std::string owner = packedOwnerName(sourceDirectory);
  if (owner.empty()) return;
  std::error_code error;
  const std::filesystem::path markers = cacheDirectory / kind;
  std::filesystem::create_directories(markers, error);
  if (error) return;
  const std::filesystem::path marker = markers / owner;
  const std::string contents =
      sourceDirectory.parent_path().string() + "\n" + engineFingerprint() + "\n";
  // A present marker stands only while it says what this engine would write:
  // the validation fingerprint a rebuild refreshes reaches the marker on the
  // engine's first successful read, instead of stranding the thin install it
  // validated on the previous binary's.
  {
    std::ifstream existing(marker);
    std::ostringstream current;
    current << existing.rdbuf();
    if (existing && current.str() == contents) return;
  }
  const std::filesystem::path tmp = markers / (owner + ".tmp");
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (out) out << sourceDirectory.parent_path().string() << "\n" << engineFingerprint() << "\n";
    if (!out) {
      std::filesystem::remove(tmp, error);
      return;
    }
  }
  std::filesystem::rename(tmp, marker, error);
  std::filesystem::remove(tmp, error);
}

void registerPackedOwner(const std::filesystem::path &cacheDirectory,
                         const std::filesystem::path &sourceDirectory) {
  registerPackedMarker(cacheDirectory, sourceDirectory, ".owners");
}

void registerPackedValidation(const std::filesystem::path &cacheDirectory,
                              const std::filesystem::path &sourceDirectory) {
  if (cacheDirectory != sourceDirectory)
    registerPackedMarker(cacheDirectory, sourceDirectory, ".validated");
}

bool packedCacheUsableAt(const std::filesystem::path &cacheDirectory,
                         const std::filesystem::path &sourceDirectory,
                         const std::vector<Image> &images) {
  std::ifstream stamp(cacheDirectory / ".packed");
  std::ostringstream contents;
  contents << stamp.rdbuf();
  if (contents.str() != packedStamp(sourceDirectory, images)) return false;
  for (const Image &image : images) {
    std::error_code error;
    if (std::filesystem::file_size(cacheDirectory / image.name, error) != image.bytes ||
        error)
      return false;
  }
  return true;
}

} // namespace

std::filesystem::path packedReadDirectory(const std::filesystem::path &directory,
                                          const std::vector<Image> &images) {
  const std::filesystem::path shared = sharedPackedCacheDirectory(directory, images);
  if (!shared.empty() && packedCacheUsableAt(shared, directory, images)) {
    registerPackedOwner(shared, directory);
    registerPackedValidation(shared, directory);
    return shared;
  }
  if (packedCacheUsableAt(directory, directory, images)) return directory;
  return {};
}

std::filesystem::path packedWriteDirectory(const std::filesystem::path &directory,
                                           const std::vector<Image> &images) {
  const std::filesystem::path shared = sharedPackedCacheDirectory(directory, images);
  if (!shared.empty()) {
    std::error_code error;
    std::filesystem::create_directories(shared, error);
    if (!error) {
      registerPackedOwner(shared, directory);
      return shared;
    }
  }
  return directory;
}

void cachePackedImage(const std::filesystem::path &path,
                      std::span<const uint8_t> bytes) {
  std::error_code error;
  if (!error && std::filesystem::file_size(path, error) == bytes.size()) return;
  const std::filesystem::path tmp(path.string() + ".tmp");
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (out)
      out.write(reinterpret_cast<const char *>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    if (!out) {
      std::filesystem::remove(tmp, error);
      return;
    }
  }
  std::filesystem::rename(tmp, path, error);
}

void refreshPackedStamp(const std::filesystem::path &cacheDirectory,
                        const std::filesystem::path &sourceDirectory,
                        const std::vector<Image> &images) {
  std::error_code error;
  for (const Image &image : images)
    if (std::filesystem::file_size(cacheDirectory / image.name, error) != image.bytes ||
        error)
      return;
  const std::string stamp = packedStamp(sourceDirectory, images);
  const std::filesystem::path tmp = cacheDirectory / ".packed.tmp";
  {
    std::ofstream out(tmp, std::ios::trunc);
    if (out) out << stamp;
    if (!out) {
      std::filesystem::remove(tmp, error);
      return;
    }
  }
  std::filesystem::rename(tmp, cacheDirectory / ".packed", error);
  if (!error) registerPackedValidation(cacheDirectory, sourceDirectory);
}

} // namespace richengine::model::affine
