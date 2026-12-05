#include "model/Qwen4MtpRunner.hpp"

#include "Checked.hpp"
#include "Env.hpp"
#include "metal/abi/MtpForward.h"
#include "model/AffinePreparation.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightStore.hpp"
#include "ops/Linear.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <charconv>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <thread>

namespace richengine::model {
namespace {

using G = Qwen4MtpGeometry;

[[nodiscard]] uint64_t littleEndian64(const uint8_t *bytes) {
  uint64_t value = 0;
  for (unsigned shift = 0; shift < 64; shift += 8)
    value |= uint64_t{bytes[shift / 8]} << shift;
  return value;
}

struct HeaderParser final {
  std::string_view text;
  size_t at = 0;

  void space() {
    while (at < text.size() &&
           (text[at] == ' ' || text[at] == '\n' || text[at] == '\r' || text[at] == '\t'))
      ++at;
  }
  bool consume(char c) {
    space();
    if (at >= text.size() || text[at] != c) return false;
    ++at;
    return true;
  }
  void expect(char c, const char *what) {
    if (!consume(c)) throw std::runtime_error(std::string("malformed safetensors header: expected ") + what);
  }
  std::string string() {
    expect('"', "string");
    std::string result;
    while (at < text.size() && text[at] != '"') {
      if (text[at] == '\\') {
        ++at;
        if (at >= text.size()) break;
        // The tensor names in this artifact need no JSON escaping. Preserve
        // simple escapes rather than implementing a general JSON decoder.
        if (text[at] == 'n') result.push_back('\n');
        else if (text[at] == 't') result.push_back('\t');
        else result.push_back(text[at]);
        ++at;
      } else {
        result.push_back(text[at++]);
      }
    }
    expect('"', "closing string quote");
    return result;
  }
  uint64_t number() {
    space();
    const size_t first = at;
    while (at < text.size() && text[at] >= '0' && text[at] <= '9') ++at;
    if (first == at) throw std::runtime_error("malformed safetensors header: expected number");
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data() + first, text.data() + at, value);
    if (parsed.ec != std::errc()) throw std::runtime_error("malformed safetensors header: bad number");
    return value;
  }
  std::vector<uint64_t> numbers() {
    expect('[', "array");
    std::vector<uint64_t> result;
    space();
    if (consume(']')) return result;
    for (;;) {
      result.push_back(number());
      if (consume(']')) return result;
      expect(',', "array comma");
    }
  }
  void skipValue() {
    space();
    if (at < text.size() && text[at] == '"') {
      static_cast<void>(string());
      return;
    }
    if (at < text.size() && text[at] == '[') {
      static_cast<void>(numbers());
      return;
    }
    if (at < text.size() && text[at] == '{') {
      expect('{', "object");
      space();
      if (consume('}')) return;
      for (;;) {
        static_cast<void>(string());
        expect(':', "object colon");
        skipValue();
        if (consume('}')) return;
        expect(',', "object comma");
      }
    }
    while (at < text.size() && text[at] != ',' && text[at] != '}') ++at;
  }
};

[[nodiscard]] std::vector<Qwen4MtpTensor> parseSafetensorsHeader(WeightSource &source,
                                                                 uint64_t &dataBytes) {
  std::array<uint8_t, 8> lengthBytes{};
  readWeightBytes(source.descriptor(), 0, lengthBytes);
  const uint64_t headerBytes = littleEndian64(lengthBytes.data());
  if (!headerBytes || headerBytes > 16 * 1024 * 1024 ||
      8 + headerBytes > source.bytes())
    throw std::runtime_error("invalid safetensors header length");
  std::vector<uint8_t> bytes(headerBytes + 1);
  readWeightBytes(source.descriptor(), 8, {bytes.data(), headerBytes});
  bytes[headerBytes] = 0;
  HeaderParser parser{std::string_view(reinterpret_cast<const char *>(bytes.data()), headerBytes)};
  parser.expect('{', "root object");
  std::vector<Qwen4MtpTensor> tensors;
  parser.space();
  if (!parser.consume('}')) {
    for (;;) {
      const std::string name = parser.string();
      parser.expect(':', "tensor colon");
      parser.expect('{', "tensor object");
      Qwen4MtpTensor tensor;
      tensor.name = name;
      bool dtype = false, shape = false, offsets = false;
      parser.space();
      if (!parser.consume('}')) {
        for (;;) {
          const std::string field = parser.string();
          parser.expect(':', "field colon");
          if (field == "dtype") {
            tensor.dtype = parser.string();
            dtype = true;
          } else if (field == "shape") {
            tensor.shape = parser.numbers();
            shape = true;
          } else if (field == "data_offsets") {
            const std::vector<uint64_t> range = parser.numbers();
            if (range.size() != 2 || range[1] < range[0])
              throw std::runtime_error("malformed safetensors data_offsets");
            tensor.offset = range[0];
            tensor.bytes = range[1] - range[0];
            offsets = true;
          } else {
            parser.skipValue();
          }
          if (parser.consume('}')) break;
          parser.expect(',', "tensor field comma");
        }
      }
      if (name != "__metadata__") {
        if (!dtype || !shape || !offsets)
          throw std::runtime_error("safetensors tensor misses dtype, shape or data_offsets");
        tensors.push_back(std::move(tensor));
      }
      if (parser.consume('}')) break;
      parser.expect(',', "root comma");
    }
  }
  std::sort(tensors.begin(), tensors.end(), [](const auto &a, const auto &b) { return a.offset < b.offset; });
  uint64_t end = 0;
  for (const Qwen4MtpTensor &tensor : tensors) {
    if (tensor.offset < end) throw std::runtime_error("overlapping safetensors tensor extents");
    end = std::max(end, tensor.offset + tensor.bytes);
  }
  dataBytes = end;
  source.setDataOffset(8 + headerBytes);
  if (source.dataOffset() + dataBytes > source.bytes())
    throw std::runtime_error("safetensors tensor data extends past the file");
  return tensors;
}

[[nodiscard]] bool shapeIs(const Qwen4MtpTensor &tensor, std::initializer_list<uint64_t> shape) {
  return tensor.shape.size() == shape.size() &&
         std::equal(tensor.shape.begin(), tensor.shape.end(), shape.begin());
}

void requireShape(const Qwen4MtpCheckpoint &checkpoint, std::string_view name,
                  std::initializer_list<uint64_t> shape) {
  const Qwen4MtpTensor &tensor = checkpoint.require(name);
  if (tensor.dtype != "BF16" || !shapeIs(tensor, shape)) {
    std::ostringstream error;
    error << "MTP tensor " << name << " has dtype " << tensor.dtype << " shape [";
    for (size_t i = 0; i < tensor.shape.size(); ++i) {
      if (i) error << ',';
      error << tensor.shape[i];
    }
    error << "]";
    throw std::runtime_error(error.str());
  }
  uint64_t elements = 1;
  for (uint64_t dimension : tensor.shape) elements *= dimension;
  if (tensor.bytes != elements * kBFloat16Bytes)
    throw std::runtime_error("MTP tensor byte extent does not match its BF16 shape");
}

[[nodiscard]] metal::MetalBuffer copyTensor(metal::MetalBackend &backend,
                                            const Qwen4MtpCheckpoint &checkpoint,
                                            std::string_view name,
                                            std::string_view label) {
  const Qwen4MtpTensor &tensor = checkpoint.require(name);
  metal::MetalBuffer result = backend.allocateBuffer(tensor.bytes, metal::BufferStorage::Shared, label);
  checkpoint.readTensor(name, {static_cast<uint8_t *>(result.contents()), tensor.bytes});
  return result;
}

[[nodiscard]] ops::Projection bf16Projection(metal::MetalBuffer values,
                                             uint32_t outputSize, uint32_t inputSize) {
  ops::QuantizedSegment segment{std::move(values), {}, {}, outputSize, inputSize, 0,
                                ops::QuantizedSegment::kBfloat16, {}};
  return {outputSize, inputSize, ops::BlockWeights{{std::move(segment)}}};
}

[[nodiscard]] ops::Projection bf16Projection(metal::MetalBackend &backend,
                                             const Qwen4MtpCheckpoint &checkpoint,
                                             std::string_view name,
                                             uint32_t outputSize, uint32_t inputSize,
                                             std::string_view label) {
  return bf16Projection(copyTensor(backend, checkpoint, name, label), outputSize, inputSize);
}

[[nodiscard]] metal::MetalBuffer bf16ToFp32Tensor(metal::MetalBackend &backend,
                                                  const Qwen4MtpCheckpoint &checkpoint,
                                                  std::string_view name,
                                                  uint64_t elements,
                                                  std::string_view label) {
  const Qwen4MtpTensor &tensor = checkpoint.require(name);
  if (tensor.bytes != elements * kBFloat16Bytes)
    throw std::runtime_error("MTP fp32 conversion tensor size mismatch");
  std::vector<uint8_t> input(tensor.bytes);
  checkpoint.readTensor(name, input);
  metal::MetalBuffer result = backend.allocateBuffer(elements * sizeof(float),
                                                     metal::BufferStorage::Shared, label);
  auto *out = static_cast<uint8_t *>(result.contents());
  for (uint64_t i = 0; i < elements; ++i) {
    const uint32_t bits = (uint32_t(input[i * 2]) | uint32_t(input[i * 2 + 1]) << 8) << 16;
    std::memcpy(out + i * sizeof(float), &bits, sizeof(bits));
  }
  return result;
}

[[nodiscard]] ops::Projection fp32ProjectionFromBf16(metal::MetalBackend &backend,
                                                     const Qwen4MtpCheckpoint &checkpoint,
                                                     std::string_view name,
                                                     uint32_t outputSize, uint32_t inputSize,
                                                     std::string_view label) {
  metal::MetalBuffer values = bf16ToFp32Tensor(
      backend, checkpoint, name, uint64_t{outputSize} * inputSize, label);
  ops::QuantizedSegment segment{std::move(values), {}, {}, outputSize, inputSize, 0,
                                ops::QuantizedSegment::kFloat32, {}};
  ops::Projection result{outputSize, inputSize, ops::BlockWeights{{std::move(segment)}}};
  result.destination = ops::FloatOutput::Float32;
  return result;
}

[[nodiscard]] ops::NormWeights bf16Norm(metal::MetalBackend &backend,
                                        const Qwen4MtpCheckpoint &checkpoint,
                                        std::string_view name,
                                        std::string_view label) {
  return {copyTensor(backend, checkpoint, name, label), false, 1e-6F};
}

[[nodiscard]] metal::MetalBuffer fp32VectorFromBf16(metal::MetalBackend &backend,
                                                    const Qwen4MtpCheckpoint &checkpoint,
                                                    std::string_view name,
                                                    uint64_t elements,
                                                    std::string_view label) {
  return bf16ToFp32Tensor(backend, checkpoint, name, elements, label);
}

[[nodiscard]] constexpr uint32_t paddedRows(uint32_t rows) {
  return (rows + kQ4StorageN - 1) / kQ4StorageN * kQ4StorageN;
}

[[nodiscard]] uint64_t slabStride(uint32_t rows, uint32_t columns) {
  return q4PackedBytes(rows, columns);
}

void quantizeRowsIntoSlab(const uint8_t *source, uint32_t logicalRows,
                          uint32_t storedRows, uint32_t columns,
                          uint8_t *destination) {
  const uint32_t groups = columns / kQ4GroupElements;
  const uint64_t elements = uint64_t{storedRows} * columns;
  const uint64_t codesBytes = elements / 2;
  const uint64_t metaBytes = elements / 32;
  std::vector<uint8_t> zeros(uint64_t{columns} * kBFloat16Bytes, 0);
  for (uint32_t row = 0; row < storedRows; ++row) {
    const uint8_t *input = row < logicalRows
                               ? source + uint64_t{row} * columns * kBFloat16Bytes
                               : zeros.data();
    for (uint32_t group = 0; group < groups; ++group) {
      const uint64_t at = (uint64_t{row / kQ4StorageN} * groups + group) * kQ4StorageN +
                          row % kQ4StorageN;
      uint16_t scale = 0, bias = 0;
      affine::quantizeGroup(input + uint64_t{group} * kQ4GroupElements * kBFloat16Bytes,
                    destination + at * (kQ4GroupElements / 2), scale, bias);
      std::memcpy(destination + codesBytes + at * kBFloat16Bytes, &scale, sizeof(scale));
      std::memcpy(destination + codesBytes + metaBytes + at * kBFloat16Bytes,
                  &bias, sizeof(bias));
    }
  }
}

struct ExpertCacheHeader final {
  std::array<char, 8> magic{'Q', 'M', 'T', 'P', 'Q', '4', '0', '1'};
  uint64_t slabBytes[3]{};
  uint32_t logicalRows[3]{};
  uint32_t storedRows[3]{};
  uint32_t columns[3]{};
  uint8_t reserved[104]{};
};
static_assert(std::is_trivially_copyable_v<ExpertCacheHeader>);

struct SlabSpec final {
  std::string_view source;
  uint32_t rowOffset;
  uint32_t logicalRows;
  uint32_t storedRows;
  uint32_t columns;
  std::string_view label;
};

[[nodiscard]] std::array<SlabSpec, 3> slabSpecs() {
  return {{
      {"mtp.layers.0.mlp.experts.gate_up_proj", 0, G::expertIntermediateSize,
       paddedRows(G::expertIntermediateSize), G::hiddenSize, "mtp-experts-gate-q4"},
      {"mtp.layers.0.mlp.experts.gate_up_proj", G::expertIntermediateSize,
       G::expertIntermediateSize, paddedRows(G::expertIntermediateSize),
       G::hiddenSize, "mtp-experts-up-q4"},
      {"mtp.layers.0.mlp.experts.down_proj", 0, G::hiddenSize,
       G::hiddenSize, G::expertIntermediateSize, "mtp-experts-down-q4"},
  }};
}

[[nodiscard]] bool readCache(const std::filesystem::path &path,
                             metal::MetalBackend &backend,
                             std::array<Qwen4MtpExpertSlab, 3> &slabs) {
  std::error_code error;
  if (!std::filesystem::exists(path, error)) return false;
  std::ifstream input(path, std::ios::binary);
  if (!input) return false;
  ExpertCacheHeader header{};
  input.read(reinterpret_cast<char *>(&header), sizeof(header));
  if (!input || header.magic != ExpertCacheHeader{}.magic) return false;
  const auto specs = slabSpecs();
  uint64_t offset = sizeof(header);
  for (size_t index = 0; index < specs.size(); ++index) {
    const uint64_t expected = uint64_t{G::experts} * slabStride(specs[index].storedRows, specs[index].columns);
    if (header.slabBytes[index] != expected || header.logicalRows[index] != specs[index].logicalRows ||
        header.storedRows[index] != specs[index].storedRows || header.columns[index] != specs[index].columns)
      return false;
    metal::MetalBuffer buffer = backend.allocateBuffer(expected, metal::BufferStorage::Shared,
                                                       specs[index].label);
    input.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    input.read(static_cast<char *>(buffer.contents()), static_cast<std::streamsize>(expected));
    if (!input) return false;
    slabs[index] = {std::move(buffer), G::experts, specs[index].logicalRows,
                    specs[index].storedRows, specs[index].columns,
                    slabStride(specs[index].storedRows, specs[index].columns)};
    offset += expected;
  }
  return true;
}

void writeCache(const std::filesystem::path &path,
                const std::array<Qwen4MtpExpertSlab, 3> &slabs) {
  const std::filesystem::path temporary = path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create MTP expert cache");
    ExpertCacheHeader header{};
    output.seekp(sizeof(header), std::ios::beg);
    for (size_t index = 0; index < slabs.size(); ++index) {
      const uint64_t bytes = uint64_t{slabs[index].experts} * slabs[index].expertStrideBytes;
      header.slabBytes[index] = bytes;
      header.logicalRows[index] = slabs[index].outputSize;
      header.storedRows[index] = slabs[index].paddedOutputSize;
      header.columns[index] = slabs[index].inputSize;
      output.write(static_cast<const char *>(slabs[index].packed.contents()),
                   static_cast<std::streamsize>(bytes));
      if (!output) throw std::runtime_error("cannot write MTP expert cache");
    }
    output.seekp(0, std::ios::beg);
    output.write(reinterpret_cast<const char *>(&header), sizeof(header));
    if (!output) throw std::runtime_error("cannot finish MTP expert cache");
  }
  std::error_code error;
  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::filesystem::remove(temporary);
    throw std::runtime_error("cannot install MTP expert cache");
  }
}

[[nodiscard]] Qwen4MtpExpertSlab quantizeSlab(metal::MetalBackend &backend,
                                              const Qwen4MtpCheckpoint &checkpoint,
                                              const SlabSpec &spec) {
  const uint64_t stride = slabStride(spec.storedRows, spec.columns);
  const uint64_t bytes = uint64_t{G::experts} * stride;
  metal::MetalBuffer packed = backend.allocateBuffer(bytes, metal::BufferStorage::Shared, spec.label);
  auto *base = static_cast<uint8_t *>(packed.contents());
  const uint64_t sourceRows = spec.source == "mtp.layers.0.mlp.experts.gate_up_proj"
                                  ? G::fusedExpertIntermediateSize
                                  : G::hiddenSize;
  const uint64_t rowBytes = uint64_t{spec.columns} * kBFloat16Bytes;
  const uint64_t expertSourceBytes = sourceRows * rowBytes;
  unsigned workerCount = std::min<unsigned>(8, std::max(1u, std::thread::hardware_concurrency()));
  std::atomic<unsigned> nextExpert{0};
  std::atomic<bool> failed{false};
  std::exception_ptr failure;
  std::mutex failureMutex;
  const auto worker = [&] {
    std::vector<uint8_t> input(expertSourceBytes);
    for (;;) {
      const uint32_t expert = nextExpert.fetch_add(1, std::memory_order_relaxed);
      if (expert >= G::experts || failed.load(std::memory_order_relaxed)) return;
      try {
        checkpoint.readTensorRange(spec.source,
                                   uint64_t{expert} * expertSourceBytes + uint64_t{spec.rowOffset} * rowBytes,
                                   {input.data(), uint64_t{spec.logicalRows} * rowBytes});
        quantizeRowsIntoSlab(input.data(), spec.logicalRows, spec.storedRows,
                             spec.columns, base + uint64_t{expert} * stride);
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard lock(failureMutex);
        if (!failure) failure = std::current_exception();
        return;
      }
    }
  };
  std::vector<std::thread> workers;
  workers.reserve(workerCount);
  for (unsigned index = 0; index < workerCount; ++index) workers.emplace_back(worker);
  for (std::thread &thread : workers) thread.join();
  if (failure) std::rethrow_exception(failure);
  return {std::move(packed), G::experts, spec.logicalRows, spec.storedRows,
          spec.columns, stride};
}

void loadDenseProofExperts(metal::MetalBackend &backend,
                           const Qwen4MtpCheckpoint &checkpoint,
                           std::span<const uint32_t> expertIds,
                           Qwen4MtpDenseProofExperts &output) {
  if (expertIds.empty()) return;
  if (expertIds.size() > RICHENGINE_MTP_MAX_PROOF_EXPERTS)
    throw std::invalid_argument("too many dense MTP proof experts");
  std::vector<uint8_t> seen(G::experts, 0);
  for (const uint32_t expert : expertIds) {
    if (expert >= G::experts || seen[expert])
      throw std::invalid_argument("invalid or duplicate dense MTP proof expert id");
    seen[expert] = 1;
  }
  const uint32_t slots = static_cast<uint32_t>(expertIds.size());
  const uint64_t gateBytes = uint64_t{slots} * G::fusedExpertIntermediateSize *
                             G::hiddenSize * kBFloat16Bytes;
  const uint64_t downBytes = uint64_t{slots} * G::hiddenSize *
                             G::expertIntermediateSize * kBFloat16Bytes;
  output.gateUp = backend.allocateBuffer(gateBytes, metal::BufferStorage::Shared,
                                         "mtp-proof-experts-gateup");
  output.down = backend.allocateBuffer(downBytes, metal::BufferStorage::Shared,
                                       "mtp-proof-experts-down");
  output.ids = backend.allocateBuffer(uint64_t{slots} * sizeof(uint32_t),
                                      metal::BufferStorage::Shared,
                                      "mtp-proof-expert-ids");
  auto *gateBase = static_cast<uint8_t *>(output.gateUp.contents());
  auto *downBase = static_cast<uint8_t *>(output.down.contents());
  auto *ids = static_cast<uint32_t *>(output.ids.contents());
  if (!gateBase || !downBase || !ids)
    throw std::runtime_error("dense MTP proof expert buffers are not CPU-visible");
  const uint64_t expertGateBytes = uint64_t{G::fusedExpertIntermediateSize} *
                                   G::hiddenSize * kBFloat16Bytes;
  const uint64_t expertDownBytes = uint64_t{G::hiddenSize} *
                                   G::expertIntermediateSize * kBFloat16Bytes;
  for (uint32_t slot = 0; slot < slots; ++slot) {
    const uint32_t expert = expertIds[slot];
    checkpoint.readTensorRange(
        "mtp.layers.0.mlp.experts.gate_up_proj", uint64_t{expert} * expertGateBytes,
        {gateBase + uint64_t{slot} * expertGateBytes, expertGateBytes});
    checkpoint.readTensorRange(
        "mtp.layers.0.mlp.experts.down_proj", uint64_t{expert} * expertDownBytes,
        {downBase + uint64_t{slot} * expertDownBytes, expertDownBytes});
    ids[slot] = expert;
  }
  output.slots = slots;
}

// Full dense ablation load: every checkpoint expert resident as verbatim
// BF16 checkpoint rows in checkpoint-id order. The tensors are contiguous
// expert-major in the safetensors image, so each is one whole-tensor read
// into the resident buffer — 3.36 GiB gate/up plus 1.68 GiB down. This is
// the reference-precision expert execution form; it exists to measure what
// the affine Q4 slabs cost T1 quality, not as a production weight format.
void loadFullDenseExperts(metal::MetalBackend &backend,
                          const Qwen4MtpCheckpoint &checkpoint,
                          Qwen4MtpDenseProofExperts &output) {
  const Qwen4MtpTensor &gateUpTensor =
      checkpoint.require("mtp.layers.0.mlp.experts.gate_up_proj");
  const Qwen4MtpTensor &downTensor =
      checkpoint.require("mtp.layers.0.mlp.experts.down_proj");
  output.gateUp = backend.allocateBuffer(gateUpTensor.bytes, metal::BufferStorage::Shared,
                                         "mtp-dense-experts-gateup");
  output.down = backend.allocateBuffer(downTensor.bytes, metal::BufferStorage::Shared,
                                       "mtp-dense-experts-down");
  output.ids = backend.allocateBuffer(uint64_t{G::experts} * sizeof(uint32_t),
                                      metal::BufferStorage::Shared,
                                      "mtp-dense-expert-ids");
  if (!output.gateUp.contents() || !output.down.contents() || !output.ids.contents())
    throw std::runtime_error("full dense MTP expert buffers are not CPU-visible");
  checkpoint.readTensor("mtp.layers.0.mlp.experts.gate_up_proj",
                        {static_cast<uint8_t *>(output.gateUp.contents()),
                         gateUpTensor.bytes});
  checkpoint.readTensor("mtp.layers.0.mlp.experts.down_proj",
                        {static_cast<uint8_t *>(output.down.contents()),
                         downTensor.bytes});
  auto *ids = static_cast<uint32_t *>(output.ids.contents());
  for (uint32_t expert = 0; expert < G::experts; ++expert) ids[expert] = expert;
  output.slots = G::experts;
  output.identityIds = true;
}

[[nodiscard]] Qwen4MtpHyperWeights readHyper(metal::MetalBackend &backend,
                                             const Qwen4MtpCheckpoint &checkpoint,
                                             std::string_view prefix,
                                             bool inject,
                                             std::string_view label) {
  Qwen4MtpHyperWeights result;
  const std::string root(prefix);
  result.norm = bf16Norm(backend, checkpoint, root + ".hc_norm.weight", std::string(label) + "-norm");
  result.down = bf16Projection(backend, checkpoint, root + ".input_mix_weight_down.weight",
                               G::hyperRank, G::hyperWidth, std::string(label) + "-down");
  result.up = bf16Projection(backend, checkpoint, root + ".input_mix_weight_up.weight",
                             G::hyperWidth, G::hyperRank, std::string(label) + "-up");
  if (inject) {
    result.inject = fp32VectorFromBf16(backend, checkpoint, root + ".block_inject_weight.weight",
                                       uint64_t{G::hyperStreams} * G::hyperWidth,
                                       std::string(label) + "-inject");
  }
  return result;
}

enum ForwardScratchIndex : size_t {
  kEmbeddingNormed = 0,
  kEmbeddingProjected,
  kHiddenNormed,
  kHiddenProjected,
  kHyperNormed,
  kHyperLow,
  kHyperGate,
  kInjectionLogits,
  kIndexerProjection,
  kAttentionQGate,
  kAttentionKeyRaw,
  kAttentionInjection,
  kMlpInjection,
  kSharedGate,
  kSharedUp,
  kSharedActivated,
  kSharedDown,
  kSharedScalarLogits,
  kExpertActivated,
  kProofStatus,
  kWriteRows,
  kForwardScratchCount
};

[[nodiscard]] const metal::MetalBuffer &projectionPlane(const ops::Projection &projection,
                                                        uint32_t format,
                                                        const char *name) {
  const auto &segments = projection.blocks().segments;
  if (segments.size() != 1 || segments.front().formatId != format ||
      segments.front().outputSize != projection.outputSize ||
      segments.front().inputSize != projection.inputSize)
    throw std::invalid_argument(std::string("MTP projection is not one expected float segment: ") + name);
  return segments.front().plane0;
}

[[nodiscard]] MtpForwardParams forwardParams(uint32_t rows, uint32_t input,
                                             uint32_t output, uint32_t extra = 0) {
  return {rows, input, output, extra};
}

[[nodiscard]] MtpForwardContinuationParams continuationParams(
    uint32_t rows, uint32_t logicalStart, uint32_t contextStride,
    uint32_t maxBlocks) {
  return {rows, logicalStart, contextStride, maxBlocks};
}

void addElementwise(metal::CommandGraph &graph, std::string pipeline,
                    metal::BufferList buffers, const MtpForwardParams &params,
                    uint64_t elements) {
  constexpr uint64_t threads = 256;
  graph.add(std::move(pipeline), std::move(buffers), params,
            {(elements + threads - 1) / threads, 1, 1}, {threads, 1, 1});
}

void addLinearSimdgroup(metal::CommandGraph &graph, metal::MetalBuffer input,
                        const ops::Projection &weights, metal::MetalBuffer output,
                        uint32_t rows, bool fp32Weights, const char *name) {
  const uint32_t format =
      fp32Weights ? ops::QuantizedSegment::kFloat32 : ops::QuantizedSegment::kBfloat16;
  metal::MetalBuffer plane = projectionPlane(weights, format, name);
  const uint32_t width = rows <= 8 ? 16 : 8;
  if (!rows || rows > 32 || weights.outputSize % width ||
      weights.inputSize % 8)
    throw std::runtime_error(std::string("invalid MTP simdgroup projection ") + name);
  const std::string kernel = std::string(fp32Weights ? "mtp_linear_fp32_sg" : "mtp_linear_bf16_sg") +
      (rows <= 8 ? "_w16m8" : "_m32");
  graph.add(kernel, {std::move(input), std::move(plane), std::move(output)},
            forwardParams(rows, weights.inputSize, weights.outputSize),
            {weights.outputSize / width, 1, 1}, {512, 1, 1});
}

void addLinearBf16(metal::CommandGraph &graph, metal::MetalBuffer input,
                   const ops::Projection &weights, metal::MetalBuffer output,
                   uint32_t rows, const char *name) {
  addLinearSimdgroup(graph, std::move(input), weights, std::move(output), rows,
                     false, name);
}

void addScalarFp32(metal::CommandGraph &graph, metal::MetalBuffer input,
                   const ops::Projection &weights, metal::MetalBuffer output,
                   uint32_t rows, const char *name) {
  const MtpForwardParams params =
      forwardParams(rows, weights.inputSize, weights.outputSize);
  graph.add("mtp_linear_fp32_reduce",
            {std::move(input), projectionPlane(weights, ops::QuantizedSegment::kFloat32, name),
             std::move(output)},
            params, {rows * weights.outputSize, 1, 1}, {256, 1, 1});
}

void addLinearFp32(metal::CommandGraph &graph, metal::MetalBuffer input,
                   const ops::Projection &weights, metal::MetalBuffer output,
                   uint32_t rows, const char *name) {
  addLinearSimdgroup(graph, std::move(input), weights, std::move(output), rows,
                     true, name);
}

void requireForwardBytes(const metal::MetalBuffer &buffer, uint64_t elements,
                         uint64_t elementBytes, const char *name) {
  if (!buffer || buffer.sizeBytes() < elements * elementBytes)
    throw std::invalid_argument(std::string("MTP forward buffer missing or too small: ") + name);
}

} // namespace

Qwen4MtpCheckpoint::Qwen4MtpCheckpoint(const std::filesystem::path &path)
    : source_(path), dataBytes_(0), tensors_(parseSafetensorsHeader(source_, dataBytes_)) {}

const std::filesystem::path &Qwen4MtpCheckpoint::path() const noexcept { return source_.path(); }
const std::vector<Qwen4MtpTensor> &Qwen4MtpCheckpoint::tensors() const noexcept { return tensors_; }

const Qwen4MtpTensor *Qwen4MtpCheckpoint::find(std::string_view name) const noexcept {
  for (const Qwen4MtpTensor &tensor : tensors_)
    if (tensor.name == name) return &tensor;
  return nullptr;
}

const Qwen4MtpTensor &Qwen4MtpCheckpoint::require(std::string_view name) const {
  const Qwen4MtpTensor *tensor = find(name);
  if (!tensor) throw std::runtime_error("MTP checkpoint misses tensor: " + std::string(name));
  return *tensor;
}

void Qwen4MtpCheckpoint::validateInventory() const {
  if (tensors_.size() != 31) throw std::runtime_error("MTP checkpoint tensor count mismatch");
  requireShape(*this, "mtp.fc_embedding.weight", {G::hiddenSize, G::hiddenSize});
  requireShape(*this, "mtp.fc_hidden.weight", {G::hiddenSize, G::hiddenSize});
  requireShape(*this, "mtp.hyper_connection_mixer.hc_norm.weight", {G::hyperWidth});
  requireShape(*this, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", {G::hyperRank, G::hyperWidth});
  requireShape(*this, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", {G::hyperWidth, G::hyperRank});
  requireShape(*this, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", {G::hyperStreams, G::hyperWidth});
  requireShape(*this, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", {G::hyperWidth});
  requireShape(*this, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", {G::hyperRank, G::hyperWidth});
  requireShape(*this, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", {G::hyperWidth, G::hyperRank});
  requireShape(*this, "mtp.layers.0.mlp.experts.down_proj", {G::experts, G::hiddenSize, G::expertIntermediateSize});
  requireShape(*this, "mtp.layers.0.mlp.experts.gate_up_proj", {G::experts, G::fusedExpertIntermediateSize, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.mlp.gate.weight", {G::experts, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.mlp.shared_expert.down_proj.weight", {G::hiddenSize, G::expertIntermediateSize});
  requireShape(*this, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", {G::expertIntermediateSize, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.mlp.shared_expert.up_proj.weight", {G::expertIntermediateSize, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.mlp.shared_expert_gate.weight", {1, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", {G::hyperStreams, G::hyperWidth});
  requireShape(*this, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", {G::hyperWidth});
  requireShape(*this, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", {G::hyperRank, G::hyperWidth});
  requireShape(*this, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", {G::hyperWidth, G::hyperRank});
  requireShape(*this, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", {G::indexerProjectionWidth, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", {G::indexerHeadDimension});
  requireShape(*this, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", {G::indexerHeadDimension});
  requireShape(*this, "mtp.layers.0.self_attn.k_norm.weight", {G::attentionHeadDimension});
  requireShape(*this, "mtp.layers.0.self_attn.k_proj.weight", {G::attentionKvHeads * G::attentionHeadDimension, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.self_attn.o_proj.weight", {G::hiddenSize, G::attentionWidth});
  requireShape(*this, "mtp.layers.0.self_attn.q_norm.weight", {G::attentionHeadDimension});
  requireShape(*this, "mtp.layers.0.self_attn.q_proj.weight", {G::attentionQueryProjectionWidth, G::hiddenSize});
  requireShape(*this, "mtp.layers.0.self_attn.v_proj.weight", {G::attentionKvHeads * G::attentionHeadDimension, G::hiddenSize});
  requireShape(*this, "mtp.pre_fc_norm_embedding.weight", {G::hiddenSize});
  requireShape(*this, "mtp.pre_fc_norm_hidden.weight", {G::hyperWidth});
}

void Qwen4MtpCheckpoint::readTensor(std::string_view name, std::span<uint8_t> destination) const {
  readTensorRange(name, 0, destination);
}

void Qwen4MtpCheckpoint::readTensorRange(std::string_view name, uint64_t byteOffset,
                                         std::span<uint8_t> destination) const {
  const Qwen4MtpTensor &tensor = require(name);
  if (byteOffset > tensor.bytes || destination.size() > tensor.bytes - byteOffset)
    throw std::runtime_error("MTP tensor read range out of bounds");
  source_.readData(tensor.offset + byteOffset, destination);
}

uint64_t Qwen4MtpCheckpoint::dataBytes() const noexcept { return dataBytes_; }

Qwen4MtpKvPlan qwen4MtpKvPlan(const TargetLayout &target) {
  if (target.arch != "qwen4exp") throw std::invalid_argument("MTP KV plan requires qwen4exp");
  Qwen4MtpKvPlan plan;
  plan.poolLayout = target.kvLayout();
  plan.targetAttentionLayers = plan.poolLayout.attentionLayers;
  ++plan.poolLayout.attentionLayers;
  plan.mtpAttentionOrdinal = plan.targetAttentionLayers;
  return plan;
}

Qwen4MtpWeights loadQwen4MtpWeights(metal::MetalBackend &backend,
                                    const Qwen4MtpCheckpoint &checkpoint,
                                    const Qwen4MtpConfig &config) {
  checkpoint.validateInventory();
  if (!config.quantizeExperts)
    throw std::runtime_error("dense BF16 MTP experts are not a supported runtime weight form");

  Qwen4MtpWeights weights;
  weights.fusion.embeddingNorm = bf16Norm(backend, checkpoint, "mtp.pre_fc_norm_embedding.weight", "mtp-fusion-embedding-norm");
  weights.fusion.hiddenNorm = bf16Norm(backend, checkpoint, "mtp.pre_fc_norm_hidden.weight", "mtp-fusion-hidden-norm");
  weights.fusion.embeddingProjection = bf16Projection(
      backend, checkpoint, "mtp.fc_embedding.weight", G::hiddenSize, G::hiddenSize, "mtp-fc-embedding");
  weights.fusion.hiddenProjection = bf16Projection(
      backend, checkpoint, "mtp.fc_hidden.weight", G::hiddenSize, G::hiddenSize, "mtp-fc-hidden");

  weights.attentionHyper = readHyper(backend, checkpoint, "mtp.layers.0.attn_hyper_connection", true, "mtp-attn-hyper");
  weights.attention.query = bf16Projection(backend, checkpoint, "mtp.layers.0.self_attn.q_proj.weight",
                                           G::attentionQueryProjectionWidth, G::hiddenSize, "mtp-attn-q");
  weights.attention.key = bf16Projection(backend, checkpoint, "mtp.layers.0.self_attn.k_proj.weight",
                                         G::attentionKvHeads * G::attentionHeadDimension, G::hiddenSize, "mtp-attn-k");
  weights.attention.value = bf16Projection(backend, checkpoint, "mtp.layers.0.self_attn.v_proj.weight",
                                           G::attentionKvHeads * G::attentionHeadDimension, G::hiddenSize, "mtp-attn-v");
  weights.attention.output = bf16Projection(backend, checkpoint, "mtp.layers.0.self_attn.o_proj.weight",
                                            G::hiddenSize, G::attentionWidth, "mtp-attn-o");
  weights.attention.queryNorm = bf16Norm(backend, checkpoint, "mtp.layers.0.self_attn.q_norm.weight", "mtp-attn-qnorm");
  weights.attention.keyNorm = bf16Norm(backend, checkpoint, "mtp.layers.0.self_attn.k_norm.weight", "mtp-attn-knorm");
  weights.attention.indexerQK = fp32ProjectionFromBf16(
      backend, checkpoint, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
      G::indexerProjectionWidth, G::hiddenSize, "mtp-indexer-qk");
  weights.attention.indexerQueryNorm = bf16Norm(backend, checkpoint, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", "mtp-indexer-qnorm");
  weights.attention.indexerKeyNorm = bf16Norm(backend, checkpoint, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", "mtp-indexer-knorm");

  weights.ffnHyper = readHyper(backend, checkpoint, "mtp.layers.0.mlp_hyper_connection", true, "mtp-ffn-hyper");
  weights.finalHyper = readHyper(backend, checkpoint, "mtp.hyper_connection_mixer", false, "mtp-final-hyper");

  weights.moe.router = fp32ProjectionFromBf16(backend, checkpoint, "mtp.layers.0.mlp.gate.weight",
                                              G::experts, G::hiddenSize, "mtp-moe-router");
  weights.moe.sharedScalarGate = fp32ProjectionFromBf16(
      backend, checkpoint, "mtp.layers.0.mlp.shared_expert_gate.weight", 1, G::hiddenSize,
      "mtp-moe-shared-scalar-gate");
  weights.moe.sharedGate = bf16Projection(backend, checkpoint, "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
                                          G::expertIntermediateSize, G::hiddenSize, "mtp-shared-gate");
  weights.moe.sharedUp = bf16Projection(backend, checkpoint, "mtp.layers.0.mlp.shared_expert.up_proj.weight",
                                        G::expertIntermediateSize, G::hiddenSize, "mtp-shared-up");
  weights.moe.sharedDown = bf16Projection(backend, checkpoint, "mtp.layers.0.mlp.shared_expert.down_proj.weight",
                                          G::hiddenSize, G::expertIntermediateSize, "mtp-shared-down");

  if (config.fullDenseExperts) {
    // Ablation form: dense BF16 experts replace the Q4 slabs entirely. The
    // expert cache is neither read nor written and the small proof-union
    // list is ignored — the resident set is every expert in identity order.
    loadFullDenseExperts(backend, checkpoint, weights.moe.denseProof);
    weights.routedExpertPackedBytes = 0;
    weights.totalPackedBytes = 0;
    return weights;
  }
  if (config.loadQuantizedExperts) {
    const std::filesystem::path cachePath = config.expertCachePath.empty()
                                                ? std::filesystem::path(checkpoint.path().string() + ".q4experts")
                                                : config.expertCachePath;
    std::array<Qwen4MtpExpertSlab, 3> slabs;
    if (!readCache(cachePath, backend, slabs)) {
      const auto specs = slabSpecs();
      for (size_t index = 0; index < specs.size(); ++index)
        slabs[index] = quantizeSlab(backend, checkpoint, specs[index]);
      writeCache(cachePath, slabs);
    }
    weights.moe.expertGate = std::move(slabs[0]);
    weights.moe.expertUp = std::move(slabs[1]);
    weights.moe.expertDown = std::move(slabs[2]);
    weights.routedExpertPackedBytes =
        uint64_t{G::experts} * (weights.moe.expertGate.expertStrideBytes +
                                weights.moe.expertUp.expertStrideBytes +
                                weights.moe.expertDown.expertStrideBytes);
    weights.totalPackedBytes = weights.routedExpertPackedBytes;
  }
  loadDenseProofExperts(backend, checkpoint, config.denseProofExpertIds,
                        weights.moe.denseProof);
  return weights;
}

Qwen4MtpRunner::Qwen4MtpRunner(metal::MetalBackend &backend, Qwen4MtpWeights weights,
                               Qwen4MtpConfig config)
    : weights_(std::move(weights)), config_(std::move(config)) {
  if (!backend.nativeDevice()) throw std::invalid_argument("MTP runner requires a Metal device");
  if (!config_.lanes || config_.lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("MTP lane count out of range");

  forwardScratch_.reserve(kForwardScratchCount);
  const uint64_t rows = RICHENGINE_MTP_PROOF_MAX_TOKENS;
  const auto floats = [&](uint64_t elements, std::string_view label) {
    return backend.allocateBuffer(elements * sizeof(float), metal::BufferStorage::Shared,
                                  label);
  };
  forwardScratch_.push_back(floats(rows * G::hiddenSize, "mtp-proof-embedding-normed"));
  forwardScratch_.push_back(floats(rows * G::hiddenSize, "mtp-proof-embedding-projected"));
  forwardScratch_.push_back(floats(rows * G::hyperWidth, "mtp-proof-hidden-normed"));
  forwardScratch_.push_back(floats(rows * G::hyperWidth, "mtp-proof-hidden-projected"));
  forwardScratch_.push_back(floats(rows * G::hyperWidth, "mtp-proof-hc-normed"));
  forwardScratch_.push_back(floats(rows * G::hyperRank, "mtp-proof-hc-low"));
  forwardScratch_.push_back(floats(rows * G::hyperWidth, "mtp-proof-hc-gate"));
  forwardScratch_.push_back(floats(rows * G::hyperStreams, "mtp-proof-injection-logits"));
  forwardScratch_.push_back(floats(rows * G::indexerProjectionWidth, "mtp-proof-indexer-projection"));
  forwardScratch_.push_back(floats(rows * G::attentionQueryProjectionWidth, "mtp-proof-attention-qgate"));
  forwardScratch_.push_back(floats(rows * G::attentionKvHeads * G::attentionHeadDimension,
                                   "mtp-proof-attention-key-raw"));
  forwardScratch_.push_back(floats(rows * G::hyperStreams, "mtp-proof-attention-injection"));
  forwardScratch_.push_back(floats(rows * G::hyperStreams, "mtp-proof-mlp-injection"));
  forwardScratch_.push_back(floats(rows * G::expertIntermediateSize, "mtp-proof-shared-gate"));
  forwardScratch_.push_back(floats(rows * G::expertIntermediateSize, "mtp-proof-shared-up"));
  forwardScratch_.push_back(floats(rows * G::expertIntermediateSize, "mtp-proof-shared-activated"));
  forwardScratch_.push_back(floats(rows * G::hiddenSize, "mtp-proof-shared-down"));
  forwardScratch_.push_back(floats(rows, "mtp-proof-shared-scalar-logits"));
  forwardScratch_.push_back(floats(rows * G::expertsPerToken * G::expertIntermediateSize,
                                   "mtp-proof-expert-activated"));
  forwardScratch_.push_back(backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared,
                                                   "mtp-proof-status"));
  forwardScratch_.push_back(backend.allocateBuffer(sizeof(uint32_t), metal::BufferStorage::Shared,
                                                   "mtp-forward-write-rows"));
  if (forwardScratch_.size() != kForwardScratchCount)
    throw std::logic_error("MTP proof scratch count mismatch");
  if (void *status = forwardScratch_[kProofStatus].contents())
    std::memset(status, 0, sizeof(uint32_t));
}


namespace {

[[nodiscard]] metal::MetalBuffer sharedBuffer(metal::MetalBackend &backend,
                                              uint64_t bytes,
                                              std::string_view label) {
  return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
}

[[nodiscard]] Qwen4MtpForwardState makeRuntimeForwardState(
    metal::MetalBackend &backend, uint32_t capacity) {
  using G = Qwen4MtpGeometry;
  if (!capacity || capacity % G::indexerBlockTokens ||
      capacity > RICHENGINE_MTP_PROOF_MAX_CONTEXT)
    throw std::invalid_argument("invalid MTP runtime cache capacity");
  const uint32_t blocks = capacity / G::indexerBlockTokens;
  Qwen4MtpForwardState state;
  state.attentionKeys = sharedBuffer(
      backend, uint64_t{capacity} * G::attentionKvHeads * G::attentionHeadDimension * sizeof(float),
      "mtp-runtime-attention-keys");
  state.attentionValues = sharedBuffer(
      backend, uint64_t{capacity} * G::attentionKvHeads * G::attentionHeadDimension * sizeof(float),
      "mtp-runtime-attention-values");
  state.indexerRawKeys = sharedBuffer(
      backend, uint64_t{capacity} * G::indexerHeadDimension * sizeof(float),
      "mtp-runtime-indexer-raw");
  state.indexerBlockKeys = sharedBuffer(
      backend, uint64_t{blocks} * G::indexerHeadDimension * sizeof(float),
      "mtp-runtime-indexer-blocks");
  state.indexerBlockPositions = sharedBuffer(
      backend, uint64_t{blocks} * sizeof(int32_t), "mtp-runtime-indexer-block-positions");
  state.ropePositions = sharedBuffer(
      backend, uint64_t{capacity} * sizeof(int32_t), "mtp-runtime-rope-positions");
  state.capacity = capacity;
  for (metal::MetalBuffer *buffer : {&state.attentionKeys, &state.attentionValues,
                                     &state.indexerRawKeys, &state.indexerBlockKeys,
                                     &state.indexerBlockPositions, &state.ropePositions})
    if (buffer->contents()) std::memset(buffer->contents(), 0, buffer->sizeBytes());
  return state;
}

[[nodiscard]] Qwen4MtpForwardDebug makeRuntimeForwardDebug(
    metal::MetalBackend &backend, uint32_t tokens, uint32_t capacity) {
  using G = Qwen4MtpGeometry;
  const uint32_t blocks = capacity / G::indexerBlockTokens;
  const auto floats = [&](uint64_t elements, std::string_view label) {
    return sharedBuffer(backend, elements * sizeof(float), label);
  };
  const auto ints = [&](uint64_t elements, std::string_view label) {
    return sharedBuffer(backend, elements * sizeof(int32_t), label);
  };
  Qwen4MtpForwardDebug debug;
  debug.postFusionStreams = floats(uint64_t{tokens} * G::hyperWidth, "mtp-runtime-post-fusion");
  debug.postAttnHcInput = floats(uint64_t{tokens} * G::hiddenSize, "mtp-runtime-post-attn-hc");
  debug.indexerProjectedQ = floats(uint64_t{tokens} * G::indexerHeads * G::indexerHeadDimension,
                                   "mtp-runtime-indexer-q");
  debug.indexerRawKeys = floats(uint64_t{tokens} * G::indexerHeadDimension,
                                "mtp-runtime-indexer-raw-debug");
  debug.indexerBlockKeys = floats(uint64_t{blocks} * G::indexerHeadDimension,
                                  "mtp-runtime-indexer-block-debug");
  debug.indexerBlockScores = floats(uint64_t{tokens} * blocks,
                                    "mtp-runtime-indexer-scores");
  debug.indexerBlockPositions = ints(blocks, "mtp-runtime-indexer-block-positions-debug");
  debug.indexerCompleteCounts = ints(tokens, "mtp-runtime-indexer-complete");
  debug.qsaSelectedIndices = ints(uint64_t{tokens} * RICHENGINE_MTP_INDEXER_SELECTION,
                                  "mtp-runtime-qsa-selection");
  debug.qsaSelectedValidCounts = ints(tokens, "mtp-runtime-qsa-valid");
  debug.attentionQueryRope = floats(uint64_t{tokens} * G::attentionWidth,
                                    "mtp-runtime-attention-q");
  debug.attentionKeyRope = floats(uint64_t{tokens} * G::attentionKvHeads * G::attentionHeadDimension,
                                  "mtp-runtime-attention-k");
  debug.attentionValue = floats(uint64_t{tokens} * G::attentionKvHeads * G::attentionHeadDimension,
                                "mtp-runtime-attention-v");
  debug.attentionOutputGate = floats(uint64_t{tokens} * G::attentionWidth,
                                     "mtp-runtime-attention-gate");
  debug.attentionProbabilities = floats(uint64_t{tokens} * G::attentionHeads * capacity,
                                        "mtp-runtime-attention-probs");
  debug.attentionPreOGated = floats(uint64_t{tokens} * G::attentionWidth,
                                    "mtp-runtime-attention-pre-o");
  debug.attentionOutput = floats(uint64_t{tokens} * G::hiddenSize,
                                 "mtp-runtime-attention-output");
  debug.postAttentionStreams = floats(uint64_t{tokens} * G::hyperWidth,
                                      "mtp-runtime-post-attention");
  debug.postMlpHcInput = floats(uint64_t{tokens} * G::hiddenSize,
                                "mtp-runtime-post-mlp-hc");
  debug.moeRouterLogits = floats(uint64_t{tokens} * G::experts,
                                 "mtp-runtime-router-logits");
  debug.moeRouterProbs = floats(uint64_t{tokens} * G::experts,
                                "mtp-runtime-router-probs");
  debug.moeSelectedExperts = sharedBuffer(backend, uint64_t{tokens} * G::expertsPerToken * sizeof(uint32_t),
                                          "mtp-runtime-selected-experts");
  debug.moeSelectedWeights = floats(uint64_t{tokens} * G::expertsPerToken,
                                    "mtp-runtime-selected-weights");
  debug.moeRoutedOutput = floats(uint64_t{tokens} * G::hiddenSize,
                                 "mtp-runtime-routed-output");
  debug.moeSharedOutput = floats(uint64_t{tokens} * G::hiddenSize,
                                 "mtp-runtime-shared-output");
  debug.moeSharedScalar = floats(tokens, "mtp-runtime-shared-scalar");
  debug.moeOutput = floats(uint64_t{tokens} * G::hiddenSize, "mtp-runtime-moe-output");
  debug.postMoeStreams = floats(uint64_t{tokens} * G::hyperWidth,
                                "mtp-runtime-post-moe");
  debug.hmtp = floats(uint64_t{tokens} * G::hiddenSize, "mtp-runtime-hmtp");
  return debug;
}

void addBf16Widen(metal::CommandGraph &graph, metal::MetalBuffer input,
                  metal::MetalBuffer output, uint32_t rows, uint32_t width,
                  const char *label) {
  static_cast<void>(label);
  addElementwise(graph, "mtp_bf16_to_fp32", {std::move(input), std::move(output)},
                 forwardParams(rows, width, width), uint64_t{rows} * width);
}

} // namespace

Qwen4MtpRuntimeState makeQwen4MtpRuntimeState(
    metal::MetalBackend &backend, uint32_t lanes, uint32_t cacheCapacity,
    uint32_t verifyStride) {
  using G = Qwen4MtpGeometry;
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid MTP runtime lane count");
  if (!verifyStride || verifyStride > RICHENGINE_MTP_PROOF_MAX_TOKENS)
    throw std::invalid_argument("invalid MTP runtime verify stride");
  Qwen4MtpRuntimeState state;
  state.lanes.reserve(lanes);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    state.lanes.push_back({makeRuntimeForwardState(backend, cacheCapacity)});
  const uint64_t rows = uint64_t{lanes} * verifyStride;
  state.positions = sharedBuffer(backend, rows * sizeof(int32_t), "mtp-runtime-positions");
  state.writeCounts = sharedBuffer(backend, uint64_t{lanes} * sizeof(uint32_t),
                                   "mtp-runtime-write-counts");
  state.tokenEmbeddings = sharedBuffer(backend, rows * G::hiddenSize * sizeof(float),
                                       "mtp-runtime-token-embeddings");
  state.residualStreams = sharedBuffer(backend, rows * G::hyperWidth * sizeof(float),
                                       "mtp-runtime-residual-streams");
  state.debug = makeRuntimeForwardDebug(backend, verifyStride, cacheCapacity);
  state.cacheCapacity = cacheCapacity;
  state.verifyStride = verifyStride;
  return state;
}

const Qwen4MtpWeights &Qwen4MtpRunner::weights() const noexcept { return weights_; }
const Qwen4MtpConfig &Qwen4MtpRunner::config() const noexcept { return config_; }

uint32_t Qwen4MtpRunner::forwardProofStatus() const noexcept {
  if (forwardScratch_.size() != kForwardScratchCount) return std::numeric_limits<uint32_t>::max();
  const void *contents = forwardScratch_[kProofStatus].contents();
  if (!contents) return std::numeric_limits<uint32_t>::max();
  uint32_t status = 0;
  std::memcpy(&status, contents, sizeof(status));
  return status;
}

uint64_t Qwen4MtpRunner::scratchBytes() const noexcept {
  // Conservative scaffold accounting for the fixed-width activation planes.
  // Exact operator workspace belongs to the encode slice.
  const uint64_t rows = uint64_t{config_.lanes} * G::verifyRows;
  uint64_t bytes = rows * (G::hyperWidth * sizeof(float) * 2 +
                           G::attentionQueryProjectionWidth * 2 +
                           G::attentionWidth * 2 + G::hiddenSize * 4);
  for (const metal::MetalBuffer &buffer : forwardScratch_)
    bytes += buffer.sizeBytes();
  return bytes;
}

void Qwen4MtpRunner::encodeForward(metal::CommandGraph &graph,
                                   const Qwen4MtpForwardInputs &inputs,
                                   const Qwen4MtpForwardDebug &debug) const {
  const uint32_t tokens = inputs.tokens;
  if (!tokens || tokens > RICHENGINE_MTP_PROOF_MAX_TOKENS)
    throw std::invalid_argument("MTP proof token count must be in 1..16");
  const bool denseExperts = weights_.moe.denseProof.slots != 0;
  const bool quantizedExperts = static_cast<bool>(weights_.moe.expertGate.packed) &&
                                static_cast<bool>(weights_.moe.expertUp.packed) &&
                                static_cast<bool>(weights_.moe.expertDown.packed);
  if (!denseExperts && !quantizedExperts)
    throw std::invalid_argument("MTP forward requires dense proof or quantized expert weights");
  requireForwardBytes(inputs.tokenEmbeddings, tokens * G::hiddenSize, sizeof(float),
                      "token embeddings");
  requireForwardBytes(inputs.residualStreams, tokens * G::hyperWidth, sizeof(float),
                      "residual streams");
  requireForwardBytes(inputs.positions, tokens, sizeof(int32_t), "positions");
  if (inputs.writeRows)
    requireForwardBytes(inputs.writeRows, 1, sizeof(uint32_t), "write row count");
  if (!inputs.state || !inputs.state->capacity)
    throw std::invalid_argument("MTP proof forward requires persistent dense state");
  const Qwen4MtpForwardState &state = *inputs.state;
  if (state.capacity % G::indexerBlockTokens ||
      state.capacity > RICHENGINE_MTP_PROOF_MAX_CONTEXT)
    throw std::invalid_argument("MTP state capacity must be a multiple of 4 up to 2048");
  const uint32_t logicalEnd = inputs.logicalStart + tokens;
  if (logicalEnd < inputs.logicalStart || logicalEnd > state.capacity)
    throw std::invalid_argument("MTP proof logical token range exceeds state capacity");
  const uint32_t contextStride = inputs.contextStride ? inputs.contextStride : logicalEnd;
  if (contextStride < logicalEnd || contextStride > state.capacity)
    throw std::invalid_argument("MTP proof context stride outside logical state range");
  const uint32_t maxBlocks = state.capacity / G::indexerBlockTokens;
  requireForwardBytes(state.attentionKeys,
                      uint64_t{state.capacity} * G::attentionKvHeads * G::attentionHeadDimension,
                      sizeof(float), "persistent attention keys");
  requireForwardBytes(state.attentionValues,
                      uint64_t{state.capacity} * G::attentionKvHeads * G::attentionHeadDimension,
                      sizeof(float), "persistent attention values");
  requireForwardBytes(state.indexerRawKeys,
                      uint64_t{state.capacity} * G::indexerHeadDimension,
                      sizeof(float), "persistent indexer raw keys");
  requireForwardBytes(state.indexerBlockKeys,
                      uint64_t{maxBlocks} * G::indexerHeadDimension,
                      sizeof(float), "persistent indexer block keys");
  requireForwardBytes(state.indexerBlockPositions, maxBlocks, sizeof(int32_t),
                      "persistent indexer block positions");
  requireForwardBytes(state.ropePositions, state.capacity, sizeof(int32_t),
                      "persistent rope positions");
  requireForwardBytes(debug.postFusionStreams, tokens * G::hyperWidth, sizeof(float), "post fusion");
  requireForwardBytes(debug.postAttnHcInput, tokens * G::hiddenSize, sizeof(float), "attention HC input");
  requireForwardBytes(debug.indexerProjectedQ,
                      tokens * G::indexerHeads * G::indexerHeadDimension, sizeof(float),
                      "indexer queries");
  requireForwardBytes(debug.indexerRawKeys, tokens * G::indexerHeadDimension, sizeof(float),
                      "indexer raw keys");
  requireForwardBytes(debug.indexerBlockKeys, uint64_t{maxBlocks} * G::indexerHeadDimension,
                      sizeof(float), "indexer block keys");
  requireForwardBytes(debug.indexerBlockScores, uint64_t{tokens} * maxBlocks, sizeof(float),
                      "indexer block scores");
  requireForwardBytes(debug.indexerBlockPositions, maxBlocks, sizeof(int32_t),
                      "indexer block positions");
  requireForwardBytes(debug.indexerCompleteCounts, tokens, sizeof(int32_t),
                      "indexer complete counts");
  requireForwardBytes(debug.qsaSelectedIndices,
                      uint64_t{tokens} * RICHENGINE_MTP_INDEXER_SELECTION, sizeof(int32_t),
                      "QSA selection");
  requireForwardBytes(debug.qsaSelectedValidCounts, tokens, sizeof(int32_t),
                      "QSA selection counts");
  requireForwardBytes(debug.attentionQueryRope, tokens * G::attentionWidth, sizeof(float),
                      "attention queries");
  requireForwardBytes(debug.attentionKeyRope,
                      tokens * G::attentionKvHeads * G::attentionHeadDimension, sizeof(float),
                      "attention keys");
  requireForwardBytes(debug.attentionValue,
                      tokens * G::attentionKvHeads * G::attentionHeadDimension, sizeof(float),
                      "attention values");
  requireForwardBytes(debug.attentionOutputGate, tokens * G::attentionWidth, sizeof(float),
                      "attention gate");
  requireForwardBytes(debug.attentionProbabilities,
                      uint64_t{tokens} * G::attentionHeads * contextStride, sizeof(float),
                      "attention probabilities");
  requireForwardBytes(debug.attentionPreOGated, tokens * G::attentionWidth, sizeof(float),
                      "attention pre-o");
  requireForwardBytes(debug.attentionOutput, tokens * G::hiddenSize, sizeof(float),
                      "attention output");
  requireForwardBytes(debug.postAttentionStreams, tokens * G::hyperWidth, sizeof(float),
                      "post-attention streams");
  requireForwardBytes(debug.postMlpHcInput, tokens * G::hiddenSize, sizeof(float),
                      "MLP HC input");
  requireForwardBytes(debug.moeRouterLogits, uint64_t{tokens} * G::experts, sizeof(float),
                      "router logits");
  requireForwardBytes(debug.moeRouterProbs, uint64_t{tokens} * G::experts, sizeof(float),
                      "router probabilities");
  requireForwardBytes(debug.moeSelectedExperts, tokens * G::expertsPerToken, sizeof(uint32_t),
                      "selected experts");
  requireForwardBytes(debug.moeSelectedWeights, tokens * G::expertsPerToken, sizeof(float),
                      "selected weights");
  requireForwardBytes(debug.moeRoutedOutput, tokens * G::hiddenSize, sizeof(float),
                      "routed output");
  requireForwardBytes(debug.moeSharedOutput, tokens * G::hiddenSize, sizeof(float),
                      "shared output");
  requireForwardBytes(debug.moeSharedScalar, tokens, sizeof(float), "shared scalar");
  requireForwardBytes(debug.moeOutput, tokens * G::hiddenSize, sizeof(float), "MoE output");
  requireForwardBytes(debug.postMoeStreams, tokens * G::hyperWidth, sizeof(float),
                      "post-MoE streams");
  requireForwardBytes(debug.hmtp, tokens * G::hiddenSize, sizeof(float), "hmtp");

  if (void *status = forwardScratch_[kProofStatus].contents())
    std::memset(status, 0, sizeof(uint32_t));
  metal::MetalBuffer writeRows = inputs.writeRows;
  if (!writeRows) {
    writeRows = forwardScratch_[kWriteRows];
    if (void *count = writeRows.contents())
      std::memcpy(count, &tokens, sizeof(tokens));
  }

  const auto &scratch = forwardScratch_;
  const MtpForwardContinuationParams continuation =
      continuationParams(tokens, inputs.logicalStart, contextStride, maxBlocks);
  // Input fusion: full-width Gemma RMSNorms, fc_embedding broadcast over the
  // four stream-wise fc_hidden projections.
  graph.add("mtp_rms_norm",
            {inputs.tokenEmbeddings, weights_.fusion.embeddingNorm.buffer,
             scratch[kEmbeddingNormed]},
            forwardParams(tokens, G::hiddenSize, G::hiddenSize), {tokens, 1, 1}, {256, 1, 1});
  addLinearBf16(graph, scratch[kEmbeddingNormed], weights_.fusion.embeddingProjection,
                scratch[kEmbeddingProjected], tokens, "fusion embedding projection");
  graph.add("mtp_rms_norm",
            {inputs.residualStreams, weights_.fusion.hiddenNorm.buffer,
             scratch[kHiddenNormed]},
            forwardParams(tokens, G::hyperWidth, G::hyperWidth), {tokens, 1, 1}, {256, 1, 1});
  addLinearBf16(graph, scratch[kHiddenNormed], weights_.fusion.hiddenProjection,
                scratch[kHiddenProjected], tokens * G::hyperStreams,
                "fusion hidden projection");
  addElementwise(graph, "mtp_fusion_combine",
                 {scratch[kEmbeddingProjected], scratch[kHiddenProjected],
                  debug.postFusionStreams},
                 forwardParams(tokens, G::hyperWidth, G::hyperWidth),
                 uint64_t{tokens} * G::hyperWidth);

  // One hyper-connection mix. `streams` and `mixed` are fp32 throughout in
  // this proof; production bf16 rounding is a later integration concern.
  const auto addHyperMix = [&](metal::MetalBuffer streams,
                               const Qwen4MtpHyperWeights &hyper,
                               metal::MetalBuffer mixed,
                               metal::MetalBuffer injection) {
    graph.add("mtp_grouped_rms_norm",
              {std::move(streams), hyper.norm.buffer, scratch[kHyperNormed]},
              forwardParams(tokens * G::hyperStreams, G::hiddenSize, G::hiddenSize),
              {tokens * G::hyperStreams, 1, 1}, {256, 1, 1});
    addLinearBf16(graph, scratch[kHyperNormed], hyper.down, scratch[kHyperLow],
                  tokens, "hyper down projection");
    addElementwise(graph, "mtp_hc_low", {scratch[kHyperLow]},
                   forwardParams(tokens, G::hyperRank, G::hyperRank),
                   uint64_t{tokens} * G::hyperRank);
    addLinearBf16(graph, scratch[kHyperLow], hyper.up, scratch[kHyperGate],
                  tokens, "hyper up projection");
    addElementwise(graph, "mtp_sigmoid_copy",
                   {scratch[kHyperGate], scratch[kHyperGate]},
                   forwardParams(tokens, G::hyperWidth, G::hyperWidth),
                   uint64_t{tokens} * G::hyperWidth);
    addElementwise(graph, "mtp_hc_mix",
                   {scratch[kHyperNormed], scratch[kHyperGate], std::move(mixed)},
                   forwardParams(tokens, G::hiddenSize, G::hiddenSize),
                   uint64_t{tokens} * G::hiddenSize);
    if (injection) {
      graph.add("mtp_linear_fp32_reduce",
                {scratch[kHyperNormed], hyper.inject, scratch[kInjectionLogits]},
                forwardParams(tokens, G::hyperWidth, G::hyperStreams),
                {tokens * G::hyperStreams, 1, 1}, {256, 1, 1});
      addElementwise(graph, "mtp_hc_inject",
                     {scratch[kInjectionLogits], std::move(injection)},
                     forwardParams(tokens, G::hyperStreams, G::hyperStreams),
                     uint64_t{tokens} * G::hyperStreams);
    }
  };

  // Attention-side HC, then the fused [query|key] indexer projection split by
  // the project kernel. Raw keys and checkpoint positions are written into the
  // persistent dense proof cache; aligned complete blocks are pooled from that
  // cache so a block can complete across separate forward submissions.
  addHyperMix(debug.postFusionStreams, weights_.attentionHyper,
              debug.postAttnHcInput, scratch[kAttentionInjection]);
  addLinearFp32(graph, debug.postAttnHcInput, weights_.attention.indexerQK,
                scratch[kIndexerProjection], tokens, "indexer q/k projection");
  graph.add("mtp_indexer_project",
            {scratch[kIndexerProjection], weights_.attention.indexerQueryNorm.buffer,
             inputs.positions, debug.indexerProjectedQ, debug.indexerRawKeys,
             state.indexerRawKeys, state.ropePositions, writeRows},
            continuation,
            {tokens, G::indexerHeads + 1, 1}, {G::indexerHeadDimension, 1, 1});
  graph.add("mtp_indexer_pool",
            {state.indexerRawKeys, weights_.attention.indexerKeyNorm.buffer,
             state.ropePositions, state.indexerBlockKeys, state.indexerBlockPositions,
             debug.indexerBlockKeys, debug.indexerBlockPositions},
            continuation,
            {maxBlocks, 1, 1}, {G::indexerHeadDimension, 1, 1});
  graph.add("mtp_indexer_select",
            {debug.indexerProjectedQ, state.indexerBlockKeys,
             debug.indexerBlockScores, debug.indexerCompleteCounts,
             debug.qsaSelectedIndices, debug.qsaSelectedValidCounts},
            continuation, {tokens, 1, 1}, {1, 1, 1});

  // Q/K/V, sparse-selection attention, sigmoid output gate and o_proj. K/V
  // rows are committed to the dense cache at logical ordinals before the
  // attention kernel reads both current and prior rows through that cache.
  addLinearBf16(graph, debug.postAttnHcInput, weights_.attention.query,
                scratch[kAttentionQGate], tokens, "attention q/gate projection");
  addLinearBf16(graph, debug.postAttnHcInput, weights_.attention.key,
                scratch[kAttentionKeyRaw], tokens, "attention key projection");
  addLinearBf16(graph, debug.postAttnHcInput, weights_.attention.value,
                debug.attentionValue, tokens, "attention value projection");
  graph.add("mtp_attention_q",
            {scratch[kAttentionQGate], weights_.attention.queryNorm.buffer,
             inputs.positions, debug.attentionQueryRope, debug.attentionOutputGate},
            forwardParams(tokens, G::hiddenSize, G::attentionQueryProjectionWidth),
            {tokens, G::attentionHeads, 1}, {G::attentionHeadDimension, 1, 1});
  graph.add("mtp_attention_k",
            {scratch[kAttentionKeyRaw], weights_.attention.keyNorm.buffer,
             inputs.positions, debug.attentionKeyRope, state.attentionKeys,
             writeRows},
            continuation,
            {tokens, G::attentionKvHeads, 1}, {G::attentionHeadDimension, 1, 1});
  graph.add("mtp_store_values",
            {debug.attentionValue, state.attentionValues, writeRows},
            continuation,
            {(uint64_t{tokens} * G::attentionKvHeads * G::attentionHeadDimension + 255) / 256, 1, 1},
            {256, 1, 1});
  graph.add("mtp_attention_selected",
            {debug.attentionQueryRope, state.attentionKeys,
             state.attentionValues, debug.attentionOutputGate,
             debug.qsaSelectedIndices, debug.qsaSelectedValidCounts,
             debug.attentionProbabilities, debug.attentionPreOGated},
            forwardParams(tokens, G::attentionHeadDimension, G::attentionWidth,
                          contextStride),
            {tokens, G::attentionHeads, 1}, {G::attentionHeadDimension, 1, 1});
  addLinearBf16(graph, debug.attentionPreOGated, weights_.attention.output,
                debug.attentionOutput, tokens, "attention output projection");
  addElementwise(graph, "mtp_hc_combine",
                 {debug.postFusionStreams, debug.attentionOutput,
                  scratch[kAttentionInjection], debug.postAttentionStreams},
                 forwardParams(tokens, G::hyperWidth, G::hyperWidth),
                 uint64_t{tokens} * G::hyperWidth);

  // MLP-side HC and MoE. Routing runs fp32 exactly; only the expert weights
  // are BF16 checkpoint values. The resident dense proof union is addressed
  // on device through its checkpoint-id table.
  addHyperMix(debug.postAttentionStreams, weights_.ffnHyper,
              debug.postMlpHcInput, scratch[kMlpInjection]);
  addLinearFp32(graph, debug.postMlpHcInput, weights_.moe.router,
                debug.moeRouterLogits, tokens, "MoE router");
  graph.add("mtp_router_select",
            {debug.moeRouterLogits, debug.moeRouterProbs,
             debug.moeSelectedExperts, debug.moeSelectedWeights, writeRows},
            forwardParams(tokens, G::experts, G::experts),
            {tokens, 1, 1}, {32, 1, 1});
  if (denseExperts) {
    // The full-resident ablation form passes slots=0 to the kernels: the
    // routed expert id is then the slab slot itself and the id-table scan
    // (up to 512 serial cached loads per thread) disappears. Small proof
    // unions pass their real slot count and keep the exact lookup.
    const uint32_t kernelSlots =
        weights_.moe.denseProof.identityIds ? 0 : weights_.moe.denseProof.slots;
    addElementwise(graph, "mtp_expert_gateup",
                   {debug.postMlpHcInput, weights_.moe.denseProof.gateUp,
                    weights_.moe.denseProof.ids, debug.moeSelectedExperts,
                    scratch[kExpertActivated], forwardScratch_[kProofStatus]},
                   forwardParams(tokens, G::hiddenSize, G::expertIntermediateSize,
                                 kernelSlots),
                   uint64_t{tokens} * G::expertsPerToken * G::expertIntermediateSize);
    addElementwise(graph, "mtp_expert_down",
                   {scratch[kExpertActivated], weights_.moe.denseProof.down,
                    weights_.moe.denseProof.ids, debug.moeSelectedExperts,
                    debug.moeSelectedWeights, debug.moeRoutedOutput,
                    forwardScratch_[kProofStatus]},
                   forwardParams(tokens, G::expertIntermediateSize, G::hiddenSize,
                                 kernelSlots),
                   uint64_t{tokens} * G::hiddenSize);
  } else {
    if (weights_.moe.expertGate.expertStrideBytes > std::numeric_limits<uint32_t>::max() ||
        weights_.moe.expertUp.expertStrideBytes != weights_.moe.expertGate.expertStrideBytes ||
        weights_.moe.expertDown.expertStrideBytes > std::numeric_limits<uint32_t>::max())
      throw std::runtime_error("MTP Q4 expert slab stride exceeds kernel parameters");
    addElementwise(graph, "mtp_expert_gateup_q4",
                   {debug.postMlpHcInput, weights_.moe.expertGate.packed,
                    weights_.moe.expertUp.packed, debug.moeSelectedExperts,
                    scratch[kExpertActivated]},
                   forwardParams(tokens, G::hiddenSize, G::expertIntermediateSize,
                                 uint32_t(weights_.moe.expertGate.expertStrideBytes)),
                   uint64_t{tokens} * G::expertsPerToken * G::expertIntermediateSize);
    addElementwise(graph, "mtp_expert_down_q4",
                   {scratch[kExpertActivated], weights_.moe.expertDown.packed,
                    debug.moeSelectedExperts, debug.moeSelectedWeights,
                    debug.moeRoutedOutput},
                   forwardParams(tokens, G::expertIntermediateSize, G::hiddenSize,
                                 uint32_t(weights_.moe.expertDown.expertStrideBytes)),
                   uint64_t{tokens} * G::hiddenSize);
  }
  addLinearBf16(graph, debug.postMlpHcInput, weights_.moe.sharedGate,
                scratch[kSharedGate], tokens, "shared expert gate");
  addLinearBf16(graph, debug.postMlpHcInput, weights_.moe.sharedUp,
                scratch[kSharedUp], tokens, "shared expert up");
  addElementwise(graph, "mtp_shared_activate",
                 {scratch[kSharedGate], scratch[kSharedUp], scratch[kSharedActivated]},
                 forwardParams(tokens, G::expertIntermediateSize, G::expertIntermediateSize),
                 uint64_t{tokens} * G::expertIntermediateSize);
  addLinearBf16(graph, scratch[kSharedActivated], weights_.moe.sharedDown,
                scratch[kSharedDown], tokens, "shared expert down");
  addScalarFp32(graph, debug.postMlpHcInput, weights_.moe.sharedScalarGate,
              scratch[kSharedScalarLogits], tokens, "shared expert scalar gate");
  addElementwise(graph, "mtp_moe_combine",
                 {debug.moeRoutedOutput, scratch[kSharedDown],
                  scratch[kSharedScalarLogits], debug.moeSharedOutput,
                  debug.moeSharedScalar, debug.moeOutput},
                 forwardParams(tokens, G::hiddenSize, G::hiddenSize),
                 uint64_t{tokens} * G::hiddenSize);
  addElementwise(graph, "mtp_hc_combine",
                 {debug.postAttentionStreams, debug.moeOutput,
                  scratch[kMlpInjection], debug.postMoeStreams},
                 forwardParams(tokens, G::hyperWidth, G::hyperWidth),
                 uint64_t{tokens} * G::hyperWidth);

  // Terminal mixer: same grouped norm/down/up/gated-mean algebra, no injection.
  addHyperMix(debug.postMoeStreams, weights_.finalHyper, debug.hmtp, {});
}


void Qwen4MtpRunner::encodeCommitPass(
    metal::CommandGraph &graph, Qwen4MtpRuntimeState &state,
    const Qwen4MtpCommitInputs &inputs) const {
  using G = Qwen4MtpGeometry;
  const uint32_t rows = state.verifyStride;
  if (!rows || rows != G::verifyRows)
    throw std::invalid_argument("DMTP commit pass requires the fixed eight-row MTP width");
  if (!inputs.lanes || inputs.lanes > state.lanes.size() ||
      inputs.firstPositions.size() != inputs.lanes ||
      inputs.stateLanes.size() != inputs.lanes)
    throw std::invalid_argument("invalid DMTP commit lane metadata");
  if (!inputs.tokenEmbeddings || !inputs.residualStreams ||
      !inputs.retainedCounts || !inputs.hmtpStash)
    throw std::invalid_argument("DMTP commit pass misses a device input");
  const uint64_t embeddingBytes = uint64_t{rows} * G::hiddenSize * sizeof(uint16_t);
  const uint64_t residualBytes = uint64_t{rows} * G::hyperWidth * sizeof(uint16_t);
  const uint64_t fp32EmbeddingBytes = uint64_t{rows} * G::hiddenSize * sizeof(float);
  const uint64_t fp32ResidualBytes = uint64_t{rows} * G::hyperWidth * sizeof(float);
  auto *positions = static_cast<int32_t *>(state.positions.contents());
  auto *writeCounts = static_cast<uint32_t *>(state.writeCounts.contents());
  if (!positions || !writeCounts)
    throw std::runtime_error("MTP runtime scratch is not CPU-visible");

  for (uint32_t dispatchLane = 0; dispatchLane < inputs.lanes; ++dispatchLane) {
    const uint32_t stateLane = inputs.stateLanes[dispatchLane];
    if (stateLane >= state.lanes.size())
      throw std::invalid_argument("DMTP commit state lane exceeds runtime lanes");
    const uint64_t base = inputs.firstPositions[dispatchLane];
    if (base + rows > state.cacheCapacity || base > std::numeric_limits<int32_t>::max() - rows - 1)
      throw std::invalid_argument("DMTP commit logical range exceeds runtime cache");
    const uint64_t scratchRow = uint64_t{dispatchLane} * rows;
    int32_t *positionRows = positions + scratchRow;
    for (uint32_t row = 0; row < rows; ++row)
      positionRows[row] = static_cast<int32_t>(base + 1 + row);
    writeCounts[stateLane] = rows; // unused by commit, kept deterministic for inspection

    metal::MetalBuffer embeddingSource = inputs.tokenEmbeddings.subview(
        uint64_t{dispatchLane} * inputs.embeddingLaneStride * sizeof(uint16_t),
        embeddingBytes);
    metal::MetalBuffer residualSource = inputs.residualStreams.subview(
        uint64_t{dispatchLane} * inputs.residualLaneStride * sizeof(uint16_t),
        residualBytes);
    metal::MetalBuffer embeddingPlane = state.tokenEmbeddings.subview(
        scratchRow * G::hiddenSize * sizeof(float), fp32EmbeddingBytes);
    metal::MetalBuffer residualPlane = state.residualStreams.subview(
        scratchRow * G::hyperWidth * sizeof(float), fp32ResidualBytes);
    metal::MetalBuffer retained = inputs.retainedCounts.subview(
        uint64_t{dispatchLane} * sizeof(uint32_t), sizeof(uint32_t));
    addBf16Widen(graph, std::move(embeddingSource), embeddingPlane, rows,
                 G::hiddenSize, "commit embeddings");
    addBf16Widen(graph, std::move(residualSource), residualPlane, rows,
                 G::hyperWidth, "commit residuals");
    // Production rows past RetainedCount contain real but rejected tokens
    // (upstream zero-pads them). They are causally invisible to the retained
    // prefix, so exactness is unaffected; zeroing them here also prevents
    // their arbitrary values from spreading into rejected-row routing.
    addElementwise(graph, "mtp_zero_invalid_rows", {embeddingPlane, retained},
                   forwardParams(rows, G::hiddenSize, G::hiddenSize),
                   uint64_t{rows} * G::hiddenSize);
    addElementwise(graph, "mtp_zero_invalid_rows", {residualPlane, retained},
                   forwardParams(rows, G::hyperWidth, G::hyperWidth),
                   uint64_t{rows} * G::hyperWidth);

    metal::MetalBuffer positionPlane = state.positions.subview(
        scratchRow * sizeof(int32_t), uint64_t{rows} * sizeof(int32_t));
    Qwen4MtpForwardInputs forward;
    forward.tokenEmbeddings = embeddingPlane;
    forward.residualStreams = residualPlane;
    forward.positions = positionPlane;
    forward.tokens = rows;
    forward.state = &state.lanes[stateLane].cache;
    forward.logicalStart = static_cast<uint32_t>(base);
    forward.writeRows = retained;
    forward.contextStride = static_cast<uint32_t>(base + rows);
    encodeForward(graph, forward, state.debug);

    metal::MetalBuffer stash = inputs.hmtpStash.subview(
        uint64_t{stateLane} * G::hiddenSize * sizeof(float),
        uint64_t{G::hiddenSize} * sizeof(float));
    addElementwise(graph, "mtp_gather_hmtp",
                   {state.debug.hmtp, std::move(retained), std::move(stash)},
                   forwardParams(rows, G::hiddenSize, G::hiddenSize), G::hiddenSize);
  }
}

void Qwen4MtpRunner::encodeFeedRows(
    metal::CommandGraph &graph, Qwen4MtpRuntimeState &state,
    const Qwen4MtpFeedInputs &inputs) const {
  using G = Qwen4MtpGeometry;
  const uint32_t rows = inputs.rows;
  if (!rows || rows > state.verifyStride ||
      (!inputs.positionsBuffer && inputs.positions.size() != rows))
    throw std::invalid_argument("DMTP prefill feed rows must be in 1..verify stride");
  if (inputs.stateLane >= state.lanes.size())
    throw std::invalid_argument("DMTP prefill feed lane exceeds runtime lanes");
  if (!inputs.tokenEmbeddings || !inputs.residualStreams)
    throw std::invalid_argument("DMTP prefill feed misses input rows");
  if (uint64_t{inputs.logicalStart} + rows > state.cacheCapacity)
    throw std::invalid_argument("DMTP prefill feed exceeds runtime cache");
  requireForwardBytes(inputs.tokenEmbeddings, uint64_t{rows} * G::hiddenSize,
                      sizeof(uint16_t), "prefill token embeddings");
  requireForwardBytes(inputs.residualStreams, uint64_t{rows} * G::hyperWidth,
                      sizeof(uint16_t), "prefill residual streams");

  const uint64_t scratchRow = uint64_t{inputs.stateLane} * state.verifyStride;
  auto *positions = static_cast<int32_t *>(state.positions.contents());
  auto *writeCounts = static_cast<uint32_t *>(state.writeCounts.contents());
  if (!positions || !writeCounts)
    throw std::runtime_error("MTP runtime scratch is not CPU-visible");
  if (!inputs.positionsBuffer) {
    for (uint32_t row = 0; row < rows; ++row) {
      if (inputs.positions[row] > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument("DMTP prefill position exceeds int32 RoPE range");
      positions[scratchRow + row] = static_cast<int32_t>(inputs.positions[row]);
    }
  }
  writeCounts[inputs.stateLane] = rows;

  metal::MetalBuffer embeddingPlane = state.tokenEmbeddings.subview(
      scratchRow * G::hiddenSize * sizeof(float),
      uint64_t{rows} * G::hiddenSize * sizeof(float));
  metal::MetalBuffer residualPlane = state.residualStreams.subview(
      scratchRow * G::hyperWidth * sizeof(float),
      uint64_t{rows} * G::hyperWidth * sizeof(float));
  metal::MetalBuffer embeddingSource = inputs.tokenEmbeddings.subview(
      0, uint64_t{rows} * G::hiddenSize * sizeof(uint16_t));
  metal::MetalBuffer residualSource = inputs.residualStreams.subview(
      0, uint64_t{rows} * G::hyperWidth * sizeof(uint16_t));
  addBf16Widen(graph, std::move(embeddingSource), embeddingPlane, rows,
               G::hiddenSize, "prefill embeddings");
  addBf16Widen(graph, std::move(residualSource), residualPlane, rows,
               G::hyperWidth, "prefill residuals");

  metal::MetalBuffer positionPlane = inputs.positionsBuffer
      ? inputs.positionsBuffer
      : state.positions.subview(scratchRow * sizeof(int32_t),
                                uint64_t{rows} * sizeof(int32_t));
  metal::MetalBuffer writeRows = inputs.writeRowsBuffer
      ? inputs.writeRowsBuffer
      : state.writeCounts.subview(uint64_t{inputs.stateLane} * sizeof(uint32_t),
                                  sizeof(uint32_t));
  Qwen4MtpForwardInputs forward;
  forward.tokenEmbeddings = embeddingPlane;
  forward.residualStreams = residualPlane;
  forward.positions = positionPlane;
  forward.tokens = rows;
  forward.state = &state.lanes[inputs.stateLane].cache;
  forward.logicalStart = inputs.logicalStart;
  forward.writeRows = writeRows;
  forward.contextStride = inputs.logicalStart + rows;
  encodeForward(graph, forward, state.debug);

  if (inputs.writeHmtp) {
    if (!inputs.hmtpStash)
      throw std::invalid_argument("DMTP terminal prefill feed misses hmtp stash");
    metal::MetalBuffer stash = inputs.hmtpStash.subview(
        uint64_t{inputs.stateLane} * G::hiddenSize * sizeof(float),
        uint64_t{G::hiddenSize} * sizeof(float));
    addElementwise(graph, "mtp_gather_hmtp",
                   {state.debug.hmtp, std::move(writeRows), std::move(stash)},
                   forwardParams(rows, G::hiddenSize, G::hiddenSize), G::hiddenSize);
  }
}

void Qwen4MtpRunner::encodePropose(metal::CommandGraph &,
                                   const Qwen4MtpProposeInputs &inputs,
                                   const Qwen4MtpProposeOutputs &outputs,
                                   std::span<Qwen4MtpLaneState> lanes) {
  if (!inputs.tokenEmbeddings || !inputs.previousHyperStreams || !inputs.positions ||
      !inputs.committedTokenCounts || !outputs.candidateTokens)
    throw std::invalid_argument("MTP proposal inputs/outputs are incomplete");
  if (lanes.size() != config_.lanes)
    throw std::invalid_argument("MTP lane state count mismatch");
  throw std::runtime_error(
      "TODO(M3): qwen4 MTP continuation encode is not implemented; "
      "wire extra-layer KV/index tables, fused-indexer projection, HC stream "
      "chaining, QSA attention, MoE expert tile adaptation and proposal packing first");
}

// ---------------------------------------------------------------------------
// DMTP capture plumbing. Read live (not cached) so tests can toggle the env;
// production reads it once at layer-encoder construction.
bool qwen4DmtpEnabled() noexcept { return envFlag("RICHENGINE_DMTP"); }

void Qwen4MtpCaptureState::encodeVerifyCapture(
    metal::CommandGraph &graph, metal::MetalBuffer streams, ops::HyperShape shape,
    uint32_t rows, uint32_t lanes, uint32_t stride,
    std::span<const uint64_t> firstPositions) {
  if (!verifyRows) throw std::logic_error("DMTP verify capture rows are not allocated");
  if (!lanes || !stride || rows != lanes * stride || lanes != firstPositions.size())
    throw std::invalid_argument("invalid DMTP verify capture shape");
  if (rows > verifyRowCapacity || uint32_t{shape.width()} != hyperWidth)
    throw std::invalid_argument("DMTP verify capture exceeds its allocation");
  // Verbatim lane-major copy: capture row index == scratch row index, so the
  // commit-pass consumption contract (lane*stride + j, valid iff j < retained)
  // reads the staging rows with the same indexing the verify step used.
  ops::HyperConnection::addStreamCapture(graph, std::move(streams), verifyRows,
                                         {0, hyperWidth, 0}, shape, rows);
  verifyLayout.lanes = lanes;
  verifyLayout.stride = stride;
  verifyLayout.rows = rows;
  verifyLayout.firstPositions.assign(firstPositions.begin(), firstPositions.end());
}

void Qwen4MtpCaptureState::encodePrefillCapture(
    metal::CommandGraph &graph, metal::MetalBackend &backend,
    metal::MetalBuffer streams, ops::HyperShape shape, uint32_t rows,
    std::span<const Qwen4MtpPrefillChunkRecord> chunks) {
  if (!prefillRows || !prefillCarry)
    throw std::logic_error("DMTP prefill capture rows are not allocated");
  if (!rows || rows > prefillRowCapacity || uint32_t{shape.width()} != hyperWidth)
    throw std::invalid_argument("DMTP prefill capture exceeds its allocation");
  for (const Qwen4MtpPrefillChunkRecord &chunk : chunks) {
    if (!chunk.rows || chunk.captureRowBegin + chunk.rows > rows)
      throw std::invalid_argument("invalid DMTP prefill capture chunk rows");
    if (chunk.sequence >= sequenceCapacity)
      throw std::invalid_argument("DMTP prefill capture sequence exceeds its slots");
  }
  // The chunk-local copy: staging row == scratch row for this step. Consumption
  // (the incremental MTP prefill feed, a later slice) happens before the next
  // chunk overwrites either buffer.
  ops::HyperConnection::addStreamCapture(graph, streams, prefillRows,
                                         {0, hyperWidth, 0}, shape, rows);
  // Preserve the incoming carry before updating it: a continuation chunk's
  // first MTP input pairs with the previous chunk's final residual row.
  for (const Qwen4MtpPrefillChunkRecord &chunk : chunks)
    ops::RowCopy::add(graph, prefillCarry,
                      {chunk.sequence, hyperWidth, 0}, prefillCarryPrevious,
                      {chunk.sequence, hyperWidth, 0}, 1, hyperWidth);
  // The 1-row residual carry per sequence: the chunk's last row persists in a
  // slot scratch reuse cannot overwrite, so the next chunk's first token keeps
  // its pairing partner (the residual state one position before it).
  const uint64_t rowBytes = uint64_t{hyperWidth} * sizeof(float);
  for (const Qwen4MtpPrefillChunkRecord &chunk : chunks) {
    const uint32_t lastRow = chunk.captureRowBegin + chunk.rows - 1;
    metal::MetalBuffer sourceRow =
        backend.view(streams, uint64_t{lastRow} * rowBytes, rowBytes);
    ops::HyperConnection::addStreamCapture(graph, std::move(sourceRow),
                                           prefillCarry,
                                           {chunk.sequence, hyperWidth, 0}, shape, 1);
  }
  prefillChunks.insert(prefillChunks.end(), chunks.begin(), chunks.end());
}

void Qwen4MtpCaptureState::resetPrefillChain() { prefillChunks.clear(); }

std::optional<Qwen4MtpCaptureState> makeQwen4MtpCaptureState(
    metal::MetalBackend &backend, uint32_t hyperWidth, uint32_t verifyRowCapacity,
    uint32_t prefillRowCapacity, uint32_t sequenceCapacity) {
  if (!qwen4DmtpEnabled()) return std::nullopt;
  if (!hyperWidth || !verifyRowCapacity || !prefillRowCapacity || !sequenceCapacity)
    throw std::invalid_argument("invalid DMTP capture capacities");
  const auto buffer = [&](uint64_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  Qwen4MtpCaptureState state;
  state.hyperWidth = hyperWidth;
  state.verifyRowCapacity = verifyRowCapacity;
  state.prefillRowCapacity = prefillRowCapacity;
  state.sequenceCapacity = sequenceCapacity;
  const uint64_t rowBytes = uint64_t{hyperWidth} * sizeof(uint16_t);
  state.verifyRows = buffer(uint64_t{verifyRowCapacity} * rowBytes, "dmtp-verify-capture");
  state.prefillRows = buffer(uint64_t{prefillRowCapacity} * rowBytes, "dmtp-prefill-capture");
  state.prefillCarry = buffer(uint64_t{sequenceCapacity} * rowBytes, "dmtp-prefill-carry");
  state.prefillCarryPrevious = buffer(uint64_t{sequenceCapacity} * rowBytes,
                                      "dmtp-prefill-carry-previous");
  state.hmtpStash = buffer(uint64_t{sequenceCapacity} * Qwen4MtpGeometry::hiddenSize *
                               sizeof(float),
                           "dmtp-hmtp-stash");
  state.t1Tokens = buffer(uint64_t{sequenceCapacity} * sizeof(uint32_t),
                          "dmtp-t1-tokens");
  return state;
}

} // namespace richengine::model
