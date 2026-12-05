#include "model/GgufImage.hpp"

#include "DecodeI4b.hpp"
#include "metal/abi/Gguf.h"
#include "model/GgufImageLayout.hpp"
#include "model/GgufTrellis.hpp"
#include "model/StateLayout.hpp"
#include "model/WeightLayout.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <sstream>
#include <cstdio>

namespace richengine::model::gguf {
namespace {

static_assert([] {
  for (const QuantFormat &format : kQuantFormats) {
    const GgmlTypeTraits *type = ggmlTypeTraits(format.ggml_type);
    if (!type || type->blockElements != format.block_elements || type->blockBytes != format.block_bytes)
      return false;
  }
  return true;
}(), "format table types are the GGUF types, block for block");
// The repack and the reference find meta unit u in native block u.
static_assert([] {
  for (const QuantFormat &format : kQuantFormats)
    if (format.meta_groups * 32 != format.block_elements) return false;
  return true;
}(), "a meta unit is one native block");

bool quantizedType(uint32_t type) { return gguf_format_of(type) != GGUF_FMT_COUNT; }
bool floatType(uint32_t type) { return type == ggml::kF32; }
// The token rows the embedding kernel gathers.
bool embeddingType(uint32_t type) { return gguf_embedding_format(gguf_format_of(type)); }
// alpha/beta run as one segment of their shared type: any format of the
// projections (one repacked tensor) or F32 (one float tensor), which BF16
// becomes exactly.
bool alphaBetaType(uint32_t type) { return quantizedType(type) || type == ggml::kF32 || type == ggml::kBF16; }

// How a float projection tensor enters the image. WidenedF32 is the
// conservative layout for consumers that read F32 weight bytes directly;
// NativeBF16 keeps BF16 rows for consumers routed through the float-projection
// kernels, which widen the operands exactly inside the multiplication.
enum class FloatTensorLayout : uint8_t { WidenedF32, NativeBF16 };

uint64_t orderedSourceRow(const RowOrder &order, uint64_t row) {
  if (row < order.from) return row;
  if (order.rotaryInterleaved) {
    const uint64_t head = (row - order.from) / order.headRows;
    const uint64_t dim = (row - order.from) % order.headRows;
    const uint64_t half = order.headRows / 2;
    return order.from + head * order.headRows + 2 * (dim % half) + (dim >= half ? 1 : 0);
  }
  const uint64_t head = (row - order.from) / order.headRows;
  return order.from + ((head % order.valueHeadsPerKey) * order.keyHeads + head / order.valueHeadsPerKey) * order.headRows +
         (row - order.from) % order.headRows;
}

// Plans one image. A missing tensor or one of a type this build cannot load
// is added to `problems` and left out of the image, so the planner can name
// every such tensor at once; a tensor of the wrong shape throws.
class Builder {
public:
  Builder(const GgufFile &file, const TargetGeometry &geometry, std::vector<std::string> &problems,
          std::string name, uint32_t layer, uint32_t type)
      : file_(file), geometry_(geometry), problems_(problems) {
    image_.name = std::move(name);
    image_.magic = kGgufImageMagic;
    image_.layer = layer;
    image_.type = type;
    const auto header = weightFileHeader(image_.magic, layer, type);
    image_.fills.push_back({0, {header.begin(), header.end()}});
    cursor_ = header.size();
  }

  // A norm as the fp32 values the norm kernels read: F32 as stored, BF16 or
  // F16 widened exactly (qwen4exp keeps its hyper/indexer/PLE norms BF16).
  void floatNorm(const std::string &name, uint64_t elements) {
    if (const GgufTensor *tensor = floatVectorAny(name, elements))
      copy(tensorRows(*tensor, 1, tensor->bytes), float32Conversion(*tensor));
  }

  // Quantized rows [N, K] repacked into planes, rows in `order`. `rows`
  // may exceed the tensor's own within one tail tile: a vocabulary that is
  // not a tile multiple pads its head section with zero rows.
  void quantized(const std::string &name, uint64_t rows, uint64_t columns, RowOrder order = {}) {
    if (const GgufTensor *coded = file_.find(name); coded && ggmlTrellisBits(coded->type)) {
      trellis(name, rows, columns, order);
      return;
    }
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() > rows || rows - tensor->rows() >= QUANT_TILE_ROWS ||
        tensor->columns() != columns)
      throw GgufError("unexpected shape for " + name);
    const uint32_t format = gguf_format_of(tensor->type);
    Repack repack = planes(format, rows, columns, name);
    if (format == GGUF_FMT_NVFP4) {
      // llama.cpp keeps NVFP4's tensor-global scale in a sibling F32 tensor
      // (`ssm_in.weight`'s `ssm_in.scale`) and multiplies the matmul's output
      // by it; the descriptor carries it once for the kernel's uniform
      // operand. An absent scale is 1, as llama.cpp's TENSOR_NOT_REQUIRED
      // reads it.
      std::string scaleName(name);
      if (scaleName.size() > 7 && scaleName.compare(scaleName.size() - 7, 7, ".weight") == 0)
        scaleName.replace(scaleName.size() - 7, 7, ".scale");
      if (const GgufTensor *scaleTensor = file_.find(scaleName)) {
        if (scaleTensor->type != ggml::kF32 || scaleTensor->elements() != 1)
          throw GgufError("unexpected shape for " + scaleName);
        float scale = 1.0f;
        file_.source().readData(scaleTensor->offset, {reinterpret_cast<uint8_t *>(&scale), 4});
        repack.scale = scale;
      }
      const uint32_t bits = std::bit_cast<uint32_t>(repack.scale);
      static_assert(offsetof(GgufTensorDescriptor, reserved) + sizeof(bits) <= sizeof(GgufTensorDescriptor));
      std::memcpy(image_.fills.back().bytes.data() + offsetof(GgufTensorDescriptor, reserved),
                  &bits, sizeof(bits));
    }
    repack.sources.push_back(
        tensorRows(*tensor, tensor->rows(), ggufRowBytes(kQuantFormats[format], columns), order));
    image_.repacks.push_back(std::move(repack));
  }

  // A row range of one quantized tensor as its own image section. The
  // official qwen4exp GGUF schema fuses tensors the packed loader consumes
  // separately (qkv+gate, beta+alpha, hyper down+inject); splitting them
  // here preserves the loader's exact section order instead of growing a
  // second runtime layout.
  void quantizedRange(const std::string &name, uint64_t first, uint64_t rows,
                      uint64_t columns, RowOrder order = {}) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->columns() != columns || first > tensor->rows() ||
        rows > tensor->rows() - first)
      throw GgufError("unexpected shape for " + name);
    const uint32_t format = gguf_format_of(tensor->type);
    Repack repack = planes(format, rows, columns, name);
    repack.sources.push_back(
        tensorRowRange(*tensor, first, rows,
                       ggufRowBytes(kQuantFormats[format], columns), order));
    image_.repacks.push_back(std::move(repack));
  }

  // A float row range with the same descriptor and conversion as
  // floatSegment.
  void floatSegmentRange(const std::string &name, uint64_t first,
                         uint64_t rows, uint64_t columns,
                         FloatTensorLayout layout) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kF32 && tensor->type != ggml::kBF16)) {
      reject(name, tensor);
      return;
    }
    if (tensor->columns() != columns || first > tensor->rows() ||
        rows > tensor->rows() - first)
      throw GgufError("unexpected shape for " + name);
    const bool preserve = tensor->type == ggml::kBF16 && layout == FloatTensorLayout::NativeBF16;
    descriptor(preserve ? ggml::kBF16 : ggml::kF32, rows, columns, {},
               {rows * columns * (preserve ? 2ull : 4ull), 0, 0}, name);
    copy(tensorRowRange(*tensor, first, rows, tensor->bytes / tensor->rows()),
         tensor->type == ggml::kBF16 && !preserve ? Conversion::WidenToFloat32
                                                  : Conversion::None);
  }

  // Raw float rows of a row range, as float32Rows writes one whole tensor.
  void float32RowRange(const std::string &name, uint64_t first,
                       uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kF32 && tensor->type != ggml::kBF16 &&
                    tensor->type != ggml::kF16)) {
      reject(name, tensor);
      return;
    }
    if (tensor->columns() != columns || first > tensor->rows() ||
        rows > tensor->rows() - first)
      throw GgufError("unexpected shape for " + name);
    copy(tensorRowRange(*tensor, first, rows, tensor->bytes / tensor->rows()),
         float32Conversion(*tensor));
  }

  // Small float rows stored inside a Q8_0 tensor, dequantized exactly on
  // the host. The official qwen4exp GGUFs quantize the fused hyper tensor
  // wholesale; its trailing injection rows are not a projection the block
  // kernels can read as GGUF planes, but they are only streams x streams
  // values per layer.
  void float32DequantizedQ8Range(const std::string &name, uint64_t first,
                                 uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kQ8_0 && tensor->type != ggml::kQ4_K)) {
      reject(name, tensor);
      return;
    }
    if (!columns || columns % 32 || tensor->columns() != columns ||
        first > tensor->rows() || rows > tensor->rows() - first)
      throw GgufError("unexpected shape for " + name);
    // Q4_K superblocks span 256 values; Q8_0 blocks span 32.
    const bool q4k = tensor->type == ggml::kQ4_K;
    if (q4k && columns % 256)
      throw GgufError("unexpected shape for " + name);
    const uint64_t rowBytes =
        q4k ? columns / 256 * 144 : columns / 32 * 34;
    if (uint64_t{tensor->rows()} * rowBytes != tensor->bytes)
      throw GgufError("unexpected size for " + name);
    std::vector<uint8_t> source(rows * rowBytes);
    file_.tensorSource(*tensor).readData(tensor->offset + first * rowBytes, source);
    std::vector<uint8_t> expanded(rows * columns * sizeof(float));
    auto *out = reinterpret_cast<float *>(expanded.data());
    const auto fp16 = [](const uint8_t *bytes) {
      uint16_t bits = uint16_t(bytes[0]) | uint16_t(bytes[1]) << 8;
      __fp16 half;
      std::memcpy(&half, &bits, sizeof half);
      return static_cast<float>(half);
    };
    for (uint64_t row = 0; row < rows; ++row) {
      const uint8_t *input = source.data() + row * rowBytes;
      if (!q4k) {
        for (uint64_t block = 0; block < columns / 32; ++block) {
          const uint8_t *q8 = input + block * 34;
          const float scale = fp16(q8);
          for (uint64_t i = 0; i < 32; ++i)
            out[row * columns + block * 32 + i] =
                scale * float(static_cast<int8_t>(q8[2 + i]));
        }
        continue;
      }
      // ggml block_q4_K: fp16 d, fp16 dmin, 12 packed scale/min bytes, then
      // 128 quant bytes — 256 values per block, eight 32-value sub-blocks.
      for (uint64_t block = 0; block < columns / 256; ++block) {
        const uint8_t *q4 = input + block * 144;
        const float d = fp16(q4);
        const float dmin = fp16(q4 + 2);
        const uint8_t *scales = q4 + 4;
        const uint8_t *qs = q4 + 16;
        float *y = out + row * columns + block * 256;
        uint64_t is = 0;
        for (uint64_t group = 0; group < 4; ++group) {
          for (const uint64_t half : {0ull, 1ull}) {
            const uint64_t sub = is + half;
            uint8_t sc, mm;
            if (sub < 4) {
              sc = scales[sub] & 63;
              mm = scales[sub + 4] & 63;
            } else {
              sc = (scales[sub + 4] & 0xF) | ((scales[sub - 4] >> 6) << 4);
              mm = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
            }
            const float scale = d * sc;
            const float min = dmin * mm;
            for (uint64_t l = 0; l < 32; ++l) {
              const uint8_t packed = qs[group * 32 + l];
              const uint32_t nibble = half ? packed >> 4 : packed & 0xF;
              y[group * 64 + half * 32 + l] = scale * float(nibble) - min;
            }
          }
          is += 2;
        }
      }
    }
    image_.fills.push_back({section(expanded.size()), std::move(expanded)});
  }

  // The official schema's fused beta+alpha projection, split into the same
  // combined segment alphaBeta writes from two tensors.
  void alphaBetaFused(const std::string &name, FloatTensorLayout layout) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || !alphaBetaType(tensor->type)) {
      reject(name, tensor);
      return;
    }
    const uint32_t heads = geometry_.gdnValueHeads, hidden = geometry_.hiddenSize;
    if (tensor->rows() != 2ull * heads || tensor->columns() != hidden)
      throw GgufError("beta+alpha must be [2 * heads, hidden]: " + name);
    if (tensor->type == ggml::kF32 || tensor->type == ggml::kBF16) {
      const bool preserve = tensor->type == ggml::kBF16 && layout == FloatTensorLayout::NativeBF16;
      const uint64_t elementBytes = preserve ? 2ull : 4ull;
      const uint64_t bytes = elementBytes * tensor->elements();
      descriptor(preserve ? ggml::kBF16 : ggml::kF32, 2ull * heads, hidden, {},
                 {bytes, 0, 0}, name);
      uint64_t destination = section(bytes);
      const uint64_t rowBytes = tensor->bytes / tensor->rows();
      const Conversion conversion =
          tensor->type == ggml::kBF16 && !preserve ? Conversion::WidenToFloat32
                                                   : Conversion::None;
      for (const uint64_t first : {0ull, uint64_t{heads}}) {
        TensorRows rows = tensorRowRange(*tensor, first, heads, rowBytes, grouped(0, 1));
        image_.copies.push_back({destination, rows, conversion});
        destination += uint64_t{heads} * hidden * elementBytes;
      }
      return;
    }
    if (2 * heads > QUANT_TILE_ROWS) throw GgufError("alpha/beta rows exceed one 256-row tile");
    const uint32_t format = gguf_format_of(tensor->type);
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[format], hidden);
    Repack repack = planes(format, QUANT_TILE_ROWS, hidden, name);
    repack.sources.push_back(tensorRowRange(*tensor, 0, heads, rowBytes, grouped(0, 1)));
    repack.sources.push_back(tensorRowRange(*tensor, heads, heads, rowBytes, grouped(0, 1)));
    image_.repacks.push_back(std::move(repack));
  }

  // A quantized routed-expert tensor's descriptor without its payload. The
  // byte counts are still the full engine-native plane sizes: the runtime
  // reader uses them as shape/geometry metadata, while the expert-stream
  // sidecar supplies the bytes. The section order is unchanged, so every
  // resident tensor after it keeps its positional WeightStore reads.
  void streamedQuantized(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("unexpected shape for " + name);
    const uint32_t format = gguf_format_of(tensor->type);
    if (!rows || columns % quant_register_unit(format))
      throw GgufError("tensor is not tile aligned: " + name);
    const uint64_t storedRows =
        (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    const QuantFormat &layout = kQuantFormats[format];
    const GgufPlaneBytes bytes = ggufPlaneBytes(layout, storedRows, columns);
    descriptor(layout.ggml_type, rows, columns, layout, bytes, name);
  }

  // A NariQ trellis tensor, copied compressed with its side tensors. Row
  // regrouping cannot touch the coded tiles, so it is composed into pout:
  // image row r reads source logical row source(r), new_pout[r] =
  // original_pout[source(r)].
  void trellis(const std::string &name, uint64_t rows, uint64_t columns, RowOrder order = {}) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || !ggmlTrellisBits(tensor->type)) {
      reject(name, tensor);
      return;
    }
    TrellisTensorInfo info;
    try {
      info = readTrellisTensor(file_, name);
    } catch (const GgufError &) {
      reject(name, tensor);
      return;
    }
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("unexpected shape for " + name);
    descriptor(tensor->type, rows, columns, {}, {tensor->bytes, info.s16->bytes, info.pre->bytes}, name);
    GgufTrellisDescriptor d{};
    d.bits = info.bits();
    d.inputBlock = info.descriptor.colsKind ? info.descriptor.colsBlock : 1;
    d.outputBlock = info.descriptor.rowsKind ? info.descriptor.rowsBlock : 1;
    d.codesBytes = tensor->bytes;
    d.scalesBytes = info.s16->bytes;
    d.preBytes = info.pre->bytes;
    d.postBytes = info.post->bytes;
    d.pinBytes = info.pin ? info.pin->bytes : 0;
    const bool ordered = order.from != UINT64_MAX;
    d.poutBytes = info.pout || ordered ? rows * sizeof(int32_t) : 0;
    d.flags = (d.pinBytes ? 1u : 0u) | (d.poutBytes ? 2u : 0u);
    std::vector<uint8_t> encoded(sizeof d);
    std::memcpy(encoded.data(), &d, sizeof d);
    image_.fills.push_back({section(encoded.size()), std::move(encoded)});
    copy(tensorRows(*tensor, 1, tensor->bytes));
    copy(tensorRows(*info.s16, 1, info.s16->bytes));
    copy(tensorRows(*info.pre, 1, info.pre->bytes));
    copy(tensorRows(*info.post, 1, info.post->bytes));
    if (info.pin) copy(tensorRows(*info.pin, 1, info.pin->bytes));
    if (d.poutBytes) {
      std::vector<int32_t> original(rows);
      if (info.pout)
        file_.source().readData(info.pout->offset, {reinterpret_cast<uint8_t *>(original.data()), info.pout->bytes});
      else
        for (uint32_t row = 0; row < rows; ++row) original[row] = static_cast<int32_t>(row);
      std::vector<int32_t> composed(rows);
      for (uint64_t row = 0; row < rows; ++row) {
        const uint64_t source = ordered ? orderedSourceRow(order, row) : row;
        if (source >= rows || original[source] < 0 || uint64_t(original[source]) >= rows)
          throw GgufError("invalid trellis output gather: " + name);
        composed[row] = original[source];
      }
      std::vector<uint8_t> bytes(rows * sizeof(int32_t));
      std::memcpy(bytes.data(), composed.data(), bytes.size());
      image_.fills.push_back({section(bytes.size()), std::move(bytes)});
    }
  }

  // The banded NariQ output head: every band's trellis sections in band
  // order, then output.vocab_gather.
  void trellisHead(uint32_t bands, uint64_t rows, uint64_t columns) {
    uint64_t covered = 0;
    for (uint32_t band = 0; band < bands; ++band) {
      char suffix[32];
      std::snprintf(suffix, sizeof suffix, "output.band%02u.weight", band);
      const GgufTensor *tensor = file_.find(suffix);
      if (!tensor) {
        reject(suffix, nullptr);
        continue;
      }
      trellis(suffix, tensor->rows(), columns);
      covered += tensor->rows();
    }
    if (covered != rows) throw GgufError("trellis output bands do not cover the vocabulary");
    if (const GgufTensor *gather = file_.find("output.vocab_gather")) {
      if (gather->type != ggml::kI32 || gather->elements() != rows)
        throw GgufError("unexpected shape for output.vocab_gather");
      std::vector<int32_t> original(rows);
      file_.source().readData(gather->offset, {reinterpret_cast<uint8_t *>(original.data()), gather->bytes});
      std::vector<int32_t> inverse(rows, -1);
      for (uint64_t row = 0; row < rows; ++row) {
        if (original[row] < 0 || uint64_t(original[row]) >= rows || inverse[static_cast<uint32_t>(original[row])] != -1)
          throw GgufError("output.vocab_gather is not a permutation");
        inverse[static_cast<uint32_t>(original[row])] = static_cast<int32_t>(row);
      }
      std::vector<uint8_t> bytes(rows * sizeof(int32_t));
      std::memcpy(bytes.data(), inverse.data(), bytes.size());
      image_.fills.push_back({section(bytes.size()), std::move(bytes)});
    } else {
      reject("output.vocab_gather", nullptr);
    }
  }

  // beta (value heads rows) | alpha (value heads rows), rows in grouped head
  // order: one 256-row tensor of their format padded with zero rows, or one
  // float tensor. NativeBF16 keeps BF16 rows for the float kernels; widening
  // them to F32 would be exact but double every decode projection's weight
  // traffic.
  void alphaBeta(const std::string &betaName, const std::string &alphaName,
                 FloatTensorLayout layout = FloatTensorLayout::WidenedF32) {
    const GgufTensor *beta = file_.find(betaName), *alpha = file_.find(alphaName);
    const bool trellisPair = beta && alpha && ggmlTrellisBits(beta->type) && beta->type == alpha->type;
    if (!beta || !alpha || beta->type != alpha->type || (!trellisPair && !alphaBetaType(beta->type))) {
      reject(betaName, beta);
      reject(alphaName, alpha);
      return;
    }
    const uint32_t heads = geometry_.gdnValueHeads, hidden = geometry_.hiddenSize;
    if (trellisPair) {
      if (beta->type != alpha->type)
        throw GgufError("trellis alpha/beta must share their type: " + betaName);
      trellis(betaName, heads, hidden, grouped(0, 1));
      trellis(alphaName, heads, hidden, grouped(0, 1));
      return;
    }
    for (const GgufTensor *t : {beta, alpha})
      if (t->rows() != heads || t->columns() != hidden)
        throw GgufError("alpha/beta must be [" + std::to_string(heads) + ", hidden]: " + t->name);
    if (beta->type == ggml::kF32 || beta->type == ggml::kBF16) {
      const bool preserve = beta->type == ggml::kBF16 && layout == FloatTensorLayout::NativeBF16;
      const uint64_t elementBytes = preserve ? 2ull : 4ull;
      const uint64_t bytes = elementBytes * (beta->elements() + alpha->elements());
      descriptor(preserve ? ggml::kBF16 : ggml::kF32, 2ull * heads, hidden, {}, {bytes, 0, 0}, betaName);
      uint64_t destination = section(bytes);
      for (const GgufTensor *t : {beta, alpha}) {
        image_.copies.push_back({destination, tensorRows(*t, heads, t->bytes / heads, grouped(0, 1)),
                                 t->type == ggml::kBF16 && !preserve ? Conversion::WidenToFloat32 : Conversion::None});
        destination += t->elements() * elementBytes;
      }
      return;
    }
    if (2 * heads > QUANT_TILE_ROWS) throw GgufError("alpha/beta rows exceed one 256-row tile");
    const uint32_t format = gguf_format_of(beta->type);
    const uint64_t rowBytes = ggufRowBytes(kQuantFormats[format], hidden);
    Repack repack = planes(format, QUANT_TILE_ROWS, hidden, alphaName);
    for (const GgufTensor *t : {beta, alpha}) repack.sources.push_back(tensorRows(*t, heads, rowBytes, grouped(0, 1)));
    image_.repacks.push_back(std::move(repack));
  }

  // The convolution taps of every channel, q and k channels as stored, then
  // value channels in grouped head order, as the exact bf16 values the GDN
  // kernels read.
  void convolution(const std::string &name, uint64_t keyRows) {
    const uint32_t channels = geometry_.convolutionDimension;
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kF32 && tensor->type != ggml::kBF16)) {
      reject(name, tensor);
      return;
    }
    if (tensor->elements() != uint64_t{channels} * kGdnConvolutionTaps)
      throw GgufError("unexpected shape for " + name);
    copy(tensorRows(*tensor, channels, tensor->bytes / channels, grouped(keyRows, geometry_.gdnHeadDimension)),
         tensor->type == ggml::kBF16 ? Conversion::None : Conversion::NarrowToBfloat16);
  }

  // The depthwise conv's per-channel bias, as the bf16 values the conv
  // kernels read (Nemotron's ssm_conv1d.bias).
  void convBias(const std::string &name) {
    if (const GgufTensor *tensor = floatVector(name, geometry_.convolutionDimension))
      copy(tensorRows(*tensor, 1, tensor->bytes),
           Conversion::RoundToBfloat16);
  }

  // LFM2's conv kernel F32, as the bf16 values the conv kernel reads, in
  // the stored channel-major [channels, taps] order. The taps are a few
  // thousand values: rounding them is how every serving stack loads the
  // QAD builds, whose distilled F32 taps do not narrow exactly.
  void convTaps(const std::string &name) {
    const uint32_t channels = geometry_.convolutionDimension;
    const uint64_t taps = geometry_.convolutionTaps ? geometry_.convolutionTaps : kGdnConvolutionTaps;
    if (const GgufTensor *tensor = floatVector(name, channels * taps))
      copy(tensorRows(*tensor, taps, tensor->bytes / taps),
           Conversion::RoundToBfloat16);
  }

  // A per value head F32 vector in grouped head order: as stored, or as the
  // exact bf16 values the kernels read.
  void headVector(const std::string &name, Conversion conversion) {
    const uint32_t heads = geometry_.gdnValueHeads;
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kF32 && tensor->type != ggml::kBF16)) {
      reject(name, tensor);
      return;
    }
    if (tensor->elements() != heads) throw GgufError("unexpected shape for " + name);
    Conversion actual = conversion;
    if (tensor->type == ggml::kBF16)
      actual = conversion == Conversion::None ? Conversion::WidenToFloat32 : Conversion::None;
    copy(tensorRows(*tensor, heads, tensor->bytes / heads, grouped(0, 1)), actual);
  }

  // A per Mamba-2 head F32 vector in stored order — nemotron's heads are
  // already group-major, unlike the GDN vectors headVector regroups: as
  // stored, or the exact bf16 values the kernels read.
  void mambaHeadVector(const std::string &name, Conversion conversion) {
    const uint32_t heads = geometry_.mambaHeads;
    if (const GgufTensor *tensor = floatVector(name, heads))
      copy(tensorRows(*tensor, heads, tensor->bytes / heads), conversion);
  }

  // Native token rows, gathered by the embedding kernel.
  void embeddingRows(const std::string &name) {
    embeddingRowsShape(name, geometry_.vocabularySize, geometry_.hiddenSize);
  }

  // embeddingRows with an explicit shape: qwen4exp's PLE table rows are not
  // the vocabulary's (320001536 x 160 against 248320 x 2560).
  void embeddingRowsShape(const std::string &name, uint64_t rows, uint64_t columns) {
    if (const GgufTensor *coded = file_.find(name); coded && ggmlTrellisBits(coded->type)) {
      if (coded->rows() != rows || coded->columns() != columns)
        throw GgufError("unexpected shape for " + name);
      trellis(name, coded->rows(), coded->columns());
      return;
    }
    const GgufTensor *tensor = find(name, embeddingType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("unexpected shape for " + name);
    copiedRows(*tensor);
  }

  // An F32 tensor [rows, columns] as stored (the MoE router and the
  // shared-expert scalar gate, which llama.cpp keeps unquantized).
  void floatTensor(const std::string &name, uint64_t rows, uint64_t columns) {
    const GgufTensor *tensor = find(name, floatType);
    if (!tensor) return;
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected an F32 [" + std::to_string(rows) + ", " + std::to_string(columns) +
                      "] tensor: " + name);
    copiedRows(*tensor);
  }

  // A [rows, columns] float segment in the layout its consumer is tagged for:
  // NativeBF16 keeps BF16 rows for the float kernels, which widen the operands
  // exactly inside the multiplication; WidenedF32 writes the same values as
  // F32 for consumers that read F32 weight bytes directly.
  void floatSegment(const std::string &name, uint64_t rows, uint64_t columns,
                    FloatTensorLayout layout = FloatTensorLayout::WidenedF32) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kF32 && tensor->type != ggml::kBF16)) {
      reject(name, tensor);
      return;
    }
    if (tensor->rows() != rows || tensor->columns() != columns)
      throw GgufError("expected a float [" + std::to_string(rows) + ", " + std::to_string(columns) +
                      "] tensor: " + name);
    const bool preserve = tensor->type == ggml::kBF16 && layout == FloatTensorLayout::NativeBF16;
    const uint64_t widening = tensor->type == ggml::kBF16 && !preserve ? 2 : 1;
    descriptor(preserve ? ggml::kBF16 : ggml::kF32, rows, columns, {},
               {rows * columns * (preserve ? 2ull : 4ull), 0, 0}, name);
    copy(tensorRows(*tensor, rows, tensor->bytes / rows),
         widening == 2 ? Conversion::WidenToFloat32 : Conversion::None);
  }

  // Raw fp32 rows without a descriptor (qwen4exp's hyper-injected weights
  // and PLE convolution taps): F32 as stored, BF16/F16 widened exactly.
  void float32Rows(const std::string &name, uint64_t elements) {
    if (const GgufTensor *tensor = floatVectorAny(name, elements))
      copy(tensorRows(*tensor, 1, tensor->bytes), float32Conversion(*tensor));
  }

  // One routed-expert gate/up tensor [experts * width, hidden], padded to
  // padWidth intermediate rows per expert. The zero rows make every expert a
  // whole number of 256-row plane tiles, so its plane bytes stay contiguous
  // for expert streaming and the padded units contribute nothing.
  void paddedExpertGateUp(const std::string &name, uint64_t experts, uint64_t width,
                          uint64_t padWidth, uint64_t hidden) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != experts * width || tensor->columns() != hidden || padWidth < width)
      throw GgufError("unexpected shape for " + name);
    const uint32_t format = gguf_format_of(tensor->type);
    const uint64_t sourceRowBytes = ggufRowBytes(kQuantFormats[format], hidden);
    TensorRows base = tensorRows(*tensor, tensor->rows(), sourceRowBytes);
    Repack repack = planes(format, experts * padWidth, hidden, name);
    for (uint64_t expert = 0; expert < experts; ++expert) {
      TensorRows rows = base;
      rows.first = expert * width;
      rows.rows = width;
      repack.sources.push_back(rows);
      TensorRows zeros = rows;
      zeros.first = 0;
      zeros.rows = padWidth - width;
      zeros.zeros = true;
      zeros.file = nullptr;
      repack.sources.push_back(std::move(zeros));
    }
    image_.repacks.push_back(std::move(repack));
  }

  // One routed-expert down tensor [experts * hidden, width], repacked with
  // padWidth input columns. Its rows already tile by expert where hidden is
  // a tile multiple; the added columns are zero native blocks.
  void paddedExpertDown(const std::string &name, uint64_t experts, uint64_t hidden,
                        uint64_t width, uint64_t padWidth) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != experts * hidden || tensor->columns() != width || padWidth < width)
      throw GgufError("unexpected shape for " + name);
    const uint32_t format = gguf_format_of(tensor->type);
    const uint64_t sourceRowBytes = ggufRowBytes(kQuantFormats[format], width);
    Repack repack = planes(format, experts * hidden, padWidth, name);
    repack.sources.push_back(tensorRows(*tensor, tensor->rows(), sourceRowBytes));
    image_.repacks.push_back(std::move(repack));
  }

  // The padded routed-expert descriptors of qwen4exp's streamExperts plan.
  // The GGUF tensors keep their logical 640-wide intermediate; the runtime
  // shape and sidecar planes use the 768-wide tile-padded expert. No payload
  // sections follow these descriptors — the sidecar supplies them.
  void streamedPaddedExpertGateUp(const std::string &name, uint64_t experts,
                                  uint64_t width, uint64_t padWidth,
                                  uint64_t hidden) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != experts * width || tensor->columns() != hidden ||
        padWidth < width || padWidth % QUANT_TILE_ROWS)
      throw GgufError("unexpected shape for " + name);
    streamedPaddedDescriptor(*tensor, experts * padWidth, hidden);
  }

  void streamedPaddedExpertDown(const std::string &name, uint64_t experts,
                                uint64_t hidden, uint64_t width,
                                uint64_t padWidth) {
    const GgufTensor *tensor = find(name, quantizedType);
    if (!tensor) return;
    if (tensor->rows() != experts * hidden || tensor->columns() != width ||
        padWidth < width || padWidth % QUANT_TILE_ROWS)
      throw GgufError("unexpected shape for " + name);
    streamedPaddedDescriptor(*tensor, experts * hidden, padWidth);
  }

  // Value heads of headRows rows from row `from` on, in grouped order.
  RowOrder grouped(uint64_t from, uint32_t headRows) const {
    return {from, headRows, geometry_.gdnKeyHeads, geometry_.gdnValueHeads / geometry_.gdnKeyHeads};
  }

  Image finish() {
    image_.bytes = alignWeightOffset(cursor_);
    return std::move(image_);
  }

private:
  void reject(const std::string &name, const GgufTensor *tensor) {
    problems_.push_back(name + (tensor ? " (" + ggmlTypeName(tensor->type) + ")" : " (missing)"));
  }

  // The tensor `name` when it is present and of an accepted type.
  const GgufTensor *find(const std::string &name, bool (*accepted)(uint32_t type)) {
    const GgufTensor *tensor = file_.find(name);
    if (tensor && accepted(tensor->type)) return tensor;
    reject(name, tensor);
    return nullptr;
  }

  static Conversion float32Conversion(const GgufTensor &tensor) {
    if (tensor.type == ggml::kBF16) return Conversion::WidenToFloat32;
    if (tensor.type == ggml::kF16) return Conversion::WidenF16ToFloat32;
    return Conversion::None;
  }

  // A float vector of F32, BF16 or F16 values.
  const GgufTensor *floatVectorAny(const std::string &name, uint64_t elements) {
    const GgufTensor *tensor = file_.find(name);
    if (!tensor || (tensor->type != ggml::kF32 && tensor->type != ggml::kBF16 && tensor->type != ggml::kF16)) {
      reject(name, tensor);
      return nullptr;
    }
    if (tensor->elements() != elements) throw GgufError("unexpected shape for " + name);
    return tensor;
  }

  const GgufTensor *floatVector(const std::string &name, uint64_t elements) {
    const GgufTensor *tensor = find(name, floatType);
    if (tensor && tensor->elements() != elements) throw GgufError("unexpected shape for " + name);
    return tensor;
  }

  uint64_t section(uint64_t bytes) {
    if (!bytes) throw GgufError("empty image section in " + image_.name);
    const uint64_t start = alignWeightOffset(cursor_);
    cursor_ = start + bytes;
    return start;
  }

  TensorRows tensorRows(const GgufTensor &tensor, uint64_t count, uint64_t rowBytes, RowOrder order = {}) const {
    if (!count || count * rowBytes != tensor.bytes) throw GgufError("unexpected size for " + tensor.name);
    TensorRows rows{tensor.name, tensor.type, tensor.offset, count, rowBytes, order};
    rows.file = &file_.tensorSource(tensor);
    return rows;
  }

  TensorRows tensorRowRange(const GgufTensor &tensor, uint64_t first,
                            uint64_t count, uint64_t rowBytes,
                            RowOrder order = {}) const {
    if (!count || first > tensor.rows() || count > tensor.rows() - first ||
        (first + count) * rowBytes > tensor.bytes)
      throw GgufError("unexpected size for " + tensor.name);
    TensorRows rows{tensor.name, tensor.type, tensor.offset, count, rowBytes, order};
    rows.first = first;
    rows.file = &file_.tensorSource(tensor);
    return rows;
  }

  // Rows written as stored, narrowed to bf16, or widened to F32, into
  // their own section.
  void copy(TensorRows source, Conversion conversion = Conversion::None) {
    uint64_t bytes = source.rows * source.rowBytes;
    if (conversion == Conversion::NarrowToBfloat16 || conversion == Conversion::RoundToBfloat16)
      bytes /= 2;
    else if (conversion == Conversion::WidenToFloat32 || conversion == Conversion::WidenF16ToFloat32)
      bytes *= 2;
    image_.copies.push_back({section(bytes), std::move(source), conversion});
  }

  // A tensor's rows as stored, after their descriptor.
  void copiedRows(const GgufTensor &tensor) {
    descriptor(tensor.type, tensor.rows(), tensor.columns(), {}, {tensor.bytes, 0, 0}, tensor.name);
    copy(tensorRows(tensor, tensor.rows(), tensor.bytes / tensor.rows()));
  }

  // The descriptor and planes of a [rows, columns] quantized tensor. The
  // column unit is the format's register-tile span — 64 inputs for the
  // one-meta-group formats (Q4_0, Q8_0, MXFP4 — nemotron's 2688-wide
  // hidden fills forty-two), a whole 256-superblock for the K-quants. The
  // planes store whole 256-row tiles: a tensor whose rows are not a tile
  // multiple (nemotron's 2688-wide outputs) declares its logical rows and
  // pads its stored tiles; the tail rows' stale bytes are never read.
  Repack planes(uint32_t format, uint64_t rows, uint64_t columns, const std::string &name) {
    if (!rows || columns % quant_register_unit(format))
      throw GgufError("tensor is not tile aligned: " + name);
    const uint64_t storedRows =
        (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    const QuantFormat &layout = kQuantFormats[format];
    const GgufPlaneBytes bytes = ggufPlaneBytes(layout, storedRows, columns);
    descriptor(layout.ggml_type, rows, columns, layout, bytes, name);
    const bool i4b = format == GGUF_FMT_Q40 && rows % GGUF_TILE_COLUMNS == 0 && decodeI4bEnabled() && decodeI4bProjection(name);
    if (i4b) {
      const uint32_t bits = kGgufDescriptorI4b;
      static_assert(offsetof(GgufTensorDescriptor, reserved) + sizeof(bits) <= sizeof(GgufTensorDescriptor));
      std::memcpy(image_.fills.back().bytes.data() + offsetof(GgufTensorDescriptor, reserved),
                  &bits, sizeof(bits));
    }
    Repack repack;
    repack.format = format;
    repack.rows = storedRows;
    repack.columns = columns;
    repack.i4b = i4b;
    repack.plane0 = section(bytes.plane0);
    repack.plane1 = bytes.plane1 ? section(bytes.plane1) : 0;
    repack.meta = section(bytes.meta);
    return repack;
  }

  // The metadata-only descriptor of a padded expert tensor in a stream
  // image: full engine-native plane sizes, but no plane sections after it.
  void streamedPaddedDescriptor(const GgufTensor &tensor, uint64_t rows,
                                uint64_t columns) {
    const uint32_t format = gguf_format_of(tensor.type);
    if (!rows || columns % quant_register_unit(format))
      throw GgufError("tensor is not tile aligned: " + tensor.name);
    const uint64_t storedRows =
        (rows + QUANT_TILE_ROWS - 1) / QUANT_TILE_ROWS * QUANT_TILE_ROWS;
    const QuantFormat &layout = kQuantFormats[format];
    const GgufPlaneBytes bytes = ggufPlaneBytes(layout, storedRows, columns);
    descriptor(layout.ggml_type, rows, columns, layout, bytes, tensor.name);
  }

  // The descriptor of a tensor of `type`, quantized in `format` (a float
  // tensor has neither per-group nor meta bytes).
  void descriptor(uint32_t type, uint64_t rows, uint64_t columns, const QuantFormat &format,
                  const GgufPlaneBytes &bytes, const std::string &name) {
    if (rows > std::numeric_limits<uint32_t>::max() || columns > std::numeric_limits<uint32_t>::max())
      throw GgufError("tensor is too large for its descriptor: " + name);
    GgufTensorDescriptor d{};
    d.type = type;
    d.outputSize = static_cast<uint32_t>(rows);
    d.inputSize = static_cast<uint32_t>(columns);
    d.p0 = format.plane0_bytes;
    d.p1 = format.plane1_bytes;
    d.metaBytes = format.meta_bytes;
    d.metaGroups = format.meta_groups;
    d.plane0Bytes = bytes.plane0;
    d.plane1Bytes = bytes.plane1;
    d.metaTotalBytes = bytes.meta;
    std::vector<uint8_t> encoded(sizeof d);
    std::memcpy(encoded.data(), &d, sizeof d);
    image_.fills.push_back({section(encoded.size()), std::move(encoded)});
  }

  const GgufFile &file_;
  const TargetGeometry &geometry_;
  std::vector<std::string> &problems_;
  Image image_;
  uint64_t cursor_ = 0;
};

std::string prefix(uint32_t layer) { return "blk." + std::to_string(layer) + "."; }

// The dense ("llama" arch) and LFM2 GGUFs' metadata: their fields differ
// from the qwen35 family (no ssm/full_attention_interval keys; LFM2's
// head_count_kv is a per-layer array). Optional keys are checked only when
// the file declares them.
void requireNewTargetMetadata(const GgufFile &file, const TargetGeometry &geometry,
                              const std::string &arch) {
  // A bidirectional target — the d1-omni decision encoder states
  // attention.causal false — has no compiled kernels: refuse by name
  // rather than report its first differing field. An lfm3 decision model's
  // GGUF declares the flag with its lfm3.decision.type (d1-2B): the
  // decision pathway runs the tower causally, score-only, so the flag does
  // not refuse a file that states one.
  if (file.unsignedValue(arch + ".attention.causal") ==
          std::optional<uint64_t>{0} &&
      !(arch == "lfm3" && file.stringValue(arch + ".decision.type")))
    throw GgufError(
        "this GGUF is a bidirectional encoder (attention.causal false); "
        "RichEngine does not serve it");
  std::string mismatched;
  const auto expect = [&](const char *key, uint64_t value) {
    const std::optional<uint64_t> found = file.unsignedValue(arch + "." + key);
    if (found != value)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " " +
                    (found ? std::to_string(*found) : "missing") + " (expected " + std::to_string(value) + ")";
  };
  const auto expectOptional = [&](const char *key, uint64_t value) {
    if (const std::optional<uint64_t> found = file.unsignedValue(arch + "." + key);
        found && *found != value)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " " +
                    std::to_string(*found) + " (expected " + std::to_string(value) + ")";
  };
  const auto expectFloat = [&](const char *key, double value) {
    const std::optional<double> found = file.floatValue(arch + "." + key);
    if (found && std::abs(*found - value) <= value * 1e-6) return;
    std::ostringstream text;
    text << (mismatched.empty() ? "" : ", ") << key << ' ';
    if (found) text << *found;
    else text << "missing";
    text << " (expected " << value << ')';
    mismatched += text.str();
  };
  expect("block_count", geometry.layers);
  expect("embedding_length", geometry.hiddenSize);
  expect("feed_forward_length", geometry.intermediateSize);
  // LFM3's sliding-window pattern marks its local attention layers: true
  // exactly on the layers that attend but are not global.
  if (arch == "lfm3") {
    if (const std::optional<std::span<const double>> pattern =
            file.numericArray(arch + ".attention.sliding_window_pattern")) {
      for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
        if (layer >= pattern->size()) break;
        const bool expected = geometry.isFullAttentionLayer(layer) &&
                              !geometry.isGlobalAttentionLayer(layer);
        if (static_cast<bool>((*pattern)[layer]) != expected)
          mismatched += (mismatched.empty() ? "" : ", ") +
                        std::string("attention.sliding_window_pattern[") +
                        std::to_string(layer) + "]";
      }
    }
    if (geometry.slidingWindowTokens)
      expect("attention.sliding_window", geometry.slidingWindowTokens);
    if (geometry.altRotaryTheta)
      expectFloat("rope.freq_base_swa", geometry.rotaryTheta);
  }
  // LFM2 writes per-layer head arrays; a scalar means the whole model.
  if (const std::optional<std::span<const double>> heads =
          file.numericArray(arch + ".attention.head_count")) {
    for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
      if (layer >= heads->size()) break;
      const uint64_t expected =
          geometry.isFullAttentionLayer(layer)
              ? geometry.attentionWidth / geometry.attentionHeadDimension
              : 0;
      if (uint64_t((*heads)[layer]) != expected)
        mismatched += (mismatched.empty() ? "" : ", ") +
                      std::string("attention.head_count[") + std::to_string(layer) + "]";
    }
  } else {
    expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
  }
  if (const std::optional<std::span<const double>> kvs =
          file.numericArray(arch + ".attention.head_count_kv")) {
    for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
      if (layer >= kvs->size()) break;
      const uint64_t expected =
          geometry.isFullAttentionLayer(layer) ? geometry.attentionKvHeads : 0;
      if (uint64_t((*kvs)[layer]) != expected)
        mismatched += (mismatched.empty() ? "" : ", ") +
                      std::string("attention.head_count_kv[") + std::to_string(layer) + "]";
    }
  } else {
    expect("attention.head_count_kv", geometry.attentionKvHeads);
  }
  expectOptional("attention.key_length", geometry.attentionHeadDimension);
  expectOptional("attention.value_length", geometry.attentionHeadDimension);
  expectOptional("rope.dimension_count", 2ull * geometry.rotaryPairs);
  // An lfm3's global layers carry the declared rope.freq_base; the sliding
  // layers' rope.freq_base_swa is checked above.
  expectFloat("rope.freq_base",
              geometry.altRotaryTheta ? geometry.altRotaryTheta
                                      : geometry.rotaryTheta);
  expectFloat("attention.layer_norm_rms_epsilon", geometry.rmsEpsilon);
  if (arch == "lfm2" || arch == "lfm2moe" || arch == "lfm3")
    expect("shortconv.l_cache", geometry.convolutionTaps ? geometry.convolutionTaps : 3);
  if (arch == "granite") {
    // Granite's fixed softmax multiplier, and the unit scales we do not
    // support: a 1.0 default may still be declared.
    expectFloat("attention.scale", geometry.attentionScale);
    expectFloat("embedding_scale", 1.0);
    expectFloat("residual_scale", 1.0);
    expectFloat("logit_scale", 1.0);
  }
  if (arch == "lfm2moe") {
    // The sigmoid-gated MoE without a shared expert.
    expect("expert_count", geometry.experts);
    expect("expert_used_count", geometry.expertsPerToken);
    expect("expert_feed_forward_length", geometry.expertIntermediateSize);
    expect("leading_dense_block_count", geometry.leadingDenseLayers);
    expect("expert_gating_func", 2); // sigmoid
  }
  if (const auto scaling = file.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("rope.scaling.type ") + *scaling + " (expected none)";
  if (!mismatched.empty()) throw GgufError("GGUF metadata does not match the target: " + mismatched);
}

void requireMaxwellMetadata(const GgufFile &file, const TargetGeometry &geometry,
                            const std::string &arch);
void requireNemotronMetadata(const GgufFile &file, const TargetGeometry &geometry,
                             const std::string &arch);

// The target geometry the metadata declares, with the rotary embedding and
// norms the kernels compute: the RoPE base and rotated dimensions, the RMS
// epsilon and no RoPE scaling. One error names every mismatch.
void requireQwen4Metadata(const GgufFile &file, const TargetGeometry &geometry,
                          const std::string &arch);

void requireMetadata(const GgufFile &file, const TargetGeometry &geometry) {
  const std::string arch = geometry.architecture();
  if (file.architecture() != arch)
    throw GgufError("GGUF architecture is " + file.architecture() + ", but the package's target is " + arch);
  if (arch == "qwen4exp") {
    requireQwen4Metadata(file, geometry, arch);
    return;
  }
  if (arch == "maxwell-moe") {
    requireMaxwellMetadata(file, geometry, arch);
    return;
  }
  if (arch == "nemotron_h_moe") {
    requireNemotronMetadata(file, geometry, arch);
    return;
  }
  if (arch == "llama" || arch == "lfm2" || arch == "lfm2moe" ||
      arch == "lfm3" || arch == "granite") {
    requireNewTargetMetadata(file, geometry, arch);
    return;
  }
  std::string mismatched;
  const auto expect = [&](const char *key, uint64_t value) {
    const std::optional<uint64_t> found = file.unsignedValue(arch + "." + key);
    if (found != value)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " " +
                    (found ? std::to_string(*found) : "missing") + " (expected " + std::to_string(value) + ")";
  };
  // A float equal to value up to its F32 rounding.
  const auto expectFloat = [&](const char *key, double value) {
    const std::optional<double> found = file.floatValue(arch + "." + key);
    if (found && std::abs(*found - value) <= value * 1e-6) return;
    std::ostringstream text;
    text << (mismatched.empty() ? "" : ", ") << key << ' ';
    if (found) text << *found;
    else text << "missing";
    text << " (expected " << value << ')';
    mismatched += text.str();
  };
  expect("block_count", geometry.layers + file.unsignedValue(arch + ".nextn_predict_layers").value_or(0));
  expect("embedding_length", geometry.hiddenSize);
  expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
  expect("attention.head_count_kv", geometry.attentionKvHeads);
  expect("attention.key_length", geometry.attentionHeadDimension);
  expect("attention.value_length", geometry.attentionHeadDimension);
  expect("rope.dimension_count", 2ull * geometry.rotaryPairs);
  expectFloat("rope.freq_base", geometry.rotaryTheta);
  expectFloat("attention.layer_norm_rms_epsilon", 1e-6);
  if (const auto scaling = file.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("rope.scaling.type ") + *scaling + " (expected none)";
  expect("full_attention_interval", geometry.fullAttentionPeriod);
  expect("ssm.conv_kernel", kGdnConvolutionTaps);
  expect("ssm.group_count", geometry.gdnKeyHeads);
  expect("ssm.time_step_rank", geometry.gdnValueHeads);
  expect("ssm.state_size", geometry.gdnHeadDimension);
  expect("ssm.inner_size", uint64_t{geometry.gdnValueHeads} * geometry.gdnHeadDimension);
  if (geometry.sparseMoe()) {
    expect("expert_count", geometry.experts);
    expect("expert_used_count", geometry.expertsPerToken);
    expect("expert_feed_forward_length", geometry.expertIntermediateSize);
    expect("expert_shared_feed_forward_length", geometry.expertIntermediateSize);
  } else {
    expect("feed_forward_length", geometry.intermediateSize);
  }
  if (!mismatched.empty()) throw GgufError("GGUF metadata does not match the target: " + mismatched);
}

// The maxwell-moe GGUF's metadata: the geometry the Maxwell target
// compiles, the MTP block it ships (nextn_predict_layers adds a layer the
// images do not plan), its indexer and hyper-connection parameters and its
// sigmoid MoE with per-expert bias and an ungated shared expert.
void requireMaxwellMetadata(const GgufFile &file, const TargetGeometry &geometry,
                            const std::string &arch) {
  std::string mismatched;
  const auto expect = [&](const char *key, uint64_t value) {
    const std::optional<uint64_t> found = file.unsignedValue(arch + "." + key);
    if (found != value)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " " +
                    (found ? std::to_string(*found) : "missing") + " (expected " + std::to_string(value) + ")";
  };
  const auto expectFloat = [&](const char *key, double value) {
    const std::optional<double> found = file.floatValue(arch + "." + key);
    if (found && std::abs(*found - value) <= value * 1e-6) return;
    std::ostringstream text;
    text << (mismatched.empty() ? "" : ", ") << key << ' ';
    if (found) text << *found;
    else text << "missing";
    text << " (expected " << value << ')';
    mismatched += text.str();
  };
  expect("block_count", geometry.layers + file.unsignedValue(arch + ".nextn_predict_layers").value_or(0));
  expect("embedding_length", geometry.hiddenSize);
  expect("feed_forward_length", geometry.intermediateSize);
  expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
  expect("attention.head_count_kv", geometry.attentionKvHeads);
  expect("attention.key_length", geometry.attentionHeadDimension);
  expect("attention.value_length", geometry.attentionHeadDimension);
  expect("attention.indexer.head_count", geometry.indexerHeads);
  expect("attention.indexer.key_length", geometry.indexerHeadDimension);
  expect("attention.indexer.block_size", geometry.indexerBlockTokens);
  expect("attention.indexer.prefix_blocks", geometry.indexerPrefixBlocks);
  expect("attention.indexer.local_blocks", geometry.indexerLocalBlocks);
  expect("attention.indexer.top_k", geometry.indexerRemoteBlocks);
  expect("hyper_connection.count", geometry.mhcStreams);
  expect("hyper_connection.sinkhorn_iterations", geometry.mhcSinkhornIterations);
  expectFloat("hyper_connection.epsilon", geometry.rmsEpsilon);
  expect("expert_count", geometry.experts);
  expect("expert_used_count", geometry.expertsPerToken);
  expect("expert_feed_forward_length", geometry.expertIntermediateSize);
  expect("expert_shared_count", 1);
  expect("expert_shared_feed_forward_length", geometry.sharedIntermediateSize);
  expect("expert_gating_func", 2); // sigmoid
  expect("expert_weights_norm", 1);
  expect("leading_dense_block_count", geometry.leadingDenseLayers);
  expectFloat("rope.freq_base", geometry.rotaryTheta);
  expectFloat("attention.layer_norm_rms_epsilon", geometry.rmsEpsilon);
  expect("vocab_size", geometry.vocabularySize);
  if (const auto scaling = file.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("rope.scaling.type ") + *scaling + " (expected none)";
  if (!mismatched.empty()) throw GgufError("GGUF metadata does not match the target: " + mismatched);
}

// The nemotron_h_moe GGUF's metadata: the geometry the Nemotron target
// compiles, the per-layer arrays the two block masks mirror, the Mamba-2
// and MoE dimensions and the rope/norm settings.
void requireNemotronMetadata(const GgufFile &file,
                             const TargetGeometry &geometry,
                             const std::string &arch) {
  std::string mismatched;
  const auto expect = [&](const char *key, uint64_t value) {
    const std::optional<uint64_t> found = file.unsignedValue(arch + "." + key);
    if (found != value)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " " +
                    (found ? std::to_string(*found) : "missing") + " (expected " + std::to_string(value) + ")";
  };
  const auto expectFloat = [&](const char *key, double value) {
    const std::optional<double> found = file.floatValue(arch + "." + key);
    if (found && std::abs(*found - value) <= value * 1e-6) return;
    std::ostringstream text;
    text << (mismatched.empty() ? "" : ", ") << key << ' ';
    if (found) text << *found;
    else text << "missing";
    text << " (expected " << value << ')';
    mismatched += text.str();
  };
  expect("block_count", geometry.layers);
  expect("embedding_length", geometry.hiddenSize);
  expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
  expect("attention.key_length", geometry.attentionHeadDimension);
  expect("attention.value_length", geometry.attentionHeadDimension);
  // The nemotron attention blocks are NoPE — the released GGUF's
  // rope.dimension_count 84 and freq_base are converter artifacts the
  // kernels never read, so they are not pinned here.
  expectFloat("attention.layer_norm_rms_epsilon", geometry.rmsEpsilon);
  expect("ssm.conv_kernel", 4);
  expect("ssm.state_size", geometry.mambaStateSize);
  expect("ssm.group_count", geometry.mambaGroups);
  expect("ssm.inner_size", geometry.mambaInnerSize);
  expect("ssm.time_step_rank", geometry.mambaTimeStepRank);
  expect("expert_count", geometry.experts);
  // Bolt states expert_used_count and expert_feed_forward_length as
  // per-layer arrays (its expert widths vary block to block); Lightning
  // states both flat. Either way the values they pin are the same: the
  // used count on every MoE block, and the expert width — Lightning's one
  // width exactly, Bolt's varying widths bounded by their maximum.
  if (file.unsignedValue(arch + ".expert_used_count")) {
    expect("expert_used_count", geometry.expertsPerToken);
  } else if (const std::optional<std::span<const double>> used =
                 file.numericArray(arch + ".expert_used_count")) {
    for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
      if (layer >= used->size()) break;
      const uint64_t expected =
          geometry.isMoeLayer(layer) ? geometry.expertsPerToken : 0;
      if (uint64_t((*used)[layer]) != expected)
        mismatched += (mismatched.empty() ? "" : ", ") +
                      std::string("expert_used_count[") + std::to_string(layer) + "]";
    }
  } else {
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("expert_used_count missing");
  }
  // A per-layer expert width entries check: exact for Lightning's constant
  // width, the varying-widths bound for Bolt's LatentMoE.
  const auto expectWidth = [&](const std::string &key, uint64_t width, uint32_t layer) {
    const bool moe = geometry.isMoeLayer(layer);
    const bool wrong = moe ? (geometry.moeLatentSize
                                  ? !width || width > geometry.expertIntermediateSize
                                  : width != geometry.expertIntermediateSize)
                           : width != 0;
    if (wrong)
      mismatched += (mismatched.empty() ? "" : ", ") + key + "[" + std::to_string(layer) + "]";
  };
  if (file.unsignedValue(arch + ".expert_feed_forward_length")) {
    expect("expert_feed_forward_length", geometry.expertIntermediateSize);
  } else if (const std::optional<std::span<const double>> widths =
                 file.numericArray(arch + ".expert_feed_forward_length")) {
    for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
      if (layer >= widths->size()) break;
      expectWidth("expert_feed_forward_length", uint64_t((*widths)[layer]), layer);
    }
  } else {
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("expert_feed_forward_length missing");
  }
  expect("expert_shared_feed_forward_length", geometry.sharedIntermediateSize);
  expect("expert_shared_count", 1);
  expect("expert_weights_norm", 1);
  expectFloat("expert_weights_scale", geometry.expertWeightsScale);
  // Bolt's LatentMoE declares the latent width its routed experts read and
  // write; Lightning's experts span the hidden size and state nothing.
  if (geometry.moeLatentSize) {
    expect("moe_latent_size", geometry.moeLatentSize);
  } else if (const std::optional<uint64_t> latent = file.unsignedValue(arch + ".moe_latent_size");
             latent && *latent) {
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("moe_latent_size ") +
                  std::to_string(*latent) + " (expected absent)";
  }
  // The per-layer arrays name the block schedule: head_count_kv 2 on the
  // attention blocks, feed_forward_length the experts' width on the MoE
  // blocks and 0 elsewhere.
  if (const std::optional<std::span<const double>> kvs =
          file.numericArray(arch + ".attention.head_count_kv")) {
    for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
      if (layer >= kvs->size()) break;
      const uint64_t expected =
          geometry.isFullAttentionLayer(layer) ? geometry.attentionKvHeads : 0;
      if (uint64_t((*kvs)[layer]) != expected)
        mismatched += (mismatched.empty() ? "" : ", ") +
                      std::string("attention.head_count_kv[") + std::to_string(layer) + "]";
    }
  }
  if (const std::optional<std::span<const double>> ffl =
          file.numericArray(arch + ".feed_forward_length")) {
    for (uint32_t layer = 0; layer < geometry.layers; ++layer) {
      if (layer >= ffl->size()) break;
      expectWidth("feed_forward_length", uint64_t((*ffl)[layer]), layer);
    }
  }
  if (const auto scaling = file.stringValue(arch + ".rope.scaling.type"); scaling && *scaling != "none")
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("rope.scaling.type ") + *scaling + " (expected none)";
  if (!mismatched.empty()) throw GgufError("GGUF metadata does not match the target: " + mismatched);
}

// One nemotron_h_moe block's image, in loadNemotronWeights' read order:
// the input norm, then the one sub-layer's sections — the Mamba-2
// mixer's ssm_*, the attention block's attn_* or the MoE block's ffn_*.
Image nemotronLayerImage(const GgufFile &file, const TargetGeometry &g,
                         std::vector<std::string> &problems,
                         uint32_t index) {
  const std::string p = prefix(index);
  const uint32_t kind = g.isFullAttentionLayer(index) ? 1u
                        : g.isMoeLayer(index)         ? 2u
                                                      : 0u;
  Builder b(file, g, problems, "layer-" + std::to_string(index) + ".bin",
            index, kind);
  const uint64_t hidden = g.hiddenSize;
  b.floatNorm(p + "attn_norm.weight", hidden);
  if (kind == 1) {
    const uint64_t kvRows =
        uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
    b.quantized(p + "attn_q.weight", g.attentionWidth, hidden);
    b.quantized(p + "attn_k.weight", kvRows, hidden);
    b.quantized(p + "attn_v.weight", kvRows, hidden);
    b.quantized(p + "attn_output.weight", hidden, g.attentionWidth);
  } else if (kind == 2) {
    const uint64_t shared = g.sharedIntermediateSize;
    if (!g.moeLatentSize) {
      const uint64_t routed = g.experts, width = g.expertIntermediateSize;
      b.floatTensor(p + "ffn_gate_inp.weight", routed, hidden);
      b.floatTensor(p + "exp_probs_b.bias", 1, routed);
      b.quantized(p + "ffn_up_exps.weight", routed * width, hidden);
      b.quantized(p + "ffn_down_exps.weight", routed * hidden, width);
      b.quantized(p + "ffn_up_shexp.weight", shared, hidden);
      b.quantized(p + "ffn_down_shexp.weight", hidden, shared);
    } else {
      // Bolt's LatentMoE: the experts read and write the latent width, and
      // the block's expert count and width live in the tensor shapes alone
      // — the GGUF's metadata states only their maximums. The shapes must
      // agree: up [E * width, latent], down [E * latent, width] and the
      // router [E, hidden].
      const uint64_t latent = g.moeLatentSize;
      const GgufTensor *router = file.find(p + "ffn_gate_inp.weight");
      const GgufTensor *up = file.find(p + "ffn_up_exps.weight");
      const GgufTensor *down = file.find(p + "ffn_down_exps.weight");
      uint64_t experts = g.experts, width = g.expertIntermediateSize;
      if (router && up && down) {
        experts = router->rows();
        if (!experts || up->columns() != latent || down->rows() % latent ||
            down->rows() / latent != experts || up->rows() % experts ||
            up->rows() / experts != down->columns())
          throw GgufError("inconsistent LatentMoE expert shapes in " + p);
        width = down->columns();
      }
      b.floatTensor(p + "ffn_gate_inp.weight", experts, hidden);
      b.floatTensor(p + "exp_probs_b.bias", 1, experts);
      if (g.streamExperts) {
        b.streamedQuantized(p + "ffn_up_exps.weight", experts * width, latent);
        b.streamedQuantized(p + "ffn_down_exps.weight", experts * latent, width);
      } else {
        b.quantized(p + "ffn_up_exps.weight", experts * width, latent);
        b.quantized(p + "ffn_down_exps.weight", experts * latent, width);
      }
      b.quantized(p + "ffn_up_shexp.weight", shared, hidden);
      b.quantized(p + "ffn_down_shexp.weight", hidden, shared);
      // The latent projections append to the MoE sections: the reader's
      // positional reads of the sections above are unchanged.
      b.quantized(p + "ffn_latent_down.weight", latent, hidden);
      b.quantized(p + "ffn_latent_up.weight", hidden, latent);
    }
  } else {
    // The Mamba-2 mixer: the in_proj (its stored rows pad to the image's
    // storage tile), the taps-major conv kernel and bias, the raw ssm_a
    // (the kernels apply -exp), the D skip and dt bias as the bf16
    // values the kernels read, the grouped gated norm and the out
    // projection.
    b.quantized(p + "ssm_in.weight", g.mambaInputRows, hidden);
    b.convTaps(p + "ssm_conv1d.weight");
    b.convBias(p + "ssm_conv1d.bias");
    b.floatNorm(p + "ssm_a", g.mambaHeads);
    // D the kernels read as fp32; dt bias the bf16 rows they read.
    b.floatNorm(p + "ssm_d", g.mambaHeads);
    b.mambaHeadVector(p + "ssm_dt.bias", Conversion::RoundToBfloat16);
    b.floatNorm(p + "ssm_norm.weight", g.mambaInnerSize);
    b.quantized(p + "ssm_out.weight", hidden, g.mambaInnerSize);
  }
  return b.finish();
}

// One maxwell-moe layer's image, in loadMaxwellMoeWeights' read order
// (runtime/model/MaxwellMoe.cpp): the input norm, the attention mixer's
// QKV, per-head norms and output, the MBSA indexer's float projections
// and norms, the post-attention norm, the attention mHC, the dense or
// MoE FFN and the FFN mHC.
Image maxwellLayerImage(const GgufFile &file, const TargetGeometry &g,
                        std::vector<std::string> &problems, uint32_t index) {
  const std::string p = prefix(index);
  Builder b(file, g, problems, "layer-" + std::to_string(index) + ".bin", index, 1u);
  const uint64_t hidden = g.hiddenSize;
  const uint64_t streams = g.mhcStreams, mix = g.mhcMixWidth;
  b.floatNorm(p + "attn_norm.weight", hidden);
  const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
  b.quantized(p + "attn_q.weight", g.attentionWidth, hidden);
  b.quantized(p + "attn_k.weight", kvRows, hidden);
  b.quantized(p + "attn_v.weight", kvRows, hidden);
  b.floatNorm(p + "attn_q_norm.weight", g.attentionHeadDimension);
  b.floatNorm(p + "attn_k_norm.weight", g.attentionHeadDimension);
  b.quantized(p + "attn_output.weight", hidden, g.attentionWidth);
  b.floatSegment(p + "indexer.q_proj.weight",
                 uint64_t{g.indexerHeads} * g.indexerHeadDimension, hidden);
  b.floatSegment(p + "indexer.k_proj.weight", g.indexerHeadDimension, hidden);
  b.floatNorm(p + "indexer.q_norm.weight", g.indexerHeadDimension);
  b.floatNorm(p + "indexer.k_norm.weight", g.indexerHeadDimension);
  b.floatNorm(p + "ffn_norm.weight", hidden);
  b.floatSegment(p + "hc_attn_fn.weight", mix, streams * hidden);
  b.floatNorm(p + "hc_attn_scale.weight", 3);
  b.floatNorm(p + "hc_attn_base.weight", mix);
  if (index >= g.leadingDenseLayers) {
    const uint64_t routed = g.experts, width = g.expertIntermediateSize;
    b.floatTensor(p + "ffn_gate_inp.weight", routed, hidden);
    b.floatTensor(p + "exp_probs_b.bias", 1, routed);
    b.quantized(p + "ffn_gate_exps.weight", routed * width, hidden);
    b.quantized(p + "ffn_up_exps.weight", routed * width, hidden);
    b.quantized(p + "ffn_down_exps.weight", routed * hidden, width);
    const uint64_t shared = g.sharedIntermediateSize;
    b.quantized(p + "ffn_gate_shexp.weight", shared, hidden);
    b.quantized(p + "ffn_up_shexp.weight", shared, hidden);
    b.quantized(p + "ffn_down_shexp.weight", hidden, shared);
  } else {
    b.quantized(p + "ffn_gate.weight", g.intermediateSize, hidden);
    b.quantized(p + "ffn_up.weight", g.intermediateSize, hidden);
    b.quantized(p + "ffn_down.weight", hidden, g.intermediateSize);
  }
  b.floatSegment(p + "hc_ffn_fn.weight", mix, streams * hidden);
  b.floatNorm(p + "hc_ffn_scale.weight", 3);
  b.floatNorm(p + "hc_ffn_base.weight", mix);
  return b.finish();
}

// The maxwell-moe MTP block's image, in loadMaxwellMtpWeights' read order:
// the nextn input norms and fused eh projection, the dense layer's
// attention and its mHC modules, the sigmoid MoE with its shared expert,
// the nextn HC head and the layer output norm. The MTP block shares the
// target's token table and vocabulary head.
Image maxwellMtpImage(const GgufFile &file, const TargetGeometry &g,
                      std::vector<std::string> &problems) {
  const std::string p = prefix(g.layers);
  Builder b(file, g, problems, "mtp.bin", g.layers, 1u);
  const uint64_t hidden = g.hiddenSize;
  const uint64_t streams = g.mhcStreams, mix = g.mhcMixWidth;
  const std::string nextn = p + "nextn.";
  b.floatNorm(nextn + "enorm.weight", hidden);
  b.floatNorm(nextn + "hnorm.weight", hidden);
  b.quantized(nextn + "eh_proj.weight", hidden, 2 * hidden);
  b.floatNorm(p + "attn_norm.weight", hidden);
  const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
  b.quantized(p + "attn_q.weight", g.attentionWidth, hidden);
  b.quantized(p + "attn_k.weight", kvRows, hidden);
  b.quantized(p + "attn_v.weight", kvRows, hidden);
  b.floatNorm(p + "attn_q_norm.weight", g.attentionHeadDimension);
  b.floatNorm(p + "attn_k_norm.weight", g.attentionHeadDimension);
  b.quantized(p + "attn_output.weight", hidden, g.attentionWidth);
  b.floatNorm(p + "ffn_norm.weight", hidden);
  b.floatSegment(p + "hc_attn_fn.weight", mix, streams * hidden);
  b.floatNorm(p + "hc_attn_scale.weight", 3);
  b.floatNorm(p + "hc_attn_base.weight", mix);
  const uint64_t routed = g.experts, width = g.expertIntermediateSize;
  b.floatSegment(p + "ffn_gate_inp.weight", routed, hidden);
  b.floatSegment(p + "exp_probs_b.bias", 1, routed);
  b.quantized(p + "ffn_gate_exps.weight", routed * width, hidden);
  b.quantized(p + "ffn_up_exps.weight", routed * width, hidden);
  b.quantized(p + "ffn_down_exps.weight", routed * hidden, width);
  const uint64_t shared = g.sharedIntermediateSize;
  b.quantized(p + "ffn_gate_shexp.weight", shared, hidden);
  b.quantized(p + "ffn_up_shexp.weight", shared, hidden);
  b.quantized(p + "ffn_down_shexp.weight", hidden, shared);
  b.floatSegment(p + "hc_ffn_fn.weight", mix, streams * hidden);
  b.floatNorm(p + "hc_ffn_scale.weight", 3);
  b.floatNorm(p + "hc_ffn_base.weight", mix);
  b.floatSegment(nextn + "hc_head_fn.weight", streams, streams * hidden);
  b.floatNorm(nextn + "hc_head_base.weight", streams);
  b.floatNorm(nextn + "hc_head_scale.weight", 1);
  b.floatNorm(p + "layer_output_norm.weight", hidden);
  return b.finish();
}

Image layerImage(const GgufFile &file, const TargetGeometry &g, std::vector<std::string> &problems,
                 uint32_t index) {
  if (g.architecture() == "maxwell-moe")
    return maxwellLayerImage(file, g, problems, index);
  if (g.architecture() == "nemotron_h_moe")
    return nemotronLayerImage(file, g, problems, index);
  const std::string p = prefix(index);
  const bool full = g.isFullAttentionLayer(index);
  const std::string arch = g.architecture();
  Builder b(file, g, problems, "layer-" + std::to_string(index) + ".bin", index, full ? 1u : 0u);
  b.floatNorm(p + "attn_norm.weight", g.hiddenSize);
  if (full) {
    // A "llama" GGUF stores each rotated head's q and k rows interleaved in
    // rope pairs; the image deinterleaves them into richengine's head-major
    // order (gguf::RowOrder::rotaryInterleaved).
    const RowOrder rope = arch == "llama" || arch == "granite"
        ? RowOrder{0, g.attentionHeadDimension, 0, 0, true}
        : RowOrder{};
    b.quantized(p + "attn_q.weight",
                (g.attentionQueryGate ? 2ull : 1ull) * g.attentionHeadDimension *
                    (g.attentionWidth / g.attentionHeadDimension),
                g.hiddenSize, rope);
    const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
    b.quantized(p + "attn_k.weight", kvRows, g.hiddenSize, rope);
    b.quantized(p + "attn_v.weight", kvRows, g.hiddenSize);
    if (g.attentionQkNorm) {
      b.floatNorm(p + "attn_q_norm.weight", g.attentionHeadDimension);
      b.floatNorm(p + "attn_k_norm.weight", g.attentionHeadDimension);
    }
    b.quantized(p + "attn_output.weight", g.hiddenSize, g.attentionWidth);
    // LFM3's per-head gate is a few stored rows inside one quantized tile.
    if (g.attentionGateRows)
      b.quantized(p + "attn_gate.weight", g.attentionGateRows, g.hiddenSize);
  } else if (arch == "lfm2" || arch == "lfm2moe" || arch == "lfm3") {
    // The double-gated short convolution: in_proj's [B|C|x] rows, the
    // channel-major kernel and out_proj.
    b.quantized(p + "shortconv.in_proj.weight", 3ull * g.convolutionDimension, g.hiddenSize);
    b.convTaps(p + "shortconv.conv.weight");
    b.quantized(p + "shortconv.out_proj.weight", g.hiddenSize, g.convolutionDimension);
  } else {
    const uint32_t valueRows = g.gdnValueHeads * g.gdnHeadDimension;
    const uint32_t keyRows = g.convolutionDimension - valueRows; // q and k
    b.quantized(p + "attn_qkv.weight", g.convolutionDimension, g.hiddenSize, b.grouped(keyRows, g.gdnHeadDimension));
    b.quantized(p + "attn_gate.weight", valueRows, g.hiddenSize, b.grouped(0, g.gdnHeadDimension));
    b.alphaBeta(p + "ssm_beta.weight", p + "ssm_alpha.weight");
    b.convolution(p + "ssm_conv1d.weight", keyRows);
    b.headVector(p + "ssm_a", Conversion::None);
    b.headVector(p + "ssm_dt.bias", Conversion::NarrowToBfloat16);
    b.floatNorm(p + "ssm_norm.weight", g.gdnHeadDimension);
    b.quantized(p + "ssm_out.weight", g.hiddenSize, valueRows);
  }
  b.floatNorm(p + (arch == "qwen35" || arch == "qwen35moe"
                       ? "post_attention_norm.weight"
                       : "ffn_norm.weight"),
              g.hiddenSize);
  if (g.sparseMoe() && index >= g.leadingDenseLayers) {
    const uint64_t routed = g.experts, width = g.expertIntermediateSize;
    b.floatTensor(p + "ffn_gate_inp.weight", routed, g.hiddenSize);
    if (!g.sharedExpert)
      // The sigmoid gate's per-expert selection bias (exp_probs_b).
      b.floatTensor(p + "exp_probs_b.bias", 1, routed);
    b.quantized(p + "ffn_gate_exps.weight", routed * width, g.hiddenSize);
    b.quantized(p + "ffn_up_exps.weight", routed * width, g.hiddenSize);
    b.quantized(p + "ffn_down_exps.weight", routed * g.hiddenSize, width);
    if (g.sharedExpert) {
      b.quantized(p + "ffn_gate_shexp.weight", width, g.hiddenSize);
      b.quantized(p + "ffn_up_shexp.weight", width, g.hiddenSize);
      b.quantized(p + "ffn_down_shexp.weight", g.hiddenSize, width);
      b.floatTensor(p + "ffn_gate_inp_shexp.weight", 1, g.hiddenSize);
    }
  } else {
    b.quantized(p + "ffn_gate.weight", g.intermediateSize, g.hiddenSize);
    b.quantized(p + "ffn_up.weight", g.intermediateSize, g.hiddenSize);
    b.quantized(p + "ffn_down.weight", g.hiddenSize, g.intermediateSize);
  }
  // LFM3's sandwich norms: post-mixer, then post-FFN, after the FFN
  // section as the layer image's section order states them.
  if (g.sandwichNorm) {
    b.floatNorm(p + "post_attention_norm.weight", g.hiddenSize);
    b.floatNorm(p + "post_ffw_norm.weight", g.hiddenSize);
  }
  return b.finish();
}

// qwen4exp's metadata beyond the hybrid geometry: hyper-connections, the
// QSA indexer, PLE and the per-layer compress ratios. The target layout is
// the supported checkpoint shape; anything else is rejected before images
// are planned.
void requireQwen4Metadata(const GgufFile &file, const TargetGeometry &geometry,
                          const std::string &arch) {
  std::string mismatched;
  const auto expect = [&](const char *key, uint64_t value) {
    const std::optional<uint64_t> found = file.unsignedValue(arch + "." + key);
    if (found != value)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " " +
                    (found ? std::to_string(*found) : "missing") + " (expected " +
                    std::to_string(value) + ")";
  };
  const auto expectFloat = [&](const char *key, double value) {
    const std::optional<double> found = file.floatValue(arch + "." + key);
    if (found && std::abs(*found - value) <= value * 1e-6) return;
    mismatched += (mismatched.empty() ? "" : ", ") + std::string(key) + " mismatch";
  };
  // GGUF block_count includes any appended Nextn/MTP blocks; the target
  // layout counts only the text model's layers.
  expect("block_count",
         geometry.layers +
             file.unsignedValue(arch + ".nextn_predict_layers").value_or(0));
  expect("embedding_length", geometry.hiddenSize);
  expect("attention.head_count", geometry.attentionWidth / geometry.attentionHeadDimension);
  expect("attention.head_count_kv", geometry.attentionKvHeads);
  expect("attention.key_length", geometry.attentionHeadDimension);
  expect("attention.value_length", geometry.attentionHeadDimension);
  expect("full_attention_interval", geometry.fullAttentionPeriod);
  expect("ssm.conv_kernel", kGdnConvolutionTaps);
  expect("ssm.group_count", geometry.gdnKeyHeads);
  expect("ssm.time_step_rank", geometry.gdnValueHeads);
  expect("ssm.state_size", geometry.gdnHeadDimension);
  expect("ssm.inner_size", uint64_t{geometry.gdnValueHeads} * geometry.gdnHeadDimension);
  expect("expert_count", geometry.experts);
  expect("expert_used_count", geometry.expertsPerToken);
  expect("expert_feed_forward_length", geometry.expertIntermediateSize);
  expect("expert_shared_feed_forward_length", geometry.expertIntermediateSize);
  expect("hyper_connection.count", geometry.hyperConnections);
  expect("hyper_connection.low_rank", geometry.hyperRank);
  expect("attention.indexer.head_count", geometry.indexerHeads);
  expect("attention.indexer.key_length", geometry.indexerHeadDimension);
  expect("attention.indexer.top_k", uint64_t{geometry.indexerTopBlocks} * geometry.indexerBlockTokens);
  expect("ple.ngram_size", geometry.pleNgram);
  expect("ple.heads_per_ngram", geometry.pleHeadsPerNgram);
  expect("ple.conv_kernel", geometry.pleConvolutionTaps);
  expect("embedding_length_per_layer_input", geometry.pleHeadDimension);
  expectFloat("rope.freq_base", geometry.rotaryTheta);
  expectFloat("attention.layer_norm_rms_epsilon", geometry.rmsEpsilon);
  if (const auto ratios = file.numericArray(arch + ".attention.compress_ratios")) {
    bool matches = ratios->size() >= geometry.layers;
    for (uint32_t layer = 0; matches && layer < geometry.layers; ++layer)
      matches = (*ratios)[layer] == (geometry.isFullAttentionLayer(layer) ? geometry.indexerBlockTokens : 0);
    if (!matches) mismatched += (mismatched.empty() ? "" : ", ") + std::string("attention.compress_ratios");
  } else {
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("attention.compress_ratios missing");
  }
  if (const auto layers = file.numericArray(arch + ".ple.layers")) {
    if (layers->size() != 1 || (*layers)[0] != geometry.pleLayer)
      mismatched += (mismatched.empty() ? "" : ", ") + std::string("ple.layers");
  } else {
    mismatched += (mismatched.empty() ? "" : ", ") + std::string("ple.layers missing");
  }
  if (!mismatched.empty()) throw GgufError("GGUF metadata does not match the target: " + mismatched);
}

// One hyper-connection mix in the order Qwen4Exp.cpp reads it: norm, down,
// up, then (for the layer mixes) the injection rows. The projections run only
// through the float-projection kernels, so their GGUF BF16 rows stay BF16.
void qwen4HyperImage(Builder &b, const GgufFile &file, const TargetGeometry &g,
                     const std::string &stem, bool inject) {
  const uint64_t streams = g.streamWidth();
  b.floatNorm(stem + "_norm.weight", streams);
  const std::string fusedName = stem + "_down_inject.weight";
  if (const GgufTensor *fused = file.find(fusedName)) {
    // The official schema concatenates the low-rank down projection and the
    // injection rows in one BF16 tensor. The packed image keeps them as the
    // separate sections the positional loader reads.
    const uint64_t injectRows = inject ? g.hyperConnections : 0;
    if (fused->rows() != uint64_t{g.hyperRank} + injectRows)
      throw GgufError("unexpected shape for " + fusedName);
    if (quantizedType(fused->type)) {
      b.quantizedRange(fusedName, 0, g.hyperRank, streams);
      b.quantized(stem + "_up.weight", streams, g.hyperRank);
      if (inject) {
        if (fused->type != ggml::kQ8_0 && fused->type != ggml::kQ4_K)
          throw GgufError("quantized hyper injection rows must be Q8_0 or Q4_K: " + fusedName);
        b.float32DequantizedQ8Range(fusedName, g.hyperRank, g.hyperConnections, streams);
      }
    } else {
      b.floatSegmentRange(fusedName, 0, g.hyperRank, streams, FloatTensorLayout::NativeBF16);
      b.floatSegment(stem + "_up.weight", streams, g.hyperRank, FloatTensorLayout::NativeBF16);
      if (inject)
        b.float32RowRange(fusedName, g.hyperRank, g.hyperConnections, streams);
    }
    return;
  }
  const std::string downName = stem + "_down.weight";
  if (const GgufTensor *down = file.find(downName); down && quantizedType(down->type)) {
    b.quantized(downName, g.hyperRank, streams);
    b.quantized(stem + "_up.weight", streams, g.hyperRank);
    if (inject) {
      const std::string injectName = stem + "_inject.weight";
      if (const GgufTensor *rows = file.find(injectName);
          rows && (rows->type == ggml::kQ8_0 || rows->type == ggml::kQ4_K))
        b.float32DequantizedQ8Range(injectName, 0, g.hyperConnections, streams);
      else
        b.float32Rows(injectName, uint64_t{g.hyperConnections} * streams);
    }
    return;
  }
  b.floatSegment(downName, g.hyperRank, streams, FloatTensorLayout::NativeBF16);
  b.floatSegment(stem + "_up.weight", streams, g.hyperRank, FloatTensorLayout::NativeBF16);
  if (inject) b.float32Rows(stem + "_inject.weight", uint64_t{g.hyperConnections} * streams);
}

// The QSA indexer after a full-attention mixer. Its query/key projections run
// through addGgufFloat, which handles BF16 rows exactly.
void qwen4IndexerImage(Builder &b, const TargetGeometry &g, const std::string &p) {
  b.floatSegment(p + "indexer.q_proj.weight", uint64_t{g.indexerHeads} * g.indexerHeadDimension,
                 g.hiddenSize, FloatTensorLayout::NativeBF16);
  b.floatSegment(p + "indexer.k_proj.weight", g.indexerHeadDimension, g.hiddenSize,
                 FloatTensorLayout::NativeBF16);
  b.floatNorm(p + "indexer.q_norm.weight", g.indexerHeadDimension);
  b.floatNorm(p + "indexer.k_norm.weight", g.indexerHeadDimension);
}

// qwen4exp's mixer sections. GDN layers carry the fused qkv/gate tensors;
// full-attention layers carry q/k/v and the gated query rows.
void qwen4MixerImage(Builder &b, const GgufFile &file, const TargetGeometry &g,
                     const std::string &p, bool fullAttention) {
  const uint64_t hidden = g.hiddenSize;
  // readMixer's exact consumption order: the fused input projection's
  // tensors consecutively (a norm between q and k would read as a segment
  // descriptor), then the per-head norms, then the output projection. The
  // GDN order is qkv/gate/alpha-beta, convolution, decay, time bias, mixer
  // norm, output.
  if (fullAttention) {
    const uint64_t kvRows = uint64_t{g.attentionKvHeads} * g.attentionHeadDimension;
    const uint64_t queryRows = uint64_t{g.attentionWidth} * (g.attentionQueryGate ? 2 : 1);
    b.quantized(p + "attn_q.weight", queryRows, hidden);
    b.quantized(p + "attn_k.weight", kvRows, hidden);
    b.quantized(p + "attn_v.weight", kvRows, hidden);
    b.floatNorm(p + "attn_q_norm.weight", g.attentionHeadDimension);
    b.floatNorm(p + "attn_k_norm.weight", g.attentionHeadDimension);
    b.quantized(p + "attn_output.weight", hidden, g.attentionWidth);
    return;
  }
  // q and k occupy the first convolutionDimension - valueRows rows; the
  // value rows behind them are llama.cpp's tiled value-head order, which the
  // recurrent state and depthwise convolution read grouped by key head.
  const uint64_t valueRows = uint64_t{g.gdnValueHeads} * g.gdnHeadDimension;
  const uint64_t keyRows = g.convolutionDimension - valueRows;
  const RowOrder valueOrder = b.grouped(keyRows, g.gdnHeadDimension);
  const std::string fusedQkvName = p + "attn_qkv_gate.weight";
  if (const GgufTensor *fusedQkv = file.find(fusedQkvName)) {
    // Official llama.cpp converts concatenate [qkv | gate]. Split the rows
    // into the same consecutive qkv and gate planes the RCO schema stores
    // as two tensors.
    if (fusedQkv->rows() != g.convolutionDimension + valueRows)
      throw GgufError("unexpected shape for " + fusedQkvName);
    b.quantizedRange(fusedQkvName, 0, g.convolutionDimension, hidden, valueOrder);
    b.quantizedRange(fusedQkvName, g.convolutionDimension, valueRows, hidden,
                     b.grouped(0, g.gdnHeadDimension));
  } else {
    b.quantized(p + "attn_qkv.weight", g.convolutionDimension, hidden, valueOrder);
    b.quantized(p + "attn_gate.weight", valueRows, hidden, b.grouped(0, g.gdnHeadDimension));
  }
  if (file.find(p + "ssm_beta_alpha.weight"))
    b.alphaBetaFused(p + "ssm_beta_alpha.weight", FloatTensorLayout::NativeBF16);
  else
    b.alphaBeta(p + "ssm_beta.weight", p + "ssm_alpha.weight", FloatTensorLayout::NativeBF16);
  b.convolution(p + "ssm_conv1d.weight", keyRows);
  b.headVector(p + "ssm_a", Conversion::None);
  b.headVector(p + "ssm_dt.bias", Conversion::NarrowToBfloat16);
  b.floatNorm(p + "ssm_norm.weight", g.gdnHeadDimension);
  b.quantized(p + "ssm_out.weight", hidden, valueRows);
}

// qwen4exp's MoE block in Qwen4Exp.cpp's section order. The routed experts
// pad their logical 640-wide intermediate to the kernel/slab width (768 on
// the supported target): gate/up pad rows expert by expert, down pads input
// columns. The shared expert stays dense because it has no per-expert slab
// stride.
void qwen4MoeImage(Builder &b, const TargetGeometry &g, const std::string &p) {
  const uint64_t experts = g.experts, width = g.expertIntermediateSize;
  const uint64_t padded = g.packedExpertWidth ? g.packedExpertWidth : width;
  const uint64_t hidden = g.hiddenSize;
  // The router runs through addGgufFloat; its BF16 rows stay BF16.
  b.floatSegment(p + "ffn_gate_inp.weight", experts, hidden, FloatTensorLayout::NativeBF16);
  if (g.streamExperts) {
    b.streamedPaddedExpertGateUp(p + "ffn_gate_exps.weight", experts, width, padded, hidden);
    b.streamedPaddedExpertGateUp(p + "ffn_up_exps.weight", experts, width, padded, hidden);
    b.streamedPaddedExpertDown(p + "ffn_down_exps.weight", experts, hidden, width, padded);
  } else {
    b.paddedExpertGateUp(p + "ffn_gate_exps.weight", experts, width, padded, hidden);
    b.paddedExpertGateUp(p + "ffn_up_exps.weight", experts, width, padded, hidden);
    b.paddedExpertDown(p + "ffn_down_exps.weight", experts, hidden, width, padded);
  }
  // The execution shape uses the padded expert width for the shared expert
  // too: gate/up pad their tail rows, down their input columns. The padding
  // is zero through the SwiGLU and keeps every kernel tile self-contained.
  b.quantized(p + "ffn_gate_shexp.weight", padded, hidden);
  b.quantized(p + "ffn_up_shexp.weight", padded, hidden);
  b.paddedExpertDown(p + "ffn_down_shexp.weight", 1, hidden, width, padded);
  // moe_route_select_f32 reads this vector through device const float *, not
  // through a float-projection kernel, so it must stay widened F32.
  b.floatSegment(p + "ffn_gate_inp_shexp.weight", 1, hidden, FloatTensorLayout::WidenedF32);
}

// The PLE projections/norms/convolution after the PLE layer's FFN. Both
// projections run through ops::Linear's float kernels, so BF16 stays native.
void qwen4PleImage(Builder &b, const TargetGeometry &g, const std::string &p) {
  const uint64_t streams = g.streamWidth();
  const uint64_t pleWidth = g.pleWidth();
  b.floatSegment(p + "ple_key.weight", streams, pleWidth, FloatTensorLayout::NativeBF16);
  b.floatSegment(p + "ple_value.weight", g.hiddenSize, pleWidth, FloatTensorLayout::NativeBF16);
  b.floatNorm(p + "ple_norm_key.weight", streams);
  b.floatNorm(p + "ple_norm_query.weight", streams);
  b.floatNorm(p + "ple_norm_conv.weight", streams);
  b.float32Rows(p + "ple_conv1d.weight", streams * g.pleConvolutionTaps);
}

// One qwen4exp layer in the exact order loadQwen4ExpWeights reads it.
Image qwen4LayerImage(const GgufFile &file, const TargetGeometry &g,
                      std::vector<std::string> &problems, uint32_t layer) {
  Builder b(file, g, problems, "layer-" + std::to_string(layer) + ".bin", layer, 1);
  const std::string p = prefix(layer);
  const bool full = g.isFullAttentionLayer(layer);
  qwen4HyperImage(b, file, g, p + "hc_attn", true);
  qwen4MixerImage(b, file, g, p, full);
  if (full) qwen4IndexerImage(b, g, p);
  qwen4HyperImage(b, file, g, p + "hc_ffn", true);
  qwen4MoeImage(b, g, p);
  if (layer == g.pleLayer) qwen4PleImage(b, g, p);
  return b.finish();
}

// The qwen4exp MTP block's image, in loadQwen4MtpDraftWeights' read order:
// the nextn norms and fused eh projection, the attention hyper mix, the
// dense gated attention (the block's indexer tensors are deliberately not
// planned), the FFN hyper mix, the routed/shared MoE and the terminal HC
// head mix. The token table and vocabulary head stay the target's.
Image qwen4MtpImage(const GgufFile &file, const TargetGeometry &g,
                    std::vector<std::string> &problems) {
  const std::string p = prefix(g.layers);
  Builder b(file, g, problems, "mtp.bin", g.layers, 1u);
  const uint64_t hidden = g.hiddenSize;
  const std::string nextn = p + "nextn.";
  b.floatNorm(nextn + "enorm.weight", hidden);
  b.floatNorm(nextn + "hnorm.weight", g.streamWidth());
  b.quantized(nextn + "eh_proj.weight", hidden, 2 * hidden);
  qwen4HyperImage(b, file, g, p + "hc_attn", true);
  qwen4MixerImage(b, file, g, p, true);
  qwen4HyperImage(b, file, g, p + "hc_ffn", true);
  TargetGeometry resident = g;
  resident.streamExperts = false;
  qwen4MoeImage(b, resident, p);
  qwen4HyperImage(b, file, g, nextn + "hc_head", false);
  return b.finish();
}

// A rotated GGUF (GgufRotation) must name exactly what the loader rotates:
// every tensor the images of a dense target repack, whose segments read
// H (D x) (ops::InputRotation) while float segments (F32 or BF16 alpha/beta)
// read x as it is, and the token table, which the rotated gather decodes from
// PQ2_0 rows, with the GDN value heads of the rotated inputs grouped.
void requireRotation(const GgufFile &file, const TargetGeometry &g, const std::vector<Image> &images) {
  const GgufRotation &rotation = *file.rotation();
  if (g.sparseMoe()) throw GgufError("rotated weights are supported for dense targets only");
  if (!rotation.valueHeadsGrouped)
    throw GgufError("rotated GDN inputs must keep their value heads grouped (prism.hadamard.gdn_v_grouped)");
  std::set<std::string, std::less<>> repacked;
  for (const Image &image : images)
    for (const Repack &repack : image.repacks)
      for (const TensorRows &source : repack.sources) repacked.insert(source.name);
  if (rotation.weights != repacked)
    throw GgufError("the rotation must name every quantized tensor of the target and nothing else");
  if (rotation.tables != std::set<std::string, std::less<>>{"token_embd.weight"} ||
      file.require("token_embd.weight").type != ggml::kPQ2_0)
    throw GgufError("the rotation's one token table must be token_embd.weight in PQ2_0");
}

} // namespace

std::vector<Image> planImages(const GgufFile &file, const TargetGeometry &geometry) {
  requireMetadata(file, geometry);
  const bool qwen4 = geometry.architecture() == "qwen4exp";
  std::vector<std::string> problems;
  std::vector<Image> images;
  for (uint32_t layer = 0; layer < geometry.layers; ++layer)
    images.push_back(qwen4 ? qwen4LayerImage(file, geometry, problems, layer)
                           : layerImage(file, geometry, problems, layer));
  Builder head(file, geometry, problems, "head.bin", geometry.layers, 2);
  // qwen4exp's final hyper-connection replaces the output norm.
  if (qwen4) qwen4HyperImage(head, file, geometry, "output_hc", false);
  // maxwell-moe's head image leads with the HC head — its fp32 mapping
  // projection (BF16 stored), base and scale — before the final norm.
  if (geometry.mhcHead) {
    head.floatSegment("output_hc_fn.weight", geometry.mhcStreams,
                      uint64_t{geometry.mhcStreams} * geometry.hiddenSize);
    head.floatNorm("output_hc_base.weight", geometry.mhcStreams);
    head.floatNorm("output_hc_scale.weight", 1);
  }
  // The LFM2 targets name their final norm token_embd_norm and tie their
  // output head to the token embedding; an lfm3 GGUF ties the head but
  // keeps the dense targets' output_norm name.
  if (!qwen4)
    head.floatNorm(geometry.tiedOutput && geometry.architecture() != "lfm3"
                       ? "token_embd_norm.weight"
                       : "output_norm.weight",
                   geometry.hiddenSize);
  if (!geometry.tiedOutput && ggufHasTrellis(file) && ggufTrellisBandCount(file, "trellis.lm_head_bands")) {
    head.trellisHead(ggufTrellisBandCount(file, "trellis.lm_head_bands"),
                     paddedVocabularySize(geometry.vocabularySize), geometry.hiddenSize);
  } else {
    head.quantized(geometry.tiedOutput ? "token_embd.weight" : "output.weight",
                   paddedVocabularySize(geometry.vocabularySize), geometry.hiddenSize);
  }
  images.push_back(head.finish());
  Builder embedding(file, geometry, problems, "embedding.bin", geometry.vocabularySize, geometry.hiddenSize);
  embedding.embeddingRows("token_embd.weight");
  images.push_back(embedding.finish());
  if (qwen4) {
    const GgufTensor &tableTensor = file.require("per_layer_token_embd.weight");
    Builder table(file, geometry, problems, "ple.bin", tableTensor.rows(), tableTensor.columns());
    table.embeddingRowsShape("per_layer_token_embd.weight", tableTensor.rows(), tableTensor.columns());
    images.push_back(table.finish());
  }
  if (!problems.empty()) {
    std::string names;
    for (const std::string &problem : problems) names += (names.empty() ? "" : ", ") + problem;
    throw GgufError("GGUF tensors this build cannot load: " + names);
  }
  if (file.rotation()) requireRotation(file, geometry, images);
  return images;
}

Image planMtpImage(const GgufFile &file, const TargetGeometry &geometry) {
  if ((geometry.architecture() != "maxwell-moe" &&
       geometry.architecture() != "qwen4exp") ||
      !geometry.mtpLayers)
    throw GgufError("this target's GGUF ships no MTP block");
  std::vector<std::string> problems;
  Image image = geometry.architecture() == "qwen4exp"
                    ? qwen4MtpImage(file, geometry, problems)
                    : maxwellMtpImage(file, geometry, problems);
  if (!problems.empty()) {
    std::string names;
    for (const std::string &problem : problems)
      names += (names.empty() ? "" : ", ") + problem;
    throw GgufError("GGUF tensors this build cannot load: " + names);
  }
  return image;
}

} // namespace richengine::model::gguf
