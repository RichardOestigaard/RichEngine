#pragma once

#include "metal/MetalBackend.hpp"
#include "metal/abi/QuantFormat.h"

#include <compare>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

struct QuantFormat;

namespace richengine::ops {

// Physical layout, independent of the checkpoint container and compute tile.
enum class WeightLayout : uint8_t { Affine64, Block32 };

struct ProjectionShape final {
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  WeightLayout layout = WeightLayout::Affine64;
  // Its quantized segments multiply the rotated input (InputRotation), which
  // takes LinearScratch::rotated.
  bool rotated = false;
  // Every segment takes the Apple9 register tile (quant_register_tensor); a
  // projection with one it does not take stages the segment's reads
  // (LinearGguf). At least four bits per weight in every (quant_four_bits);
  // Apple10 runs the register tile on narrower grids of fewer bits. Under
  // 4.5 bits, the 16-row decode tile may run one lane per bit row.
  bool registerFormats = false;
  bool fourBits = false;
  bool underFourAndHalfBits = false;
  bool trellis = false;
  // At least one segment uses the exact-affine oQ-i4b correction layout.
  bool oqi4b = false;
  // The largest trellis segment's rows; scratch need not cover a banded head's whole vocabulary.
  uint32_t trellisSegmentOutput = 0;
  auto operator<=>(const ProjectionShape &) const = default;
};

// Prism ML's input rotation (metal/abi/Gguf.h, GGUF_ROTATION_BLOCK): a block
// projection whose weights were stored for rotated inputs multiplies H (D x)
// of its input x in its quantized segments, its float segments x itself; a
// token table stored rotated gathers its rows as D (H r). D is one int8 sign
// per input.
struct InputRotation final {
  metal::MetalBuffer signs;
  [[nodiscard]] explicit operator bool() const noexcept { return static_cast<bool>(signs); }
};

// The element type a projection writes: bf16, or fp32 for the vocabulary
// head's logits and a float segment's router scores.
enum class FloatOutput : uint8_t { BFloat16, Float32 };
[[nodiscard]] constexpr uint64_t elementBytes(FloatOutput type) noexcept {
  return type == FloatOutput::Float32 ? sizeof(float) : sizeof(uint16_t);
}

struct AffineWeights final {
  metal::MetalBuffer weights;
  metal::MetalBuffer scales;
  metal::MetalBuffer biases;
};

// A Q8 affine projection, quantized per 64 inputs in StorageN=256 order: the
// MoE router and the shared expert's scalar gate.
struct Q8Projection final {
  AffineWeights planes;
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
};

// An expert-major Q4 slab holding one complete StorageN-packed projection per
// expert, expertStrideBytes apart: the operator selects an expert by its
// offset, so no per-expert buffer or copy exists at run time.
struct ExpertProjection final {
  metal::MetalBuffer packed;
  uint32_t experts = 0;
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  uint64_t expertStrideBytes = 0;
};

// The side data of a NariQ trellis-coded tensor (nariq/FORMAT.md). The
// coded payload stays compressed in its 16x16 tiles; inputBlock/outputBlock
// are the normalized Sylvester block sizes, 1 for identity.
struct TrellisWeight final {
  metal::MetalBuffer codes;
  metal::MetalBuffer scales;
  metal::MetalBuffer pre;
  metal::MetalBuffer post;
  metal::MetalBuffer pin;
  metal::MetalBuffer pout;
  metal::MetalBuffer scatter;
  uint32_t bits = 0;
  uint32_t inputBlock = 1;
  uint32_t outputBlock = 1;
  bool hasPin = false;
  bool hasPout = false;
  bool hasScatter = false;
};

// A prepared GGUF tensor occupying a projection's output columns
// [columnOffset, columnOffset + outputSize): repacked planes in the GGUF_FMT_*
// format formatId (metal/abi/QuantFormat.h), or a float tensor the GGUF keeps
// unquantized (F32, as llama.cpp keeps the MoE router), whose plane0 holds
// [outputSize][inputSize] floats multiplied unrounded in fp32
// (kernels/shared/gguf_float.metal). The source container is not part of it.
struct QuantizedSegment final {
  // The formatId of a float segment.
  static constexpr uint32_t kFloat32 = 0xffffffff;
  // A float segment whose plane0 holds bf16 values instead (draft weights
  // repacked at load, RICHENGINE_DRAFT_WBF16): the same kernels with a
  // half-size weight operand.
  static constexpr uint32_t kBfloat16 = 0xfffffffe;
  // A bf16 float segment repacked into contiguous 8x8 logical-B tiles
  // ([K tile][N tile][k row][column]). The tiled float kernels consume the
  // same values in the same arithmetic order while reading one contiguous
  // 128-byte tile per K step.
  static constexpr uint32_t kBfloat16Tiled8x8 = 0xfffffffd;
  // Trellis-coded segments, one id per TRL bit width.
  static constexpr uint32_t kTrellisBase = 0xffffff00;

  [[nodiscard]] static QuantizedSegment planes(uint32_t formatId, uint32_t outputSize, uint32_t inputSize,
                                               metal::MetalBuffer plane0, metal::MetalBuffer plane1,
                                               metal::MetalBuffer meta);
  [[nodiscard]] static QuantizedSegment floats(uint32_t outputSize, uint32_t inputSize,
                                               metal::MetalBuffer values) {
    return {std::move(values), {}, {}, outputSize, inputSize, 0, kFloat32, {}};
  }
  [[nodiscard]] static QuantizedSegment trellis(TrellisWeight weight, uint32_t outputSize, uint32_t inputSize) {
    const uint32_t bits = weight.bits;
    QuantizedSegment segment{weight.codes, weight.scales, weight.pre, outputSize, inputSize, 0, kTrellisBase + bits, {}};
    segment.trellisData = std::move(weight);
    return segment;
  }

  metal::MetalBuffer plane0;
  metal::MetalBuffer plane1;
  metal::MetalBuffer meta;
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  uint32_t columnOffset = 0;
  uint32_t formatId = kFloat32;
  std::optional<TrellisWeight> trellisData;
  // RICHENGINE_DECODE_I4B's alternate Q4_0 plane layout: K-major signed int4
  // codes and one fp16 scale per (32-input group, output row). The format id
  // stays GGUF_FMT_Q40; this bit is what permits the direct kernels to read
  // the planes differently.
  bool i4b = false;
  // RICHENGINE_OQ_I4B alternate AF4 planes: K-major signed int4 codes and
  // one fp16 scale per (64-input group, output row). As with i4b, formatId
  // remains the source family's AF4 while this bit names the layout.
  bool oqi4b = false;

  [[nodiscard]] bool isTrellis() const noexcept { return trellisData.has_value(); }
  // A metadata-only routed-expert segment of the SSD streaming path: shape
  // and format are known, but no resident weight planes exist. Dense weight
  // paths must reject it; streamed expert passes bind arena slots instead.
  [[nodiscard]] bool isStreamed() const noexcept {
    return !isFloat() && !isTrellis() && !plane0 && outputSize && inputSize;
  }
  [[nodiscard]] bool isFloat() const noexcept {
    return formatId == kFloat32 || formatId == kBfloat16 ||
           formatId == kBfloat16Tiled8x8;
  }
  // Bytes per weight element of a float segment's plane0 (4 for kFloat32,
  // 2 for kBfloat16; meaningless on a quantized segment).
  [[nodiscard]] uint64_t floatElementBytes() const noexcept {
    return formatId == kFloat32 ? 4 : 2;
  }
  // The plane geometry of a quantized segment.
  [[nodiscard]] const QuantFormat &format() const noexcept;
  // The kernel name suffix of its format ("f32" for a float segment).
  [[nodiscard]] const char *name() const noexcept;
  // The buffer bound in plane1's slot: a format without a second plane binds
  // its meta plane there, which its kernels never read as plane1.
  [[nodiscard]] const metal::MetalBuffer &plane1Slot() const noexcept { return plane1 ? plane1 : meta; }
};

struct BlockWeights final {
  std::vector<QuantizedSegment> segments;
};

// Immutable weights in one of the two layouts: Affine holds the Affine64
// form, Block the Block32 form, and layout() names the one held. Projections,
// token tables and MoE blocks share this pattern; the accessor of the layout
// not held throws std::bad_variant_access. A default value holds empty affine
// weights, which a reader replaces.
template <class Affine, class Block>
class LayoutWeights {
public:
  LayoutWeights() = default;
  LayoutWeights(Affine weights) : storage_(std::move(weights)) {}
  LayoutWeights(Block weights) : storage_(std::move(weights)) {}

  [[nodiscard]] WeightLayout layout() const noexcept {
    return std::visit([](const auto &weights) { return layoutOf(weights); }, storage_);
  }
  [[nodiscard]] const Affine &affine() const { return std::get<Affine>(storage_); }
  [[nodiscard]] const Block &blocks() const { return std::get<Block>(storage_); }

private:
  // One layout per alternative: an alternative without one does not compile.
  static constexpr WeightLayout layoutOf(const Affine &) noexcept { return WeightLayout::Affine64; }
  static constexpr WeightLayout layoutOf(const Block &) noexcept { return WeightLayout::Block32; }

  std::variant<Affine, Block> storage_;
};

// A projection of outputSize x inputSize. A block projection's segments tile
// its leading output columns in order: each takes every input and starts
// where the previous one ends; the columns past the last are padding.
class Projection final : public LayoutWeights<AffineWeights, BlockWeights> {
public:
  Projection() = default;
  Projection(uint32_t output, uint32_t input, AffineWeights weights)
      : LayoutWeights(std::move(weights)), outputSize(output), inputSize(input) {}
  Projection(uint32_t output, uint32_t input, BlockWeights weights)
      : LayoutWeights(std::move(weights)), outputSize(output), inputSize(input) {
    if (blocks().segments.empty()) throw std::invalid_argument("block projection has no segments");
    uint32_t covered = 0;
    for (const QuantizedSegment &s : blocks().segments) {
      if (s.inputSize != input || s.columnOffset != covered || !s.outputSize || s.outputSize > output - covered)
        throw std::invalid_argument("block segments do not tile the projection");
      covered += s.outputSize;
    }
  }

  [[nodiscard]] ProjectionShape shape() const noexcept {
    ProjectionShape result{outputSize, inputSize, layout(), static_cast<bool>(rotation)};
    if (layout() == WeightLayout::Block32) {
      for (const QuantizedSegment &s : blocks().segments) {
        result.trellis |= s.isTrellis();
        result.oqi4b |= s.oqi4b;
        if (s.isTrellis()) result.trellisSegmentOutput = std::max(result.trellisSegmentOutput, s.outputSize);
      }
      result.registerFormats = true;
      result.fourBits = true;
      result.underFourAndHalfBits = true;
      for (const QuantizedSegment &s : blocks().segments) {
        result.registerFormats &=
            !s.isTrellis() && (s.isFloat() || quant_register_tensor(s.formatId, s.inputSize));
        result.fourBits &=
            !s.isTrellis() && (s.isFloat() || quant_four_bits(s.formatId));
        result.underFourAndHalfBits &=
            s.isTrellis() || s.isFloat() ||
            8 * kQuantFormats[s.formatId].block_bytes <
                9 * kQuantFormats[s.formatId].block_elements;
      }
    }
    return result;
  }

  // Views of a projection of affine Q4 weights or of one unrotated quantized
  // GGUF tensor (Linear.cpp): over the leading `rows` rows of its planes,
  // whole QUANT_TILE_ROWS tiles; or over the leading `inputs` inputs of each
  // of its rows, whole quant groups and meta units, which reads its planes as
  // they are (planeInputs()).
  [[nodiscard]] Projection leadingRows(const metal::MetalBackend &backend, uint32_t rows) const;
  // The same view starting at row `firstRow` instead of row 0: whole
  // QUANT_TILE_ROWS tiles of the planes, which stay contiguous because the
  // planes store their tiles in order (Linear.cpp). The GDN z-split carves
  // its packed projection's columns this way.
  [[nodiscard]] Projection rowRange(const metal::MetalBackend &backend, uint32_t firstRow,
                                    uint32_t rows) const;
  [[nodiscard]] Projection leadingInputs(uint32_t inputs) const;
  // Whether those views take it: its own planes, not a view, of affine Q4
  // weights or of one unrotated quantized GGUF tensor.
  [[nodiscard]] bool takesPlaneViews() const noexcept;
  // The projection over different block segments, everything else kept.
  [[nodiscard]] Projection withSegments(BlockWeights weights) const {
    Projection result(outputSize, inputSize, std::move(weights));
    result.destination = destination;
    result.rotation = rotation;
    result.planeInputs_ = planeInputs_;
    return result;
  }
  // The inputs each row of the weight planes holds when the projection reads
  // only their first inputSize, a view of leadingInputs(); zero for
  // inputSize. Only the prefill residual tiles of quantized weights take such
  // a view, on kernel instances of their own (Linear::add).
  [[nodiscard]] uint32_t planeInputs() const noexcept { return planeInputs_; }
  [[nodiscard]] uint32_t planeInputSize() const noexcept { return planeInputs_ ? planeInputs_ : inputSize; }

  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // fp32 only for plain decode plans (Linear::plan), which keep the tile of
  // the bf16 plan.
  FloatOutput destination = FloatOutput::BFloat16;
  // Block projections only.
  InputRotation rotation;

private:
  uint32_t planeInputs_ = 0;
};

// A token table's rows as the checkpoint stores them, in a
// gguf_embedding_format or oq_embedding_format (metal/abi/Gguf.h), or fp32
// rows (QuantizedSegment::kFloat32) of a table oQ leaves unquantized —
// gathered, never multiplied (Embedding.cpp).
struct NativeRows final {
  NativeRows(metal::MetalBuffer rows, uint32_t formatId);
  metal::MetalBuffer rows;
  uint32_t formatId;
  std::optional<TrellisWeight> trellis;
  [[nodiscard]] const char *name() const noexcept;
};

// A token table of outputSize rows of inputSize values, which Embedding
// gathers: affine Q4 rows or native GGUF rows. It is intentionally a separate
// type: no table may be bound as a projection.
class EmbeddingWeights final : public LayoutWeights<AffineWeights, NativeRows> {
public:
  EmbeddingWeights() = default;
  EmbeddingWeights(uint32_t output, uint32_t input, AffineWeights weights,
                   bool tiled = false)
      : LayoutWeights(std::move(weights)), outputSize(output),
        inputSize(input), tiled(tiled) {}
  EmbeddingWeights(uint32_t output, uint32_t input, NativeRows rows)
      : LayoutWeights(std::move(rows)), outputSize(output), inputSize(input) {}

  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
  // Whether an affine table's planes are the packed format's 256-row tiles:
  // safetensors-sourced images copy the checkpoint's flat MLX-quantized
  // rows, packed files quantize into the projection tiles (kernels/shared/
  // embedding.metal's embedding_q4_h* vs embedding_q4t_h*).
  bool tiled = false;
  // Native rows stored rotated, gathered as D (H r) (InputRotation).
  InputRotation rotation;
};

} // namespace richengine::ops
