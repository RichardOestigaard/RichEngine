#pragma once

// Header parser for llama.cpp GGUF files (version 3): metadata scalars,
// strings and small numeric arrays, the tensor table and where the tensor
// data starts. Tensor data is never read here.

#include "model/WeightSource.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace richengine::model {

class GgufError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The ggml type ids production names, as stored in GGUF tensor infos; the
// rest are looked up in kGgmlTypes.
namespace ggml {
inline constexpr uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8, kQ4_K = 12, kI32 = 26, kBF16 = 30, kPQ2_0 = 142;
// Not a ggml type: the private id marking a descriptor-prefixed section whose
// planes are StorageN-packed affine q4 tiles, so an oQ image can hold a
// projection the Affine64 kernels read (model/OqWrite.cpp).
inline constexpr uint32_t kAffineQ4 = 0x80000a04;
}

struct GgmlTypeTraits {
  const char *name;
  uint32_t blockElements;
  uint32_t blockBytes;
};

// (id, name, block elements, block bytes) of the ggml types this parser can
// size, as ggml-common.h defines them and, for 142, PrismML-Eng/llama.cpp's
// block_pq2_0; a tensor of another type is rejected.
inline constexpr std::array<std::pair<uint32_t, GgmlTypeTraits>, 52> kGgmlTypes{{
    {0, {"F32", 1, 4}},         {1, {"F16", 1, 2}},         {2, {"Q4_0", 32, 18}},
    {3, {"Q4_1", 32, 20}},      {6, {"Q5_0", 32, 22}},      {7, {"Q5_1", 32, 24}},
    {8, {"Q8_0", 32, 34}},      {9, {"Q8_1", 32, 36}},      {10, {"Q2_K", 256, 84}},
    {11, {"Q3_K", 256, 110}},   {12, {"Q4_K", 256, 144}},   {13, {"Q5_K", 256, 176}},
    {14, {"Q6_K", 256, 210}},   {15, {"Q8_K", 256, 292}},   {16, {"IQ2_XXS", 256, 66}},
    {17, {"IQ2_XS", 256, 74}},  {18, {"IQ3_XXS", 256, 98}}, {19, {"IQ1_S", 256, 50}},
    {20, {"IQ4_NL", 32, 18}},   {21, {"IQ3_S", 256, 110}},  {22, {"IQ2_S", 256, 82}},
    {23, {"IQ4_XS", 256, 136}}, {24, {"I8", 1, 1}},         {25, {"I16", 1, 2}},
    {26, {"I32", 1, 4}},        {27, {"I64", 1, 8}},        {28, {"F64", 1, 8}},
    {29, {"IQ1_M", 256, 56}},   {30, {"BF16", 1, 2}},       {39, {"MXFP4", 32, 17}},
    {40, {"NVFP4", 64, 36}},        {42, {"Q2_0", 64, 18}},
    // NariQ's trellis types tile 16x16 weights. Sizing them as 16 input
    // elements per 2*bits bytes gives the same total bytes without implying
    // that a row can be repacked independently.
    {44, {"TRL1", 16, 2}},        {45, {"TRL2", 16, 4}},        {46, {"TRL3", 16, 6}},
    {47, {"TRL4", 16, 8}},        {48, {"TRL5", 16, 10}},       {49, {"TRL6", 16, 12}},
    {142, {"PQ2_0", 128, 34}},
    // Not a GGML type: the private id of the AF4 sections an MLX affine
    // image carries (metal/abi/QuantFormat.h), listed so its tensors size.
    {0x80000af4, {"AF4", 64, 36}},
    // The oQ formats' private ids, as AF4's (metal/abi/QuantFormat.h).
    {0x80000af5, {"AF5", 64, 44}},
    {0x80000af6, {"AF6", 64, 52}},
    {0x80000af8, {"AF8", 64, 68}},
    {0x80001af4, {"AF4G128", 128, 68}},
    {0x80001af5, {"AF5G128", 128, 84}},
    {0x80001af6, {"AF6G128", 128, 100}},
    {0x80001af8, {"AF8G128", 128, 132}},
    {0x80000af2, {"AF2", 64, 20}},
    {0x80000af3, {"AF3", 64, 28}},
    {0x80001af2, {"AF2G128", 128, 36}},
    {0x80001af3, {"AF3G128", 128, 52}},
    // AF4P: the packed manifest's affine planes read as a block segment
    // (metal/abi/QuantFormat.h).
    {0x80020af4, {"AF4P", 64, 36}},
}};

// nullptr for type ids this parser does not know.
[[nodiscard]] constexpr const GgmlTypeTraits *ggmlTypeTraits(uint32_t type) noexcept {
  for (const auto &[id, traits] : kGgmlTypes)
    if (id == type) return &traits;
  return nullptr;
}
[[nodiscard]] std::string ggmlTypeName(uint32_t type);
[[nodiscard]] constexpr uint32_t ggmlTrellisBits(uint32_t type) noexcept {
  return type >= 44 && type <= 49 ? type - 43 : 0;
}

struct GgufTensor {
  std::string name;
  uint32_t type = 0;
  std::vector<uint64_t> dims; // dims[0] is the fastest (row length)
  uint64_t offset = 0;        // in its own part's tensor data
  uint64_t bytes = 0;
  // The part of a split GGUF that holds the tensor (0 in a single file).
  uint32_t sourceIndex = 0;
  [[nodiscard]] uint64_t columns() const noexcept { return dims.empty() ? 0 : dims[0]; }
  [[nodiscard]] uint64_t rows() const;
  [[nodiscard]] uint64_t elements() const;
};

// Prism ML's input rotation (prism.hadamard.* keys, metal/abi/Gguf.h): the
// tensors whose weights were stored for rotated inputs, the token tables
// stored rotated and the signs of each input width, one explicit int8 sign
// per input. The parser keeps only the one transform the kernels run and
// checks that every named tensor has the signs of its width.
struct GgufRotation {
  // The GDN value dimension of the rotated inputs is in grouped head order
  // (prism.hadamard.gdn_v_grouped), not llama.cpp's tiled one.
  bool valueHeadsGrouped = false;
  std::set<std::string, std::less<>> weights;
  std::set<std::string, std::less<>> tables;
  std::map<uint32_t, std::vector<int8_t>> signs;
};

class GgufFile final {
public:
  // Parses the header of source and sets where its tensor data starts.
  explicit GgufFile(WeightSource &source);
  // Parses every part of one split GGUF. Tensor metadata merges into this
  // one table; each tensor keeps the part it is read from. The caller owns
  // the sources and must keep them alive for at least this object's life.
  explicit GgufFile(const std::vector<WeightSource *> &sources);

  [[nodiscard]] const WeightSource &source() const noexcept { return source_; }
  // The part a tensor's bytes are read from (source() for a single file).
  [[nodiscard]] const WeightSource &tensorSource(const GgufTensor &tensor) const;
  [[nodiscard]] uint32_t parts() const noexcept { return static_cast<uint32_t>(sources_.size()); }
  [[nodiscard]] const std::string &architecture() const noexcept { return architecture_; }

  [[nodiscard]] std::optional<uint64_t> unsignedValue(std::string_view key) const;
  [[nodiscard]] std::optional<std::string> stringValue(std::string_view key) const;
  [[nodiscard]] std::optional<double> floatValue(std::string_view key) const;
  [[nodiscard]] std::optional<std::span<const double>> numericArray(std::string_view key) const;
  // The rotation the metadata declares, if any.
  [[nodiscard]] const std::optional<GgufRotation> &rotation() const noexcept { return rotation_; }

  [[nodiscard]] const std::vector<GgufTensor> &tensors() const noexcept { return tensors_; }
  [[nodiscard]] const GgufTensor *find(std::string_view name) const noexcept;
  [[nodiscard]] const GgufTensor &require(std::string_view name) const;
  // Whether the architecture declares an appended NextN block and the
  // trunk end's blk.<layers>.nextn.eh_proj tensor is embedded with it.
  // A sidecar-only GGUF may declare the architecture's MTP support while
  // shipping that block in a separate file.
  [[nodiscard]] bool hasEmbeddedNextn(uint32_t trunkLayers) const;

private:
  const WeightSource &source_;
  std::vector<WeightSource *> sources_;
  std::string architecture_;
  std::map<std::string, uint64_t, std::less<>> unsigned_;
  std::map<std::string, std::string, std::less<>> strings_;
  std::map<std::string, double, std::less<>> floats_;
  std::map<std::string, std::vector<double>, std::less<>> arrays_;
  // The string arrays of the rotation keys, the only ones kept.
  std::map<std::string, std::vector<std::string>, std::less<>> names_;
  std::optional<GgufRotation> rotation_;

  [[nodiscard]] std::optional<GgufRotation> readRotation() const;
  std::vector<GgufTensor> tensors_;
  std::map<std::string, size_t, std::less<>> index_;
};

} // namespace richengine::model
