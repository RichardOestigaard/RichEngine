// Sweeps the GGUF staged decode kernels (gguf_decode_*_m* of
// shared/gguf_linear.metal) over the production projection shapes and K-split
// counts. Every split streams the same weight bytes, so effective GB/s is the
// tuning signal — the image planes are byte-identical per dispatch.
#include "../../runtime/metal/MetalBackend.hpp"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using richengine::metal::BufferBinding;
using richengine::metal::BufferStorage;
using richengine::metal::ComputeDispatch;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;

struct Shape final {
  const char *label;
  uint32_t outputSize;
  uint32_t inputSize;
  uint32_t formatId;
  // Kernel infix overriding the format's: "mxfp4m"/"mxfp4n" name the family-10
  // native decoders, which only exist on multiplane builds.
  const char *kernel = nullptr;
};

// A fused projection's segments (gguf_decode_fused_m*: one grid over the
// column tiles of all segments, one split count for all).
struct FusedShape final {
  const char *label;
  uint32_t cols[3];
  uint32_t inputSize;
  uint32_t formatId;
};

double median(std::vector<double> samples) {
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

struct Image final {
  MetalBuffer plane0;
  MetalBuffer plane1;
  MetalBuffer meta;
  uint64_t bytes = 0;
};

// Sizes the planes the way the image planner does: [N/T][K/32][T][plane bytes]
// and meta [N/T][K/(32*meta_groups)][T][meta_bytes].
Image allocateImage(MetalBackend &backend, const Shape &shape,
                    const std::string &label) {
  const QuantFormat &f = kQuantFormats[shape.formatId];
  const uint64_t tiles = shape.outputSize / QUANT_TILE_ROWS;
  const uint64_t groups = shape.inputSize / 32;
  const uint64_t metaBytes = shape.kernel && std::string_view(shape.kernel) == "nvfp4u" ? 4 : f.meta_bytes;
  Image image{
      backend.allocateBuffer(tiles * groups * QUANT_TILE_ROWS * f.plane0_bytes,
                             BufferStorage::Shared, label + " plane0"),
      MetalBuffer{},
      backend.allocateBuffer(tiles * (groups / f.meta_groups) * QUANT_TILE_ROWS *
                                 metaBytes,
                             BufferStorage::Shared, label + " meta"),
  };
  if (f.plane1_bytes)
    image.plane1 = backend.allocateBuffer(
        tiles * groups * QUANT_TILE_ROWS * f.plane1_bytes,
        BufferStorage::Shared, label + " plane1");
  std::memset(image.plane0.contents(), 0x5a, image.plane0.sizeBytes());
  std::memset(image.meta.contents(), 0x3c, image.meta.sizeBytes());
  if (image.plane1)
    std::memset(image.plane1.contents(), 0x5a, image.plane1.sizeBytes());
  image.bytes = image.plane0.sizeBytes() + image.meta.sizeBytes() +
                (image.plane1 ? image.plane1.sizeBytes() : 0);
  return image;
}

void runNvfp4LayoutAb(MetalBackend &backend) {
  const Shape standard{"standard", 18'688, 4'096, GGUF_FMT_NVFP4};
  const Shape compact{"compact", 18'688, 4'096, GGUF_FMT_NVFP4, "nvfp4u"};
  const Image a = allocateImage(backend, standard, "standard");
  const Image b = allocateImage(backend, compact, "compact");
  for (uint64_t i = 0; i < a.meta.sizeBytes() / 8; ++i) {
    std::memset(static_cast<uint8_t *>(a.meta.contents()) + i * 8, 0x3c, 4);
    const float one = 1.0f;
    std::memcpy(static_cast<uint8_t *>(a.meta.contents()) + i * 8 + 4, &one, 4);
  }
  for (uint64_t i = 0; i < b.meta.sizeBytes() / 4; ++i)
    std::memset(static_cast<uint8_t *>(b.meta.contents()) + i * 4, 0x3c, 4);
  MetalBuffer input = backend.allocateBuffer(uint64_t{8} * standard.inputSize * sizeof(__bf16),
                                             BufferStorage::Shared, "input");
  const uint16_t oneBf16 = 0x3f80;
  for (uint32_t i = 0; i < 8 * standard.inputSize; ++i)
    std::memcpy(static_cast<uint8_t *>(input.contents()) + i * 2, &oneBf16, 2);
  MetalBuffer outputA = backend.allocateBuffer(uint64_t{8} * standard.outputSize * sizeof(__bf16),
                                               BufferStorage::Shared, "output a");
  MetalBuffer outputB = backend.allocateBuffer(uint64_t{8} * standard.outputSize * sizeof(__bf16),
                                               BufferStorage::Shared, "output b");
  MetalBuffer partials = backend.allocateBuffer(uint64_t{16} * 8 * standard.outputSize * sizeof(float),
                                                BufferStorage::Shared, "partials");
  MetalBuffer counters = backend.allocateBuffer(uint64_t{standard.outputSize / GGUF_TILE_COLUMNS} * sizeof(uint32_t),
                                                BufferStorage::Shared, "counters");
  GgufDecodeParams params{standard.inputSize, 1, standard.outputSize, 0, 1};
  auto dispatchFor = [&](const Image &image, const char *kernel, const MetalBuffer &output) {
    ComputeDispatch dispatch;
    dispatch.pipelineName = kernel;
    dispatch.buffers = {{0, input}, {1, image.plane0}, {2, image.meta}, {3, image.meta},
                        {4, output}, {5, partials}, {6, counters}, {7, output}};
    dispatch.bytes = {{8, &params, sizeof(params)}};
    dispatch.threadgroups = {standard.outputSize / GGUF_TILE_COLUMNS, 1, 1};
    dispatch.threadsPerThreadgroup = {GGUF_STAGED_THREADS, 1, 1};
    return dispatch;
  };
  ComputeDispatch da = dispatchFor(a, "gguf_decode_nvfp4_m8_a", outputA);
  ComputeDispatch db = dispatchFor(b, "gguf_decode_nvfp4u_m8_a", outputB);
  std::vector<double> ta, tb;
  for (uint32_t round = 0; round < 15; ++round) {
    ta.push_back(backend.submit(da).gpuSeconds);
    tb.push_back(backend.submit(db).gpuSeconds);
  }
  const bool exact = std::memcmp(outputA.contents(), outputB.contents(), outputA.sizeBytes()) == 0;
  std::cout << "standard ms=" << median(ta) << " compact ms=" << median(tb)
            << " ratio=" << median(tb) / median(ta) << " exact=" << exact
            << " bytes=" << a.bytes << " compact-bytes=" << b.bytes << '\n';
}

void run(const std::string &metallibPath, const std::string &filter) {
  MetalBackend backend(metallibPath);
  const auto &capabilities = backend.capabilities();
  if (filter == "nvfp4-layout-ab") {
    runNvfp4LayoutAb(backend);
    return;
  }
  std::cout << "device=\"" << capabilities.deviceName
            << "\" apple_gpu_family=" << capabilities.appleGpuFamily << '\n';
  const Shape shapes[] = {
      // MiniCPM5-2B dense target (2048-wide): fused-QKV segments run plain,
      // attention out and FFN down run residual, the head is Q6_K.
      {"dense_qkv_q", 2'048, 2'048, GGUF_FMT_Q4K},
      {"dense_qkv_kv", 512, 2'048, GGUF_FMT_Q4K},
      {"dense_attn_out", 2'048, 2'048, GGUF_FMT_Q4K},
      {"dense_attn_out_q6k", 2'048, 2'048, GGUF_FMT_Q6K},
      {"dense_qkv_q6k", 2'048, 2'048, GGUF_FMT_Q6K},
      {"dense_kv_q6k", 512, 2'048, GGUF_FMT_Q6K},
      {"dense_up_q6k", 6'144, 2'048, GGUF_FMT_Q6K},
      {"dense_down_q6k", 2'048, 6'144, GGUF_FMT_Q6K},
      {"dense_up", 6'144, 2'048, GGUF_FMT_Q4K},
      {"dense_down", 2'048, 6'144, GGUF_FMT_Q4K},
      {"dense_head", 130'560, 2'048, GGUF_FMT_Q6K},
      // LFM2.5-2.6B (2048-wide): the Q4_K_M install quantizes four attn_v
      // and fourteen ffn_down tensors as Q6_K.
      {"lfm_qkv_q", 2'048, 2'048, GGUF_FMT_Q4K},
      {"lfm_qkv_kv", 1'024, 2'048, GGUF_FMT_Q4K},
      {"lfm_v_q6k", 512, 2'048, GGUF_FMT_Q6K},
      {"lfm_conv_in", 6'144, 2'048, GGUF_FMT_Q4K},
      {"lfm_gateup", 10'752, 2'048, GGUF_FMT_Q4K},
      {"lfm_down", 2'048, 10'752, GGUF_FMT_Q4K},
      {"lfm_down_q6k", 2'048, 10'752, GGUF_FMT_Q6K},
      {"lfm_head", 128'000, 2'048, GGUF_FMT_Q6K},
      {"lfm_head_q4k", 128'000, 2'048, GGUF_FMT_Q4K},
      // LFM2.5-8B-A1B's two leading dense FFNs (gate/up 7168 x 2048).
      {"a1b_dense_up", 7'168, 2'048, GGUF_FMT_Q4K},
      {"a1b_dense_down", 2'048, 7'168, GGUF_FMT_Q4K},
      // LFM2.5-24B-A2B's two leading dense FFNs (gate/up 11776 x 2048).
      {"a2b_dense_up", 11'776, 2'048, GGUF_FMT_Q4K},
      {"a2b_dense_down", 2'048, 11'776, GGUF_FMT_Q4K},
      {"a2b_dense_up_q6k", 11'776, 2'048, GGUF_FMT_Q6K},
      {"a2b_dense_down_q6k", 2'048, 11'776, GGUF_FMT_Q6K},
      // The 2B shapes' MXFP4 decode tiers on family 10: the staged table
      // decode (mxfp4n), the multiplane tile (mxfp4m) and the packed
      // activation decode (mxfp4p) production single-tensor plans run.
      {"mx_conv_staged", 6'144, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx_conv_multi", 6'144, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx_conv_packed", 6'144, 2'048, GGUF_FMT_MXFP4, "mxfp4p"},
      {"mx_up_staged", 10'752, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx_up_multi", 10'752, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx_up_packed", 10'752, 2'048, GGUF_FMT_MXFP4, "mxfp4p"},
      {"mx_down_packed", 2'048, 10'752, GGUF_FMT_MXFP4, "mxfp4p"},
      {"mx_out_packed", 2'048, 2'048, GGUF_FMT_MXFP4, "mxfp4p"},
      {"mx_qkv_staged", 2'048, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx_qkv_multi", 2'048, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx_down_staged", 2'048, 10'752, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx_down_multi", 2'048, 10'752, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx_head_staged", 128'000, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx_head_multi", 128'000, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      // MiniCPM5-2B's MXFP4 shapes: fused-QKV's Q segment, gate/up and down.
      {"mx5_qkv_staged", 2'048, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx5_qkv_multi", 2'048, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx5_up_staged", 6'144, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx5_up_multi", 6'144, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx5_down_staged", 2'048, 6'144, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx5_down_multi", 2'048, 6'144, GGUF_FMT_MXFP4, "mxfp4m"},
      {"mx5_head_staged", 130'560, 2'048, GGUF_FMT_MXFP4, "mxfp4n"},
      {"mx5_head_multi", 130'560, 2'048, GGUF_FMT_MXFP4, "mxfp4m"},
      // LFM2.5-8B-A1B's tied head: Q8_0, 128K rows of 2048.
      {"a1b_head", 128'000, 2'048, GGUF_FMT_Q80},
      // Granite-4.2-3B (2560-wide): gate and up share one packed projection,
      // K is Q4_K while V is Q6_K, down and the head are Q6_K.
      {"g3_q", 2'560, 2'560, GGUF_FMT_Q4K},
      {"g3_out", 2'560, 2'560, GGUF_FMT_Q4K},
      {"g3_k", 512, 2'560, GGUF_FMT_Q4K},
      {"g3_v", 512, 2'560, GGUF_FMT_Q6K},
      {"g3_up", 8'192, 2'560, GGUF_FMT_Q4K},
      {"g3_down", 2'560, 8'192, GGUF_FMT_Q6K},
      {"g3_head", 100'352, 2'560, GGUF_FMT_Q6K},
      // Granite-4.2-8B (4096-wide).
      {"g8_q", 4'096, 4'096, GGUF_FMT_Q4K},
      {"g8_out", 4'096, 4'096, GGUF_FMT_Q4K},
      {"g8_k", 1'024, 4'096, GGUF_FMT_Q4K},
      {"g8_v", 1'024, 4'096, GGUF_FMT_Q6K},
      {"g8_up", 12'800, 4'096, GGUF_FMT_Q4K},
      {"g8_down", 4'096, 12'800, GGUF_FMT_Q6K},
      {"g8_head", 100'352, 4'096, GGUF_FMT_Q6K},
      // The packed-operand q5km/q6km tiles (RICHENGINE_GGUF_PACKED_ON
      // formats) beside their staged twins.
      {"g8_v_q6k_packed", 1'024, 4'096, GGUF_FMT_Q6K, "q6km"},
      {"g8_down_q6k_packed", 4'096, 12'800, GGUF_FMT_Q6K, "q6km"},
      {"g8_head_q6k_packed", 100'352, 4'096, GGUF_FMT_Q6K, "q6km"},
      {"g8_q5k", 4'096, 4'096, GGUF_FMT_Q5K},
      {"g8_q5k_packed", 4'096, 4'096, GGUF_FMT_Q5K, "q5km"},
      {"g8_down_q5k", 4'096, 12'800, GGUF_FMT_Q5K},
      {"g8_down_q5k_packed", 4'096, 12'800, GGUF_FMT_Q5K, "q5km"},
      // Qwen3.8-Flash-Next / Qwen4Exp decode shapes (2560-wide hidden,
      // 10240-wide hyper streams): mixer input/out and the vocabulary head.
      {"q4exp_mixer_in", 10'240, 2'560, GGUF_FMT_IQ4XS},
      {"q4exp_mixer_gate", 6'144, 2'560, GGUF_FMT_IQ3S},
      {"q4exp_mixer_out", 2'560, 6'144, GGUF_FMT_IQ4XS},
      {"q4exp_head", 248'320, 2'560, GGUF_FMT_IQ4XS},
      // MLX Q4 dense targets under --weight-layout block (the 27B shapes):
      // the AF4 repack rides the staged tile; these rows read its decode
      // beside the same shapes' affine kernels.
      {"af4_17408x5120", 17'408, 5'120, GGUF_FMT_AF4},
      {"af4_6144x5120", 6'144, 5'120, GGUF_FMT_AF4},
      {"af4_5120x17408", 5'120, 17'408, GGUF_FMT_AF4},
      {"af4_6144x2048", 6'144, 2'048, GGUF_FMT_AF4},
      {"af4_512x2048", 512, 2'048, GGUF_FMT_AF4},
      {"af4_768x768", 768, 768, GGUF_FMT_AF4},
      // NVIDIA-Nemotron-3.5-Bolt-74B-A9B (4096-wide hybrid): the mamba
      // in_proj, attention out and the q80 projections of its dense blocks.
      {"bolt_inproj_nvfp4", 18'688, 4'096, GGUF_FMT_NVFP4},
      {"bolt_attn_nvfp4", 4'096, 8'192, GGUF_FMT_NVFP4},
      {"bolt_gateup_iq2xxs", 5'376, 4'096, GGUF_FMT_IQ2XXS},
      {"bolt_down_iq2xxs", 4'096, 5'376, GGUF_FMT_IQ2XXS},
      {"bolt_kq80", 1'024, 4'096, GGUF_FMT_Q80},
      {"bolt_up_q80", 4'096, 1'024, GGUF_FMT_Q80},
      {"bolt_q_q80", 4'096, 4'096, GGUF_FMT_Q80},
      {"bolt_head_q80", 131'072, 4'096, GGUF_FMT_Q80},
  };
  const FusedShape fused[] = {
      // MiniCPM5-2B: q + kv + kv (16 query heads, 2 KV heads x 128).
      {"dense_qkv", {2'048, 256, 256}, 2'048, GGUF_FMT_Q4K},
      {"mx5_qkv", {2'048, 256, 256}, 2'048, GGUF_FMT_MXFP4},
      // LFM2.5-2.6B: q + kv + kv (2 KV heads x 128 on the 2048 model) and
      // gate + up (production runs them as two staged dispatches; the fused
      // numbers judge whether that leaves anything behind).
      {"lfm_qkv", {2'048, 512, 512}, 2'048, GGUF_FMT_Q4K},
      {"lfm_qkv_mx", {2'048, 512, 512}, 2'048, GGUF_FMT_MXFP4},
      {"lfm_gateup", {10'752, 10'752}, 2'048, GGUF_FMT_Q4K},
      {"lfm_gateup_mx", {10'752, 10'752}, 2'048, GGUF_FMT_MXFP4},
      // Qwen4Exp: mixer projection + gate, as production fuses them.
      {"q4exp_mixer", {10'240, 6'144}, 2'560, GGUF_FMT_IQ4XS},
      // Granite-4.2-3B: q + k + v (8 KV heads of 64) and gate + up; its V is
      // Q6_K while the sweep's segments share one format, so the QKV numbers
      // read slightly slow against the mixed projection.
      {"g3_qkv", {2'560, 512, 512}, 2'560, GGUF_FMT_Q4K},
      {"g3_gateup", {8'192, 8'192}, 2'560, GGUF_FMT_Q4K},
      // Granite-4.2-8B: q + k + v (8 KV heads of 128) and gate + up.
      {"g8_qkv", {4'096, 1'024, 1'024}, 4'096, GGUF_FMT_Q4K},
      {"g8_gateup", {12'800, 12'800}, 4'096, GGUF_FMT_Q4K},
  };
  const struct {
    const char *kernel;
    uint32_t rows;
  } tiles[] = {
      {"gguf_decode_%s_m8_a", 8},
      {"gguf_decode_%s_m16_a", 16},
      {"gguf_decode_%s_m32_a", 32},
      {"gguf_decode_%s_m64_a", 64},
  };
  for (const Shape &shape : shapes) {
    if (!filter.empty() && std::string_view(shape.label).find(filter) == std::string_view::npos)
      continue;
    const QuantFormat &f = kQuantFormats[shape.formatId];
    if (shape.outputSize % QUANT_TILE_ROWS) {
      std::cout << shape.label << " skipped (output not a tile multiple)\n";
      continue;
    }
    const Image image =
        allocateImage(backend, shape, shape.label);
    for (const auto &tile : tiles) {
      const std::string_view kernelName =
          shape.kernel ? shape.kernel : f.name;
      char name[64];
      std::snprintf(name, sizeof(name), tile.kernel,
                    std::string(kernelName).c_str());
      const bool packedInput = kernelName == "mxfp4p";
      // The mxfp4m/mxfp4p decoders exist only where the multiplane fp4
      // tensor does.
      if ((kernelName == "mxfp4m" || packedInput) &&
          capabilities.appleGpuFamily < 10)
        continue;
      const uint32_t columnTiles = shape.outputSize / GGUF_TILE_COLUMNS;
      // mxfp4p reads the pre-packed fp16 operand; buffer 2 carries its
      // exponent bytes instead of a second weight plane.
      MetalBuffer input = backend.allocateBuffer(
          uint64_t{tile.rows} * shape.inputSize *
              (packedInput ? sizeof(__fp16) : sizeof(__bf16)),
          BufferStorage::Shared, "input");
      MetalBuffer exponents;
      if (packedInput)
        exponents = backend.allocateBuffer(
            uint64_t{tile.rows} * shape.inputSize / 32,
            BufferStorage::Shared, "exponents");
      MetalBuffer output = backend.allocateBuffer(
          uint64_t{tile.rows} * shape.outputSize * sizeof(__bf16),
          BufferStorage::Shared, "output");
      MetalBuffer partials = backend.allocateBuffer(
          uint64_t{16} * tile.rows * shape.outputSize * sizeof(float),
          BufferStorage::Shared, "partials");
      MetalBuffer counters = backend.allocateBuffer(
          uint64_t{columnTiles} * sizeof(uint32_t), BufferStorage::Shared,
          "counters");
      for (uint32_t splits = 1; splits <= 16; ++splits) {
        if (shape.inputSize / GGUF_STAGED_STEP / splits == 0) continue;
        // Whole splits per group partition; uneven splits are allowed but the
        // policy only takes divisors.
        if ((shape.inputSize / GGUF_STAGED_STEP) % splits) continue;
        ComputeDispatch dispatch;
        dispatch.pipelineName = name;
        const MetalBuffer &plane1 = image.plane1 ? image.plane1 : image.meta;
        dispatch.buffers = {
            {0, input},  {1, image.plane0}, {2, packedInput ? exponents : plane1},
            {3, image.meta}, {4, output}, {5, partials}, {6, counters},
            {7, output}};
        for (uint32_t spread = 0; spread <= 1; ++spread) {
          GgufDecodeParams params{shape.inputSize, splits, shape.outputSize, 0, spread};
          dispatch.bytes = {{8, &params, sizeof(params)}};
          dispatch.threadgroups = {columnTiles, splits, 1};
          dispatch.threadsPerThreadgroup = {GGUF_STAGED_THREADS, 1, 1};
          for (uint32_t warmup = 0; warmup < 2; ++warmup)
            static_cast<void>(backend.submit(dispatch));
          std::vector<double> samples;
          for (uint32_t repeat = 0; repeat < 9; ++repeat)
            samples.push_back(backend.submit(dispatch).gpuSeconds);
          const double seconds = median(samples);
          std::cout << shape.label << ' ' << name << " splits=" << splits
                    << " spread=" << spread
                    << " ms=" << seconds * 1e3
                    << " GB/s=" << double(image.bytes) / seconds / 1e9 << '\n';
        }
      }
    }
  }
  // The fused three-segment projections: one image per segment, one split
  // count for the whole dispatch, grid over every segment's column tiles.
  for (const FusedShape &fusedShape : fused) {
    if (!filter.empty() && std::string_view(fusedShape.label).find(filter) == std::string_view::npos)
      continue;
    uint32_t totalCols = 0;
    Image images[3]{};
    uint64_t fusedBytes = 0;
    for (uint32_t s = 0; s < 3; ++s) {
      if (!fusedShape.cols[s]) continue;
      images[s] = allocateImage(backend,
                                {fusedShape.label, fusedShape.cols[s],
                                 fusedShape.inputSize, fusedShape.formatId},
                                std::string(fusedShape.label) + ".seg" +
                                    std::to_string(s));
      fusedBytes += images[s].bytes;
      totalCols += fusedShape.cols[s];
    }
    // A two-segment shape still binds three image sets; the empty segment's
    // zero columns keep its weight planes unread.
    for (uint32_t s = 0; s < 3; ++s)
      if (!images[s].plane0) images[s] = images[0];
    for (const auto &tile : tiles) {
      char name[64];
      std::snprintf(name, sizeof(name), "gguf_decode_fused_m%u%s", tile.rows,
                    capabilities.appleGpuFamily >= 10 ? "_n" : "");
      MetalBuffer input = backend.allocateBuffer(
          uint64_t{tile.rows} * fusedShape.inputSize * sizeof(__bf16),
          BufferStorage::Shared, "input");
      MetalBuffer output = backend.allocateBuffer(
          uint64_t{tile.rows} * totalCols * sizeof(__bf16),
          BufferStorage::Shared, "output");
      MetalBuffer partials = backend.allocateBuffer(
          uint64_t{8} * tile.rows * totalCols * sizeof(float),
          BufferStorage::Shared, "partials");
      MetalBuffer counters = backend.allocateBuffer(
          uint64_t{totalCols / GGUF_TILE_COLUMNS} * sizeof(uint32_t),
          BufferStorage::Shared, "counters");
      for (uint32_t splits = 1; splits <= 8; ++splits) {
        if ((fusedShape.inputSize / GGUF_STAGED_STEP) % splits) continue;
        ComputeDispatch dispatch;
        dispatch.pipelineName = name;
        dispatch.buffers = {
            {0, input},
            {1, images[0].plane0}, {2, images[0].plane1 ? images[0].plane1 : images[0].meta}, {3, images[0].meta},
            {4, images[1].plane0}, {5, images[1].plane1 ? images[1].plane1 : images[1].meta}, {6, images[1].meta},
            {7, images[2].plane0}, {8, images[2].plane1 ? images[2].plane1 : images[2].meta}, {9, images[2].meta},
            {10, output}, {11, partials}, {12, counters}};
        GgufDecodeFusedParams params{fusedShape.inputSize, splits, totalCols,
                                     {fusedShape.cols[0], fusedShape.cols[1], fusedShape.cols[2]},
                                     {fusedShape.formatId, fusedShape.formatId, fusedShape.formatId},
                                     {0, fusedShape.cols[0], fusedShape.cols[0] + fusedShape.cols[1]}, 1};
        dispatch.bytes = {{13, &params, sizeof(params)}};
        dispatch.threadgroups = {totalCols / GGUF_TILE_COLUMNS, splits, 1};
        dispatch.threadsPerThreadgroup = {GGUF_STAGED_THREADS, 1, 1};
        for (uint32_t warmup = 0; warmup < 2; ++warmup)
          static_cast<void>(backend.submit(dispatch));
        std::vector<double> samples;
        for (uint32_t repeat = 0; repeat < 9; ++repeat)
          samples.push_back(backend.submit(dispatch).gpuSeconds);
        const double seconds = median(samples);
        std::cout << fusedShape.label << ' ' << name << " splits=" << splits
                  << " ms=" << seconds * 1e3
                  << " GB/s=" << double(fusedBytes) / seconds / 1e9 << '\n';
      }
    }
  }
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc < 2 || argc > 3) {
      std::cerr << "usage: gguf_decode_sweep <metallib> [label-filter]\n";
      return 2;
    }
    try {
      run(argv[1], argc == 3 ? argv[2] : "");
    } catch (const std::exception &error) {
      std::cerr << "FAIL: " << error.what() << '\n';
      return 1;
    }
  }
  return 0;
}
