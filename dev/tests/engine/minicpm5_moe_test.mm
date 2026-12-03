// Synthetic MiniCPM5-MoE readiness checks. No checkpoint is downloaded:
// the planner runs against a quantization resolver alone, and the Metal
// fixtures use generated rows. The QKV check proves the checkpoint's
// per-head [query|gate] row order against the packed stride-2 kernel.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "TestChecks.hpp"
#include "model/AffineTarget.hpp"
#include "model/MiniCpm5Moe.hpp"
#include "model/ModelRegistry.hpp"
#include "ops/MoE.hpp"

#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace richengine;
using model::TargetLayout;
using test::require;

uint16_t bf16(float value) {
  return static_cast<uint16_t>(std::bit_cast<uint32_t>(value) >> 16);
}

float f32(uint16_t value) {
  return std::bit_cast<float>(uint32_t{value} << 16);
}

void registration() {
  const auto *arch = model::findTargetArch("minicpm5_moe");
  require(arch && arch->loadTarget && arch->affineHooks &&
              arch->affineHooks->planImages &&
              arch->affineHooks->validateConfiguration,
          "target arch registration incomplete");
  const auto *family = model::findModelFamily("MiniCPM5-15B-A2.5B");
  require(family && family->modelType == "minicpm5_moe" &&
              family->makeDescriptor && family->draftLayout,
          "family registration incomplete");
  const auto descriptor =
      family->makeDescriptor(std::string(family->name));
  const TargetLayout &target = descriptor.target;
  require(target.layers == 28 && target.hiddenSize == 2048 &&
              target.vocabularySize == 130560 &&
              target.packedFullWidth == 8704 &&
              target.attentionWidth == 4096 &&
              target.attentionQueryHeads == 32 &&
              target.attentionKvHeads == 2 &&
              target.attentionHeadDimension == 128 &&
              target.attentionQueryStride == 2 &&
              !target.attentionQkNorm && target.rotaryPairs == 64 &&
              target.attentionCore == kv::Core::Kv2Group16D128,
          "attention geometry mismatch");
  require(target.denseLayers == 1 && !target.isMoeLayer(0) &&
              target.isMoeLayer(1) && target.isMoeLayer(27) &&
              target.intermediateSize == 8192 && target.experts == 160 &&
              target.expertsPerToken == 16 &&
              target.expertIntermediateSize == 512 &&
              target.sharedIntermediateSize == 512 &&
              target.moeSharedExpert &&
              target.moeSharedExpertUnitWeight &&
              !target.moeUngatedExperts && target.moeRoutedScale == 3.66F,
          "mixed MoE geometry mismatch");
  const auto &draft = descriptor.draft;
  require(draft.kind == model::DraftKind::DSpark && draft.layers == 5 &&
              draft.qkvSize == 4608 && draft.attentionSize == 4096 &&
              draft.intermediateSize == 8192 && draft.kvHeads == 2 &&
              draft.attentionHeadDimension == 128 &&
              draft.markovRank == 256 && draft.blockSize == 7 &&
              draft.headCore == ops::DraftHeadCore::Q32K2D128 &&
              draft.contextCore == ops::DraftContextCore::Plain2048,
          "DSpark draft geometry mismatch");
  require(descriptor.valid(), "descriptor invalid");
}

void planner() {
  const auto *arch = model::findTargetArch("minicpm5_moe");
  const TargetLayout target = model::minicpm5MoeTargetLayout();
  const model::QuantResolver resolve =
      [](std::string_view module) -> std::optional<model::affine::QuantSpec> {
        // The router, correction bias, embedding and LM head are plain
        // floating-point tensors in the released checkpoint.
        if (module == "model.embed_tokens" || module == "lm_head" ||
            module.ends_with(".mlp.gate"))
          return std::nullopt;
        return model::affine::QuantSpec{4, 128, "affine"};
      };
  const std::vector<model::affine::Image> images =
      arch->affineHooks->planImages(nullptr, target, resolve);
  require(images.size() == target.layers + 2, "image count mismatch");
  const auto hasInput = [](const model::affine::Image &image,
                           const std::string &name) {
    for (const auto &section : image.sections) {
      if (section.input.name == name) return true;
      for (const auto &part : section.parts)
        for (const auto &field : part.fields)
          if (field.name == name) return true;
    }
    return false;
  };
  const auto &dense = images[0];
  const std::string densePrefix = "model.layers.0.";
  require(hasInput(dense, densePrefix + "mlp.gate_proj.weight") &&
              hasInput(dense, densePrefix + "mlp.up_proj.weight") &&
              hasInput(dense, densePrefix + "mlp.down_proj.weight") &&
              !hasInput(dense, densePrefix + "mlp.switch_mlp.gate_proj.weight"),
          "layer zero is not the dense FFN image");
  const auto &moe = images[1];
  const std::string moePrefix = "model.layers.1.";
  require(hasInput(moe, moePrefix + "mlp.gate.weight") &&
              hasInput(moe, moePrefix + "mlp.gate.e_score_correction_bias") &&
              hasInput(moe, moePrefix + "mlp.switch_mlp.gate_proj.weight") &&
              hasInput(moe, moePrefix + "mlp.switch_mlp.up_proj.weight") &&
              hasInput(moe, moePrefix + "mlp.switch_mlp.down_proj.weight") &&
              hasInput(moe, moePrefix + "mlp.shared_experts.gate_proj.weight") &&
              hasInput(moe, moePrefix + "mlp.shared_experts.up_proj.weight") &&
              hasInput(moe, moePrefix + "mlp.shared_experts.down_proj.weight"),
          "layer one is not the MiniCPM5 MoE image");
  bool sawQkv = false;
  for (const auto &section : moe.sections) {
    if (section.rows == target.packedFullWidth &&
        section.columns == target.hiddenSize && section.parts.size() == 3) {
      sawQkv = true;
      require(section.parts[0].rows == 8192 &&
                  section.parts[1].rows == 256 &&
                  section.parts[2].rows == 256,
              "fused q/gate plus KV row plan mismatch");
    }
  }
  require(sawQkv, "fused QKV section missing");
  require(dense.sections.size() == 7 && moe.sections.size() == 12,
          "layer section order/count no longer matches the loader contract");
  require(moe.sections[4].rows == model::kQ4StorageN &&
              moe.sections[4].parts.size() == 1 &&
              moe.sections[4].parts[0].rows == target.experts,
          "router float section does not carry 160 logical rows");
  require(moe.sections[5].kind == model::affine::SectionKind::Oq &&
              moe.sections[5].rows == 1 &&
              moe.sections[5].columns == target.experts &&
              moe.sections[5].parts.size() == 1 &&
              moe.sections[5].parts[0].unquantized,
          "correction bias is not an oQ float segment");
  for (uint32_t section = 6; section <= 8; ++section)
    require(moe.sections[section].experts == target.experts,
            "routed expert slab lost its expert dimension");
  for (uint32_t section = 9; section <= 11; ++section) {
    const uint32_t rows = section == 11 ? target.hiddenSize
                                        : target.expertIntermediateSize;
    require(moe.sections[section].experts == 1 &&
                moe.sections[section].rows == rows,
            "shared expert slab geometry mismatch");
  }
  require(images[target.layers].name == "head.bin" &&
              images[target.layers + 1].name == "embedding.bin",
          "head/embedding image order mismatch");
}

void moeShape() {
  const ops::MoeShape shape{2048, 160, 16, 512, ops::WeightLayout::Block32,
                            GGUF_FMT_AF4, true, false, true, 512, 3.66F};
  require(shape.valid() && !shape.usesDenseSharedExpert(),
          "unit-weight gated shared expert rejected or misclassified");
  require(ops::MoE::decodePlan(shape, 1, 8, {ops::MoeExpertTile::M8})
                  .workspace()
                  .sharedInputBytes == 0,
          "grouped shared expert allocated dense-pass scratch");
  const ops::MoeShape nemotron{2048, 128, 8, 768,
                               ops::WeightLayout::Block32, GGUF_FMT_Q80,
                               true, true, true, 1024, 2.5F};
  require(nemotron.valid() && nemotron.usesDenseSharedExpert() &&
              ops::MoE::decodePlan(nemotron, 1, 8, {ops::MoeExpertTile::M8})
                      .workspace()
                      .sharedInputBytes != 0,
          "Nemotron dense shared-expert behavior regressed");
}

id<MTLBuffer> buffer(id<MTLDevice> device, uint64_t bytes) {
  id<MTLBuffer> result =
      [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!result) throw std::runtime_error("Metal buffer allocation failed");
  std::memset(result.contents, 0, bytes);
  return result;
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device,
                                     id<MTLLibrary> library,
                                     const char *name) {
  id<MTLFunction> function = [library newFunctionWithName:
      [NSString stringWithUTF8String:name]];
  if (!function) throw std::runtime_error(std::string("missing kernel ") + name);
  NSError *error = nil;
  id<MTLComputePipelineState> result =
      [device newComputePipelineStateWithFunction:function error:&error];
  if (!result)
    throw std::runtime_error(error.localizedDescription.UTF8String);
  return result;
}

void finish(id<MTLCommandBuffer> command) {
  [command commit];
  [command waitUntilCompleted];
  if (command.status != MTLCommandBufferStatusCompleted)
    throw std::runtime_error("Metal command failed");
}

constexpr uint32_t kRows = 2;
constexpr uint32_t qheadCount = 32;
constexpr uint32_t kvHeadCount = 2;
constexpr uint32_t dim = 128;
constexpr uint32_t packedWidth = 8704;
constexpr uint32_t stride = 32;

float queryValue(uint32_t row, uint32_t head, uint32_t d) {
  return 0.25F + 0.125F * float(head % 9) +
         0.03125F * float((d + row) % 4);
}

float gateValue(uint32_t row, uint32_t head, uint32_t d) {
  return -(0.5F + 0.0625F * float(head % 7) +
           0.03125F * float((d + row + 1) % 4));
}

float keyValue(uint32_t row, uint32_t head, uint32_t d) {
  return 0.75F - 0.125F * float(head) +
         0.03125F * float((d + row) % 4);
}

float valueValue(uint32_t row, uint32_t head, uint32_t d) {
  return -0.25F + 0.25F * float(head) +
         0.03125F * float((d + row + 2) % 4);
}

void fillQkv(id<MTLBuffer> qkv) {
  auto *out = static_cast<uint16_t *>(qkv.contents);
  for (uint32_t row = 0; row < kRows; ++row) {
    uint16_t *base = out + uint64_t{row} * packedWidth;
    for (uint32_t head = 0; head < qheadCount; ++head)
      for (uint32_t d = 0; d < dim; ++d) {
        base[head * 256 + d] = bf16(queryValue(row, head, d));
        base[head * 256 + dim + d] = bf16(gateValue(row, head, d));
      }
    for (uint32_t head = 0; head < kvHeadCount; ++head)
      for (uint32_t d = 0; d < dim; ++d) {
        base[8192 + head * dim + d] = bf16(keyValue(row, head, d));
        base[8192 + kvHeadCount * dim + head * dim + d] =
            bf16(valueValue(row, head, d));
      }
  }
}

void fillRope(id<MTLBuffer> cosine, id<MTLBuffer> sine) {
  auto *co = static_cast<float *>(cosine.contents);
  auto *si = static_cast<float *>(sine.contents);
  for (uint32_t row = 0; row < kRows; ++row)
    for (uint32_t pair = 0; pair < 64; ++pair) {
      // Row zero is identity; row one is a quarter turn.
      co[row * 64 + pair] = row == 0 ? 1.0F : 0.0F;
      si[row * 64 + pair] = row == 0 ? 0.0F : 1.0F;
    }
}

uint64_t queryOutputIndex(uint32_t row, uint32_t head, uint32_t d) {
  constexpr uint32_t group = qheadCount / kvHeadCount;
  const uint32_t kv = head / group;
  const uint32_t local = head % group;
  return ((uint64_t{kv} * stride + row) * group + local) * dim + d;
}

void expectRotated(const uint16_t *actual, uint32_t row, uint32_t head,
                   bool query, const char *label) {
  for (uint32_t d = 0; d < dim; ++d) {
    const float source = query ? queryValue(row, head, d)
                               : keyValue(row, head, d);
    const uint32_t pair = d % 64;
    const bool upper = d >= 64;
    const float first = query ? queryValue(row, head, pair)
                              : keyValue(row, head, pair);
    const float second = query ? queryValue(row, head, pair + 64)
                               : keyValue(row, head, pair + 64);
    const float expected =
        row == 0 ? source
        : upper  ? first
                 : -second;
    const uint64_t at = query ? queryOutputIndex(row, head, d)
                              : (uint64_t{head} * stride + row) * dim + d;
    require(std::fabs(f32(actual[at]) - expected) < 0.002F,
            std::string(label) + " rotary/packing mismatch");
  }
}

void metalKernels(const char *libraryPath) {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  if (!device) throw std::runtime_error("Metal device unavailable");
  NSError *error = nil;
  NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:libraryPath]];
  id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
  if (!library)
    throw std::runtime_error(error.localizedDescription.UTF8String);

  id<MTLBuffer> qkv = buffer(device, uint64_t{kRows} * packedWidth * 2);
  fillQkv(qkv);
  id<MTLBuffer> ropeCos = buffer(device, 32 * 64 * sizeof(float));
  id<MTLBuffer> ropeSin = buffer(device, 32 * 64 * sizeof(float));
  fillRope(ropeCos, ropeSin);
  id<MTLBuffer> queries = buffer(device, kvHeadCount * stride * 16 * dim * 2);
  id<MTLBuffer> keys = buffer(device, kvHeadCount * stride * dim * 2);
  id<MTLBuffer> values = buffer(device, kvHeadCount * stride * dim * 2);
  id<MTLCommandQueue> queue = [device newCommandQueue];

  FullDecodeBatchParams params{1, kRows, RICHENGINE_TARGET_VERIFY_ROWS};
  // Host-selected prefill, fused-reduce and operand-table variants exist
  // under exactly the names PagedAttention.cpp derives.
  (void)pipeline(device, library, "prefill_attention_qkv_gate_k2q16d128");
  (void)pipeline(device, library, "prefill_attention_gate_k2q16d128");
  (void)pipeline(device, library, "verify_attention_reduce_gate_k2q16d128");
  (void)pipeline(device, library, "verify_attention_gate_table64_k2q16d128");
  (void)pipeline(device, library, "verify_attention_gate_table16_k2q16d128");
  (void)pipeline(device, library, "verify_attention_gate_packed_k2q16d128");
  id<MTLComputePipelineState> prepare =
      pipeline(device, library, "verify_attention_qkv_gate_k2q16d128");
  id<MTLCommandBuffer> command = [queue commandBuffer];
  id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:prepare];
  for (uint32_t index = 0; index < 8; ++index) {
    id<MTLBuffer> binding = index == 0 ? qkv
                          : index == 1 || index == 2 ? qkv
                          : index == 3 ? ropeCos
                          : index == 4 ? ropeSin
                          : index == 5 ? queries
                          : index == 6 ? keys
                                       : values;
    [encoder setBuffer:binding offset:0 atIndex:index];
  }
  [encoder setBytes:&params length:sizeof(params) atIndex:8];
  [encoder dispatchThreadgroups:MTLSizeMake(kRows * (qheadCount + kvHeadCount), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
  [encoder endEncoding];
  finish(command);

  const auto *queryOut = static_cast<const uint16_t *>(queries.contents);
  const auto *keyOut = static_cast<const uint16_t *>(keys.contents);
  for (uint32_t row = 0; row < kRows; ++row) {
    for (uint32_t head : {0U, 1U, 15U, 16U, 31U})
      expectRotated(queryOut, row, head, true, "query");
    for (uint32_t head = 0; head < kvHeadCount; ++head)
      expectRotated(keyOut, row, head, false, "key");
  }
  // V is neither rotated nor gated, and uses the [head][dim][row] chunk
  // layout the paged store consumes.
  const auto *valueOut = static_cast<const uint16_t *>(values.contents);
  for (uint32_t row = 0; row < kRows; ++row)
    for (uint32_t head = 0; head < kvHeadCount; ++head)
      for (uint32_t d : {0U, 63U, 64U, 127U}) {
        const uint64_t at =
            (uint64_t{head} * dim + d) * stride + row;
        require(std::fabs(f32(valueOut[at]) - valueValue(row, head, d)) <
                    0.002F,
                "value chunk layout mismatch");
      }

  // The prefill instantiation reads the same generated checkpoint rows and
  // writes the same chunk layouts; only its parameter block differs.
  id<MTLBuffer> prefillQueries =
      buffer(device, kvHeadCount * stride * 16 * dim * 2);
  id<MTLBuffer> prefillKeys =
      buffer(device, kvHeadCount * stride * dim * 2);
  id<MTLBuffer> prefillValues =
      buffer(device, kvHeadCount * stride * dim * 2);
  FullPrefillParams prefillParams{kRows, stride};
  id<MTLComputePipelineState> prefillPrepare =
      pipeline(device, library, "prefill_attention_qkv_gate_k2q16d128");
  command = [queue commandBuffer];
  encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:prefillPrepare];
  [encoder setBuffer:qkv offset:0 atIndex:0];
  [encoder setBuffer:qkv offset:0 atIndex:1];
  [encoder setBuffer:qkv offset:0 atIndex:2];
  [encoder setBuffer:ropeCos offset:0 atIndex:3];
  [encoder setBuffer:ropeSin offset:0 atIndex:4];
  [encoder setBuffer:prefillQueries offset:0 atIndex:5];
  [encoder setBuffer:prefillKeys offset:0 atIndex:6];
  [encoder setBuffer:prefillValues offset:0 atIndex:7];
  [encoder setBytes:&prefillParams length:sizeof(prefillParams) atIndex:8];
  [encoder dispatchThreadgroups:MTLSizeMake(kRows * (qheadCount + kvHeadCount), 1, 1)
          threadsPerThreadgroup:MTLSizeMake(dim, 1, 1)];
  [encoder endEncoding];
  finish(command);
  const auto *prefillQueryOut =
      static_cast<const uint16_t *>(prefillQueries.contents);
  const auto *prefillKeyOut =
      static_cast<const uint16_t *>(prefillKeys.contents);
  for (uint32_t row = 0; row < kRows; ++row) {
    for (uint32_t head : {0U, 1U, 15U, 16U, 31U})
      expectRotated(prefillQueryOut, row, head, true, "prefill query");
    for (uint32_t head = 0; head < kvHeadCount; ++head)
      expectRotated(prefillKeyOut, row, head, false, "prefill key");
  }

  // The separate output gate consumes the same packed rows and sigmoids the
  // second half of each head's 256-element block.
  id<MTLBuffer> hidden = buffer(device, kRows * qheadCount * dim * 2);
  id<MTLComputePipelineState> gate =
      pipeline(device, library, "verify_attention_gate_k2q16d128");
  command = [queue commandBuffer];
  encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:gate];
  [encoder setBuffer:qkv offset:0 atIndex:0];
  [encoder setBuffer:queries offset:0 atIndex:1];
  [encoder setBuffer:hidden offset:0 atIndex:2];
  [encoder setBytes:&params length:sizeof(params) atIndex:3];
  [encoder dispatchThreads:MTLSizeMake(kRows * qheadCount * dim, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  [encoder endEncoding];
  finish(command);
  const auto *hiddenOut = static_cast<const uint16_t *>(hidden.contents);
  for (uint32_t row = 0; row < kRows; ++row)
    for (uint32_t head : {0U, 1U, 15U, 16U, 31U})
      for (uint32_t d : {0U, 63U, 64U, 127U}) {
        const float sigmoid =
            1.0F / (1.0F + std::exp(-gateValue(row, head, d)));
        const float attention = f32(queryOut[queryOutputIndex(row, head, d)]);
        const uint64_t at =
            (uint64_t{row} * qheadCount + head) * dim + d;
        require(std::fabs(f32(hiddenOut[at]) - attention * sigmoid) < 0.01F,
                "attention output gate mismatch");
      }
}

} // namespace

int main(int argc, const char *argv[]) {
  if (argc != 2) {
    std::cerr << "usage: minicpm5-moe <richengine.metallib>\n";
    return 2;
  }
  try {
    registration();
    planner();
    moeShape();
    metalKernels(argv[1]);
    std::cout << "PASS MiniCPM5-MoE synthetic\n";
  } catch (const std::exception &error) {
    std::cerr << "FAIL MiniCPM5-MoE: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
