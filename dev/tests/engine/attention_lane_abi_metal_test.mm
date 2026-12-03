#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr uint32_t Width = RICHENGINE_MAXIMUM_BATCH_WIDTH;

struct KernelAbi {
  const char *name;
  uint32_t tableBase;
  uint32_t activeTables;
  std::vector<uint32_t> payloadIndices;
};

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

id<MTLLibrary> loadLibrary(id<MTLDevice> device, const char *path) {
  NSError *error = nil;
  NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
  id<MTLLibrary> library = [device newLibraryWithURL:url error:&error];
  if (!library)
    throw std::runtime_error(error.localizedDescription.UTF8String);
  return library;
}

bool hasBufferArgument(MTLComputePipelineReflection *reflection,
                       uint32_t index) {
  for (id<MTLBinding> binding in reflection.bindings)
    if (binding.type == MTLBindingTypeBuffer && binding.index == index)
      return true;
  return false;
}

bool check(id<MTLDevice> device, id<MTLLibrary> library, const KernelAbi &abi,
           bool optional = false) {
  id<MTLFunction> function = [library
      newFunctionWithName:[NSString stringWithUTF8String:abi.name]];
  if (!function) {
    if (optional)
      return false;
    throw std::runtime_error(std::string("missing kernel ") + abi.name);
  }
  NSError *error = nil;
  MTLComputePipelineReflection *reflection = nil;
  id<MTLComputePipelineState> pipeline =
      [device newComputePipelineStateWithFunction:function
                                          options:MTLPipelineOptionBindingInfo
                                       reflection:&reflection
                                            error:&error];
  if (!pipeline)
    throw std::runtime_error(std::string(abi.name) + ": " +
                             error.localizedDescription.UTF8String);
  for (uint32_t lane = 0; lane < abi.activeTables; ++lane) {
    const uint32_t index = abi.tableBase + lane;
    require(hasBufferArgument(reflection, index),
            std::string(abi.name) + " lost page table argument " +
                std::to_string(index));
  }
  for (const uint32_t index : abi.payloadIndices)
    require(hasBufferArgument(reflection, index),
            std::string(abi.name) + " places a payload at the width-4 index; expected buffer " +
                std::to_string(index));
  return true;
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: attention-lane-abi METALLIB");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    require(device != nil, "Metal device unavailable");
    id<MTLLibrary> library = loadLibrary(device, argv[1]);
    const uint32_t treeTables = std::min<uint32_t>(Width, 4);
    uint32_t checked = 0;
    const std::vector<KernelAbi> required{
        // Dense chain verify: tables then per-lane parameters.
        {"verify_attention_q8_split", 3, Width, {3 + Width}},
        // LFM3's windowed chain verify: the window follows the parameters.
        {"verify_attention_q8_split_swa_k4q4d128", 3, Width,
         {3 + Width, 4 + Width}},
        // Ornith's kv4/g4 Duo split and the qwen3_6moe kv2/g8 M2 split.
        {"verify_attention_q8_split_kv4_g4_duo", 3, Width,
         {3 + Width, 4 + Width}},
        {"verify_attention_q8_split_kv2_g8_duo", 3, Width,
         {3 + Width, 4 + Width}},
        // Tree verify binds all physical tables but intentionally uses only
        // the first half; masks and parameters still move behind the full ABI.
        {"verify_tree_attention_q8_split_hd128_m2", 3, treeTables,
         {3 + Width, 4 + Width}},
        {"verify_tree_attention_q8_split_k2q16d128", 3, treeTables,
         {3 + Width, 4 + Width}},
        {"verify_tree_attention_q8_split_swa_k4q4d128", 3, treeTables,
         {3 + Width, 4 + Width, 5 + Width}},
        {"verify_tree_attention_q8_split_kv4_g4_duo", 3, treeTables,
         {3 + Width, 4 + Width, 5 + Width}},
        // Sparse verify already used the width-native order: block lists,
        // counts, then lane parameters.
        {"verify_attention_q8_sparse_k4q4d128", 3, Width,
         {3 + Width, 4 + Width, 5 + Width}},
    };
    for (const KernelAbi &abi : required)
      checked += check(device, library, abi) ? 1 : 0;

    // FP8 kernels are conditional on the toolchain's native e4m3 support.
    const std::vector<KernelAbi> fp8{
        {"verify_attention_fp8_split_m8", 3, Width, {3 + Width}},
        {"verify_attention_fp8_split_swa_k4q4d128_m8", 3, Width,
         {3 + Width, 4 + Width}},
        {"verify_attention_fp8_store", 2, Width, {2 + Width}},
    };
    uint32_t fp8Checked = 0;
    for (const KernelAbi &abi : fp8)
      fp8Checked += check(device, library, abi, true) ? 1 : 0;
    checked += fp8Checked;
    std::cout << "attention lane ABI: width=" << Width << " checked=" << checked
              << " fp8=" << fp8Checked << " PASS\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "attention lane ABI: FAIL: " << error.what() << '\n';
    return 1;
  }
}
