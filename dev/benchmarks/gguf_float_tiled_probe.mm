// Isolated timing for contiguous-tiled GGUF BF16 projections.
#include "metal/abi/Gguf.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
struct Shape {
  uint32_t n, k, rows;
};

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library,
                                     const char *name) {
  id<MTLFunction> function = [library newFunctionWithName:@(name)];
  if (!function) throw std::runtime_error(std::string("missing kernel ") + name);
  NSError *error = nil;
  id<MTLComputePipelineState> result =
      [device newComputePipelineStateWithFunction:function error:&error];
  if (!result)
    throw std::runtime_error(error ? error.localizedDescription.UTF8String : name);
  return result;
}

void fill(id<MTLBuffer> buffer, uint32_t seed) {
  std::mt19937 rng(seed);
  auto *words = static_cast<uint16_t *>(buffer.contents);
  for (size_t i = 0; i < buffer.length / sizeof(*words); ++i) {
    const uint32_t bits = rng();
    words[i] = uint16_t((bits & 0x807f) | ((121 + ((bits >> 16) % 7)) << 7));
  }
}

double run(id<MTLCommandQueue> queue, id<MTLComputePipelineState> kernel,
           id<MTLBuffer> input, id<MTLBuffer> weights, size_t weightOffset,
           id<MTLBuffer> output, const GgufFloatParams &p, unsigned columns) {
  @autoreleasepool {
    id<MTLCommandBuffer> cmd = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [cmd computeCommandEncoder];
    [encoder setComputePipelineState:kernel];
    [encoder setBuffer:input offset:0 atIndex:0];
    [encoder setBuffer:weights offset:weightOffset atIndex:1];
    [encoder setBuffer:output offset:0 atIndex:2];
    [encoder setBytes:&p length:sizeof(p) atIndex:3];
    [encoder dispatchThreadgroups:MTLSizeMake(p.output_size / columns, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    [encoder endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(cmd.error ? cmd.error.localizedDescription.UTF8String
                                         : "Metal command failed");
    return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6;
  }
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}
}

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  @autoreleasepool {
    try {
      if (argc != 2) throw std::runtime_error("usage: tiled-probe METALLIB");
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      id<MTLCommandQueue> queue = [device newCommandQueue];
      NSError *error = nil;
      id<MTLLibrary> library =
          [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
      if (!library) throw std::runtime_error(error.localizedDescription.UTF8String);
      id<MTLComputePipelineState> generic =
          pipeline(device, library, "gguf_float_wbf16t_bf16");
      id<MTLComputePipelineState> m16 =
          pipeline(device, library, "gguf_float_wbf16t_bf16_m16");
      id<MTLComputePipelineState> w32m16 =
          pipeline(device, library, "gguf_float_wbf16t_bf16_w32m16");
      id<MTLComputePipelineState> w4m16 =
          pipeline(device, library, "gguf_float_wbf16t_bf16_w4m16");
      const std::vector<Shape> shapes{{320, 10240, 9}, {10240, 320, 9},
                                      {320, 10240, 16}, {10240, 320, 16}};
      constexpr size_t copies = 24;
      constexpr size_t repetitions = 48;
      for (const Shape shape : shapes) {
        @autoreleasepool {
          const GgufFloatParams p{shape.rows, shape.k, shape.n,
                                  shape.n + 16, 8};
          const size_t copyBytes = size_t{shape.n} * shape.k * 2;
          if (copyBytes % 256)
            throw std::runtime_error("weight copy is not binding-aligned");
          id<MTLBuffer> input = [device newBufferWithLength:size_t{shape.rows} * shape.k * 2
                                                 options:MTLResourceStorageModeShared];
          id<MTLBuffer> weights = [device newBufferWithLength:copyBytes * copies
                                                   options:MTLResourceStorageModeShared];
          id<MTLBuffer> outA = [device newBufferWithLength:size_t{shape.rows + 1} * p.out_stride * 2
                                                  options:MTLResourceStorageModeShared];
          id<MTLBuffer> outB = [device newBufferWithLength:size_t{shape.rows + 1} * p.out_stride * 2
                                                  options:MTLResourceStorageModeShared];
          if (!input || !weights || !outA || !outB)
            throw std::runtime_error("allocation failed");
          fill(input, 9187 + shape.rows);
          fill(weights, 451 + shape.n + shape.k);
          std::memset(outA.contents, 0xff, outA.length);
          std::memset(outB.contents, 0xff, outB.length);
          const bool wide = !(shape.n % 16) && shape.n >= 640;
          const bool half = !wide && shape.n <= 512 &&
                            uint64_t{shape.k} >= 8 * uint64_t{shape.n};
          id<MTLComputePipelineState> candidate =
              wide ? w32m16 : half ? w4m16 : m16;
          const unsigned columns = wide ? 32 : half ? 4 : 8;
          run(queue, generic, input, weights, 0, outA, p, 8);
          run(queue, candidate, input, weights, 0, outB, p, columns);
          size_t differences = 0;
          const auto *a = static_cast<const uint16_t *>(outA.contents);
          const auto *b = static_cast<const uint16_t *>(outB.contents);
          for (size_t i = 0; i < outA.length / 2; ++i) differences += a[i] != b[i];
          std::printf("parity rows=%u n=%u k=%u diff=%zu\n",
                      shape.rows, shape.n, shape.k, differences);
          std::vector<double> genericUs, candidateUs;
          for (size_t rep = 0; rep < repetitions; ++rep) {
            const size_t offset = (rep % copies) * copyBytes;
            if (rep & 1) {
              candidateUs.push_back(run(queue, candidate, input, weights, offset, outB, p, columns));
              genericUs.push_back(run(queue, generic, input, weights, offset, outA, p, 8));
            } else {
              genericUs.push_back(run(queue, generic, input, weights, offset, outA, p, 8));
              candidateUs.push_back(run(queue, candidate, input, weights, offset, outB, p, columns));
            }
          }
          const double gm = median(genericUs), cm = median(candidateUs);
          std::printf("timing rows=%u n=%u k=%u generic=%.2fus candidate=%.2fus ratio=%.4f\n",
                      shape.rows, shape.n, shape.k, gm, cm, cm / gm);
        }
      }
      return 0;
    } catch (const std::exception &error) {
      std::fprintf(stderr, "tiled-probe: %s\n", error.what());
      return 1;
    }
  }
}
