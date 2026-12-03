// Test-only entry points expose the production dequantizer before matmul/output rounding.
#pragma clang fp reassociate(off)
#include "metal/abi/Gguf.h"
#include "metal/kernels/common/gguf_staged_tile.h"

#define DEQUANT_TEST(F, name) \
kernel void gguf_test_dequant_##name(device uchar *w0 [[buffer(0)]], \
    device uchar *w1 [[buffer(1)]], device uchar *meta [[buffer(2)]], \
    device half *output [[buffer(3)]], constant GgufDecodeParams &p [[buffer(4)]], \
    uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) { \
  threadgroup half stage[32 * 32]; \
  threadgroup half2 lut[256]; \
  quant_pair_table<F>(lut, lane, 32); \
  const uint groups = p.input_size / 32, row = tid / groups, g = tid % groups; \
  const ulong tile = row / QUANT_TILE_ROWS; const uint col = row % QUANT_TILE_ROWS; \
  dequant32<F>(F::load(gguf_code_at<F>(w0, tile, col, g, groups), w1 + quant_tile_index(row, g, groups) * F::P1), \
               gguf_meta_at<F>(meta, w1, tile, col, g / F::MetaGroups, groups / F::MetaGroups), g % F::MetaGroups, lut, stage + lane * 32); \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  for (uint i = 0; i < 32; ++i) output[ulong(tid) * 32 + i] = stage[lane * 32 + i]; \
}

QUANT_FORMATS(DEQUANT_TEST)
// The native FP4-E2M1 unpack decode of the MXFP4 image (Apple GPU family 10).
DEQUANT_TEST(FmtMXFP4N, mxfp4n)
#undef DEQUANT_TEST
