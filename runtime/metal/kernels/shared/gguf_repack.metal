#pragma clang fp reassociate(off)
#include "metal/abi/GgufRepack.h"
#include <metal_stdlib>

using namespace metal;

// ---- weight preparation: native GGUF rows -> MDGG0001 planes (metal/abi/QuantFormat.h) ----
// One thread per (row n, 32-wide K group g) of a chunk the host staged in image order.
// Word w of the little-endian string of 32 slot values of `bits` bits each (1, 2, 4 or 8).
static inline uint gguf_bit_word(thread const uchar *slots, uint bits, uint w) {
  const uint per = 32 / bits;
  uint word = 0;
  for (uint i = 0; i < per; ++i) word |= uint(slots[w * per + i]) << (bits * i);
  return word;
}
static inline void gguf_store_bits(thread const uchar *slots, uint bits, device uchar *dst) {
  for (uint w = 0; w < bits; ++w) ((device uint *)dst)[w] = gguf_bit_word(slots, bits, w);
}
// 4-bit linear codes: word c holds slots 8c..8c+7, pair p at bits 4p (e0) and 16 + 4p (e1).
static inline void gguf_store_pairs(thread const uchar *slots, device uchar *dst) {
  for (uint c = 0; c < 4; ++c) {
    uint word = 0;
    for (uint i = 0; i < 8; ++i) word |= uint(slots[8 * c + i]) << ((i & 1) * 16 + 4 * (i >> 1));
    ((device uint *)dst)[c] = word;
  }
}
// 32 slot values of `bits` bits each as one contiguous bitstream (the oQ
// plane0 order): slot s at bits [s*bits, s*bits+bits), for bits that do not
// divide a word.
static inline void gguf_store_stream(thread const uchar *slots, uint bits, device uchar *dst) {
  for (uint i = 0; i < 4 * bits; ++i) dst[i] = 0;
  for (uint s = 0; s < 32; ++s) {
    const uint bit = s * bits;
    dst[bit >> 3] |= uchar(slots[s] << (bit & 7));
    if ((bit & 7) + bits > 8) dst[(bit >> 3) + 1] |= uchar(slots[s] >> (8 - (bit & 7)));
  }
}
// A group of a format that keeps its native bytes (metal/abi/QuantFormat.h): group j's plane0 and plane1 bytes of
// the block from `at0` and `at1` on, and once per block the meta unit from `atMeta`.
static inline void gguf_copy_native(device const uchar *blk, uint j, constant QuantFormat &f, uint at0, uint at1,
                                    uint atMeta, device uchar *out0, device uchar *out1, device uchar *meta) {
  for (uint i = 0; i < f.plane0_bytes; ++i) out0[i] = blk[at0 + f.plane0_bytes * j + i];
  for (uint i = 0; i < f.plane1_bytes; ++i) out1[i] = blk[at1 + f.plane1_bytes * j + i];
  if (j == 0) for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[atMeta + i];
}
kernel void gguf_repack(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                      constant GgufRepackParams &p [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  const uint G = p.input_size / 32;
  if (t >= p.rows * G) return;
  const uint n = t / G, g = t % G;
  constant QuantFormat &f = kQuantFormats[p.fmt];
  const uint b = g / f.meta_groups, j = g % f.meta_groups;   // native block b holds meta unit b
  device const uchar *blk = src + ulong(n) * p.src_row_bytes + ulong(b) * f.block_bytes;
  device uchar *out0 = dst + quant_tile_index(n, g, G) * f.plane0_bytes;
  device uchar *out1 = dst + p.dst_plane1 + quant_tile_index(n, g, G) * f.plane1_bytes;
  device uchar *meta = dst + p.dst_meta + quant_tile_index(n, b, G / f.meta_groups) * f.meta_bytes;
  uchar lo[32], hi[32];   // per slot: the (low) code and its high bits
  switch (p.fmt) {
    case GGUF_FMT_Q4K: {
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (blk[16 + (j / 2) * 32 + e] >> (4 * (j % 2))) & 15;
      gguf_store_pairs(lo, out0);
      if (j == 0) for (uint i = 0; i < 16; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q5K: {
      for (uint e = 0; e < 32; ++e) {
        lo[quant_slot(e)] = (blk[48 + (j / 2) * 32 + e] >> (4 * (j % 2))) & 15;
        hi[quant_slot(e)] = (blk[16 + e] >> j) & 1;
      }
      gguf_store_pairs(lo, out0);
      gguf_store_bits(hi, 1, out1);
      if (j == 0) for (uint i = 0; i < 16; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_IQ4XS: {
      for (uint l = 0; l < 16; ++l) { const uchar q = blk[8 + 16 * j + l]; lo[quant_slot(l)] = q & 15; lo[quant_slot(16 + l)] = q >> 4; }
      gguf_store_bits(lo, 4, out0);
      if (j == 0) for (uint i = 0; i < 8; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_Q6K: {
      const uint hb = j / 4, quarter = j % 4;
      for (uint e = 0; e < 32; ++e) {
        lo[quant_slot(e)] = (blk[64 * hb + 32 * (quarter & 1) + e] >> (4 * (quarter >> 1))) & 15;
        hi[quant_slot(e)] = (blk[128 + 32 * hb + e] >> (2 * quarter)) & 3;
      }
      gguf_store_pairs(lo, out0);
      gguf_store_bits(hi, 2, out1);
      if (j == 0) { for (uint i = 0; i < 16; ++i) meta[i] = blk[192 + i]; meta[16] = blk[208]; meta[17] = blk[209]; meta[18] = 0; meta[19] = 0; }
      break;
    }
    case GGUF_FMT_Q3K: {
      const uint hb = j / 4, jj = j % 4;
      for (uint e = 0; e < 32; ++e) {
        lo[quant_slot(e)] = (blk[32 + 32 * hb + e] >> (2 * jj)) & 3;
        hi[quant_slot(e)] = (blk[e] >> j) & 1;
      }
      gguf_store_bits(lo, 2, out0);
      gguf_store_bits(hi, 1, out1);
      if (j == 0) { meta[0] = blk[108]; meta[1] = blk[109]; meta[2] = 0; meta[3] = 0; for (uint i = 0; i < 12; ++i) meta[4 + i] = blk[96 + i]; }
      break;
    }
    case GGUF_FMT_Q80: {
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = blk[2 + e];
      gguf_store_bits(lo, 8, out0);
      meta[0] = blk[0]; meta[1] = blk[1];
      break;
    }
    case GGUF_FMT_Q2K: {   // block_q2_K {scales[16], qs[64], d, dmin}: group j is bits 2 (j % 4) of qs[32 (j / 4)..]
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (blk[16 + 32 * (j / 4) + e] >> (2 * (j % 4))) & 3;
      gguf_store_bits(lo, 2, out0);
      if (j == 0) { for (uint i = 0; i < 4; ++i) meta[i] = blk[80 + i]; for (uint i = 0; i < 16; ++i) meta[4 + i] = blk[i]; }
      break;
    }
    case GGUF_FMT_PQ20: {   // block_pq2_0 {d, qs[32]}: element e of group j is bits 2 (e % 4) of qs[8 j + e / 4]
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (blk[2 + 8 * j + e / 4] >> (2 * (e % 4))) & 3;
      gguf_store_bits(lo, 2, out0);
      if (j == 0) { meta[0] = blk[0]; meta[1] = blk[1]; }
      break;
    }
    case GGUF_FMT_Q20: {   // block_q2_0 {d, qs[16]}: same bit order as PQ2_0 within each 64-element block
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (blk[2 + 8 * j + e / 4] >> (2 * (e % 4))) & 3;
      gguf_store_bits(lo, 2, out0);
      if (j == 0) { meta[0] = blk[0]; meta[1] = blk[1]; }
      break;
    }
    case GGUF_FMT_AF4: {   // MLX affine 64-block {qs[32], scale, bias}: group j's qs[16 j], the shared meta once
      for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (blk[16 * j + e / 2] >> (4 * (e & 1))) & 15;
      gguf_store_pairs(lo, out0);
      if (j == 0) for (uint i = 0; i < 4; ++i) meta[i] = blk[32 + i];
      break;
    }
    case GGUF_FMT_AF5: case GGUF_FMT_AF6: case GGUF_FMT_AF8:
    case GGUF_FMT_AF4G128: case GGUF_FMT_AF5G128: case GGUF_FMT_AF6G128: case GGUF_FMT_AF8G128:
    case GGUF_FMT_AF2: case GGUF_FMT_AF3: case GGUF_FMT_AF2G128: case GGUF_FMT_AF3G128: {
      // oQ affine: the block's element-order bitstream of block_elements*bits/8 bytes, then the meta unit.
      const uint obits = f.plane0_bytes * 8 / 32;
      device const uchar *qs = blk + j * 4 * obits;
      for (uint e = 0; e < 32; ++e) {
        const uint bit = e * obits;
        lo[quant_slot(e)] = uchar((uint(qs[bit >> 3]) | (uint(qs[(bit >> 3) + 1]) << 8)) >> (bit & 7)) &
                            uchar((1u << obits) - 1);
      }
      gguf_store_stream(lo, obits, out0);
      if (j == 0) for (uint i = 0; i < 4; ++i) meta[i] = blk[f.block_elements * obits / 8 + i];
      break;
    }
    case GGUF_FMT_IQ4NL: case GGUF_FMT_Q40: case GGUF_FMT_Q41: case GGUF_FMT_MXFP4: {   // the meta unit, then qs[16]
      for (uint l = 0; l < 16; ++l) { const uchar q = blk[f.meta_bytes + l]; lo[quant_slot(l)] = q & 15; lo[quant_slot(16 + l)] = q >> 4; }
      if (p.fmt == GGUF_FMT_Q40 || p.fmt == GGUF_FMT_Q41) gguf_store_pairs(lo, out0); else gguf_store_bits(lo, 4, out0);
      for (uint i = 0; i < f.meta_bytes; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_NVFP4: {
      // block_nvfp4 {d[4] ue4m3, qs[32]}: sub-block s of the 64-element block
      // holds elements 16s..16s+15, byte j of its qs[s*8..] the low nibble of
      // element 16s+j and the high of 16s+j+8. Group j of the meta unit
      // (elements 32j..32j+31) reads sub-blocks 2j and 2j+1. The meta unit
      // keeps only the 4 scale bytes; the tensor scale rides plane1.
      for (uint l = 0; l < 8; ++l) {
        const uchar qa = blk[4 + 16 * j + l], qb = blk[4 + 16 * j + 8 + l];
        lo[quant_slot(l)] = qa & 15;
        lo[quant_slot(8 + l)] = qa >> 4;
        lo[quant_slot(16 + l)] = qb & 15;
        lo[quant_slot(24 + l)] = qb >> 4;
      }
      gguf_store_bits(lo, 4, out0);
      if (j == 0)
        for (uint i = 0; i < 4; ++i) meta[i] = blk[i];
      break;
    }
    case GGUF_FMT_IQ3XXS: case GGUF_FMT_IQ2XXS: case GGUF_FMT_IQ2XS:   // {d, qs[64 | 32], signs and scales[32] | scales[8]}
      gguf_copy_native(blk, j, f, 2, 66, 0, out0, out1, meta);
      break;
    case GGUF_FMT_IQ1S:   // {d, qs[32], qh[8] (16-bit)}
      gguf_copy_native(blk, j, f, 2, 34, 0, out0, out1, meta);
      break;
    case GGUF_FMT_IQ1M:   // {qs[32], qh[16], scales[8]}
      gguf_copy_native(blk, j, f, 0, 32, 48, out0, out1, meta);
      break;
    case GGUF_FMT_IQ2S: {   // {d, qs[32], signs[32], qh[8], scales[8]}: plane0 the group's qs, then its signs
      for (uint i = 0; i < 4; ++i) { out0[i] = blk[2 + 4 * j + i]; out0[4 + i] = blk[34 + 4 * j + i]; }
      out1[0] = blk[66 + j]; out1[1] = blk[74 + j];
      if (j == 0) { meta[0] = blk[0]; meta[1] = blk[1]; }
      break;
    }
    case GGUF_FMT_IQ3S:
    default: {  // IQ3_S: grid entry t covers elements 4t..4t+3 (qs[t], ninth bit t of qh); sign bit e negates element e
      device const uchar *qs = blk + 2 + 8 * j, *signs = blk + 74 + 4 * j;
      const uint qh = blk[66 + j], scale = (blk[106 + j / 2] >> (4 * (j % 2))) & 15;
      for (uint e = 0; e < 32; ++e) hi[quant_slot(e)] = (signs[e / 8] >> (e % 8)) & 1;
      const uint sign = gguf_bit_word(hi, 1, 0);
      for (uint c = 0; c < 4; ++c)
        ((device uint *)out0)[c] = uint(qs[c]) | uint(qs[4 + c]) << 8 | ((sign >> (8 * c)) & 0xFF) << 16 |
                                   ((qh >> c) & 1) << 24 | ((qh >> (4 + c)) & 1) << 25 | scale << 26;
      if (j == 0) { meta[0] = blk[0]; meta[1] = blk[1]; }
      break;
    }
  }
}

// Native Q4_0 rows -> RICHENGINE_DECODE_I4B's K-major signed-int4 planes.
// One thread handles one output-row pair of one 32-input group, so adjacent
// threads write adjacent bytes of every K row. Q4_0's fixed zero point makes
// the signed code nibble exactly q XOR 8: q - 8 in two's complement.
kernel void gguf_repack_q40_i4b(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                                constant GgufRepackI4bParams &p [[buffer(2)]],
                                uint t [[thread_position_in_grid]]) {
  const uint groups = p.input_size / 32, pairs = p.rows / 2;
  if (t >= groups * pairs) return;
  const uint g = t / pairs, pair = t - g * pairs;
  const uint row = p.first_row + 2 * pair;
  const uint global_group = p.first_column / 32 + g;
  device const uchar *block0 = src + ulong(2 * pair) * p.src_row_bytes + ulong(g) * 18;
  device const uchar *block1 = block0 + p.src_row_bytes;
  device uchar *meta = dst + p.dst_meta + (ulong(global_group) * p.output_rows + row) * 2;
  meta[0] = block0[0]; meta[1] = block0[1];
  meta[2] = block1[0]; meta[3] = block1[1];
  const ulong pitch = ulong(p.output_rows) / 2;
  device uchar *out = dst + ulong(global_group) * 32 * pitch + pair;
  for (uint e = 0; e < 32; ++e) {
    const uchar q0 = block0[2 + (e & 15)], q1 = block1[2 + (e & 15)];
    const uchar c0 = (e < 16 ? q0 & 15 : q0 >> 4) ^ uchar(8);
    const uchar c1 = (e < 16 ? q1 & 15 : q1 >> 4) ^ uchar(8);
    out[ulong(e) * pitch] = c0 | uchar(c1 << 4);
  }
}

// The same repack from a stored-planes source (model/AffineToBlock.cpp,
// metal/abi/GgufRepack.h): the codes, scales and biases of a 4-bit MLX
// affine tensor staged at 0, src_scales and src_biases, a contiguous run a
// plane. One thread per (row, 32-wide group) writes what the GGUF_FMT_AF4
// case above writes of the native block {qs[32], scale, bias} the planes
// keep as parts: group g's 16 code bytes are codes[16 j] of row n's block b,
// and group j == 0 writes the block's scale and bias as its meta unit.
kernel void gguf_repack_stored(device const uchar *src [[buffer(0)]], device uchar *dst [[buffer(1)]],
                               constant GgufRepackStoredParams &p [[buffer(2)]],
                               uint t [[thread_position_in_grid]]) {
  const uint G = p.input_size / 32;
  if (t >= p.rows * G) return;
  const uint n = t / G, g = t % G;
  constant QuantFormat &f = kQuantFormats[p.fmt];
  const uint b = g / f.meta_groups, j = g % f.meta_groups, blocks = G / f.meta_groups;
  device const uchar *codes =
      src + ulong(n) * p.codes_row_bytes + ulong(b) * (p.codes_row_bytes / blocks) + 16 * j;
  device const uchar *scales = src + p.src_scales + ulong(n) * p.meta_row_bytes + 2 * b;
  device const uchar *biases = src + p.src_biases + ulong(n) * p.meta_row_bytes + 2 * b;
  const uint r = p.first_row + n;
  device uchar *out0 = dst + quant_tile_index(r, g, G) * f.plane0_bytes;
  device uchar *meta = dst + p.dst_meta + quant_tile_index(r, b, blocks) * f.meta_bytes;
  uchar lo[32];
  for (uint e = 0; e < 32; ++e) lo[quant_slot(e)] = (codes[e / 2] >> (4 * (e & 1))) & 15;
  gguf_store_pairs(lo, out0);
  if (j == 0) {
    meta[0] = scales[0];
    meta[1] = scales[1];
    meta[2] = biases[0];
    meta[3] = biases[1];
  }
}
