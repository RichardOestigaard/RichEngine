#include "metal/abi/Gguf.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/QuantTables.h"

template <uint Hidden, bool Tiled>
inline void q4_embedding_impl(device const uint *tokens,
                              device const uchar *weights,
                              device const bfloat *scales,
                              device const bfloat *biases,
                              device bfloat *output,
                              constant Q4EmbeddingParams &params, uint index,
                              uint grid_size, float scale = 1.0f) {
  constexpr uint QuantGroups = Hidden / 64;
  // Two plane layouts exist. Safetensors-sourced installs store the
  // checkpoint's quantized rows as found: codes [vocab][Hidden/2] bytes,
  // scales and biases [vocab][QuantGroups] elements (Tiled=false). Packed
  // installs reorder every plane into 256-row tiles of group units — codes
  // [vocab/256][QuantGroups][256][32] bytes, scales and biases
  // [vocab/256][QuantGroups][256] elements — so a tied head can read them
  // as a projection (writeQuantizedStep, install/pack.py).
  constexpr uint TileRows = 256;
  uint elements = params.rows * Hidden;
  for (uint element = index; element < elements; element += grid_size) {
    uint row = element / Hidden;
    uint dim = element % Hidden;
    uint raw_token = tokens[row];
    // Runtime validates every token. Keep the bounds guard local to the
    // storage table so a malformed direct operator call cannot read past it.
    uint token = raw_token < params.vocabulary_size ? raw_token : 0;
    const ulong tile =
        Tiled ? (ulong(token / TileRows) * QuantGroups + dim / 64) *
                        TileRows +
                    token % TileRows
              : ulong(token) * QuantGroups + dim / 64;
    uchar packed = weights[tile * 32 + (dim % 64) / 2];
    float quantized = float((packed >> ((dim & 1) * 4)) & 15);
    ulong parameter = tile;
    output[element] = bfloat(
        (quantized * float(scales[parameter]) + float(biases[parameter])) *
        scale);
  }
}

#define Q4_EMBEDDING_ENTRY(Name, Hidden)                                      \
  kernel void Name(                                                          \
      device const uint *tokens [[buffer(0)]],                               \
      device const uchar *weights [[buffer(1)]],                             \
      device const bfloat *scales [[buffer(2)]],                             \
      device const bfloat *biases [[buffer(3)]],                             \
      device bfloat *output [[buffer(4)]],                                   \
      constant Q4EmbeddingParams &params [[buffer(5)]],                      \
      uint index [[thread_position_in_grid]],                                \
      uint grid_size [[threads_per_grid]]) {                                 \
    q4_embedding_impl<Hidden, false>(tokens, weights, scales, biases,        \
                                     output, params, index, grid_size);      \
  }

Q4_EMBEDDING_ENTRY(embedding_q4_h5120, 5120)
Q4_EMBEDDING_ENTRY(embedding_q4_h4096, 4096)
Q4_EMBEDDING_ENTRY(embedding_q4_h2048, 2048)
Q4_EMBEDDING_ENTRY(embedding_q4_h2816, 2816)
#undef Q4_EMBEDDING_ENTRY

// The tiled variants of the same gathers for packed-install tables.
#define Q4_EMBEDDING_TILED_ENTRY(Name, Hidden)                               \
  kernel void Name(                                                          \
      device const uint *tokens [[buffer(0)]],                               \
      device const uchar *weights [[buffer(1)]],                             \
      device const bfloat *scales [[buffer(2)]],                             \
      device const bfloat *biases [[buffer(3)]],                             \
      device bfloat *output [[buffer(4)]],                                   \
      constant Q4EmbeddingParams &params [[buffer(5)]],                      \
      uint index [[thread_position_in_grid]],                                \
      uint grid_size [[threads_per_grid]]) {                                 \
    q4_embedding_impl<Hidden, true>(tokens, weights, scales, biases,         \
                                    output, params, index, grid_size);       \
  }

Q4_EMBEDDING_TILED_ENTRY(embedding_q4t_h5120, 5120)
Q4_EMBEDDING_TILED_ENTRY(embedding_q4t_h4096, 4096)
Q4_EMBEDDING_TILED_ENTRY(embedding_q4t_h2048, 2048)
Q4_EMBEDDING_TILED_ENTRY(embedding_q4t_h2816, 2816)
#undef Q4_EMBEDDING_TILED_ENTRY

// Gemma 4's scaled gather: the same Q4 row times a constant (sqrt(hidden),
// bound as a float). A scale of exactly 1 reproduces embedding_q4t_h2816; the
// other h* entries never take this path.
kernel void embedding_q4_scaled_h2816(
    device const uint *tokens [[buffer(0)]],
    device const uchar *weights [[buffer(1)]],
    device const bfloat *scales [[buffer(2)]],
    device const bfloat *biases [[buffer(3)]],
    device bfloat *output [[buffer(4)]],
    constant Q4EmbeddingParams &params [[buffer(5)]],
    constant float &embedding_scale [[buffer(6)]],
    uint index [[thread_position_in_grid]],
    uint grid_size [[threads_per_grid]]) {
  q4_embedding_impl<2816, true>(tokens, weights, scales, biases, output,
                                params, index, grid_size, embedding_scale);
}

// Token gathers from native GGUF rows (ops/Embedding.cpp): a row is
// hidden / Weights blocks of Bytes bytes, each laid out as the format's ggml
// block_* at the byte offsets its struct names. Every format's value keeps the
// source order of its float operations (reassociate(off)), as the GGUF GEMMs do.

// The little-endian half at byte `at` of a block.
inline half gguf_half(device const uchar *block, uint at) {
  return as_type<half>(ushort(block[at] | (block[at + 1] << 8)));
}

// block_q4_K: half d | half dmin | uchar scales[12] | uchar qs[128], eight
// 32-weight groups with 6-bit scales and mins; block_q5_K (Fifth) holds
// uchar qh[32] before qs, a fifth bit per weight.
template <bool Fifth> struct GgufEmbedK {
  enum : uint { Weights = 256, Bytes = Fifth ? 176 : 144, D = 0, DMin = 2, Scales = 4, High = 16, Codes = Fifth ? 48 : 16 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const half d = gguf_half(block, D), dmin = gguf_half(block, DMin);
    device const uchar *sc = block + Scales; uchar m, s;
    if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; } else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
    uchar q = (block[Codes + (j / 2) * 32 + l] >> ((j % 2) * 4)) & 15;
    if (Fifth) q |= ((block[High + l] >> j) & 1) << 4;
    return bfloat(float(d) * float(s) * float(q) - float(dmin) * float(m));
  }
};
using GgufEmbedQ4K = GgufEmbedK<false>;
using GgufEmbedQ5K = GgufEmbedK<true>;
// block_q6_K: uchar ql[128] | uchar qh[64] | int8 scales[16] | half d; codes
// are 6-bit with zero point 32.
struct GgufEmbedQ6K {
  enum : uint { Weights = 256, Bytes = 210, Low = 0, High = 128, Scales = 192, D = 208, Zero = 32 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights, n = l / 128, r = l % 128, quarter = r / 32, pos = r % 32;
    const uchar lo = (block[Low + n * 64 + (quarter & 1) * 32 + pos] >> ((quarter >> 1) * 4)) & 15;
    const uchar hi = (block[High + n * 32 + pos] >> (2 * quarter)) & 3;
    const char sc = as_type<char>(block[Scales + n * 8 + 2 * quarter + pos / 16]);
    const half d = gguf_half(block, D);
    return bfloat(float(d) * float(sc) * float(int(lo | (hi << 4)) - int(Zero)));
  }
};
// block_q5_0: half d | uint32 qh | uchar qs[16]; low nibbles plus one high
// bit per weight, zero point 16.
struct GgufEmbedQ50 {
  enum : uint { Weights = 32, Bytes = 22, D = 0, High = 2, Codes = 6, Zero = 16 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const half d = gguf_half(block, D);
    const uint qh = uint(block[High]) | (uint(block[High + 1]) << 8) |
                    (uint(block[High + 2]) << 16) | (uint(block[High + 3]) << 24);
    const uint q = ((block[Codes + l / 2] >> (4 * (l & 1))) & 15) |
                   (((qh >> l) & 1) << 4);
    return bfloat(float(d) * float(int(q) - int(Zero)));
  }
};
// block_q8_0: half d | int8 qs[32].
struct GgufEmbedQ80 {
  enum : uint { Weights = 32, Bytes = 34, D = 0, Codes = 2 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const half d = gguf_half(block, D);
    return bfloat(float(d) * float(as_type<char>(block[Codes + dim % Weights])));
  }
};
// The 2-bit code of weight l of a block_q3_K or block_q2_K's qs[64]: bits 2j of qs[32n + pos] for l = 128n + 32j + pos.
inline uchar gguf_k2_code(device const uchar *qs, uint l) { return (qs[32 * (l / 128) + l % 32] >> (2 * (l % 128 / 32))) & 3; }
// block_q3_K: uchar hmask[32] | uchar qs[64] | uchar scales[12] | half d; 16-element groups with a 6-bit scale
// (offset 32), codes with zero point 4 when their hmask bit is clear.
struct GgufEmbedQ3K {
  enum : uint { Weights = 256, Bytes = 110, High = 0, Codes = 32, Scales = 96, D = 108 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights, n = l / 128, j = (l % 128) / 32, pos = l % 32, is = l / 16;
    const uchar q = gguf_k2_code(block + Codes, l), h = (block[High + pos] >> (4 * n + j)) & 1;
    const uchar sc = (is < 8 ? block[Scales + is] & 0xF : block[Scales + is - 8] >> 4) |
                     ((block[Scales + 8 + is % 4] >> (2 * (is / 4))) & 3) << 4;
    const half d = gguf_half(block, D);
    return bfloat(float(d) * float(int(sc) - 32) * float(int(q) - (h ? 0 : 4)));
  }
};
// block_q2_K: uchar scales[16] | uchar qs[64] | half d | half dmin; 16-element groups whose scale byte holds a
// 4-bit scale and min.
struct GgufEmbedQ2K {
  enum : uint { Weights = 256, Bytes = 84, Scales = 0, Codes = 16, D = 80, DMin = 82 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = gguf_k2_code(block + Codes, l), sc = block[Scales + l / 16];
    const half d = gguf_half(block, D), dmin = gguf_half(block, DMin);
    return bfloat(float(d) * float(sc & 0xF) * float(q) - float(dmin) * float(sc >> 4));
  }
};
// block_q4_0: half d | uchar qs[16], element j in the low nibble of qs[j] and j + 16 in the high one, with zero
// point 8; block_q4_1 (Min) holds half m after d, the value's offset.
template <bool Min> struct GgufEmbedQ4 {
  enum : uint { Weights = 32, Bytes = Min ? 20 : 18, D = 0, M = 2, Codes = Min ? 4 : 2 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = (block[Codes + l % 16] >> (4 * (l / 16))) & 15;
    if (Min) return bfloat(float(q) * float(gguf_half(block, D)) + float(gguf_half(block, M)));
    return bfloat(float(int(q) - 8) * float(gguf_half(block, D)));
  }
};
using GgufEmbedQ40 = GgufEmbedQ4<false>;
using GgufEmbedQ41 = GgufEmbedQ4<true>;

// block_pq2_0: half d | uchar qs[32], element l in bits 2 (l % 4) of qs[l / 4]; zero point 1.
struct GgufEmbedPQ20 {
  enum : uint { Weights = 128, Bytes = 34, D = 0, Codes = 2 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = (block[Codes + l / 4] >> (2 * (l % 4))) & 3;
    return bfloat(float(int(q) - 1) * float(gguf_half(block, D)));
  }
};
// block_iq4_nl: block_q4_0's layout, whose codes index the IQ4_NL values.
struct GgufEmbedIQ4NL {
  enum : uint { Weights = 32, Bytes = 18, D = 0, Codes = 2 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights;
    const uchar q = (block[Codes + l % 16] >> (4 * (l / 16))) & 15;
    return bfloat(float(gguf_half(block, D)) * float(kIQ4NLValues[q]));
  }
};
// block_iq4_xs: half d | ushort scales_h | uchar scales_l[4] | uchar qs[128], eight 32-weight groups of IQ4_NL codes
// with a 6-bit scale (offset 32): group j's element l in nibble l / 16 of qs[16 j + l % 16].
struct GgufEmbedIQ4XS {
  enum : uint { Weights = 256, Bytes = 136, D = 0, High = 2, Low = 4, Codes = 8 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const uint high = block[High] | (block[High + 1] << 8);
    const int ls = int((block[Low + j / 2] >> (4 * (j % 2))) & 15) | int(((high >> (2 * j)) & 3) << 4);
    const uchar q = (block[Codes + 16 * j + l % 16] >> (4 * (l / 16))) & 15;
    return bfloat(float(gguf_half(block, D)) * float(ls - 32) * float(kIQ4NLValues[q]));
  }
};
// block_iq3_s: half d | uchar qs[64] | uchar qh[8] | uchar signs[32] | uchar scales[4], eight 32-weight groups with
// a 4-bit scale s worth 1 + 2 s: group j's element l is IQ3_S grid entry qs[8 j + l / 4] (ninth index bit l / 4 of
// qh[j]) at byte l % 4, negated by bit l % 8 of signs[4 j + l / 8].
struct GgufEmbedIQ3S {
  enum : uint { Weights = 256, Bytes = 110, D = 0, Codes = 2, High = 66, Signs = 74, Scales = 106 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint j = (dim % Weights) / 32, l = dim % 32;
    const uint index = block[Codes + 8 * j + l / 4] | (((block[High + j] >> (l / 4)) & 1) << 8);
    const uint magnitude = (kIQ3SGrid[index] >> (8 * (l % 4))) & 0xFF;
    const uint s = (block[Scales + j / 2] >> (4 * (j % 2))) & 15;
    const float sign = (block[Signs + 4 * j + l / 8] >> (l % 8)) & 1 ? -1.0f : 1.0f;
    return bfloat(float(gguf_half(block, D)) * float(1 + 2 * s) * float(magnitude) * sign);
  }
};
// The oQ (oMLX) native token rows (metal/abi/QuantFormat.h's private AF
// types): per Gs-element group, Gs * Bits / 8 bytes of codes as a
// little-endian bitstream in element order — element e at bits
// [e * Bits, (e + 1) * Bits) — then the bf16 scale and bias.
// value = s * code + bias.
template <uint Bits, uint Gs> struct GgufEmbedOq {
  enum : uint { Weights = Gs, Bytes = Gs * Bits / 8 + 4, Meta = Gs * Bits / 8 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint dim) {
#pragma clang fp reassociate(off)
    const uint l = dim % Weights, o = l * Bits;
    device const uchar *q = block + (o >> 3);
    const uint code = (uint(q[0]) | uint(q[1]) << 8) >> (o & 7) & ((1u << Bits) - 1);
    const float s = float(as_type<bfloat>(ushort(block[Meta] | block[Meta + 1] << 8)));
    const float m = float(as_type<bfloat>(ushort(block[Meta + 2] | block[Meta + 3] << 8)));
    return bfloat(s * float(code) + m);
  }
};
// The fp32 rows of a table oQ leaves unquantized (QuantizedSegment::kFloat32).
struct GgufEmbedF32 {
  enum : uint { Weights = 1, Bytes = 4 };
  __attribute__((always_inline)) static bfloat value(device const uchar *block, uint) {
    return bfloat(*((device const float *)block));
  }
};
using GgufEmbedAF4 = GgufEmbedOq<4, 64>;
using GgufEmbedAF5 = GgufEmbedOq<5, 64>;
using GgufEmbedAF6 = GgufEmbedOq<6, 64>;
using GgufEmbedAF8 = GgufEmbedOq<8, 64>;
using GgufEmbedAF4G128 = GgufEmbedOq<4, 128>;
using GgufEmbedAF5G128 = GgufEmbedOq<5, 128>;
using GgufEmbedAF6G128 = GgufEmbedOq<6, 128>;
using GgufEmbedAF8G128 = GgufEmbedOq<8, 128>;
using GgufEmbedAF2 = GgufEmbedOq<2, 64>;
using GgufEmbedAF3 = GgufEmbedOq<3, 64>;
using GgufEmbedAF2G128 = GgufEmbedOq<2, 128>;
using GgufEmbedAF3G128 = GgufEmbedOq<3, 128>;
// Inlined, with each format's value, so every gather stays one function (the
// compiler otherwise keeps Q6_K's as a call).
template <class F>
__attribute__((always_inline)) inline void gguf_embedding(device const uint *tokens, device const uchar *table,
                                                         device bfloat *output, constant GgufEmbedParams &p,
                                                         uint index) {
  const uint elements = p.rows * p.hidden; if (index >= elements) return;
  const uint hidden = p.hidden;
  uint row, dim;
  if ((hidden & (hidden - 1)) == 0) {
    const uint shift = 31u - clz(hidden);
    row = index >> shift;
    dim = index & (hidden - 1);
  } else {
    row = index / hidden;
    dim = index % hidden;
  }
  uint token = tokens[row]; token = token < p.vocabulary ? token : 0;
  device const uchar *block = table + (ulong(token) * (p.hidden / F::Weights) + dim / F::Weights) * F::Bytes;
  output[index] = F::value(block, dim);
}

#define GGUF_EMBEDDING_ENTRY(Name, F) \
  kernel void Name(device const uint *tokens [[buffer(0)]], device const uchar *table [[buffer(1)]], \
                   device bfloat *output [[buffer(2)]], constant GgufEmbedParams &p [[buffer(3)]], \
                   uint index [[thread_position_in_grid]]) { \
    gguf_embedding<F>(tokens, table, output, p, index); \
  }
// One gather per gguf_embedding_format (metal/abi/Gguf.h), named by its kQuantFormats token.
GGUF_EMBEDDING_ENTRY(gguf_embed_q4k, GgufEmbedQ4K)
GGUF_EMBEDDING_ENTRY(gguf_embed_q6k, GgufEmbedQ6K)
GGUF_EMBEDDING_ENTRY(gguf_embed_q80, GgufEmbedQ80)
GGUF_EMBEDDING_ENTRY(gguf_embed_q50, GgufEmbedQ50)
GGUF_EMBEDDING_ENTRY(gguf_embed_q5k, GgufEmbedQ5K)
GGUF_EMBEDDING_ENTRY(gguf_embed_q3k, GgufEmbedQ3K)
GGUF_EMBEDDING_ENTRY(gguf_embed_q2k, GgufEmbedQ2K)
GGUF_EMBEDDING_ENTRY(gguf_embed_q40, GgufEmbedQ40)
GGUF_EMBEDDING_ENTRY(gguf_embed_q41, GgufEmbedQ41)
GGUF_EMBEDDING_ENTRY(gguf_embed_pq20, GgufEmbedPQ20)
GGUF_EMBEDDING_ENTRY(gguf_embed_iq4nl, GgufEmbedIQ4NL)
GGUF_EMBEDDING_ENTRY(gguf_embed_iq4xs, GgufEmbedIQ4XS)
GGUF_EMBEDDING_ENTRY(gguf_embed_iq3s, GgufEmbedIQ3S)
// One per oq_embedding_format (metal/abi/Gguf.h), and the f32 gather.
GGUF_EMBEDDING_ENTRY(gguf_embed_af4, GgufEmbedAF4)
GGUF_EMBEDDING_ENTRY(gguf_embed_af5, GgufEmbedAF5)
GGUF_EMBEDDING_ENTRY(gguf_embed_af6, GgufEmbedAF6)
GGUF_EMBEDDING_ENTRY(gguf_embed_af8, GgufEmbedAF8)
GGUF_EMBEDDING_ENTRY(gguf_embed_af4g128, GgufEmbedAF4G128)
GGUF_EMBEDDING_ENTRY(gguf_embed_af5g128, GgufEmbedAF5G128)
GGUF_EMBEDDING_ENTRY(gguf_embed_af6g128, GgufEmbedAF6G128)
GGUF_EMBEDDING_ENTRY(gguf_embed_af8g128, GgufEmbedAF8G128)
GGUF_EMBEDDING_ENTRY(gguf_embed_af2, GgufEmbedAF2)
GGUF_EMBEDDING_ENTRY(gguf_embed_af3, GgufEmbedAF3)
GGUF_EMBEDDING_ENTRY(gguf_embed_af2g128, GgufEmbedAF2G128)
GGUF_EMBEDDING_ENTRY(gguf_embed_af3g128, GgufEmbedAF3G128)
GGUF_EMBEDDING_ENTRY(gguf_embed_f32, GgufEmbedF32)
#undef GGUF_EMBEDDING_ENTRY

// A verify step's input tokens, params.verify_stride rows per lane (the
// draft's trained verify depth, at most RICHENGINE_TARGET_VERIFY_ROWS): the
// lane's anchor, row 0 of its draft input, then the draft's proposals, each
// clamped into the vocabulary. A row at or past the lane's live count can
// never be retained, so it repeats the anchor: identical tokens keep the
// expert routing (and so the weight traffic) of dead rows on the anchor's
// paths instead of adding their own.
kernel void verify_input_tokens(
    device const uint *draft_input [[buffer(0)]],
    device const uint *draft_tokens [[buffer(1)]],
    device uint *verify_input [[buffer(2)]],
    constant VerifyInputBatchParams &params [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
  uint batch = index / params.verify_stride;
  uint row = index % params.verify_stride;
  const uint anchor = draft_input[batch * params.draft_stride];
  uint token = row == 0 || row >= params.live_rows[batch]
                   ? anchor
                   : draft_tokens[batch * RICHENGINE_DRAFT_PROPOSAL_TOKENS +
                                  row - 1];
  verify_input[index] = min(token, params.vocabulary - 1u);
}

// The RICHENGINE_DEVICE_VERIFY_PARAMS variant: the anchor and live-row
// count come from the step pack the previous step's decode_step_pack
// wrote out of the acceptance results, so the encode needs no host
// readback. A lane takes the device fields only when the pack proves to
// be its own predecessor's — a matching nonzero request id and, unless
// device_lanes trusts it, a position and live-row count equal to the
// staged payload's. Anything else falls back to the staged values, so
// the emitted tokens are identical either way.
kernel void verify_input_tokens_dev(
    device const uint *draft_input [[buffer(0)]],
    device const uint *draft_tokens [[buffer(1)]],
    device uint *verify_input [[buffer(2)]],
    device const DecodeStepPackLane *step_pack [[buffer(3)]],
    constant VerifyInputDeviceParams &params [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
  uint batch = index / params.verify.verify_stride;
  uint row = index % params.verify.verify_stride;
  const device DecodeStepPackLane &pack = step_pack[batch];
  const bool own = pack.request_id != 0 &&
                   pack.request_id == params.request_id[batch];
  const bool proven =
      pack.position_base == params.position_base[batch] &&
      pack.live_rows == params.verify.live_rows[batch];
  const bool device_side =
      own && ((params.device_lanes & (1u << batch)) || proven);
  const uint anchor =
      device_side ? pack.anchor
                  : draft_input[batch * params.verify.draft_stride];
  const uint live =
      device_side ? pack.live_rows : params.verify.live_rows[batch];
  uint token = row == 0 || row >= live
                   ? anchor
                   : draft_tokens[batch * RICHENGINE_DRAFT_PROPOSAL_TOKENS +
                                  row - 1];
  verify_input[index] = min(token, params.verify.vocabulary - 1u);
}

// A tree-verify step's inputs, RICHENGINE_TREE_VERIFY_NODES per lane: each live
// node's token from draft_select_tree's tables, its rope position (the
// lane's base triple plus the node's depth) and the ancestor bitmask the
// attention tiles test for its visible rows. Dead rows take the mask token,
// the base position and a zero mask.
kernel void verify_input_tree_tokens(
    device const uint *tree_tokens [[buffer(0)]],
    device const uint *tree_nodes [[buffer(1)]],
    device const uint *tree_counts [[buffer(2)]],
    device uint *verify_input [[buffer(3)]],
    device uint *positions [[buffer(4)]],
    device uint *masks [[buffer(5)]],
    constant VerifyTreeInputParams &params [[buffer(6)]],
    uint index [[thread_position_in_grid]]) {
  constexpr uint Nodes = RICHENGINE_TREE_VERIFY_NODES;
  const uint batch = index / Nodes;
  const uint row = index % Nodes;
  device const uint *nodes = tree_nodes + batch * Nodes;
  const uint descriptor = nodes[row];
  const uint depth = RICHENGINE_TREE_NODE_DEPTH(descriptor);
  const bool live =
      row < tree_counts[batch] &&
      (row == 0 ||
       RICHENGINE_TREE_NODE_PARENT(descriptor) != RICHENGINE_TREE_NODE_NONE);
  const uint token = live ? tree_tokens[index] : params.mask_token;
  verify_input[index] = min(token, params.vocabulary - 1u);
  for (uint a = 0; a < 3; ++a)
    positions[index * 3 + a] = params.base[batch][a] + (live ? depth : 0u);
  uint mask = 0u;
  if (live) {
    mask = 1u << row;
    uint parent = RICHENGINE_TREE_NODE_PARENT(descriptor);
    while (parent != RICHENGINE_TREE_NODE_NONE) {
      mask |= 1u << parent;
      parent = RICHENGINE_TREE_NODE_PARENT(nodes[parent]);
    }
  }
  masks[index] = mask;
}

// The retained path's captured hidden rows, gathered from the tree's DFS row
// order into path order, which the draft context commit consumes.
kernel void tree_capture_gather(
    device const bfloat *source [[buffer(0)]],
    device const uint *retained_path [[buffer(1)]],
    device const uint *retained [[buffer(2)]],
    device bfloat *destination [[buffer(3)]],
    constant uint &width [[buffer(4)]],
    uint element [[thread_position_in_grid]]) {
  constexpr uint Nodes = RICHENGINE_TREE_VERIFY_NODES;
  constexpr uint Emitted = RICHENGINE_TARGET_VERIFY_ROWS;
  const uint lane = element / (Emitted * width);
  const uint row = (element / width) % Emitted;
  const uint dim = element % width;
  const uint source_row =
      row < retained[lane] ? retained_path[lane * Emitted + row] : 0u;
  destination[element] =
      source[(ulong(lane) * Nodes + source_row) * width + dim];
}
