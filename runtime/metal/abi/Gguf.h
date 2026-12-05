#pragma once

// GGUF quantized projection parameters and tile geometry shared by host
// dispatch code and Metal kernels: the staged tiles of
// kernels/shared/gguf_linear.metal and kernels/shared/moe_gguf.metal, and the
// Apple9 register tile of kernels/decode/linear_gguf_sgmatrix.metal.
#include "metal/abi/QuantFormat.h"
#include "metal/abi/Sampling.h"

// Vocabulary: a group is 32 inputs (the image's quantization unit), a span 64
// (Table16's); a plane tile is QUANT_TILE_ROWS rows of the weight image, a
// column tile the GGUF_TILE_COLUMNS output columns of one threadgroup (grid.x
// counts column tiles), and an expert tile the grouped rows of one MoE expert.
#define GGUF_TILE_COLUMNS 64u
// Decode tile of the staged kernels, which also runs prefill chunks of up to
// 32 rows (64 on Apple10): two simdgroups, each staging its own
// GGUF_STAGED_COLUMNS columns GGUF_STAGED_STEP inputs at a time over 8, 16,
// 32 or 64 rows.
#define GGUF_STAGED_COLUMNS 32u
#define GGUF_STAGED_STEP 32u
#define GGUF_STAGED_THREADS (GGUF_TILE_COLUMNS / GGUF_STAGED_COLUMNS * 32u)
// The one-simdgroup gate/up tile: each lane stages its own column.
#define GGUF_GATE_UP_THREADS 32u
// Prefill tile of the staged kernels: GGUF_PREFILL_SIMDGROUPS simdgroups of
// GGUF_PREFILL_SIMDGROUP_ROWS rows share one stage of GGUF_PREFILL_STEP
// inputs of the tile's columns, which all threads dequantize.
#define GGUF_PREFILL_SIMDGROUP_ROWS 32u
#define GGUF_PREFILL_SIMDGROUPS 4u
#define GGUF_PREFILL_STEP 64u
#define GGUF_PREFILL_ROWS (GGUF_PREFILL_SIMDGROUP_ROWS * GGUF_PREFILL_SIMDGROUPS)
#define GGUF_PREFILL_THREADS (GGUF_PREFILL_SIMDGROUPS * 32u)
// Apple9 register tile: four simdgroups of GGUF_REGISTER_COLUMNS columns.
#define GGUF_REGISTER_COLUMNS 16u
#define GGUF_REGISTER_THREADS (GGUF_TILE_COLUMNS / GGUF_REGISTER_COLUMNS * 32u)

// The register tile's activations, Table16 (kernels/common/gguf_sgmatrix.h):
// per eight-row tile of `width` inputs, the X^T table of width * 8 bfloat,
// then the fp32 chain seeds [width / 16][8 rows] and sums [width / 32][8
// rows]. Each 64-input span holds these values, seeds and sums per tile.
#define GGUF_TABLE16_SPAN_INPUTS 64u
#define GGUF_TABLE16_SPAN_VALUES 512u
#define GGUF_TABLE16_SPAN_SEEDS 32u
#define GGUF_TABLE16_SPAN_SUMS 16u
inline constexpr uint64_t table16_sums32_offset(uint32_t width) { return uint64_t(width) / 16 * 8; }
inline constexpr uint64_t table16_sums_per_tile(uint32_t width) {
  return table16_sums32_offset(width) + uint64_t(width) / 32 * 8;
}

// Prefill tiles: the grid covers whole GGUF_PREFILL_ROWS-row tiles of the
// chunk; the simdgroups of the last tile whose rows start past `rows` skip
// their matmuls.
struct GgufPrefillParams {
  uint32_t input_size;  // K
  uint32_t rows;        // rows of the chunk
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column of this segment
};
static_assert(sizeof(GgufPrefillParams) == 16, "GGUF prefill parameters are 20 bytes on both sides");
// The residual prefill kernels over a view of the leading inputs of wider weight rows
// (gguf_prefill_<format>_r_leading_inputs): each row of the planes holds plane_input_size inputs, of which the
// projection reads the first prefill.input_size.
struct GgufPrefillLeadingParams {
  GgufPrefillParams prefill;
  uint32_t plane_input_size;
};
static_assert(sizeof(GgufPrefillLeadingParams) == 20,
              "GGUF leading-input prefill parameters are 20 bytes on both sides");

// Int8-activation prefill tile (kernels/prefill/gguf_prefill_int8.metal),
// opt-in under RICHENGINE_PREFILL_FAST_INT8: gguf_prefill_int8_quantize
// writes each 64-input group of each chunk row as int8 codes and a float2
// (scale, scale * sum of the codes); gguf_prefill_int8_<format>_<a|r|g>
// multiplies them by the weight codes in int8 and folds each group's affine
// correction in fp32. A tile is a column tile of
// GGUF_PREFILL_INT8_SIMDGROUPS simdgroups of 32 columns by
// GGUF_PREFILL_INT8_ROWS rows. The formats are the MLX affine weights whose
// codes fit int8: af4, af5, af6 and af8 at group 64 and af4g128, af5g128,
// af6g128 and af8g128 at group 128; af8's codes run 0..255 and enter the
// matmul as code - 128, its effective bias z + 128 s.
#define GGUF_PREFILL_INT8_GROUP 64u
#define GGUF_PREFILL_INT8_SIMDGROUPS (GGUF_TILE_COLUMNS / 32u)
#define GGUF_PREFILL_INT8_ROWS 32u
#define GGUF_PREFILL_INT8_THREADS (GGUF_PREFILL_INT8_SIMDGROUPS * 32u)
// Threadgroups take this many row tiles down a column tile before the next
// column tile, so the column tile's weights stream once per 16 row tiles
// while those tiles' activations stay cached.
#define GGUF_PREFILL_INT8_WALK 16u
// gguf_prefill_int8_quantize: one simdgroup per (row, group), this many per
// threadgroup; grid (group blocks, rows). Four — the file's cooperative
// tensors cap a threadgroup at 128 under shader validation.
#define GGUF_PREFILL_INT8_QUANTIZE_SIMDGROUPS 4u
struct GgufPrefillInt8QuantizeParams {
  uint32_t input_size;    // K
  uint32_t rows;          // rows of the chunk
  uint32_t storage_rows;  // row stride of the scales
};
static_assert(sizeof(GgufPrefillInt8QuantizeParams) == 12,
              "int8 prefill quantize parameters are 12 bytes on both sides");
// gguf_prefill_int8_<format>_<e>: grid (GGUF_PREFILL_INT8_WALK, ceil(tiles /
// GGUF_PREFILL_INT8_WALK)), the walk of GGUF_PREFILL_INT8_WALK row tiles down
// each column tile.
struct GgufPrefillInt8Params {
  uint32_t input_size;        // K
  uint32_t rows;              // rows of the chunk
  uint32_t storage_rows;      // row stride of the scales
  uint32_t out_stride;        // columns of a destination row
  uint32_t out_offset;        // first destination column of the segment
  uint32_t plane_input_size;  // inputs a row of the planes holds (Projection::leadingInputs), K for none
  uint32_t column_tiles;      // the segment's tiles of GGUF_TILE_COLUMNS columns
};
static_assert(sizeof(GgufPrefillInt8Params) == 28, "int8 prefill parameters are 28 bytes on both sides");
// The formats whose segments run the int8 prefill kernels: the private AF
// id ranges but AF4P, whose packed-manifest plane order differs.
inline constexpr bool gguf_prefill_int8_format(uint32_t format) {
  return (format >= GGUF_FMT_AF4 && format <= GGUF_FMT_AF8G128) ||
         (format >= GGUF_FMT_AF2 && format <= GGUF_FMT_AF3G128);
}

// Decode tiles of both families (the register tile on Apple9, the staged
// tile elsewhere and for prefill chunks of up to 32 rows — 64 on Apple10):
// one tensor per dispatch, over the dispatch's tiles (grid.x) and K
// partitions (grid.y).
struct GgufDecodeParams {
  uint32_t input_size;  // K
  uint32_t splits;      // K partitions; 1 = no cross-threadgroup reduction
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column of the tensor
  uint32_t spread;      // staged tile: 1 = each column tile starts its K walk at its own step, 0 = lockstep
};
static_assert(sizeof(GgufDecodeParams) == 20, "GGUF decode parameters are 20 bytes on both sides");

// Direct packed-int4 Q4_0 decode (kernels/shared/gguf_i4b.metal). Weights are
// K-major packed signed nibbles with adjacent output columns in one byte and
// fp16 scales per 32 inputs, both planes row-pitched by `weight_rows` (the
// image's padded row count). The dispatch contract otherwise mirrors the
// staged decode's, including split partials and counters.
struct GgufI4bDecodeParams {
  uint32_t input_size;   // K
  uint32_t splits;       // K partitions; 1 = no cross-threadgroup reduction
  uint32_t out_stride;   // columns of a destination row
  uint32_t out_offset;   // first destination column of the tensor
  uint32_t spread;       // kept for dispatch-shape parity; the direct walk is lockstep
  uint32_t weight_rows;  // padded output rows backing the K-major planes
  uint32_t sum_rows;     // row stride of the oQ-i4b activation group sums; unused by Q4_0 i4b
};
static_assert(sizeof(GgufI4bDecodeParams) == 28, "i4b decode parameters are 28 bytes on both sides");

// Direct packed-int4 prefill: one threadgroup per 16-row by 64-column tile.
struct GgufI4bPrefillParams {
  uint32_t input_size;   // K
  uint32_t rows;         // live rows of the chunk
  uint32_t storage_rows; // row stride/storage of input and output
  uint32_t out_stride;   // columns of a destination row
  uint32_t out_offset;   // first destination column of the segment
  uint32_t weight_rows;  // padded output rows backing the K-major planes
  uint32_t sum_rows;     // row stride of the oQ-i4b activation group sums; unused by Q4_0 i4b
};
static_assert(sizeof(GgufI4bPrefillParams) == 28, "i4b prefill parameters are 28 bytes on both sides");

// Per-64-input activation sums of the exact affine oQ-i4b correction path.
struct GgufOqi4SumParams {
  uint32_t input_size;    // K
  uint32_t rows;          // live rows
  uint32_t storage_rows;  // padded row storage
};
static_assert(sizeof(GgufOqi4SumParams) == 12, "oQ-i4b sum parameters are 12 bytes on both sides");

// The fused greedy head (gguf_decode_sg_*_l*_amax): the decode's parameters
// plus the fused argmax's lane semantics, one payload for the kernel.
struct GgufHeadArgmaxParams {
  GgufDecodeParams decode;
  HeadArgmaxParams head;
};
static_assert(sizeof(GgufHeadArgmaxParams) ==
                  52 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "GGUF head argmax parameters differ across the ABI");

// Same fused greedy head over a direct oQ-i4b plane: the base head payload
// plus the padded K-major weight-row pitch and activation-sum row stride.
struct GgufOqi4HeadParams {
  GgufHeadArgmaxParams head;
  uint32_t weight_rows;
  uint32_t sum_rows;
};
static_assert(sizeof(GgufOqi4HeadParams) ==
                  60 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "oQ-i4b head argmax parameters differ across the ABI");

// Decode of a fused projection: up to three column segments of any formats in
// one dispatch, tiles in segment order.
struct GgufDecodeFusedParams {
  uint32_t input_size;  // K
  uint32_t splits;      // K partitions of every segment
  uint32_t out_stride;  // columns of a destination row
  uint32_t cols[3];     // columns per segment; 0 past the last
  uint32_t fmt[3];      // GGUF_FMT_* per segment
  uint32_t offset[3];   // first destination column per segment
  uint32_t spread;      // as GgufDecodeParams', each segment's tiles from their index in it
};
static_assert(sizeof(GgufDecodeFusedParams) == 52, "GGUF fused decode parameters are 52 bytes on both sides");

// The score head's single-dispatch gather (gguf_decode_score_*): `columns`
// names the wanted output columns of a `lanes`-lane batch (a lane's input
// row is row lane * lane_rows of the packed input and its logits row the
// same row of the packed destination). The fused variant's norm_eps is its
// in-kernel RMS norm's epsilon.
struct GgufScoreParams {
  uint32_t input_size;  // K
  uint32_t out_stride;  // columns of a destination row
  uint32_t lane_rows;   // packed rows between lanes (the verify stride)
  uint32_t lanes;       // live input/output rows
  uint32_t columns;     // entries of the columns buffer
  float norm_eps;
};
static_assert(sizeof(GgufScoreParams) == 24, "GGUF score parameters are 24 bytes on both sides");

struct GgufEmbedParams {
  uint32_t rows;
  uint32_t vocabulary;
  uint32_t hidden;
};
static_assert(sizeof(GgufEmbedParams) == 12, "GGUF embedding parameters are 12 bytes on both sides");
// The formats whose native token rows the embedding kernels gather
// (kernels/shared/embedding.metal, gguf_embed_<kQuantFormats name>): every
// format llama-quantize gives a token table by default, and Prism's PQ2_0.
// Q5_0 appears in llama.cpp's Qwen4 PLE tables but has no projection tile
// here. The native row gather supports it through one embedding-only id;
// ggml type 6 maps there only in GgufTargetLoader::pleTableRows.
#define GGUF_FMT_Q50_EMBED 250u
inline constexpr bool gguf_embedding_format(uint32_t format) {
  return format == GGUF_FMT_Q4K || format == GGUF_FMT_Q5K || format == GGUF_FMT_Q6K || format == GGUF_FMT_Q3K ||
         format == GGUF_FMT_Q2K || format == GGUF_FMT_Q80 || format == GGUF_FMT_Q40 || format == GGUF_FMT_Q41 ||
         format == GGUF_FMT_IQ4XS || format == GGUF_FMT_IQ4NL || format == GGUF_FMT_IQ3S || format == GGUF_FMT_PQ20 ||
         format == GGUF_FMT_Q50_EMBED;
}
// The oQ (oMLX) formats whose native token rows the gathers read
// (gguf_embed_af*): the whole private AF id range but AF4P's packed
// manifest, which is not a token-table layout.
inline constexpr bool oq_embedding_format(uint32_t format) {
  return (format >= GGUF_FMT_AF4 && format <= GGUF_FMT_AF8G128) || format == GGUF_FMT_AF2 ||
         format == GGUF_FMT_AF3 || format == GGUF_FMT_AF2G128 || format == GGUF_FMT_AF3G128;
}

// Prism ML's input rotation (kernels/shared/gguf_rotation.metal): weights
// stored for rotated inputs multiply H (D x), H the normalized Walsh-Hadamard
// transform of every block of GGUF_ROTATION_BLOCK inputs and D their int8
// signs (+1 or -1); an embedding row stored rotated gathers as D (H r).
// One threadgroup of GGUF_ROTATION_THREADS threads per block and row.
#define GGUF_ROTATION_BLOCK 1024u
#define GGUF_ROTATION_THREADS 256u
struct GgufRotationParams {
  uint32_t width; // a multiple of GGUF_ROTATION_BLOCK
};
static_assert(sizeof(GgufRotationParams) == 4, "GGUF rotation parameters are 4 bytes on both sides");

// fp32 projection of a GGUF float tensor (kernels/shared/gguf_float.metal):
// out[r][out_offset + n] = sum_k x[r][k] * W[n][k] for rows r < rows, W the
// fp32 weights as stored ([output_size][input_size]).
struct GgufFloatParams {
  uint32_t rows;
  uint32_t input_size;  // K, a multiple of 8
  uint32_t output_size; // N, a multiple of 8
  uint32_t out_stride;  // columns of a destination row
  uint32_t out_offset;  // first destination column
};
static_assert(sizeof(GgufFloatParams) == 20, "GGUF float parameters are 20 bytes on both sides");

// Two independent same-input float projections in one flattened width-8/16
// tile grid (gguf_float_pair_*): output0's tiles first, then output1's. The
// per-projection scalar parameters are reconstructed in the kernel, so each
// column keeps the unpaired kernel's arithmetic and reduction order exactly.
struct GgufFloatPairParams {
  uint32_t rows;
  uint32_t input_size;
  uint32_t output_size[2];
  uint32_t out_stride[2];
  uint32_t out_offset[2];
  uint32_t tile_cols[2];  // 8 or 16, matching each projection's unpaired geometry
};
static_assert(sizeof(GgufFloatPairParams) == 40, "GGUF float pair parameters are 40 bytes on both sides");
