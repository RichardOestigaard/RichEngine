#pragma once

// Plans the images (model/GgufImageLayout.hpp) of a Qwen3.8 (qwen35)
// or Qwen3.6 MoE (qwen35moe) target read straight from a llama.cpp GGUF,
// or a dense (llama), LFM2 (lfm2) or LFM2-MoE (lfm2moe) one, from
// its metadata alone: section offsets, the header and descriptor bytes, and
// the source rows each tensor section is written from
// (model/GgufPreparation.hpp). A 3-D expert tensor is one quantized tensor of
// experts * N rows.

#include <cstdint>
#include <string>
#include <vector>

#include "model/GgufFile.hpp"
#include "model/TargetLayout.hpp"

namespace richengine::model::gguf {

struct TargetGeometry {
  uint32_t layers = 0;
  uint32_t hiddenSize = 0;
  uint32_t vocabularySize = 0;
  uint32_t intermediateSize = 0; // dense FFN
  uint32_t gdnKeyHeads = 0;
  uint32_t gdnValueHeads = 0;
  uint32_t gdnHeadDimension = 0;
  uint32_t convolutionDimension = 0;
  uint32_t attentionWidth = 0;
  uint32_t attentionKvHeads = 0;
  uint32_t attentionHeadDimension = 0;
  // The rotated dimension pairs of each attention head and their RoPE base.
  uint32_t rotaryPairs = 0;
  float rotaryTheta = 0.0F;
  uint32_t fullAttentionPeriod = 0;
  // A sparse MoE FFN (qwen35moe, lfm2moe) when experts is set; the shared
  // expert has the routed experts' intermediate width when present.
  uint32_t experts = 0;
  uint32_t expertsPerToken = 0;
  uint32_t expertIntermediateSize = 0;
  // A MoE target's leading dense-FFN layers (lfm2moe's
  // leading_dense_block_count; 0 means every layer is MoE).
  uint32_t leadingDenseLayers = 0;
  // Whether the MoE blocks carry a shared expert (the qwen35moe shexp
  // tensors); lfm2moe has none — it routes sigmoid probabilities with a
  // per-expert selection bias (exp_probs_b) instead.
  bool sharedExpert = true;
  // A mask-typed attention schedule (LFM2, LFM3) when set: bit `layer` is a
  // full-attention layer. Zero keeps the fullAttentionPeriod schedule.
  LayerMask attentionMask = 0;
  // LFM3's global layers within the attention mask: bit `layer` is a
  // global (theta-1e6 partial rotary) attention layer; the remaining
  // attention layers are sliding-window local ones.
  uint64_t globalAttentionMask = 0;
  // The conv kernel's taps (the GDN's 4 when zero; LFM2's conv_L_cache 3,
  // LFM3's 7).
  uint32_t convolutionTaps = 0;
  // LFM3's alt (global) layers' RoPE base — its GGUF states the global
  // layers' theta under rope.freq_base and the sliding layers' under
  // rope.freq_base_swa, where a single-schedule target's layers share
  // rotaryTheta — and the sliding layers' window.
  float altRotaryTheta = 0.0F;
  uint32_t slidingWindowTokens = 0;
  // LFM3's per-head gate projection's padded row count (0 elsewhere); its
  // attn_gate tensor is a few rows inside one quantized tile.
  uint32_t attentionGateRows = 0;
  // LFM3's layers carry a post norm after the mixer and one after the FFN,
  // beside the pre norms every target states.
  bool sandwichNorm = false;
  // The RMS norms' epsilon (1e-6, or LFM2's norm_eps 1e-5).
  float rmsEpsilon = 1e-6F;
  // The q*k softmax scale (Granite's attention.scale); zero selects the
  // head dimension's default.
  float attentionScale = 0.0F;
  // Whether the packed query rows interleave a gate row each (the hybrid
  // families) and whether the q/k heads carry RMS norms (absent in the
  // dense target).
  bool attentionQueryGate = true;
  bool attentionQkNorm = true;
  // qwen4exp: hyper-connections of hyperConnections streams and hyperRank
  // low rank; the QSA indexer of indexerTopBlocks blocks of
  // indexerBlockTokens tokens (the indexerHeads fields above also serve it);
  // and the PLE n-gram embedding feeding pleLayer.
  uint32_t hyperConnections = 0;
  uint32_t hyperRank = 0;
  uint32_t indexerTopBlocks = 0;
  uint32_t packedExpertWidth = 0;
  uint32_t pleLayer = 0;
  uint32_t pleNgram = 0;
  uint32_t pleHeadsPerNgram = 0;
  uint32_t pleHeadDimension = 0;
  uint32_t pleConvolutionTaps = 0;
  [[nodiscard]] uint64_t streamWidth() const noexcept {
    return uint64_t{hyperConnections} * hiddenSize;
  }
  [[nodiscard]] uint32_t pleHeads() const noexcept {
    return (pleNgram - 1) * pleHeadsPerNgram;
  }
  [[nodiscard]] uint64_t pleWidth() const noexcept {
    return uint64_t{pleHeads()} * pleHeadDimension;
  }
  // maxwell-moe: the MBSA indexer projections (query of indexerHeads heads,
  // the shared key of one, each indexerHeadDimension wide) and their
  // per-head norms after the mixer's output projection; the manifold-
  // constrained hyper-connection modules before the attention and FFN
  // blocks, each a [mhcMixWidth][mhcStreams*hiddenSize] fp32 mapping the
  // GGUF keeps BF16 (hc_attn_fn, hc_ffn_fn) plus the F32 scale triple and
  // base vector (hc_*_scale [3], hc_*_base [mhcMixWidth]); and the head
  // image's HC head (output_hc_*).
  uint32_t indexerHeads = 0;
  uint32_t indexerHeadDimension = 0;
  uint32_t mhcMixWidth = 0;
  uint32_t mhcStreams = 0;
  bool mhcHead = false;
  // maxwell-moe's MBSA routing geometry and mHC mixing, validated against
  // the metadata; the image's bytes do not depend on them.
  uint32_t indexerBlockTokens = 0;
  uint32_t indexerPrefixBlocks = 0;
  uint32_t indexerLocalBlocks = 0;
  uint32_t indexerRemoteBlocks = 0;
  uint32_t mhcSinkhornIterations = 0;
  // The MoE block's per-expert selection bias (exp_probs_b), which
  // maxwell-moe carries beside its shared expert — lfm2moe's bias implies
  // no shared expert instead.
  bool expertBias = false;
  // A shared expert of a width other than the routed experts' (maxwell's
  // 1024 against their 512); zero keeps sharedExpert's default.
  uint32_t sharedIntermediateSize = 0;
  // Whether the LM head shares the token embedding (LFM2 ties them).
  bool tiedOutput = false;
  // maxwell-moe's internal MTP blocks, blk.layers .. blk.layers+mtpLayers-1
  // (nextn_predict_layers); they are not part of the target's layer images —
  // planMtpImage plans the first as the MTP draft's weights.
  uint32_t mtpLayers = 0;
  // nemotron_h_moe's additions, all zero on every other arch: the blocks
  // are MoE sub-layers where moeMask's bit is set, attention where
  // attentionMask's is, and Mamba-2 mixers elsewhere — a block carries
  // exactly one sub-layer. The Mamba-2 geometry: mambaHeads heads of
  // mambaHeadDimension values over an mambaStateSize state, mambaGroups
  // shared B/C groups, a mambaInnerSize gate, mambaTimeStepRank dt rows
  // and the ssm_in projection's padded storage rows.
  LayerMask moeMask = 0;
  uint32_t mambaHeads = 0;
  uint32_t mambaHeadDimension = 0;
  uint32_t mambaGroups = 0;
  uint32_t mambaStateSize = 0;
  uint32_t mambaInnerSize = 0;
  uint32_t mambaTimeStepRank = 0;
  uint32_t mambaInputRows = 0;
  // nemotron_h_moe's routed-expert scaling factor (expert_weights_scale)
  // and, Bolt's LatentMoE only, the latent width its routed experts read
  // and write (moe_latent_size) — zero where the experts span the full
  // hidden size. Bolt's per-layer expert counts and widths live in the
  // tensor shapes alone; experts and expertIntermediateSize stay the
  // maximums.
  float expertWeightsScale = 0.0F;
  uint32_t moeLatentSize = 0;
  // Opt-in SSD expert streaming: nemotron_h_moe LatentMoE routed expert
  // tensors are planned as metadata-only descriptors, not resident planes.
  bool streamExperts = false;
  // The general.architecture a GGUF of this target declares; empty keeps
  // the Qwen families' names.
  std::string arch;
  [[nodiscard]] bool isFullAttentionLayer(uint32_t layer) const noexcept {
    if (attentionMask) return (attentionMask >> layer) & 1;
    return (layer + 1) % fullAttentionPeriod == 0;
  }
  // nemotron_h_moe's MoE sub-layers (zero moeMask elsewhere).
  [[nodiscard]] bool isMoeLayer(uint32_t layer) const noexcept {
    return (moeMask >> layer) & 1;
  }
  // LFM3's global layers inside its attention mask (zero elsewhere).
  [[nodiscard]] bool isGlobalAttentionLayer(uint32_t layer) const noexcept {
    return layer < 64 && (globalAttentionMask >> layer) & 1;
  }
  [[nodiscard]] bool sparseMoe() const noexcept { return experts != 0; }
  // The general.architecture of a GGUF of this target.
  [[nodiscard]] std::string architecture() const {
    return arch.empty() ? (sparseMoe() ? "qwen35moe" : "qwen35") : arch;
  }
};

// The order of a tensor's rows in the image. Rows below `from` keep their
// order; from there on, blocks of headRows rows are value heads, which
// llama.cpp stores tiled (value head of its key head * keyHeads + key head)
// and richengine groups by key head (key head * valueHeadsPerKey + value head).
// A rotaryInterleaved row order instead deinterleaves each headRows block:
// a "llama" GGUF stores a rotated head's rows as rope pairs (HF dimension j
// in stored row 2j, j + headRows/2 in 2j + 1); the image keeps HF order, so
// image row headRows*h + j reads stored row headRows*h + 2*(j % half) +
// (j >= half).
struct RowOrder {
  uint64_t from = UINT64_MAX; // UINT64_MAX: rows as stored
  uint32_t headRows = 0;
  uint32_t keyHeads = 0;
  uint32_t valueHeadsPerKey = 0;
  bool rotaryInterleaved = false;
};

// Rows [0, rows) of one source tensor in image order.
struct TensorRows {
  std::string name;
  uint32_t type = 0;   // ggml type
  uint64_t offset = 0; // in the file's tensor data
  uint64_t rows = 0;
  uint64_t rowBytes = 0;
  RowOrder order{};
  // The split-GGUF part this tensor is read from; null uses the image
  // writer's primary source, preserving single-file images.
  const WeightSource *file = nullptr;
  // First source row of this run (0 normally), used to take one expert's
  // rows from an expert-major tensor.
  uint64_t first = 0;
  // A run of zero rows rather than file bytes (expert-row padding).
  bool zeros = false;
};

// Header and descriptor bytes.
struct Fill {
  uint64_t offset = 0;
  std::vector<uint8_t> bytes;
};
// How a copy writes each value: as stored, narrowed from F32 to the bf16
// value it equals exactly (rows the kernels read as bf16), or widened from
// BF16 to the F32 value it equals (rows the kernels read as F32).
enum class Conversion : uint8_t {
  None,
  NarrowToBfloat16,
  WidenToFloat32,
  // F16 -> F32, exact: the qwen4exp PLE convolution ships F16 while the
  // kernels read fp32 taps.
  WidenF16ToFloat32,
  // F32 -> bf16 by rounding, not exactness: LFM2's shortconv taps ship F32
  // in the QAD GGUFs, whose distilled values need not narrow exactly.
  RoundToBfloat16
};
// Rows written back to back, each value converted as `conversion` says.
struct Copy {
  uint64_t destination = 0;
  TensorRows source;
  Conversion conversion = Conversion::None;
};
// Quantized rows repacked into the planes of their format; the rows of the
// sources in order, then zero rows up to `rows`.
struct Repack {
  uint32_t format = 0; // GGUF_FMT_*
  uint64_t rows = 0;
  uint64_t columns = 0;
  uint64_t plane0 = 0, plane1 = 0, meta = 0; // image offsets; plane1 when the format has one
  // Alternate RICHENGINE_DECODE_I4B Q4_0 planes (K-major signed int4 plus fp16 scales).
  bool i4b = false;
  // NVFP4's tensor-global fp32 scale (the sibling `.scale` tensor llama.cpp
  // multiplies the matmul's output by), also written into the descriptor.
  float scale = 1.0f;
  std::vector<TensorRows> sources;
};
struct Image {
  std::string name; // layer-N.bin, head.bin, embedding.bin
  std::string magic; // kGgufImageMagic
  uint32_t layer = 0;
  uint32_t type = 0;
  uint64_t bytes = 0;
  std::vector<Fill> fills;
  std::vector<Copy> copies;
  std::vector<Repack> repacks;
};

// The layers' images, then the head's and the embedding's. Checks the
// architecture, the geometry the metadata declares, its rotary embedding and
// norms included, and each tensor's shape; throws GgufError naming every
// missing tensor and every tensor of a type this build cannot load.
[[nodiscard]] std::vector<Image> planImages(const GgufFile &file, const TargetGeometry &geometry);

// The maxwell-moe MTP block's image (blk.layers, "mtp.bin"), in
// loadMaxwellMtpWeights' read order: the nextn norms and eh projection, the
// dense layer's attention, its mHC modules and sigmoid MoE, the HC head and
// the layer output norm. Throws GgufError for a target without an MTP
// block.
[[nodiscard]] Image planMtpImage(const GgufFile &file, const TargetGeometry &geometry);

} // namespace richengine::model::gguf
