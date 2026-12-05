#include "PagedAttention.hpp"

#include "Env.hpp"

#include "ops/BufferExtent.hpp"
#include "ops/DevicePolicy.hpp"
#include "ops/KernelNames.hpp"
#include "ops/LaneBindings.hpp"
#include "ops/Linear.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <vector>

namespace richengine::ops {
namespace {

[[nodiscard]] constexpr uint32_t elementwiseGroups(uint64_t elements) {
  return (elements + metal::CommandGraph::kDefaultThreads - 1) /
         metal::CommandGraph::kDefaultThreads;
}

// The fewest history splits of a chunk's `tiles` query tiles: the maximum
// shared out over them (all a short history takes). RICHENGINE_PREFILL_SPLITS_MAX
// lowers the maximum — the workspace sizes to the same count, and the shader
// contract's baked bound still admits it.
[[nodiscard]] inline uint32_t sharedPrefillSplits(uint32_t tiles) {
  const uint32_t maximum = tuning().prefillSplitsMax;
  return std::clamp(maximum / tiles, 1u, maximum);
}
// The most: the maximum, nor over all the tiles more than the longest
// chunk's tiles, whose partials the prefill workspace holds (upstream
// mostSplits; the tiles-times-splits product stays within the workspace's).
[[nodiscard]] inline uint32_t mostPrefillSplits(uint32_t tiles) {
  const uint32_t ceiling =
      kv::prefillAttentionTiles(kv::kChunkedPrefillMaximumRows);
  return std::clamp(ceiling / tiles, sharedPrefillSplits(tiles),
                    tuning().prefillSplitsMax);
}
// Each query tile's history splits: one per `pagesPerSplit` pages the chunk
// reads, between the shared and the most (upstream prefillSplits, whose
// pages-per-split the fork measures near 128 on the neural accelerators);
// pagesPerSplit 0 keeps the shared splits at every history — the policy
// before the history term, which sparse, DuoAttention and windowed layouts
// keep regardless (their kernels were measured only at the shared count).
[[nodiscard]] inline uint32_t prefillSplits(uint32_t tiles, uint64_t pages,
                                            uint32_t pagesPerSplit) {
  if (!pagesPerSplit) return sharedPrefillSplits(tiles);
  return static_cast<uint32_t>(std::clamp<uint64_t>(
      pages / pagesPerSplit, sharedPrefillSplits(tiles),
      mostPrefillSplits(tiles)));
}

// Partials (bf16 on the bus) and statistics of `rows` fused rows of
// headDimension elements.
[[nodiscard]] constexpr AttentionWorkspace attentionWorkspace(uint64_t rows,
                                                              uint32_t headDimension) {
  return {rows * headDimension * 2, rows * 2 * sizeof(float)};
}

// RICHENGINE_ATTENTION_ACC16 opts the paged-attention PV accumulation into
// bfloat: the split kernels named with a trailing _a16 accumulate the
// probability-times-values product in a bfloat matmul2d destination instead
// of fp32 (paged_attention_tile.h's Accumulator). Like the q8q gate it runs
// on the Apple10+ generation only — the bfloat destination's AIR lowers
// there — and only where a compiled _a16 twin exists: the dense chain
// splits' _rP/_m8 forms and the sparse splits. The Gemma, DuoAttention,
// tree, windowed, q8q, fp8 and canvas paths keep the fp32 accumulator.
[[nodiscard]] bool attentionAcc16() {
  static const bool enabled = envFlag("RICHENGINE_ATTENTION_ACC16");
  if (!enabled) return false;
  static const bool apple10Plus = [] {
    try {
      return DevicePolicy::of(metal::probeDeviceCapabilities()).apple10Plus();
    } catch (...) {
      return false;
    }
  }();
  return apple10Plus;
}

// The kernel family's attention geometry (kv::Core, ops/PagedKv.hpp):
// headDim 256 keeps the original three layouts; headDim 128 (the dense
// target) and 64 (LFM2) run their own KV/group combinations. The family
// maker declares a layer layout's core; the probe here only validates.
using KernelLayout = kv::Core;

[[nodiscard]] constexpr uint32_t kernelLayoutHeadDim(KernelLayout layout) noexcept {
  switch (layout) {
  case KernelLayout::Kv4Group6:
  case KernelLayout::Kv4Group4:
  case KernelLayout::Kv2Group8:
  case KernelLayout::Kv2Group12H256:
  case KernelLayout::GemmaKv8H256:
    return 256;
  case KernelLayout::Kv2Group8D128:
  case KernelLayout::Kv4Group4D128:
  case KernelLayout::Kv4Group8D128:
  case KernelLayout::Kv2Group16D128:
    return 128;
  case KernelLayout::Kv8Group4D64:
  case KernelLayout::Kv8Group5D64:
    return 64;
  case KernelLayout::Kv8Group4D128:
    return 128;
  case KernelLayout::GemmaKv2H512:
    return 512;
  case KernelLayout::Unspecified:
    break;
  }
  return 0;
}

// The kernel-name suffix of a layout: the original kernels carry the KV/Group
// tag, the head-dimension variants carry the dimension tag.
[[nodiscard]] constexpr std::string_view kernelSuffix(KernelLayout layout) noexcept {
  switch (layout) {
  case KernelLayout::Kv4Group6:
    return "";
  case KernelLayout::Kv4Group4:
    return "_kv4_g4";
  case KernelLayout::Kv2Group8:
    return "_kv2_g8";
  case KernelLayout::Kv2Group8D128:
    return "_hd128";
  case KernelLayout::Kv8Group4D64:
    return "_hd64";
  case KernelLayout::Kv8Group5D64:
    return "_k8q5d64";
  case KernelLayout::Kv8Group4D128:
    return "_k8q4d128";
  case KernelLayout::Kv4Group4D128:
    return "_k4q4d128";
  case KernelLayout::Kv4Group8D128:
    return "_k4q8d128";
  case KernelLayout::Kv2Group16D128:
    return "_k2q16d128";
  case KernelLayout::GemmaKv8H256:
    return "_gemma_h256";
  case KernelLayout::GemmaKv2H512:
    return "_gemma_hd512";
  // The QSA sparse core: only the *_sparse_* splits and *_tm stores carry
  // this suffix; no dense split/gather kernel does.
  case KernelLayout::Kv2Group12H256:
    return "_kv2_g12";
  case KernelLayout::Unspecified:
    break;
  }
  return {};
}

[[nodiscard]] KernelLayout storageKernelLayout(const kv::Layout &layout) {
  if (layout.headDimension == 256) {
    switch (layout.kvHeads) {
    case 4:
      return KernelLayout::Kv4Group6;
    case 2:
      return KernelLayout::Kv2Group8;
    case 8:
      return KernelLayout::GemmaKv8H256;
    }
  } else if (layout.headDimension == 512 && layout.kvHeads == 2)
    return KernelLayout::GemmaKv2H512;
  else if (layout.headDimension == 128 && layout.kvHeads == 2)
    return KernelLayout::Kv2Group8D128;
  else if (layout.headDimension == 64 && layout.kvHeads == 8)
    return KernelLayout::Kv8Group4D64;
  else if (layout.headDimension == 128 && layout.kvHeads == 8)
    return KernelLayout::Kv8Group4D128;
  else if (layout.headDimension == 128 && layout.kvHeads == 4)
    return KernelLayout::Kv4Group4D128;
  throw std::invalid_argument("unsupported attention layout");
}

// The stores' suffix: KV4/256 stores have no query-group variants, so the
// tag derives from the page geometry alone.
[[nodiscard]] std::string_view storageSuffix(const kv::Layout &layout) {
  if (layout.headDimension == 256) {
    if (layout.kvHeads == 4) return "";
    if (layout.kvHeads == 2) return "_kv2_g8";
    if (layout.kvHeads == 8) return "_gemma_h256";
    throw std::invalid_argument("unsupported attention layout");
  }
  if (layout.headDimension == 512 && layout.kvHeads == 2) return "_gemma_hd512";
  if (layout.headDimension == 128 && layout.kvHeads == 2) return "_hd128";
  if (layout.headDimension == 64 && layout.kvHeads == 8) return "_hd64";
  if (layout.headDimension == 128 && layout.kvHeads == 8) return "_k8d128";
  if (layout.headDimension == 128 && layout.kvHeads == 4) return "_k4d128";
  throw std::invalid_argument("unsupported attention layout");
}

// The (kvHeads, headDimension, queryHeads) triple each compiled core covers.
[[nodiscard]] constexpr bool coreMatches(KernelLayout core,
                                         const kv::Layout &layout,
                                         uint32_t queryHeads) noexcept {
  switch (core) {
  case KernelLayout::Kv4Group6:
    return layout.kvHeads == 4 && layout.headDimension == 256 &&
           queryHeads == 24;
  case KernelLayout::Kv4Group4:
    return layout.kvHeads == 4 && layout.headDimension == 256 &&
           queryHeads == 16;
  case KernelLayout::Kv2Group8:
    return layout.kvHeads == 2 && layout.headDimension == 256 &&
           queryHeads == 16;
  case KernelLayout::Kv2Group8D128:
    return layout.kvHeads == 2 && layout.headDimension == 128 &&
           queryHeads == 16;
  case KernelLayout::Kv8Group4D64:
    return layout.kvHeads == 8 && layout.headDimension == 64 &&
           queryHeads == 32;
  case KernelLayout::Kv8Group5D64:
    return layout.kvHeads == 8 && layout.headDimension == 64 &&
           queryHeads == 40;
  case KernelLayout::Kv8Group4D128:
    return layout.kvHeads == 8 && layout.headDimension == 128 &&
           queryHeads == 32;
  case KernelLayout::Kv4Group4D128:
    return layout.kvHeads == 4 && layout.headDimension == 128 &&
           queryHeads == 16;
  case KernelLayout::Kv4Group8D128:
    return layout.kvHeads == 4 && layout.headDimension == 128 &&
           queryHeads == 32;
  // Nemotron 3.5's dense layers: 32 query heads over 2 KV heads of 128.
  case KernelLayout::Kv2Group16D128:
    return layout.kvHeads == 2 && layout.headDimension == 128 &&
           queryHeads == 32;
  case KernelLayout::GemmaKv8H256:
    return layout.kvHeads == 8 && layout.headDimension == 256 &&
           queryHeads == 16;
  case KernelLayout::GemmaKv2H512:
    return layout.kvHeads == 2 && layout.headDimension == 512 &&
           queryHeads == 16;
  // Qwen3.8-Flash-Next's QSA layers: 24 query heads over 2 KV heads of 256,
  // token-major values (kv::Layout::valuesTokenMajor) for the block gather.
  case KernelLayout::Kv2Group12H256:
    return layout.kvHeads == 2 && layout.headDimension == 256 &&
           queryHeads == 24;
  case KernelLayout::Unspecified:
    break;
  }
  return false;
}

[[nodiscard]] KernelLayout attentionKernelLayout(const kv::Layout &layout,
                                                 uint32_t queryHeads) {
  // The maker's declared core selects the compiled kernels; the layout's
  // geometry must carry what the core was compiled for.
  if (!coreMatches(layout.attentionCore, layout, queryHeads))
    throw std::invalid_argument(
        "declared attention core does not match the layout");
  return layout.attentionCore;
}

[[nodiscard]] const char *formatTag(kv::Format format) noexcept {
  switch (format) {
  case kv::Format::Int8:
    return "q8";
  case kv::Format::Int4:
    return "int4";
  case kv::Format::BFloat16:
    return "bf16";
  case kv::Format::Float8E4M3:
    return "fp8";
  }
  return "";
}

// The kernel of `stem` for `format` at `layout`, with the layout suffix
// before any trailing tag ("split"/"store"/"_f32" style). int8Queries
// swaps the format tag for q8q — INT8 queries against INT8 keys; the
// caller's gate keeps it off every non-INT8 or non-dense layout.
[[nodiscard]] std::string splitKernel(std::string_view stem, kv::Format format,
                                      KernelLayout layout,
                                      bool int8Queries = false) {
  return std::string(stem) + "_" +
         (int8Queries ? "q8q" : formatTag(format)) + "_split" +
         std::string(kernelSuffix(layout));
}

// The Gemma splits name their window differently from the plain layouts:
// prefill h256 exists only windowed (_split_swa_h256, window 0 = full
// causal), hd512 windowless is _split_hd512; verify's windowless Gemma
// splits carry the _gemma tag.
[[nodiscard]] std::string gemmaSplitKernel(std::string_view stem,
                                           kv::Format format,
                                           KernelLayout layout,
                                           uint32_t windowTokens) {
  const bool prefill = stem.starts_with("prefill");
  std::string kernel = std::string(stem) + "_" + formatTag(format) + "_split";
  if (layout == KernelLayout::GemmaKv8H256) {
    kernel += (windowTokens || prefill) ? "_swa_h256" : "_gemma_h256";
  } else {
    kernel += windowTokens ? "_swa_hd512_m2"
                           : (prefill ? "_hd512_m2" : "_gemma_hd512_m2");
  }
  return kernel;
}

// The split a plan dispatches: the Gemma layouts route through
// gemmaSplitKernel, every other layout through splitKernel. A tree lane's
// scratch doubles the fused rows, so the Group-8 layouts' 128-row tile
// overflows threadgroup memory and they take the two-pass _m2 variants.
// int8Queries reaches only the plain splitKernel branch — the Gemma and
// windowed (_swa) names have no q8q kernels, so the callers' gate keeps
// the flag off those layouts.
[[nodiscard]] std::string splitPipeline(std::string_view stem,
                                        const kv::Layout &layout,
                                        KernelLayout kernel,
                                        bool chainR2 = false, bool duo = false,
                                        bool int8Queries = false) {
  if (kernel == KernelLayout::GemmaKv8H256 ||
      kernel == KernelLayout::GemmaKv2H512)
    return gemmaSplitKernel(stem, layout.format, kernel, layout.windowTokens);
  // A non-Gemma windowed layer (LFM3's sliding kind) takes the
  // *_split_swa<suffix> kernels, which read the window from the trailing
  // constant — including the tree splits' buffer(9).
  std::string name =
      layout.windowTokens
          ? std::string(stem) + "_" + formatTag(layout.format) +
                "_split_swa" + std::string(kernelSuffix(kernel))
          : splitKernel(stem, layout.format, kernel, int8Queries);
  if (stem == kVerifyTreeAttention && !layout.windowTokens &&
      (kernel == KernelLayout::Kv2Group8 ||
       kernel == KernelLayout::Kv2Group8D128))
    name += "_m2";
  // The DuoAttention _duo splits (kv cores, int8/int4): a streaming KV
  // head's splits partition its sink-plus-window page range instead of
  // the full history. The tag sits between the layout/variant suffixes
  // and the _rP and _m8 tags the caller appends.
  if (duo) name += "_duo";
  // The chain tile's fused M rows at 16 verify rows cap residency at one
  // threadgroup per core; the _rP splits run the tile's P fused-row passes
  // on P threadgroups at 1/P the footprint. kv4/g6's _r2 pair measured
  // 1.06 → 0.75 ms at 4K history, 5.43 → 4.00 ms at 32K, 20.8 → 16.8 ms at
  // 131K on the q8 harness, outputs identical or within one bf16 ULP; the
  // M=128 layouts (kv2_g8, hd128) split four ways — an _r2 pair would keep
  // their ~17 KB pass scratch at one group per core. The kernels compile
  // only where the per-pass MP stays a multiple of 8 (the PV matmul), so a
  // group/passes pair the tile cannot express never gets selected. Only the
  // 16-row chain selects an _rP variant: the block-8 draft's _r2_m8 twin is
  // untested and tree verify keeps its own _m2 pass split.
  // RICHENGINE_VERIFY_SPLIT_R2_OFF restores the single-group split for a
  // model that disagrees.
  if (chainR2 && stem == kVerifyAttention &&
      (!layout.windowTokens ||
       kernel == KernelLayout::Kv4Group4D128)) {
    const uint32_t group = [kernel] {
      switch (kernel) {
      case KernelLayout::Kv4Group6:
        return 6u;
      case KernelLayout::Kv4Group4:
        return 4u;
      case KernelLayout::Kv2Group8:
      case KernelLayout::Kv2Group8D128:
        return 8u;
      case KernelLayout::Kv2Group16D128:
        return 16u;
      case KernelLayout::Kv8Group4D64:
      case KernelLayout::Kv8Group4D128:
      case KernelLayout::Kv4Group4D128:
        return 4u;
      case KernelLayout::Kv4Group8D128:
        return 8u;
      case KernelLayout::Kv8Group5D64:
        return 5u;
      default:
        return 0u;
      }
    }();
    const uint32_t fused = group * kv::kVerifyRows;
    const uint32_t passes = fused >= 256 ? 8 : fused >= 128 ? 4 : 2;
    if (group && fused % passes == 0 && (fused / passes) % 8 == 0)
      name += "_r" + std::to_string(passes);
  }
  return name;
}

[[nodiscard]] std::string storeKernel(std::string_view stem, kv::Format format,
                                      const kv::Layout &layout) {
  std::string_view suffix = storageSuffix(layout);
  // A valuesTokenMajor layout's pages take the token-major store variants.
  // The kv4/d128 TM kernels carry their query group in the name (page
  // geometry alone cannot tell Kv4Group4D128 from Kv4Group8D128), so the
  // declared core resolves it.
  if (layout.valuesTokenMajor) {
    switch (layout.attentionCore) {
    case KernelLayout::Kv4Group4D128:
      suffix = "_k4q4d128";
      break;
    case KernelLayout::Kv4Group8D128:
      suffix = "_k4q8d128";
      break;
    default:
      break;
    }
  }
  std::string kernel = std::string(stem) + "_" + formatTag(format) + "_store" +
                       std::string(suffix);
  if (layout.valuesTokenMajor) kernel += "_tm";
  return kernel;
}

// The sparse attention kernels (shared/sparse_attention.metal), which only
// the Kv2Group12H256 core compiles: stem_fmt_sparse_kv2_g12 splits and
// stem_sparse_reduce_kv2_g12 reduces. INT8 and BF16 only.
[[nodiscard]] std::string sparseSplitKernel(std::string_view stem,
                                            kv::Format format,
                                            KernelLayout layout) {
  return std::string(stem) + "_" + formatTag(format) + "_sparse" +
         std::string(kernelSuffix(layout));
}

[[nodiscard]] std::string sparseReduceKernel(std::string_view stem,
                                             KernelLayout layout) {
  return std::string(stem) + "_sparse_reduce" +
         std::string(kernelSuffix(layout));
}

// Whether the layout's core compiles sparse kernels and its pages hold
// values the gather can read: token-major, INT8 or BF16.
void requireSparseLayout(const kv::Layout &layout, KernelLayout kernel) {
  if (kernel != KernelLayout::Kv2Group12H256 &&
      kernel != KernelLayout::Kv2Group8 &&
      kernel != KernelLayout::Kv4Group4D128 &&
      kernel != KernelLayout::Kv4Group8D128)
    throw std::invalid_argument("no sparse attention kernel for layout");
  if (!layout.valuesTokenMajor)
    throw std::invalid_argument("sparse attention requires token-major values");
  if (layout.format != kv::Format::Int8 &&
      layout.format != kv::Format::BFloat16)
    throw std::invalid_argument("sparse attention requires int8 or bf16 pages");
}

[[nodiscard]] std::string reduceKernel(std::string_view stem,
                                       KernelLayout layout, bool duo = false) {
  return std::string(stem) + std::string(kernelSuffix(layout)) +
         (duo ? "_duo" : "");
}

// Whether the layout's core compiles DuoAttention kernels: the kv cores,
// on int8 or packed-int4 pages, without a sliding window or block
// lists of its own.
void requireDuoLayout(const kv::Layout &layout, KernelLayout kernel) {
  if (kernel != KernelLayout::Kv4Group6 && kernel != KernelLayout::Kv4Group4 &&
      kernel != KernelLayout::Kv2Group8)
    throw std::invalid_argument("no duo attention kernel for layout");
  if (layout.format != kv::Format::Int8 && layout.format != kv::Format::Int4)
    throw std::invalid_argument("duo attention requires int8 or int4 pages");
  if (layout.windowTokens)
    throw std::invalid_argument("duo attention has no windowed kernels");
}

[[nodiscard]] std::string gateKernel(std::string_view stem, bool queryGate,
                                     KernelLayout layout,
                                     std::string_view tableTag = {},
                                     bool headGate = false) {
  std::string kernel(stem);
  // LFM3's head-wise gate: a per-head scalar buffer, not the packed [q|gate]
  // rows of the query-gate targets.
  kernel += headGate ? "_headgate" : queryGate ? "_gate" : "_gather";
  kernel += tableTag;
  kernel += kernelSuffix(layout);
  return kernel;
}

// The QKV-prepare kernel of a layout. Most cores encode one fixed query
// packing, so their base names need no gate bit. Kv2Group16D128 serves both
// Nemotron's ungated NoPE rows and MiniCPM5-MoE's gated rotary rows; the
// latter's kernels carry `_gate` before the core suffix.
[[nodiscard]] std::string qkvProjectionKernel(std::string_view stem,
                                               KernelLayout layout,
                                               bool queryGate) {
  if (queryGate && layout == KernelLayout::Kv2Group16D128)
    return std::string(stem) + "_gate" + std::string(kernelSuffix(layout));
  return std::string(stem) + std::string(kernelSuffix(layout));
}

// The variant of `kernel` whose q/k norms are F32 (_f32), bf16 otherwise.
[[nodiscard]] std::string qkNormKernel(std::string kernel, const NormWeights &queryNorm,
                                       const NormWeights &keyNorm) {
  if (queryNorm.float32 != keyNorm.float32)
    throw std::invalid_argument("query and key norms differ in type");
  if (queryNorm.float32) kernel += "_f32";
  return kernel;
}

// The canvas splits name their variant like the Gemma prefill splits with
// "canvas_" inserted before the window tag: _split_canvas_swa_h256,
// _split_canvas_hd512 and so on. Every canvas split takes the trailing
// window_tokens constant; the windowless ones ignore it.
[[nodiscard]] std::string canvasSplitKernel(kv::Format format,
                                            KernelLayout layout,
                                            uint32_t windowTokens) {
  std::string kernel =
      std::string(kPrefillAttention) + "_" + formatTag(format) + "_split_canvas";
  if (windowTokens) kernel += "_swa";
  if (layout == KernelLayout::GemmaKv8H256)
    kernel += "_h256";
  else if (layout == KernelLayout::GemmaKv2H512)
    kernel += "_hd512_m2";
  else
    throw std::invalid_argument("no canvas attention kernel for layout");
  return kernel;
}

[[nodiscard]] std::string canvasReduceKernel(KernelLayout layout) {
  if (layout == KernelLayout::GemmaKv8H256)
    return std::string(kPrefillAttentionReduceCanvasGemmaH256);
  if (layout == KernelLayout::GemmaKv2H512)
    return std::string(kPrefillAttentionReduceCanvasGemmaHd512);
  throw std::invalid_argument("no canvas attention reducer for layout");
}

} // namespace

bool PagedAttention::attentionAcc16Enabled() { return attentionAcc16(); }

AttentionWorkspace PagedAttention::prefillWorkspace(uint32_t maximumRows, uint32_t queryHeads,
                                                      kv::Layout layout) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  if (!maximumRows || maximumRows > kv::kChunkedPrefillMaximumRows)
    throw std::invalid_argument("invalid attention workspace rows");
  // Allocation-time bound for every shorter sequence.
  uint64_t slots = 0;
  for (uint32_t tiles = 1; tiles <= kv::prefillAttentionTiles(maximumRows); ++tiles)
    slots = std::max(slots, uint64_t{tiles} * mostPrefillSplits(tiles));
  return attentionWorkspace(
      slots * kv::kPrefillAttentionTileRows * queryHeads,
      kernelLayoutHeadDim(kernelLayout));
}

AttentionWorkspace PagedAttention::verifyWorkspace(uint32_t lanes, uint32_t queryHeads,
                                                     kv::Layout layout) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("invalid attention workspace batch width");
  // Sized for a tree lane's node capacity so one workspace covers both
  // verify modes.
  return attentionWorkspace(uint64_t{lanes} * RICHENGINE_TREE_VERIFY_NODES *
                                kv::kVerifyMaximumSplits * queryHeads,
                            kernelLayoutHeadDim(kernelLayout));
}

PrefillAttentionPlan PagedAttention::prefillPlan(uint32_t rows, uint32_t queryHeads,
                                                   kv::Layout layout, bool sparse,
                                                   uint32_t committedTokens,
                                                   uint32_t int8QueriesFromPages,
                                                   uint32_t prefillPagesPerSplit) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  if (!rows || rows > kv::kChunkedPrefillMaximumRows ||
      !kv::validFormat(layout.format))
    throw std::invalid_argument("invalid paged prefill attention geometry");
  if (sparse) requireSparseLayout(layout, kernelLayout);
  const uint32_t tiles = kv::prefillAttentionTiles(rows);
  const bool duo = kv::duoEnabled(layout.duo);
  if (duo) {
    if (sparse)
      throw std::invalid_argument("duo attention has no sparse kernels");
    requireDuoLayout(layout, kernelLayout);
  }
  const uint64_t pages = (uint64_t{committedTokens} + rows +
                          kv::kPageTokens - 1) /
                         kv::kPageTokens;
  // The history term of the splits: sparse and windowed layouts keep the
  // shared splits (sparse's block lists read a few thousand tokens whatever
  // the history; windowed kernels were measured only at the shared count).
  // DuoAttention's _duo splits partition each head's own virtual page
  // range, so the history-scaled count is safe for them.
  const uint32_t splits =
      sparse || layout.windowTokens
          ? sharedPrefillSplits(tiles)
          : prefillSplits(tiles, pages, prefillPagesPerSplit);
  const uint32_t fusedRows =
      kv::kPrefillAttentionTileRows * (queryHeads / layout.kvHeads);
  // The q8q gate: the pages one split of the chunk's longest tile reads —
  // verify applies the same per-split rule to its longest lane, and a
  // short context never pays the query quantization. Only the dense INT8
  // page loop and the DuoAttention splits qualify: sparse, windowed and
  // the Gemma cores compile no q8q kernels and keep the bf16-query path.
  const uint64_t splitReads = (pages + splits - 1) / splits;
  const bool int8Queries =
      int8QueriesFromPages != 0 && layout.format == kv::Format::Int8 &&
      !sparse && !layout.windowTokens &&
      kernelLayout != KernelLayout::GemmaKv8H256 &&
      kernelLayout != KernelLayout::GemmaKv2H512 &&
      splitReads >= int8QueriesFromPages;
  // The _a16 twin exists for every dense and sparse split this plan can
  // name, DuoAttention's included; the Gemma, windowed, q8q and fp8
  // variants keep fp32.
  const bool acc16 = attentionAcc16() && !int8Queries &&
                     layout.format != kv::Format::Float8E4M3 &&
                     (sparse ||
                      (!layout.windowTokens &&
                       kernelLayout != KernelLayout::GemmaKv8H256 &&
                       kernelLayout != KernelLayout::GemmaKv2H512));
  const std::string split =
      (sparse ? sparseSplitKernel(kPrefillAttention, layout.format,
                                  kernelLayout)
              : splitPipeline(kPrefillAttention, layout, kernelLayout, false,
                              duo, int8Queries)) +
      (acc16 ? "_a16" : "");
  return {rows,
          splits,
          attentionWorkspace(uint64_t{tiles} * splits * layout.kvHeads * fusedRows,
                             kernelLayoutHeadDim(kernelLayout)),
          split,
          sparse ? sparseReduceKernel(kPrefillAttention, kernelLayout)
                 : reduceKernel(kPrefillAttentionReduce, kernelLayout, duo),
          {layout.kvHeads, tiles, splits},
          {layout.kvHeads, sparse ? kv::kSparseTileRows * (queryHeads / layout.kvHeads)
                                  : fusedRows,
           tiles},
          metal::DispatchSize{layout.headDimension, 1, 1},
          layout.format, layout.scoreScale, layout.windowTokens, sparse, duo};
}

PrefillAttentionPlan PagedAttention::prefillWideInt8Plan(
    const PrefillAttentionPlan &base, uint32_t queryHeads, kv::Layout layout) {
  if (base.splitPipeline != "prefill_attention_q8_split_kv4_g4" ||
      base.format != kv::Format::Int8 || queryHeads != 16 ||
      layout.kvHeads != 4 || layout.headDimension != 256)
    throw std::invalid_argument(
        "wide prefill requires ordinary INT8 KV4 group-4 attention");
  const uint32_t tiles = (base.rows + 15) / 16;
  return {base.rows,
          base.splits,
          attentionWorkspace(uint64_t{tiles} * base.splits * 16 * queryHeads,
                             256),
          "prefill_attention_q8_split_kv4_g4_m16",
          "prefill_attention_reduce_kv4_g4_m16",
          {4, tiles, base.splits},
          {4, 64, tiles},
          base.reduceThreads,
          base.format,
          base.scoreScale};
}

PrefillAttentionPlan
PagedAttention::prefillCanvasPlan(uint32_t rows, uint32_t queryHeads,
                                  kv::Layout layout) {
  const KernelLayout kernelLayout =
      attentionKernelLayout(layout, queryHeads);
  if (kernelLayout != KernelLayout::GemmaKv8H256 &&
      kernelLayout != KernelLayout::GemmaKv2H512)
    throw std::invalid_argument("canvas attention requires a Gemma layout");
  const PrefillAttentionPlan plan = prefillPlan(rows, queryHeads, layout);
  // The canvas split covers every canvas page for each tile, so its reducer
  // must use the same full-canvas page partition.
  return {plan.rows,
          plan.splits,
          plan.workspace,
          canvasSplitKernel(layout.format, kernelLayout, layout.windowTokens),
          canvasReduceKernel(kernelLayout),
          plan.splitGroups,
          plan.reduceGroups,
          plan.reduceThreads,
          plan.format,
          plan.scoreScale,
          layout.windowTokens};
}

VerifyAttentionPlan PagedAttention::verifyPlan(
    uint32_t lanes, uint32_t queryHeads, kv::Layout layout,
    std::span<const uint32_t> historyTokens, bool tree, uint32_t liveNodes,
    uint32_t rowStride, bool sparse, uint32_t int8QueriesFromPages) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  if (!kv::validFormat(layout.format))
    throw std::invalid_argument("paged attention requires a kv format");
  if (tree && layout.format == kv::Format::Float8E4M3)
    throw std::invalid_argument("tree verify has no fp8 kernels");
  if (sparse) requireSparseLayout(layout, kernelLayout);
  const bool duo = kv::duoEnabled(layout.duo);
  if (duo) {
    if (sparse)
      throw std::invalid_argument("duo attention has no sparse kernels");
    requireDuoLayout(layout, kernelLayout);
  }
  if (!lanes || lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH ||
      historyTokens.size() != lanes)
    throw std::invalid_argument("verify lane count is out of range");
  const uint32_t rows =
      tree ? RICHENGINE_TREE_VERIFY_NODES : rowStride;
  // A host-emitted comb knows its batch-maximum node count at encode time;
  // a kernel-emitted table's counts are on the GPU, so it keeps the full
  // scratch. A leafless comb then stores and attends a chain's eight rows.
  const uint32_t liveRows =
      tree ? (liveNodes && liveNodes < RICHENGINE_TREE_VERIFY_NODES
                  ? liveNodes
                  : RICHENGINE_TREE_VERIFY_NODES)
           : rowStride;
  std::array<uint32_t, RICHENGINE_MAXIMUM_BATCH_WIDTH> laneSplits{};
  uint32_t splits = 0;
  // The q8q gate reads the pages the longest lane's busiest split covers —
  // the same per-split rule upstream calibrates; a lane whose history is
  // short keeps the bf16-query kernels.
  uint64_t splitReads = 0;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    if (uint64_t{historyTokens[lane]} + liveRows > kv::kMaximumPhysicalTokens)
      throw std::invalid_argument(
          "verify attention history exceeds physical context");
    // A sparse lane's splits follow the most its tiles' lists can hold: the
    // written splits of a list of every history block, capped like the page
    // loop's. The kernels' partition reads each list's device count, so the
    // bound only needs to cover it. A duo lane sizes to its full history:
    // the streaming heads' splits mostly early-return on their short page
    // range, while the unmasked heads keep the dense path's parallelism.
    laneSplits[lane] =
        sparse
            ? std::min(
                  kv::sparseWrittenSplits(
                      kv::sparseHistoryBlocks(historyTokens[lane], liveRows),
                      kv::kVerifyMaximumSplits),
                  kv::verifyAttentionSplits(historyTokens[lane], liveRows))
            : kv::verifyAttentionSplits(historyTokens[lane], liveRows);
    splits = std::max(splits, laneSplits[lane]);
    if (int8QueriesFromPages) {
      const uint64_t pages =
          (uint64_t{historyTokens[lane]} + liveRows + kv::kPageTokens - 1) /
          kv::kPageTokens;
      splitReads = std::max(splitReads,
                            (pages + laneSplits[lane] - 1) / laneSplits[lane]);
    }
  }
  // The plan's exact scratch uses its own row capacity; the public
  // verifyWorkspace() allocation bound stays sized for a tree lane.
  const AttentionWorkspace workspace =
      attentionWorkspace(uint64_t{lanes} * rows * kv::kVerifyMaximumSplits *
                             queryHeads,
                         kernelLayoutHeadDim(kernelLayout));
  // The _rP splits fold P fused-row passes into group.x with the KV heads.
  // A chain verify at the block-8 draft's native eight rows runs its
  // upstream-shaped _m8 fused-M variants; every wider stride keeps the
  // compiled sixteen. Tree nodes always take the 16-node tile.
  static const bool verifyM8Off = envFlag("RICHENGINE_VERIFY_M8_OFF");
  const bool narrow = !tree && rows == 8 && !verifyM8Off;
  const bool chainR2 = !tree && !narrow && !sparse &&
                       !tuning().verifySplitR2Off;
  // The q8q gate: INT8 pages, a dense full-attention or DuoAttention
  // layout, and a split read count at the calibrated threshold — sparse,
  // tree, windowed and the Gemma cores compile no q8q kernels.
  const bool int8Queries =
      int8QueriesFromPages != 0 && layout.format == kv::Format::Int8 &&
      !sparse && !tree && !layout.windowTokens &&
      kernelLayout != KernelLayout::GemmaKv8H256 &&
      kernelLayout != KernelLayout::GemmaKv2H512 &&
      splitReads >= int8QueriesFromPages;
  std::string split =
      sparse
          ? sparseSplitKernel(tree ? kVerifyTreeAttention : kVerifyAttention,
                              layout.format, kernelLayout)
          : splitPipeline(
                tree ? kVerifyTreeAttention : kVerifyAttention, layout,
                kernelLayout, chainR2, duo, int8Queries);
  uint32_t splitGroupX = layout.kvHeads;
  if (split.size() >= 3 && split.compare(split.size() - 3, 2, "_r") == 0)
    splitGroupX *= split.back() - '0';
  if (narrow && !sparse)
    split += "_m8";
  // The _a16 twins exist only for the names this plan can reach: the sparse
  // splits, and the dense or DuoAttention chain splits' _rP/_m8 forms — a
  // base name (the RICHENGINE_VERIFY_SPLIT_R2_OFF escape hatch) has none
  // and stays fp32.
  const bool acc16 = attentionAcc16() && !int8Queries &&
                     layout.format != kv::Format::Float8E4M3 &&
                     ((sparse && !tree) ||
                      (!tree && !layout.windowTokens &&
                       (narrow || chainR2) &&
                       kernelLayout != KernelLayout::GemmaKv8H256 &&
                       kernelLayout != KernelLayout::GemmaKv2H512));
  if (acc16)
    split += "_a16";
  const uint32_t rowTiles =
      (rows + kv::kSparseTileRows - 1) / kv::kSparseTileRows;
  const uint32_t group = queryHeads / layout.kvHeads;
  return {lanes,
          laneSplits,
          splits,
          workspace,
          split,
          sparse
              ? sparseReduceKernel(kVerifyAttention, kernelLayout)
              : reduceKernel(tree ? kVerifyTreeAttentionReduce
                                  : kVerifyAttentionReduce,
                             kernelLayout, duo) +
                    (narrow ? "_m8" : ""),
          {splitGroupX, splits, sparse ? uint64_t{lanes} * rowTiles : lanes},
          {layout.kvHeads,
           sparse ? kv::kSparseTileRows * group
                  : rows * group,
           sparse ? uint64_t{lanes} * rowTiles : lanes},
          // The verify stores are row-count generic; only the emitted rows
          // dispatch, not the tree tile's spare capacity row.
          storeKernel(kVerifyAttention, layout.format, layout),
          {uint64_t{lanes} * 2 * liveRows * layout.kvHeads, 1, 1},
          metal::DispatchSize{layout.headDimension, 1, 1},
          metal::DispatchSize{layout.headDimension, 1, 1},
          layout.format,
          rows, layout.scoreScale, layout.windowTokens, sparse, duo};
}

void PagedAttention::addPrefillProjection(
    metal::CommandGraph &graph, metal::MetalBuffer packed,
    const NormWeights &queryNorm, const NormWeights &keyNorm,
    metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
    metal::MetalBuffer queries, metal::MetalBuffer chunkKeys,
    metal::MetalBuffer chunkValues, uint32_t tokens, uint32_t stride,
    uint32_t queryHeads, kv::Layout layout, bool queryGate) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  const bool hasNorms = queryNorm.buffer && keyNorm.buffer;
  std::string kernel = qkvProjectionKernel(kPrefillAttentionQkv,
                                             kernelLayout, queryGate);
  if (hasNorms) kernel = qkNormKernel(kernel, queryNorm, keyNorm);
  FullPrefillParams params{.tokens = tokens, .stride = stride};
  // Unused norm and rope slots (a NoPE core's rope tensors are empty) keep
  // the binding contract satisfied.
  graph.add(kernel,
            {packed, hasNorms ? queryNorm.buffer : queries,
             hasNorms ? keyNorm.buffer : queries,
             ropeCos ? ropeCos : queries, ropeSin ? ropeSin : queries,
             queries, chunkKeys, chunkValues},
            params,
            {tokens * (queryHeads + layout.kvHeads), 1, 1},
            {layout.headDimension, 1, 1});
}

void PagedAttention::addPrefillGate(
    metal::CommandGraph &graph, metal::MetalBuffer packed,
    metal::MetalBuffer attention, metal::MetalBuffer hidden, uint32_t tokens,
    uint32_t stride, uint32_t queryHeads, kv::Layout layout, bool queryGate,
    bool headGate) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  FullPrefillParams params{.tokens = tokens, .stride = stride};
  graph.add(gateKernel(kPrefillAttention, queryGate, kernelLayout, {}, headGate),
            {packed, attention, hidden}, params,
            {elementwiseGroups(uint64_t{tokens} * queryHeads *
                               layout.headDimension),
             1, 1});
}

void PagedAttention::addPrefillGateSums(
    metal::CommandGraph &graph, metal::MetalBuffer packed,
    metal::MetalBuffer attention, metal::MetalBuffer hidden,
    metal::MetalBuffer sums, uint32_t tokens, uint32_t stride,
    uint32_t queryHeads, kv::Layout layout, bool headGate) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  if (kernelLayoutHeadDim(kernelLayout) != RICHENGINE_KV_HEAD_DIMENSION &&
      kernelLayout != KernelLayout::Kv4Group4D128)
    throw std::invalid_argument("no paged prefill gate sums kernel for layout");
  FullPrefillParams params{.tokens = tokens, .stride = stride};
  graph.add(gateKernel(kPrefillAttention, true, kernelLayout, "_sums", headGate),
            {packed, attention, hidden, sums}, params,
            {elementwiseGroups(uint64_t{tokens} * queryHeads *
                               layout.headDimension),
             1, 1});
}

void PagedAttention::addVerifyProjection(
    metal::CommandGraph &graph, metal::MetalBuffer packed,
    const NormWeights &queryNorm, const NormWeights &keyNorm,
    metal::MetalBuffer ropeCos, metal::MetalBuffer ropeSin,
    metal::MetalBuffer queries, metal::MetalBuffer chunkKeys,
    metal::MetalBuffer chunkValues, uint32_t queryHeads,
    kv::Layout layout, uint32_t lanes, uint32_t rows, bool queryGate) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  const bool hasNorms = queryNorm.buffer && keyNorm.buffer;
  std::string kernel = qkvProjectionKernel(kVerifyAttentionQkv,
                                             kernelLayout, queryGate);
  if (hasNorms) kernel = qkNormKernel(kernel, queryNorm, keyNorm);
  FullDecodeBatchParams params{.lanes = lanes,
                               .rows = rows,
                               .rope_stride = RICHENGINE_TARGET_VERIFY_ROWS};
  graph.add(kernel,
            {packed, hasNorms ? queryNorm.buffer : queries,
             hasNorms ? keyNorm.buffer : queries,
             ropeCos ? ropeCos : queries, ropeSin ? ropeSin : queries,
             queries, chunkKeys, chunkValues},
            params,
            {uint64_t{rows} * (queryHeads + layout.kvHeads), lanes, 1},
            {layout.headDimension, 1, 1});
}

PreparedInput PagedAttention::addVerifyGate(
    metal::CommandGraph &graph, metal::MetalBuffer packed,
    metal::MetalBuffer attention, metal::MetalBuffer hidden,
    uint32_t queryHeads, kv::Layout layout, uint32_t lanes,
    LinearScratch scratch, LinearInput input, bool queryGate, uint32_t rows,
    bool headGate) {
  const KernelLayout kernelLayout = attentionKernelLayout(layout, queryHeads);
  FullDecodeBatchParams params{.lanes = lanes,
                               .rows = rows,
                               .rope_stride = RICHENGINE_TARGET_VERIFY_ROWS};
  if (input == LinearInput::Plain) {
    graph.addPatchable(gateKernel(kVerifyAttention, queryGate, kernelLayout, {}, headGate),
              {packed, attention, hidden}, params,
              {elementwiseGroups(uint64_t{lanes} * rows * queryHeads *
                                 layout.headDimension),
               1, 1});
    return {};
  }
  const uint32_t width = queryHeads * layout.headDimension;
  requireTableScratch(scratch, input, width, lanes * rows);
  const std::string kernel =
      gateKernel(kVerifyAttention, queryGate, kernelLayout, tableSuffix(input),
                 headGate);
  graph.add(kernel,
            {packed, attention, hidden, scratch.input, scratch.sums},
            params,
            {uint64_t{width} / 64 * lanes * rows / 8, 1, 1}, {256, 1, 1});
  return {hidden, input};
}

kv::ChunkedPrefillParams PagedAttention::prefillParams(
    uint64_t logicalPosition, uint32_t chunkTokens, uint32_t chunkStride,
    uint32_t pageTableEntries) {
  if (logicalPosition > std::numeric_limits<uint32_t>::max())
    throw std::overflow_error("KV logical position exceeds kernel ABI");
  kv::ChunkedPrefillParams params{static_cast<uint32_t>(logicalPosition),
                                  chunkTokens, chunkStride, pageTableEntries,
                                  {}};
  const std::string_view error = kv::chunkedPrefillValidationError(params);
  if (!error.empty()) throw std::invalid_argument(std::string(error));
  return params;
}

kv::ChunkedPrefillParams PagedAttention::verifyParams(
    uint64_t logicalPosition, uint32_t pageTableEntries, uint32_t rows) {
  return prefillParams(logicalPosition, rows,
                       kv::kVerifyChunkStride, pageTableEntries);
}

kv::ChunkedPrefillParams PagedAttention::verifyTreeParams(
    uint64_t logicalPosition, uint32_t pageTableEntries, uint32_t liveNodes) {
  const uint32_t nodes = std::min(liveNodes, RICHENGINE_TREE_VERIFY_NODES);
  return prefillParams(logicalPosition, nodes ? nodes - 1 : 0,
                       kv::kVerifyChunkStride, pageTableEntries);
}

void PagedAttention::addPrefillStore(
    metal::CommandGraph &graph, RichKvLayer layer, metal::MetalBuffer chunkKeys,
    metal::MetalBuffer chunkValues, metal::MetalBuffer pageTable,
    const kv::ChunkedPrefillParams &params, kv::Layout layout) {
  (void)storageKernelLayout(layout);
  RichChunkedPrefillParams chunk{};
  chunk.committed_tokens = params.committed_tokens;
  chunk.chunk_tokens = params.chunk_tokens;
  chunk.chunk_stride = params.chunk_stride;
  chunk.page_table_entries = params.page_table_entries;
  chunk.kv = layer;
  if (std::string_view error = kv::chunkedPrefillValidationError(chunk); !error.empty())
    throw std::invalid_argument(std::string(error));
  if (std::getenv("RICHENGINE_VERIFY_DUMP2")) {
    const auto *te =
        static_cast<const uint64_t *>(pageTable.contents());
    fprintf(stderr,
            "dump2 store c=%u t=%u s=%u pte=%u pt0=%llx pt1=%llx\n",
            chunk.committed_tokens, chunk.chunk_tokens, chunk.chunk_stride,
            chunk.page_table_entries,
            te ? (unsigned long long)te[0] : 0ull,
            te && chunk.page_table_entries > 1 ? (unsigned long long)te[1]
                                               : 0ull);
  }
  graph.add(storeKernel(kPrefillAttention, layout.format, layout),
            {chunkKeys, chunkValues, pageTable}, chunk,
            {2 * params.chunk_tokens * layout.kvHeads, 1, 1},
            {layout.headDimension, 1, 1});
}

void PagedAttention::addPrefill(
    metal::CommandGraph &graph, RichKvLayer layer, metal::MetalBuffer queries,
    metal::MetalBuffer output, metal::MetalBuffer partials,
    metal::MetalBuffer statistics, metal::MetalBuffer pageTable,
    const kv::ChunkedPrefillParams &chunk, const PrefillAttentionPlan &plan,
    AttentionBlocks blocks, const kv::DuoPolicy &duo) {
  if (chunk.chunk_tokens != plan.rows)
    throw std::invalid_argument("prefill attention rows do not match plan");
  if (const std::string_view error = kv::chunkedPrefillValidationError(chunk);
      !error.empty())
    throw std::invalid_argument(std::string(error));
  if (partials.sizeBytes() < plan.workspace.partialsBytes ||
      statistics.sizeBytes() < plan.workspace.statisticsBytes)
    throw std::invalid_argument("prefill attention scratch is smaller than its bound");
  if (plan.sparse != static_cast<bool>(blocks.lists))
    throw std::invalid_argument("prefill attention block lists do not match plan");
  if (plan.duo != (duo.window_tokens != 0))
    throw std::invalid_argument("prefill attention duo policy does not match plan");
  const RichPrefillAttentionParams attention{
      chunk.committed_tokens, chunk.chunk_tokens, chunk.chunk_stride,
      chunk.page_table_entries, layer, plan.splits, plan.scoreScale,
      blocks.stride, blocks.list};
  // The _duo kernels take the layer's DuoAttention policy as a patchable
  // constant after the parameters: their splits and reduce work over the
  // masked heads' sink-plus-window page range.
  if (plan.duo) {
    graph.addPatchableTail(plan.splitPipeline,
              {queries, partials, statistics, pageTable}, attention, duo,
              plan.splitGroups);
    graph.addPatchableTail(plan.reducePipeline,
              {partials, statistics, output}, attention, duo,
              plan.reduceGroups, plan.reduceThreads);
    return;
  }
  // The _swa splits take the window as a constant after the parameters;
  // every canvas split declares the same trailing constant and ignores it
  // when its name is windowless.
  if (plan.splitPipeline.find("_swa_") != std::string::npos ||
      plan.splitPipeline.find("_canvas") != std::string::npos) {
    graph.addPatchableTail(plan.splitPipeline,
              {queries, partials, statistics, pageTable}, attention,
              plan.windowTokens, plan.splitGroups);
  } else if (plan.sparse) {
    graph.addPatchable(plan.splitPipeline,
              {queries, partials, statistics, pageTable, blocks.lists,
               blocks.counts},
              attention, plan.splitGroups);
    graph.addPatchable(plan.reducePipeline,
              {partials, statistics, output, blocks.counts}, attention,
              plan.reduceGroups, plan.reduceThreads);
    return;
  } else {
    graph.addPatchable(plan.splitPipeline,
              {queries, partials, statistics, pageTable}, attention,
              plan.splitGroups);
  }
  graph.addPatchable(plan.reducePipeline,
            {partials, statistics, output}, attention, plan.reduceGroups,
            plan.reduceThreads);
}

void PagedAttention::addVerify(
    metal::CommandGraph &graph, RichKvLayer layer,
    PagedVerifyBuffers buffers,
    std::span<const kv::ChunkedPrefillParams> chunks,
    const VerifyAttentionPlan &plan, metal::MetalBuffer gatePacked,
    metal::MetalBuffer gateHidden, AttentionBlocks blocks, bool headGate,
    const kv::DuoPolicy &duo) {
  constexpr uint32_t maximumLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
  if (chunks.size() != plan.lanes || buffers.pageTables.size() != maximumLanes)
    throw std::invalid_argument("invalid paged verify batch");
  if (buffers.partials.sizeBytes() < plan.workspace.partialsBytes ||
      buffers.statistics.sizeBytes() < plan.workspace.statisticsBytes)
    throw std::invalid_argument("verify attention scratch is smaller than its bound");
  if (plan.sparse != static_cast<bool>(blocks.lists))
    throw std::invalid_argument("verify attention block lists do not match plan");
  if (plan.duo != (duo.window_tokens != 0))
    throw std::invalid_argument("verify attention duo policy does not match plan");
  if (plan.sparse && gateHidden)
    throw std::invalid_argument("sparse verify has no fused gate reduce");
  std::array<kv::ChunkedPrefillParams, maximumLanes> stores{};
  std::array<kv::VerifyAttentionParams, maximumLanes> attention{};
  for (uint32_t lane = 0; lane < plan.lanes; ++lane) {
    stores[lane] = chunks[lane];
    stores[lane].kv = layer;
    attention[lane] = {chunks[lane].committed_tokens,
                       chunks[lane].page_table_entries,
                       layer,
                       plan.laneSplits[lane],
                       plan.splits,
                       chunks[lane].chunk_tokens,
                       plan.rowCapacity, plan.scoreScale,
                       blocks.stride,
                       // Dense verifies must leave block_list at zero — the
                       // contract reads block_lists[block_list] when nonzero.
                       plan.sparse
                           ? uint32_t(blocks.list + lane * plan.rowTiles)
                           : uint32_t{0}};
    static const bool verifyDump2 = envFlag("RICHENGINE_VERIFY_DUMP2");
    if (verifyDump2)
      fprintf(stderr,
              "addVerify lane=%u committed=%u pte=%u splits=%u slots=%u "
              "active=%u cap=%u kvpages=%u kvoff=%u\n",
              lane, attention[lane].committed_tokens,
              attention[lane].page_table_entries, attention[lane].split_count,
              attention[lane].slot_splits, attention[lane].active_rows,
              attention[lane].row_capacity, attention[lane].kv.extent_pages,
              attention[lane].kv.offset);
  }
  // The parameters carry each lane's committed length and split count; the
  // dispatches write them once per verify encoding, so their payloads are
  // patchable for a baked span's replays.
  graph.addPatchable(plan.storePipeline_,
            [&] {
              metal::BufferList bindings{buffers.chunkKeys,
                                                       buffers.chunkValues};
              appendLaneBindings(bindings, buffers.pageTables);
              return bindings;
            }(),
            stores, plan.storeGroups_, plan.storeThreads_);
  // A tree plan's split kernels bind each lane's ancestor bitmasks after the
  // page tables; the chain kernels have no such binding. The stem names it —
  // a tree tile's row capacity can equal the chain's row count.
  const bool tree = plan.splitPipeline.starts_with(kVerifyTreeAttention);
  if (tree && !plan.sparse && !buffers.treeMasks)
    throw std::invalid_argument("tree verify requires its ancestor masks");
  if (tree && plan.sparse && !blocks.rowMasks)
    throw std::invalid_argument("sparse tree verify requires its row masks");
  auto splitBuffers = [&] {
    metal::BufferList bindings{
        buffers.queries, buffers.partials, buffers.statistics};
    appendLaneBindings(bindings, buffers.pageTables);
    if (tree && !plan.sparse) {
      bindings.push_back(buffers.treeMasks);
    } else if (plan.sparse) {
      bindings.push_back(blocks.lists);
      bindings.push_back(blocks.counts);
      if (tree) bindings.push_back(blocks.rowMasks);
    }
    return bindings;
  }();
  // The _duo splits take the layer's DuoAttention policy as a patchable
  // constant after the lane parameters; the _swa splits take the window the
  // same way.
  if (plan.duo) {
    graph.addPatchableTail(plan.splitPipeline, std::move(splitBuffers),
                           attention, duo, plan.splitGroups);
  } else if (plan.splitPipeline.find("_swa_") != std::string::npos) {
    graph.addPatchableTail(plan.splitPipeline, std::move(splitBuffers),
                           attention, plan.windowTokens, plan.splitGroups);
  } else {
    graph.addPatchable(plan.splitPipeline, std::move(splitBuffers),
                       attention, plan.splitGroups);
  }
  // The fused reduce applies the query gate only when the out-projection
  // reads Plain input; a table or packed consumer keeps the separate gate
  // dispatch that writes its operand (addVerifyGate). The sparse reduce
  // binds the lists' counts for its written-split count.
  if (plan.sparse) {
    graph.addPatchable(plan.reducePipeline,
              {buffers.partials, buffers.statistics, buffers.output,
               blocks.counts},
              attention, plan.reduceGroups, plan.reduceThreads_);
  } else if (gateHidden) {
    // plan.reducePipeline's stem is the plan's own; the fused gate keeps
    // its layout suffix and swaps the stem for the gate variant.
    const std::string_view pipeline = plan.reducePipeline;
    const std::string suffix = std::string(pipeline.substr(
        pipeline.starts_with(kVerifyTreeAttentionReduce)
            ? kVerifyTreeAttentionReduce.size()
            : kVerifyAttentionReduce.size()));
    if (gatePacked) {
      const std::string gate =
          std::string(headGate ? (tree ? kVerifyTreeAttentionReduceHeadGate
                                       : kVerifyAttentionReduceHeadGate)
                               : (tree ? kVerifyTreeAttentionReduceGate
                                       : kVerifyAttentionReduceGate)) +
          suffix;
      if (plan.duo) {
        graph.addPatchableTail(gate,
                  {buffers.partials, buffers.statistics, buffers.output,
                   std::move(gatePacked), std::move(gateHidden)},
                  attention, duo, plan.reduceGroups, plan.reduceThreads_);
      } else {
        graph.addPatchable(gate,
                  {buffers.partials, buffers.statistics, buffers.output,
                   std::move(gatePacked), std::move(gateHidden)},
                  attention, plan.reduceGroups, plan.reduceThreads_);
      }
    } else {
      // The no-gate targets' reduce/gather fusion: the hidden layout alone
      // is written, so the reduce threads bound is the head dimension.
      if (tree)
        throw std::invalid_argument("tree verify has no fused gather");
      if (plan.duo)
        throw std::invalid_argument("duo verify has no fused gather");
      graph.addPatchable(std::string(kVerifyAttentionReduceGather) + suffix,
                {buffers.partials, buffers.statistics, std::move(gateHidden)},
                attention, plan.reduceGroups, plan.reduceThreads_);
    }
  } else if (plan.duo) {
    graph.addPatchableTail(plan.reducePipeline,
              {buffers.partials, buffers.statistics, buffers.output},
              attention, duo, plan.reduceGroups, plan.reduceThreads_);
  } else {
    graph.addPatchable(plan.reducePipeline,
              {buffers.partials, buffers.statistics, buffers.output},
              attention, plan.reduceGroups, plan.reduceThreads_);
  }
}

void PagedAttention::addBlockLists(metal::CommandGraph &graph,
                                   const metal::MetalBuffer &mask,
                                   uint32_t maskWords,
                                   std::span<const BlockListRows> sequences,
                                   const AttentionBlocks &blocks) {
  if (sequences.empty() ||
      sequences.size() > RICHENGINE_MAXIMUM_BATCH_WIDTH || !maskWords ||
      !blocks.stride || !blocks.lists || !blocks.counts)
    throw std::invalid_argument("invalid attention block lists");
  RichAttentionBlockListParams params{
      .tile_rows = kv::kSparseTileRows,
      .mask_words = maskWords,
      .stride = blocks.stride,
      .sequences = static_cast<uint32_t>(sequences.size()),
      .sequence = {}};
  uint32_t mostTiles = 0;
  for (uint32_t index = 0; index < sequences.size(); ++index) {
    const BlockListRows &sequence = sequences[index];
    if (!sequence.rows)
      throw std::invalid_argument("an attention block list has no rows");
    const uint32_t tiles = (sequence.rows + params.tile_rows - 1) /
                           params.tile_rows;
    params.sequence[index] = {sequence.maskRow, sequence.rows,
                              sequence.firstPosition,
                              blocks.list + sequence.list};
    mostTiles = std::max(mostTiles, tiles);
    requireBytes(mask, rowBytes(sequence.maskRow + sequence.rows, maskWords,
                                maskWords, sizeof(uint32_t)),
                 "attention block mask");
    requireBytes(blocks.counts,
                 uint64_t{blocks.list + sequence.list + tiles} *
                     sizeof(uint32_t),
                 "attention block count");
    requireBytes(blocks.lists,
                 uint64_t{blocks.list + sequence.list + tiles} *
                     blocks.stride * sizeof(uint32_t),
                 "attention block list");
  }
  graph.add(kAttentionBlockLists,
            {mask, blocks.lists, blocks.counts}, params,
            {mostTiles, params.sequences, 1},
            {RICHENGINE_ATTENTION_BLOCK_LIST_THREADS, 1, 1});
}

void PagedAttention::addVerifyTreeCompact(
    metal::CommandGraph &graph, RichKvLayer layer,
    std::span<const metal::MetalBuffer> pageTables,
    metal::MetalBuffer retainedPath, metal::MetalBuffer retained,
    std::span<const kv::ChunkedPrefillParams> chunks, uint32_t lanes,
    kv::Layout layout) {
  constexpr uint32_t maximumLanes = RICHENGINE_MAXIMUM_BATCH_WIDTH;
  if (!lanes || lanes > maximumLanes || chunks.size() != lanes ||
      pageTables.size() != maximumLanes)
    throw std::invalid_argument("invalid tree verify compact batch");
  if (layout.format == kv::Format::Float8E4M3)
    throw std::invalid_argument("tree verify has no fp8 kernels");
  std::array<kv::ChunkedPrefillParams, maximumLanes> params{};
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    params[lane] = chunks[lane];
    params[lane].kv = layer;
  }
  std::string kernel = std::string(kVerifyTreeAttention) + "_" +
                       formatTag(layout.format) + "_compact" +
                       std::string(storageSuffix(layout));
  if (layout.valuesTokenMajor) kernel += "_tm";
  graph.add(kernel,
            [&] {
              metal::BufferList bindings;
              appendLaneBindings(bindings, pageTables);
              bindings.push_back(retainedPath);
              bindings.push_back(retained);
              return bindings;
            }(),
            params,
            {uint64_t{lanes} * layout.kvHeads, 1, 1},
            metal::DispatchSize{layout.headDimension, 1, 1});
}

} // namespace richengine::ops
