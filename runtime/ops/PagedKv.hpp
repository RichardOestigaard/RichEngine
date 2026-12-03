#pragma once

#include "metal/abi/DuoAttention.h"
#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/PagedAttention.h"
#include "metal/MetalBackend.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>

namespace richengine::kv {

// The DuoAttention policy shared with the _duo kernels' trailing constant
// (metal/abi/DuoAttention.h). On a model declaration — TargetLayout's
// duoAttention, kv::Layout::duo — head_mask holds one bit per
// (attention ordinal, KV head) pair at bit 4*ordinal + head; on the
// per-layer kernel tail it holds only that layer's head bits.
using DuoPolicy = ::RichDuoAttentionPolicy;

// Whether the policy bounds any head: a window of zero, or no streaming
// head anywhere, leaves the attention dense.
[[nodiscard]] constexpr bool duoEnabled(DuoPolicy policy) noexcept {
  return policy.window_tokens != 0 && policy.head_mask != 0;
}

// The kernel tail for attention layer `ordinal` of a model-level policy:
// that layer's four-bit head nibble of the model mask (heads past the
// first four cannot be marked in this encoding). The zero policy on a
// disabled model or an out-of-range ordinal.
[[nodiscard]] constexpr DuoPolicy duoLayerPolicy(DuoPolicy policy,
                                                 uint32_t ordinal,
                                                 uint32_t kvHeads) noexcept {
  const uint64_t heads = (uint64_t{1} << (kvHeads < 4 ? kvHeads : 4)) - 1;
  return {policy.sink_tokens, policy.window_tokens,
          ordinal < 16 ? (policy.head_mask >> (4 * ordinal)) & heads : 0};
}

// Selected once for a runtime and its entire page pool. Weight storage is
// independent of the KV format; requests never change it while serving.
enum class Format : uint32_t { Int8 = 1, BFloat16 = 2, Int4 = 3, Float8E4M3 = 4 };

[[nodiscard]] constexpr bool validFormat(Format format) noexcept {
  return format == Format::Int8 || format == Format::BFloat16 ||
         format == Format::Int4 || format == Format::Float8E4M3;
}

[[nodiscard]] constexpr std::string_view formatName(Format format) noexcept {
  switch (format) {
  case Format::Int8: return "int8";
  case Format::BFloat16: return "bf16";
  case Format::Int4: return "int4";
  case Format::Float8E4M3: return "fp8e4m3";
  }
  return "invalid";
}

// A page-table slot outside a sliding window. Kernels never read it; the
// host table writer encodes it as a zero entry.
inline constexpr uint32_t kAbsentPage = std::numeric_limits<uint32_t>::max();

[[nodiscard]] constexpr std::string_view storageFormatName(Format format) noexcept {
  switch (format) {
  case Format::Int8:
    return "q8s8_f32_scale_per_token_head_k_token_major_v_dimension_major";
  case Format::BFloat16:
    return "bf16_k_token_major_v_dimension_major";
  case Format::Int4:
    return "q4s8_f32_scale_per_token_head_k_token_major_v_dimension_major";
  case Format::Float8E4M3:
    return "fp8e4m3_f32_scale_per_token_head_k_token_major_v_dimension_major";
  }
  return "invalid";
}

// A page whose content goes to another page.
struct PageCopy final {
  uint32_t from = 0;
  uint32_t to = 0;
};

// The memory of the engine's page pool: extents of extentPages() pages,
// pageCount() a whole number of them. Only KvPool allocates and releases
// them. Implementations provide Metal storage or deterministic test storage.
class ExtentStorage {
public:
  virtual ~ExtentStorage() = default;
  [[nodiscard]] virtual uint32_t pageCount() const noexcept = 0;
  [[nodiscard]] virtual uint64_t bytesPerPage() const noexcept = 0;
  [[nodiscard]] virtual uint32_t extentPages() const noexcept = 0;
  // Allocates extent `extent`, which is not allocated: granted, or the
  // refusal's cause with nothing allocated. std::logic_error for an
  // allocated extent.
  [[nodiscard]] virtual metal::AllocationResult allocateExtent(uint32_t extent) = 0;
  // Releases allocated extent `extent` at once. std::logic_error, changing
  // nothing, for an unallocated extent or while a command is in flight (a
  // command reaches extents through its page tables without retaining them).
  virtual void releaseExtent(uint32_t extent) = 0;
  // Copies each page's content onto its destination, both in allocated
  // extents: how the pool moves the pages of an extent it empties.
  // std::logic_error, copying nothing, for a page of an unallocated extent
  // or while a command is in flight (it reaches both pages through its
  // tables and may still write the source).
  virtual void copyPages(std::span<const PageCopy> copies) = 0;
};

// Shared cache format and execution limits; model dimensions live in Layout.
inline constexpr uint32_t kPageTokens = RICHENGINE_TARGET_KV_BLOCK_TOKENS;
inline constexpr uint32_t kMaximumLogicalTokens =
    RICHENGINE_MAXIMUM_CONTEXT_TOKENS;
inline constexpr uint32_t kMaximumPhysicalTokens =
    RICHENGINE_MAXIMUM_PHYSICAL_KV_TOKENS;
inline constexpr int32_t kQuantizedMinimum = -127;
inline constexpr int32_t kQuantizedMaximum = 127;
// Every tensor region of an extent starts on this boundary. The attention
// kernels were tuned on it, and regions aligned to less cost Apple10's 35B
// verify kernel a fixed ~25 µs per dispatch.
inline constexpr uint64_t kExtentRegionAlignmentBytes = 64 * 1024;
// The size a pool aims its extents at (Layout::extentPagesFor stays within
// half and one and a half times it): each extent costs the serving loop an
// allocation and a release, and an extent returns memory only once all of
// its pages are free.
inline constexpr uint64_t kAllocationExtentTargetBytes = 128ull * 1024 * 1024;

namespace detail {

[[nodiscard]] constexpr uint64_t gcd(uint64_t left, uint64_t right) noexcept {
  while (right) {
    const uint64_t remainder = left % right;
    left = right;
    right = remainder;
  }
  return left;
}

[[nodiscard]] constexpr uint64_t lcm(uint64_t left, uint64_t right) noexcept {
  return left && right ? left / gcd(left, right) * right : 0;
}

// Pages whose bytes of one tensor fill whole region alignment units.
[[nodiscard]] constexpr uint64_t pagesForAlignedRegion(
    uint64_t bytesPerPage) noexcept {
  return bytesPerPage
             ? kExtentRegionAlignmentBytes /
                   gcd(kExtentRegionAlignmentBytes, bytesPerPage)
             : 0;
}

} // namespace detail

// The compiled attention kernel set a model's KV geometry binds, declared
// by the family maker on its target layout. The attention dispatch
// validates the layer's shape against the declared core instead of
// inferring one, so a geometry drift fails rather than silently binding
// another model's kernels. Storage-only callers (page sizing) may leave it
// Unspecified.
enum class Core : uint8_t {
  Unspecified,
  Kv4Group6,
  Kv4Group4,
  Kv2Group8,
  Kv2Group8D128,
  Kv8Group4D64,
  Kv8Group5D64,
  Kv8Group4D128,
  GemmaKv8H256,
  GemmaKv2H512,
  Kv2Group12H256,
  // LFM3: 4 KV heads of 128 dimensions, 16 query heads (group 4).
  Kv4Group4D128,
  // Maxwell's: 4 KV heads of 128 dimensions, 32 query heads (group 8).
  Kv4Group8D128,
  // Nemotron 3.5's: 2 KV heads of 128 dimensions, 32 query heads
  // (group 16).
  Kv2Group16D128,
};

// Physical KV geometry: Page32, either BF16 or per-(token, head) symmetric
// quantization (INT8 bytes, FP8 E4M3 bytes or INT4 nibbles, two elements per
// byte). Layer and head counts vary by target.
struct Layout final {
  uint32_t attentionLayers = 0;
  uint32_t kvHeads = 0;
  uint32_t headDimension = 0;
  Format format = Format::Int8;
  // The q*k softmax scale the attention kernels apply; zero selects the
  // head dimension's default 1/sqrt(d). Granite declares a fixed
  // attention_multiplier (1/d) instead.
  float scoreScale = 0.0F;
  // A second KV geometry in the same pool (Gemma 4's k_eq_v global layers):
  // layers whose bit of altLayerMask is set hold pages of altKvHeads x
  // altHeadDimension instead of kvHeads x headDimension. The layer's region
  // still holds K, K scales, V and V scales in order; a k_eq_v layer's V
  // region receives the normalized K rows its QKV kernel writes to the value
  // slot. All zero keeps every layer uniform.
  uint32_t altKvHeads = 0;
  uint32_t altHeadDimension = 0;
  uint64_t altLayerMask = 0;
  // The trailing context window the split kernels mask to (the sliding
  // layers' window in tokens); zero is full causal attention. On the pool
  // layout it also names the storage window once windowedLayers is set; the
  // per-layer layout the attention dispatches take still carries it for
  // masking.
  uint32_t windowTokens = 0;
  // The declared attention kernels: attentionCore for the primary geometry,
  // altAttentionCore for the altLayerMask layers (Gemma 4's globals).
  Core attentionCore = Core::Unspecified;
  Core altAttentionCore = Core::Unspecified;
  // A block index: each page also holds, per layer, the pooled keys of its
  // blocks of RICHENGINE_ATTENTION_BLOCK_TOKENS tokens, this many values each
  // (bf16 [block][dimension]), in an index plane after every layer's K/V
  // region of its extent (PageStorage::indexOffset). Only a complete block
  // has a pooled key in a page: whoever owns the sequence keeps the keys of
  // its open block (ops::BlockIndexer).
  uint32_t indexDimension = 0;
  // A per-token index (maxwell_moe's MBSA): instead of one pooled key per
  // RICHENGINE_ATTENTION_BLOCK_TOKENS-token block, the plane holds every
  // token's indexDimension bf16 index key, so a page's plane is
  // kPageTokens * indexDimension values. The token's key lands with its K/V
  // row; no pending pool, and the block reduction the route applies happens
  // at score time, not storage time.
  bool indexPerToken = false;
  // Whether a page holds each head's values token-major like its keys
  // ([token][dimension]) rather than dimension-major ([dimension][token]).
  // The page loop of dense attention reads whole pages, and its PV runs
  // faster on dimension-major values; a sparse attention
  // (ops::AttentionBlocks) gathers blocks of tokens, whose values are
  // contiguous only token-major. The `_tm` store variants write them.
  bool valuesTokenMajor = false;
  // The model-level DuoAttention declaration (duoLayerPolicy derives each
  // layer's kernel tail from it): the streaming heads' sink and trailing
  // window in tokens, head_mask one bit per (attention ordinal, KV head).
  // Storage geometry ignores it like windowTokens; all zero is dense
  // attention — the _duo kernels only ever run when a plan selects them.
  DuoPolicy duo{};

  // The attention ordinals whose K/V belongs to a sliding-window component
  // rather than the full-history base component, bit l for attention ordinal
  // l. Zero keeps the present linear storage: every layer of every block
  // shares one physical page. The packed-window geometry below is metadata
  // until the cache and encoder materialize per-component page tables.
  uint64_t windowedLayers = 0;

  [[nodiscard]] constexpr bool isAltLayer(uint32_t layer) const noexcept {
    return layer < 64 && ((altLayerMask >> layer) & 1);
  }
  [[nodiscard]] constexpr uint32_t kvHeadsAt(uint32_t layer) const noexcept {
    return isAltLayer(layer) ? altKvHeads : kvHeads;
  }
  [[nodiscard]] constexpr uint32_t headDimensionAt(uint32_t layer) const noexcept {
    return isAltLayer(layer) ? altHeadDimension : headDimension;
  }
  [[nodiscard]] constexpr Core attentionCoreAt(uint32_t layer) const noexcept {
    return isAltLayer(layer) ? altAttentionCore : attentionCore;
  }
  // The uniform one-layer layout a layer's kernels take.
  [[nodiscard]] constexpr Layout layerLayout(uint32_t layer) const noexcept {
    return {1,           kvHeadsAt(layer), headDimensionAt(layer),
            format,      scoreScale,       0,
            0,           0,                windowTokens,
            attentionCoreAt(layer),        Core::Unspecified,
            indexDimension,                indexPerToken,
            valuesTokenMajor};
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (!attentionLayers || !kvHeads || !headDimension || !validFormat(format))
      return false;
    if (!altLayerMask)
      return true;
    // An alternate geometry names only attention layers of this model.
    return altKvHeads && altHeadDimension && attentionLayers <= 64 &&
           !(altLayerMask >> attentionLayers);
  }
  // Whether an attention ordinal belongs to the sliding-window component.
  [[nodiscard]] constexpr bool windowed(uint32_t layer) const noexcept {
    return layer < 64 && ((windowedLayers >> layer) & 1);
  }
  [[nodiscard]] constexpr uint32_t windowedLayerCount() const noexcept {
    return static_cast<uint32_t>(std::popcount(windowedLayers));
  }
  // A packed window page has one slot per full-history layer. Full layers
  // occupy the base unit's slots in attention order; windowed layers are
  // packed after them in attention order and span one or more window-unit
  // pages. These functions describe ownership geometry only until packed
  // storage is enabled; bytesPerModelPage intentionally keeps the current
  // linear layout.
  [[nodiscard]] constexpr uint32_t pageSlots() const noexcept {
    return attentionLayers - windowedLayerCount();
  }
  [[nodiscard]] constexpr uint32_t windowUnitPages() const noexcept {
    const uint32_t slots = pageSlots();
    const uint32_t windowed = windowedLayerCount();
    return windowed && slots ? (windowed + slots - 1) / slots : 0;
  }
  [[nodiscard]] constexpr uint32_t blockPages() const noexcept {
    return 1 + windowUnitPages();
  }
  [[nodiscard]] constexpr uint32_t windowPages() const noexcept {
    return windowTokens ? (windowTokens + kPageTokens - 1) / kPageTokens : 0;
  }
  // Dense region order: full-history layers first, then windowed layers,
  // each in attention-ordinal order. Dividing by pageSlots yields the
  // component page; the remainder is the layer's slot in that page.
  [[nodiscard]] constexpr uint32_t region(uint32_t layer) const noexcept {
    const uint64_t below = layer < 64
        ? windowedLayers & ((uint64_t{1} << layer) - 1)
        : windowedLayers;
    const uint32_t windowedBelow =
        static_cast<uint32_t>(std::popcount(below));
    return windowed(layer) ? pageSlots() + windowedBelow
                           : layer - windowedBelow;
  }
  [[nodiscard]] constexpr uint32_t blockPage(uint32_t layer) const noexcept {
    return pageSlots() ? region(layer) / pageSlots() : 0;
  }
  [[nodiscard]] constexpr uint32_t slot(uint32_t layer) const noexcept {
    return pageSlots() ? region(layer) % pageSlots() : 0;
  }
  // The prototype's narrow storage contract. LFM3 satisfies it: uniform K/V
  // geometry across attention kinds, no sparse index plane, and at least one
  // full-history layer. Heterogeneous slots need per-kind slot sizing and
  // are deliberately out of scope for the first prototype.
  [[nodiscard]] constexpr bool packedWindowGeometryValid() const noexcept {
    if (!windowTokens || !windowedLayers || !pageSlots() || indexDimension)
      return false;
    if (attentionLayers >= 64 || (windowedLayers >> attentionLayers))
      return false;
    if (!windowUnitPages() || windowedLayerCount() >= attentionLayers)
      return false;
    const uint64_t bytes = bytesPerLayerPageAt(0);
    for (uint32_t layer = 1; layer < attentionLayers; ++layer)
      if (bytesPerLayerPageAt(layer) != bytes)
        return false;
    return true;
  }
  // The bytes a packed physical page holds: pageSlots uniform layer slots,
  // independent of whether the page belongs to a base or window unit.
  [[nodiscard]] constexpr uint64_t packedWindowBytesPerPage() const noexcept {
    return uint64_t{pageSlots()} * bytesPerLayerPageAt(0);
  }
  // The bytes one physical page of this storage layout holds. Linear layouts
  // hold every layer; packed-window layouts hold pageSlots layer slots.
  [[nodiscard]] constexpr uint64_t storageBytesPerPage() const noexcept {
    return windowedLayers ? packedWindowBytesPerPage() : bytesPerModelPage();
  }

  [[nodiscard]] constexpr bool quantized() const noexcept {
    return format != Format::BFloat16;
  }
  [[nodiscard]] constexpr uint32_t elementsPerScale() const noexcept {
    return quantized() ? headDimension : 0;
  }
  [[nodiscard]] constexpr uint64_t elementsPerLayerPage() const noexcept {
    return elementsPerLayerPageAt(0);
  }
  [[nodiscard]] constexpr uint64_t elementsPerLayerPageAt(
      uint32_t layer) const noexcept {
    return uint64_t{kPageTokens} * kvHeadsAt(layer) * headDimensionAt(layer);
  }
  [[nodiscard]] constexpr uint64_t scalesPerTensorLayerPage() const noexcept {
    return scalesPerTensorLayerPageAt(0);
  }
  [[nodiscard]] constexpr uint64_t scalesPerTensorLayerPageAt(
      uint32_t layer) const noexcept {
    return quantized() ? uint64_t{kPageTokens} * kvHeadsAt(layer) : 0;
  }
  // Keys and values share one data and one scale geometry per layer page.
  [[nodiscard]] constexpr uint64_t dataBytesPerLayerPage() const noexcept {
    return dataBytesPerLayerPageAt(0);
  }
  [[nodiscard]] constexpr uint64_t dataBytesPerLayerPageAt(
      uint32_t layer) const noexcept {
    const uint64_t elements = elementsPerLayerPageAt(layer);
    if (format == Format::BFloat16)
      return elements * 2;
    if (format == Format::Int4)
      return elements / 2;
    // INT8 and FP8 E4M3 store one byte per element.
    return elements;
  }
  [[nodiscard]] constexpr uint64_t scaleBytesPerLayerPage() const noexcept {
    return scaleBytesPerLayerPageAt(0);
  }
  [[nodiscard]] constexpr uint64_t scaleBytesPerLayerPageAt(
      uint32_t layer) const noexcept {
    return scalesPerTensorLayerPageAt(layer) * sizeof(float);
  }
  [[nodiscard]] constexpr uint64_t bytesPerLayerPage() const noexcept {
    return bytesPerLayerPageAt(0);
  }
  [[nodiscard]] constexpr uint64_t bytesPerLayerPageAt(
      uint32_t layer) const noexcept {
    return 2 * (dataBytesPerLayerPageAt(layer) + scaleBytesPerLayerPageAt(layer));
  }
  // One layer's bytes of one page's block index (Layout::indexDimension),
  // in the extent's index plane: a pooled key per
  // RICHENGINE_ATTENTION_BLOCK_TOKENS-token block, or every token's key on
  // a per-token index.
  [[nodiscard]] constexpr uint64_t indexBytesPerLayerPage() const noexcept {
    const uint64_t rows = indexPerToken
                              ? kPageTokens
                              : kPageTokens / RICHENGINE_ATTENTION_BLOCK_TOKENS;
    return rows * indexDimension * 2;
  }
  // A page's K/V bytes in every layer; its block index's bytes are apart.
  [[nodiscard]] constexpr uint64_t kvBytesPerModelPage() const noexcept {
    uint64_t total = 0;
    for (uint32_t layer = 0; layer < attentionLayers; ++layer)
      total += bytesPerLayerPageAt(layer);
    return total;
  }
  [[nodiscard]] constexpr uint64_t indexBytesPerModelPage() const noexcept {
    return uint64_t{attentionLayers} * indexBytesPerLayerPage();
  }
  // A page's whole bytes in an extent: its K/V and, in the index plane that
  // follows the layers' regions, its index.
  [[nodiscard]] constexpr uint64_t bytesPerModelPage() const noexcept {
    return kvBytesPerModelPage() + indexBytesPerModelPage();
  }

  // An extent holds a whole number of these pages, so that every tensor
  // region starts 64 KiB-aligned. The INT8 scales are the tightest
  // constraint: 4 heads require 128 pages and 2 heads require 256. BF16
  // needs only 1 or 2 pages. This is allocation geometry only; prefix
  // matching remains Page32 in both cases.
  [[nodiscard]] constexpr uint32_t extentAlignmentPages() const noexcept {
    uint64_t pages;
    if (format == Format::BFloat16) {
      pages = detail::pagesForAlignedRegion(dataBytesPerLayerPageAt(0));
    } else {
      pages = detail::lcm(
          detail::pagesForAlignedRegion(dataBytesPerLayerPageAt(0)),
          detail::pagesForAlignedRegion(scaleBytesPerLayerPageAt(0)));
    }
    if (altLayerMask) {
      // A layer's region is (data + scales) * 2 for keys and values; align
      // each geometry's regions, not just the primary's.
      const uint32_t altLayer =
          static_cast<uint32_t>(std::countr_zero(altLayerMask));
      const uint64_t altData = dataBytesPerLayerPageAt(altLayer);
      const uint64_t altScale = scaleBytesPerLayerPageAt(altLayer);
      pages = detail::lcm(pages, detail::pagesForAlignedRegion(altData));
      if (altScale)
        pages = detail::lcm(pages, detail::pagesForAlignedRegion(altScale));
    }
    if (indexDimension)
      pages = detail::lcm(
          pages, detail::pagesForAlignedRegion(indexBytesPerLayerPage()));
    return static_cast<uint32_t>(pages);
  }

  // Extents hold whole alignment units, between half and one and a half
  // times the allocation target; a unit larger than that is an extent on its
  // own. These are the smallest and the largest sizes.
  [[nodiscard]] constexpr uint32_t minimumExtentPages() const noexcept {
    const uint64_t unit = uint64_t{extentAlignmentPages()} * storageBytesPerPage();
    if (!unit)
      return 0;
    const uint64_t units =
        std::max<uint64_t>(1, (kAllocationExtentTargetBytes / 2 + unit - 1) / unit);
    return static_cast<uint32_t>(units * extentAlignmentPages());
  }
  [[nodiscard]] constexpr uint32_t maximumExtentPages() const noexcept {
    const uint64_t unit = uint64_t{extentAlignmentPages()} * storageBytesPerPage();
    if (!unit)
      return 0;
    const uint64_t units = kAllocationExtentTargetBytes * 3 / 2 / unit;
    return std::max(static_cast<uint32_t>(units * extentAlignmentPages()),
                    minimumExtentPages());
  }

  // The extent size of a pool that holds `pages` pages: all of a pool's
  // extents hold the same number of pages, because kernels find a layer's
  // region from that number. Of the sizes above that fit the pool, the one
  // that leaves the fewest pages over, and the one nearest the target on a
  // tie. Zero when the pool holds fewer pages than the smallest size.
  [[nodiscard]] constexpr uint32_t extentPagesFor(uint64_t pages) const noexcept {
    const uint32_t step = extentAlignmentPages();
    const uint64_t smallest = minimumExtentPages();
    if (!smallest || pages < smallest)
      return 0;
    const uint64_t largest = std::min<uint64_t>(maximumExtentPages(), pages);
    uint64_t best = 0, bestLeft = 0, bestDistance = 0;
    for (uint64_t extent = smallest; extent <= largest; extent += step) {
      const uint64_t bytes = extent * storageBytesPerPage();
      const uint64_t distance = bytes > kAllocationExtentTargetBytes
                                    ? bytes - kAllocationExtentTargetBytes
                                    : kAllocationExtentTargetBytes - bytes;
      if (!best || pages % extent < bestLeft ||
          (pages % extent == bestLeft && distance < bestDistance)) {
        best = extent;
        bestLeft = pages % extent;
        bestDistance = distance;
      }
    }
    return static_cast<uint32_t>(best);
  }

  bool operator==(const Layout &) const = default;
};

} // namespace richengine::kv
