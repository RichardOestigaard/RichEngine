#include "Q8PageFormatReference.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace richengine::kv;

namespace {

constexpr Layout lfm3PackedWindowLayout() {
  Layout layout{11, 4, 128, Format::Int8};
  layout.altKvHeads = 4;
  layout.altHeadDimension = 128;
  // LFM3 attention ordinals alternate global/sliding at odd ordinals:
  // five sliding layers and six full-history layers.
  layout.windowTokens = 256;
  layout.windowedLayers = 0x2aa;
  return layout;
}

void testPackedWindowGeometry() {
  constexpr Layout layout = lfm3PackedWindowLayout();
  static_assert(layout.valid());
  static_assert(layout.windowed(1) && !layout.windowed(0));
  static_assert(layout.windowedLayerCount() == 5);
  static_assert(layout.pageSlots() == 6);
  static_assert(layout.windowUnitPages() == 1);
  static_assert(layout.blockPages() == 2);
  static_assert(layout.windowPages() == 8);

  // Full layers compact into the base unit; sliding layers pack into the
  // window unit. For LFM3 every windowed layer fits the one unit page.
  static_assert(layout.region(0) == 0 && layout.blockPage(0) == 0 && layout.slot(0) == 0);
  static_assert(layout.region(1) == 6 && layout.blockPage(1) == 1 && layout.slot(1) == 0);
  static_assert(layout.region(2) == 1 && layout.blockPage(2) == 0 && layout.slot(2) == 1);
  static_assert(layout.region(9) == 10 && layout.blockPage(9) == 1 && layout.slot(9) == 4);
  static_assert(layout.region(10) == 5 && layout.blockPage(10) == 0 && layout.slot(10) == 5);

  // One uniform layer slot is 33,792 bytes: 32 tokens x 4 heads x 128
  // elements of Int8 K/V plus one float scale per token and head. A packed
  // physical page holds the six full-history slots. Linear storage prices
  // all eleven attention layers into every block page.
  static_assert(layout.bytesPerLayerPageAt(0) == 33'792);
  static_assert(layout.packedWindowBytesPerPage() == 202'752);
  static_assert(layout.kvBytesPerModelPage() == 371'712);
  static_assert(layout.packedWindowGeometryValid());

  // Heterogeneous slots and sparse index planes stay outside the first
  // storage prototype's contract.
  constexpr Layout heterogeneous = [] {
    Layout copy = lfm3PackedWindowLayout();
    copy.altKvHeads = 2;
    copy.altLayerMask = 1;
    return copy;
  }();
  static_assert(!heterogeneous.packedWindowGeometryValid());
  constexpr Layout indexed = [] {
    Layout copy = lfm3PackedWindowLayout();
    copy.indexDimension = 128;
    return copy;
  }();
  static_assert(!indexed.packedWindowGeometryValid());
}

void testByteAccounting() {
  constexpr Layout bf16{16, 4, 256, Format::BFloat16};
  static_assert(bf16.valid());
  static_assert(bf16.bytesPerModelPage() == 2'097'152);
  static_assert(bf16.extentAlignmentPages() == 1);
  static_assert(bf16.minimumExtentPages() == 32 && bf16.maximumExtentPages() == 96);
  static_assert(4096 * bf16.bytesPerModelPage() == 8ULL * 1024 * 1024 * 1024);
  static_assert(bf16.scaleBytesPerLayerPage() == 0);
  constexpr Layout compact{10, 2, 256, Format::BFloat16};
  static_assert(compact.bytesPerModelPage() == 655'360);
  static_assert(compact.extentAlignmentPages() == 2);
  static_assert(compact.minimumExtentPages() == 104 && compact.maximumExtentPages() == 306);
  // A pool's extents hold whole alignment units, so that every tensor region
  // of an extent starts 64 KiB-aligned: the 512-byte-per-page scale regions
  // need 128 pages for four KV heads and 256 for two, BF16 one or two. The
  // size is chosen per pool between half and one and a half times the
  // 128 MiB target, leaving the fewest of its pages over, the one nearest the
  // target on a tie.
  static_assert(kExtentRegionAlignmentBytes == 64 * 1024);
  static_assert(kOracleLayout.extentAlignmentPages() == 128);
  static_assert(kOracleLayout.minimumExtentPages() == 128 &&
                kOracleLayout.maximumExtentPages() == 128);
  static_assert(kOracleLayout.extentPagesFor(127) == 0 && kOracleLayout.extentPagesFor(128) == 128 &&
                kOracleLayout.extentPagesFor(1000) == 128);
  constexpr Layout compactInt8{10, 2, 256};
  static_assert(compactInt8.bytesPerModelPage() == 332'800);
  static_assert(compactInt8.extentAlignmentPages() == 256);
  static_assert(compactInt8.minimumExtentPages() == 256 && compactInt8.maximumExtentPages() == 512);
  static_assert(compactInt8.extentPagesFor(255) == 0 && compactInt8.extentPagesFor(511) == 256);
  // Both sizes leave nothing over: 512 pages (162.5 MiB) is nearer the target
  // than 256 (81.25 MiB). With 256 pages over, only 256 leaves nothing.
  static_assert(compactInt8.extentPagesFor(10'240) == 512);
  static_assert(compactInt8.extentPagesFor(10'496) == 256);
  // 448 pages divide by 32, 56 and 64 (128 MiB, the target); 97 leaves one
  // page over 32, 48 and 96 extents, of which 48 (96 MiB) is nearest.
  static_assert(bf16.extentPagesFor(31) == 0 && bf16.extentPagesFor(448) == 64 &&
                bf16.extentPagesFor(97) == 48);
  static_assert(!Layout{16, 4, 256, static_cast<Format>(0)}.valid());
  static_assert(kBytesPerModelPage == 1'064'960);
  // One page's keys (or values) and their scales across the layers.
  static_assert(kOracleLayout.attentionLayers * kKeyDataBytesPerLayerPage == 512 * 1024);
  static_assert(kOracleLayout.attentionLayers * kKeyScaleBytesPerLayerPage == 8 * 1024);
  static_assert(kBytesPerModelPage == 2 * (512 + 8) * 1024);
  static_assert(4608 * kBytesPerModelPage == 4'907'335'680ULL); // 147456 tokens.
}

// A layout with a block index (qwen4exp's QSA pages): every page also holds,
// per attention layer, the pooled bf16 keys of its blocks of
// RICHENGINE_ATTENTION_BLOCK_TOKENS tokens in the extent's index plane after
// the layers' K/V regions. The extent math prices both parts.
void testIndexPlaneAccounting() {
  // qwen4exp's KV geometry: 12 attention layers of 2x256 Int8 K/V and a
  // 128-wide index, with token-major values for the sparse gathers.
  constexpr Layout qsa{12, 2, 256, Format::Int8, 0.0F, 0, 0, 0,
                        0, Core::Unspecified, Core::Unspecified, 128, false, true};
  static_assert(qsa.valid());
  static_assert(qsa.kvBytesPerModelPage() == 399'360);
  // Eight blocks a page, 128 bf16 values each: 2 KiB a layer page.
  static_assert(qsa.indexBytesPerLayerPage() == 2'048);
  static_assert(qsa.indexBytesPerModelPage() == 24'576);
  static_assert(qsa.bytesPerModelPage() == 423'936);
  static_assert(qsa.kvBytesPerModelPage() + qsa.indexBytesPerModelPage() ==
                qsa.bytesPerModelPage());
  // The index plane joins the alignment stride: its 2 KiB layer pages need
  // 32 pages per 64 KiB unit, under the Int8 scales' 256.
  static_assert(qsa.extentAlignmentPages() == 256);
  // One 256-page extent is ~103.5 MiB, above half the allocation target, so
  // it is an extent on its own at both ends of the size range.
  static_assert(qsa.minimumExtentPages() == 256 &&
                qsa.maximumExtentPages() == 256);
  static_assert(qsa.extentPagesFor(255) == 0 && qsa.extentPagesFor(256) == 256);
  // The K/V regions end where the index plane starts: an extent's bytes are
  // its pages' K/V bytes plus its pages' index bytes, with nothing between.
  static_assert(uint64_t{qsa.extentAlignmentPages()} *
                        (qsa.kvBytesPerModelPage() +
                         qsa.indexBytesPerModelPage()) ==
                uint64_t{qsa.extentAlignmentPages()} * qsa.bytesPerModelPage());
  // The same index over BF16 K/V: the plane's share of a page grows, and
  // the alignment stride drops to the index's own 32-page unit.
  constexpr Layout qsaBf16{12, 2, 256, Format::BFloat16, 0.0F, 0, 0, 0,
                           0, Core::Unspecified, Core::Unspecified, 128, false, true};
  static_assert(qsaBf16.kvBytesPerModelPage() == 786'432);
  static_assert(qsaBf16.bytesPerModelPage() == 811'008);
  static_assert(qsaBf16.extentAlignmentPages() == 32);
  static_assert(qsaBf16.minimumExtentPages() == 96);
  // Without an index the page is its K/V alone, as before.
  constexpr Layout plain{12, 2, 256};
  static_assert(plain.bytesPerModelPage() == plain.kvBytesPerModelPage() &&
                plain.indexBytesPerModelPage() == 0);
}

void testLayouts() {
  assert(richengine_kv_key_element(0, 0, 1) == richengine_kv_key_element(0, 0, 0) + 1);
  assert(richengine_kv_key_element(0, 1, 0) ==
         richengine_kv_key_element(0, 0, 0) + kHeadDimension);
  assert(richengine_kv_value_element(0, 1, 0) ==
         richengine_kv_value_element(0, 0, 0) + 1);
  assert(richengine_kv_value_element(0, 0, 1) ==
         richengine_kv_value_element(0, 0, 0) + kPageTokens);
  assert(richengine_kv_key_element(kKvHeads - 1, kPageTokens - 1,
                               kHeadDimension - 1) == kElementsPerLayerPage - 1);
  assert(richengine_kv_value_element(kKvHeads - 1, kPageTokens - 1,
                                 kHeadDimension - 1) == kElementsPerLayerPage - 1);
}

void testBFloat16() {
  for (float value : {0.0f, -0.0f, 1.0f, -3.5f, 1.0e-20f, 65504.0f}) {
    float roundTrip = bfloat16ToFloat(floatToBFloat16(value));
    if (value == 0.0f) {
      assert(roundTrip == value);
    } else {
      assert(std::abs(roundTrip - value) <= std::abs(value) / 128.0f);
    }
  }
  assert(std::isinf(bfloat16ToFloat(
      floatToBFloat16(std::numeric_limits<float>::infinity()))));
  assert(std::isnan(bfloat16ToFloat(
      floatToBFloat16(std::numeric_limits<float>::quiet_NaN()))));
}

void testQuantization(uint32_t validTokens) {
  uint64_t inputElements = uint64_t{validTokens} * kKvHeads * kHeadDimension;
  std::vector<float> keys(inputElements);
  std::vector<float> values(inputElements);
  for (uint32_t token = 0; token < validTokens; ++token) {
    for (uint32_t head = 0; head < kKvHeads; ++head) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        uint64_t index = logicalIndex(token, head, dimension);
        keys[index] =
            2.5f * std::sin(float(token * 17 + head * 31 + dimension) * 0.013f);
        values[index] =
            1.75f *
            std::cos(float(token * 29 + head * 11 + dimension) * 0.017f);
      }
    }
  }
  auto page = std::make_unique<Q8LayerPage>();
  quantizeLayerPage(keys, values, validTokens, *page);
  std::vector<float> decodedKeys(kElementsPerLayerPage);
  std::vector<float> decodedValues(kElementsPerLayerPage);
  dequantizeLayerPage(*page, validTokens, decodedKeys, decodedValues);

  for (uint32_t token = 0; token < validTokens; ++token) {
    for (uint32_t head = 0; head < kKvHeads; ++head) {
      for (uint32_t dimension = 0; dimension < kHeadDimension; ++dimension) {
        uint64_t logical = logicalIndex(token, head, dimension);
        float keyScale = page->keyScales[richengine_kv_scale_element(head, token)];
        float valueScale = page->valueScales[richengine_kv_scale_element(head, token)];
        assert(std::abs(decodedKeys[logical] - keys[logical]) <=
               keyScale * 0.51f + 1.0e-7f);
        assert(std::abs(decodedValues[logical] - values[logical]) <=
               valueScale * 0.51f + 1.0e-7f);
        assert(decodedKeys[logical] ==
               dequantizeKey(*page, head, token, dimension));
        assert(decodedValues[logical] ==
               dequantizeValue(*page, head, token, dimension));
      }
    }
  }
  for (uint32_t token = validTokens; token < kPageTokens; ++token) {
    uint64_t logical = logicalIndex(token, 0, 0);
    assert(decodedKeys[logical] == 0.0f);
    assert(decodedValues[logical] == 0.0f);
  }
}

void testZeroAndInvalidInputs() {
  constexpr uint32_t tokens = 1;
  std::vector<float> values(uint64_t{tokens} * kKvHeads * kHeadDimension);
  auto page = std::make_unique<Q8LayerPage>();
  quantizeLayerPage(values, values, tokens, *page);
  assert(std::all_of(page->keys.begin(), page->keys.end(),
                     [](int8_t value) { return value == 0; }));
  assert(std::all_of(page->values.begin(), page->values.end(),
                     [](int8_t value) { return value == 0; }));
  values[0] = std::numeric_limits<float>::quiet_NaN();
  bool rejected = false;
  try {
    quantizeLayerPage(values, values, tokens, *page);
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  assert(rejected);
}

} // namespace

int main() {
  testPackedWindowGeometry();
  testByteAccounting();
  testIndexPlaneAccounting();
  testLayouts();
  testBFloat16();
  testQuantization(kPageTokens);
  testQuantization(17);
  testZeroAndInvalidInputs();
  std::cout << "q8_paged_kv_test: ok\n";
}
