// The qwen4exp target's packed loader and its layer encoder
// (model/Qwen4Exp.hpp). The vendored upstream port under runtime/qwen4/
// is the reference: its loader order (Qwen4Exp.cpp) is this file's packed
// section order and its layer bodies (Qwen4ExpTarget.cpp) are the
// encoder's call order.
#include "model/Qwen4Exp.hpp"
#include "AwakeClock.hpp"
#include "model/ExpertArena.hpp"
#include "model/ExpertMajorSchedule.hpp"
#include "model/ExpertStagingPool.hpp"
#include "model/GgufExpertStream.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/PackedExpertStore.hpp"
#include "model/Qwen4MtpRunner.hpp"
#include "model/SparseRowStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/TargetLayerEncoder.hpp"
#include "model/TargetLoader.hpp"
#include "model/TargetModelGemmaHelpers.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightSource.hpp"
#include "model/WeightStore.hpp"
#include "engine/memory/MemoryGovernor.hpp"
#include "Tuning.hpp"
#include "metal/abi/GDN.h"
#include "metal/abi/Gguf.h"
#include "metal/abi/QuantFormat.h"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Linear.hpp"
#include "ops/NgramEmbedding.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <any>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <pthread/qos.h>

namespace richengine::model {
namespace {

// The packed qwen4exp files' magics: the PLE table file's (the layers' and
// head's are the preset's layerMagic/headMagic).
constexpr std::string_view kPleTableMagic = "MDFQ0003";

// Bisect diagnostic: RICHENGINE_QWEN4_SKIP_PLE=1 omits the PLE block from
// every layer pass. Not a supported configuration — the model loses the
// per-layer embedding injection — but a coherent-ish output under it
// isolates PLE staging/gather as the corruption source.
[[nodiscard]] bool pleSkipped() {
  static const bool skip = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_SKIP_PLE");
    return value && value[0] != '\0' && value[0] != '0';
  }();
  return skip;
}

// Measurement-only A/B gate for the independent QSA query/key projection
// pair. Pairing is the production default because it is bitwise-preserving;
// the gate exists so canonical benchmarks can isolate its dispatch overhead.
[[nodiscard]] bool qsaIndexerPairDisabled() {
  static const bool disabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_INDEXER_PAIR_OFF");
    return value && value[0] != '\0' && value[0] != '0';
  }();
  return disabled;
}

// Measurement-only expert pipeline clock. RICHENGINE_QWEN4_EXPERT_STAGE_TRACE
// prints the host side of the decode stream's route -> stage -> event chain;
// the decode profiler's fused/attributed kernel delta is meaningless without
// knowing whether that delta is SSD service, worker pickup, or event latency.
[[nodiscard]] bool qwen4ExpertStageTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGE_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

[[nodiscard]] uint64_t qwen4ExpertTraceUs() {
  // AwakeClock's uptime epoch lines up with PackedExpertStore's SSD timeline
  // and Metal's command-buffer timestamps.
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
      AwakeClock::now().time_since_epoch()).count());
}

// The qwen4exp additions to requireTargetLayout's checks: the
// hyper-connections, the QSA indexer and the PLE layer are set and
// consistent, the recurrent schedule leaves the PLE layer a GDN layer.
// The shared check's Q4 storage-tile rules do not apply: the packed
// expert rows are block segments (640 is no StorageN width).
void requireQwen4ExpLayout(const TargetLayout &layout) {
  const auto zero = [](auto... dimensions) {
    return ((dimensions == 0) || ...);
  };
  if (layout.ffnKind != FfnKind::SparseMoe ||
      zero(layout.maximumContextTokens, layout.layers, layout.hiddenSize,
           layout.vocabularySize, layout.packedGdnWidth,
           layout.packedFullWidth, layout.convolutionDimension,
           layout.gdnKeyHeads, layout.gdnValueHeads,
           layout.gdnHeadDimension, layout.attentionWidth,
           layout.attentionQueryHeads, layout.attentionKvHeads,
           layout.attentionHeadDimension, layout.rotaryPairs,
           layout.fullAttentionPeriod, layout.experts,
           layout.expertsPerToken, layout.expertIntermediateSize,
           layout.hyperConnections, layout.hyperRank, layout.indexerHeads,
           layout.indexerHeadDimension, layout.indexerTopBlocks,
           layout.indexerBlockTokens, layout.pleHeadsPerNgram,
           layout.pleHeadDimension, layout.pleConvolutionTaps) ||
      !(layout.rotaryTheta > 0.0F) || layout.pleNgram < 2 ||
      layout.pleNgram > kQwen4PleMaxNgram ||
      layout.pleLayer >= layout.layers ||
      layout.isFullAttentionLayer(layout.pleLayer) ||
      layout.gdnValueHeads % layout.gdnKeyHeads ||
      layout.convolutionDimension !=
          (2 * layout.gdnKeyHeads + layout.gdnValueHeads) *
              layout.gdnHeadDimension ||
      layout.gdnValueHeads * layout.gdnHeadDimension !=
          layout.attentionWidth ||
      // The packed GGUF image's expert slabs stride each expert's rows by
      // the packed intermediate width, which its 256-row planes and the
      // moe_gguf_segment offset math require a whole tile multiple of.
      // Flash-Next pads 640 to 768; Qwen4-35B's 512 is already aligned.
      layout.packedExpertWidth < layout.expertIntermediateSize ||
      layout.packedExpertWidth % 256 ||
      layout.attentionWidth !=
          layout.attentionQueryHeads * layout.attentionHeadDimension ||
      layout.packedFullWidth !=
          layout.attentionQueryStride * layout.attentionWidth +
              2 * layout.attentionKvHeads * layout.attentionHeadDimension ||
      layout.expertsPerToken > layout.experts ||
      std::ranges::any_of(
          std::span(layout.hiddenCaptureLayers)
              .first(layout.captureLayerCount),
          [&](uint32_t layer) { return layer >= layout.layers; }) ||
      !layout.kvLayout().valid() || !layout.gdnStateLayout().valid())
    throw WeightStoreError("qwen4exp target layout is inconsistent");
}

// One mix's sections in the image's order (upstream hyperImage): the
// streams' norm, the gate's down and up projections and — for a mix whose
// block injects — the injection weights.
Qwen4HyperWeights readHyper(WeightFile &file, const BlockTargetFormat &format,
                            const TargetLayout &layout, bool inject,
                            std::string_view label) {
  const uint32_t streams = layout.streamWidth();
  Qwen4HyperWeights hyper;
  hyper.norm = format.norm(file, streams, label);
  hyper.down = format.projection(file, layout.hyperRank, streams, label);
  hyper.up = format.projection(file, streams, layout.hyperRank, label);
  if (inject)
    hyper.inject = file.section(
        uint64_t{layout.hyperConnections} * streams * sizeof(float), label);
  return hyper;
}

// Opt-in contiguous-tile hyper weights. The repack permutes each bf16
// [N][K] projection into [K tile][N tile][k row][column]; values and their
// MMA consumption order are unchanged, but a decode K step reads one
// contiguous 128-byte tile instead of scalar transposed rows. Off by default
// until canonical anchored throughput validates it.
[[nodiscard]] bool hyperTiledWeightsEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_HYPER_TILED");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

struct TiledHyperRepack final {
  metal::MetalBuffer plane;
  uint32_t outputSize = 0;
  uint32_t inputSize = 0;
};

void permuteTiledHyperPlane(const TiledHyperRepack &repack) {
  const uint64_t n = repack.outputSize, k = repack.inputSize;
  const uint64_t values = n * k, bytes = values * sizeof(uint16_t);
  if (repack.plane.sizeBytes() < bytes)
    throw WeightStoreError("hyper tiled weight plane is too short");
  auto *destination = static_cast<uint16_t *>(repack.plane.contents());
  if (!destination)
    throw WeightStoreError("hyper tiled weight plane is not CPU-visible");
  std::vector<uint16_t> source(values);
  std::memcpy(source.data(), destination, bytes);
  const uint64_t columnTiles = n / 8;
  for (uint64_t kt = 0; kt < k / 8; ++kt) {
    for (uint64_t ct = 0; ct < columnTiles; ++ct) {
      uint16_t *tile = destination + (kt * columnTiles + ct) * 64;
      for (uint64_t kr = 0; kr < 8; ++kr)
        for (uint64_t column = 0; column < 8; ++column)
          tile[kr * 8 + column] =
              source[(ct * 8 + column) * k + kt * 8 + kr];
    }
  }
}

void repackTiledSegment(ops::QuantizedSegment &segment,
                        std::vector<TiledHyperRepack> &repacks) {
  if (segment.formatId != ops::QuantizedSegment::kBfloat16 ||
      !segment.outputSize || !segment.inputSize ||
      segment.outputSize % 8 || segment.inputSize % 8)
    throw WeightStoreError("hyper tiled weights require an aligned bf16 float segment");
  TiledHyperRepack repack{segment.plane0, segment.outputSize, segment.inputSize};
  permuteTiledHyperPlane(repack);
  segment.formatId = ops::QuantizedSegment::kBfloat16Tiled8x8;
  repacks.push_back(std::move(repack));
}

void repackTiledHyper(ops::Projection &projection,
                      std::vector<TiledHyperRepack> &repacks) {
  if (projection.layout() != ops::WeightLayout::Block32 ||
      projection.blocks().segments.size() != 1)
    throw WeightStoreError("hyper tiled weights require one block float segment");
  ops::BlockWeights blocks = projection.blocks();
  repackTiledSegment(blocks.segments.front(), repacks);
  projection = projection.withSegments(std::move(blocks));
}

// Repack only four matrices concurrently: each permutation needs a full
// row-major copy, so unrestricted parallelism would add well over 100 MiB of
// transient memory on top of an already constrained resident-weight boot.
void permuteTiledHyperPlanes(const std::vector<TiledHyperRepack> &repacks) {
  constexpr size_t batchSize = 4;
  for (size_t first = 0; first < repacks.size(); first += batchSize) {
    const size_t count = std::min(batchSize, repacks.size() - first);
    parallelFor(count, [&](size_t index, unsigned) {
      permuteTiledHyperPlane(repacks[first + index]);
    });
  }
}

std::vector<TiledHyperRepack> repackTiledHyperWeights(Qwen4ExpWeights &weights) {
  std::vector<ops::Projection *> projections;
  projections.reserve(weights.extras.size() * 4 + 2);
  for (Qwen4ExpLayerExtras &extra : weights.extras) {
    projections.push_back(&extra.mixerHyper.down);
    projections.push_back(&extra.mixerHyper.up);
    projections.push_back(&extra.ffnHyper.down);
    projections.push_back(&extra.ffnHyper.up);
  }
  projections.push_back(&weights.finalHyper.down);
  projections.push_back(&weights.finalHyper.up);
  std::vector<std::vector<TiledHyperRepack>> perProjection(projections.size());
  constexpr size_t batchSize = 4;
  for (size_t first = 0; first < projections.size(); first += batchSize) {
    const size_t count = std::min(batchSize, projections.size() - first);
    parallelFor(count, [&](size_t index, unsigned) {
      repackTiledHyper(*projections[first + index], perProjection[first + index]);
    });
  }
  std::vector<TiledHyperRepack> repacks;
  repacks.reserve(projections.size());
  for (auto &one : perProjection)
    repacks.insert(repacks.end(), std::make_move_iterator(one.begin()),
                   std::make_move_iterator(one.end()));
  return repacks;
}

// A full-attention layer's QSA indexer after its mixer's sections: the fp32
// query and key projections and their per-head norms.
Qwen4IndexerWeights readIndexer(WeightFile &file,
                                const BlockTargetFormat &format,
                                const TargetLayout &layout) {
  Qwen4IndexerWeights indexer;
  indexer.query =
      format.projection(file, layout.indexerHeads * layout.indexerHeadDimension,
                        layout.hiddenSize, "indexer-query");
  indexer.key = format.projection(file, layout.indexerHeadDimension,
                                  layout.hiddenSize, "indexer-key");
  // The indexer scores in fp32 (upstream ops::BlockIndexer).
  indexer.query.destination = ops::FloatOutput::Float32;
  indexer.key.destination = ops::FloatOutput::Float32;
  indexer.queryNorm =
      format.norm(file, layout.indexerHeadDimension, "indexer-query-norm");
  indexer.keyNorm =
      format.norm(file, layout.indexerHeadDimension, "indexer-key-norm");
  return indexer;
}

// The MoE block's sections, in the qwen3_6moe order: router, the routed
// experts' gate, up and down, the shared expert's, and its scalar gate.
// Streamed layouts keep routed experts in the arena (the note at
// expertStreamingRequested).
ops::MoeWeights readMoeBlock(WeightFile &file, bool streamed = false) {
  ops::BlockMoeWeights block;
  block.router = readQuantizedSegment(file, "router");
  if (streamed) {
    block.gate.routed = readStreamedQuantizedSegment(file, "experts-gate");
    block.up.routed = readStreamedQuantizedSegment(file, "experts-up");
    block.down.routed = readStreamedQuantizedSegment(file, "experts-down");
  } else {
    block.gate.routed = readQuantizedSegment(file, "experts-gate");
    block.up.routed = readQuantizedSegment(file, "experts-up");
    block.down.routed = readQuantizedSegment(file, "experts-down");
  }
  block.gate.shared = readQuantizedSegment(file, "shared-expert-gate");
  block.up.shared = readQuantizedSegment(file, "shared-expert-up");
  block.down.shared = readQuantizedSegment(file, "shared-expert-down");
  block.sharedScalarGate =
      readQuantizedSegment(file, "shared-expert-scalar-gate");
  return ops::MoeWeights{std::move(block)};
}

// The PLE layer's tensors after its FFN's: the gathered rows' key and value
// projections, the three stream-width norms and the dilated convolution.
Qwen4PleWeights readPle(WeightFile &file, const BlockTargetFormat &format,
                        const TargetLayout &layout) {
  const uint32_t streams = layout.streamWidth();
  Qwen4PleWeights ple;
  ple.key = format.projection(file, streams, layout.pleWidth(), "ple-key");
  ple.value =
      format.projection(file, layout.hiddenSize, layout.pleWidth(), "ple-value");
  ple.keyNorm = format.norm(file, streams, "ple-key-norm");
  ple.queryNorm = format.norm(file, streams, "ple-query-norm");
  ple.convolutionNorm = format.norm(file, streams, "ple-convolution-norm");
  ple.convolution = file.section(
      uint64_t{streams} * layout.pleConvolutionTaps * sizeof(float),
      "ple-convolution");
  return ple;
}

// The PLE hash header's checks and its record into the weights, shared by
// the resident WeightFile parse (readPleHash) and the streaming loader's
// host-side read of the same section.
Qwen4PleHash pleHashFromHeader(const Qwen4PleHeader &header,
                               const TargetLayout &layout,
                               Qwen4ExpWeights &weights) {
  const uint32_t heads = layout.pleHeads();
  Qwen4PleHash hash;
  if (header.headCount != heads || !header.tableRows)
    throw WeightStoreError("the packed PLE hash does not match the layout");
  std::copy(std::begin(header.multipliers), std::end(header.multipliers),
            hash.multipliers.begin());
  hash.tableRows = header.tableRows;
  hash.headOffsets.assign(header.heads, header.heads + heads);
  hash.headVocabularies.assign(header.heads + heads, header.heads + 2 * heads);
  for (uint32_t head = 0; head < heads; ++head)
    if (!hash.headVocabularies[head] ||
        uint64_t{hash.headOffsets[head]} + hash.headVocabularies[head] >
            hash.tableRows)
      throw WeightStoreError(
          "a PLE head's rows lie outside the packed table");
  if (header.eosToken != layout.pleEosToken ||
      (header.imageToken && header.imageToken != layout.pleImageToken))
    throw WeightStoreError("the packed PLE hash does not match the layout");
  weights.pleEosToken = header.eosToken;
  weights.pleImageToken = header.imageToken;
  return hash;
}

// The PLE hash the packed table's header states, checked against the
// layout (upstream readPleHash checks the same of a GGUF's metadata).
Qwen4PleHash readPleHash(WeightFile &file, const TargetLayout &layout,
                         Qwen4ExpWeights &weights) {
  const metal::MetalBuffer section =
      file.section(sizeof(Qwen4PleHeader), "ple-hash");
  const auto *header = static_cast<const Qwen4PleHeader *>(section.contents());
  if (!header)
    throw WeightStoreError("the packed PLE hash header is not CPU-visible");
  return pleHashFromHeader(*header, layout, weights);
}

// What the streaming PLE loader reads of ple-table.bin without mapping it:
// the row table's place in the file, its native format, and the manifest
// record either loading path reports.
struct PleTableSource final {
  SparseRowTable rows;
  uint64_t planeBytes = 0;
  uint32_t format = 0;
  WeightFileRecord record;
};

// The resident bound of the PLE table: past it the table's rows stream
// from the packed file instead of allocating an image (Qwen3.8-Flash-
// Next's is ~100 GB). RICHENGINE_QWEN4_PLE_STREAM=0/1 overrides the rule.
constexpr uint64_t kResidentPleTableBytes = uint64_t{2} << 30;
[[nodiscard]] bool pleTableStreams(uint64_t planeBytes) {
  if (const char *value = std::getenv("RICHENGINE_QWEN4_PLE_STREAM"))
    return std::string_view(value) != "0";
  return planeBytes > kResidentPleTableBytes;
}

// The PLE hash a qwen4exp GGUF declares in metadata. Numeric metadata is
// kept as doubles; every supported hash value is below 2^53 and therefore
// exact.
[[nodiscard]] Qwen4PleHash readGgufPleHash(const GgufTargetLoader &loader,
                                           const TargetLayout &layout,
                                           Qwen4ExpWeights &weights) {
  const std::string arch = "qwen4exp.";
  const auto array = [&](const char *key) { return loader.numericArray(arch + key); };
  const std::vector<double> multipliers = array("ple.layer_multipliers");
  const std::vector<double> offsets = array("ple.head_offsets");
  const std::vector<double> vocabularies = array("ple.head_vocab_sizes");
  const uint32_t heads = layout.pleHeads();
  if (multipliers.size() != layout.pleNgram || offsets.size() != heads ||
      vocabularies.size() != heads)
    throw WeightStoreError("GGUF PLE hash metadata does not match the layout");
  Qwen4PleHash hash;
  for (uint32_t i = 0; i < layout.pleNgram; ++i) hash.multipliers[i] = static_cast<uint64_t>(multipliers[i]);
  for (uint32_t i = 0; i < heads; ++i) {
    hash.headOffsets.push_back(static_cast<uint64_t>(offsets[i]));
    hash.headVocabularies.push_back(static_cast<uint64_t>(vocabularies[i]));
  }
  hash.tableRows = hash.headOffsets.back() + hash.headVocabularies.back();
  const auto eos = loader.unsignedValue(arch + "ple.eos_token_id");
  const auto image = loader.unsignedValue(arch + "ple.image_token_id");
  if (!eos || *eos != layout.pleEosToken || (image && *image != layout.pleImageToken))
    throw WeightStoreError("GGUF PLE hash tokens do not match the layout");
  weights.pleEosToken = static_cast<uint32_t>(*eos);
  weights.pleImageToken = image ? static_cast<uint32_t>(*image) : 0;
  for (uint32_t head = 0; head < heads; ++head)
    if (!hash.headVocabularies[head] ||
        hash.headOffsets[head] + hash.headVocabularies[head] > hash.tableRows)
      throw WeightStoreError("a PLE head's rows lie outside the GGUF table");
  return hash;
}

// ple-table.bin's header, hash section and GGUF descriptor, read through
// the open source: the same sections WeightFile would slice out of the
// image, at the same 16 KiB-aligned offsets (WeightStore.cpp's section()).
[[nodiscard]] PleTableSource
readPleTableSource(WeightSource &source, const TargetLayout &layout,
                   Qwen4ExpWeights &weights, std::string_view contentIdentity) {
  const uint64_t fileBytes = source.bytes();
  if (!fileBytes) throw WeightStoreError("packed file is empty: ple-table.bin");
  const auto expected = weightFileHeader(kPleTableMagic, 0, 0);
  const uint64_t headerBytes = expected.size();
  std::array<uint8_t, 16> header{};
  source.readData(0, header);
  if (fileBytes % kWeightFileAlignment || fileBytes < headerBytes ||
      std::memcmp(header.data(), expected.data(), expected.size()) != 0)
    throw WeightStoreError("packed file header mismatch: ple-table.bin");
  const auto read = [&](uint64_t offset, uint64_t bytes, auto &out) {
    if (offset > fileBytes || bytes > fileBytes - offset)
      throw WeightStoreError("packed file is truncated: ple-table.bin");
    source.readData(offset, std::span<uint8_t>(
                                 reinterpret_cast<uint8_t *>(&out), bytes));
  };
  uint64_t offset = headerBytes;
  const uint64_t hashOffset = alignWeightOffset(offset);
  Qwen4PleHeader pleHeader{};
  read(hashOffset, sizeof(pleHeader), pleHeader);
  offset = hashOffset + sizeof(pleHeader);
  const uint64_t descriptorOffset = alignWeightOffset(offset);
  GgufTensorDescriptor descriptor{};
  read(descriptorOffset, sizeof(descriptor), descriptor);
  const uint64_t planeOffset = alignWeightOffset(descriptorOffset + sizeof(descriptor));
  // The checks readBlockEmbedding runs on the same descriptor.
  if (!descriptor.outputSize || !descriptor.inputSize ||
      descriptor.inputSize != layout.pleHeadDimension)
    throw WeightStoreError("GGUF embedding does not match the layout: ple-table");
  const uint32_t format = gguf_format_of(descriptor.type);
  if (format == GGUF_FMT_COUNT)
    throw WeightStoreError("unsupported GGUF tensor type " +
                           std::to_string(descriptor.type));
  const uint64_t rowBytes =
      ggufRowBytes(kQuantFormats[format], descriptor.inputSize);
  if (descriptor.plane0Bytes !=
      uint64_t{descriptor.outputSize} * rowBytes)
    throw WeightStoreError(
        "GGUF embedding rows are not native GGUF blocks: ple-table");
  weights.pleHash = pleHashFromHeader(pleHeader, layout, weights);
  if (descriptor.outputSize != weights.pleHash.tableRows)
    throw WeightStoreError("GGUF embedding does not match the layout: ple-table");
  PleTableSource table;
  table.rows = {"ple-table", descriptor.outputSize,
                static_cast<uint32_t>(rowBytes), planeOffset};
  table.planeBytes = descriptor.plane0Bytes;
  table.format = format;
  table.record = {"target/ple-table.bin", std::string(kPleTableMagic), 0, 0,
                  fileBytes, std::string(contentIdentity)};
  return table;
}

// The streamed table's store: its rows are the file's native row plane,
// read through the same open source the metadata came from. The cache
// holds RICHENGINE_QWEN4_PLE_CACHE_BYTES of rows (default 512 MiB) beside
// the staging and prefetch working memory.
[[nodiscard]] std::shared_ptr<SparseRowStore>
openPleRowStore(std::shared_ptr<const WeightSource> source,
                const PleTableSource &table, const TargetLayout &layout) {
  SparseRowStoreOptions options;
  options.cacheBytes = [] {
    if (const char *value = std::getenv("RICHENGINE_QWEN4_PLE_CACHE_BYTES")) {
      const uint64_t bytes = std::strtoull(value, nullptr, 10);
      if (bytes) return bytes;
    }
    return uint64_t{512} << 20;
  }();
  options.readers = std::make_shared<SsdReaders>(kSsdReaders);
  // One prefill chunk's row ids of stage scratch, and a chunk of read-ahead.
  const uint32_t stageRows =
      ExecutionLimits::prefillTokenBudget * layout.pleHeads();
  options.stageRows = stageRows;
  options.prefetchRows = stageRows;
  return std::make_shared<SparseRowStore>(table.rows,
                                          openRowReader(std::move(source)),
                                          std::move(options));
}

// The routed experts' streaming rule (Qwen4Exp.hpp). Streaming builds a
// PackedExpertStore and ExpertArena per layer. Prefill chunks run the
// streamed path (addStreamedMoeBlock): the staged GGUF tiles resolve routed
// experts through arena slot and chunk-address tables, while the shared
// expert stays resident. Verify and decode use the same arena route-first
// machinery. The policy helper chooses per geometry and host memory; the
// environment variable remains an explicit override in either direction.
[[nodiscard]] bool expertStreamingRequested(const TargetLayout &layout) {
  return qwen4ExpertStreamingEnabled(layout);
}

[[nodiscard]] uint64_t expertStreamBytes(const char *name, uint64_t fallback) {
  if (const char *value = std::getenv(name)) {
    const uint64_t bytes = std::strtoull(value, nullptr, 10);
    if (bytes) return bytes;
  }
  return fallback;
}

[[nodiscard]] uint64_t defaultQwen4ExpertArenaBytes(
    const metal::MetalBackend &backend) {
  // Forty-eight-gigabyte hosts have enough headroom for the wider streamed
  // expert working set; thirty-six-gigabyte hosts keep the smaller floor.
  // Replicated 32-token A/B at 48 GiB: 128 MiB beat 96 MiB by 18.8%
  // (21.67 vs 18.24 tok/s); 160 MiB added only 2.0% for 1.5 GiB more RSS.
  return backend.capabilities().physicalMemoryBytes >= (uint64_t{40} << 30)
             ? uint64_t{128} << 20
             : uint64_t{64} << 20;
}

[[nodiscard]] uint64_t expertStreamMiB(const char *name, uint64_t fallback) {
  if (const char *value = std::getenv(name)) {
    char *end = nullptr;
    const unsigned long long mib = std::strtoull(value, &end, 10);
    if (end != value && *end == '\0' && mib)
      return static_cast<uint64_t>(mib) << 20;
  }
  return fallback;
}

// Dynamic expert-capacity waterfill. Off by default while tier validation is
// in progress; the sustained harness enables it explicitly. `ARENA_BYTES` is
// the maximum capacity rather than the startup footprint in this mode.
[[nodiscard]] bool qwen4ExpertWaterfillEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_WATERFILL");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Host telemetry is a few Mach calls. Forty-eight arenas can stage within one
// decode cycle, so share a short-lived sample instead of multiplying syscalls.
[[nodiscard]] std::optional<uint64_t> qwen4ExpertHostAvailableMemory() {
  static std::mutex mutex;
  static std::optional<uint64_t> cached;
  static AwakeClock::time_point sampled;
  const std::lock_guard lock(mutex);
  const auto now = AwakeClock::now();
  if (!cached || now - sampled >= std::chrono::milliseconds(25)) {
    cached = richengine::engine::queryHotAvailableMemory();
    sampled = now;
  }
  return cached;
}

void configureQwen4ExpertWaterfill(ExpertArenaOptions &options) {
  if (!qwen4ExpertWaterfillEnabled()) return;
  options.waterfill = true;
  if (const char *value = std::getenv(
          "RICHENGINE_QWEN4_EXPERT_WATERFILL_PROACTIVE"))
    options.waterfillProactive = *value && std::string_view(value) != "0";
  options.waterfillInitialBytes = expertStreamMiB(
      "RICHENGINE_QWEN4_EXPERT_WATERFILL_MIN_MIB", uint64_t{224} << 20);
  options.waterfillMinimumSlots = 64;
  if (const char *value = std::getenv(
          "RICHENGINE_QWEN4_EXPERT_WATERFILL_MIN_SLOTS")) {
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end != value && *end == '\0' && parsed)
      options.waterfillMinimumSlots =
          static_cast<uint32_t>(std::min<unsigned long>(parsed, 512));
  }
  // The 12/20 GiB high-water marks are the sustained frontier policy. The
  // older 8/14 marks filled every layer's arena whenever large file-backed
  // reclaimable memory made the host look empty; at width two that monotonic
  // growth collided with the routed working set and compressed the host.
  options.waterfillFreezeAvailableBytes = expertStreamMiB(
      "RICHENGINE_QWEN4_EXPERT_WATERFILL_FREEZE_MIB", uint64_t{12} << 30);
  options.waterfillFullAvailableBytes = expertStreamMiB(
      "RICHENGINE_QWEN4_EXPERT_WATERFILL_FULL_MIB", uint64_t{20} << 30);
  options.hostAvailableMemory = qwen4ExpertHostAvailableMemory;
}

// Round-13c experiment: consume compacted GGUF expert sidecars without
// expanding them into padded arena slots. Off by default; the legacy readers
// and padded weight views remain the reference path.
[[nodiscard]] bool qwen4ExpertCompactNativeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_COMPACT_NATIVE");
    // Validated campaign default (byte-exact anchor 508cd5c671c9, +8.5%
    // replicated quality decode): on unless explicitly disabled.
    return !value || !*value || std::string_view(value) != "0";
  }();
  return enabled;
}

// The PLE tensors of a step's rows (upstream Qwen4Scratch's PLE fields):
// the gathered rows' table ids — CPU-computed for a prefill chunk
// (qwen4ExpPleRows), GPU-hashed for a resident table's verify step
// (ngram_embedding_hash) and host-computed for a streamed one's — the
// gathered rows themselves, their key and value projections and the
// gate's gated values and convolution inputs, whose tail the verify
// commit's history writer reads. pleSlots/pleStaging are the streamed
// table's: stage() fills them before the command that gathers them.
struct Qwen4PleScratch final {
  metal::MetalBuffer pleIndices;
  metal::MetalBuffer pleSlots;
  metal::MetalBuffer pleStaging;
  metal::MetalBuffer pleRows;
  metal::MetalBuffer pleValue;
  metal::MetalBuffer pleGate;
  metal::MetalBuffer pleGated;
  metal::MetalBuffer pleConvolution;
};

// The words of a row's QSA block bitmap over the served window, and a row's
// scores: one per block its bitmap covers (upstream maskWords/scoreStride).
uint32_t qsaMaskWords(const TargetLayout &layout) {
  return (layout.maximumContextTokens / BLOCK_INDEXER_BLOCK +
          BLOCK_INDEXER_TILE_SLACK + 31) /
         32;
}
uint32_t qsaScoreStride(const TargetLayout &layout) {
  return qsaMaskWords(layout) * 32;
}
// The entries of one eight-row tile's block list (upstream listStride).
uint32_t qsaListStride(const TargetLayout &layout) {
  return kv::kSparseTileRows * (layout.indexerTopBlocks + 1);
}
// The blocks whose last row is one of `rows` rows from `position` (upstream
// blockCount).
uint32_t qsaBlockCount(uint64_t position, uint32_t rows) {
  return static_cast<uint32_t>((position + rows) / BLOCK_INDEXER_BLOCK -
                               position / BLOCK_INDEXER_BLOCK);
}
// The verify lane's record slots in the records scratch.
constexpr uint32_t kQsaLaneRecords =
    (RICHENGINE_TREE_VERIFY_NODES + BLOCK_INDEXER_BLOCK - 1) /
    BLOCK_INDEXER_BLOCK;
// A prefill chunk's rows the QSA selection scores at once (upstream
// kPrefillScoreRows; one window, so no stretch adjustment).
constexpr uint32_t kPrefillScoreRows = 256;

// The hyper-connected step scratch of a prefill chunk or a verify step
// (upstream Qwen4Steps' per-phase tensors): the fp32 residual streams, the
// mix intermediates (normalized/low/gate rows and the injection weights),
// the branch target and the QSA indexer's projections, pooled-key sources,
// scores, bitmaps, block lists and block records.
struct Qwen4StepScratch final {
  metal::MetalBuffer streams;
  metal::MetalBuffer normalized;
  metal::MetalBuffer low;
  metal::MetalBuffer gate;
  metal::MetalBuffer weights;
  metal::MetalBuffer branch;
  metal::MetalBuffer zeros;
  metal::MetalBuffer indexerQuery;
  metal::MetalBuffer indexerKey;
  metal::MetalBuffer qsaQueries;
  metal::MetalBuffer qsaKeys;
  metal::MetalBuffer qsaScores;
  metal::MetalBuffer qsaMask;
  metal::MetalBuffer qsaLists;
  metal::MetalBuffer qsaListCounts;
  metal::MetalBuffer qsaBlockKeys;
  metal::MetalBuffer qsaRowMasks;
  metal::MetalBuffer records;
};

Qwen4StepScratch stepScratch(metal::MetalBackend &backend,
                             const TargetLayout &layout, uint64_t rows,
                             bool decode) {
  const auto buffer = [&](uint64_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  const ops::HyperShape hs{layout.hiddenSize, layout.hyperConnections,
                           layout.hyperRank};
  const uint32_t streams = layout.streamWidth();
  const uint32_t queryWidth =
      layout.indexerHeads * layout.indexerHeadDimension;
  const uint32_t maskWords = qsaMaskWords(layout);
  const uint32_t listStride = qsaListStride(layout);
  const uint64_t lanes = ExecutionLimits::maximumBatchWidth;
  Qwen4StepScratch scratch;
  scratch.streams =
      buffer(ops::HyperConnection::streamBytes(hs, rows), "qwen4-streams");
  scratch.normalized =
      buffer(rows * streams * sizeof(uint16_t), "qwen4-normalized");
  scratch.low =
      buffer(rows * layout.hyperRank * sizeof(uint16_t), "qwen4-low");
  scratch.gate = buffer(rows * streams * sizeof(uint16_t), "qwen4-gate");
  scratch.weights =
      buffer(rows * layout.hyperConnections * sizeof(float),
             "qwen4-weights");
  scratch.branch =
      buffer(rows * layout.hiddenSize * sizeof(uint16_t), "qwen4-branch");
  scratch.zeros =
      buffer(rows * layout.hiddenSize * sizeof(uint16_t), "qwen4-zeros");
  scratch.indexerQuery =
      buffer(rows * queryWidth * sizeof(float), "qwen4-indexer-query");
  scratch.indexerKey = buffer(
      rows * layout.indexerHeadDimension * sizeof(float), "qwen4-indexer-key");
  scratch.qsaQueries =
      buffer(rows * queryWidth * sizeof(uint16_t), "qwen4-qsa-queries");
  // A decode step keeps every attention layer's raw keys (its commit reads
  // them after the last); a prefill chunk's are the layer it runs.
  scratch.qsaKeys = buffer(
      (decode ? uint64_t{layout.attentionLayerCount()} * lanes *
                    ExecutionLimits::targetVerifyRows
              : rows) *
          layout.indexerHeadDimension * sizeof(uint16_t),
      "qwen4-qsa-keys");
  const uint64_t scoreRows =
      decode ? lanes * ExecutionLimits::targetVerifyRows
             : uint64_t{kPrefillScoreRows};
  scratch.qsaScores = buffer(scoreRows * qsaScoreStride(layout) * sizeof(float),
                             "qwen4-qsa-scores");
  scratch.qsaMask =
      buffer(rows * maskWords * sizeof(uint32_t), "qwen4-qsa-mask");
  scratch.qsaLists = buffer(
      (rows * (listStride / kv::kSparseTileRows) + lanes * listStride) *
          sizeof(uint32_t),
      "qwen4-qsa-lists");
  scratch.qsaListCounts =
      buffer((rows + lanes) * sizeof(uint32_t), "qwen4-qsa-list-counts");
  if (decode) {
    scratch.qsaBlockKeys = buffer(
        uint64_t{layout.attentionLayerCount()} * lanes *
            ExecutionLimits::targetVerifyRows * layout.indexerHeadDimension *
            sizeof(uint16_t),
        "qwen4-qsa-block-keys");
    scratch.qsaRowMasks =
        buffer(rows * sizeof(uint32_t), "qwen4-qsa-row-masks");
  }
  scratch.records = buffer(
      (decode ? lanes * kQsaLaneRecords
              : rows / BLOCK_INDEXER_BLOCK + lanes) *
          sizeof(BlockIndexerBlock),
      "qwen4-qsa-records");
  std::memset(scratch.zeros.contents(), 0, scratch.zeros.sizeBytes());
  return scratch;
}

// The qwen4exp layer encoder's per-pass prefill state, carried in
// PrefillStep::extension: each sequence's sparse attention plan (the
// block-list kernels, which take a zero-stride AttentionBlocks for rows
// that keep every block) and the record offset its blocks wrote into the
// scratch in beginPrefill.
struct Qwen4PrefillExtension final {
  std::vector<ops::PrefillAttentionPlan> sparseAttention;
  std::vector<uint32_t> recordOffsets;
};

// The same for a verify step: the lanes' sparse plan.
struct Qwen4VerifyExtension final {
  std::optional<ops::VerifyAttentionPlan> sparseAttention;
};

Qwen4PleScratch pleScratch(metal::MetalBackend &backend,
                           const TargetLayout &layout, uint64_t rows,
                           uint32_t rowBytes, bool streaming) {
  const auto buffer = [&](uint64_t bytes, const char *label) {
    return backend.allocateBuffer(bytes, metal::BufferStorage::Shared, label);
  };
  Qwen4PleScratch scratch;
  scratch.pleIndices = buffer(
      rows * layout.pleHeads() * sizeof(uint32_t), "qwen4-ple-indices");
  if (streaming) {
    // The staged table's gather reads slots of pleStaging's rows: one
    // staged row and one slot per row id the step can name.
    const uint64_t ids = rows * layout.pleHeads();
    scratch.pleSlots = buffer(ids * sizeof(uint32_t), "qwen4-ple-slots");
    scratch.pleStaging = buffer(ids * rowBytes, "qwen4-ple-staging");
  }
  scratch.pleRows = buffer(rows * layout.pleWidth() * sizeof(uint16_t),
                           "qwen4-ple-rows");
  scratch.pleValue = buffer(rows * layout.hiddenSize * sizeof(uint16_t),
                            "qwen4-ple-value");
  scratch.pleGate = buffer(rows * layout.streamWidth() * sizeof(uint16_t),
                           "qwen4-ple-gate");
  scratch.pleGated = buffer(rows * layout.streamWidth() * sizeof(float),
                            "qwen4-ple-gated");
  scratch.pleConvolution =
      buffer(rows * layout.streamWidth() * sizeof(uint16_t),
             "qwen4-ple-convolution");
  return scratch;
}

} // namespace

[[nodiscard]] bool qwen4ExpertStreamStatsEnabled();

// Passive causal-router precision measurement: ranked union-probability
// predictions made for a layer are matched against its exact union when it
// arrives. Measurement only — nothing routes, stages, or publishes by it.
[[nodiscard]] bool qwen4ExpertRouterProbeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_ROUTER_PROBE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}
// Opt-in fusion of causal-router membership scores into the horizon
// prediction ranking (they are combined with the count-table temporal
// scores). Off by default until measured.
[[nodiscard]] bool qwen4ExpertCausalFusionEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_CAUSAL_FUSION");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Experiment: extend the horizon ranking past positive count-table scores
// with dense marginal-frequency (column-sum) ordering. Count tables are
// sparse — most experts score zero — which caps staged starts at ~2/batch
// regardless of horizon width. Upstream reads hundreds of experts per layer
// in summed-weight order and wins by volume, not precision. Off by default.
[[nodiscard]] bool qwen4ExpertHorizonVolumeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_HORIZON_VOLUME");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// R3 admission ablation: never displace an admitted entry for a newcomer.
// Displacement re-reads churned the pool in r24 (evict 13.44 vs admit 2.07);
// with it off, entries leave only through exact-routing retirement.
[[nodiscard]] bool qwen4ExpertR3NoDisplaceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_R3_NODISPLACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// One bounded spin thread beside a stageReady wait keeps the GPU clocked
// while exact expert bytes stage. The wait remains the correctness fallback;
// the spin bridges the host-publication window so that fallback is normally
// already satisfied when its command piece starts. Set the escape hatch to 0
// to disable the bridge and restore the plain shared-event ordering.
[[nodiscard]] bool qwen4ExpertStageSpinEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGE_SPIN");
    if (!value) return true;
    return *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Large finite bridge budget. One system-scope polling iteration is far
// cheaper than a compute pass; 2^20 iterations is long enough to cover the
// normal exact-staging window and the timer-coalesced wake range, while a
// SIGKILL-adjacent wedge still drains without relying on host teardown code.
[[nodiscard]] uint32_t qwen4ExpertStageSpinLoads() {
  static const uint32_t loads = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGE_SPIN_LOADS");
    if (!value || !*value) return 1u << 20;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    return end != value && parsed > 0 && parsed <= UINT32_MAX
               ? static_cast<uint32_t>(parsed)
               : 1u << 20;
  }();
  return loads;
}

// Poll even when the device snapshot classifies the step as resident-owned.
// That is the canonical bubble case: exact staging has no bytes to copy, but
// the fallback event still needs the CPU publication to have happened before
// the wait piece can consume it without entering the driver's slow wake path.
// Disable only as an A/B diagnostic.
[[nodiscard]] bool qwen4ExpertStageSpinAllResident() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGE_SPIN_ALLRESIDENT");
    if (!value) return true;
    return *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Publish exact staging as soon as stageSplit has made the demand bytes and
// slot tables visible. Speculative launches and bookkeeping then overlap the
// GPU pass instead of extending its host-side readiness latency. Default on;
// either spelling is accepted as the measurement kill-switch.
[[nodiscard]] bool qwen4ExpertReadyFirstEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENENGINE_EXPERT_READY_FIRST");
    if (!value) value = std::getenv("RICHENGINE_QWEN4_EXPERT_READY_FIRST");
    if (!value) return true;
    return *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Device-classified resident fast path. The grouping snapshots the arena
// slot table and runs an all-resident step without the route -> host -> event
// round-trip; mixed hit/miss steps use the existing per-batch fallback.
[[nodiscard]] bool qwen4ExpertResidentFastPathEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_RESIDENT_FASTPATH");
    if (!value) return true;
    return *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Publishes completion to the GPU spin. The release store orders every byte
// and slot-table write stageSplit already made. The shared event remains the
// correctness fallback; this device-visible release is what lets the bounded
// bridge finish after that fallback has already been signaled.
void publishExpertStageSpin(const metal::MetalBuffer &buffer, uint64_t value) {
  if (!buffer) return;
  auto *released = static_cast<uint64_t *>(buffer.contents());
  if (!released) return;
  std::atomic_ref<uint64_t>(*released).store(value, std::memory_order_release);
}

// Publishes teardown/error cancellation independently of data release. The
// second device-visible word is generation-tagged so stale cancellation from an
// older step cannot release a future spin; equality (or a later generation in
// modular order) names exactly the in-flight job being abandoned.
void cancelExpertStageSpin(const metal::MetalBuffer &buffer, uint64_t value) {
  if (!buffer) return;
  auto *words = static_cast<uint64_t *>(buffer.contents());
  if (!words) return;
  std::atomic_ref<uint64_t>(words[1]).store(value, std::memory_order_release);
}

struct ExpertStageSpinParams final {
  uint64_t value = 0;
  uint64_t loads = 0;
};

struct ExpertStageConditionalSpinParams final {
  uint64_t value = 0;
  uint32_t control = 0;
  uint32_t spins = 0;
  uint32_t flags = 0;
  uint32_t reserved = 0;
};

// The decode side of qwen4exp expert streaming: layer-striped staging
// workers plus the shared events that let one Metal command span routing, CPU-side
// exact-union staging and the hit/miss expert passes. This is the qwen4exp
// specialization of Nemotron's asynchronous staging pipeline. Exact routing
// remains authoritative; prediction can only change when bytes arrive, never
// which experts execute.
[[nodiscard]] bool qwen4ExpertR3PipelineEnabled();
[[nodiscard]] bool qwen4ExpertPrefillPrimeEnabled();

struct Qwen4ExpExpertStreamAsync {
  static constexpr uint32_t kMaxAsyncBatches = 4;
  // Adjacent MoE layers own independent arenas and stores. Alternating their
  // exact-demand stage jobs across two workers lets the next layer's SSD
  // batch enter the reader pool while the previous batch drains, without
  // ever reordering two batches of one layer.
  static constexpr uint32_t kStageWorkers = 2;

  // CPU-published compact launch state of one asynchronous batch. The
  // indexed streamed kernels read only the tiles a hit or miss repetition
  // owns, instead of scanning the grouping's maximum tile grid twice.
  struct CompactBatchBuffers final {
    metal::MetalBuffer storage;
    metal::MetalBuffer hitIndices;
    metal::MetalBuffer missIndices;
    metal::MetalBuffer hitCount;
    metal::MetalBuffer missCount;
    metal::MetalBuffer hitGateUpGrid;
    metal::MetalBuffer hitDownGrid;
    metal::MetalBuffer missGateUpGrid;
    metal::MetalBuffer missDownGrid;
    uint32_t capacity = 0;
  };

  struct DecodeLayerEvents final {
    metal::SharedEvent routeReady;
    metal::SharedEvent predictionReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches> hitsReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches> stageReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches> hitDone;
    std::array<metal::SharedEvent, kMaxAsyncBatches - 1> passDone;
    std::array<metal::SharedEvent, kMaxAsyncBatches> missChunkReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches> guReady;
    std::array<CompactBatchBuffers, kMaxAsyncBatches> compact;
    std::array<CompactBatchBuffers, kMaxAsyncBatches> compactChunk;
    // Device-side resident classification of this step, snapshotted before
    // exact staging can mutate the arena's host-published slot table.
    CompactBatchBuffers residentCompact;
    metal::MetalBuffer residentSlots;
    metal::MetalBuffer residentControl;
    // One cache line apart so four batch spins never contend for one line.
    std::array<metal::MetalBuffer, kMaxAsyncBatches> hitSpin;
    std::array<metal::MetalBuffer, kMaxAsyncBatches> stageSpin;
    uint64_t serial = 0;
  };

  struct PredictionBuffers final {
    metal::MetalBuffer scores;
    metal::MetalBuffer ids;
    metal::MetalBuffer weights;
    uint32_t rows = 0;
  };

  struct AsyncStageJob final {
    uint32_t layer = 0;
    std::shared_ptr<ExpertArena> arena;
    std::shared_ptr<PackedExpertStore> store;
    std::shared_ptr<ExpertStagingPool> stagingPool;
    std::vector<uint32_t> ids;
    uint64_t load = 0;
    bool finalBatch = false;
    uint32_t tableIndex = 0;
    metal::SharedEvent hitsReady;
    metal::SharedEvent ready;
    metal::SharedEvent missChunkReady;
    metal::SharedEvent guReady;
    metal::MetalBuffer hitSpin;
    metal::MetalBuffer stageSpin;
    uint64_t value = 0;
    uint64_t spinSyncId = 0;
    // Publication token of exact-staging completion for this layer. R3 uses
    // it to let a late speculative-router callback launch without jumping
    // ahead of exact demand while exact staging is still active.
    std::shared_ptr<std::atomic<uint64_t>> exactStaged;
    // Full same-layer temporal ranking computed when exact routing became
    // visible. Only the final batch carries it; the stage worker launches the
    // still-missing head after exact demand retires/prunes the prior horizon.
    std::shared_ptr<const std::vector<uint32_t>> horizonOrder;
    uint32_t horizonWidth = 0;
    uint64_t horizonTargetStep = 0;
  };

  struct LookaheadJob final {
    std::shared_ptr<PackedExpertStore> store;
    uint64_t prefetchEpoch = 0;
    std::vector<uint32_t> ids;
  };

  struct ExactRouteSnapshot final {
    uint64_t value = 0;
    std::shared_ptr<const std::vector<uint32_t>> ids;
    std::shared_ptr<const std::vector<float>> scores;
  };

  // One candidate in R3's unified speculative admission queue. Urgency is a
  // deadline class, not a predictor weight: same-step cross-block experts
  // must complete within this layer stream, wraparound cross-block experts
  // early in the next step, and same-layer horizon experts by the next step.
  // Inside one deadline class normalized predictor scores order admission.
  struct R3SpeculationCandidate final {
    uint32_t layer = 0;
    uint32_t expert = 0;
    float score = 0.0F;
    uint32_t urgency = 0;
    uint64_t targetStep = 0;
    uint64_t generation = 0;
    bool admitted = false;
  };

  static uint64_t r3Key(uint32_t layer, uint32_t expert) noexcept {
    return (uint64_t{layer} << 32) | expert;
  }

  static bool r3Outranks(const R3SpeculationCandidate &a,
                         const R3SpeculationCandidate &b) noexcept {
    if (a.urgency != b.urgency) return a.urgency < b.urgency;
    if (a.score != b.score) return a.score > b.score;
    if (a.generation != b.generation) return a.generation > b.generation;
    if (a.layer != b.layer) return a.layer < b.layer;
    return a.expert < b.expert;
  }

  // The stream's layer tables are fixed after weight loading. The scheduler
  // copies the shared owners once rather than threading model weights through
  // every Metal callback and staging worker job.
  void configureExpertLayers(
      const std::vector<std::shared_ptr<ExpertArena>> &arenas,
      const std::vector<std::shared_ptr<PackedExpertStore>> &stores,
      std::shared_ptr<ExpertStagingPool> pool) {
    const std::lock_guard lock(r3Mutex);
    r3Arenas = arenas;
    r3Stores = stores;
    r3Pool = std::move(pool);
  }

  // Exact routing resolves every prediction targeting this layer/step. The
  // pool performs the actual halt in stageSplit; this metadata retirement
  // keeps admission from refilling resolved entries in the narrow window
  // before the worker reaches exact staging. Demanded future-targeted entries
  // are dropped too because their bytes now belong to the exact arena path.
  void retireR3Layer(uint32_t layer, uint64_t exactStep,
                     std::span<const uint32_t> exactExperts) {
    const std::lock_guard lock(r3Mutex);
    for (const uint32_t expert : exactExperts)
      r3Candidates.erase(r3Key(layer, expert));
    for (auto it = r3Candidates.begin(); it != r3Candidates.end();) {
      R3SpeculationCandidate &candidate = it->second;
      if (candidate.layer == layer && candidate.targetStep <= exactStep) {
        it = r3Candidates.erase(it);
        continue;
      }
      // A merged same-step candidate that survived only because a predictor
      // also named it for the next step no longer has a same-step deadline.
      // Demote it out of urgency class zero rather than letting a stale
      // deadline outrank fresh evidence forever.
      if (candidate.layer == layer && candidate.targetStep > exactStep &&
          candidate.urgency == 0)
        candidate.urgency = 1;
      ++it;
    }
  }

  void offerR3Candidates(std::span<const R3SpeculationCandidate> fresh) {
    if (fresh.empty()) return;
    const std::lock_guard lock(r3Mutex);
    for (const R3SpeculationCandidate &candidate : fresh) {
      if (candidate.layer >= r3Stores.size() || !r3Stores[candidate.layer] ||
          candidate.layer >= r3Arenas.size() || !r3Arenas[candidate.layer])
        continue;
      const uint64_t key = r3Key(candidate.layer, candidate.expert);
      const auto found = r3Candidates.find(key);
      if (found == r3Candidates.end()) {
        r3Candidates.emplace(key, candidate);
        continue;
      }
      R3SpeculationCandidate &held = found->second;
      // Predictor families can name the same bytes for different deadlines.
      // Keep the shortest deadline as admission urgency, the freshest score
      // inside that deadline class, and the furthest deadline as storage
      // lifetime. The last part is essential: a same-step cross prediction
      // must not cause a correct horizon entry to be retired merely because
      // the current step's exact routing resolved.
      R3SpeculationCandidate merged = held;
      if (candidate.urgency < held.urgency ||
          (candidate.urgency == held.urgency &&
           candidate.generation >= held.generation))
        merged.score = candidate.score;
      merged.urgency = std::min(held.urgency, candidate.urgency);
      merged.targetStep = std::max(held.targetStep, candidate.targetStep);
      merged.generation = std::max(held.generation, candidate.generation);
      bool admitted = held.admitted;
      if (admitted && held.targetStep != merged.targetStep) {
        std::shared_ptr<ExpertStagingPool> pool = r3Pool;
        if (!pool || !pool->setTargetStep(merged.layer, merged.expert,
                                          merged.targetStep)) {
          // A retired or already-pruned entry cannot represent the fresher
          // deadline. Drop the stale admission marker so the unified queue
          // may start the bytes again once their old slot drains.
          merged.admitted = false;
          r3Candidates.erase(key);
          r3Candidates.emplace(key, merged);
          continue;
        }
      }
      merged.admitted = admitted;
      held = merged;
    }
  }

  // Fill every free staging slot from the globally ranked pending set. Exact
  // demand never waits here: background reads yield inside SsdReaders, and
  // replacement only retires lower-ranked speculation. Admission is grouped
  // by (layer,target) because the pool starts one store/target per call, but
  // the scan order is the single global ranking above.
  void admitR3Speculation(ExpertStagingPool *pool) {
    if (!pool) return;
    const std::lock_guard lock(r3Mutex);
    std::vector<uint64_t> order;
    order.reserve(r3Candidates.size());
    for (const auto &[key, unused] : r3Candidates) {
      (void)unused;
      order.push_back(key);
    }
    std::sort(order.begin(), order.end(), [&](uint64_t a, uint64_t b) {
      return r3Outranks(r3Candidates.at(a), r3Candidates.at(b));
    });
    uint32_t evictions = 0;
    std::unordered_set<uint64_t> evictedKeys;
    struct AdmissionGroup final {
      uint32_t layer = 0;
      uint64_t targetStep = 0;
      std::vector<uint32_t> ids;
      std::vector<uint64_t> keys;
    };
    // Pool admission is necessarily batched by store and target step. Build
    // those batches without losing the global scan order: each group starts
    // at its highest-ranked member, and members inside it remain globally
    // ranked rather than merely contiguous in the sorted key vector.
    std::vector<AdmissionGroup> groups;
    for (const uint64_t key : order) {
      const auto heldAt = r3Candidates.find(key);
      R3SpeculationCandidate &candidate = heldAt->second;
      if (candidate.admitted) continue;
      // Exact-demand metadata retirement can erase a candidate while its
      // future-targeted pool entry legitimately survives. Heal that metadata
      // here instead of letting start() silently skip the existing entry on
      // every activation. The same call also reconciles a live entry first
      // admitted by the other predictor family.
      if (pool->setTargetStep(candidate.layer, candidate.expert,
                              candidate.targetStep)) {
        candidate.admitted = true;
        continue;
      }
      if (candidate.layer >= r3Arenas.size() ||
          !r3Arenas[candidate.layer])
        continue;
      if (r3Arenas[candidate.layer]->slotOf(candidate.expert) != UINT32_MAX)
        continue;
      auto group = std::find_if(
          groups.begin(), groups.end(), [&](const AdmissionGroup &held) {
            return held.layer == candidate.layer &&
                   held.targetStep == candidate.targetStep;
          });
      if (group == groups.end()) {
        groups.push_back({candidate.layer, candidate.targetStep, {}, {}});
        group = std::prev(groups.end());
      }
      group->ids.push_back(candidate.expert);
      group->keys.push_back(key);
    }

    for (const AdmissionGroup &group : groups) {
      const uint32_t layer = group.layer;
      const uint64_t targetStep = group.targetStep;
      const std::vector<uint32_t> &ids = group.ids;
      const std::vector<uint64_t> &keys = group.keys;
      if (ids.empty() || layer >= r3Stores.size() || !r3Stores[layer])
        continue;

      uint32_t freeSlots = pool->freeCapacity();
      // A higher-ranked newcomer may displace the worst lower-ranked entry,
      // mirroring upstream's retirement of the old read-ahead plan. Do not
      // mass-evict entries whose taken writes have not drained: their slots
      // will become free on a later layer activation anyway.
      while (!qwen4ExpertR3NoDisplaceEnabled() && ids.size() > freeSlots &&
             evictions < 16) {
        const R3SpeculationCandidate &incoming = r3Candidates.at(keys.front());
        auto worst = r3Candidates.end();
        for (auto it = r3Candidates.begin(); it != r3Candidates.end(); ++it) {
          if (!it->second.admitted) continue;
          if (worst == r3Candidates.end() || r3Outranks(worst->second, it->second))
            worst = it;
        }
        if (worst == r3Candidates.end() ||
            !r3Outranks(incoming, worst->second))
          break;
        const uint32_t before = freeSlots;
        const uint64_t worstKey = worst->first;
        pool->retireExpert(worst->second.layer, worst->second.expert);
        evictedKeys.insert(worstKey);
        ++evictions;
        r3EvictedExperts.fetch_add(1, std::memory_order_relaxed);
        freeSlots = pool->freeCapacity();
        if (freeSlots == before) break;
      }
      if (!freeSlots) continue;
      const uint64_t epoch = pool->layerEpoch(layer);
      std::vector<uint32_t> started;
      started.reserve(ids.size());
      const uint32_t count = pool->start(
          layer, r3Stores[layer], std::span<const uint32_t>(ids), epoch,
          targetStep, &started);
      if (!count) continue;
      stagingStartedExperts.fetch_add(count, std::memory_order_relaxed);
      r3AdmittedExperts.fetch_add(count, std::memory_order_relaxed);
      predictionBatches.fetch_add(1, std::memory_order_relaxed);
      predictedExperts.fetch_add(ids.size(), std::memory_order_relaxed);
      for (const uint32_t expert : started) {
        const auto admitted = r3Candidates.find(r3Key(layer, expert));
        if (admitted != r3Candidates.end()) admitted->second.admitted = true;
      }
      if (qwen4ExpertStageTraceEnabled())
        fprintf(stderr,
                "qwen4expert-stage-event type=r3-admit layer=%u target=%llu t=%llu queued=%zu started=%u free=%u evictions=%u pending=%zu\n",
                layer, static_cast<unsigned long long>(targetStep),
                static_cast<unsigned long long>(qwen4ExpertTraceUs()),
                ids.size(), count, freeSlots, evictions, r3Candidates.size());
    }
    for (const uint64_t key : evictedKeys) r3Candidates.erase(key);
  }

  // Accumulate exact prefill routing popularity for the cold-transition
  // priming experiment. The counts are evidence only: they never feed the
  // router, and the prefill path already read the same CPU-visible routing
  // table for its authoritative union before this hint scans it.
  void recordPrefillRouting(uint32_t layer,
                            const metal::MetalBuffer &selectedExperts,
                            uint32_t rows, uint32_t routes, uint32_t experts) {
    if (!rows || !routes || !experts) return;
    const auto *ids = static_cast<const uint32_t *>(selectedExperts.contents());
    if (!ids) return;
    const std::lock_guard lock(predictionMutex);
    if (prefillFrequency.size() <= layer) prefillFrequency.resize(layer + 1);
    std::vector<uint32_t> &frequency = prefillFrequency[layer];
    if (frequency.empty()) frequency.assign(experts, 0);
    if (frequency.size() != experts) return;
    for (uint64_t i = 0; i < uint64_t{rows} * routes; ++i) {
      const uint32_t expert = ids[i];
      if (expert < experts && frequency[expert] != UINT32_MAX)
        ++frequency[expert];
    }
    prefillPrimeGeneration.fetch_add(1, std::memory_order_relaxed);
  }

  // Copy one layer's prefill popularity as a score vector. Raw counts are
  // sufficient for ranking; callers decide whether temporal evidence exists
  // and whether these counts are only a cold-start fallback.
  void addPrefillFrequencyScores(uint32_t layer, uint32_t experts,
                                 std::vector<float> &scores) {
    scores.assign(experts, 0.0F);
    const std::lock_guard lock(predictionMutex);
    if (layer >= prefillFrequency.size()) return;
    const std::vector<uint32_t> &frequency = prefillFrequency[layer];
    if (frequency.size() != experts) return;
    for (uint32_t expert = 0; expert < experts; ++expert)
      scores[expert] = static_cast<float>(frequency[expert]);
  }

  // Claims the right to issue staging for one completed prefill evidence
  // generation. A later prefill increments the generation and may prime the
  // next prefill-to-decode transition without re-priming every verify step.
  bool claimPrefillPrimeGeneration(uint64_t &generation) {
    generation = prefillPrimeGeneration.load(std::memory_order_acquire);
    if (!generation) return false;
    uint64_t issued = prefillPrimeIssued.load(std::memory_order_acquire);
    return issued != generation &&
           prefillPrimeIssued.compare_exchange_strong(
               issued, generation, std::memory_order_acq_rel);
  }

  // Store one ranked causal-router prediction for a layer. Measurement
  // only, behind RICHENGINE_QWEN4_ROUTER_PROBE.
  void recordRouterProbe(uint32_t layer, uint64_t value,
                         const std::shared_ptr<std::vector<uint32_t>> &ranked,
                         std::shared_ptr<std::vector<float>> membership = {}) {
    if (layer >= probeRouterPredictions.size()) return;
    const std::lock_guard lock(predictionMutex);
    probeRouterPredictions[layer].value = value;
    probeRouterPredictions[layer].ids = ranked;
    probeRouterPredictions[layer].scores = std::move(membership);
  }
  // Causal-router union-membership scores of this step's prediction for a
  // layer, for fusing into horizon ranking. Empty when none is fresh.
  void addCausalScores(uint32_t layer, uint64_t value, uint32_t experts,
                       std::vector<float> &out) {
    if (layer >= probeRouterPredictions.size()) return;
    const std::lock_guard lock(predictionMutex);
    const auto &probe = probeRouterPredictions[layer];
    if (!probe.scores || (probe.value != value &&
                          probe.value + 1 != value)) return;
    if (probe.scores->size() != experts) return;
    for (uint32_t expert = 0; expert < experts; ++expert)
      out[expert] += (*probe.scores)[expert];
  }

  // Learn exact-routing conditional statistics. The cross table is same-step
  // source-exact -> target-exact; the temporal table is same-layer step-t
  // exact -> step-t+1 exact. Each dense uint16 table family is about 24 MiB
  // for the production model. Updates never affect which experts execute.
  void recordExactRouting(uint32_t layer, uint64_t value,
                          const std::shared_ptr<std::vector<uint32_t>> &ids,
                          uint32_t experts) {
    if (!ids || layer >= exactRoutes.size()) return;
    const std::lock_guard lock(predictionMutex);
    // Measurement experiment: age same-layer transition evidence so routing
    // associations from earlier prompts do not dominate the current context.
    // Zero disables aging; otherwise the table halves once every N decode
    // steps. This changes prediction and victim ordering only, never bytes.
    static const uint32_t temporalAgeSteps = [] {
      if (const char *text = std::getenv("RICHENGINE_QWEN4_EXPERT_TEMPORAL_AGE_STEPS")) {
        char *end = nullptr;
        const unsigned long parsed = std::strtoul(text, &end, 10);
        if (end != text && *end == '\0')
          return static_cast<uint32_t>(std::min<unsigned long>(parsed, 1024));
      }
      return uint32_t{0};
    }();
    if (temporalAgeSteps && value % temporalAgeSteps == 0 &&
        layer < predictionTemporal.size() &&
        predictionTemporal[layer].size() == size_t{experts} * experts) {
      for (uint16_t &count : predictionTemporal[layer])
        count = static_cast<uint16_t>(count >> 1);
    }
    const ExactRouteSnapshot previous = exactRoutes[layer];
    exactRoutes[layer].value = value;
    exactRoutes[layer].ids = ids;

    // Passive router-precision probe: score the stored causal prediction for
    // this layer against the exact union that just arrived. Recall at widths
    // 4/8/16/32 is overlap normalized by exact-union size.
    if (layer < probeRouterPredictions.size() &&
        probeRouterPredictions[layer].ids &&
        probeRouterPredictions[layer].value == value) {
      const std::vector<uint32_t> &predicted = *probeRouterPredictions[layer].ids;
      static const uint32_t widths[4] = {4, 8, 16, 32};
      uint32_t hits[4] = {0, 0, 0, 0};
      uint32_t novelHits32 = 0, novelTotal = 0, repeatHits32 = 0, repeatTotal = 0;
      const uint32_t limit32 = std::min<uint32_t>(32, predicted.size());
      for (const uint32_t expert : *ids) {
        bool covered32 = false;
        for (uint32_t at = 0; at < limit32; ++at) {
          if (predicted[at] == expert) {
            covered32 = true;
            break;
          }
        }
        for (uint32_t width = 0; width < 4; ++width) {
          if (!covered32 && widths[width] >= 32) continue;
          const uint32_t limit = std::min<uint32_t>(widths[width], predicted.size());
          bool hit = false;
          for (uint32_t at = 0; at < limit; ++at) {
            if (predicted[at] == expert) {
              hit = true;
              break;
            }
          }
          if (hit) ++hits[width];
        }
        // Repeat = present in the previous step's exact union of this layer
        // (cache-warm temporally); novel = not. The novel split is the
        // precision that matters for speculative byte movement.
        bool repeat = false;
        if (previous.ids) {
          for (const uint32_t earlier : *previous.ids) {
            if (earlier == expert) {
              repeat = true;
              break;
            }
          }
        }
        if (repeat) {
          ++repeatTotal;
          if (covered32) ++repeatHits32;
        } else {
          ++novelTotal;
          if (covered32) ++novelHits32;
        }
      }
      probeBatches.fetch_add(1, std::memory_order_relaxed);
      probeUnionExperts.fetch_add(ids->size(), std::memory_order_relaxed);
      probeOverlap4.fetch_add(hits[0], std::memory_order_relaxed);
      probeOverlap8.fetch_add(hits[1], std::memory_order_relaxed);
      probeOverlap16.fetch_add(hits[2], std::memory_order_relaxed);
      probeOverlap32.fetch_add(hits[3], std::memory_order_relaxed);
      probeNovelTotal.fetch_add(novelTotal, std::memory_order_relaxed);
      probeNovelHits32.fetch_add(novelHits32, std::memory_order_relaxed);
      probeRepeatTotal.fetch_add(repeatTotal, std::memory_order_relaxed);
      probeRepeatHits32.fetch_add(repeatHits32, std::memory_order_relaxed);
    }

    // Passive temporal-predictor probe: score the transition table exactly
    // as horizon would have scored it when the previous step arrived, before
    // this step's exact union trains another transition. This measures
    // predictor recall independently of arena capacity or staging bytes.
    static const bool temporalProbe = [] {
      const char *value = std::getenv("RICHENGINE_QWEN4_TEMPORAL_PROBE");
      return value && *value && std::string_view(value) != "0";
    }();
    if (temporalProbe && previous.ids && previous.value + 1 == value &&
        layer < predictionTemporal.size()) {
      const std::vector<uint16_t> &table = predictionTemporal[layer];
      if (table.size() == size_t{experts} * experts) {
        static const float persistence = [] {
          const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PERSISTENCE");
          return value ? static_cast<float>(std::atof(value)) : 0.5F;
        }();
        std::vector<float> scores(experts, 0.0F);
        for (const uint32_t sourceExpert : *previous.ids) {
          if (sourceExpert >= experts) continue;
          if (persistence > 0.0F) scores[sourceExpert] += persistence;
          const size_t row = size_t{sourceExpert} * experts;
          for (uint32_t expert = 0; expert < experts; ++expert)
            scores[expert] += static_cast<float>(table[row + expert]);
        }
        std::vector<uint32_t> order;
        order.reserve(experts);
        for (uint32_t expert = 0; expert < experts; ++expert)
          if (scores[expert] > 0.0F) order.push_back(expert);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
          return scores[a] > scores[b];
        });
        std::vector<uint8_t> current(experts, uint8_t{0});
        std::vector<uint8_t> repeated(experts, uint8_t{0});
        for (const uint32_t expert : *ids)
          if (expert < experts) current[expert] = 1;
        for (const uint32_t expert : *previous.ids)
          if (expert < experts) repeated[expert] = 1;
        uint32_t repeatHits = 0;
        for (const uint32_t expert : *ids)
          if (expert < experts && repeated[expert]) ++repeatHits;
        static const uint32_t widths[3] = {4, 8, 16};
        uint32_t hits[3] = {0, 0, 0};
        uint32_t novelHits[3] = {0, 0, 0};
        uint32_t repeatWidthHits[3] = {0, 0, 0};
        uint32_t novelTotal = 0;
        for (const uint32_t expert : *ids) {
          const bool repeatedExpert = expert < experts && repeated[expert];
          if (!repeatedExpert) ++novelTotal;
          for (uint32_t widthIndex = 0; widthIndex < 3; ++widthIndex) {
            const uint32_t limit =
                std::min<uint32_t>(widths[widthIndex], order.size());
            for (uint32_t at = 0; at < limit; ++at)
              if (order[at] == expert) {
                ++hits[widthIndex];
                if (repeatedExpert)
                  ++repeatWidthHits[widthIndex];
                else
                  ++novelHits[widthIndex];
                break;
              }
          }
        }
        // Effective prefetch ranking approximates the launch path: experts
        // in the source union are already becoming device-resident, so they
        // are removed before the width limit is applied. Hits in this
        // ranking can only be novel experts and measure useful byte movement.
        std::vector<uint32_t> effectiveOrder;
        effectiveOrder.reserve(order.size());
        for (const uint32_t expert : order)
          if (expert >= experts || !repeated[expert]) effectiveOrder.push_back(expert);
        uint32_t effectiveHits[3] = {0, 0, 0};
        uint32_t score2Hits = 0;
        uint32_t score4Hits = 0;
        uint32_t score2Candidates = 0;
        uint32_t score4Candidates = 0;
        for (const uint32_t expert : effectiveOrder) {
          if (scores[expert] >= 2.0F) ++score2Candidates;
          if (scores[expert] >= 4.0F) ++score4Candidates;
        }
        for (const uint32_t expert : *ids) {
          if (expert < experts && repeated[expert]) continue;
          for (uint32_t widthIndex = 0; widthIndex < 3; ++widthIndex) {
            const uint32_t limit =
                std::min<uint32_t>(widths[widthIndex], effectiveOrder.size());
            for (uint32_t at = 0; at < limit; ++at)
              if (effectiveOrder[at] == expert) {
                ++effectiveHits[widthIndex];
                break;
              }
          }
        }
        const auto effectiveWidthHits16 = [&](const std::vector<float> &alternative) {
          std::vector<uint32_t> alternativeOrder;
          alternativeOrder.reserve(experts);
          for (uint32_t expert = 0; expert < experts; ++expert)
            if (alternative[expert] > 0.0F &&
                (expert >= experts || !repeated[expert]))
              alternativeOrder.push_back(expert);
          std::stable_sort(alternativeOrder.begin(), alternativeOrder.end(),
                           [&](uint32_t a, uint32_t b) {
                             return alternative[a] > alternative[b];
                           });
          const uint32_t limit =
              std::min<uint32_t>(16, alternativeOrder.size());
          uint32_t widthHits = 0;
          for (const uint32_t expert : *ids) {
            if (expert < experts && repeated[expert]) continue;
            for (uint32_t at = 0; at < limit; ++at)
              if (alternativeOrder[at] == expert) {
                ++widthHits;
                break;
              }
          }
          return widthHits;
        };
        std::vector<float> maxScores(experts, 0.0F);
        std::vector<float> normalizedScores(experts, 0.0F);
        for (const uint32_t sourceExpert : *previous.ids) {
          if (sourceExpert >= experts) continue;
          const size_t row = size_t{sourceExpert} * experts;
          uint32_t rowTotal = 0;
          for (uint32_t expert = 0; expert < experts; ++expert)
            rowTotal += table[row + expert];
          for (uint32_t expert = 0; expert < experts; ++expert) {
            const uint32_t count = table[row + expert];
            maxScores[expert] =
                std::max(maxScores[expert], static_cast<float>(count));
            if (rowTotal)
              normalizedScores[expert] +=
                  static_cast<float>(count) / static_cast<float>(rowTotal);
          }
        }
        std::vector<float> frequencyScores(experts, 0.0F);
        for (uint32_t source = 0; source < experts; ++source) {
          const size_t row = size_t{source} * experts;
          for (uint32_t expert = 0; expert < experts; ++expert)
            frequencyScores[expert] += static_cast<float>(table[row + expert]);
        }
        const uint32_t maxHits16 = effectiveWidthHits16(maxScores);
        const uint32_t normalizedHits16 = effectiveWidthHits16(normalizedScores);
        const uint32_t frequencyHits16 = effectiveWidthHits16(frequencyScores);
        temporalProbeMaxHits16.fetch_add(maxHits16, std::memory_order_relaxed);
        temporalProbeNormalizedHits16.fetch_add(normalizedHits16, std::memory_order_relaxed);
        temporalProbeFrequencyHits16.fetch_add(frequencyHits16, std::memory_order_relaxed);
        temporalProbeBatches.fetch_add(1, std::memory_order_relaxed);
        temporalProbeUnionExperts.fetch_add(ids->size(), std::memory_order_relaxed);
        temporalProbeOverlap4.fetch_add(hits[0], std::memory_order_relaxed);
        temporalProbeOverlap8.fetch_add(hits[1], std::memory_order_relaxed);
        temporalProbeOverlap16.fetch_add(hits[2], std::memory_order_relaxed);
        temporalProbeRepeatExperts.fetch_add(repeatHits, std::memory_order_relaxed);
        temporalProbeNovelExperts.fetch_add(novelTotal, std::memory_order_relaxed);
        temporalProbeNovelHits8.fetch_add(novelHits[1], std::memory_order_relaxed);
        temporalProbeNovelHits16.fetch_add(novelHits[2], std::memory_order_relaxed);
        temporalProbeRepeatHits8.fetch_add(repeatWidthHits[1], std::memory_order_relaxed);
        temporalProbeRepeatHits16.fetch_add(repeatWidthHits[2], std::memory_order_relaxed);
        for (const uint32_t expert : *ids) {
          if (expert < experts && repeated[expert]) continue;
          if (expert < experts && scores[expert] >= 2.0F) ++score2Hits;
          if (expert < experts && scores[expert] >= 4.0F) ++score4Hits;
        }
        temporalProbeEffectiveHits4.fetch_add(effectiveHits[0], std::memory_order_relaxed);
        temporalProbeEffectiveHits8.fetch_add(effectiveHits[1], std::memory_order_relaxed);
        temporalProbeEffectiveHits16.fetch_add(effectiveHits[2], std::memory_order_relaxed);
        temporalProbeScore2Hits.fetch_add(score2Hits, std::memory_order_relaxed);
        temporalProbeScore4Hits.fetch_add(score4Hits, std::memory_order_relaxed);
        temporalProbeScore2Candidates.fetch_add(score2Candidates, std::memory_order_relaxed);
        temporalProbeScore4Candidates.fetch_add(score4Candidates, std::memory_order_relaxed);
      }
    }

    // Same-layer temporal Markov training: the exact union of the previous
    // decode step conditions the exact union of this step. Unlike the
    // cross-layer table below, no hidden state or router score participates;
    // this is purely the temporal transition evidence the offline width-recall
    // analysis favored. Only adjacent event values train a transition.
    if (layer < predictionTemporal.size() && previous.ids &&
        previous.value + 1 == value) {
      std::vector<uint16_t> &temporal = predictionTemporal[layer];
      if (temporal.size() == size_t{experts} * experts) {
        for (const uint32_t sourceExpert : *previous.ids) {
          if (sourceExpert >= experts) continue;
          const size_t row = size_t{sourceExpert} * experts;
          for (const uint32_t targetExpert : *ids) {
            if (targetExpert >= experts) continue;
            uint16_t &count = temporal[row + targetExpert];
            if (count != UINT16_MAX) {
              ++count;
            } else {
              for (uint32_t expert = 0; expert < experts; ++expert)
                temporal[row + expert] =
                    static_cast<uint16_t>(temporal[row + expert] >> 1);
              ++count;
            }
          }
        }
      }
    }

    if (!layer || layer >= predictionCross.size()) return;
    std::shared_ptr<const std::vector<uint32_t>> source;
    for (uint32_t scan = layer; scan-- > 0;) {
      if (exactRoutes[scan].value == value && exactRoutes[scan].ids) {
        source = exactRoutes[scan].ids;
        break;
      }
    }
    if (!source) return;
    std::vector<uint16_t> &table = predictionCross[layer];
    if (table.size() != size_t{experts} * experts) return;
    for (const uint32_t sourceExpert : *source) {
      if (sourceExpert >= experts) continue;
      const size_t row = size_t{sourceExpert} * experts;
      for (const uint32_t targetExpert : *ids)
        if (targetExpert < experts) {
          uint16_t &count = table[row + targetExpert];
          if (count != UINT16_MAX) {
            ++count;
          } else {
            for (uint32_t expert = 0; expert < experts; ++expert)
              table[row + expert] = static_cast<uint16_t>(table[row + expert] >> 1);
            ++count;
          }
        }
    }
  }

  void addConditionalScores(uint32_t layer,
                            const std::vector<uint32_t> &sourceExperts,
                            uint32_t experts, std::vector<float> &scores) {
    scores.assign(experts, 0.0F);
    if (layer >= predictionCross.size()) return;
    const std::lock_guard lock(predictionMutex);
    const std::vector<uint16_t> &table = predictionCross[layer];
    if (table.size() != size_t{experts} * experts) return;
    for (const uint32_t sourceExpert : sourceExperts) {
      if (sourceExpert >= experts) continue;
      const size_t row = size_t{sourceExpert} * experts;
      for (uint32_t expert = 0; expert < experts; ++expert)
        scores[expert] += static_cast<float>(table[row + expert]);
    }
  }

  // Scores next-step experts of the same layer from the current exact union.
  // The score is the raw summed transition count plus a small persistence
  // prior for the current experts themselves. The prior keeps an untrained
  // hot expert from becoming a zero-score eviction victim immediately after
  // its first use; learned transitions still outrank it.
  void addTemporalScores(uint32_t layer,
                         const std::vector<uint32_t> &sourceExperts,
                         uint32_t experts, std::vector<float> &scores) {
    scores.assign(experts, 0.0F);
    if (layer >= predictionTemporal.size()) return;
    const std::lock_guard lock(predictionMutex);
    const std::vector<uint16_t> &table = predictionTemporal[layer];
    if (table.size() != size_t{experts} * experts) return;
    static const float persistence = [] {
      const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PERSISTENCE");
      return value ? static_cast<float>(std::atof(value)) : 0.5F;
    }();
    for (const uint32_t sourceExpert : sourceExperts) {
      if (sourceExpert >= experts) continue;
      if (persistence > 0.0F) scores[sourceExpert] += persistence;
      const size_t row = size_t{sourceExpert} * experts;
      for (uint32_t expert = 0; expert < experts; ++expert)
        scores[expert] += static_cast<float>(table[row + expert]);
    }
  }

  // Marginal frequency of each expert in the same layer's transition table:
  // the column sums. Dense popularity evidence for volume-mode horizon tails.
  void addTemporalFrequency(uint32_t layer, uint32_t experts,
                            std::vector<float> &scores) {
    scores.assign(experts, 0.0F);
    if (layer >= predictionTemporal.size()) return;
    const std::lock_guard lock(predictionMutex);
    const std::vector<uint16_t> &table = predictionTemporal[layer];
    if (table.size() != size_t{experts} * experts) return;
    for (uint32_t source = 0; source < experts; ++source) {
      const size_t row = size_t{source} * experts;
      for (uint32_t expert = 0; expert < experts; ++expert)
        scores[expert] += static_cast<float>(table[row + expert]);
    }
  }
  // Live exact-stage synchronization endpoints. Registration starts before
  // a job can reach a worker and ends only after its normal publication, so
  // teardown can release both the shared-event fallback and the device spin
  // even while the worker is still inside an SSD read. Copies are deliberate:
  // unregistering concurrently must not invalidate the endpoints teardown is
  // publishing.
  struct ActiveStageSync final {
    uint64_t id = 0;
    uint32_t layer = 0;
    uint32_t tableIndex = 0;
    uint64_t value = 0;
    metal::SharedEvent hitsReady;
    metal::SharedEvent ready;
    metal::SharedEvent missChunkReady;
    metal::SharedEvent guReady;
    metal::MetalBuffer hitSpin;
    metal::MetalBuffer stageSpin;
  };

  static void publishCancelledStageSync(const ActiveStageSync &sync) {
    // Signal first, then publish the device words. A spin that observes the
    // cancellation therefore has its fallback event already satisfied, just
    // as on the normal ready path. The output of an abandoned stage is not
    // meaningful; these publications exist only to make GPU teardown finite.
    if (sync.hitsReady) sync.hitsReady.signal(sync.value);
    if (sync.missChunkReady) sync.missChunkReady.signal(sync.value);
    if (sync.guReady) sync.guReady.signal(sync.value);
    if (sync.ready) sync.ready.signal(sync.value);
    publishExpertStageSpin(sync.hitSpin, sync.value);
    publishExpertStageSpin(sync.stageSpin, sync.value);
    cancelExpertStageSpin(sync.hitSpin, sync.value);
    cancelExpertStageSpin(sync.stageSpin, sync.value);
  }

  uint64_t registerStageSync(const AsyncStageJob &job) {
    const std::lock_guard lock(stageSyncMutex);
    const uint64_t id = ++nextStageSyncId;
    activeStageSyncs.push_back({id, job.layer, job.tableIndex, job.value,
                                job.hitsReady, job.ready, job.missChunkReady,
                                job.guReady, job.hitSpin, job.stageSpin});
    return id;
  }

  void unregisterStageSync(uint64_t id) {
    if (!id) return;
    const std::lock_guard lock(stageSyncMutex);
    for (size_t index = 0; index < activeStageSyncs.size(); ++index) {
      if (activeStageSyncs[index].id != id) continue;
      activeStageSyncs.erase(activeStageSyncs.begin() + ptrdiff_t(index));
      return;
    }
  }

  void cancelStageSyncs(uint32_t layer, uint64_t value) {
    std::vector<ActiveStageSync> matches;
    {
      const std::lock_guard lock(stageSyncMutex);
      for (const ActiveStageSync &sync : activeStageSyncs)
        if (sync.layer == layer && sync.value == value) matches.push_back(sync);
    }
    for (const ActiveStageSync &sync : matches) publishCancelledStageSync(sync);
  }

  void cancelAllStageSyncs() {
    std::vector<ActiveStageSync> matches;
    {
      const std::lock_guard lock(stageSyncMutex);
      matches = activeStageSyncs;
    }
    for (const ActiveStageSync &sync : matches) publishCancelledStageSync(sync);
  }

  std::mutex stageSyncMutex;
  std::vector<ActiveStageSync> activeStageSyncs;
  uint64_t nextStageSyncId = 0;

  Qwen4ExpExpertStreamAsync() : lookaheadWorker([this] { lookaheadMain(); }) {
    for (uint32_t worker = 0; worker < kStageWorkers; ++worker)
      workers[worker] = std::thread([this, worker] { workerMain(worker); });
  }
  ~Qwen4ExpExpertStreamAsync() {
    for (uint32_t worker = 0; worker < kStageWorkers; ++worker) {
      {
        const std::lock_guard lock(workerMutexes[worker]);
        workerStopping[worker] = true;
      }
      workerWakes[worker].notify_all();
    }
    // Publish abandonment before joining. A worker can legitimately be inside
    // a slow or faulting SSD read; waiting for it first would leave both the
    // bounded spin and its shared-event fallback armed with no publisher.
    // Cancellation is generation-tagged, so these writes cannot release a
    // later step that reuses the same per-layer buffers.
    cancelAllStageSyncs();
    for (std::thread &worker : workers)
      if (worker.joinable()) worker.join();
    // Jobs still queued behind an active staging job never reached the
    // worker's normal publication path. Their teardown cancellation was in
    // the registry snapshot above; signal the events again here as well so
    // even a job registered after that snapshot cannot leave a queue wait.
    for (uint32_t worker = 0; worker < kStageWorkers; ++worker) {
      const std::lock_guard lock(workerMutexes[worker]);
      for (AsyncStageJob &job : workerJobs[worker]) {
        job.hitsReady.signal(job.value);
        job.missChunkReady.signal(job.value);
        job.guReady.signal(job.value);
        job.ready.signal(job.value);
        publishExpertStageSpin(job.hitSpin, job.value);
        publishExpertStageSpin(job.stageSpin, job.value);
        cancelExpertStageSpin(job.hitSpin, job.value);
        cancelExpertStageSpin(job.stageSpin, job.value);
      }
      workerJobs[worker].clear();
    }
    {
      const std::lock_guard lock(lookaheadMutex);
      lookaheadStopping = true;
    }
    lookaheadWake.notify_all();
    if (lookaheadWorker.joinable()) lookaheadWorker.join();
  }
  Qwen4ExpExpertStreamAsync(const Qwen4ExpExpertStreamAsync &) = delete;
  Qwen4ExpExpertStreamAsync &operator=(const Qwen4ExpExpertStreamAsync &) = delete;

  void enqueueStage(AsyncStageJob job) {
    const uint32_t worker = job.layer % kStageWorkers;
    const uint64_t syncId = registerStageSync(job);
    try {
      const std::lock_guard lock(workerMutexes[worker]);
      if (workerStopping[worker])
        throw std::logic_error("qwen4exp expert staging worker stopped");
      job.spinSyncId = syncId;
      workerJobs[worker].push_back(std::move(job));
    } catch (...) {
      unregisterStageSync(syncId);
      throw;
    }
    workerWakes[worker].notify_one();
  }

  void enqueueLookahead(LookaheadJob job) {
    {
      const std::lock_guard lock(lookaheadMutex);
      if (lookaheadStopping) return;
      lookaheadJobs.push_back(std::move(job));
    }
    lookaheadWake.notify_one();
  }

  void lookaheadMain() {
    for (;;) {
      LookaheadJob job;
      {
        std::unique_lock lock(lookaheadMutex);
        lookaheadWake.wait(lock, [&] {
          return lookaheadStopping || !lookaheadJobs.empty();
        });
        if (lookaheadJobs.empty()) return;
        job = std::move(lookaheadJobs.front());
        lookaheadJobs.pop_front();
      }
      try {
        job.store->prefetch(job.ids, job.prefetchEpoch);
      } catch (...) {
        // Prediction is only a host-cache hint. Exact routed demand remains
        // authoritative and reports any store failure through stageSplit.
      }
    }
  }

  void workerMain(uint32_t worker) {
    // Exact staging is on the decode critical path. Match the SSD readers'
    // QoS instead of letting the worker wake behind ordinary server work.
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    for (;;) {
      AsyncStageJob job;
      {
        std::unique_lock lock(workerMutexes[worker]);
        workerWakes[worker].wait(lock, [&] {
          return workerStopping[worker] || !workerJobs[worker].empty();
        });
        // Teardown abandons queued stages rather than performing every slow
        // read before the destructor may drain them. The destructor publishes
        // their cancellation and fallback events directly.
        if (workerStopping[worker] || workerJobs[worker].empty()) return;
        job = std::move(workerJobs[worker].front());
        workerJobs[worker].pop_front();
      }
      ExpertArenaStageTiming stageTiming{};
      const bool trace = qwen4ExpertStageTraceEnabled();
      const uint64_t workerStartUs = qwen4ExpertTraceUs();
      uint64_t hitsUs = 0;
      if (trace) {
        fprintf(stderr,
                "qwen4expert-stage-event type=pickup layer=%u batch=%u value=%llu worker=%u t=%llu ids=%zu\n",
                job.layer, job.tableIndex,
                static_cast<unsigned long long>(job.value), worker,
                static_cast<unsigned long long>(workerStartUs), job.ids.size());
      }
      bool stageSucceeded = false;
      try {
        job.arena->stageSplit(
            *job.store, job.ids, job.load, PackedExpertUse::Decode,
            [&] {
              if (trace) {
                hitsUs = qwen4ExpertTraceUs();
                fprintf(stderr,
                        "qwen4expert-stage-event type=hits layer=%u batch=%u value=%llu t=%llu since-pickup-us=%llu\n",
                        job.layer, job.tableIndex,
                        static_cast<unsigned long long>(job.value),
                        static_cast<unsigned long long>(hitsUs),
                        static_cast<unsigned long long>(hitsUs - workerStartUs));
              }
              job.hitsReady.signal(job.value);
              publishExpertStageSpin(job.hitSpin, job.value);
            },
            &stageTiming, false, job.tableIndex, job.stagingPool.get(),
            job.layer, job.finalBatch, job.value,
            [&] { job.missChunkReady.signal(job.value); },
            [&] { job.guReady.signal(job.value); });
        stageSucceeded = true;
      } catch (const std::exception &error) {
        asyncStageFailures.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr,
                "qwen4exp asynchronous expert staging failed on layer %u: %s\n",
                job.layer, error.what());
      } catch (...) {
        asyncStageFailures.fetch_add(1, std::memory_order_relaxed);
        fprintf(stderr,
                "qwen4exp asynchronous expert staging failed on layer %u\n",
                job.layer);
      }
      uint64_t readyUs = 0;
      const bool readyFirst = qwen4ExpertReadyFirstEnabled();
      const auto signalReady = [&] {
        // Signal even after failure. The store is poisoned and beginVerify
        // rejects the next step; an unsatisfied GPU wait would otherwise hide
        // the original SSD failure behind a command timeout. The repeated
        // event signals are harmless in the success path because shared-event
        // values move monotonically to the same generation.
        const uint64_t readyWorkUs = qwen4ExpertTraceUs();
        job.hitsReady.signal(job.value);
        job.missChunkReady.signal(job.value);
        job.guReady.signal(job.value);
        job.ready.signal(job.value);
        publishExpertStageSpin(job.hitSpin, job.value);
        publishExpertStageSpin(job.stageSpin, job.value);
        if (!stageSucceeded) {
          cancelExpertStageSpin(job.hitSpin, job.value);
          cancelExpertStageSpin(job.stageSpin, job.value);
        }
        const uint64_t readyPublishedUs = qwen4ExpertTraceUs();
        unregisterStageSync(job.spinSyncId);
        job.spinSyncId = 0;
        readyUs = readyWorkUs;
        if (trace) {
          const double stageDestinationNonresidentMiB =
              (stageTiming.stageDestinationScannedBytes >
               stageTiming.stageDestinationIncoreBytes
                   ? double(stageTiming.stageDestinationScannedBytes -
                            stageTiming.stageDestinationIncoreBytes)
                   : 0.0) /
              (1024.0 * 1024.0);
          const double stageDestinationIncoreRatio =
              stageTiming.stageDestinationScannedBytes
                  ? double(stageTiming.stageDestinationIncoreBytes) /
                        double(stageTiming.stageDestinationScannedBytes)
                  : 0.0;
          // The timestamp is intentionally post-publication. Until the safe
          // spin design this line was emitted before ready.signal(), making
          // host readiness look earlier than the GPU-visible edge it caused.
          fprintf(stderr,
                  "qwen4expert-stage-event type=ready layer=%u batch=%u value=%llu t=%llu stage-us=%llu lock-wait-us=%llu lock-hold-us=%llu claim-us=%llu store-us=%llu publish-us=%llu hits=%u miss=%u store-hit=%u store-read=%u readahead-demand=%u staged-exp=%u staged-piece=%u staged-kib=%.1f copy-us=%llu joined-piece=%u join-us=%llu stage-dest-nonresident-mib=%.2f stage-dest-incore-ratio=%.3f\n",
                  job.layer, job.tableIndex,
                  static_cast<unsigned long long>(job.value),
                  static_cast<unsigned long long>(readyPublishedUs),
                  static_cast<unsigned long long>(readyWorkUs - workerStartUs),
                  static_cast<unsigned long long>(stageTiming.mutexWaitNanoseconds / 1000),
                  static_cast<unsigned long long>(stageTiming.mutexHoldNanoseconds / 1000),
                  static_cast<unsigned long long>(stageTiming.claimNanoseconds / 1000),
                  static_cast<unsigned long long>(stageTiming.storeNanoseconds / 1000),
                  static_cast<unsigned long long>(stageTiming.publishNanoseconds / 1000),
                  stageTiming.residentHits, stageTiming.missingExperts,
                  stageTiming.storeHitExperts, stageTiming.storeReadExperts,
                  stageTiming.readaheadDemandHits,
                  stageTiming.stagingAdoptedExperts,
                  stageTiming.stagingAdoptedPieces,
                  double(stageTiming.stagingAdoptedBytes) / 1024.0,
                  static_cast<unsigned long long>(stageTiming.copyNanoseconds / 1000),
                  stageTiming.stagingJoinedPieces,
                  static_cast<unsigned long long>(stageTiming.stagingWaitNanoseconds / 1000),
                  stageDestinationNonresidentMiB, stageDestinationIncoreRatio);
        }
      };
      if (readyFirst) signalReady();
      if (stageSucceeded && job.finalBatch && job.stagingPool &&
          !qwen4ExpertR3PipelineEnabled() && job.horizonOrder &&
          job.horizonWidth && job.horizonTargetStep) {
        try {
          // Exact-first launch, mirroring upstream startAhead's placement
          // after load(): the prior generation has been retired and pruned,
          // current exact bytes own the foreground batch, and this background
          // horizon batch gets the rest of the decode step. Filtering happens
          // here rather than at route time so experts staged by the just-
          // completed exact union correctly count as resident.
          std::vector<uint32_t> missing;
          missing.reserve(job.horizonWidth);
          for (const uint32_t expert : *job.horizonOrder) {
            if (missing.size() >= job.horizonWidth) break;
            if (job.arena->slotOf(expert) == UINT32_MAX)
              missing.push_back(expert);
          }
          if (!missing.empty()) {
            const uint64_t epoch = job.stagingPool->layerEpoch(job.layer);
            const uint32_t staged = job.stagingPool->start(
                job.layer, job.store, std::span<const uint32_t>(missing),
                epoch, job.horizonTargetStep);
            stagingStartedExperts.fetch_add(staged, std::memory_order_relaxed);
            if (staged) {
              predictionBatches.fetch_add(1, std::memory_order_relaxed);
              predictedExperts.fetch_add(missing.size(),
                                         std::memory_order_relaxed);
            }
            if (trace) {
              fprintf(stderr,
                      "qwen4expert-stage-event type=horizon-start layer=%u value=%llu target=%llu t=%llu ranked=%zu missing=%zu staged=%u\n",
                      job.layer, static_cast<unsigned long long>(job.value),
                      static_cast<unsigned long long>(job.horizonTargetStep),
                      static_cast<unsigned long long>(qwen4ExpertTraceUs()),
                      job.horizonOrder->size(), missing.size(), staged);
            }
          }
        } catch (...) {
          // Horizon prediction is a hint; exact routed demand remains the
          // authoritative path and has already completed.
        }
      }
      if (stageSucceeded && job.finalBatch && job.stagingPool &&
          qwen4ExpertR3PipelineEnabled()) {
        try {
          if (job.exactStaged)
            job.exactStaged->store(job.value, std::memory_order_release);
          // R3's synchronous startAhead point: exact demand has just been
          // claimed, staged, published and pruned in this worker activation.
          // Fill the unified deep queue's free staging capacity immediately
          // after the GPU-visible ready event, rather than enqueueing a later
          // callback whose timing depends on downstream pass completion.
          admitR3Speculation(job.stagingPool.get());
        } catch (...) {
          // Speculation is a hint; exact routed demand has already completed.
        }
      }
      if (job.finalBatch) {
        try {
          // A cross-block hint is useful only until this layer's exact demand
          // has consumed it. Retiring here bounds host-cache growth; demand
          // bytes are already copied into their arena slots.
          job.store->retirePrefetches();
        } catch (...) {
        }
      }
      if (!readyFirst) signalReady();
      const uint64_t batches =
          stageBatches.fetch_add(1, std::memory_order_relaxed) + 1;
      residentHits.fetch_add(stageTiming.residentHits,
                             std::memory_order_relaxed);
      missingExperts.fetch_add(stageTiming.missingExperts,
                               std::memory_order_relaxed);
      storeHitExperts.fetch_add(stageTiming.storeHitExperts,
                                std::memory_order_relaxed);
      storeReadExperts.fetch_add(stageTiming.storeReadExperts,
                                 std::memory_order_relaxed);
      readaheadAdoptedExperts.fetch_add(
          stageTiming.readaheadAdoptedExperts, std::memory_order_relaxed);
      readaheadPublishedExperts.fetch_add(
          stageTiming.readaheadPublishedExperts, std::memory_order_relaxed);
      readaheadDemandHits.fetch_add(stageTiming.readaheadDemandHits,
                                    std::memory_order_relaxed);
      speculativeVictimReclaims.fetch_add(stageTiming.speculativeVictimReclaims,
                                          std::memory_order_relaxed);
      stagingAdoptedExperts.fetch_add(stageTiming.stagingAdoptedExperts,
                                      std::memory_order_relaxed);
      stagingPresentExperts.fetch_add(stageTiming.stagingPresentExperts,
                                      std::memory_order_relaxed);
      stagingAdoptedPieces.fetch_add(stageTiming.stagingAdoptedPieces,
                                     std::memory_order_relaxed);
      stagingAdoptedBytes.fetch_add(stageTiming.stagingAdoptedBytes,
                                    std::memory_order_relaxed);
      stagingJoinedPieces.fetch_add(stageTiming.stagingJoinedPieces,
                                    std::memory_order_relaxed);
      stagingJoinedBytes.fetch_add(stageTiming.stagingJoinedBytes,
                                   std::memory_order_relaxed);
      stageJoinMicroseconds.fetch_add(stageTiming.stagingWaitNanoseconds / 1000,
                                      std::memory_order_relaxed);
      stageWallMicroseconds.fetch_add(readyUs - workerStartUs,
                                      std::memory_order_relaxed);
      stageStoreMicroseconds.fetch_add(stageTiming.storeNanoseconds / 1000,
                                       std::memory_order_relaxed);
      stageCopyMicroseconds.fetch_add(stageTiming.copyNanoseconds / 1000,
                                      std::memory_order_relaxed);
      stageMutexWaitMicroseconds.fetch_add(
          stageTiming.mutexWaitNanoseconds / 1000, std::memory_order_relaxed);
      stageMutexHoldMicroseconds.fetch_add(
          stageTiming.mutexHoldNanoseconds / 1000, std::memory_order_relaxed);
      if (qwen4ExpertStreamStatsEnabled() && batches % 96 == 0) {
        const double total =
            double(residentHits.load(std::memory_order_relaxed) +
                   missingExperts.load(std::memory_order_relaxed));
        uint64_t waterfillActive = 0;
        uint64_t waterfillCapacity = 0;
        uint64_t waterfillGrowthEvents = 0;
        uint64_t waterfillGrownSlots = 0;
        uint64_t waterfillMandatorySlots = 0;
        uint64_t waterfillFrozen = 0;
        uint64_t waterfillHostAvailable = 0;
        uint64_t waterfillReleasedChunks = 0;
        uint64_t waterfillReleasedBytes = 0;
        uint64_t waterfillCompactionMoved = 0;
        uint64_t waterfillCompactionEvicted = 0;
        uint64_t waterfillReleaseDeferred = 0;
        uint64_t waterfillArenas = 0;
        uint64_t arenaMaterializedBytes = 0;
        uint64_t arenaScannedBytes = 0;
        uint64_t arenaIncoreBytes = 0;
        uint64_t arenaPhysicalSamples = 0;
        uint64_t arenaCommandInFlightSkips = 0;
        uint64_t arenaMutexBusySkips = 0;
        uint64_t slotLookupCalls = 0;
        uint64_t slotLookupWaitNanoseconds = 0;
        uint64_t slotLookupMaxNanoseconds = 0;
        {
          const std::lock_guard lock(r3Mutex);
          for (const auto &arena : r3Arenas) {
            if (!arena) continue;
            const ExpertArenaContentionStats contention =
                arena->contentionStats();
            slotLookupCalls += contention.slotLookupCalls;
            slotLookupWaitNanoseconds +=
                contention.slotLookupWaitNanoseconds;
            slotLookupMaxNanoseconds = std::max(
                slotLookupMaxNanoseconds, contention.slotLookupMaxNanoseconds);
            const ExpertArenaPhysicalStats physical =
                arena->cachedPhysicalStats();
            arenaMaterializedBytes += physical.materializedBytes;
            arenaScannedBytes += physical.scannedBytes;
            arenaIncoreBytes += physical.incoreBytes;
            arenaPhysicalSamples += physical.samples;
            arenaCommandInFlightSkips += physical.commandInFlightSkips;
            arenaMutexBusySkips += physical.mutexBusySkips;
            const ExpertArenaWaterfillStats stats = arena->waterfillStats();
            waterfillActive += stats.activeSlots;
            waterfillCapacity += stats.capacitySlots;
            waterfillGrowthEvents += stats.growthEvents;
            waterfillGrownSlots += stats.grownSlots;
            waterfillMandatorySlots += stats.mandatoryGrownSlots;
            waterfillFrozen += stats.frozenSamples;
            waterfillReleasedChunks += stats.releasedChunks;
            waterfillReleasedBytes += stats.releasedBytes;
            waterfillCompactionMoved += stats.compactionMovedExperts;
            waterfillCompactionEvicted += stats.compactionEvictedExperts;
            waterfillReleaseDeferred += stats.releaseDeferred;
            waterfillHostAvailable =
                std::max(waterfillHostAvailable, stats.hostAvailableBytes);
            ++waterfillArenas;
          }
        }
        const double waterfillDivisor =
            waterfillArenas ? double(waterfillArenas) : 1.0;
        fprintf(stderr,
                "qwen4expert-stats batches=%llu arena-hit=%.3f miss/batch=%.2f "
                "store-hit=%.3f store-read/batch=%.2f predictions=%llu experts/pred=%.2f "
                "readahead-adopted/batch=%.2f readahead-published/batch=%.2f "
                "readahead-demand/batch=%.2f stage-ms/batch=%.2f lock-wait-ms/batch=%.2f lock-hold-ms/batch=%.2f "
                "store-ms/batch=%.2f copy-ms/batch=%.2f slotlookups/batch=%.1f slotwait-us/call=%.2f slotwait-max-ms=%.2f "
                "spec-victim/batch=%.2f ra-started/batch=%.2f ra-free/batch=%.2f "
                "ra-reuse/batch=%.2f ra-noslot/batch=%.2f ra-demand-evict/batch=%.2f "
                "staged-start/batch=%.2f staged-adopt/batch=%.2f staged-present/batch=%.2f "
                "staged-piece/batch=%.2f staged-mib/batch=%.1f "
                "joined-piece/batch=%.2f join-ms/batch=%.2f "
                "horizon-retarget/batch=%.2f r3-admit/batch=%.2f "
                "r3-evict/batch=%.2f wf-active=%.1f wf-cap=%.1f wf-events=%llu "
                "wf-grown=%llu wf-mandatory=%llu wf-frozen=%llu wf-host-gib=%.2f "
                "wf-rel-chunks=%llu wf-rel-mib=%.1f wf-compact=%llu wf-evict=%llu wf-rel-defer=%llu "
                "rprobe=%llu r4=%.3f r8=%.3f r16=%.3f r32=%.3f u=%.1f n32=%.3f rp32=%.3f "
                "tprobe=%llu t4=%.3f t8=%.3f t16=%.3f trep=%.3f "
                "tn8=%.3f tn16=%.3f tr8=%.3f tr16=%.3f "
                "te4=%.3f te8=%.3f te16=%.3f ts2=%.3f ts4=%.3f tc2=%.1f tc4=%.1f "
                "tm16=%.3f trn16=%.3f tf16=%.3f "
                "arena-incore-mib=%.1f arena-materialized-mib=%.1f arena-incore-ratio=%.3f "
                "arena-scan-samples=%llu arena-scan-cmd-skip=%llu arena-scan-mutex-skip=%llu\n",
                static_cast<unsigned long long>(batches),
                total ? residentHits.load(std::memory_order_relaxed) / total : 0.0,
                missingExperts.load(std::memory_order_relaxed) / double(batches),
                missingExperts.load(std::memory_order_relaxed)
                    ? double(storeHitExperts.load(std::memory_order_relaxed)) /
                          missingExperts.load(std::memory_order_relaxed)
                    : 0.0,
                storeReadExperts.load(std::memory_order_relaxed) / double(batches),
                static_cast<unsigned long long>(
                    predictionBatches.load(std::memory_order_relaxed)),
                predictionBatches.load(std::memory_order_relaxed)
                    ? double(predictedExperts.load(std::memory_order_relaxed)) /
                          predictionBatches.load(std::memory_order_relaxed)
                    : 0.0,
                readaheadAdoptedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadPublishedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadDemandHits.load(std::memory_order_relaxed) /
                    double(batches),
                stageWallMicroseconds.load(std::memory_order_relaxed) /
                    (1000.0 * double(batches)),
                stageMutexWaitMicroseconds.load(std::memory_order_relaxed) /
                    (1000.0 * double(batches)),
                stageMutexHoldMicroseconds.load(std::memory_order_relaxed) /
                    (1000.0 * double(batches)),
                stageStoreMicroseconds.load(std::memory_order_relaxed) /
                    (1000.0 * double(batches)),
                stageCopyMicroseconds.load(std::memory_order_relaxed) /
                    (1000.0 * double(batches)),
                slotLookupCalls / double(batches),
                slotLookupCalls
                    ? slotLookupWaitNanoseconds / (1000.0 * double(slotLookupCalls))
                    : 0.0,
                slotLookupMaxNanoseconds / 1000000.0,
                speculativeVictimReclaims.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadStartedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadFreeSlotClaims.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadSpeculativeSlotReuses.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadNoSlotTruncations.load(std::memory_order_relaxed) /
                    double(batches),
                readaheadDemandResidentEvictions.load(std::memory_order_relaxed) /
                    double(batches),
                stagingStartedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                stagingAdoptedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                stagingPresentExperts.load(std::memory_order_relaxed) /
                    double(batches),
                stagingAdoptedPieces.load(std::memory_order_relaxed) /
                    double(batches),
                stagingAdoptedBytes.load(std::memory_order_relaxed) /
                    (double(batches) * 1024.0 * 1024.0),
                stagingJoinedPieces.load(std::memory_order_relaxed) /
                    double(batches),
                stageJoinMicroseconds.load(std::memory_order_relaxed) /
                    (1000.0 * double(batches)),
                horizonRetargetedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                r3AdmittedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                r3EvictedExperts.load(std::memory_order_relaxed) /
                    double(batches),
                waterfillActive / waterfillDivisor,
                waterfillCapacity / waterfillDivisor,
                static_cast<unsigned long long>(waterfillGrowthEvents),
                static_cast<unsigned long long>(waterfillGrownSlots),
                static_cast<unsigned long long>(waterfillMandatorySlots),
                static_cast<unsigned long long>(waterfillFrozen),
                double(waterfillHostAvailable) / double(uint64_t{1} << 30),
                static_cast<unsigned long long>(waterfillReleasedChunks),
                double(waterfillReleasedBytes) / (1024.0 * 1024.0),
                static_cast<unsigned long long>(waterfillCompactionMoved),
                static_cast<unsigned long long>(waterfillCompactionEvicted),
                static_cast<unsigned long long>(waterfillReleaseDeferred),
                static_cast<unsigned long long>(
                    probeBatches.load(std::memory_order_relaxed)),
                probeUnionExperts.load(std::memory_order_relaxed)
                    ? double(probeOverlap4.load(std::memory_order_relaxed)) /
                          probeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                probeUnionExperts.load(std::memory_order_relaxed)
                    ? double(probeOverlap8.load(std::memory_order_relaxed)) /
                          probeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                probeUnionExperts.load(std::memory_order_relaxed)
                    ? double(probeOverlap16.load(std::memory_order_relaxed)) /
                          probeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                probeUnionExperts.load(std::memory_order_relaxed)
                    ? double(probeOverlap32.load(std::memory_order_relaxed)) /
                          probeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                probeBatches.load(std::memory_order_relaxed)
                    ? double(probeUnionExperts.load(std::memory_order_relaxed)) /
                          probeBatches.load(std::memory_order_relaxed)
                    : 0.0,
                probeNovelTotal.load(std::memory_order_relaxed)
                    ? double(probeNovelHits32.load(std::memory_order_relaxed)) /
                          probeNovelTotal.load(std::memory_order_relaxed)
                    : 0.0,
                probeRepeatTotal.load(std::memory_order_relaxed)
                    ? double(probeRepeatHits32.load(std::memory_order_relaxed)) /
                          probeRepeatTotal.load(std::memory_order_relaxed)
                    : 0.0,
                static_cast<unsigned long long>(
                    temporalProbeBatches.load(std::memory_order_relaxed)),
                temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeOverlap4.load(std::memory_order_relaxed)) /
                          temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeOverlap8.load(std::memory_order_relaxed)) /
                          temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeOverlap16.load(std::memory_order_relaxed)) /
                          temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeRepeatExperts.load(std::memory_order_relaxed)) /
                          temporalProbeUnionExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeNovelHits8.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeNovelHits16.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeRepeatExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeRepeatHits8.load(std::memory_order_relaxed)) /
                          temporalProbeRepeatExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeRepeatExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeRepeatHits16.load(std::memory_order_relaxed)) /
                          temporalProbeRepeatExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeEffectiveHits4.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeEffectiveHits8.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeEffectiveHits16.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeScore2Hits.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeScore4Hits.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeBatches.load(std::memory_order_relaxed)
                    ? double(temporalProbeScore2Candidates.load(std::memory_order_relaxed)) /
                          temporalProbeBatches.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeBatches.load(std::memory_order_relaxed)
                    ? double(temporalProbeScore4Candidates.load(std::memory_order_relaxed)) /
                          temporalProbeBatches.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeMaxHits16.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeNormalizedHits16.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    ? double(temporalProbeFrequencyHits16.load(std::memory_order_relaxed)) /
                          temporalProbeNovelExperts.load(std::memory_order_relaxed)
                    : 0.0,
                double(arenaIncoreBytes) / (1024.0 * 1024.0),
                double(arenaMaterializedBytes) / (1024.0 * 1024.0),
                arenaScannedBytes
                    ? double(arenaIncoreBytes) / double(arenaScannedBytes)
                    : 0.0,
                static_cast<unsigned long long>(arenaPhysicalSamples),
                static_cast<unsigned long long>(arenaCommandInFlightSkips),
                static_cast<unsigned long long>(arenaMutexBusySkips));
      }
    }
  }

  std::vector<DecodeLayerEvents> decodeEvents;
  std::vector<std::shared_ptr<std::atomic<uint64_t>>> exactStaged;
  std::vector<PredictionBuffers> predictions;
  std::vector<std::vector<uint16_t>> predictionCross;
  // Same-layer step-t to step-t+1 transition counts, one dense source-major
  // table per layer. This is a second ~24 MiB structure at 512 experts.
  std::vector<std::vector<uint16_t>> predictionTemporal;
  // Per-layer exact route-use counts accumulated only while the opt-in
  // prefill priming experiment is enabled. Unlike the dense transition
  // tables this is popularity evidence, not a Markov model.
  std::vector<std::vector<uint32_t>> prefillFrequency;
  std::atomic<uint64_t> prefillPrimeGeneration{0};
  std::atomic<uint64_t> prefillPrimeIssued{0};
  std::vector<ExactRouteSnapshot> exactRoutes;
  // Passive causal-router precision probe state, indexed by layer. Written
  // by the speculative-router callback, consumed by recordExactRouting.
  std::vector<ExactRouteSnapshot> probeRouterPredictions;
  std::atomic<uint64_t> probeBatches{0};
  std::atomic<uint64_t> probeUnionExperts{0};
  std::atomic<uint64_t> probeOverlap4{0};
  std::atomic<uint64_t> probeOverlap8{0};
  std::atomic<uint64_t> probeOverlap16{0};
  std::atomic<uint64_t> probeOverlap32{0};
  std::atomic<uint64_t> probeNovelTotal{0};
  std::atomic<uint64_t> probeNovelHits32{0};
  std::atomic<uint64_t> probeRepeatTotal{0};
  std::atomic<uint64_t> probeRepeatHits32{0};
  std::atomic<uint64_t> temporalProbeBatches{0};
  std::atomic<uint64_t> temporalProbeUnionExperts{0};
  std::atomic<uint64_t> temporalProbeOverlap4{0};
  std::atomic<uint64_t> temporalProbeOverlap8{0};
  std::atomic<uint64_t> temporalProbeOverlap16{0};
  std::atomic<uint64_t> temporalProbeRepeatExperts{0};
  std::atomic<uint64_t> temporalProbeNovelExperts{0};
  std::atomic<uint64_t> temporalProbeNovelHits8{0};
  std::atomic<uint64_t> temporalProbeNovelHits16{0};
  std::atomic<uint64_t> temporalProbeRepeatHits8{0};
  std::atomic<uint64_t> temporalProbeRepeatHits16{0};
  std::atomic<uint64_t> temporalProbeEffectiveHits4{0};
  std::atomic<uint64_t> temporalProbeEffectiveHits8{0};
  std::atomic<uint64_t> temporalProbeEffectiveHits16{0};
  std::atomic<uint64_t> temporalProbeScore2Hits{0};
  std::atomic<uint64_t> temporalProbeScore4Hits{0};
  std::atomic<uint64_t> temporalProbeScore2Candidates{0};
  std::atomic<uint64_t> temporalProbeScore4Candidates{0};
  std::atomic<uint64_t> temporalProbeMaxHits16{0};
  std::atomic<uint64_t> temporalProbeNormalizedHits16{0};
  std::atomic<uint64_t> temporalProbeFrequencyHits16{0};
  std::mutex predictionMutex;
  // Load numbers are only equality tokens inside each arena recycler. Keep
  // the asynchronous decode range far from the synchronous prefill counter,
  // which starts at zero in Qwen4LayerEncoder, and reserve kMaxAsyncBatches
  // numbers per layer use below so batch-local touches can never alias a
  // later batch or layer.
  std::atomic<uint64_t> load{uint64_t{1} << 32};
  std::atomic<uint64_t> asyncStageFailures{0};
  std::atomic<uint64_t> stageBatches{0};
  std::atomic<uint64_t> residentHits{0};
  std::atomic<uint64_t> missingExperts{0};
  std::atomic<uint64_t> storeHitExperts{0};
  std::atomic<uint64_t> storeReadExperts{0};
  std::atomic<uint64_t> predictionBatches{0};
  std::atomic<uint64_t> predictedExperts{0};
  std::atomic<uint64_t> readaheadAdoptedExperts{0};
  std::atomic<uint64_t> readaheadPublishedExperts{0};
  std::atomic<uint64_t> readaheadDemandHits{0};
  std::atomic<uint64_t> speculativeVictimReclaims{0};
  std::atomic<uint64_t> stageWallMicroseconds{0};
  std::atomic<uint64_t> stageCopyMicroseconds{0};
  std::atomic<uint64_t> stageStoreMicroseconds{0};
  std::atomic<uint64_t> stageMutexWaitMicroseconds{0};
  std::atomic<uint64_t> stageMutexHoldMicroseconds{0};
  std::atomic<uint64_t> readaheadStartedExperts{0};
  std::atomic<uint64_t> readaheadFreeSlotClaims{0};
  std::atomic<uint64_t> readaheadSpeculativeSlotReuses{0};
  std::atomic<uint64_t> readaheadNoSlotTruncations{0};
  std::atomic<uint64_t> readaheadDemandResidentEvictions{0};
  std::atomic<uint64_t> stagingStartedExperts{0};
  std::atomic<uint64_t> stagingAdoptedExperts{0};
  std::atomic<uint64_t> stagingPresentExperts{0};
  std::atomic<uint64_t> stagingAdoptedPieces{0};
  std::atomic<uint64_t> stagingAdoptedBytes{0};
  std::atomic<uint64_t> stagingJoinedPieces{0};
  std::atomic<uint64_t> stagingJoinedBytes{0};
  std::atomic<uint64_t> stageJoinMicroseconds{0};
  // Renewed live horizon entries. Add this to staged-start when interpreting
  // adoption conversion: renewed entries do not pay a new read start but do
  // remain part of the active prediction population.
  std::atomic<uint64_t> horizonRetargetedExperts{0};
  std::atomic<uint64_t> r3AdmittedExperts{0};
  std::atomic<uint64_t> r3EvictedExperts{0};
  // R3's unified candidate admission state. It is metadata only: routed
  // expert sets, publication order and byte contents never depend on it.
  std::mutex r3Mutex;
  std::unordered_map<uint64_t, R3SpeculationCandidate> r3Candidates;
  std::vector<std::shared_ptr<ExpertArena>> r3Arenas;
  std::vector<std::shared_ptr<PackedExpertStore>> r3Stores;
  std::shared_ptr<ExpertStagingPool> r3Pool;
  std::array<std::mutex, kStageWorkers> workerMutexes;
  std::array<std::condition_variable, kStageWorkers> workerWakes;
  std::array<std::deque<AsyncStageJob>, kStageWorkers> workerJobs;
  std::array<bool, kStageWorkers> workerStopping{};
  std::array<std::thread, kStageWorkers> workers;

  std::mutex lookaheadMutex;
  std::condition_variable lookaheadWake;
  std::deque<LookaheadJob> lookaheadJobs;
  bool lookaheadStopping = false;
  std::thread lookaheadWorker;
};

uint64_t alignCompactOffset(uint64_t value) {
  return (value + 15) & ~uint64_t{15};
}

void ensureCompactBatchBuffers(
    metal::MetalBackend &backend,
    Qwen4ExpExpertStreamAsync::CompactBatchBuffers &compact, uint32_t capacity,
    uint32_t layer, uint32_t batch) {
  if (compact.capacity >= capacity && compact.storage) return;
  const uint64_t indexBytes = alignCompactOffset(capacity * sizeof(uint32_t));
  const uint64_t hitIndicesAt = 0;
  const uint64_t missIndicesAt = hitIndicesAt + indexBytes;
  const uint64_t hitCountAt = missIndicesAt + indexBytes;
  const uint64_t missCountAt = hitCountAt + 16;
  const uint64_t hitGateAt = missCountAt + 16;
  const uint64_t hitDownAt = hitGateAt + 16;
  const uint64_t missGateAt = hitDownAt + 16;
  const uint64_t missDownAt = missGateAt + 16;
  const uint64_t total = missDownAt + 16;
  compact.storage = backend.allocateBuffer(
      total, metal::BufferStorage::Shared,
      "qwen4-expert-compact-" + std::to_string(layer) + "-" +
          std::to_string(batch));
  compact.hitIndices = compact.storage.subview(hitIndicesAt, indexBytes);
  compact.missIndices = compact.storage.subview(missIndicesAt, indexBytes);
  compact.hitCount = compact.storage.subview(hitCountAt, sizeof(uint32_t));
  compact.missCount = compact.storage.subview(missCountAt, sizeof(uint32_t));
  compact.hitGateUpGrid = compact.storage.subview(hitGateAt, 12);
  compact.hitDownGrid = compact.storage.subview(hitDownAt, 12);
  compact.missGateUpGrid = compact.storage.subview(missGateAt, 12);
  compact.missDownGrid = compact.storage.subview(missDownAt, 12);
  compact.capacity = capacity;
  std::memset(compact.storage.contents(), 0, total);
}

[[nodiscard]] bool qwen4AsyncExpertStagingEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ASYNC_STAGING_OFF");
    return !(value && *value && std::string_view(value) != "0");
  }();
  return enabled;
}

// The hit/miss split is the default decode overlap path. Its correctness
// depends on the separate gate plane and accurate streamed-kernel barrier
// metadata; zero is the diagnostic escape hatch.
[[nodiscard]] bool qwen4AsyncExpertSplitEnabled() {
  static const bool enabled = [] {
    // Correct once the gate plane is independent and the streamed kernels'
    // binding writability is accurate: resident tiles compute while newly
    // staged bytes are still read. Zero remains the diagnostic escape hatch.
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ASYNC_SPLIT");
    return !(value && *value && std::string_view(value) == "0");
  }();
  return enabled;
}

// Experimental opt-in while tree-verify routing is validated: the event
// path is row-order agnostic, but tree batches route comb nodes rather than
// chain rows and were excluded from the original split validation.
[[nodiscard]] bool qwen4AsyncExpertTreeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ASYNC_TREE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Must mirror ops::MoE's streamed gate/up fusion gate: fused threadgroups
// cover 32 output columns, split ones 64. The compact GPU grid writer gets
// the column count from here.
[[nodiscard]] bool qwen4StreamFusedEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_MOE_GGUF_STREAM_FUSED");
    return !value || *value == '\0' || std::string_view(value) != "0";
  }();
  return enabled;
}

// Diagnostic only: keep the hit/miss tables but wait for the miss bytes
// before either pass. Comparing this with the overlapped order separates
// split-table logic errors from CPU-write/GPU-read overlap hazards.
[[nodiscard]] bool qwen4ExpertProgressiveEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PROGRESSIVE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

[[nodiscard]] bool qwen4ExpertRoundsEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ROUNDS");
    return value && *value && atoi(value) > 1;
  }();
  return enabled;
}
[[nodiscard]] bool qwen4AsyncExpertSplitSerializeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ASYNC_SPLIT_SERIALIZE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Diagnostic only: serialize one batch's hit repetition before its miss
// repetition with a compute-completion event. SPLIT_SERIALIZE orders the
// bytes alone; this separates hit/miss GPU overlap from split-table logic.
[[nodiscard]] bool qwen4AsyncExpertSplitPassSerializeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ASYNC_SPLIT_PASS_SERIALIZE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Whole-step temporal expert prediction. Horizon mode predicts layer N's
// next decode-step experts from layer N's just-observed exact union, without
// hidden states or a speculative router. It uses the shared D1 staging pool
// but gives reads nearly a whole decode step to complete. Default off.
[[nodiscard]] bool qwen4ExpertHorizonEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_HORIZON");
    // Validated campaign default (byte-exact anchor, replicated +1.5-2 tok/s
    // at width 16): on unless explicitly disabled.
    return (!value || !*value || std::string_view(value) != "0") ||
           qwen4ExpertR3PipelineEnabled();
  }();
  return enabled;
}

// R3 pipeline rewrite: synchronous prediction ranking at exact-routing
// visibility, exact-first launch inside the staging worker activation, and
// one deep cross-layer speculative admission queue. It consumes the shared
// staging pool but never changes authoritative routing or expert bytes.
// Default off; HORIZON and compact-native remain independent layered flags.
[[nodiscard]] bool qwen4ExpertR3PipelineEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_R3_PIPELINE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Cold prefill-to-decode priming. Exact prefill routing popularity is the
// only evidence available before the first decode transition; this opt-in
// uses it for step-targeted staging and as horizon's cold fallback ranking.
// It never changes authoritative routing or expert bytes. Default off.
[[nodiscard]] bool qwen4ExpertPrefillPrimeEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PREFILL_PRIME");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Prediction-informed arena replacement. This consumes the same same-layer
// temporal transition tables as horizon, but changes only which resident
// expert capacity evicts; it never changes routing, bytes, or publication.
// Default on: quiet-machine validation showed arena hit 0.927 -> 0.944 and
// misses 2.82 -> 2.12 per batch at 15G; eviction contents are cache state
// only, so correctness is unaffected. Set the override to 0 to disable.
[[nodiscard]] bool qwen4ExpertBeladyEvictEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_BELADY_EVICT");
    if (!value) return true;
    return *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Cold-victim candidates inspected for one replacement. The validated
// frontier scans the full zero-score tail (512); smaller values are
// strict-order ablations and values are capped at the expert count.
// zero/one are strict-order ablations and values are capped at the expert count.
[[nodiscard]] uint32_t qwen4ExpertBeladyEvictScan() {
  static const uint32_t scan = [] {
    uint32_t experts = 512;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_BELADY_SCAN")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0')
        experts = static_cast<uint32_t>(std::min<unsigned long>(parsed, 512));
    }
    return experts;
  }();
  return scan;
}

// Upstream-style deep speculative staging. Unlike direct device-slot
// readahead, predicted bytes land in one shared host staging pool indexed by
// (layer, expert); exact demand adopts only pieces already complete and
// foreground-reads the rest. Horizon mode implies this pool, as does prefill
// priming: the transition seed has no other byte-accurate consumer. Default
// off until the parent runtime gate.
[[nodiscard]] bool qwen4ExpertD1StagingEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_D1_STAGING");
    return (value && *value && std::string_view(value) != "0") ||
           qwen4ExpertHorizonEnabled() || qwen4ExpertPrefillPrimeEnabled();
  }();
  return enabled;
}

[[nodiscard]] uint64_t qwen4ExpertD1StagingBytes() {
  static const uint64_t bytes = [] {
    // Width-8 horizon prediction needs a deeper generation buffer than the
    // failed next-layer experiment: roughly one decode-step generation is
    // live at once. 512 MiB approximates the measured idle-window byte
    // budget in compact mode, while remaining an opt-in experimental cost.
    uint64_t megabytes =
        (qwen4ExpertHorizonEnabled() || qwen4ExpertPrefillPrimeEnabled())
            ? 512
            : 256;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGING_MB")) {
      char *end = nullptr;
      const unsigned long long parsed = std::strtoull(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        megabytes = parsed;
    }
    return megabytes << 20;
  }();
  return bytes;
}

[[nodiscard]] uint32_t qwen4ExpertD1StagingMaximumSlots() {
  static const uint32_t slots = [] {
    uint32_t slots = 512;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STAGING_MAX_SLOTS")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        slots = static_cast<uint32_t>(std::min<unsigned long>(parsed, 4096));
    }
    return slots;
  }();
  return slots;
}

[[nodiscard]] uint32_t qwen4ExpertD1StagingWidth() {
  static const uint32_t width = [] {
    uint32_t experts = 64;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_D1_WIDTH")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        experts = static_cast<uint32_t>(std::min<unsigned long>(parsed, 512));
    }
    return experts;
  }();
  return width;
}

// Per-layer ranked temporal predictions. Eight is deliberately conservative:
// even before wrong-prediction waste, much beyond roughly 400 MiB of horizon
// reads per decode step cannot fit the measured SSD idle windows. The shared
// pool's byte budget remains the physical truncation point.
[[nodiscard]] uint32_t qwen4ExpertHorizonWidth() {
  static const uint32_t width = [] {
    // Width 16 replicated positively at quality width (+1.66 tok/s median,
    // 3/3 rounds) and remained positive in the 32-token interleaved probe.
    uint32_t experts = 16;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_HORIZON_WIDTH")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        experts = static_cast<uint32_t>(std::min<unsigned long>(parsed, 512));
    }
    return experts;
  }();
  return width;
}

// Experts primed per layer at a prefill-to-decode transition. Eight seeds a
// meaningful first-step slice without letting layer-major admission crowd
// later layers out of the shared staging pool; the width is experimental.
[[nodiscard]] uint32_t qwen4ExpertPrefillPrimeWidth() {
  static const uint32_t width = [] {
    uint32_t experts = 8;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PREFILL_PRIME_WIDTH")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        experts = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64));
    }
    return experts;
  }();
  return width;
}

[[nodiscard]] uint32_t qwen4ExpertD1CopyWorkers() {
  static const uint32_t workers = [] {
    uint32_t count = 4;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_D1_COPY_THREADS")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        count = static_cast<uint32_t>(std::min<unsigned long>(parsed, 16));
    }
    return count;
  }();
  return workers;
}

[[nodiscard]] uint32_t qwen4ExpertD1ReadReaders() {
  static const uint32_t readers = [] {
    uint32_t count = 4;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_D1_READERS")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        count = static_cast<uint32_t>(std::min<unsigned long>(parsed, 8));
    }
    return count;
  }();
  return readers;
}

// Cross-block predictive expert readahead. It is a hint only: exact routing
// still demand-stages every expert it executes. The upstream-pattern form
// reads predicted experts directly into free device arena slots; the older
// host-cache prefetch remains available as a diagnostic escape hatch.
// RICHENGINE_QWEN4_EXPERT_LOOKAHEAD=1 enables prediction; D1 staging implies
// it unless LOOKAHEAD is explicitly set.
[[nodiscard]] bool qwen4ExpertLookaheadEnabled() {
  static const bool enabled = [] {
    // Horizon mode is an isolation experiment: its temporal predictor owns
    // the staging pool, without the failed next-layer speculative router
    // competing for the same slots. This suppression deliberately wins even
    // when benchmark templates carry LOOKAHEAD or D1_STAGING forward; the
    // explicit combination escape hatch is HORIZON_WITH_LOOKAHEAD=1.
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_LOOKAHEAD");
    // R3 is explicitly the unified predictor pipeline: cross-block and
    // same-layer horizon evidence coexist in one admission queue, so the
    // horizon isolation experiment's suppression does not apply to it.
    if (qwen4ExpertR3PipelineEnabled())
      return !value || !*value || std::string_view(value) != "0";
    const char *combine =
        std::getenv("RICHENGINE_QWEN4_EXPERT_HORIZON_WITH_LOOKAHEAD");
    const bool combineLegacy =
        combine && *combine && std::string_view(combine) != "0";
    if (qwen4ExpertHorizonEnabled() && !combineLegacy) return false;
    if (value && *value) return std::string_view(value) != "0";
    return qwen4ExpertD1StagingEnabled();
  }();
  return enabled;
}

// Direct device-slot readahead is the default prediction consumer. Setting
// RICHENGINE_QWEN4_EXPERT_DEVICE_READAHEAD=0 restores the older host-cache
// prefetch hint for comparison.
[[nodiscard]] bool qwen4ExpertDeviceReadaheadEnabled() {
  static const bool enabled = [] {
    if (qwen4ExpertD1StagingEnabled()) return false;
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_DEVICE_READAHEAD");
    return !(value && *value && std::string_view(value) == "0");
  }();
  return enabled;
}

// High arena slots statically reserved for direct device readahead. Eight is
// the same victim margin asynchronous exact batches already leave unused;
// making it physical prevents wrong speculation from evicting demand-proven
// low-slot residents. Zero restores the legacy unified-cache experiment.
[[nodiscard]] uint32_t qwen4ExpertSpeculativeSlots() {
  static const uint32_t count = [] {
    uint32_t slots = 8;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_SPECULATIVE_SLOTS")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0')
        slots = static_cast<uint32_t>(std::min<unsigned long>(parsed, 64));
    }
    return slots;
  }();
  return count;
}

// Cross-step boundary readahead. The final streamed block otherwise has no
// next block to predict, so the SSD goes idle through the decode-step tail
// and the next block's first exact reads. This opt-in wraps that prediction
// to the first streamed block of the next step. It remains only a cache hint:
// the next step's exact routing stays authoritative.
[[nodiscard]] bool qwen4ExpertWrapLookaheadEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_WRAP_LOOKAHEAD");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}
// How many streamed layers ahead the lookahead prediction targets. Depth one
// is the next layer (~1.5ms window, tighter than the read latency); deeper
// targets trade router-input drift for a window long enough to finish in.
[[nodiscard]] uint32_t qwen4ExpertLookaheadDepth() {
  static const uint32_t depth = [] {
    uint32_t count = 1;
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_LOOKAHEAD_DEPTH")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        count = static_cast<uint32_t>(std::min<unsigned long>(parsed, 8));
    }
    return count;
  }();
  return depth;
}

// Measurement experiment: start predictive host/device reads as soon as the
// prediction routings are visible instead of deferring them behind this
// layer's exact staging tail. Exact demand remains authoritative.
[[nodiscard]] bool qwen4ExpertImmediatePredictionEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PREDICT_IMMEDIATE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// Number of highest-ranked predictions sent to direct device-slot readahead
// in hybrid mode. Zero keeps the existing all-or-nothing device/host choice.
// Positive values use copy-free direct placement only for the strongest few
// experts and send the deeper tail to the host staging cache, bounding the
// victim cost of device speculation while preserving continuous readahead.
[[nodiscard]] bool qwen4ExpertRouteTraceEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_ROUTE_TRACE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

void printExpertTraceIds(const char *type, uint32_t layer, uint32_t sourceLayer,
                         uint64_t value, std::span<const uint32_t> ids) {
  fprintf(stderr,
          "qwen4expert-route-trace type=%s layer=%u source=%u value=%llu ids=",
          type, layer, sourceLayer, static_cast<unsigned long long>(value));
  for (size_t index = 0; index < ids.size(); ++index)
    fprintf(stderr, "%s%u", index ? "," : "", ids[index]);
  fprintf(stderr, "\n");
}

// Host prefetch readers per prediction batch. Eight preserves the historical
// conservative background share; sixteen matches the reader count at which
// the slice sizes reach the drive's efficient large-request regime. Exact
// foreground demand still preempts every speculative reader.
[[nodiscard]] unsigned qwen4ExpertHostReadaheadReaders() {
  static const unsigned readers = [] {
    if (const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_HOST_READERS")) {
      char *end = nullptr;
      const unsigned long parsed = std::strtoul(value, &end, 10);
      if (end != value && *end == '\0' && parsed)
        return static_cast<unsigned>(std::clamp<unsigned long>(parsed, 1, 32));
    }
    return 8u;
  }();
  return readers;
}

[[nodiscard]] uint32_t qwen4ExpertHybridDirectExperts() {
  static const uint32_t count = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_HYBRID_DIRECT");
    if (!value || !*value) return 0u;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0') return 0u;
    return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, 0, 16));
  }();
  return count;
}

[[nodiscard]] uint32_t qwen4ExpertLookaheadExperts() {
  static const uint32_t count = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_LOOKAHEAD_EXPERTS");
    if (!value || !*value) return 8u;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0') return 8u;
    return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, 1, 64));
  }();
  return count;
}

[[nodiscard]] bool qwen4ExpertStreamStatsEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STREAM_STATS");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

[[nodiscard]] float qwen4ExpertLookaheadMargin() {
  static const float margin = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_LOOKAHEAD_MARGIN");
    if (!value || !*value) return 0.025F;
    char *end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed)) return 0.025F;
    return std::clamp(parsed, 0.0F, 1.0F);
  }();
  return margin;
}

enum class Qwen4ExpertPredictorMode : uint8_t { Router, Cross, Hybrid };

// Offline route traces favored exact-source conditional history blended with
// the speculative router over either signal alone. The mode remains an
// environment control so the central benchmark can compare router-only,
// cross-only, and hybrid arms on one binary.
[[nodiscard]] Qwen4ExpertPredictorMode qwen4ExpertPredictorMode() {
  static const Qwen4ExpertPredictorMode mode = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_PREDICTOR");
    if (!value || !*value) return Qwen4ExpertPredictorMode::Hybrid;
    const std::string_view mode(value);
    if (mode == "router") return Qwen4ExpertPredictorMode::Router;
    if (mode == "cross") return Qwen4ExpertPredictorMode::Cross;
    return Qwen4ExpertPredictorMode::Hybrid;
  }();
  return mode;
}

[[nodiscard]] float qwen4ExpertPredictorWeight(const char *name, float fallback) {
  const char *value = std::getenv(name);
  if (!value || !*value) return fallback;
  char *end = nullptr;
  const float parsed = std::strtof(value, &end);
  if (end == value || *end != '\0' || !std::isfinite(parsed)) return fallback;
  return std::clamp(parsed, 0.0F, 16.0F);
}

[[nodiscard]] float qwen4ExpertPredictorRouterWeight() {
  static const float weight =
      qwen4ExpertPredictorWeight("RICHENGINE_QWEN4_EXPERT_PREDICT_ROUTER_WEIGHT", 1.0F);
  return weight;
}

[[nodiscard]] float qwen4ExpertPredictorCrossWeight() {
  static const float weight =
      qwen4ExpertPredictorWeight("RICHENGINE_QWEN4_EXPERT_PREDICT_CROSS_WEIGHT", 2.0F);
  return weight;
}

void ensureQwen4ExpertStreamAsync(Qwen4ExpExpertStreaming &stream) {
  if (!stream.async)
    stream.async = std::make_shared<Qwen4ExpExpertStreamAsync>();
}

// Construct or geometry-check the shared D1 staging pool for one layer's
// expert table. The pool deliberately holds plane-slice bytes exactly as the
// arenas consume them, so both padded and compact-native tables work without
// repacking logic.
void ensureQwen4ExpertStagingPool(
    Qwen4ExpExpertStreaming &stream,
    const std::array<uint64_t, kPackedExpertRegions> &regionBytes) {
  if (!qwen4ExpertD1StagingEnabled()) return;
  if (!stream.stagingPool) {
    ExpertStagingPool::Options options;
    options.bytes = qwen4ExpertD1StagingBytes();
    options.copyWorkers = qwen4ExpertD1CopyWorkers();
    options.readReaders = qwen4ExpertD1ReadReaders();
    options.maximumSlots = qwen4ExpertD1StagingMaximumSlots();
    if (qwen4ExpertR3PipelineEnabled()) {
      options.pieceBytes = uint64_t{512} << 10;
    } else {
      // Keep legacy HORIZON/D1 arms region-granular. R3 alone owns the
      // upstream 512 KiB piece experiment, so R3-off controls retain their
      // validated queue shape as well as their exact byte semantics.
      options.pieceBytes = std::max<uint64_t>(
          1, *std::max_element(regionBytes.begin(), regionBytes.end()));
    }
    stream.stagingPool =
        std::make_shared<ExpertStagingPool>(regionBytes, options);
    return;
  }
  if (stream.stagingPool->regionBytes() != regionBytes)
    throw WeightStoreError("qwen4exp expert staging pool geometry changed");
}

void noteQwen4ExpertStagingGeometry(
    std::array<uint64_t, kPackedExpertRegions> &maximum,
    const PackedExpertTable &table) {
  for (uint32_t r = 0; r < kPackedExpertRegions; ++r)
    maximum[r] = std::max(maximum[r], table.regions[r].sliceBytes);
}

// The routed experts' per-layer streaming infrastructure (the note above):
// for every layer a PackedExpertStore over its packed file's expert slices
// and an ExpertArena of device slots, sharing the engine's one SSD reader
// pool. The resident routed segments stay: the forward pass is unchanged.
void openExpertStreaming(metal::MetalBackend &backend,
                         const TargetLayout &layout,
                         const PackedTargetFiles &packed,
                         Qwen4ExpWeights &weights) {
  Qwen4ExpExpertStreaming &stream = weights.expertStreaming;
  stream.requested = true;
  stream.hostCacheBytes = expertStreamBytes(
      "RICHENGINE_QWEN4_EXPERT_CACHE_BYTES", uint64_t{128} << 20);
  stream.arenaBytes =
      expertStreamBytes("RICHENGINE_QWEN4_EXPERT_ARENA_BYTES",
                        defaultQwen4ExpertArenaBytes(backend));
  auto readers = std::make_shared<SsdReaders>(kSsdReaders);
  stream.stores.reserve(layout.layers);
  stream.arenas.reserve(layout.layers);
  std::array<uint64_t, kPackedExpertRegions> stagingRegionBytes{};
  for (uint32_t index = 0; index < layout.layers; ++index) {
    const ops::MoeWeights &moe =
        std::get<ops::MoeWeights>(weights.layers[index].ffn);
    const ops::BlockMoeWeights &block = moe.blocks();
    // The router's output rows are the expert count ([experts][hidden] F32).
    const uint32_t experts = block.router.outputSize;
    const PackedExpertTable table = packedExpertTable(
        "layer-" + std::to_string(index) + "-experts", block.gate.routed,
        block.up.routed, block.down.routed, experts);
    noteQwen4ExpertStagingGeometry(stagingRegionBytes, table);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = stream.hostCacheBytes;
    storeOptions.readers = readers;
    // A decode step's read-ahead: its rows' experts' slices.
    storeOptions.prefetchSlices = 16 * kPackedExpertRegions;
    storeOptions.prefetchReaders = qwen4ExpertHostReadaheadReaders();
    auto source = std::make_shared<WeightSource>(
        packed.directory / ("layer-" + std::to_string(index) + ".bin"));
    // The layer's image already holds the file's every byte; the store's
    // reads copy from it while it is resident and touch storage while it
    // is released (WeightImages::release/restore, or a component the
    // images do not name).
    const WeightImages &images = packed.images;
    const std::string component =
        "target/layer-" + std::to_string(index) + ".bin";
    stream.stores.push_back(std::make_shared<PackedExpertStore>(
        table,
        openBufferRowReader(std::move(source), [&images, component] {
          return images.imageBytes(component);
        }),
        std::move(storeOptions)));
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
      for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
        planes[z][p] =
            table.regions[z * kPackedExpertPlanes + p].sliceBytes;
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = stream.arenaBytes;
    arenaOptions.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = experts;
    configureQwen4ExpertWaterfill(arenaOptions);
    if (qwen4ExpertLookaheadEnabled() && qwen4ExpertDeviceReadaheadEnabled())
      arenaOptions.speculativeSlots = qwen4ExpertSpeculativeSlots();
    auto arena = std::make_shared<ExpertArena>(backend, planes, table,
                                               arenaOptions);
    arena->setMaterializedAccounting(weights.expertMaterializedBytes);
    stream.arenas.push_back(std::move(arena));
  }
  ensureQwen4ExpertStagingPool(stream, stagingRegionBytes);
  ensureQwen4ExpertStreamAsync(stream);
  stream.async->configureExpertLayers(stream.arenas, stream.stores,
                                      stream.stagingPool);
}

uint64_t compactPlaneUnitBytes(uint32_t formatId, uint32_t plane,
                               uint64_t &unitColumns) {
  if (formatId >= GGUF_FMT_COUNT || plane >= kPackedExpertPlanes)
    throw WeightStoreError("compact-native expert plane has an invalid format");
  const QuantFormat &format = kQuantFormats[formatId];
  unitColumns = plane == 2 ? 32ull * format.meta_groups : 32ull;
  return plane == 0 ? format.plane0_bytes
                    : plane == 1 ? format.plane1_bytes : format.meta_bytes;
}

// Byte count of compactPlaneLayout's traversal (GgufExpertStream.cpp): row
// tile, valid column unit, then the tile's valid rows. Whole tiles can merge
// adjacent units; a partial tail tile cannot because each expanded unit still
// reserves 256 rows, so the copy below walks unit by unit.
uint64_t compactNativePlaneBytes(uint32_t formatId, uint32_t plane,
                                 uint64_t rows, uint64_t validRows,
                                 uint64_t columns, uint64_t validColumns) {
  uint64_t unitColumns = 32;
  const uint64_t unitBytes =
      compactPlaneUnitBytes(formatId, plane, unitColumns);
  if (!unitBytes) return 0;
  if (!rows || rows % QUANT_TILE_ROWS || validRows > rows || !columns ||
      columns % unitColumns || validColumns > columns)
    throw WeightStoreError("compact-native expert plane geometry is not aligned");
  const uint64_t validUnits =
      validColumns ? (validColumns - 1) / unitColumns + 1 : 0;
  uint64_t bytes = 0;
  for (uint64_t tile = 0; tile < rows / QUANT_TILE_ROWS; ++tile) {
    const uint64_t tileRow = tile * QUANT_TILE_ROWS;
    const uint64_t validInTile =
        validRows > tileRow
            ? std::min<uint64_t>(QUANT_TILE_ROWS, validRows - tileRow)
            : 0;
    bytes += validUnits * validInTile * unitBytes;
  }
  return bytes;
}

metal::MetalBuffer compactNativePlaneCopy(
    metal::MetalBackend &backend, const metal::MetalBuffer &source,
    uint32_t formatId, uint32_t plane, uint64_t rows, uint64_t validRows,
    uint64_t columns, uint64_t validColumns, const std::string &label) {
  uint64_t unitColumns = 32;
  const uint64_t unitBytes =
      compactPlaneUnitBytes(formatId, plane, unitColumns);
  if (!unitBytes) return {};
  const uint64_t compactBytes = compactNativePlaneBytes(
      formatId, plane, rows, validRows, columns, validColumns);
  const QuantFormat &format = kQuantFormats[formatId];
  const GgufPlaneBytes expanded =
      ggufPlaneBytes(format, rows, columns);
  const uint64_t expandedBytes =
      plane == 0 ? expanded.plane0 : plane == 1 ? expanded.plane1 : expanded.meta;
  if (!source || source.sizeBytes() < expandedBytes || !source.contents())
    throw WeightStoreError("compact-native shared expert source is not host visible");
  metal::MetalBuffer copy = backend.allocateBuffer(
      compactBytes, metal::BufferStorage::Shared, label);
  if (!copy.contents())
    throw WeightStoreError("compact-native shared expert copy is not host visible");
  const uint64_t units = columns / unitColumns;
  const uint64_t validUnits =
      validColumns ? (validColumns - 1) / unitColumns + 1 : 0;
  uint8_t *out = static_cast<uint8_t *>(copy.contents());
  const uint8_t *in = static_cast<const uint8_t *>(source.contents());
  uint64_t cursor = 0;
  for (uint64_t tile = 0; tile < rows / QUANT_TILE_ROWS; ++tile) {
    const uint64_t tileRow = tile * QUANT_TILE_ROWS;
    const uint64_t validInTile =
        validRows > tileRow
            ? std::min<uint64_t>(QUANT_TILE_ROWS, validRows - tileRow)
            : 0;
    if (!validInTile) continue;
    for (uint64_t unit = 0; unit < validUnits; ++unit) {
      const uint64_t expandedOffset =
          quant_tile_index(static_cast<uint32_t>(tileRow),
                           static_cast<uint32_t>(unit),
                           static_cast<uint32_t>(units)) *
          unitBytes;
      const uint64_t bytes = validInTile * unitBytes;
      if (expandedOffset + bytes > expandedBytes ||
          cursor + bytes > compactBytes)
        throw WeightStoreError("compact-native shared expert copy exceeds its plane");
      std::memcpy(out + cursor, in + expandedOffset, bytes);
      cursor += bytes;
    }
  }
  if (cursor != compactBytes)
    throw WeightStoreError("compact-native shared expert copy is incomplete");
  return copy;
}

ops::QuantizedSegment compactNativeSharedSegment(
    metal::MetalBackend &backend, const ops::QuantizedSegment &source,
    uint64_t validRows, uint64_t validColumns, uint32_t layer,
    const char *projection) {
  ops::QuantizedSegment compact = source;
  const uint32_t format = source.formatId;
  if (format >= GGUF_FMT_COUNT)
    throw WeightStoreError("compact-native shared expert is not a GGUF segment");
  const uint64_t rows = source.outputSize;
  const uint64_t columns = source.inputSize;
  const std::string prefix = "expert-compact-shared-layer-" +
                             std::to_string(layer) + "-" + projection + "-";
  compact.plane0 = compactNativePlaneCopy(
      backend, source.plane0, format, 0, rows, validRows, columns,
      validColumns, prefix + "plane0");
  compact.plane1 = compactNativePlaneCopy(
      backend, source.plane1, format, 1, rows, validRows, columns,
      validColumns, prefix + "plane1");
  compact.meta = compactNativePlaneCopy(
      backend, source.meta, format, 2, rows, validRows, columns,
      validColumns, prefix + "meta");
  return compact;
}

// Streamed-pass weight view of one compact-native layer. Routed segments keep
// no planes either way; only their metadata shrinks to the valid width. The
// shared expert keeps its padded metadata (the plan's validation shape) while
// its plane bytes become the compacted layout the streamed kernels read.
ops::MoeWeights makeCompactNativeMoeWeights(
    metal::MetalBackend &backend, const ops::MoeWeights &resident,
    uint32_t validWidth, uint32_t layer) {
  if (resident.layout() != ops::WeightLayout::Block32)
    throw WeightStoreError("compact-native experts require GGUF block weights");
  ops::BlockMoeWeights compact = resident.blocks();
  const uint32_t experts = compact.router.outputSize;
  if (!experts || !validWidth || validWidth % 64)
    throw WeightStoreError("compact-native expert width is invalid");
  const auto rejectMxfp4 = [](uint32_t format) {
    if (format == GGUF_FMT_MXFP4)
      throw WeightStoreError(
          "compact-native streamed experts do not support MXFP4");
  };
  rejectMxfp4(compact.gate.routed.formatId);
  rejectMxfp4(compact.up.routed.formatId);
  rejectMxfp4(compact.down.routed.formatId);
  rejectMxfp4(compact.gate.shared.formatId);
  rejectMxfp4(compact.up.shared.formatId);
  rejectMxfp4(compact.down.shared.formatId);
  compact.gate.routed.outputSize = experts * validWidth;
  compact.up.routed.outputSize = experts * validWidth;
  compact.down.routed.inputSize = validWidth;
  compact.gate.shared = compactNativeSharedSegment(
      backend, compact.gate.shared, validWidth,
      compact.gate.shared.inputSize, layer, "gate");
  compact.up.shared = compactNativeSharedSegment(
      backend, compact.up.shared, validWidth, compact.up.shared.inputSize,
      layer, "up");
  compact.down.shared = compactNativeSharedSegment(
      backend, compact.down.shared, compact.down.shared.outputSize,
      validWidth, layer, "down");
  return ops::MoeWeights{std::move(compact)};
}

// Fill the streamed binding's arena addressing fields. Empty slotTable means
// the arena's demand table. Expert-major chunks always stride planes by one
// slot span; compact-native slices additionally carry their valid gate/up row
// count. A missing plane1 repeats meta, matching the chunk-address table's
// convention.
ops::MoeStreamBinding qwen4StreamBinding(
    const ExpertArena &arena, const Qwen4ExpExpertStreaming &stream,
    const metal::MetalBuffer &slots = {}) {
  ops::MoeStreamBinding binding{slots ? slots : arena.slotTable(),
                                arena.chunkAddresses(),
                                arena.layout().floorSlots,
                                arena.layout().chunkSlots};
  for (uint32_t z = 0; z < kPackedExpertProjections; ++z) {
    for (uint32_t p = 0; p < kPackedExpertPlanes; ++p) {
      const uint64_t stride = arena.spanBytes();
      if (stride > std::numeric_limits<uint32_t>::max())
        throw WeightStoreError("streamed expert plane stride overflows");
      binding.planeStrides[z][p] = static_cast<uint32_t>(stride);
    }
    if (!binding.planeStrides[z][1])
      binding.planeStrides[z][1] = binding.planeStrides[z][2];
  }
  if (stream.compactNative) binding.validRows = stream.compactValidWidth;
  return binding;
}

// The GGUF form of openExpertStreaming: each layer's sidecar already holds
// engine-native, expert-major plane slices. The default path expands their
// compact storage back to qwen4exp's padded 768-wide experts; compact-native
// mode binds the compact regions directly. Sidecars are generated from a
// temporary full GGUF image on first use.
void openGgufExpertStreaming(metal::MetalBackend &backend,
                             const TargetLayout &layout,
                             GgufTargetLoader &gguf,
                             Qwen4ExpWeights &weights) {
  Qwen4ExpExpertStreaming &stream = weights.expertStreaming;
  stream.requested = true;
  stream.hostCacheBytes = expertStreamBytes(
      "RICHENGINE_QWEN4_EXPERT_CACHE_BYTES", uint64_t{128} << 20);
  stream.arenaBytes =
      expertStreamBytes("RICHENGINE_QWEN4_EXPERT_ARENA_BYTES",
                        defaultQwen4ExpertArenaBytes(backend));
  auto readers = std::make_shared<SsdReaders>(kSsdReaders);
  stream.compactNative = qwen4ExpertCompactNativeEnabled();
  stream.stores.reserve(layout.layers);
  stream.arenas.reserve(layout.layers);
  std::array<uint64_t, kPackedExpertRegions> stagingRegionBytes{};
  if (stream.compactNative) stream.compactWeights.reserve(layout.layers);
  for (uint32_t index = 0; index < layout.layers; ++index) {
    const std::filesystem::path path = gguf.ensureExpertStream(index);
    GgufExpertStreamFile sidecar =
        openGgufExpertStream(path, index, gguf.sourceBytes());
    PackedExpertTable table = sidecar.table;
    table.name = "layer-" + std::to_string(index) + "-experts";
    std::unique_ptr<RowReader> reader;
    if (stream.compactNative) {
      // An unpadded width needs no compaction pass: the physical expert-major
      // spans already are the compact-native layout.
      const bool compactIdentity =
          sidecar.compaction.validExpertWidth == layout.packedExpertWidth;
      if (!sidecar.compaction.enabled && !compactIdentity)
        throw WeightStoreError(
            "compact-native experts require a compacted expert-stream sidecar");
      table.regions = sidecar.compaction.regions;
      table.validate();
      reader = openRowReader(sidecar.source);
      const ops::MoeWeights &resident =
          std::get<ops::MoeWeights>(weights.layers[index].ffn);
      const ops::BlockMoeWeights &blocks = resident.blocks();
      if (blocks.gate.routed.formatId != sidecar.compaction.formats[0] ||
          blocks.up.routed.formatId != sidecar.compaction.formats[1] ||
          blocks.down.routed.formatId != sidecar.compaction.formats[2])
        throw WeightStoreError(
            "compact-native expert sidecar formats do not match the layer");
      if (!stream.compactValidWidth)
        stream.compactValidWidth = sidecar.compaction.validExpertWidth;
      if (stream.compactValidWidth != sidecar.compaction.validExpertWidth)
        throw WeightStoreError(
            "compact-native expert widths differ across layers");
    } else {
      reader = openGgufExpertStreamReader(sidecar);
    }
    noteQwen4ExpertStagingGeometry(stagingRegionBytes, table);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = stream.hostCacheBytes;
    storeOptions.readers = readers;
    storeOptions.prefetchSlices = 16 * kPackedExpertRegions;
    storeOptions.prefetchReaders = qwen4ExpertHostReadaheadReaders();
    stream.stores.push_back(std::make_shared<PackedExpertStore>(
        table, std::move(reader), std::move(storeOptions)));
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
      for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
        planes[z][p] =
            table.regions[z * kPackedExpertPlanes + p].sliceBytes;
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = stream.arenaBytes;
    arenaOptions.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = table.experts;
    configureQwen4ExpertWaterfill(arenaOptions);
    if (qwen4ExpertLookaheadEnabled() && qwen4ExpertDeviceReadaheadEnabled())
      arenaOptions.speculativeSlots = qwen4ExpertSpeculativeSlots();
    auto arena = std::make_shared<ExpertArena>(backend, planes, table,
                                               arenaOptions);
    arena->setMaterializedAccounting(weights.expertMaterializedBytes);
    stream.arenas.push_back(std::move(arena));
    if (stream.compactNative) {
      const ops::MoeWeights &resident =
          std::get<ops::MoeWeights>(weights.layers[index].ffn);
      stream.compactWeights.push_back(makeCompactNativeMoeWeights(
          backend, resident, stream.compactValidWidth, index));
    }
  }
  ensureQwen4ExpertStagingPool(stream, stagingRegionBytes);
  ensureQwen4ExpertStreamAsync(stream);
  stream.async->configureExpertLayers(stream.arenas, stream.stores,
                                      stream.stagingPool);
}

Qwen4ExpWeights loadQwen4ExpWeights(metal::MetalBackend &backend,
                                    const TargetLayout &layout,
                                    const TargetFiles &files) {
  requireQwen4ExpLayout(layout);
  const auto *packed = std::get_if<PackedTargetFiles>(&files);
  const auto *ggufRef = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files);
  GgufTargetLoader *gguf = ggufRef ? &ggufRef->get() : nullptr;
  if (!packed && !gguf)
    throw WeightStoreError("qwen4exp loads from packed files or a GGUF target only");
  const BlockTargetFormat format;
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  Qwen4ExpWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  result.extras.reserve(layout.layers);
  for (uint32_t index = 0; index < layout.layers; ++index) {
    const bool fullAttention = layout.isFullAttentionLayer(index);
    WeightFile file = packed ? packed->layer(index) : gguf->layer(index);
    TargetLayerWeights &layer = result.layers.emplace_back();
    Qwen4ExpLayerExtras &extra = result.extras.emplace_back();
    extra.mixerHyper = readHyper(file, format, layout, true, "mixer-hyper");
    layer.mixer =
        readMixer(file, format, layout.mixerGeometry(), fullAttention);
    if (fullAttention) extra.indexer = readIndexer(file, format, layout);
    extra.ffnHyper = readHyper(file, format, layout, true, "ffn-hyper");
    layer.ffn = readMoeBlock(file, gguf && expertStreamingRequested(layout));
    if (index == layout.pleLayer)
      extra.ple = readPle(file, format, layout);
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = packed ? packed->head() : gguf->head();
    result.finalHyper = readHyper(file, format, layout, false, "final-hyper");
    result.logitsProjection = format.projection(
        file, paddedVocabularySize(layout.vocabularySize), layout.hiddenSize,
        "logits");
    // bf16 logits would round near-ties together: their spacing is 0.125
    // at logits of 16 to 32.
    result.logitsProjection.destination = ops::FloatOutput::Float32;
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = packed ? packed->embedding() : gguf->embedding();
    result.tokenEmbedding =
        format.embedding(file, layout.vocabularySize, layout.hiddenSize);
    file.finish();
    result.files.push_back(file.record());
  }
  if (packed) {
    const std::filesystem::path path = packed->directory / "ple-table.bin";
    auto source = std::make_shared<WeightSource>(path);
    const PleTableSource table = readPleTableSource(
        *source, layout, result, packed->images.contentIdentity());
    if (pleTableStreams(table.planeBytes)) {
      result.streamedTable = openPleRowStore(std::move(source), table, layout);
      result.pleRowBytes = static_cast<uint32_t>(
          ggufRowBytes(kQuantFormats[table.format], layout.pleHeadDimension));
      result.pleFormat = table.format;
      result.files.push_back(table.record);
    } else {
      WeightFile file = packed->images.load(
          packedImage(path, "target/ple-table.bin", kPleTableMagic, 0, 0));
      result.pleHash = readPleHash(file, layout, result);
      result.pleTable = readBlockEmbedding(
          file, static_cast<uint32_t>(result.pleHash.tableRows),
          layout.pleHeadDimension, "ple-table");
      file.finish();
      result.files.push_back(file.record());
    }
  } else {
    // The GGUF keeps the hash in metadata and the table in native GGUF rows
    // (possibly in the second split part). The 28.8 GB production table is
    // always streamed; a resident GGUF-table image is intentionally not a
    // second memory layout.
    result.pleHash = readGgufPleHash(*gguf, layout, result);
    const GgufPleTableRows table = gguf->pleTableRows();
    // Split-GGUF writers may pad the physical table; rows past the hash's
    // logical end are never read.
    if (table.rows.rows < result.pleHash.tableRows)
      throw WeightStoreError("GGUF PLE table is smaller than its hash metadata");
    if (!pleTableStreams(table.planeBytes))
      throw WeightStoreError("resident qwen4exp GGUF PLE tables are unsupported");
    PleTableSource source;
    source.rows = table.rows;
    source.planeBytes = table.planeBytes;
    source.format = table.format;
    source.record = table.record;
    result.streamedTable = openPleRowStore(table.source, source, layout);
    result.pleRowBytes = table.rows.rowBytes;
    result.pleFormat = table.format;
    result.files.push_back(table.record);
  }
  if (expertStreamingRequested(layout)) {
    if (packed) openExpertStreaming(backend, layout, *packed, result);
    else openGgufExpertStreaming(backend, layout, *gguf, result);
  }
  if (hyperTiledWeightsEnabled()) {
    std::vector<TiledHyperRepack> repacks = repackTiledHyperWeights(result);
    WeightImages &images = packed ? packed->images : gguf->weightImages();
    images.addPostRestore([repacks = std::move(repacks)] {
      permuteTiledHyperPlanes(repacks);
    });
  }
  result.manifestFingerprintSha256 = weightManifestFingerprint(result.files);
  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  return result;
}

TargetModelGeometry targetModelGeometry(const Qwen4ExpWeights &weights) {
  TargetModelGeometry geometry =
      targetModelGeometry(static_cast<const TargetModelWeights &>(weights));
  // The extras' projections the base pass does not see: both mixes' gates,
  // each indexer's projections, the PLE layer's and the final mix's.
  const auto include = [&](const ops::Projection &projection) {
    geometry.prefillProjections.push_back(projection.shape());
    geometry.decodeProjections.push_back(projection.shape());
  };
  for (const Qwen4ExpLayerExtras &extra : weights.extras) {
    include(extra.mixerHyper.down);
    include(extra.mixerHyper.up);
    if (extra.indexer) {
      include(extra.indexer->query);
      include(extra.indexer->key);
    }
    include(extra.ffnHyper.down);
    include(extra.ffnHyper.up);
    if (extra.ple) {
      include(extra.ple->key);
      include(extra.ple->value);
    }
  }
  include(weights.finalHyper.down);
  include(weights.finalHyper.up);
  for (auto *shapes :
       {&geometry.prefillProjections, &geometry.decodeProjections}) {
    std::sort(shapes->begin(), shapes->end());
    shapes->erase(std::unique(shapes->begin(), shapes->end()),
                  shapes->end());
  }
  return geometry;
}

// The qwen4exp layer encoder. The residual it encodes is hyperConnections
// fp32 streams per row, not the hidden rows every other target's steps
// hold, so the step buffers the family needs — the streams, a mix's
// normalized/low/gate/weights rows, the mixer's branch target, the PLE rows
// and the QSA score/mask/list scratch (upstream Qwen4Scratch) — the encoder
// allocates itself (Qwen4ExpTarget::addPrefillLayer/addVerify in
// runtime/qwen4/model is the call-order reference).

// Explicitly provisioned live DMTP execution. The checkpoint path is a
// separate opt-in because the production weight pipeline does not yet install
// the native-MTP artifact; RICHENGINE_DMTP alone retains slice-1 capture-only
// behaviour. The runner consumes the existing expert cache and never creates
// one at serve time.
struct Qwen4DmtpExecution final {
  std::unique_ptr<Qwen4MtpRunner> runner;
  std::optional<Qwen4MtpRuntimeState> state;
  metal::MetalBuffer pairTokens;      // uint32 [prefillTokenBudget]
  metal::MetalBuffer pairEmbeddings;  // bf16 [pairs][2560]
  metal::MetalBuffer pairResiduals;   // bf16 [pairs][10240]
  metal::MetalBuffer pairPositions;   // int32 [pairs]
  metal::MetalBuffer pairWriteCounts; // uint32 fragment-count slots
  metal::MetalBuffer t1Input;         // bf16 compact vocabulary-head rows
  metal::MetalBuffer t1Logits;        // fp32 compact vocabulary rows
  metal::MetalBuffer t1PartialValues; // fp32 [rows][32 argmax parts]
  metal::MetalBuffer t1PartialIndices;// uint32 [rows][32 argmax parts]
  // Measurement-only dense-expert shadow (RICHENGINE_DMTP_COMPARE_DENSE):
  // a second full runner owning the dense BF16 expert form plus its own
  // runtime state, fed exactly the same prefill/commit rows as the
  // production runner. Its T1 rows land in compareT1Tokens so the host can
  // log how often the affine-Q4 production path and the dense reference
  // path disagree on the native-MTP proposal for identical inputs. Never
  // consumed by the draft; purely diagnostic.
  std::unique_ptr<Qwen4MtpRunner> compareRunner;
  std::optional<Qwen4MtpRuntimeState> compareState;
  metal::MetalBuffer compareHmtpStash;
  metal::MetalBuffer compareT1Tokens;
  metal::MetalBuffer compareT1Input;
  metal::MetalBuffer compareT1Logits;
  metal::MetalBuffer compareT1PartialValues;
  metal::MetalBuffer compareT1PartialIndices;
  std::array<bool, ExecutionLimits::maximumBatchWidth> prefillActive{};
  std::array<bool, ExecutionLimits::maximumBatchWidth> pendingAnchor{};
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> pendingAnchorPosition{};
  std::array<uint64_t, ExecutionLimits::maximumBatchWidth> pendingAnchorOrdinal{};
};

class Qwen4LayerEncoder final : public TargetLayerEncoder {
public:
  explicit Qwen4LayerEncoder(const TargetModel &model)
      : model_(model),
        weights_(static_cast<const Qwen4ExpWeights &>(*model.weights_)),
        auxiliaryOffset_(
            weights_.layout.gdnStateLayout().convolutionBytes() +
            weights_.layout.gdnStateLayout().recurrentBytes()) {
    const TargetLayout &layout = weights_.layout;
    prefill_ = stepScratch(model_.backend_, layout,
                           ExecutionLimits::prefillTokenBudget, false);
    verify_ = stepScratch(model_.backend_, layout,
                          uint64_t{ExecutionLimits::maximumBatchWidth} *
                              ExecutionLimits::targetVerifyRows,
                          true);
    const bool streamed = weights_.streamedTable != nullptr;
    prefillPle_ = pleScratch(model_.backend_, layout,
                           ExecutionLimits::prefillTokenBudget,
                           weights_.pleRowBytes, streamed);
    verifyPle_ = pleScratch(model_.backend_, layout,
                            uint64_t{ExecutionLimits::maximumBatchWidth} *
                                ExecutionLimits::targetVerifyRows,
                            weights_.pleRowBytes, streamed);
    // The RoPE inverse frequencies the rope tables were made of
    // (PrefillArena fills its own the same way): the indexer's pool rotates
    // the pooled block keys with them.
    ropeInverseFrequencies_ = model_.backend_.allocateBuffer(
        uint64_t{layout.rotaryPairs} * sizeof(float),
        metal::BufferStorage::Shared, "qwen4-rope-frequencies");
    auto *frequencies =
        static_cast<float *>(ropeInverseFrequencies_.contents());
    if (!frequencies)
      throw std::logic_error("qwen4exp RoPE frequencies are not CPU-visible");
    for (uint32_t dim = 0; dim < layout.rotaryPairs; ++dim)
      frequencies[dim] = std::pow(
          layout.rotaryTheta, -static_cast<float>(dim) / layout.rotaryPairs);
    // DMTP capture plumbing (RICHENGINE_DMTP, first integration slice): the
    // runner-owned bf16 staging the end of each verify/prefill step copies
    // the pre-mix residual streams into. Nullopt when the flag is absent —
    // no allocation happens and no capture dispatch is ever encoded, so the
    // flag-off build behaves exactly as before this slice.
    dmtpCapture_ = makeQwen4MtpCaptureState(
        model_.backend_, layout.streamWidth(),
        ExecutionLimits::maximumBatchWidth * ExecutionLimits::targetVerifyRows,
        ExecutionLimits::prefillTokenBudget, ExecutionLimits::maximumBatchWidth);
  }

  // Issue the cold-transition seed once per prefill evidence generation. The
  // reads are ordinary staging-pool speculation: exact routing for targetStep
  // retires their untaken tails, adopts only completed pieces, and remains the
  // sole authority over which experts execute.
  void primePrefillDecodeStaging() const {
    const Qwen4ExpExpertStreaming &stream = weights_.expertStreaming;
    if (!qwen4ExpertPrefillPrimeEnabled() || !stream.async ||
        !stream.stagingPool)
      return;
    uint64_t generation = 0;
    if (!stream.async->claimPrefillPrimeGeneration(generation)) return;
    try {
      auto async = stream.async;
      auto pool = stream.stagingPool;
      const uint32_t width = qwen4ExpertPrefillPrimeWidth();
      const uint32_t layers = static_cast<uint32_t>(
          std::min(stream.arenas.size(), stream.stores.size()));
      uint32_t totalStarted = 0;
      uint32_t layersStarted = 0;
      for (uint32_t layer = 0; layer < layers; ++layer) {
        if (!stream.arenas[layer] || !stream.stores[layer]) continue;
        const uint32_t experts = stream.arenas[layer]->experts();
        if (!experts) continue;
        std::vector<float> scores;
        async->addPrefillFrequencyScores(layer, experts, scores);
        std::vector<uint32_t> order;
        order.reserve(experts);
        for (uint32_t expert = 0; expert < experts; ++expert)
          if (scores[expert] > 0.0F) order.push_back(expert);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
          return scores[a] > scores[b];
        });
        std::vector<uint32_t> missing;
        missing.reserve(std::min<size_t>(width, order.size()));
        for (const uint32_t expert : order) {
          if (missing.size() >= width) break;
          if (stream.arenas[layer]->slotOf(expert) == UINT32_MAX)
            missing.push_back(expert);
        }
        if (missing.empty()) continue;
        uint64_t targetStep = 1;
        if (layer < async->decodeEvents.size())
          targetStep = async->decodeEvents[layer].serial + 1;
        const uint64_t epoch = pool->layerEpoch(layer);
        const uint32_t staged = pool->start(
            layer, stream.stores[layer], std::span<const uint32_t>(missing),
            epoch, targetStep);
        if (!staged) continue;
        totalStarted += staged;
        ++layersStarted;
        async->stagingStartedExperts.fetch_add(staged,
                                               std::memory_order_relaxed);
        async->predictionBatches.fetch_add(1, std::memory_order_relaxed);
        async->predictedExperts.fetch_add(missing.size(),
                                          std::memory_order_relaxed);
      }
      if (qwen4ExpertStageTraceEnabled())
        fprintf(stderr,
                "qwen4expert-stage-event type=prefill-prime generation=%llu t=%llu layers=%u started=%u width=%u\n",
                static_cast<unsigned long long>(generation),
                static_cast<unsigned long long>(qwen4ExpertTraceUs()),
                layersStarted, totalStarted, width);
    } catch (...) {
      // Priming is strictly a residency hint. Exact prefill/decode routing
      // remains authoritative even if this speculative admission fails.
    }
  }


  Qwen4DmtpExecution *ensureDmtpExecution() const {
    if (!dmtpCapture_) return nullptr;
    if (!dmtpExecution_) {
      const char *checkpointPath = std::getenv("RICHENGINE_DMTP_CHECKPOINT");
      if (!checkpointPath || !checkpointPath[0]) return nullptr;
      auto execution = std::make_unique<Qwen4DmtpExecution>();
      const std::filesystem::path checkpointFile(checkpointPath);
      const std::filesystem::path expertCache(checkpointFile.string() + ".q4experts");
      std::error_code error;
      if (!std::filesystem::exists(checkpointFile, error))
        throw std::runtime_error("RICHENGINE_DMTP_CHECKPOINT does not exist");
      // Measurement-only ablation: RICHENGINE_DMTP_DENSE_EXPERTS swaps the
      // 1.5 GiB affine-Q4 expert slabs for the full 5 GiB dense BF16
      // checkpoint experts. Everything else in the commit pass is unchanged,
      // so A/B acceptance differences isolate the Q4 approximation.
      const bool denseExperts = std::getenv("RICHENGINE_DMTP_DENSE_EXPERTS") != nullptr;
      if (!denseExperts && !std::filesystem::exists(expertCache, error))
        throw std::runtime_error(
            "DMTP requires an existing q4expert cache; serve-time cache construction is disabled");
      Qwen4MtpCheckpoint checkpoint(checkpointFile);
      Qwen4MtpConfig config;
      config.lanes = ExecutionLimits::maximumBatchWidth;
      config.expertCachePath = expertCache;
      config.loadQuantizedExperts = !denseExperts;
      config.fullDenseExperts = denseExperts;
      Qwen4MtpWeights weights = loadQwen4MtpWeights(model_.backend_, checkpoint, config);
      execution->runner = std::make_unique<Qwen4MtpRunner>(
          model_.backend_, std::move(weights), config);
      execution->state = makeQwen4MtpRuntimeState(
          model_.backend_, ExecutionLimits::maximumBatchWidth,
          RICHENGINE_MTP_PROOF_MAX_CONTEXT, Qwen4MtpGeometry::verifyRows);
      // Two packed prefill steps are the command format's maximum today;
      // keeping their host-filled assembly rows disjoint prevents a later
      // step's encode-time writes from overwriting an earlier step's pending
      // GPU inputs.
      const uint64_t pairs = uint64_t{ExecutionLimits::prefillTokenBudget} * 2;
      execution->pairTokens = model_.backend_.allocateBuffer(
          pairs * sizeof(uint32_t), metal::BufferStorage::Shared, "dmtp-pair-tokens");
      execution->pairEmbeddings = model_.backend_.allocateBuffer(
          pairs * Qwen4MtpGeometry::hiddenSize * sizeof(uint16_t),
          metal::BufferStorage::Shared, "dmtp-pair-embeddings");
      execution->pairResiduals = model_.backend_.allocateBuffer(
          pairs * Qwen4MtpGeometry::hyperWidth * sizeof(uint16_t),
          metal::BufferStorage::Shared, "dmtp-pair-residuals");
      execution->pairPositions = model_.backend_.allocateBuffer(
          pairs * sizeof(int32_t), metal::BufferStorage::Shared, "dmtp-pair-positions");
      execution->pairWriteCounts = model_.backend_.allocateBuffer(
          pairs * sizeof(uint32_t), metal::BufferStorage::Shared,
          "dmtp-pair-write-counts");
      // T1's one-row-per-lane shared-head pass still evaluates the GGUF
      // decode tile's padded storage rows. The compact scratch is execution-
      // owned because the draft may reorder or drop lanes before its next use.
      constexpr uint32_t t1Rows = ops::kMaximumDecodeTileRows;
      execution->t1Input = model_.backend_.allocateBuffer(
          uint64_t{t1Rows} * Qwen4MtpGeometry::hiddenSize * sizeof(uint16_t),
          metal::BufferStorage::Shared, "dmtp-t1-input");
      execution->t1Logits = model_.backend_.allocateBuffer(
          uint64_t{t1Rows} * model_.geometry_.paddedVocabularySize * sizeof(float),
          metal::BufferStorage::Shared, "dmtp-t1-logits");
      execution->t1PartialValues = model_.backend_.allocateBuffer(
          uint64_t{t1Rows} * 32 * sizeof(float),
          metal::BufferStorage::Shared, "dmtp-t1-partial-values");
      execution->t1PartialIndices = model_.backend_.allocateBuffer(
          uint64_t{t1Rows} * 32 * sizeof(uint32_t),
          metal::BufferStorage::Shared, "dmtp-t1-partial-indices");
      // Measurement-only dense shadow: RICHENGINE_DMTP_COMPARE_DENSE loads a
      // second full runner with dense BF16 experts and mirrors every feed and
      // commit into it. It exists to measure how often the production expert
      // precision flips the native T1 argmax on identical live inputs. It is
      // skipped when production itself already runs dense experts (nothing to
      // compare) and never affects drafting or acceptance.
      if (!denseExperts && std::getenv("RICHENGINE_DMTP_COMPARE_DENSE")) {
        Qwen4MtpCheckpoint compareCheckpoint(checkpointFile);
        Qwen4MtpConfig compareConfig;
        compareConfig.lanes = ExecutionLimits::maximumBatchWidth;
        compareConfig.expertCachePath = expertCache;
        compareConfig.loadQuantizedExperts = false;
        compareConfig.fullDenseExperts = true;
        Qwen4MtpWeights compareWeights =
            loadQwen4MtpWeights(model_.backend_, compareCheckpoint, compareConfig);
        execution->compareRunner = std::make_unique<Qwen4MtpRunner>(
            model_.backend_, std::move(compareWeights), compareConfig);
        execution->compareState = makeQwen4MtpRuntimeState(
            model_.backend_, ExecutionLimits::maximumBatchWidth,
            RICHENGINE_MTP_PROOF_MAX_CONTEXT, Qwen4MtpGeometry::verifyRows);
        execution->compareHmtpStash = model_.backend_.allocateBuffer(
            uint64_t{ExecutionLimits::maximumBatchWidth} *
                Qwen4MtpGeometry::hiddenSize * sizeof(float),
            metal::BufferStorage::Shared, "dmtp-compare-hmtp-stash");
        execution->compareT1Tokens = model_.backend_.allocateBuffer(
            uint64_t{ExecutionLimits::maximumBatchWidth} * sizeof(uint32_t),
            metal::BufferStorage::Shared, "dmtp-compare-t1-tokens");
        execution->compareT1Input = model_.backend_.allocateBuffer(
            uint64_t{t1Rows} * Qwen4MtpGeometry::hiddenSize * sizeof(uint16_t),
            metal::BufferStorage::Shared, "dmtp-compare-t1-input");
        execution->compareT1Logits = model_.backend_.allocateBuffer(
            uint64_t{t1Rows} * model_.geometry_.paddedVocabularySize * sizeof(float),
            metal::BufferStorage::Shared, "dmtp-compare-t1-logits");
        execution->compareT1PartialValues = model_.backend_.allocateBuffer(
            uint64_t{t1Rows} * 32 * sizeof(float),
            metal::BufferStorage::Shared, "dmtp-compare-t1-values");
        execution->compareT1PartialIndices = model_.backend_.allocateBuffer(
            uint64_t{t1Rows} * 32 * sizeof(uint32_t),
            metal::BufferStorage::Shared, "dmtp-compare-t1-indices");
        if (void *contents = execution->compareT1Tokens.contents())
          std::memset(contents, 0, execution->compareT1Tokens.sizeBytes());
      }
      dmtpExecution_ = std::move(execution);
    }
    return dmtpExecution_ && dmtpExecution_->runner ? dmtpExecution_.get() : nullptr;
  }

  // Incremental MTP prefill feed for the non-anchor prompt inputs. Pairs are
  // ascending token positions max(1,p)..p+rows-1: the first position of a
  // continuation chunk consumes the preserved incoming carry, the rest consume
  // this chunk's captured rows. The terminal token at promptTokens is the
  // generated anchor and is fed at the first decode commit, when that token
  // exists.
  void encodeDmtpPrefillFeed(TargetModel::PrefillStep &step) const {
    Qwen4DmtpExecution *execution = ensureDmtpExecution();
    if (!execution) return;
    Qwen4MtpRuntimeState &runtime = *execution->state;
    constexpr uint32_t hidden = Qwen4MtpGeometry::hiddenSize;
    constexpr uint32_t wide = Qwen4MtpGeometry::hyperWidth;
    constexpr uint32_t width = Qwen4MtpGeometry::verifyRows;
    auto *pairTokens = static_cast<uint32_t *>(execution->pairTokens.contents());
    auto *pairPositions = static_cast<int32_t *>(execution->pairPositions.contents());
    auto *pairCounts = static_cast<uint32_t *>(execution->pairWriteCounts.contents());
    if (!pairTokens || !pairPositions || !pairCounts)
      throw std::logic_error("DMTP prefill assembly scratch is not CPU-visible");

    struct Fragment final {
      uint32_t stateLane = 0;
      uint32_t pairBegin = 0;
      uint32_t rows = 0;
      uint32_t logicalStart = 0;
    };
    if (step.stepIndex >= 2)
      throw std::runtime_error("DMTP prefill supports at most two packed steps");
    const uint32_t pairBase =
        step.stepIndex * ExecutionLimits::prefillTokenBudget;
    const uint32_t pairLimit = pairBase + ExecutionLimits::prefillTokenBudget;
    std::vector<Fragment> fragments;
    uint32_t pairCount = pairBase;
    for (const TargetModelPrefillSequence &sequence : step.sequences) {
      const uint64_t begin = sequence.chunk.committed_tokens;
      const uint64_t end = begin + sequence.rows;
      const uint32_t stateLane = sequence.stateLane;
      if (stateLane >= ExecutionLimits::maximumBatchWidth)
        throw std::invalid_argument("DMTP prefill state lane out of range");
      if (begin == 0) {
        execution->prefillActive[stateLane] = false;
        execution->pendingAnchor[stateLane] = false;
      } else if (!execution->prefillActive[stateLane]) {
        throw std::runtime_error(
            "DMTP v1 does not support a request whose prefill starts mid-prompt");
      }
      if (!sequence.inputTokens || !sequence.targetPositions)
        throw std::invalid_argument("DMTP prefill sequence lacks input rows");
      const auto *input = static_cast<const uint32_t *>(sequence.inputTokens.contents());
      const auto *rope = static_cast<const uint32_t *>(sequence.targetPositions.contents());
      if (!input || !rope)
        throw std::logic_error("DMTP prefill inputs are not CPU-visible");

      const uint64_t firstToken = std::max<uint64_t>(1, begin);
      if (firstToken < end) {
        const uint32_t firstPair = pairCount;
        const uint32_t logicalStart = static_cast<uint32_t>(firstToken - 1);
        for (uint64_t position = firstToken; position < end; ++position) {
          if (pairCount >= pairLimit)
            throw std::runtime_error("DMTP prefill pair assembly overflow");
          const uint32_t local = static_cast<uint32_t>(position - begin);
          const uint32_t row = sequence.rowBegin + local;
          const uint32_t pair = pairCount++;
          const uint32_t ropeT = rope[uint64_t{row} * 3];
          if (rope[uint64_t{row} * 3 + 1] != ropeT ||
              rope[uint64_t{row} * 3 + 2] != ropeT)
            throw std::runtime_error(
                "DMTP v1 supports scalar-text RoPE rows only");
          pairTokens[pair] = input[row];
          pairPositions[pair] = static_cast<int32_t>(ropeT);
          metal::MetalBuffer destination = execution->pairResiduals.subview(
              uint64_t{pair} * wide * sizeof(uint16_t),
              uint64_t{wide} * sizeof(uint16_t));
          if (position == begin) {
            metal::MetalBuffer source = dmtpCapture_->prefillCarryPrevious.subview(
                uint64_t{stateLane} * wide * sizeof(uint16_t),
                uint64_t{wide} * sizeof(uint16_t));
            ops::RowCopy::add(step.graph, std::move(source), {0, wide, 0},
                              std::move(destination), {0, wide, 0}, 1, wide);
          } else {
            const uint32_t captureRow =
                sequence.rowBegin + static_cast<uint32_t>(position - 1 - begin);
            ops::RowCopy::add(step.graph, dmtpCapture_->prefillRows,
                              {captureRow, wide, 0}, std::move(destination),
                              {0, wide, 0}, 1, wide);
          }
        }
        const uint32_t count = pairCount - firstPair;
        for (uint32_t offset = 0; offset < count; offset += width) {
          const uint32_t rows = std::min(width, count - offset);
          fragments.push_back({stateLane, firstPair + offset, rows,
                               logicalStart + offset});
        }
      }
      execution->prefillActive[stateLane] = true;
      if (sequence.promptTokens && end == sequence.promptTokens) {
        execution->pendingAnchor[stateLane] = true;
        execution->pendingAnchorPosition[stateLane] = sequence.postPromptRopePosition;
        execution->pendingAnchorOrdinal[stateLane] = sequence.promptTokens - 1;
      }
    }
    if (pairCount == pairBase) return;

    const uint32_t assembledPairs = pairCount - pairBase;
    metal::MetalBuffer assembledTokens = execution->pairTokens.subview(
        uint64_t{pairBase} * sizeof(uint32_t),
        uint64_t{assembledPairs} * sizeof(uint32_t));
    metal::MetalBuffer assembledEmbeddings = execution->pairEmbeddings.subview(
        uint64_t{pairBase} * hidden * sizeof(uint16_t),
        uint64_t{assembledPairs} * hidden * sizeof(uint16_t));
    ops::Embedding::add(step.graph, std::move(assembledTokens),
                        model_.tokenEmbedding(), std::move(assembledEmbeddings),
                        assembledPairs);
    for (const Fragment &fragment : fragments) {
      pairCounts[fragment.pairBegin] = fragment.rows;
      Qwen4MtpFeedInputs feed;
      feed.tokenEmbeddings = execution->pairEmbeddings.subview(
          uint64_t{fragment.pairBegin} * hidden * sizeof(uint16_t),
          uint64_t{fragment.rows} * hidden * sizeof(uint16_t));
      feed.residualStreams = execution->pairResiduals.subview(
          uint64_t{fragment.pairBegin} * wide * sizeof(uint16_t),
          uint64_t{fragment.rows} * wide * sizeof(uint16_t));
      feed.hmtpStash = dmtpCapture_->hmtpStash;
      feed.positionsBuffer = execution->pairPositions.subview(
          uint64_t{fragment.pairBegin} * sizeof(int32_t),
          uint64_t{fragment.rows} * sizeof(int32_t));
      feed.writeRowsBuffer = execution->pairWriteCounts.subview(
          uint64_t{fragment.pairBegin} * sizeof(uint32_t), sizeof(uint32_t));
      feed.rows = fragment.rows;
      feed.stateLane = fragment.stateLane;
      feed.logicalStart = fragment.logicalStart;
      execution->runner->encodeFeedRows(step.graph, runtime, feed);
      // Dense shadow mirror: identical rows, independent runtime state. The
      // shadow never writes the production hmtp stash.
      if (execution->compareRunner) {
        Qwen4MtpFeedInputs shadow = feed;
        shadow.hmtpStash = execution->compareHmtpStash;
        execution->compareRunner->encodeFeedRows(step.graph, *execution->compareState, shadow);
      }
    }
  }

  // The shared T1 head chain: gather the per-state-lane hmtp rows into the
  // compact head tile, run the target's shared quantized vocabulary
  // projection, argmax the fp32 logits in parallel partial passes and
  // scatter the winner into the persistent per-state-lane T1 slot the draft
  // consumes. Identical for the commit pass (hmtp gathered at retained-1)
  // and the terminal prefill anchor (hmtp of the first generated token's
  // row): both stash rows are the MTP hidden after consuming the next
  // cycle's anchor token, so both head passes predict the anchor's
  // successor — exactly what row 1 of that cycle's draft input must be.
  // `shadow` selects the measurement-only dense-compare buffer set
  // (RICHENGINE_DMTP_COMPARE_DENSE); nothing production reads those slots.
  void encodeDmtpT1Head(metal::CommandGraph &graph,
                        Qwen4DmtpExecution *execution,
                        std::span<const uint32_t> stateLanes,
                        const ops::LinearScratch &linearScratch,
                        bool shadow) const {
    const uint32_t lanes = static_cast<uint32_t>(stateLanes.size());
    if (!lanes) return;
    constexpr uint32_t hidden = Qwen4MtpGeometry::hiddenSize;
    const ops::Projection &head = model_.vocabularyProjection();
    const ops::Linear &linear = model_.operators_.linear();
    // Every production decode GEMM tile is an eight-row activation tile. T1
    // needs only one row per lane, but the head contract requires the full
    // lane stride; the gather zero-fills slots 1..7 and argmax reads slot 0.
    constexpr uint32_t t1ActivationRows = 8;
    const ops::LinearPlan headPlan = linear.decodePlan(
        head, lanes, ops::LinearEpilogue::None, nullptr, t1ActivationRows);
    if (headPlan.storageRows() > ops::kMaximumDecodeTileRows)
      throw std::runtime_error("DMTP T1 head tile exceeds its scratch rows");
    const metal::MetalBuffer stash =
        shadow ? execution->compareHmtpStash : dmtpCapture_->hmtpStash;
    const metal::MetalBuffer input =
        shadow ? execution->compareT1Input : execution->t1Input;
    const metal::MetalBuffer logits =
        shadow ? execution->compareT1Logits : execution->t1Logits;
    const metal::MetalBuffer partialValues =
        shadow ? execution->compareT1PartialValues : execution->t1PartialValues;
    const metal::MetalBuffer partialIndices =
        shadow ? execution->compareT1PartialIndices : execution->t1PartialIndices;
    const metal::MetalBuffer tokens =
        shadow ? execution->compareT1Tokens : dmtpCapture_->t1Tokens;
    DmtpT1GatherParams gather{};
    gather.rows = headPlan.storageRows();
    gather.lanes = lanes;
    gather.hidden = hidden;
    gather.rowStride = t1ActivationRows;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      gather.stateLanes[lane] = stateLanes[lane];
    const uint64_t gatherElements = uint64_t{gather.rows} * hidden;
    graph.add("dmtp_gather_hmtp_t1", {stash, input}, gather,
              {(gatherElements + 255) / 256, 1, 1}, {256, 1, 1});
    linear.add(graph, {.input = input, .output = logits, .scratch = linearScratch},
               head, headPlan);
    DmtpT1ArgmaxParams argmax{};
    argmax.lanes = lanes;
    argmax.vocabulary = model_.geometry_.vocabularySize;
    argmax.stride = head.outputSize;
    argmax.rowStride = t1ActivationRows;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      argmax.stateLanes[lane] = stateLanes[lane];
    graph.add("dmtp_argmax_t1_partial", {logits, partialValues, partialIndices},
              argmax, {lanes, 32, 1}, {256, 1, 1});
    graph.add("dmtp_argmax_t1_reduce", {partialValues, partialIndices, tokens},
              argmax, {lanes, 1, 1}, {32, 1, 1});
  }

  void encodeDmtpPrefillAnchors(
      metal::CommandGraph &graph, std::span<const uint32_t> stateLanes,
      std::span<const uint32_t> anchorTokens, bool tree,
      ops::LinearScratch linearScratch) const override {
    Qwen4DmtpExecution *execution = ensureDmtpExecution();
    if (!execution) return;
    if (tree)
      throw std::runtime_error(
          "DMTP v1 does not support tree-verify batches");
    if (stateLanes.size() != anchorTokens.size())
      throw std::invalid_argument("invalid DMTP anchor batch");
    Qwen4MtpRuntimeState &runtime = *execution->state;
    constexpr uint32_t hidden = Qwen4MtpGeometry::hiddenSize;
    constexpr uint32_t wide = Qwen4MtpGeometry::hyperWidth;
    auto *pairTokens = static_cast<uint32_t *>(execution->pairTokens.contents());
    auto *pairPositions = static_cast<int32_t *>(execution->pairPositions.contents());
    auto *pairCounts = static_cast<uint32_t *>(execution->pairWriteCounts.contents());
    if (!pairTokens || !pairPositions || !pairCounts)
      throw std::logic_error("DMTP anchor assembly scratch is not CPU-visible");
    const uint32_t lanes = static_cast<uint32_t>(stateLanes.size());
    // Finish each lane's prefill chain exactly once: the terminal prompt
    // residual carry pairs with the first generated anchor token. This row
    // also produces the prefill hmtp stash the first decode cycle's T1
    // production below reads.
    std::vector<uint32_t> fedStateLanes;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      const uint32_t stateLane = stateLanes[lane];
      if (stateLane >= ExecutionLimits::maximumBatchWidth ||
          !execution->pendingAnchor[stateLane])
        continue;
      fedStateLanes.push_back(stateLane);
      pairTokens[lane] = anchorTokens[lane];
      pairPositions[lane] =
          static_cast<int32_t>(execution->pendingAnchorPosition[stateLane]);
      pairCounts[lane] = 1;
      metal::MetalBuffer tokenView = execution->pairTokens.subview(
          uint64_t{lane} * sizeof(uint32_t), sizeof(uint32_t));
      metal::MetalBuffer embeddingView = execution->pairEmbeddings.subview(
          uint64_t{lane} * hidden * sizeof(uint16_t),
          uint64_t{hidden} * sizeof(uint16_t));
      ops::Embedding::add(graph, std::move(tokenView), model_.tokenEmbedding(),
                          embeddingView, 1);
      metal::MetalBuffer residualView = dmtpCapture_->prefillCarry.subview(
          uint64_t{stateLane} * wide * sizeof(uint16_t),
          uint64_t{wide} * sizeof(uint16_t));
      Qwen4MtpFeedInputs feed;
      feed.tokenEmbeddings = embeddingView;
      feed.residualStreams = residualView;
      feed.hmtpStash = dmtpCapture_->hmtpStash;
      feed.positionsBuffer = execution->pairPositions.subview(
          uint64_t{lane} * sizeof(int32_t), sizeof(int32_t));
      feed.writeRowsBuffer = execution->pairWriteCounts.subview(
          uint64_t{lane} * sizeof(uint32_t), sizeof(uint32_t));
      feed.rows = 1;
      feed.stateLane = stateLane;
      feed.logicalStart =
          static_cast<uint32_t>(execution->pendingAnchorOrdinal[stateLane]);
      feed.writeHmtp = true;
      execution->runner->encodeFeedRows(graph, runtime, feed);
      if (execution->compareRunner) {
        Qwen4MtpFeedInputs shadow = feed;
        shadow.hmtpStash = execution->compareHmtpStash;
        execution->compareRunner->encodeFeedRows(graph, *execution->compareState, shadow);
      }
      execution->pendingAnchor[stateLane] = false;
    }

    // First-cycle T1: the anchor rows above are the MTP inputs whose token
    // is the first generated anchor and whose hmtp is the hidden after
    // consuming it — the same timing relationship the commit pass's
    // retained-1 gather has to the next cycle's anchor. Producing T1 here,
    // before this command's draft pass is encoded after it, gives the first
    // decode cycle a valid row-1 proposal instead of the zero-initialized
    // slot every later cycle already receives from the previous commit.
    // Only anchor-fed lanes participate: a mid-chain lane's stash holds the
    // hmtp its own next commit pass still needs to re-read, and rewriting
    // its T1 here would be redundant at best.
    if (!fedStateLanes.empty()) {
      encodeDmtpT1Head(graph, execution, fedStateLanes, linearScratch, false);
      if (execution->compareRunner)
        encodeDmtpT1Head(graph, execution, fedStateLanes, linearScratch, true);
    }
  }

  [[nodiscard]] bool dmtpActive() const override {
    const char *checkpointPath = std::getenv("RICHENGINE_DMTP_CHECKPOINT");
    return dmtpCapture_ && checkpointPath && checkpointPath[0];
  }

  [[nodiscard]] metal::MetalBuffer dmtpT1Tokens() const override {
    return dmtpCapture_ ? dmtpCapture_->t1Tokens : metal::MetalBuffer{};
  }

  [[nodiscard]] metal::MetalBuffer dmtpHmtpStash() const override {
    return dmtpCapture_ ? dmtpCapture_->hmtpStash : metal::MetalBuffer{};
  }

  [[nodiscard]] metal::MetalBuffer dmtpCompareT1Tokens() const override {
    Qwen4DmtpExecution *execution = dmtpExecution_.get();
    return execution && execution->compareRunner ? execution->compareT1Tokens
                                                 : metal::MetalBuffer{};
  }

  void encodeDmtpCommit(
      metal::CommandGraph &graph, metal::MetalBuffer outputTokens,
      metal::MetalBuffer retainedCounts, uint32_t lanes, uint32_t outputStride,
      std::span<const uint64_t> firstPositions,
      std::span<const uint32_t> stateLanes,
      std::span<const uint32_t> anchorTokens,
      ops::LinearScratch linearScratch) const override {
    Qwen4DmtpExecution *execution = ensureDmtpExecution();
    if (!execution) return;
    if (!lanes || firstPositions.size() != lanes || stateLanes.size() != lanes ||
        anchorTokens.size() != lanes || outputStride != Qwen4MtpGeometry::verifyRows)
      throw std::invalid_argument("invalid DMTP commit batch");
    Qwen4MtpRuntimeState &runtime = *execution->state;
    constexpr uint32_t hidden = Qwen4MtpGeometry::hiddenSize;
    constexpr uint32_t wide = Qwen4MtpGeometry::hyperWidth;
    auto *pairTokens = static_cast<uint32_t *>(execution->pairTokens.contents());
    auto *pairPositions = static_cast<int32_t *>(execution->pairPositions.contents());
    auto *pairCounts = static_cast<uint32_t *>(execution->pairWriteCounts.contents());
    if (!pairTokens || !pairPositions || !pairCounts)
      throw std::logic_error("DMTP commit assembly scratch is not CPU-visible");

    // Gather the device-selected OutputTokens rows through the target's own
    // embedding table. The gather precedes the fixed-width MTP pass in this
    // command; rejected rows are evaluated only for shape and are masked out
    // of every persistent write by the device RetainedCount prefix.
    ops::Embedding::add(graph, outputTokens, model_.tokenEmbedding(),
                        execution->pairEmbeddings, lanes * outputStride);
    Qwen4MtpCommitInputs commit;
    commit.tokenEmbeddings = execution->pairEmbeddings;
    commit.residualStreams = dmtpCapture_->verifyRows;
    commit.retainedCounts = retainedCounts;
    commit.hmtpStash = dmtpCapture_->hmtpStash;
    commit.firstPositions = firstPositions;
    commit.stateLanes = stateLanes;
    commit.lanes = lanes;
    commit.embeddingLaneStride = outputStride * hidden;
    commit.residualLaneStride = outputStride * wide;
    execution->runner->encodeCommitPass(graph, runtime, commit);

    // T1 is the shared target vocabulary head applied to the hmtp row the
    // commit pass just gathered at retained-1. Its fp32 logits are argmaxed
    // in parallel partial passes whose pairwise exact ordering scatters the
    // winner into the persistent per-state-lane T1 slot the draft consumes.
    encodeDmtpT1Head(graph, execution, stateLanes, linearScratch, false);

    // Measurement-only dense shadow (RICHENGINE_DMTP_COMPARE_DENSE): the
    // same commit rows and retained counts through the dense-expert runner,
    // then the same gather/head/argmax T1 production into compareT1Tokens.
    // Nothing in the draft or the acceptance path reads the shadow outputs;
    // the host logs the per-cycle agreement offline. The shadow chain is
    // encoded strictly after the production chain in the same command, so
    // the shared linear scratch is reused with the same ordering discipline
    // the production pass already relies on.
    if (execution->compareRunner) {
      Qwen4MtpCommitInputs shadowCommit = commit;
      shadowCommit.hmtpStash = execution->compareHmtpStash;
      execution->compareRunner->encodeCommitPass(graph, *execution->compareState,
                                                 shadowCommit);
      encodeDmtpT1Head(graph, execution, stateLanes, linearScratch, true);
    }
  }

  // The chunk's PLE row ids, computed on the CPU by the packed prefill's
  // input preparation (qwen4ExpPleRows into each sequence's pleRowIds),
  // into the scratch the gather reads. Upstream also opens a pass with
  // HyperConnection::addInit — the embedding rows become stream 0 of each
  // row's streams and the rest zero — and writes the QSA block records;
  // those land with their ops.
  void beginPrefill(TargetModel::PrefillStep &step) const override {
    const uint32_t heads = weights_.layout.pleHeads();
    auto *indices =
        static_cast<uint32_t *>(prefillPle_.pleIndices.contents());
    if (!indices)
      throw std::logic_error("qwen4exp PLE row ids are not CPU-visible");
    for (const TargetModelPrefillSequence &sequence : step.sequences) {
      if (sequence.pleRowIds.size() != uint64_t{sequence.rows} * heads ||
          sequence.rowBegin + sequence.rows > step.rows)
        throw std::invalid_argument("invalid qwen4exp PLE row ids");
      std::memcpy(indices + uint64_t{sequence.rowBegin} * heads,
                  sequence.pleRowIds.data(),
                  sequence.pleRowIds.size() * sizeof(uint32_t));
    }
    // A streamed table's rows are read now, before the command that
    // gathers them is submitted (upstream stages in beginPrefill too).
    if (weights_.streamedTable)
      stagePleRows(prefillPle_,
                   {indices, uint64_t{step.rows} * heads},
                   SparseRowUse::Prefill, /*adoptPrefetch=*/true);
    // The streams start as the embedding's rows (upstream addPrefillBegin),
    // and the QSA block records the host computed into each sequence's
    // qsaBlocks land in the scratch (upstream preparePrefill's writeBlocks).
    ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0],
                                  prefill_.streams, hyperShape(), step.rows);
    auto *records =
        static_cast<BlockIndexerBlock *>(prefill_.records.contents());
    if (!records)
      throw std::logic_error("qwen4exp QSA records are not CPU-visible");
    Qwen4PrefillExtension extension;
    const uint64_t capacity =
        prefill_.records.sizeBytes() / sizeof(BlockIndexerBlock);
    uint32_t recordOffset = 0;
    for (const TargetModelPrefillSequence &sequence : step.sequences) {
      const uint32_t count =
          qsaBlockCount(sequence.chunk.committed_tokens, sequence.rows);
      if (sequence.qsaBlocks.size() != count ||
          recordOffset + count > capacity)
        throw std::invalid_argument("invalid qwen4exp QSA block records");
      if (!sequence.indexTable)
        throw std::invalid_argument("qwen4exp prefill sequence lacks its index table");
      extension.recordOffsets.push_back(recordOffset);
      std::memcpy(records + recordOffset, sequence.qsaBlocks.data(),
                  count * sizeof(BlockIndexerBlock));
      recordOffset += count;
      extension.sparseAttention.push_back(ops::PagedAttention::prefillPlan(
          sequence.rows, model_.geometry_.attentionQueryHeads,
          model_.geometry_.layerKvLayout(false), /*sparse*/ true));
    }
    step.extension = std::move(extension);
  }

  void beginVerify(TargetModel::VerifyStep &step) const override {
    const Qwen4ExpExpertStreaming &stream = weights_.expertStreaming;
    if (stream.async) {
      if (stream.async->asyncStageFailures.load(std::memory_order_relaxed))
        throw PackedExpertError("qwen4exp asynchronous expert staging failed");
      if (stream.async->decodeEvents.size() != stream.arenas.size())
        stream.async->decodeEvents.resize(stream.arenas.size());
      if (stream.async->exactStaged.size() != stream.arenas.size())
        stream.async->exactStaged.resize(stream.arenas.size());
      for (auto &staged : stream.async->exactStaged)
        if (!staged) staged = std::make_shared<std::atomic<uint64_t>>(0);
      if (qwen4ExpertLookaheadEnabled() &&
          stream.async->predictions.size() != stream.arenas.size())
        stream.async->predictions.resize(stream.arenas.size());
      const bool crossPrediction =
          qwen4ExpertLookaheadEnabled() &&
          qwen4ExpertPredictorMode() != Qwen4ExpertPredictorMode::Router;
      const bool horizonPrediction = qwen4ExpertHorizonEnabled();
      const bool temporalPrediction =
          horizonPrediction || qwen4ExpertBeladyEvictEnabled();
      if (crossPrediction || temporalPrediction) {
        const std::lock_guard lock(stream.async->predictionMutex);
        if (stream.async->exactRoutes.size() != stream.arenas.size())
          stream.async->exactRoutes.resize(stream.arenas.size());
        if (stream.async->probeRouterPredictions.size() != stream.arenas.size())
          stream.async->probeRouterPredictions.resize(stream.arenas.size());
        const size_t tableSize =
            size_t{weights_.layout.experts} * weights_.layout.experts;
        if (crossPrediction) {
          if (stream.async->predictionCross.size() != stream.arenas.size())
            stream.async->predictionCross.resize(stream.arenas.size());
          for (std::vector<uint16_t> &table : stream.async->predictionCross)
            if (table.empty()) table.assign(tableSize, 0);
        }
        if (temporalPrediction) {
          if (stream.async->predictionTemporal.size() != stream.arenas.size())
            stream.async->predictionTemporal.resize(stream.arenas.size());
          for (std::vector<uint16_t> &table : stream.async->predictionTemporal)
            if (table.empty()) table.assign(tableSize, 0);
        }
      }
      for (size_t index = 0; index < stream.async->decodeEvents.size(); ++index) {
        Qwen4ExpExpertStreamAsync::DecodeLayerEvents &events =
            stream.async->decodeEvents[index];
        if (!events.routeReady) events.routeReady = model_.backend_.newSharedEvent();
        if (!events.predictionReady)
          events.predictionReady = model_.backend_.newSharedEvent();
        for (metal::SharedEvent &event : events.hitsReady)
          if (!event) event = model_.backend_.newSharedEvent();
        for (metal::SharedEvent &event : events.stageReady)
          if (!event) event = model_.backend_.newSharedEvent();
        for (metal::SharedEvent &event : events.hitDone)
          if (!event) event = model_.backend_.newSharedEvent();
        for (metal::SharedEvent &event : events.passDone)
          if (!event) event = model_.backend_.newSharedEvent();
        for (metal::SharedEvent &event : events.missChunkReady)
          if (!event) event = model_.backend_.newSharedEvent();
        for (metal::SharedEvent &event : events.guReady)
          if (!event) event = model_.backend_.newSharedEvent();
        const bool residentFastPath = qwen4ExpertResidentFastPathEnabled();
        if ((qwen4ExpertStageSpinEnabled() || residentFastPath) &&
            !events.stageSpin[0]) {
          try {
            constexpr uint64_t stride = 128;
            metal::MetalBuffer storage = model_.backend_.allocateBuffer(
                stride * Qwen4ExpExpertStreamAsync::kMaxAsyncBatches,
                metal::BufferStorage::Shared,
                "qwen4-expert-stage-spin-" + std::to_string(index));
            metal::MetalBuffer hitStorage = model_.backend_.allocateBuffer(
                stride * Qwen4ExpExpertStreamAsync::kMaxAsyncBatches,
                metal::BufferStorage::Shared,
                "qwen4-expert-hit-spin-" + std::to_string(index));
            if (void *contents = storage.contents())
              std::memset(contents, 0, storage.sizeBytes());
            if (void *contents = hitStorage.contents())
              std::memset(contents, 0, hitStorage.sizeBytes());
            for (uint32_t batch = 0;
                 batch < Qwen4ExpExpertStreamAsync::kMaxAsyncBatches; ++batch) {
              events.stageSpin[batch] = storage.subview(batch * stride, 16);
              events.hitSpin[batch] = hitStorage.subview(batch * stride, 16);
            }
          } catch (...) {
            // Without the fast path the shared-event waits remain complete.
          }
        }
        if (!events.residentSlots) {
          try {
            events.residentSlots = model_.backend_.allocateBuffer(
                uint64_t{weights_.layout.experts} * sizeof(uint32_t),
                metal::BufferStorage::Shared,
                "qwen4-expert-resident-slots-" + std::to_string(index));
            events.residentControl = model_.backend_.allocateBuffer(
                64, metal::BufferStorage::Shared,
                "qwen4-expert-resident-control-" + std::to_string(index));
            if (events.residentControl.contents())
              std::memset(events.residentControl.contents(), 0, 64);
          } catch (...) {
            events.residentSlots = {};
            events.residentControl = {};
          }
        }
        if (!qwen4ExpertLookaheadEnabled() ||
            index >= stream.async->predictions.size())
          continue;
        Qwen4ExpExpertStreamAsync::PredictionBuffers &prediction =
            stream.async->predictions[index];
        const uint32_t rows = ExecutionLimits::maximumBatchWidth *
                              ExecutionLimits::targetVerifyRows;
        if (prediction.rows < rows) {
          try {
            metal::MetalBuffer scores = model_.backend_.allocateBuffer(
                uint64_t{rows} * weights_.layout.experts * sizeof(float),
                metal::BufferStorage::Shared,
                "qwen4-expert-prediction-scores-" + std::to_string(index));
            metal::MetalBuffer ids = model_.backend_.allocateBuffer(
                uint64_t{rows} * weights_.layout.expertsPerToken *
                    sizeof(uint32_t),
                metal::BufferStorage::Shared,
                "qwen4-expert-prediction-ids-" + std::to_string(index));
            metal::MetalBuffer predictedWeights = model_.backend_.allocateBuffer(
                uint64_t{rows} * weights_.layout.expertsPerToken *
                    sizeof(float),
                metal::BufferStorage::Shared,
                "qwen4-expert-prediction-weights-" + std::to_string(index));
            prediction.scores = std::move(scores);
            prediction.ids = std::move(ids);
            prediction.weights = std::move(predictedWeights);
            prediction.rows = rows;
          } catch (...) {
            prediction = Qwen4ExpExpertStreamAsync::PredictionBuffers{};
          }
        }
      }
    }
    primePrefillDecodeStaging();
    ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0],
                                  verify_.streams, hyperShape(), step.rows);
    // The lanes' block records the host bound (their RoPE positions are its
    // to compute) move into the scratch; their first positions double as the
    // commit's (upstream prepareVerifyLane/verifyBlocks/verifyPositions).
    const uint32_t lanes = step.lanes;
    auto *records =
        static_cast<BlockIndexerBlock *>(verify_.records.contents());
    if (!records)
      throw std::logic_error("qwen4exp QSA records are not CPU-visible");
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      verifyFirstPositions_[lane] = step.chunks[lane].committed_tokens;
      const std::span<const BlockIndexerBlock> laneRecords =
          step.buffers.qsaBlocks.subspan(lane * kQsaLaneRecords,
                                         kQsaLaneRecords);
      const uint32_t count = qsaBlockCount(
          step.chunks[lane].committed_tokens, step.rowCapacity);
      if (laneRecords.size() < count)
        throw std::invalid_argument("invalid qwen4exp verify QSA records");
      std::memcpy(records + lane * kQsaLaneRecords, laneRecords.data(),
                  count * sizeof(BlockIndexerBlock));
      verifyBlockCounts_[lane] = count;
    }
    verifyLanes_ = lanes;
    verifyStride_ = step.rowCapacity;
    std::array<uint32_t, ExecutionLimits::maximumBatchWidth> histories{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      histories[lane] = step.chunks[lane].committed_tokens;
    Qwen4VerifyExtension extension;
    extension.sparseAttention.emplace(ops::PagedAttention::verifyPlan(
        lanes, model_.geometry_.attentionQueryHeads,
        model_.geometry_.layerKvLayout(false),
        std::span(histories).first(lanes), step.tree, step.liveNodes,
        step.rowCapacity, /*sparse*/ true));
    step.extension = std::move(extension);
  }

  // The encoder writes the capture layers' rows itself (the stream mean).
  [[nodiscard]] bool capturesHidden() const override { return true; }

  // The last hyper mix, not an ordinary final RMS norm, produces the rows
  // the vocabulary projection consumes (upstream addPrefillEnd/addVerify).
  [[nodiscard]] bool replacesFinalNorm() const override { return true; }
  void endPrefillStep(TargetModel::PrefillStep &step) const override {
    // DMTP capture (flag-gated, additive): the chunk's rows copied fp32→bf16
    // into the runner's staging while the pre-mix residual streams still hold
    // the final layer state, plus each sequence's last row into its carry
    // slot — the next chunk's first token pairs with it. The final mix does
    // not mutate the streams, so the copy reads the same rows before or after
    // it; encoding first keeps the dependency explicit. A sequence starting
    // at position 0 opens a new request chain (DMTP v1 reuses no prefix), so
    // the chain bookkeeping resets there.
    if (dmtpCapture_) {
      std::vector<Qwen4MtpPrefillChunkRecord> chunks;
      chunks.reserve(step.sequences.size());
      bool chainStart = false;
      for (const TargetModelPrefillSequence &sequence : step.sequences) {
        chunks.push_back({sequence.stateLane,
                          sequence.chunk.committed_tokens, sequence.rows,
                          sequence.rowBegin});
        chainStart = chainStart || sequence.chunk.committed_tokens == 0;
      }
      if (chainStart) dmtpCapture_->resetPrefillChain();
      dmtpCapture_->encodePrefillCapture(step.graph, model_.backend_,
                                         prefill_.streams, hyperShape(),
                                         step.rows, chunks);
      encodeDmtpPrefillFeed(step);
    }
  }

  void endPrefill(TargetModel::PrefillStep &step,
                  metal::MetalBuffer headInput) const override {
    addPrefillMix(step, weights_.finalHyper, std::move(headInput));
  }
  void endVerify(TargetModel::VerifyStep &step,
                 metal::MetalBuffer headInput) const override {
    // DMTP capture (flag-gated, additive): the lanes' verify rows copied
    // verbatim fp32→bf16 in lane-major order — capture row lane*stride+j is
    // the pre-mix residual at position committed_tokens+j and pairs with the
    // token at position committed_tokens+1+j, valid iff j < retained. Tree
    // batches are outside DMTP v1 semantics and capture nothing.
    if (dmtpCapture_ && !step.tree) {
      std::vector<uint64_t> firstPositions(step.lanes);
      for (uint32_t lane = 0; lane < step.lanes; ++lane)
        firstPositions[lane] = step.chunks[lane].committed_tokens;
      dmtpCapture_->encodeVerifyCapture(step.graph, verify_.streams,
                                        hyperShape(), step.rows, step.lanes,
                                        step.rowCapacity, firstPositions);
    }
    addVerifyMix(step, weights_.finalHyper, nullptr, std::move(headInput));
  }

  // The GPU's hash of the lanes' verify rows into PLE table ids
  // (ngram_embedding_hash): each row's token and the pleNgram - 1 tokens
  // before its lane's first row, which plePriorTokens carries (upstream
  // Qwen4Steps::prepareVerifyLane writes them on the CPU). The gather reads
  // pleIndices when the layer loop reaches pleLayer.
  void onVerifyInput(metal::CommandGraph &graph,
                     metal::MetalBuffer verifyInput,
                     metal::MetalBuffer plePriorTokens, uint32_t lanes,
                     uint32_t verifyStride,
                     std::span<const uint32_t> pleRowIds = {}) const override {
    const TargetLayout &layout = weights_.layout;
    const uint32_t heads = layout.pleHeads();
    if (weights_.streamedTable) {
      // The host computed the rows' ids (qwen4ExpVerifyPleIds, the CPU
      // twin of the hash below); stage them before the gather's command.
      const uint64_t ids = uint64_t{lanes} * verifyStride * heads;
      if (pleRowIds.size() != ids)
        throw std::invalid_argument("invalid qwen4exp streamed PLE row ids");
      stagePleRows(verifyPle_, pleRowIds, SparseRowUse::Decode);
      verifyPleStaged_ = true;
      return;
    }
    const Qwen4PleHash &hash = weights_.pleHash;
    if (heads > NGRAM_EMBEDDING_MAXIMUM_HEADS ||
        hash.headVocabularies.size() != heads ||
        hash.headOffsets.size() != heads)
      throw std::logic_error("PLE hash geometry mismatch");
    if (!plePriorTokens || !lanes ||
        lanes > ExecutionLimits::maximumBatchWidth || !verifyStride ||
        verifyStride > ExecutionLimits::targetVerifyRows)
      throw std::invalid_argument("invalid qwen4exp PLE verify input");
    NgramHashParams params{};
    params.rows = lanes * verifyStride;
    params.ngram = layout.pleNgram;
    params.heads_per_ngram = layout.pleHeadsPerNgram;
    params.eos = weights_.pleEosToken;
    params.row_stride = verifyStride;
    std::copy(hash.multipliers.begin(), hash.multipliers.end(),
              params.multipliers);
    std::copy(hash.headVocabularies.begin(), hash.headVocabularies.end(),
              params.vocabularies);
    std::copy(hash.headOffsets.begin(), hash.headOffsets.end(),
              params.offsets);
    ops::NgramEmbedding::addHash(graph, std::move(verifyInput),
                                 std::move(plePriorTokens),
                                 verifyPle_.pleIndices, params, heads);
  }

  // Tree verify input: publish the tree-aware PLE ids. The GPU hash handles
  // resident and streamed tables alike. A streamed table then stages the
  // hashed rows in a host step of the same command, so the gather's ordering
  // is explicit without draining the selector/input prefix during encoding.
  void onVerifyTreeInput(metal::CommandGraph &graph,
                         metal::MetalBuffer verifyInput,
                         metal::MetalBuffer treeTokens,
                         metal::MetalBuffer treeNodes,
                         metal::MetalBuffer treeCounts,
                         metal::MetalBuffer treeMasks,
                         metal::MetalBuffer plePriorTokens,
                         uint32_t lanes) const override {
    (void)treeTokens;
    (void)treeCounts;
    constexpr uint32_t nodesStride = RICHENGINE_TREE_VERIFY_NODES;
    const TargetLayout &layout = weights_.layout;
    const uint32_t heads = layout.pleHeads();
    const uint32_t rows = lanes * nodesStride;
    const Qwen4PleHash &hash = weights_.pleHash;
    NgramHashParams params{};
    params.rows = rows;
    params.ngram = layout.pleNgram;
    params.heads_per_ngram = layout.pleHeadsPerNgram;
    params.eos = weights_.pleEosToken;
    params.row_stride = nodesStride;
    std::copy(hash.multipliers.begin(), hash.multipliers.end(), params.multipliers);
    std::copy(hash.headVocabularies.begin(), hash.headVocabularies.end(), params.vocabularies);
    std::copy(hash.headOffsets.begin(), hash.headOffsets.end(), params.offsets);
    ops::NgramEmbedding::addHashTree(
        graph, std::move(verifyInput), std::move(plePriorTokens),
        verifyPle_.pleIndices, std::move(treeNodes), std::move(treeMasks),
        params, heads);
    if (!weights_.streamedTable) return;

    // The host step runs only after ngram_embedding_hash_tree completes. Its
    // copies of the scratch views own the shared allocations until the step
    // runs, while the command's release event publishes both the staged rows
    // and slots before the gather encodes any use of them.
    const Qwen4PleScratch scratch = verifyPle_;
    const std::shared_ptr<SparseRowStore> store = weights_.streamedTable;
    const size_t count = static_cast<size_t>(rows) * heads;
    graph.host(
        [store, scratch, count] {
          const auto *ids = static_cast<const uint32_t *>(
              scratch.pleIndices.contents());
          auto *staging = static_cast<uint8_t *>(scratch.pleStaging.contents());
          auto *slots = static_cast<uint32_t *>(scratch.pleSlots.contents());
          if (!ids || !staging || !slots)
            throw std::logic_error(
                "qwen4exp streamed tree PLE staging is not CPU-visible");
          if (scratch.pleIndices.sizeBytes() < count * sizeof(uint32_t) ||
              scratch.pleSlots.sizeBytes() < count * sizeof(uint32_t))
            throw std::logic_error(
                "qwen4exp streamed tree PLE indices are smaller than the step");
          const SparseRowStageResult staged =
              store->stage({ids, count},
                           {staging, scratch.pleStaging.sizeBytes()},
                           {slots, count}, SparseRowUse::Decode, false);
          static const bool debug =
              static_cast<bool>(std::getenv("RICHENGINE_TREE_DEBUG"));
          if (debug)
            std::fprintf(stderr,
                         "tree-ple-stage ids=%zu unique=%u hit=%u read=%u "
                         "time=%.3fms\n",
                         count, staged.uniqueRows, staged.hitRows,
                         staged.readRows, staged.nanoseconds / 1.0e6);
        },
        {}, metal::HostStepGpu::Awake);
    verifyPleStaged_ = true;
  }

  // Each lane's PLE history after its retained rows, from the convolution
  // inputs its verify's PLE block wrote (upstream
  // Qwen4ExpTarget::addStateCommit).
  void commitState(metal::CommandGraph &graph,
                   const TargetModelCommitBuffers &buffers, uint32_t lanes,
                   uint32_t verifyStride) const override {
    const ops::NgramShape shape = ngramShape();
    const uint64_t laneBytes =
        uint64_t{verifyStride} * shape.width() * sizeof(uint16_t);
    const uint64_t history = weights_.layout.pleHistoryBytes();
    for (uint32_t lane = 0; lane < lanes; ++lane)
      ops::NgramEmbedding::addCommit(
          graph,
          model_.backend_.view(verifyPle_.pleConvolution, lane * laneBytes,
                               laneBytes),
          model_.backend_.view(buffers.currentStates[lane], auxiliaryOffset_,
                               history),
          model_.backend_.view(buffers.nextStates[lane], auxiliaryOffset_,
                               history),
          model_.backend_.view(buffers.retainedCounts,
                               lane * sizeof(uint32_t), sizeof(uint32_t)),
          shape);
    // The QSA pending keys: each lane's last block's raw keys move to the
    // next cell's pending slots (upstream addStateCommit's
    // block_indexer_commit), from every attention layer's keys of the step
    // this command encoded.
    const uint32_t qsaLayers = weights_.layout.attentionLayerCount();
    if (qsaLayers) {
      const uint64_t auxiliary =
          weights_.layout.gdnStateLayout().auxiliaryBytes;
      std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth>
          pendingIn{}, pendingOut{};
      for (uint32_t lane = 0; lane < lanes; ++lane) {
        pendingIn[lane] = qsaPending(
            model_.backend_.view(buffers.currentStates[lane],
                                 auxiliaryOffset_, auxiliary),
            0, qsaLayers);
        pendingOut[lane] = qsaPending(
            model_.backend_.view(buffers.nextStates[lane],
                                 auxiliaryOffset_, auxiliary),
            0, qsaLayers);
      }
      ops::BlockIndexer::addCommit(
          graph, verify_.qsaKeys, qsaLayers,
          uint64_t{ExecutionLimits::maximumBatchWidth} *
              ExecutionLimits::targetVerifyRows,
          verifyStride,
          std::span(verifyFirstPositions_).first(lanes),
          buffers.retainedCounts, std::span(pendingIn).first(lanes),
          std::span(pendingOut).first(lanes));
    }
  }

  // Tree auxiliary commit: PLE history follows the accepted depth-ordered
  // path; QSA pending keys and completed block keys follow the same rows.
  void commitStateTree(metal::CommandGraph &graph,
                       const TargetModelCommitBuffers &buffers,
                       metal::MetalBuffer retainedPath,
                       uint32_t lanes) const override {
    const ops::NgramShape shape = ngramShape();
    constexpr uint32_t stride = RICHENGINE_TREE_VERIFY_NODES;
    const uint64_t laneBytes = uint64_t{stride} * shape.width() * sizeof(uint16_t);
    const uint64_t history = weights_.layout.pleHistoryBytes();
    for (uint32_t lane = 0; lane < lanes; ++lane)
      ops::NgramEmbedding::addCommitTree(
          graph,
          model_.backend_.view(verifyPle_.pleConvolution, lane * laneBytes, laneBytes),
          model_.backend_.view(buffers.currentStates[lane], auxiliaryOffset_, history),
          model_.backend_.view(buffers.nextStates[lane], auxiliaryOffset_, history),
          model_.backend_.view(retainedPath,
                               lane * RICHENGINE_TARGET_VERIFY_ROWS * sizeof(uint32_t),
                               RICHENGINE_TARGET_VERIFY_ROWS * sizeof(uint32_t)),
          model_.backend_.view(buffers.retainedCounts, lane * sizeof(uint32_t),
                               sizeof(uint32_t)),
          shape);
    const uint32_t qsaLayers = weights_.layout.attentionLayerCount();
    if (!qsaLayers) return;
    const uint64_t auxiliary = weights_.layout.gdnStateLayout().auxiliaryBytes;
    std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth>
        pendingIn{}, pendingOut{}, indexTables{};
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      pendingIn[lane] = qsaPending(
          model_.backend_.view(buffers.currentStates[lane], auxiliaryOffset_, auxiliary), 0, qsaLayers);
      pendingOut[lane] = qsaPending(
          model_.backend_.view(buffers.nextStates[lane], auxiliaryOffset_, auxiliary), 0, qsaLayers);
      indexTables[lane] = buffers.indexTables[lane];
    }
    ops::BlockIndexer::addTreeCommit(
        graph, verify_.qsaKeys, verify_.qsaBlockKeys, qsaLayers,
        uint64_t{ExecutionLimits::maximumBatchWidth} * ExecutionLimits::targetVerifyRows,
        stride, std::span(verifyFirstPositions_).first(lanes), retainedPath,
        buffers.retainedCounts, std::span(pendingIn).first(lanes),
        std::span(pendingOut).first(lanes), std::span(indexTables).first(lanes),
        buffers.indexLayerBytes ? buffers.indexLayerBytes : verifyIndexLayerBytes_);
  }

  // One layer of a prefill chunk, in upstream order: the PLE block on
  // pleLayer, the mixer mix, the mixer (a GDN or a QSA attention), the
  // combine, the FFN mix, the MoE block's routing and routed work, the
  // combine and the stream-mean capture the draft reads.
  metal::MetalBuffer addPrefillLayer(TargetModel::PrefillStep &step,
                                     uint32_t index,
                                     metal::MetalBuffer /*input*/,
                                     metal::MetalBuffer output) const override {
    const Qwen4ExpLayerExtras &extra = weights_.extras[index];
    const TargetLayerWeights &layer = weights_.layers[index];
    if (extra.ple && !pleSkipped())
      addPrefillPle(step, *extra.ple, prefill_.streams);
    addPrefillMix(step, extra.mixerHyper);
    addPrefillBlockInputCapture(step, index);
    if (std::holds_alternative<GdnMixerWeights>(layer.mixer))
      addGdnMixer(step, std::get<GdnMixerWeights>(layer.mixer));
    else
      addPrefillQsa(step, *extra.indexer,
                    std::get<AttentionMixerWeights>(layer.mixer));
    ops::HyperConnection::addCombine(step.graph, prefill_.streams,
                                     prefill_.branch, prefill_.weights,
                                     hyperShape(), step.rows);
    addPrefillMix(step, extra.ffnHyper);
    addMoeBlock(step, layer, index);
    ops::HyperConnection::addCombine(step.graph, prefill_.streams,
                                     prefill_.branch, prefill_.weights,
                                     hyperShape(), step.rows);
    addPrefillCapture(step, index);
    return output;
  }

  // The same layer in a verify step: upstream folds the mixes' low-rank
  // projections into the decode tables, routes the verify rows alone and
  // commits the PLE history and QSA pending keys with the rest of the
  // state (Qwen4ExpTarget::addVerify/addStateCommit).
  void addVerifyLayer(TargetModel::VerifyStep &step, uint32_t index,
                      metal::MetalBuffer /*input*/,
                      metal::MetalBuffer /*output*/) const override {
    const Qwen4ExpLayerExtras &extra = weights_.extras[index];
    const TargetLayerWeights &layer = weights_.layers[index];
    if (extra.ple && !pleSkipped())
      addVerifyPle(step, *extra.ple, verify_.streams, step.rowCapacity);
    const ops::Projection *inputProjection = nullptr;
    std::visit([&](const auto &mixer) {
      // nemotron's MoE blocks keep an empty mixer record.
      if constexpr (!std::is_same_v<std::decay_t<decltype(mixer)>,
                                    EmptyMixerWeights>)
        inputProjection = &mixer.inputProjection;
    }, layer.mixer);
    const ops::PreparedInput mixInput =
        addVerifyMix(step, extra.mixerHyper, inputProjection);
    addVerifyBlockInputCapture(step, index);
    if (std::holds_alternative<GdnMixerWeights>(layer.mixer))
      addGdnMixer(step, std::get<GdnMixerWeights>(layer.mixer), mixInput);
    else
      addVerifyQsa(step, *extra.indexer,
                   std::get<AttentionMixerWeights>(layer.mixer), mixInput);
    ops::HyperConnection::addCombine(step.graph, verify_.streams,
                                     verify_.branch, verify_.weights,
                                     hyperShape(), step.rows);
    addVerifyMix(step, extra.ffnHyper, nullptr);
    addMoeBlock(step, layer, index);
    ops::HyperConnection::addCombine(step.graph, verify_.streams,
                                     verify_.branch, verify_.weights,
                                     hyperShape(), step.rows);
    addVerifyCapture(step, index);
  }

private:
  // The compact-native weight view is only for streamed expert passes. The
  // routing, gather, combine and every resident path keep the layer's
  // original padded view.
  const ops::MoeWeights &streamedPassWeights(const ops::MoeWeights &resident,
                                             uint32_t index) const {
    const Qwen4ExpExpertStreaming &stream = weights_.expertStreaming;
    if (stream.compactNative && index < stream.compactWeights.size())
      return stream.compactWeights[index];
    return resident;
  }

  // Stages a step's PLE row ids through the streamed table into the
  // scratch's staging rows and slots; blocks until every row is in place,
  // so the command that gathers them needs no read protocol.
  void stagePleRows(const Qwen4PleScratch &scratch,
                    std::span<const uint32_t> ids, SparseRowUse use,
                    bool adoptPrefetch = false) const {
    auto *staging = static_cast<uint8_t *>(scratch.pleStaging.contents());
    auto *slots = static_cast<uint32_t *>(scratch.pleSlots.contents());
    if (!staging || !slots)
      throw std::logic_error("qwen4exp streamed PLE staging is not CPU-visible");
    weights_.streamedTable->stage(
        ids, {staging, scratch.pleStaging.sizeBytes()}, {slots, ids.size()},
        use, adoptPrefetch);
  }

  // The table and indices a step's PLE gather binds: the resident image,
  // or — streamed — the rows stage() copied into pleStaging, indexed by
  // the staged slots.
  [[nodiscard]] ops::EmbeddingWeights pleGatherWeights(
      const Qwen4PleScratch &scratch) const {
    if (!weights_.streamedTable) return weights_.pleTable;
    return {static_cast<uint32_t>(scratch.pleSlots.sizeBytes() /
                                  sizeof(uint32_t)),
            weights_.layout.pleHeadDimension,
            ops::NativeRows(scratch.pleStaging, weights_.pleFormat)};
  }
  [[nodiscard]] metal::MetalBuffer pleGatherIndices(
      const Qwen4PleScratch &scratch) const {
    return weights_.streamedTable ? scratch.pleSlots : scratch.pleIndices;
  }

  // The shape of the PLE gate and convolution: hyperConnections streams of
  // hiddenSize, pleConvolutionTaps taps pleNgram rows apart.
  [[nodiscard]] ops::NgramShape ngramShape() const {
    const TargetLayout &layout = weights_.layout;
    return {layout.hiddenSize, layout.hyperConnections,
            layout.pleConvolutionTaps, layout.pleNgram};
  }

  // The PLE block before layer pleLayer's mixer mix: gather each row's
  // n-gram table rows (ops::Embedding over the ids beginPrefill copied),
  // project key and value, gate the value per stream (ngram_embedding_gate)
  // and add it through the dilated convolution over each sequence's stream
  // history (ngram_embedding_conv, the cell's auxiliaryIn/auxiliaryOut
  // region). `streams` is the fp32 hyper-connected residual scratch; the
  // layer call sites bind it once the hyper-connection mix lands. Upstream
  // also captures the history mid-chunk for a state capture inside the
  // command (ngram_embedding_history); richengine's captures carry no
  // auxiliary state yet.
  void addPrefillPle(TargetModel::PrefillStep &step,
                     const Qwen4PleWeights &ple,
                     const metal::MetalBuffer &streams) const {
    const Qwen4PleScratch &h = prefillPle_;
    const ops::NgramShape ps = ngramShape();
    const ops::Linear &linear = model_.operators_.linear();
    const TargetModelPrefillBuffers &b = step.buffers;
    const uint32_t rows = step.rows;
    ops::Embedding::add(step.graph, pleGatherIndices(h), pleGatherWeights(h),
                        h.pleRows, rows * weights_.layout.pleHeads());
    linear.addPrefill(step.graph, h.pleRows, ple.key, h.pleGate,
                      b.projectionSums, rows, b.linearScratch);
    linear.addPrefill(step.graph, h.pleRows, ple.value, h.pleValue,
                      b.projectionSums, rows, b.linearScratch);
    ops::NgramEmbedding::addGate(step.graph, h.pleGate, h.pleValue, streams,
                                 ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated,
                                 h.pleConvolution, ps, rows);
    const uint32_t width = ps.width();
    for (const TargetModelPrefillSequence &sequence : step.sequences) {
      if (!sequence.auxiliaryIn)
        throw std::logic_error(
            "qwen4exp prefill sequence lacks its PLE history state");
      ops::NgramEmbedding::addConvolution(
          step.graph,
          rowsOf<uint16_t>(model_.backend_, h.pleConvolution,
                           sequence.rowBegin, sequence.rows, width),
          sequence.auxiliaryIn, sequence.auxiliaryOut, ple.convolution,
          rowsOf<float>(model_.backend_, h.pleGated, sequence.rowBegin,
                        sequence.rows, width),
          rowsOf<float>(model_.backend_, streams, sequence.rowBegin,
                        sequence.rows, width),
          ps, sequence.rows);
    }
  }

  // The same block in a verify step: the ids are the GPU hash's
  // (onVerifyInput), each lane's rows follow its cell's PLE history and
  // commitState writes the history after its retained rows.
  void addVerifyPle(TargetModel::VerifyStep &step,
                    const Qwen4PleWeights &ple,
                    const metal::MetalBuffer &streams,
                    uint32_t verifyStride) const {
    const Qwen4PleScratch &h = verifyPle_;
    const ops::NgramShape ps = ngramShape();
    const ops::Linear &linear = model_.operators_.linear();
    const TargetModelVerifyBuffers &b = step.buffers;
    const uint32_t rows = step.rows;
    if (weights_.streamedTable) {
      // onVerifyInput staged this step's rows (a tree batch never calls
      // the hook, so its gather would read stale rows); the flag is
      // consumed so the next step must stage again.
      if (!verifyPleStaged_)
        throw std::logic_error(
            "qwen4exp streamed PLE rows were not staged for this verify");
      verifyPleStaged_ = false;
    }
    ops::Embedding::add(step.graph, pleGatherIndices(h), pleGatherWeights(h),
                        h.pleRows, rows * weights_.layout.pleHeads());
    const ops::LinearPlan keyPlan =
        linear.decodePlan(ple.key, step.planLanes, ops::LinearEpilogue::None,
                          nullptr, step.rowCapacity);
    linear.add(step.graph,
               {.input = h.pleRows, .output = h.pleGate,
                .scratch = b.linearScratch},
               ple.key, keyPlan);
    const ops::LinearPlan valuePlan =
        linear.decodePlan(ple.value, step.planLanes, ops::LinearEpilogue::None,
                          nullptr, step.rowCapacity);
    linear.add(step.graph,
               {.input = h.pleRows, .output = h.pleValue,
                .scratch = b.linearScratch},
               ple.value, valuePlan);
    ops::NgramEmbedding::addGate(step.graph, h.pleGate, h.pleValue, streams,
                                 ple.keyNorm, ple.queryNorm,
                                 ple.convolutionNorm, h.pleGated,
                                 h.pleConvolution, ps, rows);
    const uint32_t width = ps.width();
    const uint64_t history = weights_.layout.pleHistoryBytes();
    for (uint32_t lane = 0; lane < step.lanes; ++lane) {
      const metal::MetalBuffer input = rowsOf<uint16_t>(
          model_.backend_, h.pleConvolution, lane * verifyStride, verifyStride,
          width);
      const metal::MetalBuffer historyIn = model_.backend_.view(
          b.currentGdnStates[lane], auxiliaryOffset_, history);
      const metal::MetalBuffer gated = rowsOf<float>(
          model_.backend_, h.pleGated, lane * verifyStride, verifyStride,
          width);
      const metal::MetalBuffer streamRows = rowsOf<float>(
          model_.backend_, streams, lane * verifyStride, verifyStride, width);
      if (step.tree) {
        const uint64_t nodeBytes =
            uint64_t{lane} * verifyStride * sizeof(uint32_t);
        ops::NgramEmbedding::addConvolutionTree(
            step.graph, input, historyIn, ple.convolution, gated, streamRows,
            model_.backend_.view(b.treeNodes, nodeBytes,
                                 verifyStride * sizeof(uint32_t)),
            model_.backend_.view(b.treeMasks, nodeBytes,
                                 verifyStride * sizeof(uint32_t)),
            ps, verifyStride);
      } else {
        ops::NgramEmbedding::addConvolution(step.graph, input, historyIn, {},
                                            ple.convolution, gated, streamRows,
                                            ps, verifyStride);
      }
    }
  }

  [[nodiscard]] ops::HyperShape hyperShape() const {
    const TargetLayout &layout = weights_.layout;
    return {layout.hiddenSize, layout.hyperConnections, layout.hyperRank};
  }

  // The streams' mix of a hyper block (upstream addPrefillMix): the norm
  // (which also emits the injection weights the combine reads), the
  // low-rank gate's down/silu/up and the gated stream mean into the
  // block's input, `output` — the shared normalized buffer.
  void addPrefillMix(TargetModel::PrefillStep &step,
                     const Qwen4HyperWeights &hyper,
                     metal::MetalBuffer output = {}) const {
    const TargetModelPrefillBuffers &b = step.buffers;
    const ops::Linear &linear = model_.operators_.linear();
    const ops::HyperShape hs = hyperShape();
    const metal::MetalBuffer mixed = output ? std::move(output) : b.normalized;
    ops::HyperConnection::addNorm(step.graph, prefill_.streams, hyper.norm,
                                  hyper.inject, prefill_.normalized,
                                  prefill_.weights, hs, step.rows);
    linear.addPrefill(step.graph, prefill_.normalized, hyper.down,
                      prefill_.low, b.projectionSums, step.rows,
                      b.linearScratch);
    ops::HyperConnection::addLow(step.graph, prefill_.low, hs, step.rows);
    linear.addPrefill(step.graph, prefill_.low, hyper.up, prefill_.gate,
                      b.projectionSums, step.rows, b.linearScratch);
    ops::HyperConnection::addMix(step.graph, prefill_.normalized,
                                 prefill_.gate, mixed, hs, step.rows);
  }

  // The same in a verify step (upstream addVerifyMix): the returned
  // PreparedInput is the consumer projection's input table when it takes
  // one — `next`, the mix's block's input projection.
  ops::PreparedInput addVerifyMix(TargetModel::VerifyStep &step,
                                  const Qwen4HyperWeights &hyper,
                                  const ops::Projection *next,
                                  metal::MetalBuffer output = {}) const {
    const TargetModelVerifyBuffers &b = step.buffers;
    const ops::Linear &linear = model_.operators_.linear();
    const ops::LinearScratch scratch = b.linearScratch;
    const ops::HyperShape hs = hyperShape();
    const metal::MetalBuffer mixed = output ? std::move(output) : b.normalized;
    ops::HyperConnection::addNorm(step.graph, verify_.streams, hyper.norm,
                                  hyper.inject, verify_.normalized,
                                  verify_.weights, hs, step.rows);
    const ops::LinearPlan downPlan =
        linear.decodePlan(hyper.down, step.planLanes,
                          ops::LinearEpilogue::None, nullptr, step.rowCapacity);
    linear.add(step.graph,
               {.input = verify_.normalized, .output = verify_.low,
                .scratch = scratch},
               hyper.down, downPlan);
    const ops::LinearPlan upPlan =
        linear.decodePlan(hyper.up, step.planLanes,
                          ops::LinearEpilogue::None, nullptr, step.rowCapacity);
    const ops::PreparedInput low = ops::HyperConnection::addLow(
        step.graph, verify_.low, hs, step.rows, scratch, upPlan.input());
    linear.add(step.graph,
               {.input = verify_.low, .output = verify_.gate,
                .scratch = scratch, .prepared = low},
               hyper.up, upPlan);
    return ops::HyperConnection::addMix(
        step.graph, verify_.normalized, verify_.gate, mixed, hs,
        step.rows, scratch,
        next ? linear.decodePlan(*next, step.planLanes,
                                 ops::LinearEpilogue::None, nullptr,
                                 step.rowCapacity)
                  .input()
             : ops::LinearInput::Plain);
  }

  // A state cell's auxiliary region, of which the PLE history takes the
  // first pleHistoryBytes and each attention layer's pending keys
  // perLayer bytes after it (upstream Qwen4Steps::qsaPending).
  [[nodiscard]] metal::MetalBuffer
  qsaPending(const metal::MetalBuffer &auxiliary, uint32_t layer,
             uint32_t layers = 1) const {
    const uint64_t perLayer =
        uint64_t{BLOCK_INDEXER_PENDING} * BLOCK_INDEXER_DIMENSION *
        sizeof(uint16_t);
    return model_.backend_.view(
        auxiliary, weights_.layout.pleHistoryBytes() + uint64_t{layer} * perLayer,
        perLayer * layers);
  }

  // The indexer's fp32 projections of the mix's rows (upstream
  // addIndexerProjections): one float segment each.
  void addIndexerProjections(metal::CommandGraph &graph,
                             const Qwen4IndexerWeights &indexer,
                             metal::MetalBuffer input, metal::MetalBuffer query,
                             metal::MetalBuffer key, uint32_t rows) const {
    const ops::Linear &linear = model_.operators_.linear();
    const auto segmentOf = [&](const ops::Projection &weights) -> const ops::QuantizedSegment & {
      const auto &segments = weights.blocks().segments;
      if (segments.size() != 1 || !segments.front().isFloat())
        throw std::invalid_argument(
            "the QSA indexer projections are single float segments");
      return segments.front();
    };
    const ops::QuantizedSegment &queryWeights = segmentOf(indexer.query);
    const ops::QuantizedSegment &keyWeights = segmentOf(indexer.key);
    // Upstream batches these independent same-input projections. The paired
    // rows<=8 kernel preserves each projection's unpaired width-8/width-16 MMA,
    // tile geometry and reduction order exactly; wider batches keep the
    // ordinary dispatches.
    const bool paired = !qsaIndexerPairDisabled() &&
                        ops::addGgufFloatPairM8(graph, input, queryWeights, query,
                                                indexer.query.outputSize, 0, keyWeights, key,
                                                indexer.key.outputSize, 0, rows,
                                                ops::FloatOutput::Float32);
    if (!paired) {
      ops::addGgufFloat(graph, input, queryWeights, std::move(query), rows,
                        indexer.query.outputSize, 0, ops::FloatOutput::Float32,
                        linear.ggufFloatTile(rows, indexer.query.outputSize));
      ops::addGgufFloat(graph, input, keyWeights, std::move(key), rows,
                        indexer.key.outputSize, 0, ops::FloatOutput::Float32,
                        linear.ggufFloatTile(rows, indexer.key.outputSize));
    }
  }

  // A full-attention layer's QSA in a prefill chunk (upstream
  // addPrefillQsa plus the attention body of its addPrefillMixer): each
  // sequence is a dispatch of one lane — project, pool, pending and, past
  // indexerTopBlocks complete blocks, select and list its blocks — then
  // the gated QKV attention writes the branch rows.
  void addPrefillQsa(TargetModel::PrefillStep &step,
                     const Qwen4IndexerWeights &indexer,
                     const AttentionMixerWeights &mixer) const {
    const TargetModelPrefillBuffers &b = step.buffers;
    const Qwen4StepScratch &h = prefill_;
    const auto &ext =
        std::any_cast<const Qwen4PrefillExtension &>(step.extension);
    const ops::Linear &linear = model_.operators_.linear();
    const TargetLayout &layout = weights_.layout;
    const TargetModelGeometry &geometry = model_.geometry_;
    const uint32_t layer = step.attentionLayer++;
    const uint32_t topBlocks = layout.indexerTopBlocks;
    const uint32_t keyWidth = layout.indexerHeadDimension;
    const uint32_t queryWidth = layout.indexerHeads * keyWidth;
    const uint32_t maskWords = qsaMaskWords(layout);
    const uint32_t scoreStride = qsaScoreStride(layout);
    const uint32_t listStride = qsaListStride(layout);
    // The layer's index offset in every index entry's plane: layer *
    // extentPages * a page's index bytes (kv::PageStorage::indexOffset).
    const uint64_t indexPageBytes = uint64_t{kv::kPageTokens} /
                                    BLOCK_INDEXER_BLOCK * keyWidth * 2;
    const uint32_t indexOffset = static_cast<uint32_t>(
        uint64_t{layer} * step.kvLayers[layer].extent_pages *
        indexPageBytes);
    const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t begin,
                         uint32_t count, uint32_t width) {
      return rowsOf<uint16_t>(model_.backend_, buffer, begin, count, width);
    };
    const auto f32 = [&](const metal::MetalBuffer &buffer, uint32_t begin,
                         uint32_t count, uint32_t width) {
      return rowsOf<float>(model_.backend_, buffer, begin, count, width);
    };
    const auto u32s = [&](const metal::MetalBuffer &buffer, uint32_t begin,
                          uint32_t count, uint32_t width) {
      return rowsOf<uint32_t>(model_.backend_, buffer, begin, count, width);
    };
    std::vector<uint32_t> firstPositions;
    for (const TargetModelPrefillSequence &sequence : step.sequences)
      firstPositions.push_back(
          static_cast<uint32_t>(sequence.chunk.committed_tokens));
    const auto qsaRows = [&](size_t at) {
      const TargetModelPrefillSequence &sequence = step.sequences[at];
      return ops::IndexerRows{sequence.rows,
                              std::span(firstPositions).subspan(at, 1),
                              {{&sequence.indexTable, 1}, indexOffset},
                              topBlocks, maskWords, scoreStride};
    };
    addIndexerProjections(step.graph, indexer, b.normalized, h.indexerQuery,
                          h.indexerKey, step.rows);
    // RICHENGINE_QSA_INDEX_SHARE: a layer the interval does not select
    // reuses the last selecting layer's block lists (IndexCache); its own
    // index stays maintained so the next selecting layer's is complete.
    const uint32_t share = tuning().qsaIndexShare;
    const bool shareBlocks =
        share > 1 && layer % share != 0 && sharedQsaBlocksValid_;
    std::vector<ops::AttentionBlocks> blocks =
        shareBlocks ? sharedPrefillBlocks_
                    : std::vector<ops::AttentionBlocks>(step.sequences.size());
    std::vector<ops::BlockListRows> sparseRows;
    std::vector<uint32_t> counts(step.sequences.size());
    uint32_t lists = 0;
    for (size_t at = 0; at < step.sequences.size(); ++at) {
      const TargetModelPrefillSequence &sequence = step.sequences[at];
      const metal::MetalBuffer keys =
          u16(h.qsaKeys, sequence.rowBegin, sequence.rows, keyWidth);
      const metal::MetalBuffer pending = qsaPending(sequence.auxiliaryIn, layer);
      counts[at] =
          qsaBlockCount(sequence.chunk.committed_tokens, sequence.rows);
      // A one-row warmup often completes no full QSA block. addPool already
      // treats count 0 as a no-op, but Metal cannot even represent a
      // zero-length view; bind one harmless record while keeping count 0.
      const metal::MetalBuffer records = model_.backend_.view(
          h.records, uint64_t{ext.recordOffsets[at]} * sizeof(BlockIndexerBlock),
          uint64_t{std::max(counts[at], 1u)} * sizeof(BlockIndexerBlock));
      ops::BlockIndexer::addProject(
          step.graph, f32(h.indexerQuery, sequence.rowBegin, sequence.rows,
                          queryWidth),
          f32(h.indexerKey, sequence.rowBegin, sequence.rows, keyWidth),
          indexer.queryNorm, f32(b.ropeCos, sequence.rowBegin, sequence.rows,
                                 geometry.rotaryPairs),
          f32(b.ropeSin, sequence.rowBegin, sequence.rows,
              geometry.rotaryPairs),
          u16(h.qsaQueries, sequence.rowBegin, sequence.rows, queryWidth),
          keys, qsaRows(at));
      ops::BlockIndexer::addPool(
          step.graph,
          {records, std::span(counts).subspan(at, 1), 0, keys, {&pending, 1}},
          indexer.keyNorm, ropeInverseFrequencies_, 1.0F, qsaRows(at));
      ops::BlockIndexer::addPending(step.graph, keys, pending,
                                    qsaPending(sequence.auxiliaryOut, layer),
                                    firstPositions[at], sequence.rows);
      if (shareBlocks)
        continue;
      if (!ops::BlockIndexer::sparse(firstPositions[at], sequence.rows,
                                     topBlocks)) {
        // Inside the dense window every tile attends every block: the
        // zero-stride lists the verify path uses (stride 0 reads none).
        blocks[at] = {h.qsaLists, h.qsaListCounts, 0, 0};
        continue;
      }
      ops::BlockIndexer::addSelect(
          step.graph,
          u16(h.qsaQueries, sequence.rowBegin, sequence.rows, queryWidth),
          h.qsaScores, kPrefillScoreRows,
          u32s(h.qsaMask, sequence.rowBegin, sequence.rows, maskWords),
          qsaRows(at));
      blocks[at] = {h.qsaLists, h.qsaListCounts, listStride, lists};
      sparseRows.push_back(
          {sequence.rowBegin, sequence.rows, firstPositions[at], lists});
      lists += kv::prefillAttentionTiles(sequence.rows);
    }
    if (!sparseRows.empty())
      ops::PagedAttention::addBlockLists(
          step.graph, h.qsaMask, maskWords, sparseRows,
          {h.qsaLists, h.qsaListCounts, listStride, 0});
    if (share > 1 && !shareBlocks) {
      sharedPrefillBlocks_ = blocks;
      sharedQsaBlocksValid_ = true;
    }
    // The attention itself: QKV projection, store, sparse or full sweep
    // per sequence, the query gate with the out-projection's sums, then
    // the output projection into the branch (the combine adds it).
    linear.addPrefill(step.graph, b.normalized, mixer.inputProjection,
                      b.fullPacked, b.projectionSums, step.rows,
                      b.linearScratch);
    for (size_t at = 0; at < step.sequences.size(); ++at) {
      const TargetModelPrefillSequence &sequence = step.sequences[at];
      const uint64_t headBytes = uint64_t{sequence.attentionStride} *
                                 geometry.attentionHeadDimension *
                                 sizeof(uint16_t);
      const metal::MetalBuffer queries = model_.backend_.view(
          b.fullQueries, sequence.queryOffset,
          uint64_t{geometry.attentionQueryHeads} * headBytes);
      const metal::MetalBuffer attentionRows = model_.backend_.view(
          b.fullAttention, sequence.queryOffset,
          uint64_t{geometry.attentionQueryHeads} * headBytes);
      const metal::MetalBuffer keys = model_.backend_.view(
          b.chunkKeys, sequence.kvOffset,
          uint64_t{geometry.attentionKvHeads} * headBytes);
      const metal::MetalBuffer values = model_.backend_.view(
          b.chunkValues, sequence.kvOffset,
          uint64_t{geometry.attentionKvHeads} * headBytes);
      ops::PagedAttention::addPrefillProjection(
          step.graph, u16(b.fullPacked, sequence.rowBegin, sequence.rows,
                          geometry.packedFullWidth),
          mixer.queryNorm, mixer.keyNorm,
          f32(b.ropeCos, sequence.rowBegin, sequence.rows,
              geometry.rotaryPairs),
          f32(b.ropeSin, sequence.rowBegin, sequence.rows,
              geometry.rotaryPairs),
          queries, keys, values, sequence.rows, sequence.attentionStride,
          geometry.attentionQueryHeads, geometry.kvLayout);
      ops::PagedAttention::addPrefillStore(
          step.graph, step.kvLayers[layer], keys, values, sequence.pageTable,
          sequence.chunk, geometry.kvLayout);
      ops::PagedAttention::addPrefill(
          step.graph, step.kvLayers[layer], queries, attentionRows,
          b.attentionPartials, b.attentionStatistics, sequence.pageTable,
          sequence.chunk, ext.sparseAttention[at], blocks[at]);
      ops::PagedAttention::addPrefillGateSums(
          step.graph, u16(b.fullPacked, sequence.rowBegin, sequence.rows,
                          geometry.packedFullWidth),
          attentionRows,
          u16(b.attentionHidden, sequence.rowBegin, sequence.rows,
              geometry.attentionWidth),
          prefillSums(model_.backend_, b.projectionSums, sequence.rowBegin,
                      sequence.rows, geometry.attentionWidth),
          sequence.rows, sequence.attentionStride,
          geometry.attentionQueryHeads, geometry.kvLayout);
    }
    linear.addPrefill(step.graph, b.attentionHidden, mixer.outputProjection,
                      h.branch, b.projectionSums, step.rows, b.linearScratch);
  }

  // Every lane's QSA in one dispatch of each kernel (upstream addVerifyQsa
  // plus its verify mixer's attention body). Once a lane's rows attend
  // sparsely every lane's attends through its list.
  void addVerifyQsa(TargetModel::VerifyStep &step,
                    const Qwen4IndexerWeights &indexer,
                    const AttentionMixerWeights &mixer,
                    const ops::PreparedInput &mixInput) const {
    const TargetModelVerifyBuffers &b = step.buffers;
    const Qwen4StepScratch &h = verify_;
    const auto &ext =
        std::any_cast<const Qwen4VerifyExtension &>(step.extension);
    const ops::Linear &linear = model_.operators_.linear();
    const TargetLayout &layout = weights_.layout;
    const TargetModelGeometry &geometry = model_.geometry_;
    const uint32_t layer = step.attentionLayer++;
    const uint32_t topBlocks = layout.indexerTopBlocks;
    const uint32_t keyWidth = layout.indexerHeadDimension;
    const uint32_t queryWidth = layout.indexerHeads * keyWidth;
    const uint32_t maskWords = qsaMaskWords(layout);
    const uint32_t scoreStride = qsaScoreStride(layout);
    const uint32_t listStride = qsaListStride(layout);
    const uint64_t indexPageBytes = uint64_t{kv::kPageTokens} /
                                    BLOCK_INDEXER_BLOCK * keyWidth * 2;
    const uint32_t indexOffset = static_cast<uint32_t>(
        uint64_t{layer} * step.kvLayers[layer].extent_pages *
        indexPageBytes);
    const uint32_t stride = step.rowCapacity;
    const uint64_t layerRows = uint64_t{ExecutionLimits::maximumBatchWidth} *
                               ExecutionLimits::targetVerifyRows;
    verifyIndexLayerBytes_ = static_cast<uint32_t>(
        uint64_t{step.kvLayers[0].extent_pages} * indexPageBytes);
    addIndexerProjections(step.graph, indexer, b.normalized, h.indexerQuery,
                          h.indexerKey, step.rows);
    std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
    bool sparse = false;
    for (uint32_t lane = 0; lane < step.lanes; ++lane) {
      firstPositions[lane] = step.chunks[lane].committed_tokens;
      sparse = sparse || ops::BlockIndexer::sparse(firstPositions[lane],
                                                 stride, topBlocks);
    }
    const ops::IndexerRows qsa{stride,
                               std::span(firstPositions).first(step.lanes),
                               {std::span(b.indexTables).first(step.lanes),
                                indexOffset},
                               topBlocks, maskWords, scoreStride};
    const metal::MetalBuffer keys = rowsOf<uint16_t>(
        model_.backend_, h.qsaKeys, layer * layerRows, step.rows, keyWidth);
    const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(
        model_.backend_, h.qsaBlockKeys, layer * layerRows, step.rows,
        keyWidth);
    std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> pending;
    for (uint32_t lane = 0; lane < step.lanes; ++lane)
      pending[lane] = qsaPending(
          model_.backend_.view(b.currentGdnStates[lane], auxiliaryOffset_,
                               weights_.layout.gdnStateLayout().auxiliaryBytes),
          layer);
    ops::BlockIndexer::addProject(
        step.graph,
        rowsOf<float>(model_.backend_, h.indexerQuery, 0, step.rows,
                      queryWidth),
        rowsOf<float>(model_.backend_, h.indexerKey, 0, step.rows, keyWidth),
        indexer.queryNorm,
        rowsOf<float>(model_.backend_, b.ropeCos, 0, step.rows,
                      geometry.rotaryPairs),
        rowsOf<float>(model_.backend_, b.ropeSin, 0, step.rows,
                      geometry.rotaryPairs),
        rowsOf<uint16_t>(model_.backend_, h.qsaQueries, 0, step.rows,
                         queryWidth),
        keys, qsa);
    if (step.tree) {
      ops::BlockIndexer::addTreePool(
          step.graph,
          {h.records, std::span(verifyBlockCounts_).first(step.lanes),
           kQsaLaneRecords, keys, std::span(pending).first(step.lanes)},
          b.treeNodes, b.treeMasks, blockKeys, indexer.keyNorm,
          ropeInverseFrequencies_, 1.0F, qsa);
    } else {
      ops::BlockIndexer::addPool(
          step.graph,
          {h.records, std::span(verifyBlockCounts_).first(step.lanes),
           kQsaLaneRecords, keys, std::span(pending).first(step.lanes)},
          indexer.keyNorm, ropeInverseFrequencies_, 1.0F, qsa);
    }
    ops::AttentionBlocks blocks{h.qsaLists, h.qsaListCounts, 0, 0};
    if (step.tree) {
      blocks.rowMasks = h.qsaRowMasks;
      if (!sparse)
        ops::RowCopy::add(step.graph, b.treeMasks, {0, 2, 0}, h.qsaRowMasks,
                          {0, 2, 0}, step.rows, 2);
    }
    // RICHENGINE_QSA_INDEX_SHARE: as in prefill, a layer the interval does
    // not select reuses the last selecting layer's lists.
    const uint32_t share = tuning().qsaIndexShare;
    const bool shareBlocks =
        share > 1 && layer % share != 0 && sharedQsaBlocksValid_;
    if (shareBlocks) {
      blocks = sharedVerifyBlocks_;
    } else if (sparse) {
      blocks.stride = listStride;
      if (step.tree) {
        ops::BlockIndexer::addTreeSelect(
            step.graph,
            rowsOf<uint16_t>(model_.backend_, h.qsaQueries, 0, step.rows,
                             queryWidth),
            blockKeys, b.treeNodes, b.treeMasks, h.qsaScores,
            rowsOf<uint32_t>(model_.backend_, h.qsaMask, 0, step.rows,
                             maskWords),
            h.qsaRowMasks, qsa);
      } else if (tuning().qsaFusedTopk || tuning().qsaLocks) {
        ops::BlockIndexer::addTopk(
            step.graph,
            rowsOf<uint16_t>(model_.backend_, h.qsaQueries, 0, step.rows,
                             queryWidth),
            h.qsaScores,
            rowsOf<uint32_t>(model_.backend_, h.qsaMask, 0, step.rows,
                             maskWords),
            qsa, tuning().qsaLocks);
      } else {
        ops::BlockIndexer::addSelect(
            step.graph,
            rowsOf<uint16_t>(model_.backend_, h.qsaQueries, 0, step.rows,
                             queryWidth),
            h.qsaScores, step.rows,
            rowsOf<uint32_t>(model_.backend_, h.qsaMask, 0, step.rows,
                             maskWords),
            qsa);
      }
      if (tuning().qsaDecodeWindow)
        ops::BlockIndexer::addWindow(
            step.graph,
            rowsOf<uint32_t>(model_.backend_, h.qsaMask, 0, step.rows,
                             maskWords),
            tuning().qsaDecodeWindow, tuning().qsaDecodeWindowSink, qsa);
      std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth>
          laneLists{};
      for (uint32_t lane = 0; lane < step.lanes; ++lane)
        laneLists[lane] = {lane * stride, stride, firstPositions[lane], lane};
      ops::PagedAttention::addBlockLists(
          step.graph, h.qsaMask, maskWords,
          std::span(laneLists).first(step.lanes), blocks);
    }
    if (share > 1 && !shareBlocks) {
      sharedVerifyBlocks_ = blocks;
      sharedQsaBlocksValid_ = true;
    }
    // The attention body (upstream's verify mixer): the input projection,
    // the lanes' chunk stores, the sparse or dense reduce into the
    // attention rows, the gate, and the out-projection into the branch.
    step.graph.beginBakedSpan();
    const ops::LinearPlan inputPlan =
        linear.decodePlan(mixer.inputProjection, step.planLanes,
                          ops::LinearEpilogue::None, nullptr, step.rowCapacity);
    linear.add(step.graph,
               {.input = b.normalized, .output = b.fullPacked,
                .scratch = b.linearScratch, .prepared = mixInput},
               mixer.inputProjection, inputPlan);
    ops::PagedAttention::addVerifyProjection(
        step.graph, b.fullPacked, mixer.queryNorm, mixer.keyNorm, b.ropeCos,
        b.ropeSin, b.fullQueries, b.chunkKeys[layer], b.chunkValues[layer],
        geometry.attentionQueryHeads, geometry.kvLayout, step.lanes,
        step.rowCapacity);
    const ops::LinearPlan outputPlan =
        linear.decodePlan(mixer.outputProjection, step.planLanes,
                          ops::LinearEpilogue::None, nullptr, step.rowCapacity);
    ops::PagedAttention::addVerify(
        step.graph, step.kvLayers[layer],
        {b.chunkKeys[layer], b.chunkValues[layer], b.fullQueries,
         b.attentionPartials, b.attentionStatistics, b.fullAttention,
         b.pageTables, b.treeMasks},
        step.chunks, *ext.sparseAttention, {}, {}, blocks);
    const ops::PreparedInput hidden = ops::PagedAttention::addVerifyGate(
        step.graph, b.fullPacked, b.fullAttention, b.attentionHidden,
        geometry.attentionQueryHeads, geometry.kvLayout, step.lanes,
        b.linearScratch, outputPlan.input(), true, step.rowCapacity);
    linear.add(step.graph,
               {.input = b.attentionHidden, .output = h.branch,
                .scratch = b.linearScratch, .prepared = hidden},
               mixer.outputProjection, outputPlan);
    step.graph.endBakedSpan();
  }

  // The GDN mixer over the mix's rows (upstream addPrefillMixer's
  // QwenGdnWeights branch; the standard hybrid path is
  // TargetModel::addPrefillMixer): the input projection, each sequence's
  // recurrent pass — the gate phase's GDN_SIGMOID_GATE variant (upstream
  // GDN.h flag 2), which this family's packed rows need — and the
  // out-projection into the branch the combine injects into the streams.
  void addGdnMixer(TargetModel::PrefillStep &step,
                   const GdnMixerWeights &mixer) const {
    const TargetModelPrefillBuffers &b = step.buffers;
    const TargetModelGeometry &geometry = model_.geometry_;
    const ops::Linear &linear = model_.operators_.linear();
    const uint32_t layer = step.gdnLayer++;
    linear.addPrefill(step.graph, b.normalized, mixer.inputProjection,
                      b.gdnPacked, b.projectionSums, step.rows,
                      b.linearScratch);
    for (const TargetModelPrefillSequence &sequence : step.sequences) {
      const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<uint16_t>(model_.backend_, buffer, sequence.rowBegin,
                                sequence.rows, width);
      };
      const auto f32 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
        return rowsOf<float>(model_.backend_, buffer, sequence.rowBegin,
                             sequence.rows, width);
      };
      ops::GDN::addPrefill(
          step.graph,
          {u16(b.gdnPacked, geometry.packedGdnWidth),
           mixer.convolutionWeights, sequence.convolutionIn[layer],
           sequence.convolutionOut[layer],
           u16(b.gdnQueries, geometry.gdnKeyWidth()),
           u16(b.gdnKeys, geometry.gdnKeyWidth()),
           u16(b.gdnValues, geometry.attentionWidth), mixer.decay,
           mixer.timeBias, f32(b.gdnDecay, geometry.gdnValueHeads),
           u16(b.gdnBeta, geometry.gdnValueHeads),
           sequence.recurrentIn[layer], sequence.recurrentOut[layer],
           u16(b.recurrent, geometry.attentionWidth), mixer.mixerNorm,
           u16(b.gdnHidden, geometry.attentionWidth), b.gdnChunkScratch},
          geometry.gdnShape(), sequence.rows, mixer.outputHeadOrder,
          prefillSums(model_.backend_, b.projectionSums, sequence.rowBegin,
                      sequence.rows, geometry.attentionWidth),
          GDN_SIGMOID_GATE);
    }
    linear.addPrefill(step.graph, b.gdnHidden, mixer.outputProjection,
                      prefill_.branch, b.projectionSums, step.rows,
                      b.linearScratch);
  }

  // The same mixer in a verify step (upstream addVerifyMixer's
  // QwenGdnWeights branch; TargetModel::addVerifyMixer is the standard
  // path): the input projection reads the mix's prepared table, the fused
  // decode carries the same sigmoid flag, and the out-projection's branch
  // rows take the combine's injection instead of a residual epilogue.
  void addGdnMixer(TargetModel::VerifyStep &step,
                   const GdnMixerWeights &mixer,
                   const ops::PreparedInput &mixInput) const {
    const TargetModelVerifyBuffers &b = step.buffers;
    const TargetModelGeometry &geometry = model_.geometry_;
    const ops::Linear &linear = model_.operators_.linear();
    const uint32_t layer = step.gdnLayer++;
    const ops::GdnStateStrides state{
        geometry.stateLayout.convolutionLayerBytes(),
        geometry.stateLayout.recurrentLayerBytes(),
        geometry.stateLayout.convolutionBytes()};
    step.graph.beginBakedSpan();
    const ops::LinearPlan inputPlan =
        linear.decodePlan(mixer.inputProjection, step.planLanes,
                          ops::LinearEpilogue::None, nullptr,
                          step.rowCapacity);
    linear.add(step.graph,
               {.input = b.normalized, .output = b.gdnPacked[layer],
                .scratch = b.linearScratch, .prepared = mixInput},
               mixer.inputProjection, inputPlan);
    const ops::LinearPlan outputPlan =
        linear.decodePlan(mixer.outputProjection, step.planLanes,
                          ops::LinearEpilogue::None, nullptr,
                          step.rowCapacity);
    const ops::PreparedInput hidden =
        step.tree
            ? ops::GDN::addDecodeTree(
                  step.graph,
                  {b.gdnPacked[layer], mixer.convolutionWeights,
                   b.currentGdnStates, b.nextGdnStates, b.gdnMixed[layer],
                   mixer.decay, mixer.timeBias, b.gdnDecay[layer],
                   b.gdnBeta[layer], mixer.mixerNorm, b.gdnHidden,
                   b.linearScratch, b.gdnTape},
                  b.treeNodes, b.treeCounts, geometry.gdnShape(), step.lanes,
                  layer, state, mixer.outputHeadOrder, outputPlan.input(),
                  GDN_SIGMOID_GATE)
            : ops::GDN::addDecode(
                  step.graph,
                  {b.gdnPacked[layer], mixer.convolutionWeights,
                   b.currentGdnStates, b.nextGdnStates, b.gdnMixed[layer],
                   mixer.decay, mixer.timeBias, b.gdnDecay[layer],
                   b.gdnBeta[layer], mixer.mixerNorm, b.gdnHidden,
                   b.linearScratch, b.gdnTape},
                  geometry.gdnShape(), step.lanes, layer, state,
                  mixer.outputHeadOrder, outputPlan.input(), step.liveRows,
                  step.rowCapacity, step.tapeLanes, GDN_SIGMOID_GATE);
    linear.add(step.graph,
               {.input = b.gdnHidden, .output = verify_.branch,
                .scratch = b.linearScratch, .prepared = hidden},
               mixer.outputProjection, outputPlan);
    step.graph.endBakedSpan();
  }
  // The MoE block: upstream splits the routing (addPrefillLayer's
  // addRouting) from the grouped passes (addPrefillExperts' addRouted)
  // around its streamed expert load; richengine's experts are resident
  // (BlockMoeWeights), so one ops::MoE::add encodes the whole block — the
  // F32 router's 512-slot score rows, the _e512 select and grouping and
  // the routed tiles — adding the zero-residual route sum into the branch
  // the combine then injects. The verify step routes its lanes' verify
  // rows alone (MoeBuffers::verifyRows), as upstream's addVerify does.
  //
  // With RICHENGINE_QWEN4_EXPERT_STREAM a prefill chunk's block instead
  // runs the streamed path (addStreamedMoeBlock): route and group, read
  // the union off the GPU, stage it into the layer's arena and run the
  // slot-aware expert passes. Everything else — verify, decode, affine or
  // MXFP4-packed plans — keeps ops::MoE::add and the resident segments.
  void addMoeBlock(TargetModel::PrefillStep &step,
                   const TargetLayerWeights &layer, uint32_t index) const {
    const TargetModelPrefillBuffers &b = step.buffers;
    const ops::MoeWeights &weights =
        std::get<ops::MoeWeights>(layer.ffn);
    ops::MoeBuffers buffers{b.normalized, prefill_.zeros, prefill_.branch,
                            b.moe, {}, {}, {}};
    if (!step.moe || !moeStreaming(weights, index) ||
        step.moe->phase() != ops::MoePhase::Prefill ||
        moeHasMxfp4(weights.blocks())) {
      ops::MoE::add(step.graph, buffers, weights, *step.moe);
      return;
    }
    // The streamed kernels are the staged tiles: a register plan is
    // re-planned staged at the same 8-row tile — moeGgufPrefillTile's M32
    // choice could outgrow the scratch the arena sized for the original
    // plan, while staged M8's workspace never exceeds a register M8's.
    if (step.moe->configuration().ggufTile == ops::MoeGgufTile::Register) {
      ops::MoeConfig config = step.moe->configuration();
      config.ggufTile = ops::MoeGgufTile::Staged;
      config.expertTile = ops::MoeExpertTile::M8;
      step.moe = ops::MoE::prefillPlan(step.moe->shape(), step.rows, config);
    }
    addStreamedMoeBlock(step, buffers, weights, *step.moe, index);
  }
  void addMoeBlock(TargetModel::VerifyStep &step,
                   const TargetLayerWeights &layer, uint32_t index) const {
    const TargetModelVerifyBuffers &b = step.buffers;
    const ops::MoeWeights &weights =
        std::get<ops::MoeWeights>(layer.ffn);
    ops::MoeBuffers buffers{b.normalized, verify_.zeros, verify_.branch,
                            b.moe, {}, b.verifyRows, {}};
    if (!step.moe || !moeStreaming(weights, index) ||
        moeHasMxfp4(weights.blocks())) {
      ops::MoE::add(step.graph, buffers, weights, *step.moe);
      return;
    }
    if (step.moe->configuration().ggufTile == ops::MoeGgufTile::Register) {
      ops::MoeConfig config = step.moe->configuration();
      config.ggufTile = ops::MoeGgufTile::Staged;
      config.expertTile = ops::MoeExpertTile::M8;
      step.moe = ops::MoE::decodePlan(step.moe->shape(), step.planLanes,
                                      step.rowCapacity, config);
    }
    addStreamedMoeBlock(step, buffers, weights, *step.moe, index);
  }

  // A SpecForge/SGLang DFlash2 tap: target layer k reads the gated stream
  // mix that is layer k + 1's attention input, so layer index captures slot
  // index - 1 immediately after its mixer mix lands in step.buffers.normalized.
  void addPrefillBlockInputCapture(TargetModel::PrefillStep &step,
                                   uint32_t index) const {
    if (!weights_.layout.captureBlockInput || !index) return;
    const auto slot = model_.geometry_.captureSlot(index - 1);
    if (!slot) return;
    const uint32_t width = model_.geometry_.hiddenSize;
    const uint32_t captured = model_.geometry_.capturedHiddenSize();
    for (const TargetModelPrefillSequence &sequence : step.sequences)
      for (uint32_t c = 0; c < sequence.captureCount; ++c) {
        const TargetModelPrefillCapture &capture = sequence.captures[c];
        ops::RowCopy::add(step.graph, step.buffers.normalized,
                          {capture.sourceStart, width, 0},
                          step.buffers.captured,
                          {capture.destinationStart, captured, *slot * width},
                          capture.rows, width);
      }
  }
  void addVerifyBlockInputCapture(TargetModel::VerifyStep &step,
                                  uint32_t index) const {
    if (!weights_.layout.captureBlockInput || !index) return;
    const auto slot = model_.geometry_.captureSlot(index - 1);
    if (!slot) return;
    const uint32_t width = model_.geometry_.hiddenSize;
    const metal::MetalBuffer captured =
        step.tree ? step.buffers.capturedPath
                  : step.buffers.capturedTargetHidden;
    ops::RowCopy::add(step.graph, step.buffers.normalized, {0, width, 0},
                      captured,
                      {0, model_.geometry_.capturedHiddenSize(), *slot * width},
                      step.rows, width);
  }

  // The draft's read of a capture layer's output: the stream mean, or the
  // full stream state when the layout marks an MTP capture.
  void addPrefillCapture(TargetModel::PrefillStep &step,
                         uint32_t index) const {
    if (weights_.layout.captureBlockInput) return;
    const auto slot = model_.geometry_.captureSlot(index);
    if (!slot) return;
    const uint32_t width = model_.geometry_.captureStreamWidth
                               ? model_.geometry_.captureStreamWidth
                               : model_.geometry_.hiddenSize;
    const uint32_t captured = model_.geometry_.capturedHiddenSize();
    for (const TargetModelPrefillSequence &sequence : step.sequences)
      for (uint32_t c = 0; c < sequence.captureCount; ++c) {
        const TargetModelPrefillCapture &capture = sequence.captures[c];
        const metal::MetalBuffer rows = rowsOf<float>(
            model_.backend_, prefill_.streams, capture.sourceStart,
            capture.rows, weights_.layout.streamWidth());
        if (model_.geometry_.captureStreamWidth)
          ops::HyperConnection::addStreamCapture(
              step.graph, rows, step.buffers.captured,
              {capture.destinationStart, captured, *slot * width},
              hyperShape(), capture.rows);
        else
          ops::HyperConnection::addStreamMean(
              step.graph, rows, step.buffers.captured,
              {capture.destinationStart, captured, *slot * width},
              hyperShape(), capture.rows);
      }
  }
  void addVerifyCapture(TargetModel::VerifyStep &step, uint32_t index) const {
    if (weights_.layout.captureBlockInput) return;
    const auto slot = model_.geometry_.captureSlot(index);
    if (!slot) return;
    const uint32_t width = model_.geometry_.captureStreamWidth
                               ? model_.geometry_.captureStreamWidth
                               : model_.geometry_.hiddenSize;
    const metal::MetalBuffer captured =
        step.tree ? step.buffers.capturedPath
                  : step.buffers.capturedTargetHidden;
    if (model_.geometry_.captureStreamWidth)
      ops::HyperConnection::addStreamCapture(
          step.graph, verify_.streams, captured,
          {0, model_.geometry_.capturedHiddenSize(), *slot * width},
          hyperShape(), step.rows);
    else
      ops::HyperConnection::addStreamMean(
          step.graph, verify_.streams, captured,
          {0, model_.geometry_.capturedHiddenSize(), *slot * width},
          hyperShape(), step.rows);
  }

  // Whether layer `index`'s MoE block streams its routed experts: the flag
  // built the layer's store and arena at load (openExpertStreaming).
  [[nodiscard]] bool moeStreaming(const ops::MoeWeights &weights,
                                  uint32_t index) const {
    if (weights.layout() != ops::WeightLayout::Block32) return false;
    const Qwen4ExpExpertStreaming &stream = weights_.expertStreaming;
    return stream.requested && index < stream.stores.size() &&
           index < stream.arenas.size();
  }
  // The packed (`_p`) expert path has no streamed kernels: an MXFP4
  // segment on an mxfp4Native plan keeps the resident path.
  [[nodiscard]] static bool
  moeHasMxfp4(const ops::BlockMoeWeights &block) {
    const auto mxfp4 = [](const ops::QuantizedSegment &segment) {
      return segment.formatId == GGUF_FMT_MXFP4;
    };
    return mxfp4(block.gate.routed) || mxfp4(block.gate.shared) ||
           mxfp4(block.up.routed) || mxfp4(block.up.shared) ||
           mxfp4(block.down.routed) || mxfp4(block.down.shared);
  }
  // The routed experts a completed routing pass selected, deduplicated:
  // selectedExperts holds rows * routesPerToken expert ids — routed ids
  // below `experts`, the shared expert's id `experts`, ~0u padding.
  [[nodiscard]] static std::vector<uint32_t>
  moeRoutedUnion(const metal::MetalBuffer &selectedExperts,
                 const ops::MoePlan &plan) {
    const uint32_t rows = plan.rows();
    const uint32_t routes = plan.shape().routesPerToken();
    const uint32_t experts = plan.shape().experts;
    const auto *ids =
        static_cast<const uint32_t *>(selectedExperts.contents());
    if (!ids)
      throw std::logic_error("qwen4exp MoE routes are not CPU-visible");
    std::vector<uint32_t> unionExperts;
    unionExperts.reserve(experts);
    std::vector<uint8_t> seen(experts, 0);
    for (uint64_t i = 0; i < uint64_t{rows} * routes; ++i) {
      const uint32_t expert = ids[i];
      if (expert < experts && !seen[expert]) {
        seen[expert] = 1;
        unionExperts.push_back(expert);
      }
    }
    return unionExperts;
  }
  // The streamed MoE block of a prefill chunk (the note at
  // expertStreamingRequested): the command so far is flushed and waited
  // on, the routing dispatches run and are flushed again, the routed
  // union comes off the CPU-visible selectedExperts, the gather runs
  // once, then each arena-sized batch of the union is staged and its
  // expert passes submitted before the next stage can evict it — the
  // passes skip the tiles of experts the slot table leaves empty, so a
  // batch's pass computes only its own experts' tiles (and recomputes
  // any still resident, idempotently). The combine stays in the graph
  // for the step's own submission. Union batches beyond the arena's
  // slots are the prefill-chunk case the arena cannot hold at once;
  // each round is correct but repeats the tile grid, so long chunks
  // stream slowly until the passes take tile ranges.
  void addStreamedMoeBlock(TargetModel::PrefillStep &step,
                           const ops::MoeBuffers &buffers,
                           const ops::MoeWeights &weights,
                           const ops::MoePlan &plan,
                           uint32_t index) const {
    const Qwen4ExpExpertStreaming &stream = weights_.expertStreaming;
    ExpertArena &arena = *stream.arenas[index];
    PackedExpertStore &store = *stream.stores[index];
    const auto flush = [&] {
      // Move the graph's dispatches out and reset it, so the submission
      // below covers exactly what was encoded so far and nothing is
      // encoded twice when the step's own submission comes.
      const size_t encoded = step.graph.dispatches().size();
      metal::CommandGraph pending = std::move(step.graph);
      step.graph = metal::CommandGraph{encoded};
      (void)model_.backend_.submitCommandAsync(pending.command()).wait();
    };
    flush();
    ops::MoE::addRouting(step.graph, buffers, weights, plan);
    flush();
    std::vector<uint32_t> unionExperts =
        moeRoutedUnion(buffers.scratch.selectedExperts, plan);
    orderExpertMajorResidentFirst(unionExperts, [&](uint32_t expert) {
      return arena.slotOf(expert) != UINT32_MAX;
    });
    if (qwen4ExpertPrefillPrimeEnabled() && stream.async)
      stream.async->recordPrefillRouting(
          index, buffers.scratch.selectedExperts, plan.rows(),
          plan.shape().routesPerToken(), plan.shape().experts);
    ops::MoE::addGgufGather(step.graph, buffers, weights, plan);
    const ops::MoeStreamBinding binding =
        qwen4StreamBinding(arena, stream);
    const uint32_t slots = std::max<uint32_t>(1, arena.activeDemandSlots());
    const std::span<const uint32_t> all(unionExperts);
    for (size_t begin = 0; begin < all.size(); begin += slots) {
      const size_t end = std::min(begin + size_t{slots}, all.size());
      arena.stage(store, all.subspan(begin, end - begin),
                  ++expertStreamLoad_, PackedExpertUse::Prefill,
                  nullptr, true);
      ops::MoE::addGgufPasses(step.graph, buffers,
                              streamedPassWeights(weights, index), plan,
                              &binding);
      flush();
    }
    ops::MoE::addCombine(step.graph, buffers, weights, plan);
  }

  // The verify/decode form of the streamed block. Decode batches encode a
  // fresh command for every step, so the same flush-and-host-read protocol
  // is correct here too; it is deliberately synchronous because overwriting
  // an arena slot while an earlier pass still reads it would corrupt the
  // layer. Throughput work can replace these round trips with events, but
  // correctness does not depend on that optimization.
  void addStreamedMoeBlock(TargetModel::VerifyStep &step,
                           const ops::MoeBuffers &buffers,
                           const ops::MoeWeights &weights,
                           const ops::MoePlan &plan,
                           uint32_t index) const {
    const Qwen4ExpExpertStreaming &stream = weights_.expertStreaming;
    ExpertArena &arena = *stream.arenas[index];
    PackedExpertStore &store = *stream.stores[index];
    const uint32_t routeRows = plan.rows();
    const uint32_t routesPerToken = plan.shape().routesPerToken();
    const uint32_t expertCount = plan.shape().experts;
    // Keep a small victim margin in every batch. ARC touches and claims are
    // load-numbered, but an exactly arena-sized union leaves no cold slot for
    // the recycler's replacement walk during wide warmup batches; eight spare
    // slots avoid that degenerate case without splitting the common
    // one-request union (at most 80 routed ids at width eight). Smaller
    // pipelined batches measured worse at the 10G tier: their repeated read
    // tails cost more than the overlap they add, so the capacity-sized batch
    // remains the default. RICHENGINE_QWEN4_EXPERT_ASYNC_BATCH_SLOTS is an
    // experiment-only override.
    const uint32_t arenaSlots = arena.activeDemandSlots();
    const uint32_t capacitySlots =
        arena.speculativeSlots()
            ? std::min(arena.demandSlots(), arenaSlots)
            : (arenaSlots > 8 ? arenaSlots - 8 : arenaSlots);
    uint32_t asyncSlots = capacitySlots;
    if (const char *value =
            std::getenv("RICHENGINE_QWEN4_EXPERT_ASYNC_BATCH_SLOTS")) {
      const uint32_t overrideSlots =
          static_cast<uint32_t>(std::strtoul(value, nullptr, 10));
      if (overrideSlots) asyncSlots = std::min(capacitySlots, overrideSlots);
    }
    // Batch for the live-row upper bound, not the lane's whole padded
    // stride. Adaptive and capped verifies often route only half of that
    // stride; sizing the event chain for dead rows otherwise appends empty
    // staging rounds behind the real batch, most visibly at width two.
    // Exact routing can only shrink the union further, never grow past this
    // host-known live-row ceiling.
    const uint32_t routedUpperRows = [&] {
      if (step.tree || step.liveRows.empty()) return routeRows;
      uint64_t rows = 0;
      for (uint32_t lane = 0; lane < step.planLanes; ++lane)
        rows += std::min(step.liveRows[lane], plan.laneRows());
      return static_cast<uint32_t>(
          std::min<uint64_t>(routeRows, rows ? rows : routeRows));
    }();
    const uint32_t asyncBatches =
        asyncSlots
            ? static_cast<uint32_t>(
                  (uint64_t{routedUpperRows} * routesPerToken + asyncSlots - 1) /
                  asyncSlots)
            : 0;
    const bool asyncEventsReady = [&] {
      if (!stream.async || !asyncBatches ||
          asyncBatches > Qwen4ExpExpertStreamAsync::kMaxAsyncBatches ||
          index >= stream.async->decodeEvents.size())
        return false;
      const Qwen4ExpExpertStreamAsync::DecodeLayerEvents &events =
          stream.async->decodeEvents[index];
      if (!events.routeReady) return false;
      for (uint32_t batch = 0; batch < asyncBatches; ++batch)
        if (!events.hitsReady[batch] || !events.stageReady[batch] ||
            !events.hitDone[batch] || !events.guReady[batch])
          return false;
      for (uint32_t batch = 0; batch + 1 < asyncBatches; ++batch)
        if (!events.passDone[batch]) return false;
      return true;
    }();
    // The conservative full-table path is validated for the common one-batch
    // decode shape. Wide multi-batch verify either uses the explicitly opted-in
    // split experiment or the older synchronous multi-round fallback below;
    // silently using the split here corrupted greedy decode.
    const bool asyncDecode = qwen4AsyncExpertStagingEnabled() &&
                             asyncEventsReady &&
                             (!step.tree || qwen4AsyncExpertTreeEnabled()) &&
                             (qwen4AsyncExpertSplitEnabled() || asyncBatches == 1);
    if (asyncDecode) {
      // One event-ordered command carries routing, CPU exact-union staging,
      // resident-hit tiles and newly-arrived tiles. The host never waits here:
      // the route-ready callback reads Shared memory only after the GPU signals
      // it, while the hit pass and gather give the SSD readers useful work to
      // hide behind. Later batches are enqueued only after passDone, so a claim
      // can never overwrite a slot whose previous pass is still in flight.
      Qwen4ExpExpertStreamAsync::DecodeLayerEvents &events =
          stream.async->decodeEvents[index];
      // Compact launches are sized for the widest verify shape this model
      // can encode. Narrower steps simply write smaller live counts.
      const uint32_t compactCapacity = ops::moeMaximumTiles(
          ExecutionLimits::maximumBatchWidth * ExecutionLimits::targetVerifyRows,
          plan.shape(), plan.tileRows());
      for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
        ensureCompactBatchBuffers(model_.backend_, events.compact[batch],
                                  compactCapacity, index, batch);
        if (qwen4ExpertRoundsEnabled())
          ensureCompactBatchBuffers(model_.backend_, events.compactChunk[batch],
                                    compactCapacity, index, batch + 8);
      }
      ensureCompactBatchBuffers(model_.backend_, events.residentCompact,
                                compactCapacity, index, 16);
      const metal::MetalBuffer verifyRows = buffers.verifyRows;
      const uint32_t verifyLaneRows = plan.laneRows();
      const bool verifiedRoutes =
          verifyRows && verifyLaneRows && tuning().moeVerifiedRows;
      const bool residentFastPath =
          qwen4ExpertResidentFastPathEnabled() && events.residentSlots &&
          events.residentControl && events.residentCompact.storage &&
          !qwen4ExpertRoundsEnabled() && !qwen4ExpertProgressiveEnabled() &&
          !qwen4AsyncExpertSplitSerializeEnabled() &&
          !qwen4AsyncExpertSplitPassSerializeEnabled() &&
          (!verifiedRoutes || verifyRows.contents()) &&
          [&] {
            for (uint32_t batch = 0; batch < asyncBatches; ++batch)
              if (!events.hitSpin[batch] || !events.stageSpin[batch])
                return false;
            return true;
          }();
      // Routed slabs store every expert in one projection: their
      // outputSize is experts times the per-expert width. Indirect grids
      // need the per-expert width's 64-column blocks, not the whole slab's.
      const ops::MoeWeights &passWeights =
          streamedPassWeights(weights, index);
      const uint32_t gateUpWidth =
          passWeights.blocks().up.routed.outputSize / expertCount;
      const uint32_t downWidth =
          passWeights.blocks().down.routed.outputSize / expertCount;
      static const bool sgGateUp = [] {
        const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_SG_GATEUP");
        return value && *value && std::string_view(value) != "0";
      }();
      static const bool gu64GateUp = [] {
        const char *value = std::getenv("RICHENGINE_MOE_GGUF_STREAM_GU64");
        return value && *value && std::string_view(value) != "0";
      }();
      const uint32_t gateUpColumnWidth =
          qwen4StreamFusedEnabled() && !sgGateUp
              ? (gu64GateUp && !(gateUpWidth % 64) ? 64u : GGUF_STAGED_COLUMNS)
              : GGUF_TILE_COLUMNS;
      const uint32_t gateUpColumns =
          (gateUpWidth + gateUpColumnWidth - 1) / gateUpColumnWidth;
      const uint32_t downColumns =
          (downWidth + GGUF_TILE_COLUMNS - 1) / GGUF_TILE_COLUMNS;
      const uint64_t eventValue = ++events.serial;
      ops::MoE::addRouting(step.graph, buffers, weights, plan);
      if (residentFastPath) {
        step.graph.add(
            std::string("moe_snapshot_resident_streamed_tiles"),
            {buffers.scratch.tileDescriptors, buffers.scratch.tileCount,
             arena.residencyTable(), events.residentSlots,
             events.residentCompact.hitIndices,
             events.residentCompact.hitCount,
             events.residentCompact.hitGateUpGrid,
             events.residentCompact.hitDownGrid, events.residentControl},
            MoeCompactStreamParams{expertCount, compactCapacity,
                                   gateUpColumns, downColumns, 1u, 0,
                                   capacitySlots},
            {1, 1, 1}, {32, 1, 1});
      }
      step.graph.signal(events.routeReady, eventValue);
      auto async = stream.async;
      auto arenaOwner = stream.arenas[index];
      auto storeOwner = stream.stores[index];
      auto stagingPool = stream.stagingPool;
      const metal::MetalBuffer selected = buffers.scratch.selectedExperts;
      const metal::MetalBuffer tileDescriptors = buffers.scratch.tileDescriptors;
      const metal::MetalBuffer tileCount = buffers.scratch.tileCount;
      const auto hitsReady = events.hitsReady;
      const auto stageReady = events.stageReady;
      const auto hitSpin = events.hitSpin;
      const auto missChunkReady = events.missChunkReady;
      const auto guReady = events.guReady;
      const auto passDone = events.passDone;
      const auto stageSpin = events.stageSpin;
      const uint64_t load =
          async->load.fetch_add(Qwen4ExpExpertStreamAsync::kMaxAsyncBatches,
                                std::memory_order_relaxed) +
              1;
      events.routeReady.notify(
          eventValue,
          [async, selected, verifyRows, verifyLaneRows, verifiedRoutes,
           routeRows, routesPerToken, expertCount, index,
           arenaOwner, storeOwner, stagingPool, load, hitsReady, stageReady,
           passDone, hitSpin, stageSpin, missChunkReady, guReady, eventValue,
           asyncBatches, asyncSlots, capacitySlots]() mutable {
            try {
              const bool trace = qwen4ExpertStageTraceEnabled();
              const uint64_t routeCallbackUs =
                  trace ? qwen4ExpertTraceUs() : 0;
              if (trace) {
                fprintf(stderr,
                        "qwen4expert-stage-event type=route-callback layer=%u value=%llu t=%llu rows=%u\n",
                        index, static_cast<unsigned long long>(eventValue),
                        static_cast<unsigned long long>(routeCallbackUs), routeRows);
              }
              const auto *ids =
                  static_cast<const uint32_t *>(selected.contents());
              if (!ids)
                throw std::logic_error("qwen4exp MoE routes are not CPU-visible");
              auto unionExperts = std::make_shared<std::vector<uint32_t>>();
              unionExperts->reserve(expertCount);
              std::vector<uint8_t> seen(expertCount, 0);
              const auto *liveRows =
                  verifiedRoutes && verifyRows.contents()
                      ? static_cast<const uint32_t *>(verifyRows.contents())
                      : nullptr;
              for (uint32_t row = 0; row < routeRows; ++row) {
                bool dead = false;
                if (liveRows) {
                  const uint32_t lane = row / verifyLaneRows;
                  dead = row % verifyLaneRows >=
                         std::min(liveRows[lane], verifyLaneRows);
                }
                if (dead) continue;
                for (uint32_t slot = 0; slot < routesPerToken; ++slot) {
                  const uint32_t expert =
                      ids[uint64_t{row} * routesPerToken + slot];
                  if (expert < expertCount && !seen[expert]) {
                    seen[expert] = 1;
                    unionExperts->push_back(expert);
                  }
                }
              }
              orderExpertMajorResidentFirst(*unionExperts, [&](uint32_t expert) {
                return arenaOwner->slotOf(expert) != UINT32_MAX;
              });
              const bool horizonPrediction = qwen4ExpertHorizonEnabled();
              const bool beladyEvict = qwen4ExpertBeladyEvictEnabled();
              const bool r3Pipeline =
                  qwen4ExpertR3PipelineEnabled() && stagingPool;
              if (r3Pipeline)
                async->retireR3Layer(index, eventValue, *unionExperts);
              if (qwen4ExpertLookaheadEnabled() || horizonPrediction ||
                  beladyEvict)
                async->recordExactRouting(index, eventValue, unionExperts,
                                          expertCount);

              // Horizon prediction is pure same-layer temporal evidence. It
              // is ranked exactly when this layer's step-t union becomes
              // visible, but new reads launch only after exact demand drains:
              // that preserves the upstream exact-first ordering while still
              // leaving almost the whole decode step before step t+1 retires
              // the entries. Already-live re-predicted entries are retargeted
              // immediately so retirement does not discard reusable bytes.
              // Belady eviction consumes the same dense score vector without
              // consuming staging-pool bandwidth.
              const bool horizonScoring = horizonPrediction && stagingPool;
              std::shared_ptr<std::vector<float>> temporalScores;
              if (horizonScoring || beladyEvict) {
                try {
                  temporalScores = std::make_shared<std::vector<float>>();
                  async->addTemporalScores(index, *unionExperts, expertCount,
                                           *temporalScores);
                  if (qwen4ExpertCausalFusionEnabled()) {
                    // Fuse this step's causal-router membership scores for
                    // the same layer: each signal normalized to its max so
                    // neither the count magnitudes nor the probabilities
                    // dominate by scale.
                    std::vector<float> causal(expertCount, 0.0F);
                    async->addCausalScores(index, eventValue, expertCount,
                                           causal);
                    float countMax = 0.0F, causalMax = 0.0F;
                    for (uint32_t expert = 0; expert < expertCount; ++expert) {
                      countMax = std::max(countMax, (*temporalScores)[expert]);
                      causalMax = std::max(causalMax, causal[expert]);
                    }
                    if (causalMax > 0.0F) {
                      const float countScale =
                          countMax > 0.0F ? 1.0F / countMax : 0.0F;
                      const float causalScale = 1.0F / causalMax;
                      for (uint32_t expert = 0; expert < expertCount; ++expert)
                        (*temporalScores)[expert] =
                            (*temporalScores)[expert] * countScale +
                            causal[expert] * causalScale;
                    }
                  }
                  if (qwen4ExpertPrefillPrimeEnabled() &&
                      !std::any_of(temporalScores->begin(), temporalScores->end(),
                                   [](float score) { return score > 0.0F; }))
                    async->addPrefillFrequencyScores(index, expertCount,
                                                     *temporalScores);
                } catch (...) {
                  temporalScores.reset();
                  if (horizonScoring) throw;
                }
                if (beladyEvict && temporalScores)
                  arenaOwner->setBeladyVictimScores(
                      temporalScores, qwen4ExpertBeladyEvictScan());
              }
              std::shared_ptr<const std::vector<uint32_t>> horizonOrder;
              uint32_t horizonWidth = 0;
              uint64_t horizonTargetStep = 0;
              if (horizonScoring && temporalScores) {
                horizonWidth = qwen4ExpertHorizonWidth();
                horizonTargetStep = eventValue + 1;
                auto order = std::make_shared<std::vector<uint32_t>>();
                order->reserve(expertCount);
                for (uint32_t expert = 0; expert < expertCount; ++expert)
                  if ((*temporalScores)[expert] > 0.0F) order->push_back(expert);
                std::stable_sort(order->begin(), order->end(),
                                 [&](uint32_t a, uint32_t b) {
                                   return (*temporalScores)[a] >
                                          (*temporalScores)[b];
                                 });
                if (qwen4ExpertHorizonVolumeEnabled()) {
                  // Dense causal tail: this step's router-membership
                  // probabilities for the layer, recorded when the previous
                  // layer's speculative router ran. Unlike static frequency
                  // (which duplicates the resident set), membership is a
                  // per-step signal: it ranks experts hot for THIS input.
                  std::vector<float> causal(expertCount, 0.0F);
                  async->addCausalScores(index, eventValue, expertCount,
                                         causal);
                  std::vector<uint32_t> tail;
                  tail.reserve(expertCount);
                  std::vector<uint8_t> present(expertCount, uint8_t{0});
                  for (const uint32_t expert : *order)
                    if (expert < expertCount) present[expert] = 1;
                  for (uint32_t expert = 0; expert < expertCount; ++expert)
                    if (!present[expert] && causal[expert] > 0.0F)
                      tail.push_back(expert);
                  std::stable_sort(tail.begin(), tail.end(),
                                   [&](uint32_t a, uint32_t b) {
                                     return causal[a] > causal[b];
                                   });
                  order->insert(order->end(), tail.begin(), tail.end());
                }
                horizonOrder = std::move(order);
                if (r3Pipeline) {
                  float temporalMaximum = 0.0F;
                  for (const uint32_t expert : *horizonOrder)
                    temporalMaximum =
                        std::max(temporalMaximum, (*temporalScores)[expert]);
                  std::vector<Qwen4ExpExpertStreamAsync::R3SpeculationCandidate>
                      offers;
                  offers.reserve(horizonOrder->size());
                  for (const uint32_t expert : *horizonOrder) {
                    const float score =
                        temporalMaximum > 0.0F
                            ? (*temporalScores)[expert] / temporalMaximum
                            : 0.0F;
                    if (score <= 0.0F) continue;
                    offers.push_back({index, expert, score, 2,
                                      horizonTargetStep, eventValue, false});
                  }
                  async->offerR3Candidates(offers);
                }
                std::vector<uint32_t> renewed;
                renewed.reserve(horizonWidth);
                for (const uint32_t expert : *horizonOrder) {
                  if (renewed.size() >= horizonWidth) break;
                  // The current exact union is about to become device-resident
                  // through authoritative demand, so renewing a staged copy of
                  // it would only duplicate residency. Other residents are
                  // filtered again at launch after eviction state settles.
                  if (seen[expert] || arenaOwner->slotOf(expert) != UINT32_MAX)
                    continue;
                  renewed.push_back(expert);
                }
                const uint32_t retargeted = stagingPool->retarget(
                    index, std::span<const uint32_t>(renewed),
                    horizonTargetStep);
                if (retargeted)
                  async->horizonRetargetedExperts.fetch_add(
                      retargeted, std::memory_order_relaxed);
                if (trace) {
                  fprintf(stderr,
                          "qwen4expert-stage-event type=horizon-rank layer=%u value=%llu target=%llu t=%llu ranked=%zu renewed=%u retargeted=%u\n",
                          index, static_cast<unsigned long long>(eventValue),
                          static_cast<unsigned long long>(horizonTargetStep),
                          static_cast<unsigned long long>(qwen4ExpertTraceUs()),
                          horizonOrder->size(),
                          static_cast<unsigned>(renewed.size()), retargeted);
                }
              }
              if (qwen4ExpertRouteTraceEnabled())
                printExpertTraceIds("exact", index, index, eventValue,
                                    std::span<const uint32_t>(*unionExperts));
              const bool unionFits = unionExperts->size() <= capacitySlots;
              if (unionFits)
                arenaOwner->protectDemand(std::span<const uint32_t>(*unionExperts),
                                          load);
              auto enqueueBatch =
                  std::make_shared<std::function<void(uint32_t)>>();
              *enqueueBatch = [async, unionExperts, index, arenaOwner, storeOwner,
                               unionFits,
                               stagingPool, load, hitsReady, stageReady, hitSpin,
                               stageSpin, missChunkReady, guReady,
                               eventValue, asyncBatches, asyncSlots, horizonOrder,
                               horizonWidth, horizonTargetStep](
                                  uint32_t batch) mutable {
                try {
                  Qwen4ExpExpertStreamAsync::AsyncStageJob job;
                  job.layer = index;
                  job.arena = arenaOwner;
                  job.store = storeOwner;
                  job.stagingPool = stagingPool;
                  const size_t begin = size_t{batch} * asyncSlots;
                  if (begin < unionExperts->size()) {
                    const size_t end = std::min(
                        begin + size_t{asyncSlots}, unionExperts->size());
                    job.ids.assign(unionExperts->begin() + ptrdiff_t(begin),
                                   unionExperts->begin() + ptrdiff_t(end));
                  }
                  // A union that fits is pinned as one exact load so no
                  // batch can evict another batch's device-classified hit.
                  // Over-capacity unions retain batch-local recycling.
                  job.load = load + (unionFits ? 0 : batch);
                  job.finalBatch = batch + 1 == asyncBatches;
                  job.tableIndex = batch;
                  job.hitsReady = hitsReady[batch];
                  job.ready = stageReady[batch];
                  job.missChunkReady = missChunkReady[batch];
                  job.guReady = guReady[batch];
                  job.hitSpin = hitSpin[batch];
                  job.stageSpin = stageSpin[batch];
                  job.value = eventValue;
                  if (index < async->exactStaged.size())
                    job.exactStaged = async->exactStaged[index];
                  if (job.finalBatch) {
                    job.horizonOrder = horizonOrder;
                    job.horizonWidth = horizonWidth;
                    job.horizonTargetStep = horizonTargetStep;
                  }
                  if (qwen4ExpertStageTraceEnabled()) {
                    fprintf(stderr,
                            "qwen4expert-stage-event type=enqueue layer=%u batch=%u value=%llu t=%llu ids=%zu union=%zu\n",
                            index, batch,
                            static_cast<unsigned long long>(eventValue),
                            static_cast<unsigned long long>(qwen4ExpertTraceUs()),
                            job.ids.size(), unionExperts->size());
                  }
                  async->enqueueStage(std::move(job));
                } catch (...) {
                  async->asyncStageFailures.fetch_add(
                      1, std::memory_order_relaxed);
                  hitsReady[batch].signal(eventValue);
                  missChunkReady[batch].signal(eventValue);
                  stageReady[batch].signal(eventValue);
                  guReady[batch].signal(eventValue);
                  publishExpertStageSpin(hitSpin[batch], eventValue);
                  publishExpertStageSpin(stageSpin[batch], eventValue);
                  cancelExpertStageSpin(hitSpin[batch], eventValue);
                  cancelExpertStageSpin(stageSpin[batch], eventValue);
                  async->cancelStageSyncs(index, eventValue);
                }
              };
              (*enqueueBatch)(0);
              // When the whole exact union fits with the victim margin, no
              // later batch's claim can evict a slot an earlier batch still
              // reads. Enqueue those batches back-to-back so the serialized
              // worker starts the next SSD batch as soon as the previous one
              // publishes; its reads then overlap the previous batch's miss
              // compute. Only an overfull union needs the conservative
              // passDone chain.
              for (uint32_t batch = 1; batch < asyncBatches; ++batch) {
                if (unionFits) {
                  (*enqueueBatch)(batch);
                  continue;
                }
                passDone[batch - 1].notify(
                    eventValue, [enqueueBatch, batch]() mutable {
                      (*enqueueBatch)(batch);
                    });
              }
            } catch (...) {
              async->asyncStageFailures.fetch_add(1,
                                                  std::memory_order_relaxed);
              for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
                hitsReady[batch].signal(eventValue);
                missChunkReady[batch].signal(eventValue);
                stageReady[batch].signal(eventValue);
                guReady[batch].signal(eventValue);
                publishExpertStageSpin(hitSpin[batch], eventValue);
                publishExpertStageSpin(stageSpin[batch], eventValue);
                cancelExpertStageSpin(hitSpin[batch], eventValue);
                cancelExpertStageSpin(stageSpin[batch], eventValue);
              }
              async->cancelStageSyncs(index, eventValue);
            }
          });
      ops::MoE::addGgufGather(step.graph, buffers, weights, plan);
      if (residentFastPath) {
        ops::MoeStreamBinding residentBinding =
            qwen4StreamBinding(arena, stream, events.residentSlots);
        residentBinding.skipShared = false;
        residentBinding.compactTileIndices = events.residentCompact.hitIndices;
        residentBinding.compactTileCount = events.residentCompact.hitCount;
        residentBinding.compactGateUpGrid = events.residentCompact.hitGateUpGrid;
        residentBinding.compactDownGrid = events.residentCompact.hitDownGrid;
        ops::MoE::addGgufPasses(step.graph, buffers,
                                streamedPassWeights(weights, index), plan,
                                &residentBinding);
      }
      // Cross-block prediction: run the next streamed MoE block's router on
      // this block's input while exact demand for this block stages. The
      // result read-aheads predicted experts into the next block's host or
      // device staging; the next block's own routing remains the sole
      // execution input. At the final streamed block, the optional wrap
      // predicts the first streamed block of the next decode step so the
      // step-tail window does not leave the SSD idle.
      if (qwen4ExpertLookaheadEnabled() &&
          index < stream.async->predictions.size() && events.predictionReady) {
        uint32_t predictionLayer = UINT32_MAX;
        const ops::MoeWeights *predictionWeights = nullptr;
        const auto streamedAt = [&](uint32_t next) -> const ops::MoeWeights * {
          if (next >= model_.weights_->layers.size()) return nullptr;
          const auto *moe = std::get_if<ops::MoeWeights>(
              &model_.weights_->layers[next].ffn);
          if (!moe || next >= stream.stores.size() ||
              next >= stream.arenas.size() || !stream.stores[next] ||
              !stream.arenas[next])
            return nullptr;
          return moe;
        };
        uint32_t depthLeft = qwen4ExpertLookaheadDepth();
        for (uint32_t next = index + 1; next < model_.weights_->layers.size();
             ++next) {
          predictionWeights = streamedAt(next);
          if (!predictionWeights) continue;
          if (--depthLeft) { predictionWeights = nullptr; continue; }
          predictionLayer = next;
          break;
        }
        if (!predictionWeights && qwen4ExpertWrapLookaheadEnabled()) {
          for (uint32_t next = 0; next < index; ++next) {
            predictionWeights = streamedAt(next);
            if (!predictionWeights) continue;
            if (--depthLeft) { predictionWeights = nullptr; continue; }
            predictionLayer = next;
            break;
          }
        }
        Qwen4ExpExpertStreamAsync::PredictionBuffers &prediction =
            stream.async->predictions[index];
        if (predictionWeights && prediction.rows >= routeRows) {
          ops::MoeBuffers predictionBuffers = buffers;
          predictionBuffers.scratch.groupedInput = prediction.scores;
          predictionBuffers.scratch.selectedExperts = prediction.ids;
          predictionBuffers.scratch.routingWeights = prediction.weights;
          ops::MoE::addRouteSelection(step.graph, predictionBuffers,
                                      *predictionWeights, plan);
          step.graph.signal(events.predictionReady, eventValue);
          const metal::MetalBuffer predictedIds = prediction.ids;
          const metal::MetalBuffer predictedWeights = prediction.weights;
          const metal::MetalBuffer predictedScores = prediction.scores;
          std::shared_ptr<ExpertArena> nextArena =
              stream.arenas[predictionLayer];
          std::shared_ptr<PackedExpertStore> nextStore =
              stream.stores[predictionLayer];
          const uint32_t nextExpertCount =
              predictionWeights->blocks().router.outputSize;
          auto stagingPool = stream.stagingPool;
          const bool d1Staging = stagingPool != nullptr;
          const bool r3Pipeline =
              qwen4ExpertR3PipelineEnabled() && d1Staging;
          const uint32_t lookaheadCount =
              d1Staging ? qwen4ExpertD1StagingWidth()
                        : qwen4ExpertLookaheadExperts();
          const float scoreMargin = qwen4ExpertLookaheadMargin();
          const Qwen4ExpertPredictorMode predictorMode =
              qwen4ExpertPredictorMode();
          const float predictorRouterWeight = qwen4ExpertPredictorRouterWeight();
          const float predictorCrossWeight = qwen4ExpertPredictorCrossWeight();
          const bool deviceReadahead = qwen4ExpertDeviceReadaheadEnabled();
          const uint32_t hybridDirect = qwen4ExpertHybridDirectExperts();
          const uint64_t stagingEpoch =
              d1Staging ? stagingPool->layerEpoch(predictionLayer) : 0;
          // Reserve the race token at encode time. If exact demand for the
          // predicted layer reaches its arena before this GPU-completion
          // callback, the arena invalidates the token and the late callback
          // cannot evict or overwrite demand placement.
          const uint64_t readaheadToken =
              deviceReadahead ? nextArena->prepareReadahead() : 0;
          events.predictionReady.notify(
              eventValue,
              [async, predictedIds, predictedWeights, predictedScores,
               exactSelected = selected, currentExpertCount = expertCount,
               routeRows, routesPerToken, nextExpertCount, nextArena,
               nextStore, stagingPool, d1Staging, r3Pipeline, predictionLayer,
               index, lookaheadCount, scoreMargin, predictorMode,
               predictorRouterWeight, predictorCrossWeight, deviceReadahead,
               hybridDirect, readaheadToken, stagingEpoch, stageReady,
               asyncBatches, eventValue]() mutable {
                try {
                  const auto *ids = static_cast<const uint32_t *>(
                      predictedIds.contents());
                  const auto *weights = static_cast<const float *>(
                      predictedWeights.contents());
                  const auto *scores = static_cast<const float *>(
                      predictedScores.contents());
                  if (!ids || !weights || !scores) return;
                  std::vector<float> sums(nextExpertCount, -1.0F);
                  std::vector<uint8_t> selected(nextExpertCount);
                  for (uint32_t row = 0; row < routeRows; ++row) {
                    std::fill(selected.begin(), selected.end(), uint8_t{0});
                    for (uint32_t route = 0; route < routesPerToken; ++route) {
                      const uint32_t expert =
                          ids[size_t{row} * routesPerToken + route];
                      if (expert < nextExpertCount) selected[expert] = 1;
                    }
                    const float *rowScores =
                        scores + size_t{row} * nextExpertCount;
                    float bestUnselected =
                        -std::numeric_limits<float>::infinity();
                    for (uint32_t expert = 0; expert < nextExpertCount; ++expert)
                      if (!selected[expert])
                        bestUnselected =
                            std::max(bestUnselected, rowScores[expert]);
                    const float bestUnselectedProbability =
                        1.0F / (1.0F + std::exp(-bestUnselected));
                    for (uint32_t route = 0; route < routesPerToken; ++route) {
                      const size_t at = size_t{row} * routesPerToken + route;
                      const uint32_t expert = ids[at];
                      if (expert >= nextExpertCount) continue;
                      const float probability =
                          1.0F / (1.0F + std::exp(-rowScores[expert]));
                      if (probability - bestUnselectedProbability < scoreMargin)
                        continue;
                      sums[expert] = std::max(0.0F, sums[expert]) + weights[at];
                    }
                  }
                  std::vector<float> combined;
                  const std::vector<float> *rankScores = &sums;
                  if (predictorMode != Qwen4ExpertPredictorMode::Router) {
                    // The exact union of this block is already known: routing
                    // signaled before this speculative router was even encoded.
                    // It is the same-step source evidence the offline traces
                    // found strongest. Prediction remains a hint only.
                    std::vector<uint32_t> sourceExperts;
                    if (const auto *exactIds = static_cast<const uint32_t *>(
                            exactSelected.contents())) {
                      std::vector<uint8_t> sourceSeen(currentExpertCount, 0);
                      for (uint64_t i = 0;
                           i < uint64_t{routeRows} * routesPerToken; ++i) {
                        const uint32_t expert = exactIds[i];
                        if (expert < currentExpertCount && !sourceSeen[expert]) {
                          sourceSeen[expert] = 1;
                          sourceExperts.push_back(expert);
                        }
                      }
                    }
                    std::vector<float> conditional;
                    async->addConditionalScores(predictionLayer, sourceExperts,
                                                nextExpertCount, conditional);
                    float routerMaximum = 0.0F;
                    float conditionalMaximum = 0.0F;
                    for (uint32_t expert = 0; expert < nextExpertCount; ++expert) {
                      routerMaximum = std::max(routerMaximum, sums[expert]);
                      conditionalMaximum =
                          std::max(conditionalMaximum, conditional[expert]);
                    }
                    combined.assign(nextExpertCount, -1.0F);
                    for (uint32_t expert = 0; expert < nextExpertCount; ++expert) {
                      const float routerScore =
                          routerMaximum > 0.0F && sums[expert] >= 0.0F
                              ? sums[expert] / routerMaximum
                              : 0.0F;
                      const float conditionalScore =
                          conditionalMaximum > 0.0F
                              ? conditional[expert] / conditionalMaximum
                              : 0.0F;
                      const float score =
                          predictorMode == Qwen4ExpertPredictorMode::Cross
                              ? conditionalScore
                              : predictorRouterWeight * routerScore +
                                    predictorCrossWeight * conditionalScore;
                      if (score > 0.0F) combined[expert] = score;
                    }
                    rankScores = &combined;
                  }
                  std::vector<uint32_t> order;
                  order.reserve(nextExpertCount);
                  for (uint32_t expert = 0; expert < nextExpertCount; ++expert)
                    if ((*rankScores)[expert] >= 0.0F) order.push_back(expert);
                  std::stable_sort(order.begin(), order.end(),
                                   [&](uint32_t a, uint32_t b) {
                                     return (*rankScores)[a] > (*rankScores)[b];
                                   });
                  if (qwen4ExpertRouterProbeEnabled() ||
                      qwen4ExpertCausalFusionEnabled() ||
                      qwen4ExpertHorizonVolumeEnabled()) {
                    // Union-membership probability ranking: for each expert,
                    // one minus the product of per-row non-selection
                    // probabilities. This is the causal same-step next-layer
                    // predictor, measured against the exact union on arrival.
                    auto ranked = std::make_shared<std::vector<uint32_t>>();
                    std::vector<float> membership(nextExpertCount, 0.0F);
                    for (uint32_t expert = 0; expert < nextExpertCount; ++expert) {
                      float miss = 1.0F;
                      for (uint32_t row = 0; row < routeRows; ++row) {
                        const float logit =
                            scores[size_t{row} * nextExpertCount + expert];
                        miss *= 1.0F - 1.0F / (1.0F + std::exp(-logit));
                      }
                      membership[expert] = 1.0F - miss;
                    }
                    std::vector<uint32_t> all(nextExpertCount);
                    for (uint32_t expert = 0; expert < nextExpertCount; ++expert)
                      all[expert] = expert;
                    const uint32_t keep = std::min<uint32_t>(nextExpertCount, 32);
                    std::partial_sort(all.begin(), all.begin() + keep, all.end(),
                                      [&](uint32_t a, uint32_t b) {
                                        return membership[a] > membership[b];
                                      });
                    ranked->assign(all.begin(), all.begin() + keep);
                    async->recordRouterProbe(
                        predictionLayer, eventValue, ranked,
                        std::make_shared<std::vector<float>>(membership));
                  }
                  if (r3Pipeline) {
                    float positiveMaximum = 0.0F;
                    for (const uint32_t expert : order)
                      positiveMaximum =
                          std::max(positiveMaximum, (*rankScores)[expert]);
                    const bool wraparound = predictionLayer < index;
                    const uint64_t targetStep =
                        wraparound ? eventValue + 1 : eventValue;
                    std::vector<Qwen4ExpExpertStreamAsync::R3SpeculationCandidate>
                        offers;
                    offers.reserve(order.size());
                    for (const uint32_t expert : order) {
                      const float raw = (*rankScores)[expert];
                      if (raw <= 0.0F || positiveMaximum <= 0.0F) continue;
                      offers.push_back({predictionLayer, expert,
                                        raw / positiveMaximum,
                                        wraparound ? 1u : 0u, targetStep,
                                        eventValue, false});
                    }
                    async->offerR3Candidates(offers);
                    // Usually the exact-stage worker is still active and its
                    // synchronous admission below owns launch ordering. When
                    // the GPU completion callback arrives later than that
                    // worker, launch now instead of letting the candidates
                    // sleep until another layer happens to free capacity.
                    if (index < async->exactStaged.size() &&
                        async->exactStaged[index] &&
                        async->exactStaged[index]->load(
                            std::memory_order_acquire) >= eventValue)
                      async->admitR3Speculation(stagingPool.get());
                  }
                  if (qwen4ExpertRouteTraceEnabled()) {
                    const size_t traceCount =
                        std::min<size_t>(order.size(), lookaheadCount);
                    printExpertTraceIds(
                        "prediction", predictionLayer, index, eventValue,
                        std::span<const uint32_t>(order.data(), traceCount));
                  }
                  std::vector<uint32_t> missing;
                  missing.reserve(std::min<size_t>(order.size(), lookaheadCount));
                  for (uint32_t expert : order) {
                    if (missing.size() >= lookaheadCount) break;
                    if (nextArena->slotOf(expert) == UINT32_MAX)
                      missing.push_back(expert);
                  }
                  if (!r3Pipeline && !missing.empty()) {
                    // Upstream starts speculation only after the exact round
                    // is placed: prediction readers otherwise compete with
                    // the miss bytes the GPU is already waiting for. Defer
                    // this start to the final exact-staging signal the same
                    // way; notify() runs promptly when staging already won
                    // the race. Exact demand remains authoritative through
                    // the arena token either way.
                    auto start = [async, nextArena, nextStore, stagingPool,
                                  d1Staging, missing = std::move(missing),
                                  deviceReadahead, hybridDirect,
                                  readaheadToken, stagingEpoch,
                                  predictionLayer]() mutable {
                      try {
                        const size_t predicted = missing.size();
                        size_t directCount = 0;
                        bool startedAny = false;
                        if (d1Staging && stagingPool) {
                          const uint32_t staged = stagingPool->start(
                              predictionLayer, nextStore, missing, stagingEpoch);
                          async->stagingStartedExperts.fetch_add(
                              staged, std::memory_order_relaxed);
                          startedAny = staged != 0;
                        } else if (deviceReadahead) {
                          directCount =
                              hybridDirect
                                  ? std::min<size_t>(hybridDirect, missing.size())
                                  : missing.size();
                          if (directCount) {
                            const std::vector<uint32_t> directMissing(
                                missing.begin(), missing.begin() + ptrdiff_t(directCount));
                            ExpertArenaReadaheadPlacement placement;
                            const bool started = nextArena->startReadahead(
                                nextStore, directMissing, readaheadToken, &placement);
                            async->readaheadStartedExperts.fetch_add(
                                placement.startedExperts, std::memory_order_relaxed);
                            async->readaheadFreeSlotClaims.fetch_add(
                                placement.freeSlotClaims, std::memory_order_relaxed);
                            async->readaheadSpeculativeSlotReuses.fetch_add(
                                placement.speculativeSlotReuses,
                                std::memory_order_relaxed);
                            async->readaheadNoSlotTruncations.fetch_add(
                                placement.noSlotTruncations,
                                std::memory_order_relaxed);
                            async->readaheadDemandResidentEvictions.fetch_add(
                                placement.demandResidentEvictions,
                                std::memory_order_relaxed);
                            startedAny |= started;
                          }
                        }
                        const size_t hostBegin =
                            d1Staging ? missing.size()
                                      : deviceReadahead ? directCount : 0;
                        if (hostBegin < missing.size()) {
                          Qwen4ExpExpertStreamAsync::LookaheadJob job;
                          job.store = nextStore;
                          job.prefetchEpoch = nextStore->prefetchEpoch();
                          job.ids.assign(missing.begin() + ptrdiff_t(hostBegin),
                                         missing.end());
                          async->enqueueLookahead(std::move(job));
                          startedAny = true;
                        }
                        if (startedAny) {
                          async->predictionBatches.fetch_add(
                              1, std::memory_order_relaxed);
                          async->predictedExperts.fetch_add(
                              predicted, std::memory_order_relaxed);
                        }
                      } catch (...) {
                        // A hint must never poison exact routed-demand staging.
                      }
                    };
                    if (qwen4ExpertImmediatePredictionEnabled()) {
                      start();
                    } else {
                      stageReady[asyncBatches - 1].notify(eventValue,
                                                          std::move(start));
                    }
                  }
                } catch (...) {
                  // A hint must never poison exact routed-demand staging.
                }
              });
        }
      }
      if (!qwen4AsyncExpertSplitEnabled()) {
        const ops::MoeStreamBinding fullBinding =
            qwen4StreamBinding(arena, stream);
        for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
          // stageSplit publishes exactly this batch in slotTable for qwen4exp.
          // Repeating the grid after each stage therefore owns only that
          // batch; it neither recomputes earlier experts nor runs later ones
          // before their bytes arrive.
          ops::MoeStreamBinding batchFullBinding = fullBinding;
          batchFullBinding.skipShared = batch != 0;
          step.graph.wait(events.stageReady[batch], eventValue);
          ops::MoE::addGgufPasses(step.graph, buffers,
                                  streamedPassWeights(weights, index), plan,
                                  &batchFullBinding);
          if (batch + 1 < asyncBatches)
            step.graph.signal(events.passDone[batch], eventValue);
        }
      } else {
        const auto addCompaction = [&](uint32_t batch, bool hitPass,
                                       bool chunkPass = false) {
          const auto &compact =
              chunkPass ? events.compactChunk[batch] : events.compact[batch];
          step.graph.add(
              std::string("moe_compact_streamed_tiles"),
              {tileDescriptors, tileCount,
               hitPass  ? arena.hitSlotTable(batch)
               : chunkPass ? arena.missChunkSlotTable(batch)
                           : arena.missSlotTable(batch),
               hitPass ? compact.hitIndices : compact.missIndices,
               hitPass ? compact.hitCount : compact.missCount,
               hitPass ? compact.hitGateUpGrid : compact.missGateUpGrid,
               hitPass ? compact.hitDownGrid : compact.missDownGrid,
               events.residentControl},
              MoeCompactStreamParams{expertCount, compactCapacity,
                                     gateUpColumns, downColumns,
                                     hitPass && batch == 0 ? 1u : 0u,
                                     residentFastPath
                                         ? (hitPass ? 1u : 2u)
                                         : 0u,
                                     capacitySlots},
              {1, 1, 1}, {32, 1, 1});
        };
        const bool unifiedHitCovers = residentFastPath && asyncBatches == 1;
        const bool spinBridgeEnabled = qwen4ExpertStageSpinEnabled();
        for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
          if (!unifiedHitCovers) {
          const bool hitSpinBridge = spinBridgeEnabled && residentFastPath &&
                                     events.hitSpin[batch];
          if (hitSpinBridge) {
            step.graph.addPatchable(
                std::string("expert_stage_wait_conditional"),
                {events.hitSpin[batch], events.residentControl},
                ExpertStageConditionalSpinParams{eventValue, 1u,
                                             qwen4ExpertStageSpinLoads(), qwen4ExpertStageSpinAllResident() ? 1u : 0u, 0u},
                {1, 1, 1}, {1, 1, 1});
          }
          // The bounded conditional spin bridges normal publication latency;
          // hitsReady remains the correctness dependency. When the bridge is
          // present the fallback starts at the next command boundary, never
          // inside the piece that must run the bridge itself.
          if (hitSpinBridge)
            step.graph.waitSplit(events.hitsReady[batch], eventValue);
          else
            step.graph.wait(events.hitsReady[batch], eventValue);
          if (qwen4AsyncExpertSplitSerializeEnabled())
            step.graph.wait(events.stageReady[batch], eventValue);
          addCompaction(batch, true);
          ops::MoeStreamBinding batchHitBinding =
              qwen4StreamBinding(arena, stream, arena.hitSlotTable(batch));
          // The shared expert owns no streamed bytes. Compute it in the
          // first hit repetition alone, never once per batch or again in
          // the miss repetition.
          batchHitBinding.skipShared = batch != 0;
          const auto &hitCompact = events.compact[batch];
          batchHitBinding.compactTileIndices = hitCompact.hitIndices;
          batchHitBinding.compactTileCount = hitCompact.hitCount;
          batchHitBinding.compactGateUpGrid = hitCompact.hitGateUpGrid;
          batchHitBinding.compactDownGrid = hitCompact.hitDownGrid;
          ops::MoE::addGgufPasses(step.graph, buffers,
                                  streamedPassWeights(weights, index), plan,
                                  &batchHitBinding);
          if (qwen4AsyncExpertSplitPassSerializeEnabled()) {
            step.graph.signal(events.hitDone[batch], eventValue);
            step.graph.wait(events.hitDone[batch], eventValue);
          }
          }
          if (qwen4ExpertRoundsEnabled()) {
            // Rounds: the first miss chunk's bytes published mid-stage.
            // Its pass overlaps the remaining chunk's reads; empty tables
            // compact to zero tiles and cost nothing when the stage did
            // not split.
            step.graph.wait(events.missChunkReady[batch], eventValue);
            addCompaction(batch, false, true);
            ops::MoeStreamBinding chunkBinding =
                qwen4StreamBinding(arena, stream,
                                   arena.missChunkSlotTable(batch));
            chunkBinding.skipShared = true;
            const auto &chunkCompact = events.compactChunk[batch];
            chunkBinding.compactTileIndices = chunkCompact.missIndices;
            chunkBinding.compactTileCount = chunkCompact.missCount;
            chunkBinding.compactGateUpGrid = chunkCompact.missGateUpGrid;
            chunkBinding.compactDownGrid = chunkCompact.missDownGrid;
            ops::MoE::addGgufPasses(step.graph, buffers,
                                    streamedPassWeights(weights, index), plan,
                                    &chunkBinding);
          }
          const bool progressiveEncode = qwen4ExpertProgressiveEnabled();
          if (!qwen4AsyncExpertSplitSerializeEnabled()) {
            if (progressiveEncode) {
              // Region-progressive: the gate/up passes need only the
              // non-down bytes. The miss slot table went out at claim time,
              // so the compaction and the fused gate/up tile start when
              // those bytes land; the trailing down-region reads still
              // stream underneath.
              step.graph.wait(events.guReady[batch], eventValue);
            } else {
              const bool stageSpinBridge =
                  spinBridgeEnabled && events.stageSpin[batch];
              if (residentFastPath) {
                if (stageSpinBridge) {
                  step.graph.addPatchable(
                      std::string("expert_stage_wait_conditional"),
                      {events.stageSpin[batch], events.residentControl},
                      ExpertStageConditionalSpinParams{eventValue, 0,
                                             qwen4ExpertStageSpinLoads(),
                                             qwen4ExpertStageSpinAllResident() ? 1u : 0u, 0u},
                      {1, 1, 1}, {1, 1, 1});
                }
              } else if (stageSpinBridge) {
                // Hit tiles overlap the SSD read first; this trailing
                // one-thread bounded spin belongs to the same piece and keeps
                // the GPU clocked through the normal staging tail.
                step.graph.addPatchable(
                    std::string("expert_stage_wait"),
                    {events.stageSpin[batch]},
                    ExpertStageSpinParams{eventValue,
                                          qwen4ExpertStageSpinLoads()},
                    {1, 1, 1}, {1, 1, 1});
              }
              // stageReady is always encoded as the correctness fallback.
              // In the normal path the bridge remains active until the worker
              // signals and publishes, so this wait is already satisfied when
              // its own command piece begins. Only budget overrun or teardown
              // exposes the wait to a real host delay.
              if (stageSpinBridge)
                step.graph.waitSplit(events.stageReady[batch], eventValue);
              else
                step.graph.wait(events.stageReady[batch], eventValue);
            }
          }
          addCompaction(batch, false);
          ops::MoeStreamBinding batchMissBinding =
              qwen4StreamBinding(arena, stream, arena.missSlotTable(batch));
          batchMissBinding.skipShared = true;
          const auto &missCompact = events.compact[batch];
          batchMissBinding.compactTileIndices = missCompact.missIndices;
          batchMissBinding.compactTileCount = missCompact.missCount;
          batchMissBinding.compactGateUpGrid = missCompact.missGateUpGrid;
          batchMissBinding.compactDownGrid = missCompact.missDownGrid;
          batchMissBinding.encodeBeforeDown =
              !progressiveEncode || qwen4AsyncExpertSplitSerializeEnabled()
                  ? std::function<void()>()
                  : std::function<void()>(
              [&step, &events, batch, eventValue] {
                const bool downSpinBridge =
                    !qwen4AsyncExpertSplitSerializeEnabled() &&
                    qwen4ExpertStageSpinEnabled() && events.stageSpin[batch];
                if (downSpinBridge) {
                  // Gate/up tiles overlap the SSD reads first; this trailing
                  // bounded spin covers the normal down-region staging tail.
                  step.graph.addPatchable(
                      std::string("expert_stage_wait"),
                      {events.stageSpin[batch]},
                      ExpertStageSpinParams{eventValue,
                                            qwen4ExpertStageSpinLoads()},
                      {1, 1, 1}, {1, 1, 1});
                }
                if (!qwen4AsyncExpertSplitSerializeEnabled()) {
                  if (downSpinBridge)
                    step.graph.waitSplit(events.stageReady[batch], eventValue);
                  else
                    step.graph.wait(events.stageReady[batch], eventValue);
                }
              });
          ops::MoE::addGgufPasses(step.graph, buffers,
                                  streamedPassWeights(weights, index), plan,
                                  &batchMissBinding);
          if (batch + 1 < asyncBatches)
            step.graph.signal(events.passDone[batch], eventValue);
        }
      }
      ops::MoE::addCombine(step.graph, buffers, weights, plan);
      return;
    }
    const auto flush = [&] {
      const size_t encoded = step.graph.dispatches().size();
      metal::CommandGraph pending = std::move(step.graph);
      step.graph = metal::CommandGraph{encoded};
      (void)model_.backend_.submitCommandAsync(pending.command()).wait();
    };
    flush();
    ops::MoE::addRouting(step.graph, buffers, weights, plan);
    flush();
    std::vector<uint32_t> unionExperts =
        moeRoutedUnion(buffers.scratch.selectedExperts, plan);
    orderExpertMajorResidentFirst(unionExperts, [&](uint32_t expert) {
      return arena.slotOf(expert) != UINT32_MAX;
    });
    ops::MoE::addGgufGather(step.graph, buffers, weights, plan);
    const ops::MoeStreamBinding binding =
        qwen4StreamBinding(arena, stream);
    const uint32_t slots = std::max<uint32_t>(1, arena.activeDemandSlots());
    const std::span<const uint32_t> all(unionExperts);
    for (size_t begin = 0; begin < all.size(); begin += slots) {
      const size_t end = std::min(begin + size_t{slots}, all.size());
      arena.stage(store, all.subspan(begin, end - begin),
                  ++expertStreamLoad_, PackedExpertUse::Decode,
                  nullptr, true);
      ops::MoE::addGgufPasses(step.graph, buffers,
                              streamedPassWeights(weights, index), plan,
                              &binding);
      flush();
    }
    ops::MoE::addCombine(step.graph, buffers, weights, plan);
  }

  const TargetModel &model_;
  const Qwen4ExpWeights &weights_;
  // The auxiliary region's offset inside a state cell: after the GDN
  // layers' convolution and recurrent bytes (the cell's PLE history comes
  // first in it).
  const uint64_t auxiliaryOffset_ = 0;
  // The step scratch and the PLE tensors, at the prefill chunk's and the
  // verify step's most rows (upstream Qwen4Steps' prefill/decode tensors).
  Qwen4StepScratch prefill_;
  Qwen4StepScratch verify_;
  Qwen4PleScratch prefillPle_;
  Qwen4PleScratch verifyPle_;
  // rotaryPairs fp32 inverse frequencies for the indexer's pooled-key
  // rotation.
  metal::MetalBuffer ropeInverseFrequencies_;
  // The DMTP capture state (RICHENGINE_DMTP): runner-owned bf16 staging and
  // bookkeeping for the residual-stream copies encoded at endVerify /
  // endPrefill. Nullopt when the flag is absent — every use sits behind an
  // `if (dmtpCapture_)` branch, so nothing capture-related is allocated or
  // encoded in a flag-off run. Mutable because the const end-of-step hooks
  // update its host bookkeeping while encoding.
  mutable std::optional<Qwen4MtpCaptureState> dmtpCapture_;
  // Explicitly checkpoint-provisioned DMTP runner/runtime scratch. Absent in
  // capture-only mode and always absent when RICHENGINE_DMTP is off.
  mutable std::unique_ptr<Qwen4DmtpExecution> dmtpExecution_;
  // The lanes' first verify positions and their block counts, which
  // commitState's QSA pending commit reads (upstream verifyPositions).
  mutable std::array<uint32_t, ExecutionLimits::maximumBatchWidth>
      verifyFirstPositions_{};
  mutable std::array<uint32_t, ExecutionLimits::maximumBatchWidth>
      verifyBlockCounts_{};
  mutable uint32_t verifyLanes_ = 0;
  mutable uint32_t verifyStride_ = 0;
  mutable uint32_t verifyIndexLayerBytes_ = 0;
  // The streamed MoE arena's stage counter: each stage() call takes a fresh
  // load number so its claims may evict the previous call's slots.
  mutable uint64_t expertStreamLoad_ = 0;
  // Whether onVerifyInput staged this verify's streamed PLE rows; the PLE
  // gather consumes it, so a step that never staged (a tree batch) fails.
  mutable bool verifyPleStaged_ = false;
  // RICHENGINE_QSA_INDEX_SHARE (IndexCache): the block lists the last
  // selecting full-attention layer wrote, which the share interval's
  // non-selecting layers reuse. The buffers stay valid because a shared
  // layer never overwrites them.
  mutable ops::AttentionBlocks sharedVerifyBlocks_{};
  mutable std::vector<ops::AttentionBlocks> sharedPrefillBlocks_;
  mutable bool sharedQsaBlocksValid_ = false;
};

std::unique_ptr<TargetLayerEncoder>
makeQwen4LayerEncoder(const TargetModel &model) {
  return std::make_unique<Qwen4LayerEncoder>(model);
}

// The products stay below 2^63 (the multipliers are bounded by the
// vocabulary), so the unsigned hash equals the reference's signed one.
void qwen4ExpPleRows(const Qwen4ExpWeights &weights, uint64_t position,
                     std::span<const uint32_t> tokens,
                     std::span<const uint32_t> history, uint32_t *out) {
  const TargetLayout &layout = weights.layout;
  const Qwen4PleHash &hash = weights.pleHash;
  const uint32_t eos = weights.pleEosToken;
  if (history.size() < position)
    throw std::logic_error(
        "qwen4exp PLE history is shorter than its position");
  const auto token = [&](uint64_t at) {
    return at >= position ? tokens[at - position] : history[at];
  };
  for (uint32_t row = 0; row < tokens.size(); ++row) {
    std::array<uint64_t, kQwen4PleMaxNgram> context{tokens[row]};
    bool cut = false;
    // The sequence's start cuts the window as an EOS does.
    for (uint32_t back = 1; back < layout.pleNgram; ++back) {
      cut = cut || position + row < back || token(position + row - back) == eos;
      context[back] = cut ? eos : token(position + row - back);
    }
    uint32_t *rowHeads = out + uint64_t{row} * layout.pleHeads();
    for (uint32_t gram = 2; gram <= layout.pleNgram; ++gram) {
      uint64_t mixed = context[0] * hash.multipliers[0];
      for (uint32_t j = 1; j < gram; ++j)
        mixed ^= context[j] * hash.multipliers[j];
      for (uint32_t g = 0; g < layout.pleHeadsPerNgram; ++g) {
        const uint32_t head =
            (gram - 2) * layout.pleHeadsPerNgram + g;
        rowHeads[head] = static_cast<uint32_t>(
            mixed % hash.headVocabularies[head] + hash.headOffsets[head]);
      }
    }
  }
}

// The CPU twin of ngram_embedding_hash (kernels/decode/
// ngram_embedding.metal), which the resident table's verify still runs on
// the GPU: `before` holds each lane's pleNgram - 1 tokens before its first
// row, nearest first, kQwen4PleNoToken where the request has none.
void qwen4ExpVerifyPleIds(const Qwen4ExpWeights &weights, uint32_t lanes,
                          uint32_t rowStride,
                          std::span<const uint32_t> tokens,
                          std::span<const uint32_t> priors, uint32_t *out) {
  const TargetLayout &layout = weights.layout;
  const Qwen4PleHash &hash = weights.pleHash;
  const uint32_t eos = weights.pleEosToken;
  const uint32_t heads = layout.pleHeads();
  const uint32_t priorsPerLane = layout.pleNgram - 1;
  if (!lanes || !rowStride ||
      tokens.size() != uint64_t{lanes} * rowStride ||
      priors.size() != uint64_t{lanes} * priorsPerLane)
    throw std::invalid_argument("invalid qwen4exp verify PLE inputs");
  for (uint32_t index = 0; index < lanes * rowStride; ++index) {
    const uint32_t lane = index / rowStride;
    const uint32_t r = index % rowStride;
    std::array<uint64_t, kQwen4PleMaxNgram> context{tokens[index]};
    bool cut = false;
    for (uint32_t back = 1; back < layout.pleNgram; ++back) {
      const uint32_t previous =
          back <= r ? tokens[index - back]
                    : priors[uint64_t{lane} * priorsPerLane + (back - r - 1)];
      cut = cut || previous == kQwen4PleNoToken || previous == eos;
      context[back] = cut ? eos : previous;
    }
    uint32_t *rowHeads = out + uint64_t{index} * heads;
    for (uint32_t gram = 2; gram <= layout.pleNgram; ++gram) {
      uint64_t mixed = context[0] * hash.multipliers[0];
      for (uint32_t j = 1; j < gram; ++j)
        mixed ^= context[j] * hash.multipliers[j];
      for (uint32_t g = 0; g < layout.pleHeadsPerNgram; ++g) {
        const uint32_t head = (gram - 2) * layout.pleHeadsPerNgram + g;
        rowHeads[head] = static_cast<uint32_t>(
            mixed % hash.headVocabularies[head] + hash.headOffsets[head]);
      }
    }
  }
}

} // namespace richengine::model
