#pragma once

// Bolt's GGUF expert-stream sidecars. A sidecar holds the engine-native
// planes of one layer's routed up/down experts in the packed-expert region
// order the streamed MoE kernels and ExpertArena already use. The gate
// projection's three regions are empty: latent MoE is genuinely
// two-projection.

#include "model/PackedExpertStore.hpp"
#include "model/WeightSource.hpp"

#include <filesystem>
#include <memory>

namespace richengine {
namespace metal {
class MetalBackend;
}
namespace model {
namespace gguf {
struct Image;
}

// Version 2 sidecars store only the valid rows/columns of qwen4exp's
// zero-padded experts, plus any boundary quant unit a logical width cuts
// through. `regions` below are the compact on-disk ranges; the expanded
// table still describes the padded slices ExpertArena expects.
struct GgufExpertStreamCompaction final {
  bool enabled = false;
  uint32_t validExpertWidth = 0;
  uint64_t expandedFileBytes = 0;
  std::array<uint32_t, kPackedExpertProjections> formats{};
  std::array<PackedExpertRegion, kPackedExpertRegions> regions{};
};

struct GgufExpertStreamFile final {
  std::shared_ptr<const WeightSource> source;
  PackedExpertTable table;
  uint32_t layer = 0;
  uint32_t experts = 0;
  uint32_t expertWidth = 0;
  uint32_t latentSize = 0;
  GgufExpertStreamCompaction compaction;
};

// The sidecar path of one layer beneath the model's `.packed` directory.
[[nodiscard]] std::filesystem::path
ggufExpertStreamPath(const std::filesystem::path &ggufPath, uint32_t layer);

// Reads and validates a complete sidecar. Throws GgufError when absent or
// inconsistent; sourceBytes must match the GGUF blob the sidecar was made
// from. The returned table's region offsets are absolute file offsets.
[[nodiscard]] GgufExpertStreamFile
openGgufExpertStream(const std::filesystem::path &path, uint32_t layer,
                     uint64_t sourceBytes);

// A logical reader of a compacted sidecar. It accepts the expanded padded
// offsets PackedExpertStore uses. Whole-slice reads normally expand through
// a thread-local bounce buffer. Two opt-in direct paths remove that bounce:
// RICHENGINE_QWEN4_EXPERT_COMPACT_INPLACE=1 reads compact bytes into the
// destination and moves their segments backwards in place, while
// RICHENGINE_QWEN4_EXPERT_COMPACT_SCATTER=1 positional-scatter-reads every
// compact segment straight to its final expanded offset and then zeroes only
// the padding holes. Scatter takes precedence when both are enabled.
// RICHENGINE_QWEN4_EXPERT_COMPACT_TRACE=1 periodically reports cumulative
// read/copy/zero time and byte splits for these modes. New sidecars compact
// padding by default; RICHENGINE_QWEN4_EXPERT_COMPACT=0 regenerates them in
// uncompressed version-2 form for the padded-storage baseline. Readers of an
// uncompacted sidecar pass through unchanged.
[[nodiscard]] std::unique_ptr<RowReader>
openGgufExpertStreamReader(const GgufExpertStreamFile &file);

// Writes the layer's sidecar atomically from a fully resident image plan.
// The temporary full image is repacked through the normal GGUF preparation
// pipeline, then discarded; only its routed expert planes are copied. An
// existing valid sidecar is reused. Throws GgufError on failure.
void ensureGgufExpertStream(metal::MetalBackend &backend,
                            const WeightSource &source,
                            const gguf::Image &fullLayerPlan,
                            const std::filesystem::path &path,
                            uint32_t layer, uint64_t sourceBytes = 0);

} // namespace model
} // namespace richengine
