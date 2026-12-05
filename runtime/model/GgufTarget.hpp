#pragma once

// Source adapter for a target GGUF: its images are written into memory and
// read like packaged weights.

#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "model/GgufFile.hpp"
#include "model/GgufImage.hpp"
#include "model/SparseRowStore.hpp"
#include "model/WeightStore.hpp"
#include "model/TargetLayout.hpp"
#include "model/WeightImages.hpp"

namespace richengine::model {

// The one .gguf in a target directory, or every part of one split GGUF in
// split order (NAME-00001-of-0000N.gguf ... NAME-0000N-of-0000N.gguf).
[[nodiscard]] std::vector<std::filesystem::path> findTargetGgufs(const std::filesystem::path &directory);
// The single target GGUF path. Kept for single-file callers and tests;
// split targets use findTargetGgufs.
[[nodiscard]] std::filesystem::path findTargetGguf(const std::filesystem::path &directory);

struct GgufPleTableRows final {
  std::shared_ptr<const WeightSource> source;
  SparseRowTable rows;
  uint64_t planeBytes = 0;
  uint32_t format = 0;
  WeightFileRecord record;
};

class GgufTargetLoader final {
public:
  // Plans every image from the GGUF's metadata once.
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &path,
                   const gguf::TargetGeometry &geometry);
  // The same from every part of one split GGUF, in split order.
  GgufTargetLoader(metal::MetalBackend &backend, WeightImages &images,
                   const std::vector<std::filesystem::path> &paths, const gguf::TargetGeometry &geometry);
  GgufTargetLoader(const GgufTargetLoader &) = delete;
  GgufTargetLoader &operator=(const GgufTargetLoader &) = delete;

  [[nodiscard]] WeightImages &weightImages() noexcept { return images_; }
  [[nodiscard]] WeightFile layer(uint32_t index);
  // Bolt expert-stream mode: generates/reuses the layer's sidecar and
  // returns its path. Throws for a loader not planned with streamExperts.
  [[nodiscard]] std::filesystem::path ensureExpertStream(uint32_t index);
  [[nodiscard]] uint64_t sourceBytes() const;
  [[nodiscard]] bool streamsExperts() const noexcept;
  [[nodiscard]] WeightFile head();
  [[nodiscard]] WeightFile embedding();
  // qwen4exp's PLE table image, or its source rows for streaming.
  [[nodiscard]] WeightFile pleTable();
  // Whether the GGUF itself embeds the declared NextN block. A qwen4exp
  // variant can carry that block only in a sidecar mtp-*.gguf instead.
  [[nodiscard]] bool hasMtp() const;
  // The maxwell-moe/qwen4exp MTP block's image ("mtp.bin"), planned on
  // demand — it is not part of the target's layer/head/embedding images.
  [[nodiscard]] WeightFile mtp();
  // The input rotation of a Prism ML GGUF, which planImages checked names
  // every quantized tensor of the target and its token table.
  [[nodiscard]] const std::optional<GgufRotation> &rotation() const noexcept { return rotation_; }
  [[nodiscard]] std::vector<double> numericArray(std::string_view key) const;
  [[nodiscard]] std::optional<uint64_t> unsignedValue(std::string_view key) const;
  [[nodiscard]] GgufPleTableRows pleTableRows() const;

private:
  // The GGUF and its images, which their writers share.
  struct Planned {
    explicit Planned(const std::vector<std::filesystem::path> &paths) : source(open(paths)) {}
    std::vector<std::unique_ptr<WeightSource>> owned;
    WeightSource &source;
    [[nodiscard]] std::vector<WeightSource *> parts() const {
      std::vector<WeightSource *> result;
      result.reserve(owned.size());
      for (const auto &source : owned) result.push_back(source.get());
      return result;
    }

    WeightSource &open(const std::vector<std::filesystem::path> &paths) {
      if (paths.empty()) throw GgufError("target directory holds no GGUF");
      owned.reserve(paths.size());
      for (const std::filesystem::path &path : paths) owned.push_back(std::make_unique<WeightSource>(path));
      return *owned.front();
    }
    gguf::TargetGeometry geometry;
    std::vector<gguf::Image> images;     // layers, head, embedding
    std::vector<gguf::Image> fullImages; // resident plans for sidecar generation
  };
  [[nodiscard]] WeightFile open(size_t index);

  metal::MetalBackend &backend_;
  WeightImages &images_;
  std::shared_ptr<Planned> planned_;
  std::optional<GgufRotation> rotation_;
};

// The single .gguf in a draft directory, or the empty path when the
// directory is absent or holds none: the mtp-*.gguf sidecar an
// installation links for a qwen4exp target whose GGUF ships no embedded
// NextN block.
[[nodiscard]] std::filesystem::path findMtpSidecarGguf(const std::filesystem::path &directory);
// The MTP block's image ("mtp.bin") planned from a sidecar GGUF, for the
// variants whose target GGUF lacks the embedded block. The source stays
// open through the image writer it captures.
[[nodiscard]] WeightFile loadGgufMtpSidecarImage(metal::MetalBackend &backend, WeightImages &images,
                                                 const std::filesystem::path &path,
                                                 const gguf::TargetGeometry &geometry);

// The GGUF geometry of a target: the dense ("llama"), Granite ("granite"),
// LFM2 ("lfm2") and LFM2-MoE ("lfm2moe") targets' metadata schema, or the
// hybrid qwen35 one. A packed-only layout — Gemma 4, DiffusionGemma — has
// no GGUF image plan and throws: the packed files only.
[[nodiscard]] gguf::TargetGeometry ggufTargetGeometry(const TargetLayout &layout);

} // namespace richengine::model
