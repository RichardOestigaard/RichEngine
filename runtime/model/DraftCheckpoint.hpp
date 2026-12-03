#pragma once

#include "model/AffinePreparation.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightSource.hpp"

#include <filesystem>
#include <memory>
#include <string_view>
#include <vector>

namespace richengine::model {

struct DFlashDraftLayout;

namespace affine {
struct PlannedCheckpoint;
}

// A draft checkpoint as its repository releases it — config.json and BF16
// safetensors — planned into the packed draft files of a RichEngine
// package. One loader serves every draft kind: the layout's kind selects
// the image plan (the per-kind tensor maps below, which are the data this
// consolidation keeps), and the loader's file accessors are uniform.
// Every projection quantizes to affine Q4 as those drafts were — or, for a
// layout off every quantized tile, writes exact float segments — every
// other tensor copies as stored. The checkpoint is planned once; each
// file is written into memory when it is opened.
class DraftCheckpointLoader final {
public:
  DraftCheckpointLoader(WeightImages &images,
                        const std::filesystem::path &directory,
                        const DFlashDraftLayout &layout);
  ~DraftCheckpointLoader();
  // The layered kinds' files: layer i at index i, model.bin last.
  [[nodiscard]] WeightFile layer(uint32_t index);
  [[nodiscard]] WeightFile model();
  // The single-file kinds' one image (the nemotron MTP block's mtp.bin).
  [[nodiscard]] WeightFile mtp();
  // The image memory the files load into: the DSpark float-repack restore
  // hook installs on it.
  [[nodiscard]] WeightImages &images() noexcept { return images_; }
  // Direct source-tensor lookup for tiny optional tensors that are not part
  // of a packed draft image (the DMTP row-1 conditioner). Null when absent.
  [[nodiscard]] const SourceTensor *findSourceTensor(std::string_view name) const;

private:
  WeightImages &images_;
  std::shared_ptr<affine::PlannedCheckpoint> planned_;
};

// The per-kind image plans — the tensor maps the loader walks. A layered
// plan is the layers then model.bin; the nemotron MTP plan is mtp.bin
// alone.
[[nodiscard]] std::vector<affine::Image> draftCheckpointImages(const DFlashDraftLayout &layout);
[[nodiscard]] std::vector<affine::Image> dflashV1DraftCheckpointImages(const DFlashDraftLayout &layout);
[[nodiscard]] std::vector<affine::Image> dsparkDraftCheckpointImages(const DFlashDraftLayout &layout);
[[nodiscard]] std::vector<affine::Image> dsplineDraftCheckpointImages(const DFlashDraftLayout &layout);
[[nodiscard]] std::vector<affine::Image> nemotronMtpDraftCheckpointImages(const DFlashDraftLayout &layout);

} // namespace richengine::model
