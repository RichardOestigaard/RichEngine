#include "ModelFactory.hpp"
#include "model/AffineTarget.hpp"
#include "model/AffineToBlock.hpp"
#include "model/Dense.hpp"
#include "model/NullDraft.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/GgufTarget.hpp"
#include "model/LiLiCorrGgufDraft.hpp"
#include "model/MaxwellMtpDraft.hpp"
#include "model/NemotronMtpDraft.hpp"
#include "model/NemotronStreaming.hpp"
#include "model/ModelRegistry.hpp"
#include "model/OqTarget.hpp"
#include "model/Qwen4Exp.hpp"
#include "model/Qwen4MtpDraft.hpp"
#include "model/TargetLoader.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace richengine::model {

void requireCompatibleModelPackage(const ModelPackage &package) {
  const DFlashDraftLayout &draftLayout =
      std::visit([](const auto &weights) -> const DFlashDraftLayout & {
        return weights.layout;
      }, package.draft);
  const TargetLayout &targetLayout = std::visit(
      [](const TargetModelWeights &weights) -> const TargetLayout & {
        return weights.layout;
      },
      package.target);
  if (!package.descriptor.valid() ||
      package.descriptor.draft != draftLayout ||
      package.descriptor.target != targetLayout ||
      targetLayout.vocabularySize != draftLayout.vocabularySize) {
    throw std::invalid_argument(
        "target and draft model interfaces are incompatible");
  }
}

namespace {

// The registry lookup the per-layout overload set was: the family's
// registered load*Weights entry, keyed on TargetLayout::arch.
TargetWeights readTarget(metal::MetalBackend &backend,
                         const TargetLayout &layout,
                         const TargetFiles &files) {
  const auto *arch = findTargetArch(layout.arch);
  if (!arch)
    throw std::invalid_argument("unknown target architecture " +
                                std::string(layout.arch));
  return arch->loadTarget(backend, layout, files);
}

template <class Image> uint64_t imageBytes(const std::vector<Image> &images) {
  uint64_t total = 0;
  for (const Image &image : images) total += image.bytes;
  return total;
}

} // namespace

ModelPackage loadModelPackage(metal::MetalBackend &backend,
                              const std::filesystem::path &root,
                              const ModelDescriptor &descriptor,
                              bool preferBlockWeights) {
  ModelPackage result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written:
  // the vision tower's and the draft's here, the target's by its loader.
  const auto vision = planVisionLoader(root, result.descriptor);
  const bool nullDraft = result.descriptor.draft.kind == DraftKind::Null;
  const bool dflashV1Draft = result.descriptor.draft.kind == DraftKind::DFlashV1;
  const bool dsparkDraft = result.descriptor.draft.kind == DraftKind::DSpark;
  const bool dspineDraft = result.descriptor.draft.kind == DraftKind::DSpline;
  const bool lilicorrDraft = result.descriptor.draft.kind == DraftKind::LiLiCorr;
  const bool mtpDraft = result.descriptor.draft.kind == DraftKind::Mtp;
  bool embeddedMtpMissing = false;
  // Maxwell's MTP reads its block out of the target GGUF; nemotron's is a
  // checkpoint dir like the other drafts.
  const bool nemotronMtpDraft =
      mtpDraft && (result.descriptor.target.arch == "nemotron" ||
                   result.descriptor.target.arch == "nemotron_h_moe");
  std::optional<WeightFile> mtpImage;
  uint64_t mtpBaseline = 0;
  // One loader for every checkpoint kind; the layout's kind picks its
  // image plan inside.
  std::optional<DraftCheckpointLoader> draft;
  if (result.descriptor.draftFromCheckpoint() && !nullDraft && !lilicorrDraft &&
      !(mtpDraft && !nemotronMtpDraft))
    draft.emplace(images, root / "draft", result.descriptor.draft);
  // The kernel layout the target's weights loaded in, for /status.
  bool targetBlock = false;
  const TargetLayout &layout = result.descriptor.target;
  const std::filesystem::path directory = root / "target";
  switch (result.descriptor.targetSource) {
  case TargetSource::Packed:
    result.target = readTarget(backend, layout,
                               PackedTargetFiles{images, directory, layout,
                                                 result.descriptor.packedTiledEmbedding});
    break;
  case TargetSource::Mlx:
    // A packed-only layout declares it (TargetLayout::packedOnly); the
    // affine and GGUF planners have no tensor map for it.
    if (layout.packedOnly)
      throw std::invalid_argument(
          "this target loads from packed files only");
    // An oQ (oMLX mixed-precision) checkpoint plans into the block
    // weight layout instead of the affine tiles; the probe reads only
    // its config.json.
    if (oqCheckpoint(directory)) {
      OqTargetLoader loader(images, directory, layout);
      targetBlock = true;
      result.target = readTarget(backend, layout, std::ref(loader));
    } else if (layout.mlxBlockWeights) {
      // A block-capable MLX target tries the AF4 conversion under the
      // explicit layout preference, then falls back to its affine tiles when
      // a section has no block form. The registered family loader reads either
      // plan: TargetLoader.hpp selects the format the loader converted to.
      if (preferBlockWeights) {
        try {
          AffineTargetLoader loader(images, directory, layout, true);
          result.target = readTarget(backend, layout, std::ref(loader));
          targetBlock = true;
        } catch (const WeightStoreError &) {
        }
      }
      if (!targetBlock) {
        AffineTargetLoader loader(images, directory, layout);
        result.target = readTarget(backend, layout, std::ref(loader));
      }
    } else {
      AffineTargetLoader loader(images, directory, layout);
      result.target = readTarget(backend, layout, std::ref(loader));
    }
    break;
  case TargetSource::Gguf:
    // ggufTargetGeometry throws for a layout without a GGUF image plan —
    // the packed-only ones (Gemma 4) named in its message.
    {
      gguf::TargetGeometry ggufGeometry = ggufTargetGeometry(layout);
      // Bolt defaults to its measured offload40 SSD expert streaming when
      // physical memory permits. RICHENGINE_EXPERT_OFFLOAD remains the
      // explicit override, including zero for the fully resident GGUF path.
      if (nemotronExpertOffloadFraction(layout) > 0.0F)
        ggufGeometry.streamExperts = true;
      if (layout.ggufArch == "qwen4exp")
        ggufGeometry.streamExperts = qwen4ExpertStreamingEnabled(layout);
      GgufTargetLoader loader(backend, images, findTargetGgufs(directory),
                              ggufGeometry);
      // A qwen4exp variant whose GGUF ships no embedded NextN block can
      // still bind the MTP draft when the installation linked the
      // publisher's mtp-*.gguf sidecar into draft/; the block keeps the
      // trunk's blk.<layers> numbering there, so the same image plan reads
      // it. The embedded block stays preferred where both exist.
      std::filesystem::path mtpSidecar;
      if (mtpDraft && !nemotronMtpDraft &&
          result.descriptor.target.arch == "qwen4exp" && !loader.hasMtp()) {
        mtpSidecar = findMtpSidecarGguf(root / "draft");
        if (mtpSidecar.empty()) {
          embeddedMtpMissing = true;
          result.descriptor.draft.kind = DraftKind::Null;
          result.descriptor.stateLayout.draft =
              result.descriptor.draft.stateLayout();
          std::fprintf(stderr,
                       "warning: qwen4exp GGUF has no embedded NextN MTP block; "
                       "the MTP draft is unavailable for this variant, so the "
                       "Null draft and n-gram predraft are active\n");
        }
      }
      targetBlock = true;
      result.target = readTarget(backend, layout, std::ref(loader));
      // The MTP draft's weights are sections of the same GGUF's mtp.bin
      // image — open it while the loader lives. Nemotron's MTP block is a
      // checkpoint dir like the other drafts, not a target-GGUF section.
      if (mtpDraft && !nemotronMtpDraft && !embeddedMtpMissing) {
        // Capture the baseline before the image's buffer allocates — the
        // draft weights' sections are views of it, so their own delta is
        // zero.
        mtpBaseline = backend.memoryStats().allocatedBytes;
        if (mtpSidecar.empty()) {
          mtpImage = loader.mtp();
        } else {
          std::fprintf(stderr,
                       "qwen4exp MTP draft: using the sidecar %s (the target "
                       "GGUF ships no embedded NextN block)\n",
                       mtpSidecar.filename().c_str());
          mtpImage = loadGgufMtpSidecarImage(backend, images, mtpSidecar,
                                             ggufGeometry);
        }
      }
    }
    break;
  default:
    throw std::invalid_argument("unknown target source");
  }
  result.weightLayout =
      targetBlock ? ops::WeightLayout::Block32 : ops::WeightLayout::Affine64;
  // RICHENGINE_NO_DRAFT (presence, diagnostic): serve the target without any
  // speculation, whatever draft the package selected. Bisects verify/rollback
  // corruption from plain decode-state corruption.
  if (std::getenv("RICHENGINE_NO_DRAFT")) {
    result.draft = NullDraftWeights{result.descriptor.draft, {}, 1};
  } else if (nullDraft || embeddedMtpMissing) {
    result.draft = NullDraftWeights{result.descriptor.draft, {}, 0};
  } else if (dflashV1Draft) {
    result.draft = loadDFlashV1DraftWeights(
        backend,
        draft
            ? DFlashV1DraftFiles(std::ref(*draft))
            : DFlashV1DraftFiles(PackedDFlashV1DraftFiles{images, root / "draft", result.descriptor.draft}),
        result.descriptor.draft);
  } else if (dsparkDraft) {
    result.draft = loadDSparkDraftWeights(
        backend,
        draft
            ? DSparkDraftFiles(std::ref(*draft))
            : DSparkDraftFiles(PackedDSparkDraftFiles{images, root / "draft", result.descriptor.draft}),
        result.descriptor.draft);
  } else if (dspineDraft) {
    // The serial refinement's tables need the shared vocabulary head; the
    // target's weights loaded above carry it whichever arch served.
    const ops::Projection &head = std::visit(
        [](const auto &weights) -> const ops::Projection & {
          return weights.logitsProjection;
        },
        result.target);
    result.draft = loadDSplineDraftWeights(
        backend,
        draft
            ? DSplineDraftFiles(std::ref(*draft))
            : DSplineDraftFiles(PackedDSplineDraftFiles{images, root / "draft", result.descriptor.draft}),
        result.descriptor.draft, &head);
  } else if (lilicorrDraft) {
    result.draft = loadLiLiCorrGgufDraftWeights(
        backend, images, root / "draft", result.descriptor.draft);
  } else if (mtpDraft && !embeddedMtpMissing) {
    if (nemotronMtpDraft) {
      result.draft = loadNemotronMtpDraftWeights(
          backend,
          draft
              ? NemotronMtpDraftFiles(std::ref(*draft))
              : NemotronMtpDraftFiles(
                    PackedNemotronMtpFiles{images, root / "draft",
                                           result.descriptor.draft}),
          result.descriptor.draft,
          std::get<TargetModelWeights>(result.target));
    } else {
      if (!mtpImage)
        throw std::invalid_argument(
            "the GGUF MTP draft requires a GGUF target");
      if (result.descriptor.target.arch == "qwen4exp")
        result.draft = loadQwen4MtpDraftWeights(
            backend, result.descriptor.draft, std::move(*mtpImage),
            std::get<Qwen4ExpWeights>(result.target), mtpBaseline);
      else
        result.draft = loadMaxwellMtpDraftWeights(
            backend, result.descriptor.draft, std::move(*mtpImage),
            std::get<MaxwellMoeWeights>(result.target), mtpBaseline);
    }
  } else {
    result.draft = loadDFlashDraftWeights(
        backend,
        draft ? DraftFiles(std::ref(*draft))
              : DraftFiles(PackedDraftFiles{images, root / "draft", result.descriptor.draft}),
        result.descriptor.draft);
  }
  result.vision = loadVisionWeights(backend, images, root, result.descriptor, vision);
  // The audio encoder binds its own sections of the same shared mmproj.
  result.audio = loadAudioWeights(backend, images, root, result.descriptor);
  // As does the speech decoder (its a.gen.* sections), decoded host-side.
  result.speech = loadSpeechWeights(backend, images, root, result.descriptor);

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  const std::span<const WeightFileRecord> draftFiles = std::visit(
      [](const auto &weights) { return std::span<const WeightFileRecord>(weights.files); },
      result.draft);
  records.insert(records.end(), draftFiles.begin(), draftFiles.end());
  const std::span<const WeightFileRecord> visionFiles = result.visionFiles();
  records.insert(records.end(), visionFiles.begin(), visionFiles.end());
  const std::span<const WeightFileRecord> audioFiles = result.audioFiles();
  records.insert(records.end(), audioFiles.begin(), audioFiles.end());
  const std::span<const WeightFileRecord> speechFiles = result.speechFiles();
  records.insert(records.end(), speechFiles.begin(), speechFiles.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  requireCompatibleModelPackage(result);
  return result;
}

VisionLoaderPlan planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (descriptor.visionSource != VisionSource::Mlx && descriptor.visionSource != VisionSource::Gguf)
    return std::monostate{};
  if (descriptor.visionTower == VisionTower::Lfm3Vl)
    return std::make_unique<LfmVisionLoader>(root / "vision", descriptor.lfmVision);
  if (descriptor.visionTower == VisionTower::NemotronOmni)
    return std::make_unique<NemotronVisionLoader>(root / "vision", descriptor.nemotronVision);
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

VisionWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                const std::filesystem::path &root, const ModelDescriptor &descriptor,
                                const VisionLoaderPlan &loader) {
  if (const auto *qwen = std::get_if<std::unique_ptr<VisionLoader>>(&loader))
    return loadQwenVisionWeights(backend, images, **qwen);
  if (const auto *lfm = std::get_if<std::unique_ptr<LfmVisionLoader>>(&loader))
    return loadLfmVisionWeights(backend, images, **lfm);
  if (const auto *nemotron = std::get_if<std::unique_ptr<NemotronVisionLoader>>(&loader))
    return loadNemotronVisionWeights(backend, images, **nemotron);
  if (descriptor.visionSource == VisionSource::Packed)
    return loadQwenVisionWeights(backend, images, root / "vision", descriptor.vision);
  return QwenVisionWeights{};
}

AudioWeights loadAudioWeights(metal::MetalBackend &backend, WeightImages &images,
                              const std::filesystem::path &root,
                              const ModelDescriptor &descriptor) {
  if (descriptor.audioSource != AudioSource::Gguf)
    return std::monostate{};
  // The encoder and the vision tower share the omni mmproj file; each
  // loader binds only the tensors it names.
  LfmAudioLoader loader(root / "vision", descriptor.lfmAudio);
  return loadLfmAudioWeights(backend, images, loader);
}

std::optional<LfmSpeechModel>
loadSpeechWeights(metal::MetalBackend &backend, WeightImages &images,
                  const std::filesystem::path &root,
                  const ModelDescriptor &descriptor) {
  if (descriptor.speechSource != SpeechSource::Gguf)
    return std::nullopt;
  // The decoder and the towers share the omni mmproj file; the loader
  // binds only the a.gen.* tensors it names and validates their metadata.
  LfmGenLoader loader(root / "vision");
  return loadLfmSpeechWeights(backend, images, loader);
}

// The GGUF geometry the boot's loader plans with: the streaming defaults
// of the target-source branch below, factored so modelWeightBytes budgets
// the same residency the loader produces.
gguf::TargetGeometry ggufBootGeometry(const TargetLayout &layout) {
  gguf::TargetGeometry ggufGeometry = ggufTargetGeometry(layout);
  if (nemotronExpertOffloadFraction(layout) > 0.0F)
    ggufGeometry.streamExperts = true;
  if (layout.ggufArch == "qwen4exp")
    ggufGeometry.streamExperts = qwen4ExpertStreamingEnabled(layout);
  return ggufGeometry;
}

uint64_t modelWeightBytes(const std::filesystem::path &root, const ModelDescriptor &descriptor,
                          bool preferBlockWeights) {
  uint64_t bytes = 0;
  const TargetLayout &layout = descriptor.target;
  if (descriptor.targetSource == TargetSource::Gguf) {
    // A split GGUF's tensors span its parts (qwen4exp's PLE table sits in
    // the last shard): the planner must see the merged inventory, not the
    // first part alone.
    std::vector<std::unique_ptr<WeightSource>> owned;
    std::vector<WeightSource *> parts;
    for (const std::filesystem::path &path : findTargetGgufs(root / "target")) {
      owned.push_back(std::make_unique<WeightSource>(path));
      parts.push_back(owned.back().get());
    }
    const GgufFile file(parts);
    const gguf::TargetGeometry ggufGeometry = ggufBootGeometry(layout);
    const std::vector<gguf::Image> images = gguf::planImages(file, ggufGeometry);
    bytes = imageBytes(images);
    if (layout.ggufArch == "qwen4exp") {
      // The GGUF PLE table always serves from its source rows
      // (Qwen4Exp.cpp: resident GGUF tables are unsupported); its image is
      // index scaffolding, never a resident plane.
      if (!images.empty() && images.back().name == "ple.bin")
        bytes -= std::min(bytes, images.back().bytes);
      if (ggufGeometry.streamExperts) {
        // The streaming execution's own memory: per layer the device arena
        // of expert slots and the host read-through cache, as
        // openGgufExpertSizing reads them.
        const auto streamBytes = [](const char *name, uint64_t fallback) {
          if (const char *value = std::getenv(name)) {
            const uint64_t parsed = std::strtoull(value, nullptr, 10);
            if (parsed) return parsed;
          }
          return fallback;
        };
        const uint64_t perLayer =
            streamBytes("RICHENGINE_QWEN4_EXPERT_ARENA_BYTES", uint64_t{64} << 20) +
            streamBytes("RICHENGINE_QWEN4_EXPERT_CACHE_BYTES", uint64_t{128} << 20);
        bytes += perLayer * layout.layers;
      }
    }
  } else if (descriptor.targetSource == TargetSource::Mlx) {
    const std::filesystem::path directory = root / "target";
    // A packed-only layout never reaches this branch's planners (the
    // loader throws first); it keeps the affine estimate below.
    if (layout.packedOnly) {
      bytes = imageBytes(affineTargetImages(layout));
    } else if (oqCheckpoint(directory)) {
      bytes = oqTargetImageBytes(directory, layout);
    } else {
      if (layout.mlxBlockWeights && preferBlockWeights) {
        // Sections without a block form budget for the affine load the
        // fallback below performs.
        try {
          bytes = imageBytes(
              affine::blockImages(affineTargetImages(layout)));
        } catch (const WeightStoreError &) {
          bytes = imageBytes(affineTargetImages(layout));
        }
      } else {
        bytes = imageBytes(affineTargetImages(layout));
      }
    }
  }
  if (descriptor.draft.kind == DraftKind::LiLiCorr) {
    bytes += liLiCorrGgufDraftImageBytes(root / "draft", descriptor.draft);
  } else if (descriptor.draftFromCheckpoint() &&
      descriptor.draft.kind != DraftKind::Null &&
      descriptor.draft.kind != DraftKind::Mtp) {
    auto draftImagesFor = [&descriptor] {
      return descriptor.draft.kind == DraftKind::DFlashV1
                 ? dflashV1DraftCheckpointImages(descriptor.draft)
                 : descriptor.draft.kind == DraftKind::DSpark
                       ? dsparkDraftCheckpointImages(descriptor.draft)
                 : descriptor.draft.kind == DraftKind::DSpline
                       ? dsplineDraftCheckpointImages(descriptor.draft)
                       : draftCheckpointImages(descriptor.draft);
    };
    if (preferBlockWeights) {
      // Sections without a block form budget for the affine load the
      // loader's fallback performs.
      try {
        bytes += imageBytes(affine::blockImages(draftImagesFor()));
      } catch (const WeightStoreError &) {
        bytes += imageBytes(draftImagesFor());
      }
    } else {
      bytes += imageBytes(draftImagesFor());
    }
  }
  if (descriptor.draft.kind == DraftKind::DSpline) {
    // The serial refinement's persistent tables, built at load for packed
    // and checkpoint drafts alike (buildSerialTables): TSV
    // [vocab × 2·bridgeRank] and TG [vocab × bridgeRank], bf16 both.
    const uint64_t vocab = descriptor.draft.vocabularySize;
    const uint64_t rank = descriptor.draft.bridgeRank;
    bytes += vocab * (3 * rank) * 2;
  }
  if (descriptor.visionSource == VisionSource::Mlx || descriptor.visionSource == VisionSource::Gguf)
    bytes += descriptor.visionTower == VisionTower::Lfm3Vl
                 ? lfmVisionImageBytes(descriptor.lfmVision)
                 : descriptor.visionTower == VisionTower::NemotronOmni
                       ? nemotronVisionImageBytes(descriptor.nemotronVision)
                       : visionImageBytes(descriptor.vision);
  if (descriptor.audioSource == AudioSource::Gguf)
    bytes += lfmAudioImageBytes(descriptor.lfmAudio);
  if (descriptor.speechSource == SpeechSource::Gguf)
    bytes += lfmGenImageBytes();
  for (std::string_view directory : {"target", "draft", "vision"}) {
    if (directory == "vision" && descriptor.visionSource != VisionSource::Packed) continue;
    if (directory == "draft" &&
        (descriptor.draftFromCheckpoint() ||
         descriptor.draft.kind == DraftKind::Null))
      continue;
    if (!std::filesystem::exists(root / directory)) continue;
    if (directory == "target" && descriptor.targetSource != TargetSource::Packed) continue;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(root / directory)) {
      if (!entry.is_regular_file()) continue;
      const uint64_t size = entry.file_size();
      if (size > std::numeric_limits<uint64_t>::max() - bytes) throw std::overflow_error("model weight size overflows");
      bytes += size;
    }
  }
  if (!bytes) throw std::invalid_argument("model package contains no regular files");
  return bytes;
}

} // namespace richengine::model
