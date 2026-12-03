#pragma once

#include "model/ane/DSparkCoreAi.hpp"
#include "model/ane/DSparkMemory.hpp"
#include "model/ane/DSparkShadows.hpp"
#include "ops/DraftAttention.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>

namespace richengine::model::ane {

// Runtime owner of one fixed-shape ANE DSpark backbone: artifact contract,
// activation tensors, shadow rings and the asynchronous CoreAI transport.
// It deliberately does not choose policy or schedule adoption; RuntimeImpl
// remains responsible for fallback and target-verified proposal ownership.
class DSparkBackbone final {
public:
  DSparkBackbone(metal::MetalBackend &backend,
                 std::shared_ptr<StateAllocationTracker> tracker,
                 const DSparkGeometry &geometry,
                 const std::filesystem::path &artifact,
                 const metal::SharedEvent &event);
  DSparkBackbone(const DSparkBackbone &) = delete;
  DSparkBackbone &operator=(const DSparkBackbone &) = delete;
  ~DSparkBackbone();

  [[nodiscard]] const DSparkGeometry &geometry() const noexcept {
    return geometry_;
  }
  [[nodiscard]] DSparkMemory &memory() noexcept { return memory_; }
  [[nodiscard]] DSparkShadows &shadows() noexcept { return shadows_; }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;

  // Converts the ordinary GPU draft decode inputs into this backbone's fp16
  // tensors. See ops::DraftAttention::addAneInputConversion.
  void addInputConversion(metal::CommandGraph &graph,
                          metal::MetalBuffer sourceEmbedded,
                          metal::MetalBuffer sourceRopeCos,
                          metal::MetalBuffer sourceRopeSin,
                          ops::DraftAttentionShape shape, uint32_t lanes,
                          uint32_t queryRows,
                          std::span<const uint32_t> cacheLengths,
                          const metal::MetalBuffer &devicePack = {});

  // Queues one fixed-shape backbone evaluation. The transport copies the
  // buffer handles and report, so the caller need not keep the evaluation
  // object itself alive.
  void enqueue(const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
               DSparkTransport::Report report);
  void close();

private:
  DSparkGeometry geometry_;
  DSparkMemory memory_;
  DSparkShadows shadows_;
  DSparkCoreAi transport_;
};

// Reads `<artifact>.anedspark.json` without imposing runtime geometry.
[[nodiscard]] DSparkArtifactContract readDSparkArtifactContract(
    const std::filesystem::path &artifact);

// Reads and validates `<artifact>.anedspark.json` against `expected`.
// Throws std::runtime_error with every contract mismatch.
[[nodiscard]] DSparkArtifactContract loadDSparkArtifactContract(
    const std::filesystem::path &artifact, const DSparkGeometry &expected);

} // namespace richengine::model::ane
