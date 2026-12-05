#pragma once

#include "model/ModelFactory.hpp"

#include <cstdint>
#include <memory>

namespace richengine::model {

class Runtime final : public RuntimeModel {
public:
  explicit Runtime(RuntimeContext context);
  ~Runtime() override;
  void checkHealth() override;
  [[nodiscard]] uint32_t statesToActivate() const noexcept override;

  Runtime(const Runtime &) = delete;
  Runtime &operator=(const Runtime &) = delete;

  // Direct native-oracle entry point. Production admission uses
  // begin() and installs its cache-aware plan explicitly.
  void beginColdRequest(const ModelRequest &request, uint32_t stateLane);
  // For the native oracle and backend benchmarks: whether a MoE target's
  // cycles verify every live row of their blocks, as a dense target's do,
  // instead of the rows model::VerifyBudget picks. Those follow the wall
  // times and acceptance of the cycles before, so two runs of one schedule
  // could verify other rows, whose MoE results differ by rounding.
  void verifyEveryRow(bool every) noexcept;
  [[nodiscard]] StateAdmission
  begin(const ModelRequest &request) override;
  void suspend(uint64_t requestId) override;
  [[nodiscard]] StateAdmission
  resume(const ModelRequest &request) override;
  [[nodiscard]] std::unique_ptr<StateRestore> beginRestore(
      uint64_t requestId, uint32_t boundary,
      std::shared_ptr<const CompositeState> state, bool restoreDraft,
      std::function<void()> completion) override;
  void setDraftContextPlan(uint64_t requestId, DraftContextPlan plan) override;
  [[nodiscard]] std::vector<ModelStepResult>
  prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion) override;
  [[nodiscard]] bool prefillSubmitAheadAvailable() const noexcept override;
  [[nodiscard]] bool decodeUsesHostMask(uint64_t requestId) const noexcept override;
  [[nodiscard]] std::vector<ModelStepResult>
  decode(const BatchPlan &plan, std::span<const ModelBatchItem> items);
  [[nodiscard]] std::shared_ptr<const CompositeState>
  snapshot(uint64_t requestId) override;
  [[nodiscard]] uint64_t snapshotBytes() const noexcept override;
  [[nodiscard]] bool canSnapshotToDisk() const noexcept override;
  [[nodiscard]] std::unique_ptr<StateOffload>
  snapshotToDisk(uint64_t requestId, std::function<void()> completion) override;
  [[nodiscard]] uint64_t reclaimIdleState(bool keepLane,
                                          IdleMemory scope) noexcept override;
  [[nodiscard]] std::optional<std::string>
  provideMask(uint64_t requestId, std::span<const uint32_t> words) override;
  void provideForcedTokens(uint64_t requestId,
                           std::span<const uint32_t> tokens) override;
  void corpusAppend(std::span<const uint32_t> tokens, uint64_t session) override;
  [[nodiscard]] bool provideDfa(uint64_t requestId,
                                std::span<const int16_t> table,
                                std::span<const uint8_t> accepting,
                                std::span<const uint8_t> marker,
                                std::span<const uint32_t> eosIds,
                                std::span<const int16_t> costs) override;
  void setVocabulary(std::span<const uint8_t> bytes,
                     std::span<const int32_t> offs,
                     std::span<const uint8_t> specialBits) override;
  void end(uint64_t requestId) override;

  [[nodiscard]] WarmupStepResult warmupPrefill(uint32_t rows) override;
  [[nodiscard]] uint32_t maximumPrefillWarmupRows() const noexcept override;
  [[nodiscard]] WarmupStepResult
  warmupDecodeBatch(uint32_t width) override;
  [[nodiscard]] WarmupStepResult
  warmupCompositeStateRestore() override;
  [[nodiscard]] ModelMemoryActual
  actualRuntimeMemory() const override;

  [[nodiscard]] ModelTelemetry
  telemetry() const noexcept override;
  [[nodiscard]] engine::ElasticMemory *elasticMemory() noexcept override;
  void setAneFfn(ops::FfnSplit *split) override;
  void withPrefillFfn(const PrefillFfnUse &use) override;
  [[nodiscard]] uint32_t draftWindow() const noexcept override;
  [[nodiscard]] uint32_t decodeAdmissionTokens() const noexcept override;

private:
  // The state lane of a resident request; the storage checks that its
  // committed state can be cached.
  [[nodiscard]] uint32_t residentLane(uint64_t requestId);
  void finishRestore(uint64_t requestId, uint32_t boundary, bool restoreDraft);
  void prepareWarmupDecode(uint64_t requestId, uint32_t anchor);
  [[nodiscard]] StateAdmission beginAt(const ModelRequest &request,
                                       uint32_t stateLane);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  prefillAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
               std::function<void()> completion);
  [[nodiscard]] std::unique_ptr<ModelBatchTicket>
  decodeAsync(const BatchPlan &plan, std::span<const ModelBatchItem> items,
              std::function<void()> completion);

  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace richengine::model
