#include "model/Runtime.hpp"
#include "AwakeClock.hpp"
#include "Env.hpp"
#include "model/AnePredictor.hpp"
#include "ModelPolicy.hpp"
#include "model/CompositeStateStorage.hpp"
#include "model/TargetModel.hpp"
#include "model/RuntimeArenas.hpp"
#include "model/MtpPassLimit.hpp"
#include "model/SpeculativeRows.hpp"

#include "engine/memory/ElasticMemory.hpp"
#include "engine/memory/MemoryTelemetry.hpp"
#include "metal/CommandGraph.hpp"
#include "ops/AneFfn.hpp"
#include "ops/Embedding.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PagedKv.hpp"
#include "ops/RoPE.hpp"
#include "ops/RowCopy.hpp"
#include "ops/Sampling.hpp"
#include "ops/Vision.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "model/ExpertArena.hpp"
#include "model/RuntimeImpl.hpp"
#include "model/impl/DiffusionState.hpp"

namespace richengine::model {

// qwen4exp streamed-expert arenas grow under exact demand. They deliberately
// do not implement elastic growth here: waterfill already performs mandatory,
// host-watermarked growth inside stage(). Memory control owns only the
// inverse command-free operation. Round-robin release avoids starving one
// layer while pressure remains.
class ExpertArenaElasticMemory final : public engine::ElasticMemory {
public:
  explicit ExpertArenaElasticMemory(
      std::vector<std::shared_ptr<ExpertArena>> arenas)
      : arenas_(std::move(arenas)) {}

  [[nodiscard]] uint64_t growthBytes() const noexcept override { return 0; }

  uint64_t releaseAboveFloor() override {
    if (arenas_.empty()) return 0;
    for (size_t offset = 0; offset < arenas_.size(); ++offset) {
      const size_t index = (cursor_ + offset) % arenas_.size();
      if (const uint64_t bytes = arenas_[index]->releaseAboveFloor()) {
        cursor_ = (index + 1) % arenas_.size();
        return bytes;
      }
    }
    return 0;
  }

  uint64_t releaseToFloor() override {
    uint64_t released = 0;
    for (const std::shared_ptr<ExpertArena> &arena : arenas_)
      released += arena->releaseToFloor();
    return released;
  }

  metal::AllocationResult
  growTowardCap(const metal::AllocationAdmission &) override {
    return metal::AllocationResult(metal::AllocationFailure::DriverRejected);
  }

  [[nodiscard]] uint64_t shrinkCount() const noexcept override {
    uint64_t count = 0;
    for (const std::shared_ptr<ExpertArena> &arena : arenas_)
      count += arena->waterfillStats().releasedChunks;
    return count;
  }

private:
  std::vector<std::shared_ptr<ExpertArena>> arenas_;
  size_t cursor_ = 0;
};

namespace {

uint64_t memoryCounterDelta(uint64_t now, uint64_t before) noexcept {
  return now >= before ? now - before : 0;
}

// Rotating single-arena scan: a full sweep of every arena's pages costs
// ~15ms/GiB (~220ms at the 15G tier) and must never run synchronously in
// the decode finalize path. One arena per probe cycle bounds the cost to
// a few milliseconds; a complete sweep spans arenas.size() probe cycles.
void sampleArenaPhysicalTelemetry(const ModelPackage &package) noexcept {
  const auto *qwen4 = std::get_if<Qwen4ExpWeights>(&package.target);
  if (!qwen4 || !qwen4->expertStreaming.requested) return;
  const auto &arenas = qwen4->expertStreaming.arenas;
  if (arenas.empty()) return;
  static size_t cursor = 0;
  for (size_t offset = 0; offset < arenas.size(); ++offset) {
    const size_t index = (cursor + offset) % arenas.size();
    if (arenas[index]) {
      static_cast<void>(arenas[index]->physicalStats());
      cursor = (index + 1) % arenas.size();
      return;
    }
  }
}

engine::MemoryResidencySample probeWeightImages(const ModelPackage &package) noexcept {
  engine::MemoryResidencySample total;
  if (!package.images) return total;
  try {
    const std::vector<WeightImages::Contents> images = package.images->contents();
    for (const WeightImages::Contents &image : images) {
      if (image.bytes.empty()) continue;
      const engine::MemoryResidencySample sample = engine::probeMemoryResidency(
          image.bytes.data(), image.bytes.size(), uint64_t{1} << 30);
      total.bytes += sample.bytes;
      total.pages += sample.pages;
      total.incorePages += sample.incorePages;
      total.incoreBytes += sample.incoreBytes;
      total.errors += sample.errors;
    }
  } catch (...) {
    ++total.errors;
  }
  return total;
}

void updateDecodeMemoryTelemetry(const ModelPackage &package, bool emitLine) noexcept {
  struct State final {
    bool initialized = false;
    uint64_t cycle = 0;
    engine::HostVmSnapshot vm;
    engine::ProcessMemorySnapshot process;
    double weightsProbeIncoreRatio = 0.0;
  };
  static std::mutex telemetryMutex;
  static State state;
  try {
    std::lock_guard lock(telemetryMutex);
    const std::optional<engine::HostVmSnapshot> vm =
        engine::queryHostVmSnapshot();
    const std::optional<engine::ProcessMemorySnapshot> process =
        engine::queryProcessMemorySnapshot();
    if (!vm || !process) return;
    ++state.cycle;
    // mincore residency probes are measurement-only and cost real time even
    // with the rotating single-arena scan: they run only when explicitly
    // requested, never as a side effect of the counter/stats streams.
    static const bool physicalProbe = [] {
      const char *value = std::getenv("RICHENGINE_ARENA_PHYSICAL_PROBE");
      return value && *value && std::string_view(value) != "0";
    }();
    if (physicalProbe && (state.cycle - 1) % 32 == 0) {
      const engine::MemoryResidencySample weights = probeWeightImages(package);
      if (weights.valid()) state.weightsProbeIncoreRatio = weights.incoreRatio();
      sampleArenaPhysicalTelemetry(package);
    }
    if (emitLine) {
      const engine::HostVmSnapshot beforeVm = state.vm;
      const engine::ProcessMemorySnapshot beforeProcess = state.process;
      const bool initialized = state.initialized;
      const auto delta = [&](uint64_t engine::HostVmSnapshot::*field) {
        return initialized ? memoryCounterDelta((*vm).*field, beforeVm.*field) : 0;
      };
      const double mib = 1024.0 * 1024.0;
      const double compressedDeltaKiB =
          initialized
              ? (double(process->compressed) - double(beforeProcess.compressed)) /
                    1024.0
              : 0.0;
      fprintf(stderr,
              "decode-memory-stats cycle=%llu dc=%llu dd=%llu dpi=%llu dpo=%llu "
              "dswi=%llu dswo=%llu flt=%llu react=%llu "
              "proc-compressed-mib=%.2f dproc-compressed-kib=%+.1f "
              "compressor-mib=%.2f compressed-held-mib=%.2f wired-mib=%.2f "
              "free-mib=%.2f proc-resident-mib=%.2f proc-footprint-mib=%.2f "
              "weights-probe-incore-ratio=%.4f\n",
              static_cast<unsigned long long>(state.cycle),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::compressions)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::decompressions)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::pageins)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::pageouts)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::swapins)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::swapouts)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::faults)),
              static_cast<unsigned long long>(delta(&engine::HostVmSnapshot::reactivations)),
              double(process->compressed) / mib, compressedDeltaKiB,
              double(vm->compressorPageCount) * double(vm->pageSize) / mib,
              double(vm->totalUncompressedPagesInCompressor) * double(vm->pageSize) / mib,
              double(vm->wireCount) * double(vm->pageSize) / mib,
              double(vm->freeCount) * double(vm->pageSize) / mib,
              double(process->residentSize) / mib,
              double(process->physFootprint) / mib,
              state.weightsProbeIncoreRatio);
    }
    state.vm = *vm;
    state.process = *process;
    state.initialized = true;
  } catch (...) {
  }
}

} // namespace

Runtime::Runtime(RuntimeContext context)
    // A serving process binds one model: install its declared policy before
    // Impl's members read any model knob, so a maker's defaults — not the
    // process environment — drive them.
    : impl_((
          installModelPolicy(context.package.descriptor.tuning),
          std::make_unique<Impl>(context))) {}

Runtime::~Runtime() = default;

Runtime::Impl::Impl(RuntimeContext value)
      : backend(value.backend),
        package(value.package),
        geometry(RuntimeGeometry::from(value.package, value.kvPages.layout().format,
                                       value.kvPages.layout())),
        operators(value.operators),
        kvPages(value.kvPages),
        states(value.stateStorage),
        sampling(geometry.target.vocabularySize,
                 geometry.target.paddedVocabularySize),
        // RICHENGINE_DIFFUSION_AR=1 drops a diffusion package onto the
        // ordinary autoregressive decode path: the trunk is the same
        // Gemma4Moe weights, and the model keeps its AR capability. The
        // canvas machinery (arena, warmup, admission) stays parked.
        diffusion(std::holds_alternative<DiffusionGemmaWeights>(
                      value.package.target) &&
                  !tuning().diffusionAr),
        diffusion_(std::make_unique<DiffusionState>()),
        targetModel(std::visit(
                        [&](const TargetModelWeights &weights) {
                          return TargetModel(weights, geometry.target,
                                            value.backend, operators);
                        },
                        value.package.target)),
        draftModel(makeDraftRuntime(value.package.draft, geometry.draft,
                                    value.backend, operators)),
        aneFfn(value.aneFfn) {
    speechWeights =
        package.speech ? &package.speech->tensors : nullptr;
    if (states.layout() != package.stateLayout() ||
        kvPages.layout() != geometry.target.kvLayout) {
      throw std::invalid_argument(
          "model runtime resources do not match the loaded package");
    }
    // A family that fitted its draft's acceptance curve seeds the verify
    // budget's start and shrink target with it (ModelTuning::verifyPrior);
    // unset families keep the upstream models' kPrior.
    if (geometry.tuning.verifyPrior) {
      VerifyBudget::Acceptance seeded{};
      seeded.slope = geometry.tuning.verifyPrior->slope;
      seeded.intercepts = geometry.tuning.verifyPrior->intercepts;
      verifyBudget_.seedAcceptance(seeded);
    }
    if (const auto *qwen4 =
            std::get_if<Qwen4ExpWeights>(&package.target);
        qwen4 && !qwen4->expertStreaming.arenas.empty())
      expertElasticMemory = std::make_unique<ExpertArenaElasticMemory>(
          qwen4->expertStreaming.arenas);
    prefillArena = std::make_unique<PrefillArena>(backend, geometry, operators);
    decodeArena = std::make_unique<DecodeArena>(backend, geometry, operators);
    penaltyTable = decodeArena->packed(DecodeTensor::PenaltyState, kLaneCount);
    // The folded-commit tape is GDN- and Mamba-2-only: LFM2's conv layers
    // share the state layout but keep the standalone commit. Archs with
    // auxiliary state (qwen4exp's PLE history and QSA pending keys) keep the
    // standalone commit for now: the folded scan's tape replay corrupts the
    // decode state of exactly those models — coherent output requires the
    // commit path. RICHENGINE_GDN_FOLD_AUX (presence) re-enables the tape
    // for them while the fold bug is open.
    if ((geometry.target.gdnLayers || geometry.target.mambaLayers) &&
        (!geometry.target.stateLayout.auxiliaryBytes ||
         std::getenv("RICHENGINE_GDN_FOLD_AUX")) &&
        !std::getenv("RICHENGINE_NO_GDN_FOLD")) {
      const uint64_t layerBytes = gdnTapeLayerBytes();
      gdnTape_ = backend.allocateBuffer(
          uint64_t{kLaneCount} * 2 * geometry.target.stateLayout.layers *
              layerBytes,
          BufferStorage::Shared, "gdn-decode-tape");
    }
    preparePolicyPipelines();
    if (const char *path = tuning().aneMedusa) {
      std::string error;
      aneMedusa_ = AnePredictor::load(path, error);
      if (!aneMedusa_)
        throw std::invalid_argument("RICHENGINE_ANE_MEDUSA: " + error);
      aneLeafTokens_ = backend.allocateBuffer(
          kLaneCount * RICHENGINE_DRAFT_PROPOSAL_TOKENS * sizeof(uint32_t),
          BufferStorage::Shared, "ane-leaf-tokens");
      aneFlag_ = backend.allocateBuffer(sizeof(uint32_t),
                                        BufferStorage::Shared, "ane-flag");
      *static_cast<uint32_t *>(aneFlag_.contents()) = 0xffffffffu;
    }
    if (const char *path = tuning().anePredraft) {
      std::string error;
      anePredraft_ = AnePredictor::load(path, error);
      if (!anePredraft_)
        throw std::invalid_argument("RICHENGINE_ANE_PREDRAFT: " + error);
    }
    if (const char *path = tuning().aneDspark) {
      if (geometry.draft.kind != DraftKind::DSpark)
        throw std::invalid_argument("RICHENGINE_ANE_DSPARK requires a DSpark draft");
      const ane::DSparkGeometry backboneGeometry{
          .lanes = 1,
          .queryRows = geometry.draft.queryRows(),
          .hiddenSize = geometry.draft.hiddenSize,
          .layers = geometry.draft.layers,
          .kvHeads = geometry.draft.kvHeads,
          .queryHeads = geometry.draft.attentionSize /
                        geometry.draft.attentionHeadDimension,
          .headDimension = geometry.draft.attentionHeadDimension,
          .slidingWindow = geometry.draft.draftWindow(),
          .ringModulus = geometry.draft.draftWindow(),
          .proposalLimit = geometry.draft.proposalLimit(),
          .ropeInterleaved = geometry.draft.ropeInterleaved != 0,
      };
      aneDsparkTracker_ = std::make_shared<StateAllocationTracker>();
      aneDsparkHandoff_ = std::make_unique<richengine::ane::Handoff>(
          backend, std::chrono::seconds(4));
      aneDspark_ = std::make_unique<ane::DSparkBackbone>(
          backend, aneDsparkTracker_, backboneGeometry, path,
          aneDsparkHandoff_->event());
    }
  }

Runtime::Impl::~Impl() = default;

void Runtime::checkHealth() { impl_->backend.checkHealth(); }

void Runtime::beginColdRequest(const ModelRequest &request,
                               uint32_t stateLane) {
  if (const StateAdmission admission = beginAt(request, stateLane); !admission.granted()) {
    throw metal::MetalAllocationError(
        std::string("unable to allocate a lane's state: ") +
            metal::allocationFailureName(admission.allocationFailure),
        admission.allocationFailure);
  }
  try {
    setDraftContextPlan(
        request.id,
        planDraftContext(0, static_cast<uint32_t>(request.prompt.size()), {},
                         impl_->geometry.draft.draftWindow()));
  } catch (...) {
    end(request.id);
    throw;
  }
}

StateAdmission Runtime::begin(const ModelRequest &request) {
  Impl::VisionRollback rollback{*impl_, impl_->vision, impl_->audio};
  StateAdmission admission = admitIdleLane(
      impl_->states, [&](uint32_t lane) { return beginAt(request, lane); });
  rollback.committed = admission.granted();
  return admission;
}

void Runtime::suspend(uint64_t requestId) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident || entry.verifyMaskInFlight || entry.gpuMaskInFlight) {
    throw std::logic_error("request cannot be suspended");
  }
  // A speculative draft still in flight reads the lane's rings; it drains
  // before the lane's buffers pool.
  impl_->settleGpuPredraft();
  // The automaton state survives in the host mirror: suspend() reads the
  // GPU slot back before the state lane goes away, resume() rewrites it.
  if (entry.dfa) {
    impl_->readbackDfaState(entry);
    // Its pending forced span stays with the lane it was derived on.
    impl_->clearDfaForced(entry.stateLane);
  }
  impl_->states.releaseLane(entry.stateLane, requestId);
  impl_->pageTableBindings[entry.stateLane] = {};
  impl_->releaseImages(entry);
  // A suspended stream stops looking in-flight; resume re-opens the doc.
  impl_->removeNgramLiveDoc(entry);
  entry.draftContextPlan.reset();
  entry.replayingGeneration |= entry.promptComplete;
  entry.promptComplete = false;
  entry.resident = false;
}

StateAdmission Runtime::resume(const ModelRequest &request) {
  Impl::Request &entry = impl_->request(request.id);
  if (entry.resident) {
    throw std::logic_error("request is not suspended");
  }
  if (request.prompt.size() < entry.promptTokens) {
    throw std::invalid_argument("recomputed history cannot shorten the prompt");
  }
  Impl::VisionRollback rollback{*impl_, impl_->vision, impl_->audio};
  std::vector<Impl::ImageState> images;
  std::vector<Impl::AudioState> audios;
  StateAdmission admission = admitIdleLane(impl_->states, [&](uint32_t lane) {
    return impl_->activate(request, lane, images, audios);
  });
  if (admission.granted()) {
    entry.stateLane = *admission.lane;
    entry.resident = true;
    entry.promptTokens = static_cast<uint32_t>(request.prompt.size());
    entry.images = std::move(images);
    entry.audios = std::move(audios);
    entry.restoredTokens = request.restoredTokens;
    impl_->bindPenalties(entry, request.prompt);
    impl_->seedNgramHistory(entry, request.prompt);
  }
  rollback.committed = admission.granted();
  return admission;
}

StateAdmission Runtime::beginAt(const ModelRequest &request, uint32_t stateLane) {
  if (!request.id || stateLane >= kLaneCount || request.prompt.empty()) {
    throw std::invalid_argument("invalid executor request activation");
  }
  if (impl_->requests.contains(request.id)) {
    throw std::logic_error("request is already active");
  }
  Impl::Request entry;
  entry.id = request.id;
  entry.promptTokens = static_cast<uint32_t>(request.prompt.size());
  entry.maxNewTokens = request.maxNewTokens;
  entry.sampling = request.sampling;
  entry.constraint = request.constraint;
  entry.flags = request.flags;
  entry.scoreTokens.assign(request.scoreTokens.begin(),
                           request.scoreTokens.end());
  entry.sparsePositions.assign(request.sparsePositions.begin(),
                               request.sparsePositions.end());
  std::vector<Impl::ImageState> images;
  std::vector<Impl::AudioState> audios;
  const StateAdmission admission =
      impl_->activate(request, stateLane, images, audios);
  if (!admission.granted())
    return admission;
  entry.stateLane = stateLane;
  entry.resident = true;
  entry.images = std::move(images);
  entry.audios = std::move(audios);
  entry.restoredTokens = request.restoredTokens;
  impl_->bindPenalties(entry, request.prompt);
  impl_->seedNgramHistory(entry, request.prompt);
  auto [_, inserted] = impl_->requests.emplace(request.id, std::move(entry));
  if (!inserted) {
    throw std::logic_error("request insertion lost uniqueness");
  }
  return admission;
}

std::unique_ptr<StateRestore> Runtime::beginRestore(
    uint64_t requestId, uint32_t boundary,
    std::shared_ptr<const CompositeState> state, bool restoreDraft,
    std::function<void()> completion) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident || !state || boundary >= entry.promptTokens)
    throw std::invalid_argument("invalid state restore");
  return impl_->states.beginRestore(entry.stateLane, *state, restoreDraft,
      std::move(completion), [this, requestId, boundary, restoreDraft] {
        finishRestore(requestId, boundary, restoreDraft);
      });
}

void Runtime::finishRestore(uint64_t requestId, uint32_t restoredPrefixLength,
                            bool restoreDraftState) {
  Impl::Request &entry = impl_->request(requestId);
  // A shorter restore would replay rows of images that were never staged.
  if (restoredPrefixLength < entry.restoredTokens)
    throw std::invalid_argument("restore stops before images its activation left out");
  if (!restoreDraftState)
    ++impl_->counters.draftStateRestoreSkipped;
  const LogicalLengths &lengths =
      impl_->states.metadata(entry.stateLane).lengths;
  if (lengths.targetTokens != restoredPrefixLength ||
      (restoreDraftState &&
       !lengths.hasCompleteDraftWindow(impl_->geometry.draft.draftWindow())) ||
      (!restoreDraftState && lengths.draftLength != 0)) {
    throw std::invalid_argument("prefix logical length does not match state");
  }
  // Activation left out the images ModelRequest::restoredTokens covers; a
  // restore further in releases the rest here: warmup and direct callers
  // activate with 0, as does an engine start that let its cache lease go and
  // found a state when it looked up again. Their spans stay because rotary
  // positions after them depend on their grids.
  for (Impl::ImageState &image : entry.images) {
    if (image.span.end() <= restoredPrefixLength) {
      image.rows.reset();
    }
  }
  entry.promptComplete = false;
  if (!entry.replayingGeneration) {
    entry.finalTargetHidden.clear();
    entry.pendingToken.reset();
  }
  entry.draftContextPlan.reset();
}

ops::LfmSpeechGen &Runtime::Impl::speechGen(Request &entry) {
  if (!entry.speechGen) {
    if (!speechWeights)
      throw std::logic_error("speech slot without a speech tower");
    entry.speechGen = std::make_shared<ops::LfmSpeechGen>(
        *speechWeights, entry.sampling.seed);
  }
  return *static_cast<ops::LfmSpeechGen *>(entry.speechGen.get());
}

void Runtime::Impl::beginSpeechGeneration(Request &entry, uint32_t lane,
                                          ModelStepResult &result) {
  // The last prompt row's hidden state is the first frame's h_state, as
  // the reference generate() samples it: no text token is emitted for the
  // slot (its placeholder anchor rides the next decode's output, like
  // every later frame's).
  captureFinalHidden(entry, lane);
  const uint32_t hidden = geometry.target.hiddenSize;
  std::vector<float> h(hidden);
  for (uint32_t d = 0; d < hidden; ++d) {
    const uint32_t bits = uint32_t{entry.finalTargetHidden[d]} << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    h[d] = f;
  }
  entry.finalTargetHidden.clear();
  auto &s = entry.speech;
  s.mode = 1;
  ops::LfmSpeechGen &gen = speechGen(entry);
  std::array<int32_t, ops::LfmSpeechGen::kCodebooks> codes{};
  bool eos = false;
  std::vector<float> fb;
  if (!gen.sampleFrame(h, codes, eos, fb)) {
    result.failure = "speech weights are unavailable";
    return;
  }
  const auto bf16 = [](float v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1)) >> 16);
  };
  s.feedback.resize(hidden);
  for (uint32_t d = 0; d < hidden; ++d)
    s.feedback[d] = bf16(fb[d]);
  std::memcpy(speechFeedbackBuffer(entry).contents(), s.feedback.data(),
              hidden * sizeof(uint16_t));
  result.audioPcm = eos ? gen.flush() : gen.decodeFrame(codes);
  ++s.frames;
  const uint32_t placeholder = kSpeechAudioOut;
  commitSelected(entry, {&placeholder, 1});
  if (eos) {
    // The end-of-audio frame's feedback still feeds the next position;
    // the state returns to text, as the decode slot's transition does.
    s.mode = 0;
    s.speaking = false;
  }
}

void Runtime::setDraftContextPlan(uint64_t requestId, DraftContextPlan plan) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident || plan.replayEnd != entry.promptTokens) {
    throw std::invalid_argument("draft context plan does not match request");
  }
  const uint64_t current =
      impl_->states.metadata(entry.stateLane).lengths.targetTokens;
  if (plan.replayBegin != current)
    throw std::invalid_argument("draft context plan restore boundary is stale");
  entry.draftContextPlan = std::move(plan);
}

std::vector<ModelStepResult>
Runtime::prefill(const BatchPlan &plan, std::span<const ModelBatchItem> items) {
  return prefillAsync(plan, items, {})->wait();
}

std::unique_ptr<ModelBatchTicket>
Runtime::submit(const BatchPlan &plan, std::span<const ModelBatchItem> items,
                std::function<void()> completion) {
  switch (plan.kind) {
  case WorkKind::Prefill:
    return prefillAsync(plan, items, std::move(completion));
  case WorkKind::Decode:
    return decodeAsync(plan, items, std::move(completion));
  }
  throw std::logic_error("unknown model work kind");
}

bool Runtime::prefillSubmitAheadAvailable() const noexcept {
  return impl_->prefillSubmitAheadAvailable();
}

bool Runtime::decodeUsesHostMask(uint64_t requestId) const noexcept {
  return impl_->decodeUsesHostMask(requestId);
}

std::unique_ptr<ModelBatchTicket>
Runtime::prefillAsync(const BatchPlan &plan,
                      std::span<const ModelBatchItem> items,
                      std::function<void()> completion) {
  validatePlan(plan, items, WorkKind::Prefill);
  if (plan.decodeStage != DecodeStage::Regular) {
    throw std::invalid_argument("prefill cannot resume a mask plan");
  }

  std::array<Impl::Request *, kLaneCount> entries{};
  // Each request's draws before the chunk, which a rerun of it restores.
  std::array<uint64_t, kLaneCount> draws{};
  CommandGraph graph = impl_->newGraph(Impl::GraphSite::Prefill);
  if (impl_->aneFfn) {
    for (uint32_t lane = 0; lane < items.size(); ++lane)
      draws[lane] = impl_->request(items[lane].requestId).rngCounter;
    uint64_t rows = 0;
    for (const ModelBatchItem &item : items) rows += item.tokenCount;
    impl_->aneFfn->begin(impl_->aneFfn->steps(static_cast<uint32_t>(rows)));
  }
  // The submit-ahead ring admits a second in-flight prefill; its host-written
  // input tensors come from the other bank so the running chunk's inputs are
  // untouched. Bank 0 serves whenever nothing is in flight.
  const uint32_t inputBank = impl_->claimPrefillInputBank();
  std::array<DispatchDraftCapturePlan, kLaneCount> captures;
  try {
    captures = impl_->encodePackedPrefillGraph(graph, items, entries,
                                               inputBank);
  } catch (...) {
    impl_->releasePrefillInputBank(inputBank);
    throw;
  }
  impl_->recordGraph(Impl::GraphSite::Prefill, graph);
  const bool encodesImages = std::any_of(
      entries.begin(), entries.begin() + items.size(), [](const auto *entry) {
        return std::any_of(entry->images.begin(), entry->images.end(),
                           [](const auto &image) {
                             return image.rows && image.rows->encoding;
                           });
      });
  std::vector<ModelBatchItem> copiedItems(items.begin(), items.end());
  // A pending speculative draft holds the one in-flight command slot.
  impl_->settleGpuPredraft();
  CommandTicket command;
  try {
    command = impl_->aneFfn
                  ? impl_->aneFfn->commit(graph, std::move(completion))
                  : impl_->backend.submitCommandAsync(graph.command(),
                                                      std::move(completion));
  } catch (...) {
    impl_->releasePrefillInputBank(inputBank);
    throw;
  }
  for (uint32_t lane = 0; lane < items.size(); ++lane) {
    Impl::Request &entry = *entries[lane];
    ++entry.prefillUnapplied;
    entry.prefillUnappliedRows += items[lane].tokenCount;
  }
  Impl *impl = impl_.get();
  auto finish = [impl, entries, captures, draws, inputBank,
                 items = std::move(copiedItems)](CommandTiming &timing) mutable {
    // A chunk whose Neural Engine work failed holds no usable outputs, and
    // the split has stopped: the GPU runs the chunk again alone, which
    // computes what it would have the first time. Nothing of the chunk is
    // committed before the code below: state parity, lengths, the selected
    // token and the image rows' state. The rerun writes the same KV and draft
    // rows into the same input bank; clearForColdStart clears the current
    // state again, which neither command writes; synchronizedPageTable writes
    // nothing at the same revision; image rows the first command encoded are
    // still `encoding` and are copied, not encoded again; and the requests'
    // draws restored, a sampled first token draws the same uniform. The
    // first ticket was released before this completion runs
    // (DeferredMetalTicket::wait), so the backend takes the rerun's command,
    // whose time counts in the chunk's.
    if (impl->aneFfn && !impl->aneFfn->finish(timing)) {
      for (uint32_t lane = 0; lane < items.size(); ++lane)
        entries[lane]->rngCounter = draws[lane];
      CommandGraph again = impl->newGraph(Impl::GraphSite::Prefill);
      static_cast<void>(impl->encodePackedPrefillGraph(again, items, entries,
                                                      inputBank));
      const CommandTiming rerun =
          impl->backend.submitCommandAsync(again.command()).wait();
      timing.gpuSeconds += rerun.gpuSeconds;
      timing.wallSeconds += rerun.wallSeconds;
      ++impl->counters.aneFfnReruns;
    }
    impl->releasePrefillInputBank(inputBank);
    // RICHENGINE_LAYER_STATS=1: the per-layer hidden row windows copied
    // during TargetModel::addPrefill, read after the command's retirement.
    const auto &layerStats = impl->targetModel.layerStatsCapture();
    if (layerStats.buffer && layerStats.rowsCap && layerStats.sequences &&
        layerStats.buffer.contents()) {
      const uint32_t hidden = impl->geometry.target.hiddenSize;
      const uint32_t rowsCap = layerStats.rowsCap;
      const auto *values = static_cast<const uint16_t *>(
          layerStats.buffer.contents());
      const auto bf16 = [](uint16_t u) {
        const uint32_t bits = uint32_t{u} << 16;
        float value;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
      };
      const uint64_t totalRows = uint64_t{impl->geometry.target.layers + 1} *
                                 ExecutionLimits::maximumBatchWidth * rowsCap;
      if (layerStats.buffer.sizeBytes() >=
          totalRows * hidden * sizeof(uint16_t)) {
        for (uint32_t sequence = 0; sequence < layerStats.sequences;
             ++sequence) {
          const uint32_t rows = layerStats.rows[sequence];
          for (uint32_t slot = 0; slot <= impl->geometry.target.layers;
               ++slot) {
            double absoluteSum = 0.0, lastAbsoluteSum = 0.0;
            float maximum = 0.0f, lastMaximum = 0.0f;
            uint32_t nans = 0, infinities = 0;
            const uint64_t baseRow =
                (uint64_t{slot} * ExecutionLimits::maximumBatchWidth +
                 sequence) * rowsCap;
            for (uint32_t row = 0; row < rows; ++row) {
              const uint16_t *at =
                  values + (baseRow + row) * hidden;
              double rowAbsoluteSum = 0.0;
              float rowMaximum = 0.0f;
              for (uint32_t column = 0; column < hidden; ++column) {
                const float value = bf16(at[column]);
                if (std::isnan(value)) {
                  ++nans;
                  continue;
                }
                if (std::isinf(value)) {
                  ++infinities;
                  continue;
                }
                const float absolute = std::fabs(value);
                absoluteSum += absolute;
                rowAbsoluteSum += absolute;
                maximum = std::max(maximum, absolute);
                rowMaximum = std::max(rowMaximum, absolute);
              }
              if (row + 1 == rows) {
                lastAbsoluteSum = rowAbsoluteSum;
                lastMaximum = rowMaximum;
              }
            }
            const double elements = double(rows) * hidden;
            fprintf(stderr,
                    "lstats seq=%u layer=%d kind=%s rows=%u mean=%.6g "
                    "max=%.6g nan=%u inf=%u lastmean=%.6g lastmax=%.6g\n",
                    sequence, int(slot) - 1,
                    slot ? impl->targetModel.layerKind(slot - 1) : "embedding",
                    rows, absoluteSum / elements, maximum, nans, infinities,
                    lastAbsoluteSum / hidden, lastMaximum);
          }
        }
      }
    }
    // RICHENGINE_PREFILL_DUMP: per-sequence FNVs of the just-written GDN
    // state cells (pre-swap parity) and of the last-encoded layer's arena
    // tensors at each sequence's row slice. Pair with
    // RICHENGINE_PREFILL_LIMIT=N to hold a specific layer's tensors.
    static const bool prefillDump = envFlag("RICHENGINE_PREFILL_DUMP");
    if (prefillDump) {
      const auto fnv = [](const void *p, size_t n) {
        uint64_t h = 1469598103934665603ull;
        for (const uint8_t *b = static_cast<const uint8_t *>(p),
                           *e = b + n;
             b != e; ++b)
          h = (h ^ *b) * 1099511628211ull;
        return h;
      };
      const auto &tgt = impl->geometry.target;
      const auto rowHash = [&](PrefillTensor t, uint64_t rowBytes,
                               uint64_t rowBegin, uint64_t rows) {
        const MetalBuffer buf = impl->prefillArena->get(t);
        if (!buf.contents() || !buf.sizeBytes())
          return uint64_t{0};
        return fnv(static_cast<const uint8_t *>(buf.contents()) +
                       rowBegin * rowBytes,
                   rows * rowBytes);
      };
      const uint64_t rpr = tgt.moeShape().routesPerToken();
      const auto scratchHash = [&](uint32_t field) {
        const MetalBuffer buf = impl->prefillArena->get(
            static_cast<PrefillTensor>(
                static_cast<uint32_t>(PrefillTensor::MoeScratch) + field));
        return (buf.contents() && buf.sizeBytes())
                   ? fnv(buf.contents(), buf.sizeBytes())
                   : uint64_t{0};
      };
      const auto routeHash = [&](uint32_t field, uint64_t rowBegin,
                               uint64_t rows, uint32_t bytes) {
        const MetalBuffer buf = impl->prefillArena->get(
            static_cast<PrefillTensor>(
                static_cast<uint32_t>(PrefillTensor::MoeScratch) + field));
        if (!buf.contents() || !buf.sizeBytes())
          return uint64_t{0};
        return fnv(static_cast<const uint8_t *>(buf.contents()) +
                       rowBegin * rpr * bytes,
                   rows * rpr * bytes);
      };
      if (rpr)
        fprintf(stderr,
                "pdump-moe sel=%08llx rw=%08llx td=%08llx gr=%08llx rr=%08llx "
                "gi=%08llx ei=%08llx eo=%08llx gs=%08llx\n",
                (unsigned long long)scratchHash(0),
                (unsigned long long)scratchHash(1),
                (unsigned long long)scratchHash(2),
                (unsigned long long)scratchHash(4),
                (unsigned long long)scratchHash(5),
                (unsigned long long)scratchHash(6),
                (unsigned long long)scratchHash(7),
                (unsigned long long)scratchHash(8),
                (unsigned long long)scratchHash(9));
      uint64_t rowBegin = 0;
      for (uint32_t lane = 0; lane < items.size(); ++lane) {
        const Impl::Request &entry = *entries[lane];
        const uint64_t rows = items[lane].tokenCount;
        if (rpr) {
          fprintf(stderr, "pdump-routes lane=%u sel=%08llx rw=%08llx rr=%08llx\n",
                  lane, (unsigned long long)routeHash(0, rowBegin, rows, 4),
                  (unsigned long long)routeHash(1, rowBegin, rows, 4),
                  (unsigned long long)routeHash(5, rowBegin, rows, 4));
          const MetalBuffer selB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 0));
          const MetalBuffer rwB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 1));
          const MetalBuffer rrB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 5));
          const MetalBuffer giB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 6));
          const MetalBuffer eiB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 7));
          const MetalBuffer eoB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 8));
          const MetalBuffer tdB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 2));
          const MetalBuffer tcB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 3));
          const MetalBuffer grB = impl->prefillArena->get(
              static_cast<PrefillTensor>(
                  static_cast<uint32_t>(PrefillTensor::MoeScratch) + 4));
          if (tcB.contents())
            fprintf(stderr, "pdump-tc lane=%u rows=%llu tile_count=%u\n",
                    lane, (unsigned long long)rows,
                    *static_cast<const uint32_t *>(tcB.contents()));
          const uint64_t rowBytes = uint64_t{tgt.hiddenSize} * 2;
          const uint64_t eiRowBytes =
              uint64_t{tgt.moeShape().expertIntermediateSize} * 2;
          for (uint64_t r = 0; r < rows * rpr; ++r) {
            const uint64_t route = (rowBegin + r / rpr) * rpr + r % rpr;
            const uint32_t e = static_cast<const uint32_t *>(
                selB.contents())[route];
            const float w =
                static_cast<const float *>(rwB.contents())[route];
            const uint32_t slot = static_cast<const uint32_t *>(
                rrB.contents())[route];
            const uint64_t gi =
                slot != ~0u
                    ? fnv(static_cast<const uint8_t *>(giB.contents()) +
                              uint64_t{slot} * rowBytes,
                          rowBytes)
                    : 0;
            const uint64_t ei =
                slot != ~0u
                    ? fnv(static_cast<const uint8_t *>(eiB.contents()) +
                              uint64_t{slot} * eiRowBytes,
                          eiRowBytes)
                    : 0;
            const uint64_t eo =
                slot != ~0u
                    ? fnv(static_cast<const uint8_t *>(eoB.contents()) +
                              uint64_t{slot} * rowBytes,
                          rowBytes)
                    : 0;
            uint32_t t8e = ~0u, t8r = 0, t16e = ~0u, t16r = 0, t32e = ~0u,
                     t32r = 0, backRoute = ~0u;
            if (slot != ~0u) {
              const auto *td = static_cast<const MoeTileDescriptor *>(
                  tdB.contents());
              t8e = td[slot / 8].expert;
              t8r = td[slot / 8].rows;
              t16e = td[slot / 16].expert;
              t16r = td[slot / 16].rows;
              t32e = td[slot / 32].expert;
              t32r = td[slot / 32].rows;
              backRoute = static_cast<const uint32_t *>(
                  grB.contents())[slot];
            }
            fprintf(stderr,
                    "pr lane=%u row=%llu slot_in_row=%llu e=%u w=%08x "
                    "slot=%u t8=%u:%u t16=%u:%u t32=%u:%u gr=%u gi=%08llx "
                    "ei=%08llx eo=%08llx\n",
                    lane, (unsigned long long)(r / rpr),
                    (unsigned long long)(r % rpr), e,
                    *reinterpret_cast<const uint32_t *>(&w), slot, t8e, t8r,
                    t16e, t16r, t32e, t32r, backRoute,
                    (unsigned long long)gi, (unsigned long long)ei,
                    (unsigned long long)eo);
          }
        }
        fprintf(stderr,
                "pdump lane=%u id=%llu sl=%u rb=%llu rows=%llu "
                "h0=%08llx h1=%08llx norm=%08llx pk=%08llx q=%08llx "
                "k=%08llx v=%08llx dec=%08llx beta=%08llx rec=%08llx "
                "gh=%08llx gout=%08llx",
                lane, (unsigned long long)entry.id, entry.stateLane,
                (unsigned long long)rowBegin, (unsigned long long)rows,
                (unsigned long long)rowHash(PrefillTensor::Hidden0,
                                            uint64_t{tgt.hiddenSize} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::Hidden1,
                                            uint64_t{tgt.hiddenSize} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::Normalized,
                                            uint64_t{tgt.hiddenSize} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnPacked,
                                            uint64_t{tgt.packedGdnWidth} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnQueries,
                                            uint64_t{tgt.gdnKeyWidth()} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnKeys,
                                            uint64_t{tgt.gdnKeyWidth()} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnValues,
                                            uint64_t{tgt.attentionWidth} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnDecay,
                                            uint64_t{tgt.gdnValueHeads} * 4,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnBeta,
                                            uint64_t{tgt.gdnValueHeads} * 4,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::Recurrent,
                                            uint64_t{tgt.attentionWidth} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnHidden,
                                            uint64_t{tgt.attentionWidth} * 2,
                                            rowBegin, rows),
                (unsigned long long)rowHash(PrefillTensor::GdnOutput,
                                            uint64_t{tgt.hiddenSize} * 2,
                                            rowBegin, rows));
        const GdnParityBuffers &cell =
            impl->states.next(entry.stateLane);
        for (uint32_t gl = 0; gl < tgt.stateLayout.layers; ++gl)
          fprintf(stderr, " g%u[r=%08llx c=%08llx]", gl,
                  (unsigned long long)fnv(
                      cell.recurrentLayers[gl].contents(),
                      cell.recurrentLayers[gl].sizeBytes()),
                  (unsigned long long)fnv(
                      cell.convolutionLayers[gl].contents(),
                      cell.convolutionLayers[gl].sizeBytes()));
        fprintf(stderr, "\n");
        rowBegin += rows;
      }
    }
    // RICHENGINE_MOE_STATS readback; a no-op unless the flag is "1".
    ops::MoE::logStats(impl->prefillArena->moeScratch().tileCount);
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const uint64_t chunkEnd = items[lane].logicalPosition + items[lane].tokenCount;
      for (Impl::ImageState &image : entries[lane]->images) {
        if (!image.rows)
          continue;
        Impl::ImageRows &rows = *image.rows;
        if (rows.encoding) {
          rows.encoding = false;
          rows.encoded = true;
          rows.pixels = MetalBuffer{};
        }
        // Its last row is injected: the cache owns the rows from now on, so
        // reclaim can free them while the request decodes.
        if (image.span.end() <= chunkEnd) {
          impl->retain(image.rows);
          image.rows.reset();
        }
      }
    }

    std::vector<ModelStepResult> results;
    results.reserve(items.size());
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      Impl::Request &entry = *entries[lane];
      const ModelBatchItem &item = items[lane];
      const uint64_t nextLength = item.logicalPosition + item.tokenCount;
      --entry.prefillUnapplied;
      entry.prefillUnappliedRows -= item.tokenCount;
      // The anchor this chunk selects when it completes a generation prompt.
      std::optional<uint32_t> selected;
      if (nextLength == entry.promptTokens && !entry.replayingGeneration &&
          !impl->diffusion && entry.scoreTokens.empty() &&
          entry.constraint == ConstraintMode::None) {
        selected = impl->initialToken(lane);
        if (std::string failure = impl->invalidSelection({&*selected, 1});
            !failure.empty()) {
          // The chunk's state is not committed; the engine ends the
          // request.
          results.push_back({.requestId = entry.id,
                             .consumedPromptTokens = item.tokenCount,
                             .failure = std::move(failure)});
          continue;
        }
      }
      impl->states.swapParity(entry.stateLane);
      LogicalLengths lengths = impl->states.metadata(entry.stateLane).lengths;
      lengths.targetTokens = nextLength;
      for (const DispatchDraftCaptureSpan &capture : captures[lane]) {
        lengths = Impl::advanceDraftContext(lengths, nextLength,
                                            capture.absoluteBegin,
                                            capture.absoluteEnd,
                                            capture.resetDraftState,
                                            impl->geometry.draft.draftWindow());
        impl->counters.draftContextRowsActive += capture.activeRows;
        impl->counters.draftContextRowsMaterialization +=
            capture.materializationRows;
        if (capture.resetDraftState)
          ++impl->counters.draftStateResets;
      }
      impl->counters.targetPrefillRows += item.tokenCount;
      impl->counters.draftContextRowsAvoided +=
          item.tokenCount - Impl::captureRows(captures[lane]);
      impl->states.updateLengths(entry.stateLane, lengths);
      impl->logStateHash(entry, item, lane, item.tokenCount, "prefill");
      entry.promptComplete = nextLength == entry.promptTokens;
      ModelStepResult result{entry.id, item.tokenCount, {}, false,
                             DecodeStage::Regular, 0, 0};
      if (entry.promptComplete && !entry.replayingGeneration) {
        entry.pendingToken.reset();
        if (!entry.scoreTokens.empty()) {
          // Score-only: read the raw fp32 logits at the final prompt position
          // (the lane's logits row 0) in requested order.
          const float *row = contents<float>(
              impl->decodeArena->get(lane, DecodeTensor::Logits),
              "score logits");
          result.scoreLogits.reserve(entry.scoreTokens.size());
          for (uint32_t token : entry.scoreTokens) {
            const float logit = row[token];
            if (!std::isfinite(logit)) {
              // A numerical outcome for this request, not a broken invariant:
              // report it as a lane failure so the engine drops this request
              // before cache publication or output and the batch survives.
              result.scoreLogits.clear();
              result.failure = "score logit is not finite";
              break;
            }
            result.scoreLogits.push_back(logit);
          }
          result.finished = true;
        } else if (selected) {
          // A prompt that ends on an audio marker opens the speech state
          // machine instead of taking the lm_head's first token: AUDIO
          // samples its first frame from the last prompt row now; MIXED
          // opens with a six-slot text block the text path counts down.
          const uint32_t lastPrompt =
              item.inputTokens.empty() ? 0 : item.inputTokens.back();
          if (impl->speechWeights &&
              (lastPrompt == Impl::kSpeechAudioStart ||
               lastPrompt == Impl::kSpeechAudioOut)) {
            impl->beginSpeechGeneration(entry, lane, result);
          } else {
            if (impl->speechWeights &&
                lastPrompt == Impl::kSpeechMixedStart) {
              entry.speech.mode = 2;
              entry.speech.slotsLeft = 6;
              entry.speech.speaking = false;
              entry.speech.textDone = false;
            }
            impl->commitSelected(entry, {&*selected, 1});
            impl->emitTerminalAnchor(entry, result);
          }
        } else if (!impl->diffusion) {
          // The first token waits for the request's first mask. A replay
          // never gets here: it keeps its stage, and a request that holds
          // its mask asks for none. DiffusionGemma selects no anchor at all:
          // its canvas commits the first tokens.
          impl->captureFinalHidden(entry, lane);
          entry.decodeStage = DecodeStage::ApplyInitialMask;
          result.nextDecodeStage = DecodeStage::ApplyInitialMask;
        }
      }
      if (entry.promptComplete)
        entry.replayingGeneration = false;
      results.push_back(std::move(result));
    }
    impl->counters.lastPrefillWallSeconds = timing.wallSeconds;
    impl->counters.totalPrefillWallSeconds += timing.wallSeconds;
    impl->counters.lastPrefillGpuSeconds = timing.gpuSeconds;
    impl->counters.totalPrefillGpuSeconds += timing.gpuSeconds;
    return results;
  };
  return std::make_unique<detail::DeferredMetalTicket>(
      std::move(command), std::move(finish), !encodesImages);
}

std::vector<ModelStepResult>
Runtime::decode(const BatchPlan &plan, std::span<const ModelBatchItem> items) {
  return decodeAsync(plan, items, {})->wait();
}

std::unique_ptr<ModelBatchTicket>
Runtime::decodeAsync(const BatchPlan &plan,
                     std::span<const ModelBatchItem> items,
                     std::function<void()> completion) {
  validatePlan(plan, items, WorkKind::Decode);
  static const bool decodeCycleTiming = envFlag("RICHENGINE_DECODE_CYCLE_TIMING");
  const auto decodeEntry = decodeCycleTiming
                               ? richengine::AwakeClock::now()
                               : richengine::AwakeClock::time_point{};
  // A pending speculative draft holds one of the two in-flight command
  // slots — by default it drains before any encode touches the arena.
  // Default on; RICHENGINE_PREDRAFT_OVERLAP_OFF disables. Keeps it in flight through this cycle's
  // encode and submit instead: adoption is host facts only, the predraft's
  // writes reach the verify through queue order, and every host write it
  // could still be racing is either identical-valued (the anchors and
  // draft positions adoption requires match, anything else drops the arm)
  // or proposal-hint-only (uniforms, bypass fills — a verify row's emitted
  // token is always the target's, whatever the proposals were). The
  // ticket drains in the step's finish, before the next launch.
  static const bool overlapPredraftEnv =
      !envFlag("RICHENGINE_PREDRAFT_OVERLAP_OFF") &&
      (!envFlag("RICHENGINE_ANE_DSPARK") ||
       envFlag("RICHENGINE_ANE_DSPARK_OVERLAP"));
  // Streamed-expert targets may still split the verify command on a shape
  // the asynchronous path cannot take. Metal 4 commits are not
  // queue-serialized, so the first partial submission must carry the
  // predraft event wait itself; the graph prepends it below, and the first
  // streamed flush forwards it.
  const bool overlapPredraft = overlapPredraftEnv;
  if (!overlapPredraft)
    impl_->settleGpuPredraft();
  const auto encodeStart = richengine::AwakeClock::now();
  // Every non-regular path keeps the drain up front: their host writes are
  // not the adoption-identical draft inputs the overlap path relies on,
  // and their staged submissions want the free in-flight slot.
  if (plan.decodeStage != DecodeStage::Regular) {
    impl_->settleGpuPredraft();
    return impl_->submitInitialSelection(items, std::move(completion));
  }
  // DiffusionGemma's decode is the whole canvas denoising loop, synchronous
  // and single-lane: it selects no anchors and commits up to a canvas of
  // tokens per step (RuntimeDiffusion.mm).
  if (impl_->diffusion) {
    impl_->settleGpuPredraft();
    return impl_->decodeDiffusion(plan, items, std::move(completion));
  }

  const uint32_t width = static_cast<uint32_t>(items.size());
  std::vector<Impl::DecodeLaneResult> lanes(width);
  std::array<Impl::Request *, kLaneCount> requests{};
  std::array<uint64_t, kLaneCount> logicalPositions{};
  std::array<uint32_t, kLaneCount> maximumRetained{};
  std::array<uint32_t, kLaneCount> proposals{};
  std::array<uint32_t, kLaneCount> liveRows{};
  std::array<uint32_t, kLaneCount> budgets{};
  // A cycle holding a constrained lane waits for the host's masks between
  // its commands (ConstrainedDecodeTicket); free lanes run the same
  // commands and ask for no mask.
  bool constrained = false;
  for (const ModelBatchItem &item : items)
    constrained = constrained ||
                  impl_->request(item.requestId).constraint ==
                      ConstraintMode::TokenMask;
  // Verify rows shrink with context when RICHENGINE_VERIFY_CTX_SCALE is
  // set: proposals divide by (1 + position/scale). Default off everywhere —
  // the attention cost it was meant to cover does not exist in the tiled
  // kernels: every row of a lane shares the same KV reads, so cycle time
  // measured flat in width at every tested scale on dense (33 ms/cycle
  // at 1 row versus 7 rows at 57K context on Ornith-9B) while the divisor
  // starved hot lanes to one or two rows — copy traffic measured 3.8x
  // faster with it off at 57K, 2.7x at 25K and 2.6x in aggregate at B4,
  // byte-identical output in every arm. Sparse MoE rows do cost real bytes
  // (~1.3 ms each, measured) — but width there is now priced by the
  // adaptive acceptance budget the divisor used to substitute for, and
  // the positional cap cost hot MoE lanes 2x on copy traffic while cold
  // lanes are exactly the case the acceptance EWMA shrinks.
  const double ctxScale = envDouble("RICHENGINE_VERIFY_CTX_SCALE", 0);
  for (uint32_t lane = 0; lane < width; ++lane) {
    const ModelBatchItem &item = items[lane];
    Impl::Request &entry = impl_->request(item.requestId);
    if (entry.decodeStage != DecodeStage::Regular) {
      throw std::logic_error("request decode stage does not match decode plan");
    }
    if (!entry.pendingToken)
      throw std::logic_error("decode request has no current anchor");
    const uint32_t remaining = entry.maxNewTokens - entry.generatedTokens;
    if (!remaining)
      throw std::logic_error("completed request was decoded");
    if (isStopToken(impl_->geometry, *entry.pendingToken) || remaining == 1) {
      throw std::logic_error("terminal anchor was not emitted on selection");
    }

    if (!entry.maskWords.empty())
      throw std::logic_error("constrained request has stale mask state");
    if (Impl::samplingEnabled(entry)) {
      Impl::stageSamplingCycle(entry);
      impl_->uploadSamplingUniforms(entry, lane);
    }

    // DFlash has one physical graph: anchor + seven proposal rows. A shorter
    // output budget only lowers the token-exact commit count; it never
    // changes the Metal graph shape.
    Impl::DecodeLaneResult &laneResult = lanes[lane];
    laneResult.request = &entry;
    laneResult.currentAnchor = *entry.pendingToken;
    laneResult.maximumRetained =
        std::min(remaining, impl_->geometry.draft.verifyRows());

    // The lane's proposal budget caps acceptance at one row below its
    // retention limit anyway; a lane near its output cap verifies only the
    // rows it could still keep. The draft checkpoint's trained block bounds
    // the ceiling: queries past it emit picks the block never learned.
    const uint32_t proposalCap =
        modelPolicy().proposalCap.value_or(impl_->geometry.draft.proposalLimit());
    const uint32_t budget =
        impl_->adaptiveProposals_ &&
                entry.constraint != ConstraintMode::TokenMask
            ? std::clamp(entry.proposalBudget,
                         std::min<uint32_t>(1, proposalCap), proposalCap)
            : proposalCap;
    budgets[lane] = budget;
    const SpeculativeRowPlan rows =
        speculativeRowPlan(budget, laneResult.maximumRetained);
    proposals[lane] = rows.proposals;
    liveRows[lane] = rows.liveRows;
    // An audio slot is a single host-controlled position: the lm_head
    // output is discarded, so the lane verifies its anchor alone and the
    // draft machinery never proposes or accepts rows for it. Its anchor's
    // KV was already committed — the placeholder position's own row is
    // the re-forward whose input the feedback patch supplies.
    if (impl_->speechAudioSlot(entry)) {
      proposals[lane] = 0;
      liveRows[lane] = 1;
    }
    // A Null draft's n-gram proposals carry no draft probabilities, so a
    // sampled lane cannot verify them: it decodes its anchor row alone.
    if (impl_->draftModel->draftKind() == DraftKind::Null &&
        Impl::samplingEnabled(entry)) {
      proposals[lane] = 0;
      liveRows[lane] = 1;
    }
    if (ctxScale > 0)
      proposals[lane] = std::min<uint32_t>(
          proposals[lane],
          std::max<uint32_t>(0, static_cast<uint32_t>(
              proposals[lane] / (1.0 + item.logicalPosition / ctxScale))));
    // RICHENGINE_VERIFY_ROW_CAP: measurement-only fixed width — caps every
    // lane's proposals at cap - 1 regardless of the adaptive budget, for
    // width sweeps that price the verify rows' marginal cost.
    static const uint32_t rowCap = envUint("RICHENGINE_VERIFY_ROW_CAP", 0);
    if (rowCap)
      proposals[lane] = std::min(proposals[lane], rowCap ? rowCap - 1 : 0);
    // RICHENGINE_NO_SPEC: measurement-only anchor-only decode. Gating the
    // proposers alone is insufficient — their rows would still be verified
    // from stale arena contents, which is exactly the interaction this
    // diagnostic exists to remove.
    if (envFlag("RICHENGINE_NO_SPEC"))
      proposals[lane] = 0;
    liveRows[lane] = proposals[lane] + 1;
    laneResult.proposals = proposals[lane];

    impl_->prepareDecodeLane(entry, item, lane);
    requests[lane] = &entry;
    logicalPositions[lane] = item.logicalPosition;
    maximumRetained[lane] = laneResult.maximumRetained;
  }

  const std::span<Impl::Request *const> entries(requests.data(), width);
  const bool nullDraft =
      impl_->draftModel->draftKind() == DraftKind::Null;
  // The tree decision needs every lane's policy: a tree batch is all greedy,
  // unconstrained, unpenalized draft lanes, at most two wide. It is decided
  // before the predraft so a Null draft's n-gram chain can leave as a comb
  // table instead of a bare chain.
  const bool treeBatch =
      !constrained && impl_->treeVerifyBatch(entries, width, constrained);
  // A completed ANE predraft stands in for the draft forward when its assumed
  // anchors and positions match every lane — the chain path consumes its
  // proposals; there is no tree table, so it stays a chain. The n-gram
  // predraft does emit comb tables for a tree-eligible Null draft batch.
  impl_->ngram_.predraftedTree_ = false;
  impl_->ngram_.mixMask_ = 0;
  impl_->ngram_.mixCorpusMask_ = 0;
  impl_->ngram_.suppressMask_ = 0;
  impl_->ngram_.resetEvaluation();
  const bool predraftEligible = !constrained || nullDraft;
  const bool gpuPredraftArmed = impl_->gpuPredraft_.lanes != 0;
  const bool gpuPredrafted =
      predraftEligible &&
      impl_->adoptGpuPredraft(entries, items, width, !treeBatch);
  if (gpuPredraftArmed) {
    if (gpuPredrafted)
      ++impl_->counters.gpuPredraftsAdopted;
    else
      ++impl_->counters.gpuPredraftsRejected;
  }
  // O1: once a GPU predraft is adopted its draft cost is sunk. Evaluate
  // n-grams in mix-only mode so stronger lanes can overwrite rows on the
  // GPU; mixOnly performs no racy host writes to the shared proposal arena.
  const bool gpuMixAllowed =
      impl_->ngram_.gpuMix_ && width >= impl_->ngram_.gpuMixMinWidth_;
  if (gpuPredrafted && (gpuMixAllowed || impl_->ngram_.skipGpuPredraft_)) {
    impl_->applyNgramPredraft(entries, width, false, true);
    if (!gpuMixAllowed) {
      impl_->ngram_.mixMask_ = 0;
      impl_->ngram_.mixCorpusMask_ = 0;
    }
  } else if (gpuPredrafted) {
    ++impl_->counters.ngramSkippedGpuPredraft;
  }
  bool ngramPredrafted = false;
  bool anePredrafted = false;
  if (predraftEligible && !gpuPredrafted) {
    anePredrafted = impl_->applyAnePredraft(entries, items, width);
    if (!anePredrafted)
      ngramPredrafted = impl_->applyNgramPredraft(
          entries, width,
          (nullDraft || impl_->ngram_.ngramTreeDrafted_) && treeBatch);
  }
  const bool predrafted = gpuPredrafted || anePredrafted || ngramPredrafted;
  // NullDraft self-suppression: lanes the predraft proved dead verify their
  // anchor alone — the same shape a sampled Null lane already takes — so a
  // proposer that never lands costs no verify rows. The probe cadence
  // re-arms the lane inside applyNgramPredraft.
  if (nullDraft && impl_->ngram_.suppressMask_) {
    for (uint32_t lane = 0; lane < width; ++lane) {
      if (!(impl_->ngram_.suppressMask_ & (uint32_t{1} << lane)))
        continue;
      proposals[lane] = 0;
      liveRows[lane] = 1;
      lanes[lane].proposals = 0;
    }
  }
  // Adaptive draft bypass: when every lane's acceptance EWMA sits below the
  // draft's break-even cost, the batch decodes anchor-only — the draft
  // forward, its vocabulary head read and the selector all skip. A lane
  // whose probe is due keeps the whole batch drafted so its EWMA recovers.
  bool draftBypassed = false;
  // Constrained batches bypass too (default on, measured win): below
  // break-even acceptance the draft forward is the same wasted cost, mask
  // or no mask. RICHENGINE_DRAFT_BYPASS_CONSTRAINED_OFF restores the gate.
  static const bool bypassConstrained =
      !envFlag("RICHENGINE_DRAFT_BYPASS_CONSTRAINED_OFF");
  if (!predrafted && (!constrained || bypassConstrained) && !nullDraft &&
      impl_->draftBypass_) {
    draftBypassed = true;
    for (uint32_t lane = 0; lane < width; ++lane) {
      const Impl::Request &entry = *entries[lane];
      // draftProbeAt is only scheduled by a bypassed step; zero means the
      // lane never bypassed and owes no probe.
      if (entry.proposalAcceptedAvg >= impl_->draftBypassExpect_ ||
          (entry.draftProbeAt && entry.generatedTokens >= entry.draftProbeAt)) {
        draftBypassed = false;
        break;
      }
    }
    if (draftBypassed) {
      for (uint32_t lane = 0; lane < width; ++lane) {
        Impl::Request &entry = *entries[lane];
        // The bypass is expressed through the buffer: anchor-repeat
        // proposals almost never match the target's argmax, and a lucky
        // match only emits real verified tokens. The offer still caps at
        // the lane's retention limit: rows past it cannot be kept, and the
        // selector's verify-row count must never exceed that limit near
        // the output end. Every retainable row stays live so a matched row
        // never emits a dead row's stale argmax.
        const SpeculativeRowPlan bypassRows = speculativeRowPlan(
            RICHENGINE_DRAFT_PROPOSAL_TOKENS, lanes[lane].maximumRetained);
        proposals[lane] = bypassRows.proposals;
        liveRows[lane] = bypassRows.liveRows;
        lanes[lane].proposals = proposals[lane];
        entry.draftBypassed = true;
        std::fill_n(
            contents<uint32_t>(
                impl_->decodeArena->get(lane, DecodeTensor::ProposedTokens),
                "bypass proposals"),
            kDraftProposalTokens, *entry.pendingToken);
        if (impl_->draftDebug_)
          fprintf(stderr, "draft-bypass lane=%u ewma=%.2f\n", lane,
                  entry.proposalAcceptedAvg);
      }
    }
  }
  const bool tree = !draftBypassed && treeBatch &&
                    (predrafted ? impl_->ngram_.predraftedTree_ : true);
  // Everything below writes the arena's draft tensors: the bump invalidates
  // any predraft a later decode might still be holding.
  ++impl_->arenaEpoch_;
  const uint32_t ropeRows = width * kDecodeRows;
  const std::optional<EventStep> predraftWait =
      overlapPredraft ? impl_->inFlightPredraftWait() : std::nullopt;
  CommandGraph commandGraph = impl_->newGraph(Impl::GraphSite::Decode);
  // A streamed verify flushes its first partial graph long before the final
  // submission below. Put the predraft dependency at the graph's head: the
  // move into that flush carries the event step with it, so no partial Metal
  // 4 commit can run into the still-in-flight predraft. Non-streamed graphs
  // keep the dependency for the final submission instead; adding it here too
  // would needlessly split their first baked spans.
  if (predraftWait && impl_->targetStreamsExperts())
    commandGraph.wait(predraftWait->event, predraftWait->value);
  if (tree) {
    // The draft's tables come from its host-written positions before the
    // draft graph; the target's positions are the tree input pass's output,
    // so its tables are built after that pass runs.
    impl_->addRopeTables(
        commandGraph,
        impl_->decodeArena->packed(DecodeTensor::Positions, 2 * width), 0,
        impl_->decodeArena->packed(DecodeTensor::DraftPositions, width),
        ropeRows,
        impl_->decodeArena->packed(DecodeTensor::RopeCos, 2 * width),
        impl_->decodeArena->packed(DecodeTensor::RopeSin, 2 * width),
        impl_->decodeArena->packed(DecodeTensor::DraftRopeCos, width),
        impl_->decodeArena->packed(DecodeTensor::DraftRopeSin, width),
        impl_->decodeArena->packed(DecodeTensor::RopeCosAlt, 2 * width),
        impl_->decodeArena->packed(DecodeTensor::RopeSinAlt, 2 * width));
  } else {
    impl_->addRopeTables(
        commandGraph,
        impl_->decodeArena->packed(DecodeTensor::Positions, width), ropeRows,
        impl_->decodeArena->packed(DecodeTensor::DraftPositions, width),
        ropeRows, impl_->decodeArena->packed(DecodeTensor::RopeCos, width),
        impl_->decodeArena->packed(DecodeTensor::RopeSin, width),
        impl_->decodeArena->packed(DecodeTensor::DraftRopeCos, width),
        impl_->decodeArena->packed(DecodeTensor::DraftRopeSin, width),
        impl_->decodeArena->packed(DecodeTensor::RopeCosAlt, width),
        impl_->decodeArena->packed(DecodeTensor::RopeSinAlt, width));
  }
  // RICHENGINE_DFA_SPAN_SKIP_DRAFT: a greedy lane whose GPU DFA holds a
  // pending forced span covering its proposal budget takes every live
  // proposal row from the span — the draft's proposal table and selector
  // output are all overwritten (or never read past the forced prefix), and
  // the draft's persistent rings are written only by the commit stage's
  // context commit, which derives them from the captured target hidden, so
  // skipping the draft forward commits no stale state. The draft pass
  // encodes batch-wide, so it runs unless every lane qualifies.
  bool spanSkipDraft = impl_->dfaSpanSkipDraft_;
  for (uint32_t lane = 0; spanSkipDraft && lane < width; ++lane) {
    const Impl::Request &entry = *entries[lane];
    spanSkipDraft =
        entry.dfa.has_value() && !Impl::samplingEnabled(entry) &&
        impl_->dfaForcedSpan(entry.stateLane).tokens >= proposals[lane];
  }
  // O2: n-gram chains often end before the neural draft's adaptive width.
  // Chain verification keeps only the real proposals plus the correction
  // row; padding rows would route dead expert work. This never widens a
  // lane beyond the budget/context-scaled row count computed above.
  if (impl_->ngram_.chainClip_ && !tree && !draftBypassed && !spanSkipDraft) {
    for (uint32_t lane = 0; lane < width; ++lane) {
      Impl::Request &entry = *entries[lane];
      const uint32_t bit = uint32_t{1} << lane;
      const bool mixed = (impl_->ngram_.mixMask_ & bit) != 0;
      if (!(ngramPredrafted || mixed))
        continue;
      if ((impl_->ngram_.suppressMask_ & bit) ||
          entry.constraint == ConstraintMode::TokenMask ||
          Impl::samplingEnabled(entry) || impl_->speechAudioSlot(entry))
        continue;
      // Adaptive cap: rows whose cumulative acceptance survival — the
      // acceptance model's Unknown-agreement product down the chain —
      // falls below clipSurvival_ are dead verify width. Chain rows are
      // copied context, so survival decays fast on short matches; long
      // copy-runs (pattern 16+) keep nearly every row. At least one row
      // survives: the displacement/mix decision already spent it.
      uint32_t cap = impl_->ngram_.chainLengths_[lane];
      if (impl_->ngram_.clipSurvival_ > 0.0 && cap > 1) {
        const uint32_t pattern =
            std::max(impl_->ngram_.chainPatterns_[lane],
                     LookupIndex::kMinimumMatch);
        double survival = 1.0;
        uint32_t keep = 0;
        for (uint32_t depth = 0; depth < cap; ++depth) {
          survival *= impl_->ngram_.lookupAcceptance_.rate(
              Impl::samplingEnabled(entry), pattern, depth,
              LookupAgreement::Unknown);
          if (survival < impl_->ngram_.clipSurvival_ && keep)
            break;
          ++keep;
        }
        cap = std::max(keep, uint32_t{1});
      }
      // Width follows the chain's survival-valued rows, not the lane's
      // budget/context-scaled count: the survival cap already prices each
      // row's expected acceptance, and measured cycle time is nearly flat
      // in width at these row counts while every accepted row is a token
      // the next step need not emit. Copy-run lanes starved to two rows by
      // the context scale measured 2.7x slower than full-width verification
      // at 25K context with byte-identical output. The cap can only shrink
      // a starved lane further when its chain is genuinely weaker than the
      // rows it was offered; it never exceeds the chain or the retention
      // limit.
      const uint32_t retentionCap =
          maximumRetained[lane] ? maximumRetained[lane] - 1 : 0;
      const uint32_t clipped = std::min({cap, retentionCap,
                                         uint32_t{kDraftProposalTokens}});
      if (impl_->ngramDebug_)
        fprintf(stderr,
                "ngram-clip lane=%u chain=%u pattern=%u cap=%u "
                "proposals=%u clipped=%u mixed=%u pre=%u\n",
                lane, impl_->ngram_.chainLengths_[lane],
                impl_->ngram_.chainPatterns_[lane], cap, proposals[lane],
                clipped, mixed ? 1 : 0, ngramPredrafted ? 1 : 0);
      if (clipped < proposals[lane])
        impl_->counters.ngramVerifyRowsClipped += proposals[lane] - clipped;
      proposals[lane] = clipped;
      liveRows[lane] = clipped + 1;
      lanes[lane].proposals = clipped;
    }
  }
  // The terminal prefill anchor row is independent of the verify shape.
  // Encode it before either branch so a tree first decode cannot strand or
  // mis-token the chain's terminal MTP input. It must also precede the
  // draft pass below: the anchor feed writes the lane's hmtp stash and the
  // attached T1 head chain then fills the per-state-lane T1 slot, so the
  // FIRST decode cycle's row-1 proposal and conditioner input are valid
  // instead of the zero-initialized slots every later cycle already has
  // from the previous commit pass. Non-qwen4 targets no-op here.
  {
    std::array<uint32_t, kLaneCount> stateLanes{};
    std::array<uint32_t, kLaneCount> anchorTokens{};
    for (uint32_t lane = 0; lane < width; ++lane) {
      stateLanes[lane] = entries[lane]->stateLane;
      anchorTokens[lane] = *entries[lane]->pendingToken;
    }
    impl_->targetModel.addDmtpPrefillAnchors(
        commandGraph, std::span(stateLanes).first(width),
        std::span(anchorTokens).first(width), tree,
        impl_->decodeArena->linearScratch());
  }
  commandGraph.setEncodePhase(metal::EncodePhase::Draft);
  if (!predrafted && !draftBypassed && !spanSkipDraft) {
    impl_->encodeDmtpDraftInput(commandGraph, entries, width);
    impl_->encodeDraftInputEmbedding(commandGraph, DecodeTensor::DraftInputTokens,
                                DecodeTensor::DraftHidden0, width, 1,
                                impl_->geometry.draft.queryRows());
    impl_->encodeDraftBatchGraph(commandGraph, entries,
                                 {logicalPositions.data(), width});
  }
  // N-gram per-lane mix (RICHENGINE_NGRAM_MIX): the draft produced
  // proposals for every lane, so any lane whose n-gram scored higher
  // verifies the better chain instead of the draft's — the draft pass is
  // sunk either way. Chains only: a tree batch's proposals live in the
  // comb tables. Bypassed and span-skipped batches keep their rows — the
  // bypass's EWMA bookkeeping and the DFA's forced span both break under
  // an overwrite.
  commandGraph.setEncodePhase(metal::EncodePhase::Selector);
  if (!tree && !(predrafted && !gpuPredrafted) && !draftBypassed &&
      !spanSkipDraft && impl_->ngram_.mixMask_)
    impl_->applyNgramMix(commandGraph, entries, width);
  // A chained MTP table has real logits only through the lane's pass count.
  // Cap the offered chain there as well as masking the selector: positions
  // beyond it are never proposals, whatever the adaptive verify budget says.
  // N-gram displacement and forced spans own their rows instead, so they
  // keep their own width.
  const bool chainedMtp =
      impl_->draftModel->draftKind() == DraftKind::Mtp ||
      impl_->draftModel->draftKind() == DraftKind::NemotronMtp;
  if (chainedMtp && !tree) {
    for (uint32_t lane = 0; lane < width; ++lane) {
      const uint32_t bit = uint32_t{1} << lane;
      const bool mtpRows =
          ((!predrafted && !draftBypassed && !spanSkipDraft) ||
           gpuPredrafted) &&
          !(impl_->ngram_.mixMask_ & bit);
      if (!mtpRows) continue;
      const uint32_t passLimit = mtpRuntimePassLimit(
          impl_->geometry.draft.proposalLimit(), impl_->adaptiveProposals_,
          entries[lane]->proposalBudget);
      if (proposals[lane] > passLimit) {
        proposals[lane] = passLimit;
        liveRows[lane] = passLimit + 1;
        lanes[lane].proposals = passLimit;
      }
    }
  }
  // Every chain batch chooses its verify rows: a MoE target's by expected
  // tokens per cost (model::VerifyBudget, the selector's confidences), every
  // other cycle's to its live rows (every_row), which keeps dead rows out of
  // the expert groups and bounds acceptance. A tree batch routes its live
  // nodes instead — its acceptance kernel reads no verify rows.
  if (!tree) {
    const bool drafted =
        !predrafted && !draftBypassed && !spanSkipDraft && !nullDraft;
    ops::VerifyRowsModel verify;
    const bool budgetedConfidence =
        drafted || (gpuPredrafted && impl_->ngram_.pseudoConf_ &&
                    impl_->ngram_.mixMask_);
    if (budgetedConfidence && !impl_->everyVerifyRow_ &&
        impl_->geometry.target.ffnKind == FfnKind::SparseMoe &&
        !impl_->verifyBudget_.explores(width, constrained)) {
      const VerifyBudget::Acceptance &acceptance =
          impl_->verifyBudget_.acceptance();
      ops::VerifyRowsModel scaled{acceptance.slope, acceptance.intercepts,
                             impl_->verifyBudget_.costs(width, constrained),
                             false};
      // Measurement knob: scale the marginal row cost without disturbing the
      // online cost fit. Scaling the whole cost vector would cancel in the
      // selector's expected-tokens/cost ratio, so keep the anchor-row cost
      // fixed and scale only the growth above it. Values below one verify
      // more rows; above one fewer.
      const double scale = modelPolicy().verifyCostScale;
      if (scale > 0.0 && scale != 1.0) {
        const float anchorCost = scaled.costs[width];
        for (float &cost : scaled.costs)
          if (cost > 0.0F)
            cost = anchorCost + static_cast<float>((cost - anchorCost) * scale);
      }
      verify = scaled;
    }
    for (uint32_t lane = 0; lane < width; ++lane) {
      // Adopted GPU predrafts carry real DSpark confidences too. Once O4
      // lets the row model consume them, non-mixed lanes may train it;
      // budget isolation still excludes rows whose proposer was replaced.
      lanes[lane].verifyLabels = budgetedConfidence;
      if (impl_->ngram_.budgetIsolation_ &&
          entries[lane]->ngramMixedInFlight)
        lanes[lane].verifyLabels = false;
    }
    // RICHENGINE_DRAFT_CONF_MIN prunes DSpark/DFlash2's confidence prefix and
    // RICHENGINE_LILICORR_PMIN LiLiCorr's lattice-walk prefix — valid only
    // on a cycle whose draft graph just scored it (this step's or an
    // adopted GPU predraft's). Constrained lanes can replace the proposals
    // the score described with a forced span, so they keep unpruned rows;
    // a sampled lane's LiLiCorr walk never ran, so its confidence rows are
    // the selector's instead and stay unpruned too.
    bool lilicorrScored = impl_->geometry.draft.kind == DraftKind::LiLiCorr;
    for (uint32_t lane = 0; lilicorrScored && lane < width; ++lane) {
      const ops::SamplingPolicy policy = Impl::samplingPolicy(*entries[lane]);
      // The scorer runs only for a chain selection without any tree lane.
      if (policy.samples() ||
          (impl_->treeDraftCapable() &&
           entries[lane]->constraint != ConstraintMode::TokenMask &&
           !policy.penalties.active()))
        lilicorrScored = false;
    }
    const float confMin =
        !constrained && !impl_->ngram_.mixMask_ && (drafted || gpuPredrafted)
            ? (impl_->draftModel->draftKind() == DraftKind::DSpark ||
                       impl_->draftModel->draftKind() == DraftKind::DFlashTwo
                   ? static_cast<float>(modelPolicy().draftConfMin)
               : lilicorrScored
                   ? static_cast<float>(modelPolicy().lilicorrPmin)
                   : 0.0F)
            : 0.0F;
    ops::DraftSelector::addVerifyRows(
        commandGraph,
        impl_->decodeArena->packed(DecodeTensor::VerifyConfidence, width),
        impl_->decodeArena->packed(DecodeTensor::VerifyRows, width), verify,
        {liveRows.data(), width}, confMin);
  }
  if (constrained) {
    if (impl_->targetModel.dmtpActive())
      throw std::runtime_error(
          "DMTP v1 does not support constrained decode batches");
    // RICHENGINE_DFA_MERGE: a Full-mode batch owes no host mask work — so
    // the ticket encodes draft, verify and commit as one command instead of
    // three — unless a constrained lane lacks the GPU DFA or holds a
    // host-pushed forced span, which keeps the split path. A free lane
    // needs no DFA: it joins a mixed pack (RICHENGINE_MIXED_DECODE_PACK)
    // and simply takes no mask.
    bool merged = impl_->dfaMergeOn_;
    for (uint32_t lane = 0; merged && lane < width; ++lane) {
      const Impl::Request &entry = *entries[lane];
      if (entry.constraint == ConstraintMode::TokenMask &&
          (!impl_->gpuDfaMasks(entry) || !entry.forcedTokens.empty()))
        merged = false;
    }
    impl_->settleGpuPredraft();
    return std::make_unique<Impl::ConstrainedDecodeTicket>(
        *impl_, std::move(lanes), items, std::move(commandGraph),
        std::move(completion), merged);
  }
  const uint32_t verifyStride = impl_->geometry.draft.verifyRows();
  const auto chainPolicy = Impl::samplingPolicy(*entries[0]);
  static const bool narrowB1 = envFlagOn("RICHENGINE_VERIFY_NARROW_B1");
  const uint32_t targetStride =
      narrowB1 && !tree && width == 1 && verifyStride == 16 &&
              liveRows[0] <= 8 && !draftBypassed && !tuning().verifyAllLive &&
              impl_->geometry.target.layers == 32 &&
              impl_->geometry.target.hiddenSize == 4096 &&
              impl_->geometry.draft.kind == DraftKind::DFlashV1 &&
              !chainPolicy.samples() && !chainPolicy.constrained &&
              !chainPolicy.penalties.active()
          ? 8
          : verifyStride;
  if (tree) {
    // A comb's tables are host-written and nothing like the predraft's
    // assumed inputs — drain it before the tree passes write theirs.
    impl_->settleGpuPredraft();
    const bool skipForward = impl_->treeSkip_.find('f') != std::string::npos;
    const bool skipPolicy = impl_->treeSkip_.find('p') != std::string::npos;
    const bool skipCommits = impl_->treeSkip_.find('c') != std::string::npos;
    const bool skipKv = impl_->treeSkip_.find('k') != std::string::npos;
    const bool skipGdn = impl_->treeSkip_.find('g') != std::string::npos;
    const bool skipDraft = impl_->treeSkip_.find('d') != std::string::npos;
    // An ANE medusa result published before this dispatch executes replaces
    // the draft's sibling leaves; a job still running keeps them.
    if (impl_->aneMedusa_ && impl_->medusaSerial_)
      impl_->sampling.addTreeLeafPatch(
          commandGraph,
          impl_->decodeArena->packed(DecodeTensor::TreeTokens, width),
          impl_->aneLeafTokens_, impl_->aneFlag_,
          impl_->decodeArena->packed(DecodeTensor::TreeCounts, width),
          impl_->medusaSerial_.load(), width);
    commandGraph.setEncodePhase(metal::EncodePhase::TargetInput);
    impl_->encodeBatchVerifyTreeInput(commandGraph, entries, items, width);
    impl_->addRopeTables(
        commandGraph,
        impl_->decodeArena->packed(DecodeTensor::Positions, 2 * width),
        width * RICHENGINE_TREE_VERIFY_NODES,
        impl_->decodeArena->packed(DecodeTensor::DraftPositions, width), 0,
        impl_->decodeArena->packed(DecodeTensor::RopeCos, 2 * width),
        impl_->decodeArena->packed(DecodeTensor::RopeSin, 2 * width),
        impl_->decodeArena->packed(DecodeTensor::DraftRopeCos, width),
        impl_->decodeArena->packed(DecodeTensor::DraftRopeSin, width),
        impl_->decodeArena->packed(DecodeTensor::RopeCosAlt, 2 * width),
        impl_->decodeArena->packed(DecodeTensor::RopeSinAlt, 2 * width));
    impl_->encodeBatchEmbedding(commandGraph, DecodeTensor::InputTokens,
                                DecodeTensor::Hidden0, width, 2);
    commandGraph.setEncodePhase(metal::EncodePhase::TargetForward);
    if (!skipForward)
      impl_->encodeTargetVerifyBatchForward(commandGraph, entries, items,
                                            true);
    commandGraph.setEncodePhase(metal::EncodePhase::TargetPolicy);
    if (!skipPolicy)
      impl_->encodeTargetVerifyBatchPolicy(commandGraph, entries, true);
    commandGraph.setEncodePhase(metal::EncodePhase::Acceptance);
    impl_->encodeBatchAcceptance(commandGraph, entries,
                                 {maximumRetained.data(), width}, true);
    if (!skipCommits && !skipKv)
      impl_->encodeBatchTreeKvCompact(commandGraph, entries, items);
    commandGraph.setEncodePhase(metal::EncodePhase::Commit);
    if (!skipCommits && !skipGdn)
      impl_->encodeBatchGdnCommit(commandGraph, entries, true);
    // A Null draft keeps no context: its capture gather and context commit
    // would dispatch work whose result nothing consumes.
    if (!skipCommits && !skipDraft && !nullDraft)
      impl_->encodeDraftStateCommitBatch(commandGraph, entries, items, true);
    impl_->encodeBatchStepPack(commandGraph, entries, items,
                               {budgets.data(), width},
                               ExecutionLimits::targetVerifyRows);
  } else {
    commandGraph.setEncodePhase(metal::EncodePhase::TargetInput);
    impl_->encodeBatchVerifyInput(commandGraph, entries, items, width,
                                  {liveRows.data(), width});
    impl_->encodeBatchEmbedding(commandGraph, DecodeTensor::InputTokens,
                                DecodeTensor::Hidden0, width, 1,
                                targetStride);
    // Audio slots: overwrite the anchor row's gathered embedding with the
    // last frame's feedback row — identical to the KV commit's semantics
    // (the placeholder position's KV keeps its injected value).
    for (uint32_t lane = 0; lane < width; ++lane) {
      Impl::Request &entry = impl_->request(items[lane].requestId);
      if (!impl_->speechPatchAnchor(entry))
        continue;
      ops::RowCopy::add(
          commandGraph, impl_->speechFeedbackBuffer(entry),
          {0, impl_->geometry.target.hiddenSize, 0},
          impl_->decodeArena->get(lane, DecodeTensor::Hidden0),
          {0, impl_->geometry.target.hiddenSize, 0}, 1,
          impl_->geometry.target.hiddenSize);
    }
    commandGraph.setEncodePhase(metal::EncodePhase::TargetForward);
    impl_->encodeTargetVerifyBatchForward(commandGraph, entries, items, false,
                                          {liveRows.data(), width},
                                          targetStride);
    commandGraph.setEncodePhase(metal::EncodePhase::TargetPolicy);
    impl_->encodeTargetVerifyBatchPolicy(commandGraph, entries, false,
                                         {liveRows.data(), width}, 0,
                                         targetStride);
    commandGraph.setEncodePhase(metal::EncodePhase::Acceptance);
    impl_->encodeBatchAcceptance(commandGraph, entries,
                                 {maximumRetained.data(), width}, false,
                                 {proposals.data(), width});
    commandGraph.setEncodePhase(metal::EncodePhase::Commit);
    impl_->encodeBatchGdnCommit(commandGraph, entries);
    impl_->encodeDraftStateCommitBatch(commandGraph, entries, items);
    impl_->encodeBatchStepPack(commandGraph, entries, items,
                               {budgets.data(), width},
                               impl_->geometry.draft.verifyRows());
    // qwen4exp DMTP consumes the just-written OutputTokens/RetainedCount
    // rows before T1 consumption. On every other target, or without the
    // additive checkpoint opt-in, this hook encodes nothing.
    {
      std::array<uint64_t, kLaneCount> firstPositions{};
      std::array<uint32_t, kLaneCount> stateLanes{};
      std::array<uint32_t, kLaneCount> anchorTokens{};
      for (uint32_t lane = 0; lane < width; ++lane) {
        firstPositions[lane] = items[lane].logicalPosition;
        stateLanes[lane] = entries[lane]->stateLane;
        anchorTokens[lane] = *entries[lane]->pendingToken;
      }
      impl_->targetModel.addDmtpCommit(
          commandGraph,
          impl_->decodeArena->packed(DecodeTensor::OutputTokens, width),
          impl_->decodeArena->packed(DecodeTensor::RetainedCount, width), width,
          impl_->geometry.draft.verifyRows(),
          std::span(firstPositions).first(width),
          std::span(stateLanes).first(width),
          std::span(anchorTokens).first(width),
          impl_->decodeArena->linearScratch());
    }
    // The chained predraft's dispatches follow the pack they read.
    commandGraph.setEncodePhase(metal::EncodePhase::Predraft);
    impl_->encodeChainedPredraft(commandGraph, entries, items);
  }

  std::vector<ModelBatchItem> copiedItems(items.begin(), items.end());
  Impl *impl = impl_.get();
  static const bool decodeTiming = envFlag("RICHENGINE_DECODE_TIMING");
  static const bool verifyShapeTiming = envFlag("RICHENGINE_VERIFY_SHAPE_TIMING");
  static const bool decodeMemoryStats = [] {
    const char *value = std::getenv("RICHENGINE_DECODE_MEMORY_STATS");
    return value && *value && std::string_view(value) != "0";
  }();
  static const bool expertStreamStats = [] {
    const char *value = std::getenv("RICHENGINE_QWEN4_EXPERT_STREAM_STATS");
    return value && *value && std::string_view(value) != "0";
  }();
  const uint32_t verifyLiveMax = *std::max_element(liveRows.begin(), liveRows.begin() + width);
  const auto encodeEnd = richengine::AwakeClock::now();
  auto finish = [impl, lanes = std::move(lanes),
                 items = std::move(copiedItems), tree, decodeEntry,
                 encodeStart, encodeEnd, verifyLiveMax, targetStride](CommandTiming timing) mutable {
    const auto t0 = richengine::AwakeClock::now();
    static const bool dbg = getenv("RICHENGINE_VERIFY_DUMP2") != nullptr;
    if (dbg) fprintf(stderr, "probe finish-enter\n");
    // A predraft left in flight by the overlap path ended on the queue
    // before this command did — its ticket wait is a bookkeeping read,
    // freeing the slot the next launch needs. It runs first so its GPU
    // seconds count in this cycle's lastDecodeGpuSeconds.
    impl->settleGpuPredraft();
    if (dbg) fprintf(stderr, "probe settle-done\n");
    auto result = impl->finalizeDecode(lanes, items, timing, tree);
    // Command-free decode boundary: Mach counters are cheap every cycle;
    // mincore residency probes inside this helper are throttled to cycle 1
    // mod 32 and never run unless a measurement stream asked for them.
    if (decodeMemoryStats || expertStreamStats)
      updateDecodeMemoryTelemetry(impl->package, decodeMemoryStats);
    for (uint32_t lane = 0; lane < items.size(); ++lane)
      impl->logStateHash(*lanes[lane].request, items[lane], lane,
                         lanes[lane].retained, tree ? "tree" : "decode");
    if (dbg) fprintf(stderr, "probe finalize-returned\n");
    const auto t1 = richengine::AwakeClock::now();
    // The committed step's anchors and positions are host-known now: the
    // next block's draft forward runs on the GPU through the host's
    // result-handling gap. Tree steps predraft nothing — a tree-capable
    // batch would only discard a chain table.
    if (!tree)
      impl->completeGpuPredraft(lanes, items);
    if (dbg) fprintf(stderr, "probe predraft-done\n");
    if (verifyShapeTiming && !tree) {
      fprintf(stderr, "verify-shape width=%zu history=%llu live_max=%u stride=%u gpu_ms=%.6f accepted=%u retained=%u\n",
              items.size(), static_cast<unsigned long long>(items.front().logicalPosition),
              verifyLiveMax, targetStride, impl->counters.lastDecodeGpuSeconds * 1e3,
              lanes[0].accepted, lanes[0].retained);
    }
    if (tuning().opTimings &&
        std::any_of(lanes.begin(), lanes.end(), [](const auto &l) {
          return l.request->generatedTokens >= l.request->maxNewTokens;
        }))
      metal::dumpOpTimings();
    if (decodeTiming) {
      const auto t2 = richengine::AwakeClock::now();
      fprintf(stderr,
              "decode-timing encode=%.3fms finalize=%.3fms predraft=%.3fms "
              "gpu=%.3fms wall=%.3fms\n",
              std::chrono::duration<double, std::milli>(encodeEnd - encodeStart).count(),
              std::chrono::duration<double, std::milli>(t1 - t0).count(),
              std::chrono::duration<double, std::milli>(t2 - t1).count(),
              timing.gpuSeconds * 1e3, timing.wallSeconds * 1e3);
    }
    if (decodeCycleTiming) {
      const auto t2 = richengine::AwakeClock::now();
      uint32_t retained = 0;
      uint32_t accepted = 0;
      uint32_t verifyRows = 0;
      for (const auto &lane : lanes) {
        retained += lane.retained;
        accepted += lane.accepted;
        verifyRows += lane.verifyRows;
      }
      fprintf(stderr,
              "decode-cycle width=%zu pre-encode=%.3fms encode=%.3fms "
              "finalize=%.3fms predraft=%.3fms final-gpu=%.3fms "
              "final-wall=%.3fms host=%.3fms longest-buffer=%.3fms "
              "median-buffer=%.3fms cycle=%.3fms completion=%.3fms retained=%u "
              "accepted=%u verify-rows=%u live-max=%u stride=%u tree=%u "
              "entry-us=%llu end-us=%llu\n",
              items.size(),
              std::chrono::duration<double, std::milli>(encodeStart - decodeEntry).count(),
              std::chrono::duration<double, std::milli>(encodeEnd - encodeStart).count(),
              std::chrono::duration<double, std::milli>(t1 - t0).count(),
              std::chrono::duration<double, std::milli>(t2 - t1).count(),
              timing.gpuSeconds * 1e3, timing.wallSeconds * 1e3,
              timing.hostSeconds * 1e3,
              timing.longestBufferSeconds * 1e3,
              timing.medianBufferSeconds * 1e3,
              std::chrono::duration<double, std::milli>(t2 - decodeEntry).count(),
              std::chrono::duration<double, std::milli>(t0 - decodeEntry).count(),
              retained, accepted, verifyRows, verifyLiveMax, targetStride,
              tree ? 1 : 0,
              static_cast<unsigned long long>(
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      decodeEntry.time_since_epoch()).count()),
              static_cast<unsigned long long>(
                  std::chrono::duration_cast<std::chrono::microseconds>(
                      t2.time_since_epoch()).count()));
    }
    // Measurement-only DMTP precision telemetry: with the dense shadow
    // active (RICHENGINE_DMTP_COMPARE_DENSE), the commit pass that just
    // completed wrote both the production T1 and the dense-reference T1 for
    // the NEXT cycle. Both buffers are CPU-visible shared memory and this
    // command's GPU work is complete here, so the reads are synchronized.
    // Offline analysis realigns each logged pair with the following cycle's
    // acceptance within the same request.
    {
      const metal::MetalBuffer t1 = impl->targetModel.dmtpT1Tokens();
      const metal::MetalBuffer denseT1 = impl->targetModel.dmtpCompareT1Tokens();
      if (t1 && denseT1 && t1.contents() && denseT1.contents()) {
        const auto *production = static_cast<const uint32_t *>(t1.contents());
        const auto *shadow = static_cast<const uint32_t *>(denseT1.contents());
        for (uint32_t lane = 0; lane < items.size(); ++lane) {
          const Impl::Request &entry = impl->request(items[lane].requestId);
          const uint32_t stateLane = entry.stateLane;
          if (uint64_t{stateLane} * sizeof(uint32_t) >= t1.sizeBytes() ||
              uint64_t{stateLane} * sizeof(uint32_t) >= denseT1.sizeBytes())
            continue;
          fprintf(stderr, "dmtp-t1cmp lane=%u q4=%u dense=%u\n", stateLane,
                  production[stateLane], shadow[stateLane]);
        }
      }
    }
    return result;
  };
  // A predraft still in flight orders this command behind its tail signal
  // on the queue — Metal 4 commits are not implicitly serialized — so the
  // verify's GPU work still starts only once the draft's reads and writes
  // of the shared arena ended, while this host submission already ran
  // during its execution. The event step keeps the command off the baked
  // span replay (MetalEncode.mm), so each dispatch encodes directly.
  impl_->recordGraph(Impl::GraphSite::Decode, commandGraph);
  static const bool decodeDispatchStats = envFlag("RICHENGINE_DECODE_DISPATCH_STATS");
  if (decodeDispatchStats) {
    struct PhaseStats {
      uint32_t dispatches = 0, bakeable = 0, gpuSpan = 0, direct = 0;
      uint64_t groups = 0;
    };
    constexpr size_t phaseCount = static_cast<size_t>(metal::EncodePhase::Predraft) + 1;
    std::array<PhaseStats, phaseCount> phases{};
    uint64_t groups = 0;
    uint32_t bakeable = 0, gpuSpan = 0, direct = 0;
    for (const metal::ComputeDispatch &dispatch : commandGraph.dispatches()) {
      const size_t phase = static_cast<size_t>(dispatch.encodePhase);
      PhaseStats &stats = phases[phase];
      ++stats.dispatches;
      const uint64_t dispatchGroups = uint64_t{dispatch.threadgroups.x} *
                                      dispatch.threadgroups.y * dispatch.threadgroups.z;
      stats.groups += dispatchGroups;
      groups += dispatchGroups;
      if (dispatch.bakeable) {
        ++stats.bakeable;
        ++bakeable;
      } else if (dispatch.gpuSpan) {
        ++stats.gpuSpan;
        ++gpuSpan;
      } else {
        ++stats.direct;
        ++direct;
      }
    }
    static constexpr std::string_view phaseNames[] = {
        "other", "draft", "selector", "target_input", "target_forward",
        "target_policy", "acceptance", "commit", "predraft"};
    fprintf(stderr,
            "decode-dispatch width=%u total=%zu groups=%llu bakeable=%u gpu_span=%u direct=%u\n",
            width, commandGraph.dispatches().size(),
            static_cast<unsigned long long>(groups), bakeable, gpuSpan, direct);
    for (size_t phase = 0; phase < phaseCount; ++phase) {
      const PhaseStats &stats = phases[phase];
      if (!stats.dispatches) continue;
      fprintf(stderr,
              "  %.*s n=%u groups=%llu bake=%u gpu=%u direct=%u\n",
              static_cast<int>(phaseNames[phase].size()), phaseNames[phase].data(),
              stats.dispatches, static_cast<unsigned long long>(stats.groups),
              stats.bakeable, stats.gpuSpan, stats.direct);
    }
    static const bool dispatchPipelines =
        envFlag("RICHENGINE_DECODE_DISPATCH_PIPELINES");
    static std::atomic<uint32_t> pipelineDumps{0};
    if (dispatchPipelines && pipelineDumps.fetch_add(1) < 2) {
      struct PipelineStats {
        uint32_t dispatches = 0, bakeable = 0, gpuSpan = 0, direct = 0;
      };
      std::unordered_map<std::string, PipelineStats> pipelines;
      for (const metal::ComputeDispatch &dispatch : commandGraph.dispatches()) {
        const size_t phase = static_cast<size_t>(dispatch.encodePhase);
        PipelineStats &stats =
            pipelines[std::string(phaseNames[phase]) + "|" +
                std::string(dispatch.pipelineName)];
        ++stats.dispatches;
        stats.bakeable += dispatch.bakeable ? 1 : 0;
        stats.gpuSpan += dispatch.gpuSpan ? 1 : 0;
        stats.direct += !dispatch.bakeable && !dispatch.gpuSpan ? 1 : 0;
      }
      std::vector<std::pair<std::string, PipelineStats>> rows(
          pipelines.begin(), pipelines.end());
      std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) {
        return a.second.dispatches > b.second.dispatches;
      });
      for (size_t row = 0; row < rows.size() && row < 48; ++row) {
        const auto &[name, stats] = rows[row];
        fprintf(stderr, "  pipeline %s n=%u bake=%u gpu=%u direct=%u\n",
                name.c_str(), stats.dispatches, stats.bakeable, stats.gpuSpan,
                stats.direct);
      }
    }
  }

  CommandTicket command;
  if (predraftWait && !impl_->targetStreamsExperts()) {
    // A resident graph has no event steps of its own; submit it behind the
    // predraft exactly as before. A streamed graph instead carries that wait
    // at its head, where its first partial flush forwards it.
    const EventStep steps[1] = {*predraftWait};
    const metal::Command behind{commandGraph.dispatches(),
                                std::span<const EventStep>(steps)};
    command =
        impl_->backend.submitCommandAsync(behind, std::move(completion));
  } else {
    // Streamed expert staging adds route/stage event steps while the graph is
    // encoded. Submit the command, not merely its dispatches: dropping those
    // steps would both race the predraft and let expert passes run before
    // their CPU-side slices were published.
    command = impl_->backend.submitCommandAsync(commandGraph.command(),
                                                std::move(completion));
  }
  return std::make_unique<detail::DeferredMetalTicket>(std::move(command),
                                               std::move(finish));
}

void Runtime::verifyEveryRow(bool every) noexcept {
  impl_->everyVerifyRow_ = every;
}

uint32_t Runtime::residentLane(uint64_t requestId) {
  Impl::Request &entry = impl_->request(requestId);
  if (!entry.resident)
    throw std::logic_error("request is not resident");
  return entry.stateLane;
}

std::shared_ptr<const CompositeState> Runtime::snapshot(uint64_t requestId) {
  std::shared_ptr<const CompositeState> state =
      impl_->states.snapshot(residentLane(requestId));
  if (!state)
    return state;
  return impl_->holdStraddledRows(impl_->request(requestId), std::move(state));
}

uint64_t Runtime::snapshotBytes() const noexcept {
  return impl_->states.layout().cachedBytes();
}

bool Runtime::canSnapshotToDisk() const noexcept {
  return impl_->states.canSnapshotToDisk();
}

std::unique_ptr<StateOffload>
Runtime::snapshotToDisk(uint64_t requestId, std::function<void()> completion) {
  return impl_->states.snapshotToDisk(residentLane(requestId), std::move(completion));
}

uint32_t Runtime::statesToActivate() const noexcept {
  return impl_->states.statesToActivate();
}

uint64_t Runtime::reclaimIdleState(bool keepLane, IdleMemory scope) noexcept {
  // Reclaim runs only between commands: a speculative draft still in flight
  // reads state the releases below would give back or let eviction take, so
  // it drains first — as submissions already do. A failed drain leaves the
  // backend unhealthy; nothing is freed for it then.
  try {
    impl_->settleGpuPredraft();
  } catch (...) {
    return 0;
  }
  // One unit per call, so a denied allocation frees only what it needs;
  // rebuildable caches go once the pool has nothing more to give.
  if (const uint64_t buffer = impl_->states.releaseOneIdle(keepLane))
    return buffer;
  return scope == IdleMemory::BuffersThenCaches ? impl_->releaseOneCache() : 0;
}

std::optional<std::string>
Runtime::provideMask(uint64_t requestId, std::span<const uint32_t> words) {
  Impl::Request &entry = impl_->request(requestId);
  // A Full-mode DFA lane never waits on the host: drop stale responses.
  if (impl_->gpuDfaMasks(entry))
    return std::nullopt;
  const bool acceptsMask =
      waitsForMask(entry.decodeStage) || entry.verifyMaskInFlight;
  // Initial-mask replies can race resource preemption. They belong to the
  // host continuation, not the released device state.
  if (entry.constraint != ConstraintMode::TokenMask || !acceptsMask ||
      !entry.maskWords.empty()) {
    throw std::logic_error("request is not waiting for a token mask");
  }
  const uint32_t maskWords = impl_->geometry.maskWords();
  // A verify request records the row count it asked for — the lane's live
  // verify rows plus the pre-anchor row — so the response validates against
  // the count actually sent, not the table's full stride. A wait without a
  // recorded count (an abandoned one, or one opened before the record)
  // keeps the full stride.
  const uint64_t expected =
      entry.verifyMaskInFlight
          ? uint64_t{entry.verifyMaskRows ? entry.verifyMaskRows
                                         : impl_->geometry.draft.verifyRows() +
                                               1} *
                maskWords
          : maskWords;
  // The native loop matches each response's word count to its request.
  if (words.size() != expected) {
    throw std::logic_error("token mask has the wrong word count");
  }
  const uint32_t rows = static_cast<uint32_t>(words.size() / maskWords);
  for (uint32_t row = 0; row < rows; ++row) {
    auto begin = words.begin() + uint64_t{row} * maskWords;
    if (std::none_of(begin, begin + maskWords,
                     [](uint32_t word) { return word != 0; })) {
      return "token mask row permits no vocabulary token";
    }
  }
  if (entry.verifyMaskInFlight) {
    if (!entry.pendingToken || (words[*entry.pendingToken / 32] &
                                (1U << (*entry.pendingToken % 32))) == 0) {
      return "verify mask is not synchronized to the pending anchor";
    }
  }
  entry.maskWords.assign(words.begin(), words.end());
  return std::nullopt;
}

void Runtime::provideForcedTokens(uint64_t requestId,
                                  std::span<const uint32_t> tokens) {
  auto found = impl_->requests.find(requestId);
  if (found == impl_->requests.end())
    return;
  found->second.forcedTokens.assign(tokens.begin(), tokens.end());
}

void Runtime::corpusAppend(std::span<const uint32_t> tokens, uint64_t session) {
  impl_->corpusPush(tokens, session);
}

void Runtime::setVocabulary(std::span<const uint8_t> bytes,
                            std::span<const int32_t> offs,
                            std::span<const uint8_t> specialBits) {
  // The offsets must cover exactly the target's vocabulary, run from 0 to
  // the byte count and never decrease (equal entries mark a dead token),
  // and the special-token bitset must cover it too.
  const uint64_t vocabSize = impl_->geometry.target.vocabularySize;
  if (offs.size() != size_t{vocabSize} + 1 ||
      offs.front() != 0 || uint64_t(offs.back()) != bytes.size() ||
      !std::is_sorted(offs.begin(), offs.end()) ||
      specialBits.size() != (vocabSize + 7) / 8) {
    return;
  }
  try {
    Impl::PackedVocab vocabulary;
    vocabulary.bytes = impl_->backend.allocateBuffer(
        std::max<uint64_t>(bytes.size(), 1), BufferStorage::Shared,
        "dfa-token-bytes");
    vocabulary.offsets = impl_->backend.allocateBuffer(
        bytesFor<int32_t>(offs.size()), BufferStorage::Shared,
        "dfa-token-offsets");
    vocabulary.special = impl_->backend.allocateBuffer(
        std::max<uint64_t>(specialBits.size(), 1), BufferStorage::Shared,
        "dfa-token-special");
    std::memcpy(vocabulary.bytes.contents(), bytes.data(), bytes.size());
    std::memcpy(vocabulary.offsets.contents(), offs.data(),
                bytesFor<int32_t>(offs.size()));
    std::memcpy(vocabulary.special.contents(), specialBits.data(),
                specialBits.size());
    vocabulary.vocab = vocabSize;
    impl_->packedVocab_ = std::move(vocabulary);
  } catch (const metal::MetalAllocationError &) {
    // Without a packed vocabulary every DFA stays on the host-mask path.
  }
}

bool Runtime::provideDfa(uint64_t requestId,
                         std::span<const int16_t> table,
                         std::span<const uint8_t> accepting,
                         std::span<const uint8_t> marker,
                         std::span<const uint32_t> eosIds,
                         std::span<const int16_t> costs) {
  // RICHENGINE_DFA_MODE=off leaves every constraint on the host path.
  if (impl_->dfaMode_ == Impl::DfaMode::Off)
    return false;
  auto found = impl_->requests.find(requestId);
  if (found == impl_->requests.end() || !impl_->packedVocab_ ||
      table.empty() || table.size() % 256 || eosIds.size() > 8) {
    return false;
  }
  const uint64_t states = table.size() / 256;
  if (states > 32767 || accepting.size() != (states + 7) / 8 ||
      marker.size() != states * 32) {
    return false;
  }
  Impl::Request &entry = found->second;
  try {
    RequestDfa dfa;
    dfa.table.assign(table.begin(), table.end());
    dfa.accepting.assign(accepting.begin(), accepting.end());
    dfa.marker.assign(marker.begin(), marker.end());
    dfa.tableBuffer = impl_->backend.allocateBuffer(
        bytesFor<int16_t>(table.size()), BufferStorage::Shared, "dfa-table");
    std::memcpy(dfa.tableBuffer.contents(), table.data(),
                bytesFor<int16_t>(table.size()));
    // A frame without the cost section keeps the all-zero stand-in: its
    // zeros read as "terminates here", which gates no mask row.
    if (costs.size() == states)
      dfa.costs.assign(costs.begin(), costs.end());
    else
      dfa.costs.assign(states, 0);
    // The width-8 kernel ABI cannot bind four lane arrays per lane inside
    // Metal's buffer-index range, so the small accepting/marker/cost arrays
    // ride one per-lane sidecar in the shared Dfa.h layout.
    const uint32_t states32 = static_cast<uint32_t>(states);
    dfa.sidecarBuffer = impl_->backend.allocateBuffer(
        richengine_dfa_sidecar_bytes(states32), BufferStorage::Shared,
        "dfa-sidecar");
    auto *sidecar = static_cast<uint8_t *>(dfa.sidecarBuffer.contents());
    std::memcpy(sidecar, accepting.data(), accepting.size());
    std::memcpy(sidecar + richengine_dfa_marker_offset(states32),
                marker.data(), marker.size());
    std::memcpy(sidecar + richengine_dfa_cost_offset(states32),
                dfa.costs.data(), bytesFor<int16_t>(states));
    std::copy(eosIds.begin(), eosIds.end(), dfa.eosIds.begin());
    dfa.eosCount = static_cast<uint32_t>(eosIds.size());
    dfa.states = static_cast<uint32_t>(states);
    entry.dfa = std::move(dfa);
    // The automaton restarts at state 0; the next chain encode uploads it.
    entry.dfaState = 0;
    entry.dfaStateDirty = true;
    // A replaced automaton invalidates any span the previous one left.
    if (entry.resident)
      impl_->clearDfaForced(entry.stateLane);
  } catch (const metal::MetalAllocationError &) {
    return false;
  }
  // The return advertises GPU masks: a Forced-mode DFA is installed — its
  // state and forced spans run on-device — but the caller keeps the
  // host-mask path, so the lane reports as not GPU-masked.
  return impl_->gpuDfaMasks(entry);
}

void Runtime::end(uint64_t requestId) {
  auto found = impl_->requests.find(requestId);
  if (found == impl_->requests.end())
    return;
  // A speculative draft still in flight reads the lane's rings and reaches
  // its KV through the page table; it drains before the lane's buffers pool
  // and its extents become eviction candidates.
  impl_->settleGpuPredraft();
  // The finished stream joins the cross-request n-gram corpus while its
  // table still holds it (RICHENGINE_NGRAM_CORPUS).
  impl_->noteNgramCorpus(found->second);
  impl_->releaseImages(found->second);
  if (found->second.resident) {
    impl_->states.releaseLane(found->second.stateLane, requestId);
    impl_->pageTableBindings[found->second.stateLane] = {};
    impl_->clearDfaForced(found->second.stateLane);
  }
  impl_->requests.erase(found);
}

namespace {

// A warmup step whose lane failed (a non-finite logit row) fails the warmup
// there, with the lane's reason.
void requireLanesSucceeded(std::span<const ModelStepResult> results) {
  for (const ModelStepResult &result : results)
    if (!result.failure.empty())
      throw std::runtime_error(result.failure);
}

// Warmup runs on the startup runway the engine's KV pool allocated
// (ExecutionLimits::warmupKvPages); it never allocates KV.
uint32_t warmupRunwayPages(const kv::PageStorage &storage) noexcept {
  return ExecutionLimits::warmupKvPages *
         (storage.layout().windowedLayers ? storage.layout().blockPages() : 1);
}

void requireRunwayPages(const kv::PageStorage &storage,
                        std::span<const uint32_t> pages) {
  for (uint32_t page : pages) {
    if (page >= warmupRunwayPages(storage) || !storage.isAllocated(page)) {
      throw std::logic_error("warmup KV page " + std::to_string(page) +
                             " is outside the startup runway");
    }
  }
}

// A warmup request's batch item. Each warmup residency keeps one page list,
// so its revision stays 1.
ModelBatchItem warmupItem(uint64_t id, uint64_t position, uint32_t tokens,
                          std::span<const uint32_t> pages,
                          bool packedWindow = false) {
  auto owner =
      std::make_shared<const std::vector<uint32_t>>(pages.begin(), pages.end());
  std::shared_ptr<const std::vector<uint32_t>> windowOwner;
  std::span<const uint32_t> windowPages;
  if (packedWindow) {
    std::vector<uint32_t> windows;
    windows.reserve(pages.size());
    for (const uint32_t page : pages)
      windows.push_back(ExecutionLimits::warmupKvPages + page);
    windowOwner =
        std::make_shared<const std::vector<uint32_t>>(std::move(windows));
    windowPages = *windowOwner;
  }
  return {.requestId = id,
          .logicalPosition = position,
          .tokenCount = tokens,
          .pageTable = std::span<const uint32_t>(*owner),
          .pageTableOwner = std::move(owner),
          .windowPageTable = windowPages,
          .windowPageTableOwner = std::move(windowOwner),
          .pageTableRevision = 1};
}

} // namespace

void Runtime::prepareWarmupDecode(uint64_t requestId, uint32_t anchor) {
  // Teacher-force a valid input so EOS selected by synthetic prefill cannot
  // prevent the warmup from exercising the real draft/verify/commit graph.
  while (anchor < impl_->geometry.target.vocabularySize &&
         isStopToken(impl_->geometry, anchor))
    ++anchor;
  if (anchor >= impl_->geometry.target.vocabularySize)
    throw std::logic_error("decode warmup has no non-terminal input token");
  auto &entry = impl_->request(requestId);
  entry.pendingToken = anchor;
  entry.generatedTokens = 0;
}

uint32_t Runtime::maximumPrefillWarmupRows() const noexcept {
  for (const ops::ProjectionShape &shape : impl_->geometry.target.prefillProjections)
    if (shape.trellis) return 64;
  return ExecutionLimits::prefillTokenBudget;
}

WarmupStepResult Runtime::warmupPrefill(uint32_t rows) {
  if (!rows || rows > kPrefillRows)
    throw std::invalid_argument("invalid prefill warmup row count");
  constexpr uint64_t id = std::numeric_limits<uint64_t>::max() - 100;
  double wallSeconds = 0.0;
  std::vector<WarmupLaneResult> lanes;
  std::vector<uint32_t> warmupPrompt(rows, 0);
  ModelRequest request;
  request.id = id;
  request.prompt = warmupPrompt;
  request.maxNewTokens = 16;
  beginColdRequest(request, 0);
  try {
    std::vector<uint32_t> pages((rows + kv::kPageTokens - 1) / kv::kPageTokens);
    std::iota(pages.begin(), pages.end(), 0u);
    requireRunwayPages(impl_->kvPages, pages);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{id, rows}},
                   .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = warmupItem(id, 0, rows, pages, impl_->kvPages.layout().windowedLayers != 0);
    item.inputTokens = request.prompt;
    item.requestTokens = request.prompt;
    const auto phaseStart = AwakeClock::now();
    auto result = prefill(plan, std::span<const ModelBatchItem>(&item, 1));
    wallSeconds = std::chrono::duration<double>(AwakeClock::now() - phaseStart).count();
    requireLanesSucceeded(result);
    if (result.size() != 1 || result[0].consumedPromptTokens != rows) {
      throw std::runtime_error("prefill warmup result mismatch");
    }
    lanes.push_back({std::move(result[0]), impl_->request(id).pendingToken,
                     impl_->states.metadata(0).lengths.targetTokens});
    end(id);
  } catch (...) {
    end(id);
    throw;
  }
  return {"real " + std::to_string(rows) +
              "-row packed KV target+draft prefill [M32]",
          wallSeconds, std::move(lanes)};
}

WarmupStepResult Runtime::warmupDecodeBatch(uint32_t width) {
  if (!width || width > kLaneCount) {
    throw std::invalid_argument("invalid decode warmup width");
  }
  constexpr uint64_t firstId = std::numeric_limits<uint64_t>::max() - 110;
  // A diffusion warmup decode runs a whole canvas per lane; canvases are
  // serial, so the width ladder buys nothing — one lane covers the path.
  if (impl_->diffusion) width = 1;
  // Plan order is deliberately unrelated to state-lane order. DecodeArena
  // lanes follow the explicit BatchPlan, while recurrent and KV state stay
  // addressed by each request's state lane; batching must never assume lanes
  // 0..3.
  constexpr auto stateLaneOrder = [] {
    if constexpr (kLaneCount == 4) {
      return std::array<uint32_t, kLaneCount>{2, 0, 3, 1};
    } else {
      std::array<uint32_t, kLaneCount> order{};
      for (uint32_t lane = 0, even = 0, odd = kLaneCount / 2;
           lane < kLaneCount; ++lane) {
        if ((lane & 1) == 0)
          order[even++] = kLaneCount - 2 - lane;
        else
          order[odd++] = kLaneCount - lane;
      }
      return order;
    }
  }();
  double wallSeconds = 0.0;
  std::vector<WarmupLaneResult> lanes;
  std::array<std::vector<uint32_t>, kLaneCount> pages;
  try {
    for (uint32_t lane = 0; lane < width; ++lane) {
      std::vector<uint32_t> warmupPrompt{lane};
      ModelRequest request;
      request.id = firstId + lane;
      request.prompt = warmupPrompt;
      request.maxNewTokens = 16;
      beginColdRequest(request, stateLaneOrder[lane]);
      impl_->request(request.id).warmup = true;
      if (impl_->diffusion) {
        // The canvas writes KV into the request's own admitted pages:
        // admit the whole canvas page range up front (position 1 + 256
        // tokens → 9 pages), the way real admission does through
        // decodeAdmissionTokens.
        const uint32_t canvasPages =
            (decodeAdmissionTokens() + kv::kPageTokens) /
            kv::kPageTokens;
        pages[lane].resize(1 + canvasPages);
        std::iota(pages[lane].begin(), pages[lane].end(), lane * 16);
      } else {
        pages[lane] = {5 + lane};
      }
      requireRunwayPages(impl_->kvPages, pages[lane]);
      BatchPlan prefillPlan{.kind = WorkKind::Prefill,
                            .items = {{request.id, 1}},
                            .decodeStage = DecodeStage::Regular};
      ModelBatchItem item = warmupItem(request.id, 0, 1, pages[lane], impl_->kvPages.layout().windowedLayers != 0);
      item.inputTokens = request.prompt;
      item.requestTokens = request.prompt;
      requireLanesSucceeded(
          prefill(prefillPlan, std::span<const ModelBatchItem>(&item, 1)));
      prepareWarmupDecode(request.id, warmupPrompt.back());
    }
    BatchPlan plan;
    plan.kind = WorkKind::Decode;
    std::vector<ModelBatchItem> items;
    for (uint32_t lane = 0; lane < width; ++lane) {
      plan.items.push_back({firstId + lane, 0});
      items.push_back(warmupItem(firstId + lane, 1, 0, pages[lane], impl_->kvPages.layout().windowedLayers != 0));
    }
    const auto phaseStart = AwakeClock::now();
    auto decoded = decode(plan, items);
    wallSeconds = std::chrono::duration<double>(AwakeClock::now() - phaseStart).count();
    requireLanesSucceeded(decoded);
    bool committedEveryLane = decoded.size() == width;
    for (uint32_t lane = 0; committedEveryLane && lane < width; ++lane) {
      const auto &lengths = impl_->states.metadata(stateLaneOrder[lane]).lengths;
      // A diffusion decode commits a whole canvas, not the single anchor
      // the draft/verify arithmetic expects.
      committedEveryLane = impl_->diffusion
          ? !decoded[lane].outputTokens.empty() && lengths.targetTokens > 1
          : !decoded[lane].outputTokens.empty() &&
                lengths.targetTokens > 1 &&
                lengths.targetTokens ==
                    1 + decoded[lane].outputTokens.size() -
                        decoded[lane].outputTokensWithoutKv &&
                lengths.hasCompleteDraftWindow(
                    impl_->geometry.draft.draftWindow());
    }
    if (!committedEveryLane ||
        (!impl_->diffusion && impl_->counters.lastDecodeWidth != width)) {
      throw std::runtime_error(
          "decode warmup B" + std::to_string(width) +
          " mismatch [committed=" + std::to_string(committedEveryLane) +
          ",width=" + std::to_string(impl_->counters.lastDecodeWidth) + "]");
    }
    for (uint32_t lane = 0; lane < width; ++lane) {
      lanes.push_back({std::move(decoded[lane]),
                       impl_->request(firstId + lane).pendingToken,
                       impl_->states.metadata(stateLaneOrder[lane]).lengths.targetTokens});
      end(firstId + lane);
    }
  } catch (...) {
    for (uint32_t lane = 0; lane < width; ++lane)
      end(firstId + lane);
    throw;
  }
  return {"real B" + std::to_string(width) + " draft/verify/commit decode",
          wallSeconds, std::move(lanes)};
}

WarmupStepResult Runtime::warmupCompositeStateRestore() {
  constexpr uint64_t id = std::numeric_limits<uint64_t>::max() - 121;
  constexpr uint32_t prefixTokens = 2 * kv::kPageTokens;
  constexpr uint32_t suffixTokens = kDecodeRows;
  constexpr uint32_t promptTokens = prefixTokens + suffixTokens;
  std::vector<uint32_t> warmupPrompt(promptTokens, 2);
  ModelRequest request;
  request.id = id;
  request.prompt = warmupPrompt;
  request.maxNewTokens = 8;
  std::shared_ptr<const CompositeState> cachedState;
  double wallSeconds = 0.0;
  beginColdRequest(request, 0);
  impl_->request(id).warmup = true;
  try {
    // Deliberately non-contiguous physical ids exercise page-table lookup.
    // The diffusion canvas writes KV into the admitted page range, so its
    // warmup admits position + canvas-length pages like a real request.
    std::vector<uint32_t> pages{12, 10, 11};
    if (impl_->diffusion) {
      const uint32_t needed =
          (promptTokens + decodeAdmissionTokens() + kv::kPageTokens - 1) /
          kv::kPageTokens;
      pages.resize(needed);
      std::iota(pages.begin(), pages.end(), 3);
    }
    requireRunwayPages(impl_->kvPages, pages);
    BatchPlan plan{.kind = WorkKind::Prefill,
                   .items = {{id, prefixTokens}},
                   .decodeStage = DecodeStage::Regular};
    ModelBatchItem item = warmupItem(id, 0, prefixTokens, pages, impl_->kvPages.layout().windowedLayers != 0);
    item.inputTokens =
        std::span<const uint32_t>(request.prompt).first(prefixTokens);
    item.requestTokens = request.prompt;
    static_cast<void>(prefill(plan, std::span<const ModelBatchItem>(&item, 1)));
    wallSeconds = impl_->counters.lastPrefillWallSeconds;
    cachedState = snapshot(id);
    if (!cachedState)
      throw metal::MetalAllocationError("prefix warmup state allocation failed");
    end(id);
    beginColdRequest(request, 1);
    impl_->request(id).warmup = true;
    if (beginRestore(id, prefixTokens, cachedState, true, {}))
      throw std::logic_error("a resident state restore returned a read");
    setDraftContextPlan(id, planDraftContext(prefixTokens, promptTokens, {},
                                             impl_->geometry.draft.draftWindow()));
    const auto &restored = impl_->states.metadata(1).lengths;
    if (restored.targetTokens != prefixTokens ||
        !restored.hasCompleteDraftWindow(impl_->geometry.draft.draftWindow())) {
      throw std::runtime_error("prefix restore length mismatch");
    }

    // Continue from committed KV history. This M8 command teacher-forces a
    // new chunk, then the real speculative cycle overwrites its speculative
    // page suffix and advances only the accepted commit length.
    BatchPlan suffixPlan{.kind = WorkKind::Prefill,
                         .items = {{id, suffixTokens}},
                         .decodeStage = DecodeStage::Regular};
    ModelBatchItem suffix = warmupItem(id, prefixTokens, suffixTokens, pages, impl_->kvPages.layout().windowedLayers != 0);
    suffix.inputTokens = std::span<const uint32_t>(request.prompt)
                             .subspan(prefixTokens, suffixTokens);
    suffix.requestTokens = request.prompt;
    requireLanesSucceeded(
        prefill(suffixPlan, std::span<const ModelBatchItem>(&suffix, 1)));
    prepareWarmupDecode(id, warmupPrompt.back());
    const double continuationWallSeconds =
        impl_->counters.lastPrefillWallSeconds;
    wallSeconds += continuationWallSeconds;
    BatchPlan decodePlan{.kind = WorkKind::Decode,
                         .items = {{id, 0}},
                         .decodeStage = DecodeStage::Regular};
    ModelBatchItem decodeItem = warmupItem(id, promptTokens, 0, pages, impl_->kvPages.layout().windowedLayers != 0);
    decodeItem.requestTokens = request.prompt;
    auto decoded =
        decode(decodePlan, std::span<const ModelBatchItem>(&decodeItem, 1));
    requireLanesSucceeded(decoded);
    const double historicalDecodeWallSeconds =
        impl_->counters.lastDecodeWallSeconds;
    wallSeconds += historicalDecodeWallSeconds;
    const auto &continued = impl_->states.metadata(1).lengths;
    const bool continuedExactly =
        impl_->diffusion
            ? !decoded[0].outputTokens.empty() &&
                  continued.targetTokens > promptTokens
            : !decoded[0].outputTokens.empty() &&
                  continued.hasCompleteDraftWindow(
                      impl_->geometry.draft.draftWindow()) &&
                  continued.targetTokens > promptTokens &&
                  continued.targetTokens ==
                      promptTokens + decoded[0].outputTokens.size() -
                          decoded[0].outputTokensWithoutKv;
    if (decoded.size() != 1 || !continuedExactly) {
      throw std::runtime_error(
          "restored historical prefix did not continue exactly");
    }
    end(id);
  } catch (...) {
    end(id);
    throw;
  }
  return {"real paged-KV state restore, arbitrary page table, lane move, "
          "bounded restore continuation, and decode",
          wallSeconds, {}};
}

ModelMemoryActual Runtime::actualRuntimeMemory() const {
  return {impl_->states.actualAllocatedBytes(), impl_->prefillArena->bytes(),
          impl_->decodeArena->bytes(), impl_->states.stagingBytes()};
}

ModelTelemetry Runtime::telemetry() const noexcept {
  ModelTelemetry result = impl_->counters;
  result.stateAllocatedBytes = impl_->states.actualAllocatedBytes();
  result.idleGdnCells = impl_->states.idleCells();
  result.idleDraftRings = impl_->states.idleRings();
  result.visionArenaBytes = impl_->vision ? impl_->vision->arenaBytes() : 0;
  result.embeddingCacheBytes = impl_->embeddingCacheBytes;
  result.stateHeldImageBytes = impl_->heldRowsBytes(false);
  result.corpusDocs = impl_->ngram_.ngramCorpusDocs_.docs.size();
  result.corpusTokens = impl_->ngram_.ngramCorpusDocs_.tokens;
  result.corpusHits = impl_->ngram_.ngramCorpusDocs_.hits;
  result.corpusMisses = impl_->ngram_.ngramCorpusDocs_.misses;
  result.corpusPushes = impl_->ngram_.ngramCorpusDocs_.pushes;
  result.corpusEvictions = impl_->ngram_.ngramCorpusDocs_.evictions;
  result.corpusWeakMatches = impl_->ngram_.ngramCorpusDocs_.weakMatches;
  result.corpusDroppedStarts = impl_->ngram_.ngramCorpusDocs_.droppedStarts;
  for (const auto &[_, held] : impl_->imageRows) {
    if (const std::shared_ptr<const Impl::ImageRows> rows = held.lock())
      result.imageRowsBytes += rows->pixels.sizeBytes() + rows->embeddings.sizeBytes();
  }
  return result;
}

engine::ElasticMemory *Runtime::elasticMemory() noexcept {
  return impl_->expertElasticMemory.get();
}

uint32_t Runtime::draftWindow() const noexcept {
  return impl_->geometry.draft.draftWindow();
}

uint32_t Runtime::decodeAdmissionTokens() const noexcept {
  if (impl_->diffusion) {
    return impl_->package.descriptor.target.diffusion.canvasLength;
  }
  return ExecutionLimits::speculativeScratchTokens;
}

std::vector<ops::SwiGluProjections> aneFfnLayers(const ModelPackage &model) {
  std::vector<ops::SwiGluProjections> layers;
  std::visit(
      [&](const TargetModelWeights &weights) {
        // Every dense target's layers carry the SwiGLU projections the
        // split can take; a MoE target's routed blocks do not.
        for (const TargetLayerWeights &layer : weights.layers)
          if (const auto *ffn = std::get_if<DenseFfnWeights>(&layer.ffn))
            layers.push_back({&ffn->gateProjection, &ffn->upProjection,
                              &ffn->downProjection});
      },
      model.target);
  return layers;
}

void withPrefillArena(
    MetalBackend &backend, const ModelPackage &model, const ops::ExecutionPlans &operators, kv::Format format,
    const std::function<void(const ops::PrefillFfnBuffers &, const std::array<MetalBuffer, 2> &)> &use) {
  const PrefillArena arena(backend, RuntimeGeometry::from(model, format), operators);
  const TargetModelPrefillBuffers buffers = detail::prefillBuffers(arena, 0);
  use(buffers.ffn(), buffers.hidden);
}

void Runtime::setAneFfn(ops::FfnSplit *split) {
  impl_->aneFfn = split;
}

void Runtime::withPrefillFfn(const PrefillFfnUse &use) {
  const TargetModelPrefillBuffers buffers = detail::prefillBuffers(*impl_->prefillArena, 0);
  use(buffers.ffn(), buffers.hidden);
}

ModelMemoryPlan plannedRuntimeMemory(
    const DeviceCapabilities &device, const ModelPackage &package,
    const ops::ExecutionPlans &operators, kv::Format format,
    const std::optional<kv::Layout> &storageKvLayout) {
  requireCompatibleModelPackage(package);
  if (const auto error = device.validationError()) {
    throw std::invalid_argument(*error);
  }
  const RuntimeGeometry geometry = RuntimeGeometry::from(package, format, storageKvLayout);
  return {package.stateLayout().laneBytes(),
          plannedPrefillBytes(geometry, operators),
          plannedDecodeBytes(geometry, operators)};
}

std::unique_ptr<RuntimeModel> createRuntime(RuntimeContext context) {
  return std::make_unique<Runtime>(std::move(context));
}

} // namespace richengine::model
