#include "engine/RuntimeResources.hpp"
#include "AwakeClock.hpp"
#include "Checked.hpp"
#include "ModelPolicy.hpp"
#include "engine/cache/DiskLabels.hpp"
#include "engine/Engine.hpp"
#include "engine/StartupLog.hpp"
#include "metal/abi/ExecutionGeometry.h"
#include "model/WeightStore.hpp"
#include "TestConfig.hpp"
#include "ops/AneFfnMeasurement.hpp"
#include "ops/CoreAiFfn.hpp"

#import <Foundation/Foundation.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <utility>

namespace richengine::engine {
namespace {

static_assert(model::ExecutionLimits::maximumBatchWidth ==
              RICHENGINE_MAXIMUM_BATCH_WIDTH);
static_assert(model::ExecutionLimits::prefillTokenBudget ==
              RICHENGINE_PREFILL_TOKEN_BUDGET);
static_assert(model::ExecutionLimits::draftQueryRows ==
              RICHENGINE_DRAFT_QUERY_ROWS);
static_assert(model::ExecutionLimits::draftProposalTokens ==
              RICHENGINE_DRAFT_PROPOSAL_TOKENS);
static_assert(model::ExecutionLimits::targetVerifyRows ==
              RICHENGINE_TARGET_VERIFY_ROWS);
static_assert(model::ExecutionLimits::draftRingCapacity ==
              RICHENGINE_DRAFT_SLIDING_WINDOW);
static_assert(model::ExecutionLimits::speculativeScratchTokens ==
              RICHENGINE_SPECULATIVE_SCRATCH_TOKENS);

bool packedWindowKvEnabled() noexcept {
  const char *value = std::getenv("RICHENGINE_PACKED_WINDOW_KV");
  return value && *value && std::strcmp(value, "0") != 0;
}

// The serving cache's default RAM allowance for composite states. Qwen4Exp
// states are about 116 MiB, so this keeps roughly four resumable points plus
// their one-publication allocation runway instead of letting every unique
// request grow the process. RICHENGINE_STATE_CACHE_BYTES is a decimal byte
// count; zero means unlimited, and a malformed value keeps the default.
constexpr uint64_t kDefaultStateCacheBytes = 512 * kMiB;

uint64_t configuredStateCacheBytes() noexcept {
  const char *text = std::getenv("RICHENGINE_STATE_CACHE_BYTES");
  if (!text || !*text)
    return kDefaultStateCacheBytes;
  uint64_t value = 0;
  for (const char *digit = text; *digit; ++digit) {
    if (*digit < '0' || *digit > '9')
      return kDefaultStateCacheBytes;
    const uint64_t place = static_cast<uint64_t>(*digit - '0');
    if (value > (std::numeric_limits<uint64_t>::max() - place) / 10)
      return kDefaultStateCacheBytes;
    value = value * 10 + place;
  }
  return value;
}

// The storage layout the prototype uses. The model's attention mask moves
// sliding layers out of the base component only behind the explicit gate:
// persistent KV slots still use the linear format, and unit eviction is not
// complete yet.
[[nodiscard]] kv::Layout runtimeTargetKvLayout(
    const model::ModelDescriptor &model, kv::Format format) {
  kv::Layout layout = model.targetKvLayout;
  layout.format = format;
  if (!packedWindowKvEnabled())
    return layout;
  layout.windowedLayers = model.target.slidingAttentionOrdinalMask();
  if (!layout.windowedLayers)
    return layout;
  // TargetLayout::kvLayout deliberately leaves the pool window at zero;
  // per-layer kernel layouts derive their masks in TargetModelGeometry.
  // Packed storage needs the window here only for its unit geometry.
  layout.windowTokens = model.target.slidingWindowTokens;
  if (!layout.packedWindowGeometryValid())
    throw std::invalid_argument(
        "packed-window KV requires uniform unindexed sliding layers");
  return layout;
}

std::string errorText(RuntimeResourceStage stage, std::string_view message,
                      std::string_view budgetDescription) {
  std::ostringstream out;
  out << "runtime resource assembly failed [" << runtimeResourceStageName(stage)
      << "]: " << message;
  if (!budgetDescription.empty()) {
    out << '\n' << budgetDescription;
  }
  return out.str();
}

uint8_t hexNibble(char value) {
  if (value >= '0' && value <= '9') {
    return static_cast<uint8_t>(value - '0');
  }
  if (value >= 'a' && value <= 'f') {
    return static_cast<uint8_t>(value - 'a' + 10);
  }
  if (value >= 'A' && value <= 'F') {
    return static_cast<uint8_t>(value - 'A' + 10);
  }
  throw std::invalid_argument("manifest SHA-256 is not hexadecimal");
}

uint64_t mebibytes(uint64_t bytes) noexcept { return bytes / kMiB; }

// The startup admission rule. Deliberately independent of the model size:
// it is checked here again at every Metal operation, each image's
// allocation included, as loading and warmup build the residency up.
void requireStartupHeadroom(
    const MemoryGovernor::HostAvailableMemoryProvider &hostAvailableMemory,
    uint64_t reserveBytes, MemoryPressure pressure) {
  const std::optional<uint64_t> available = hostAvailableMemory();
  if (!available || *available <= reserveBytes ||
      pressure == MemoryPressure::Critical) {
    std::ostringstream message;
    message << "not enough free memory to start: ";
    if (!available)
      message << "host memory availability cannot be measured";
    else
      message << mebibytes(*available) << " MiB available for hot memory, "
              << mebibytes(reserveBytes) << " MiB protected for macOS, system "
              << "pressure " << memoryPressureName(pressure);
    message << "; close memory-heavy applications and retry";
    throw metal::MetalAllocationError(message.str(),
                                      metal::AllocationFailure::HostPressure);
  }
}

// The format of a persistent cache's files and of what its copies hold. A
// change to either, such as a fix to a kernel that writes KV or state, bumps
// it, so that no start takes back copies of the old one.
constexpr uint32_t kPersistentCacheFormat = 1;
// How long a start waits for the cache directory another process holds: one
// that is closing has finished its flush, or been stopped by the server, by
// then (server/runtime.py `_shutdown_grace_seconds`).
constexpr std::chrono::seconds kCacheLockWait{20};
// Another model's cache nobody opened for this long is removed.
constexpr std::chrono::hours kStaleCache{24 * 14};
// How long a start that follows an unclean end serves on probation: the
// server counts a failure within that time toward a crash loop
// (server/backend.py `CRASH_LOOP_WINDOW_SECONDS`).
constexpr std::chrono::seconds kProbation{60};

// A persistent tier's directory under root and its files, empty when another
// process holds the directory or it cannot be used: the tier then keeps
// temporary files, as without one.
PersistentCacheFiles openPersistentCache(const std::filesystem::path &root,
                                         const std::string &cacheNamespace,
                                         uint64_t kvSlotBytes, uint64_t stateSlotBytes,
                                         const std::shared_ptr<model::DiskBudget> &budget,
                                         const std::function<bool()> &cancelled) {
  try {
    PersistentCacheFiles files;
    files.directory = CacheDirectory::open(root, cacheNamespace, kCacheLockWait,
                                           kStaleCache, cancelled);
    if (!files.directory) {
      if (!cancelled || !cancelled())
        logStartup(dim("Persistent cache "), dim((root / cacheNamespace).string()),
                   " is in use by another process; ", dim("this one keeps a temporary cache."));
      return {};
    }
    const std::vector<std::byte> tag(reinterpret_cast<const std::byte *>(cacheNamespace.data()),
                                     reinterpret_cast<const std::byte *>(cacheNamespace.data()) +
                                         cacheNamespace.size());
    files.kv = std::make_shared<model::SlotFile>(
        kvSlotBytes, budget,
        model::SlotFile::Persistence{files.directory->kvSlots(), files.directory->kvRecords(),
                                     tag, sizeof(KvBlockLabel)});
    files.states = std::make_shared<model::SlotFile>(
        stateSlotBytes, budget,
        model::SlotFile::Persistence{files.directory->stateSlots(),
                                     files.directory->stateRecords(), tag, sizeof(StateLabel)});
    return files;
  } catch (const std::exception &error) {
    logStartup(dim("Persistent cache disabled ("), error.what(),
               dim("); this process keeps a temporary cache."));
    return {};
  }
}

// The layers' part of what ane::recall() keeps a calibration under: their
// shapes and formats.
std::string calibrationKey(std::span<const ops::SwiGluProjections> layers) {
  std::string key = "ane-ffn calibration";
  for (const ops::SwiGluProjections &layer : layers)
    for (const ops::Projection *projection : {layer.gate, layer.up, layer.down}) {
      const bool affine = projection->layout() == ops::WeightLayout::Affine64;
      key += " " + std::to_string(projection->outputSize) + "x" + std::to_string(projection->inputSize) + ":" +
             (affine ? "a" : "g" + std::to_string(projection->blocks().segments.front().formatId));
    }
  return key;
}

// The split's part of what the engine gives back while idle, of the split
// it runs then: none until one serves, and one that stopped gives its
// program back once more.
ReleasableMemory::Split idleSplit(std::unique_ptr<ops::FfnSplit> &split) {
  return {[&split] { return split && split->release(); },
          [&split] {
            if (split) split->restore();
          }};
}

std::array<uint8_t, 32> parseSha256(std::string_view value) {
  if (value.size() != 64) {
    throw std::invalid_argument(
        "manifest SHA-256 must contain exactly 64 hex characters");
  }
  std::array<uint8_t, 32> result{};
  for (size_t index = 0; index < result.size(); ++index) {
    result[index] = static_cast<uint8_t>((hexNibble(value[index * 2]) << 4) |
                                         hexNibble(value[index * 2 + 1]));
  }
  return result;
}

} // namespace

void requireLoadedModel(const model::ModelPackage &package) {
  if (!package.targetActualAllocatedBytes() ||
      (package.descriptor.draft.kind != model::DraftKind::Null &&
       !package.draftActualAllocatedBytes()) ||
      (package.descriptor.hasVision() && !package.visionActualAllocatedBytes()) ||
      (package.descriptor.hasSpeech() && !package.speechActualAllocatedBytes()) ||
      package.manifestFingerprintSha256.empty() ||
      package.targetManifestFingerprint().empty()) {
    throw std::invalid_argument(
        "loaded model package has incomplete allocation accounting");
  }
}

std::string_view runtimeResourceStageName(RuntimeResourceStage stage) {
  switch (stage) {
  case RuntimeResourceStage::Configuration:
    return "configuration";
  case RuntimeResourceStage::BackendCreation:
    return "backend_creation";
  case RuntimeResourceStage::CapabilityValidation:
    return "capability_validation";
  case RuntimeResourceStage::ModelLoading:
    return "model_loading";
  case RuntimeResourceStage::MemoryPlanning:
    return "memory_planning";
  case RuntimeResourceStage::StorageAllocation:
    return "storage_allocation";
  }
  return "unknown";
}

RuntimeCacheIdentity
makeRuntimeCacheIdentity(std::string_view combinedManifestSha256,
                         std::string_view targetManifestSha256,
                         std::string_view buildId,
                         kv::Layout targetKvLayout,
                         ops::WeightLayout weightLayout) {
  if (buildId.empty()) {
    throw std::invalid_argument("runtime build id is required");
  }
  if (!targetKvLayout.valid()) {
    throw std::invalid_argument("runtime target KV layout is invalid");
  }
  // Parsing rejects a malformed manifest digest before the KV pool and the
  // cache are built.
  RuntimeCacheIdentity result;
  result.modelLayoutSha256 = model::digestHex(parseSha256(combinedManifestSha256));
  result.buildId = buildId;
  result.kvLayout = targetKvLayout;
  result.targetModelSha256 = model::digestHex(parseSha256(targetManifestSha256));
  result.weightLayout = weightLayout;
  return result;
}

std::string persistentCacheNamespace(const RuntimeCacheIdentity &identity,
                                     const model::CompositeStateLayout &states) {
  const kv::Layout &kv = identity.kvLayout;
  const model::GdnStateLayout &gdn = states.target;
  const model::DraftStateLayout &draft = states.draft;
  std::ostringstream canonical;
  canonical << "richengine-persistent-cache-v" << kPersistentCacheFormat << '\n'
            << identity.modelLayoutSha256 << '\n'
            << "kv " << kv::kPageTokens << ' ' << kv.attentionLayers << ' ' << kv.kvHeads << ' '
            << kv.headDimension << ' ' << kv::formatName(kv.format) << '\n'
            << "gdn " << gdn.layers << ' ' << gdn.convolutionHistory << ' '
            << gdn.convolutionChannels << ' ' << gdn.recurrentGroups << ' ' << gdn.recurrentRows
            << ' ' << gdn.recurrentColumns << '\n'
            << "draft " << draft.layers << ' ' << draft.kvHeads << ' ' << draft.headDimension << ' '
            << RICHENGINE_DRAFT_SLIDING_WINDOW << '\n';
  // 128 bits name it.
  return model::weightDigest(canonical.str()).substr(0, 32);
}

RuntimeResourcesError::RuntimeResourcesError(RuntimeResourceStage stage,
                                             std::string message,
                                             std::string statusJson,
                                             std::string budgetDescription,
                                             RuntimeResourceFailure failure)
    : std::runtime_error(errorText(stage, message, budgetDescription)),
      stage_(stage),
      failure_(failure),
      message_(std::move(message)), statusJson_(std::move(statusJson)),
      budgetDescription_(std::move(budgetDescription)) {}

RuntimeResources::RuntimeResources(
    PersistentCacheFiles persistentCache,
    std::unique_ptr<metal::MetalBackend> backend, model::ModelPackage model,
    ops::ExecutionPlans operators, EngineMemoryPlan memoryPlan,
    RuntimeCacheIdentity cacheIdentity,
    std::unique_ptr<MemoryGovernor> memoryGovernor,
    std::unique_ptr<kv::PageStorage> kvPages,
    std::unique_ptr<model::CompositeStateStorage> stateStorage,
    std::unique_ptr<KvPageTier> kvTier,
    std::unique_ptr<KvPool> kvPool, std::unique_ptr<engine::Cache> cache,
    AneFfnStart aneFfn, kv::Format kvFormat, std::string buildId,
    std::function<bool()> cancelled, std::optional<uint64_t> hostAvailableAtStart)
    : persistentCache_(std::move(persistentCache)),
      backend_(std::move(backend)), model_(std::move(model)),
      operators_(std::move(operators)),
      memoryPlan_(std::move(memoryPlan)),
      cacheIdentity_(std::move(cacheIdentity)),
      memoryGovernor_(std::move(memoryGovernor)), kvPages_(std::move(kvPages)),
      stateStorage_(std::move(stateStorage)), kvTier_(std::move(kvTier)),
      kvPool_(std::move(kvPool)),
      cache_(std::move(cache)), aneFfn_(std::move(aneFfn.split)),
      // The split serves from the start or once set up (finishAneFfn), until
      // the engine ends.
      releasableMemory_(*model_.images, idleSplit(aneFfn_)),
      aneFfnOutcome_(aneFfn.outcome), kvFormat_(kvFormat), buildId_(std::move(buildId)),
      cancelled_(std::move(cancelled)), hostAvailableAtStart_(hostAvailableAtStart) {
  model_.images->setRestoreAdmission(memoryGovernor_->allocationAdmission(
      MemoryGovernor::AdmissionMode::PreserveHostReserve));
  if (aneFfn.outcome.kind == AneFfnOutcome::Kind::Pending) aneFfnPending_ = std::move(aneFfn);
}

void RuntimeResources::finishAneFfn(double prefillMilliseconds, model::RuntimeModel &runtime) {
  if (!aneFfnPending_) throw std::logic_error("the Neural Engine split was not left to set up");
  AneFfnTiming timing;
  timing.cancelled = cancelled_;
  timing.buffers = [&runtime](const AneFfnTiming::Use &use) { runtime.withPrefillFfn(use); };
  AneFfnFinished finished =
      engine::finishAneFfn(aneFfnModel(*backend_, model_, operators_, kvFormat_, buildId_, std::move(timing)),
                           *aneFfnPending_, prefillMilliseconds, cancelled_);
  aneFfnPending_.reset();
  aneFfn_ = std::move(finished.split);
  aneFfnOutcome_ = std::move(finished.outcome);
  runtime.setAneFfn(aneFfn_.get());
}

std::unique_ptr<RuntimeResources>
RuntimeResources::create(const RuntimeResourcesConfig &config,
                         uint32_t requestedContextTokens) {
  if (config.metallibPath.empty() || config.modelRoot.empty() ||
      !kv::validFormat(config.kvFormat) ||
      !config.model.valid() || !config.hostAvailableMemory ||
      config.buildId.empty() || !config.maximumImagePatches ||
      config.maximumImagePatches % 4 ||
      config.maximumImagePatches > ops::kMaximumImagePatches) {
    throw RuntimeResourcesError(
        RuntimeResourceStage::Configuration,
        "metallib path, model root, a valid model layout and KV format, a "
        "host memory probe, build id, and a merge-aligned image patch limit no "
        "larger than the protocol's are required");
  }
  std::unique_ptr<metal::MetalBackend> backend;
  try {
    backend = std::make_unique<metal::MetalBackend>(config.metallibPath.string(),
                                                    config.idleReleaseSeconds);
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation,
                                error.what(), {}, {},
                                resourceAllocationFailure(error.failure()));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::BackendCreation,
                                error.what());
  }

  const DeviceCapabilities &device = backend->capabilities();
  if (auto error = device.validationError()) {
    throw RuntimeResourcesError(RuntimeResourceStage::CapabilityValidation,
                                *error, deviceStatusJson(device));
  }

  const uint64_t hostReserveBytes =
      EngineMemoryPolicy::hostAvailableReserveBytes(device.physicalMemoryBytes);
  // Hot host availability, sampled at every Metal operation during startup
  // and by the governor afterwards.
  const MemoryGovernor::HostAvailableMemoryProvider &hostAvailableMemory =
      testConfig().hostAvailableMemory ? testConfig().hostAvailableMemory
                                       : config.hostAvailableMemory;
  // What other applications leave, measured before the engine takes any.
  const std::optional<uint64_t> hostAvailableAtStart = hostAvailableMemory();
  // Startup work stops on cancellation and keeps its reserve of host memory.
  const auto throwIfCancelled = [cancelled = config.cancelled] {
    if (cancelled && cancelled())
      throw metal::MetalBackendError("startup cancelled");
  };
  const auto currentPressure = [pressure = config.memoryPressure] {
    return pressure ? pressure() : MemoryPressure::Normal;
  };
  const auto admitMetalOperation = [throwIfCancelled, currentPressure,
                                    hostAvailableMemory, hostReserveBytes] {
    throwIfCancelled();
    requireStartupHeadroom(hostAvailableMemory, hostReserveBytes,
                           currentPressure());
  };
  backend->setOperationGuard(admitMetalOperation);
  // A synchronous command wait gives up when the process shuts down, also
  // after startup.
  backend->setWaitInterrupt(config.cancelled);
  // One disk quota serves KV pages and states. Without room for a state,
  // disk KV cannot preserve a restorable prefix, so the tier stays off, and
  // no state's write needs the staging buffer the plan would set aside.
  std::shared_ptr<model::DiskBudget> diskBudget;
  std::shared_ptr<model::SlotFile> stateFile;
  // The state file's slots hold a stored state of whichever form the
  // storage codes (RICHENGINE_CACHED_STATES): int8, or the running layout.
  const uint64_t stateBytes =
      model::CompositeStateStorage::storedBytes(config.model.stateLayout);
  if (config.maximumCacheDiskBytes) {
    diskBudget = std::make_shared<model::DiskBudget>(config.maximumCacheDiskBytes);
    try {
      stateFile = std::make_shared<model::SlotFile>(
          model::SlotFile::slotBytesFor(stateBytes), diskBudget);
    } catch (const std::exception &error) {
      diskBudget.reset();
      logStartup(dim("Cache disk tier disabled ("), error.what(),
                 dim("); no state staging is set aside."));
    }
  }
  // A state's write to the disk tier stages through one buffer of a state's
  // size. It is the backend's like every other, so the governor charges it
  // beside the weights and the plan sets it aside before it sizes KV.
  const uint64_t stateStagingBytes = stateFile ? stateBytes : 0;
  try {
    const uint64_t hardBudgetBytes = EngineMemoryPolicy::hardBudgetBytes(
        device.recommendedMaxWorkingSetBytes, config.maximumMemoryBytes);
    // Reject a model that cannot fit before loading its weights. Beside
    // them the plan needs at least the runtime reserves, one lane's state,
    // the KV runway and any disk tier state staging; the full plan below adds
    // the arenas.
    kv::Layout kvLayout = runtimeTargetKvLayout(config.model, config.kvFormat);
    uint64_t fixedBytes = 0;
    for (const uint64_t bytes :
         {model::modelWeightBytes(config.modelRoot, config.model, config.preferBlockWeights),
          model::kPipelineReserveBytes, model::kRuntimeOverheadReserveBytes,
          stateStagingBytes}) {
      if (!checkedAdd(fixedBytes, bytes, fixedBytes))
        fixedBytes = std::numeric_limits<uint64_t>::max();
    }
    const uint64_t requiredBytes =
        minimumRequiredBytes(fixedBytes, config.model.stateLayout.laneBytes(),
                             kvLayout)
            .value_or(std::numeric_limits<uint64_t>::max());
    if (requiredBytes > hardBudgetBytes) {
      throw RuntimeResourcesError(
          RuntimeResourceStage::MemoryPlanning,
          "model weights with the runtime reserves, one lane's state, the KV "
          "runway and any disk tier state staging require " +
              std::to_string(requiredBytes) +
              " bytes but the Metal memory budget is " +
              std::to_string(hardBudgetBytes) + " bytes",
          deviceStatusJson(device), {}, RuntimeResourceFailure::EngineCapacity);
    }
    // Fail before opening the package when the machine has no headroom at
    // all; the guard installed above keeps checking as residency grows.
    admitMetalOperation();
  } catch (const RuntimeResourcesError &) {
    throw;
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), deviceStatusJson(device), {},
                                resourceAllocationFailure(error.failure()));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), deviceStatusJson(device));
  }

  model::ModelPackage package;
  try {
    const auto started = AwakeClock::now();
    package = model::loadModelPackage(*backend, config.modelRoot, config.model, config.preferBlockWeights);
    requireLoadedModel(package);
    const std::chrono::duration<double> loading = AwakeClock::now() - started;
    logStartup(dim("Weights loaded in "), std::fixed, std::setprecision(2),
               loading.count(), dim(" s."));
    logStartup(dim("Draft · "), accent(model::draftKindName(package.descriptor.draft.kind)), dim("."));
    if (config.preferBlockWeights &&
        package.weightLayout != ops::WeightLayout::Block32)
      logStartup(dim("Weight layout · "), accent("affine"),
                 dim(" (this model has no block kernel form)."));
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), deviceStatusJson(device), {},
                                resourceAllocationFailure(error.failure()));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), deviceStatusJson(device));
  }

  // Memory planning must size the arenas with the same merged policy the
  // runtime later allocates with: install the loaded descriptor's maker
  // tuning now, before ExecutionPlans or plannedRuntimeMemory consult
  // modelPolicy(). A maker-promoted knob the env-only default slot misses
  // (prefillFastInt8) otherwise plans small while the arena allocates large,
  // and the startup memory audit fails. Runtime's ctor re-installs the
  // identical resolution; a serving process binds one model either way.
  model::installModelPolicy(package.descriptor.tuning);

  // One plan owner is used both before allocation and during encoding. The
  // engine lends it to model execution without inspecting its plans.
  ops::ExecutionPlans operators(device, config.moeUnionCap,
                                package.descriptor.family,
                                package.descriptor.name);
  const kv::Layout targetKvLayout =
      runtimeTargetKvLayout(package.descriptor, config.kvFormat);
  model::ModelMemoryPlan modelMemoryPlan;
  try {
    modelMemoryPlan = model::plannedRuntimeMemory(device, package, operators,
                                                  config.kvFormat, targetKvLayout);
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(
        RuntimeResourceStage::MemoryPlanning,
        std::string("model allocated-size plan is invalid: ") + error.what(),
        deviceStatusJson(device));
  }
  // The engine's memory plan, with `aneFfnBytes` set aside for the prefill
  // FFN's Neural Engine split.
  const auto planMemory = [&](uint64_t aneFfnBytes) {
    ModelMemoryFootprint footprint{
        package.targetPlannedAllocatedBytes(),
        package.draftActualAllocatedBytes(),
        package.visionActualAllocatedBytes(),
        modelMemoryPlan,
        package.descriptor.draft.kind != model::DraftKind::Null,
        stateStagingBytes,
        aneFfnBytes,
        package.stateLayout().target.cellBytes() > 0,
    };
    ModelMemoryProfile modelProfile{
        package.name(), package.maximumContextTokens(),
        targetKvLayout, footprint,
        package.descriptor.target.slidingWindowTokens};
    return evaluateEngineMemoryPlan(device, modelProfile, config.maximumMemoryBytes);
  };
  EngineMemoryPlanResult planResult = planMemory(0);
  if (!planResult.plan) {
    throw RuntimeResourcesError(
        RuntimeResourceStage::MemoryPlanning, planResult.status.message,
        planResult.status.toStatusJson(), planResult.status.describe());
  }
  EngineMemoryPlan memoryPlan = std::move(*planResult.plan);

  RuntimeCacheIdentity cacheIdentity;
  try {
    cacheIdentity = makeRuntimeCacheIdentity(
        package.manifestFingerprintSha256,
        package.targetManifestFingerprint(), config.buildId,
        targetKvLayout, package.weightLayout);
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::ModelLoading,
                                error.what(), memoryPlan.toStatusJson(),
                                memoryPlan.breakdown().describe());
  }

  try {
    // The governor holds the complete Metal footprint to the hard budget. The
    // plan budgets pipelines and driver allocations inside the pipeline and
    // allocator reserves, so memory outside the backend's buffers is charged
    // only beyond them, and elastic state and KV never grow into them. The
    // split only moves bytes from KV to fixed runtime memory, so the governor
    // is the same with it or without.
    auto memoryGovernor = std::make_unique<MemoryGovernor>(
        *backend, memoryPlan.breakdown().hardBudgetBytes, hostReserveBytes, hostAvailableMemory,
        memoryPlan.breakdown().pipelineReserveBytes + memoryPlan.breakdown().runtimeOverheadReserveBytes);
    if (config.memoryPressure)
      memoryGovernor->setPressure(config.memoryPressure());
    logStartup(dim("Kernel policy for GPU family "), device.appleGpuFamily,
               dim(" with "), device.gpuCoreCount, dim(" cores."));
    AneFfnStart aneFfn =
        startAneFfn(aneFfnModel(*backend, package, operators, config.kvFormat, config.buildId,
                                {.cancelled = config.cancelled}),
                    config.aneFfn,
                    requestedContextTokens, planMemory, config.cancelled);
    if (aneFfn.plan)
      memoryPlan = std::move(*aneFfn.plan);
    const EngineMemoryBreakdown &budget = memoryPlan.breakdown();

    // Page ids for every extent the hard budget could hold: the governor,
    // never the id range, limits the pool.
    const uint64_t poolExtents = std::min<uint64_t>(
        (budget.hardBudgetBytes + budget.kvExtentBytes - 1) / budget.kvExtentBytes,
        std::numeric_limits<uint32_t>::max() / budget.kvExtentPages);
    auto kvPages = std::make_unique<kv::PageStorage>(
        *backend, memoryGovernor->allocationAdmission(), targetKvLayout,
        static_cast<uint32_t>(poolExtents * budget.kvExtentPages), budget.kvExtentPages);
    auto kvPool = std::make_unique<KvPool>(
        *kvPages, model::ExecutionLimits::warmupKvPages * targetKvLayout.blockPages());
    // A persistent tier keeps its files in a cache directory of its own.
    // When another process holds it or it cannot be used, the tier keeps
    // temporary files, as without one.
    PersistentCacheFiles persistentCache;
    if (stateFile && !config.persistentCacheRoot.empty()) {
      persistentCache = openPersistentCache(
          config.persistentCacheRoot,
          persistentCacheNamespace(cacheIdentity, package.stateLayout()),
          model::SlotFile::slotBytesFor(kvPages->bytesPerPage()), stateFile->slotBytes(),
          diskBudget, config.cancelled);
      if (persistentCache.directory)
        stateFile = persistentCache.states;
    }
    auto stateStorage = std::make_unique<model::CompositeStateStorage>(
        *backend, memoryGovernor->allocationAdmission(), package.stateLayout(),
        stateFile);
    std::unique_ptr<KvPageTier> kvTier;
    if (diskBudget) {
      try {
        const uint64_t slotBytes = model::SlotFile::slotBytesFor(kvPages->bytesPerPage());
        kvTier = std::make_unique<KvPageTier>(
            *kvPages, persistentCache.kv
                          ? persistentCache.kv
                          : std::make_shared<model::SlotFile>(slotBytes, diskBudget));
        logStartup(dim(persistentCache.directory ? "Persistent cache tier: " : "Cache disk tier: "),
                   config.maximumCacheDiskBytes / kMiB, dim(" MiB for KV pages of "),
                   slotBytes / 1024, dim(" KiB and states of "), stateBytes / kMiB,
                   dim(" MiB; a state's write stages through "), stateStagingBytes / kMiB,
                   dim(" MiB of the memory plan."));
      } catch (const std::exception &error) {
        // The persistent files are open by now; without the tier nothing
        // would keep or replace their copies.
        if (persistentCache.directory)
          throw;
        logStartup(dim("Cache disk KV storage disabled; state storage remains enabled ("),
                   error.what(), dim(")."));
      }
    }
    auto cache = std::make_unique<engine::Cache>(
        *kvPool, kvTier.get(), diskBudget, targetKvLayout.windowUnitPages(),
        targetKvLayout.windowPages(), configuredStateCacheBytes());

    if (stateStorage->actualAllocatedBytes() != 0) {
      throw std::runtime_error("lane state was allocated eagerly");
    }
    metal::MetalMemoryStats memory = backend->memoryStats();
    if (!backend->healthy()) {
      throw std::runtime_error(
          "Metal backend became unhealthy during resource allocation: " +
          backend->unhealthyReason());
    }
    if (memory.allocatedBytes > budget.hardBudgetBytes ||
        memory.deviceCurrentAllocatedBytes > budget.hardBudgetBytes) {
      throw std::runtime_error(
          "base Metal allocation exceeds immutable hard budget");
    }

    auto result = std::unique_ptr<RuntimeResources>(new RuntimeResources(
        std::move(persistentCache), std::move(backend), std::move(package),
        std::move(operators), std::move(memoryPlan), std::move(cacheIdentity),
        std::move(memoryGovernor), std::move(kvPages), std::move(stateStorage),
        std::move(kvTier), std::move(kvPool), std::move(cache),
        std::move(aneFfn), config.kvFormat, config.buildId, config.cancelled, hostAvailableAtStart));
    result->adoptPersistentCache();
    return result;
  } catch (const metal::MetalAllocationError &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation,
                                error.what(), memoryPlan.toStatusJson(),
                                memoryPlan.breakdown().describe(),
                                resourceAllocationFailure(error.failure()));
  } catch (const std::exception &error) {
    throw RuntimeResourcesError(RuntimeResourceStage::StorageAllocation,
                                error.what(), memoryPlan.toStatusJson(),
                                memoryPlan.breakdown().describe());
  }
}

RuntimeResources::~RuntimeResources() {
  stopProbation();
  if (persistentCache_.directory) {
    persistentCache_.kv->seal();
    persistentCache_.states->seal();
  }
}

void RuntimeResources::adoptPersistentCache() {
  if (!persistentCache_.directory)
    return;
  CacheDirectory &directory = *persistentCache_.directory;
  if (!directory.coldReason().empty())
    logStartup(dim("Persistent cache emptied: "), directory.coldReason(), dim("."));
  std::vector<PersistedKv> blocks;
  for (const model::SlotRecord &record : persistentCache_.kv->records())
    blocks.push_back({record.label, [this, record] { return kvTier_->adopt(record); }});
  std::vector<PersistedState> states;
  for (const model::SlotRecord &record : persistentCache_.states->records())
    states.push_back({record.label, [this, record](uint32_t tokens) {
                        return stateStorage_->adopt(record, tokens);
                      }});
  const CacheAdoption adoption = cache_->adopt(std::move(blocks), std::move(states));
  persistentCache_.kv->finishAdoption();
  persistentCache_.states->finishAdoption();
  logStartup(dim("Persistent cache "), dim(directory.path().string()), dim(": took back "),
             adoption.states, dim(" restore points over "), adoption.blocks,
             dim(" KV blocks ("), adoption.bytes / kMiB, dim(" MiB); left "),
             adoption.dropped, dim(" copies behind."),
             directory.uncleanExit()
                 ? " The last process did not stop cleanly: this one serves on probation for "
                   "its first minute."
                 : "");
}

void RuntimeResources::beginServing() {
  CacheDirectory *directory = persistentCache_.directory.get();
  if (!directory)
    return;
  const bool probation = directory->uncleanExit();
  try {
    directory->beginServing(probation);
  } catch (const std::exception &error) {
    logStartup(dim("Persistent cache cannot mark this process serving ("), error.what(),
               dim("); the next start will not know how it ended."));
    return;
  }
  if (!probation)
    return;
  probation_ = std::thread([this, directory] {
    std::unique_lock lock(probationMutex_);
    if (probationWake_.wait_until(lock, AwakeClock::now() + kProbation,
                                  [this] { return probationStopped_; }))
      return;
    try {
      directory->endProbation();
    } catch (const std::exception &error) {
      logStartup(dim("Persistent cache probation did not end ("), error.what(), dim(")."));
    }
  });
}

void RuntimeResources::stopProbation() noexcept {
  {
    std::lock_guard lock(probationMutex_);
    probationStopped_ = true;
  }
  probationWake_.notify_all();
  if (probation_.joinable())
    probation_.join();
}

bool RuntimeResources::closePersistentCache() {
  if (!persistentCache_.directory)
    return true;
  stopProbation();
  cache_->relabelStates();
  // Each file runs its operations in order: the writes and labels submitted
  // before land first.
  const auto kv = persistentCache_.kv->synchronize({});
  const auto states = persistentCache_.states->synchronize({});
  const bool kvSynchronized = kv->wait();
  if (!states->wait() || !kvSynchronized)
    return false;
  try {
    persistentCache_.directory->close();
  } catch (const std::exception &) {
    return false;
  }
  return true;
}

model::RuntimeContext RuntimeResources::modelContext() noexcept {
  return {
      *backend_,
      model_,
      *kvPages_,
      *stateStorage_,
      operators_,
      aneFfn_.get(),
  };
}

AneFfnSnapshot RuntimeResources::aneFfnSnapshot() const {
  if (!aneFfn_)
    return {.reason = aneFfnOutcome_.reason};
  const bool stopped = aneFfn_->retired();
  const ops::FfnSplit::Served &served = aneFfn_->served();
  return {stopped ? AneFfnSnapshot::State::Stopped : AneFfnSnapshot::State::Split,
          stopped ? aneFfn_->reason() : aneFfnOutcome_.reason,
          aneFfn_->share(),
          aneFfn_->minimumRows(),
          served.commands,
          served.evaluations,
          served.milliseconds};
}

ActualMemoryReport RuntimeResources::actualMemoryReport(
    const model::ModelMemoryActual &modelMemory) const {
  ActualMemoryReport report;
  report.targetWeightsBytes = model_.targetActualAllocatedBytes();
  report.draftWeightsBytes = model_.draftActualAllocatedBytes();
  report.visionWeightsBytes = model_.visionActualAllocatedBytes();
  report.stateAllocatedBytes = modelMemory.stateActualAllocatedBytes;
  report.sharedPrefillBytes = modelMemory.sharedPrefillActualAllocatedBytes;
  report.sharedDecodeBytes = modelMemory.sharedDecodeActualAllocatedBytes;
  if (kvPool_->allocatedBytes() != kvPages_->actualAllocatedBytes()) {
    throw std::logic_error("the KV pool and its storage disagree on allocated extents");
  }
  report.kvAllocatedBytes = kvPool_->allocatedBytes();
  report.stateStagingBytes = modelMemory.stateStagingBytes;
  report.aneFfnBytes = aneFfn_ ? aneFfn_->allocatedBytes() : 0;
  // Optional warmup may end with a rolled-back allocation and no subsequent
  // command. Refresh the current counts after that rollback; peaks stay intact.
  metal::MetalMemoryStats memory = backend_->refreshMemoryStats();
  report.backendAllocatedBytes = memory.allocatedBytes;
  report.deviceCurrentAllocatedBytes = memory.deviceCurrentAllocatedBytes;
  report.devicePeakAllocatedBytes = memory.devicePeakAllocatedBytes;
  // A capacity-limited warmup can roll back a partial allocation before it
  // returns a result; the backend's own high-water mark keeps it.
  report.backendPeakAllocatedBytes = memory.peakAllocatedBytes;
  return report;
}

AneFfnModel aneFfnModel(metal::MetalBackend &backend, const model::ModelPackage &package,
                        const ops::ExecutionPlans &operators, kv::Format format, std::string_view buildId,
                        AneFfnTiming timing) {
  auto layers = std::make_shared<const std::vector<ops::SwiGluProjections>>(model::aneFfnLayers(package));
  AneFfnModel model;
  model.dense = !layers->empty();
  // The d1 decision models serve one forward per judgment; a d1 given
  // (RICHENGINE_ANE_D1) is their opt-in.
  model.decisionModel = package.descriptor.family == "d1-3B" ||
                        package.descriptor.family == "d1-omni" ||
                        package.descriptor.family == "d1-2B";
  if (!model.dense) return model;
  const char *reason = ops::AneFfn::unsupported(*layers);
  const char *coreaiReason = ops::CoreAiFfn::unsupported(*layers);
  if (reason && coreaiReason) {
    model.unsupported = reason;
    return model;
  }
  // The private program's constraints are its rotation conv's; the CoreAI
  // split's W8A16 function splits what those reject (a hidden size no whole
  // rotation block covers). A coreai given then still gets a split; the
  // private path's own selection reports the reason below.
  if (reason) model.unsupported = reason;
  model.units = reason ? ops::CoreAiFfn::units(*layers) : ops::AneFfn::units(*layers);
  model.layers = static_cast<uint32_t>(layers->size());
  if (reason) {
    if (!coreaiReason) {
      model.plannedBytesCoreAi = [layers](uint32_t aneUnits) {
        return ops::CoreAiFfn::plannedBytes(*layers, aneUnits);
      };
      const auto onArenaCore = [&backend, &package, &operators, format,
                                buffers = timing.buffers](const AneFfnTiming::Use &use) {
        if (buffers)
          buffers(use);
        else
          model::withPrefillArena(backend, package, operators, format, use);
      };
      model.prepareCoreAi = [&backend, layers, onArenaCore](uint32_t aneUnits) {
        AneFfnPrepared prepared;
        onArenaCore([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
          prepared.split = std::make_unique<ops::CoreAiFfn>(backend, *layers, aneUnits);
          prepared.error = prepared.split->verify(*layers, ffn, hidden);
        });
        return prepared;
      };
      model.recall = [](uint32_t) { return std::optional<ops::ane_ffn::Calibration>{}; };
      model.remember = [](uint32_t, const ops::ane_ffn::Calibration &) { return true; };
      model.healthy = [&backend] { return backend.healthy(); };
      return model;
    }
  }
  model.unavailable = [] { return ane::unavailable(); };
  // The plan reserves the larger of either kind's share (Shares::most —
  // ops::AneFfn::plannedBytes).
  model.plannedBytes = [layers](uint32_t aneUnits) {
    return ops::AneFfn::plannedBytes(*layers, {aneUnits, aneUnits});
  };
  const auto on = [&backend, &package, &operators, format, buffers = timing.buffers](const AneFfnTiming::Use &use) {
    if (buffers)
      buffers(use);
    else
      model::withPrefillArena(backend, package, operators, format, use);
  };
  const ops::Linear &linear = operators.linear();
  const std::function<bool()> cancelled = timing.cancelled;
  // A measurement of the split on the buffers `on` hands it.
  const auto measured = [&backend, &linear, layers, cancelled, on](const auto &measure) {
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      ops::ane_ffn::Measurement measurement(backend, linear, *layers, ffn, hidden, cancelled);
      measure(measurement);
    });
  };
  model.time = [measured] {
    ops::ane_ffn::Timings timings;
    measured([&](ops::ane_ffn::Measurement &measurement) { timings = measurement.time(); });
    return timings;
  };
  model.timeAt = [measured](uint32_t aneUnits) {
    ops::ane_ffn::Timing at;
    measured([&](ops::ane_ffn::Measurement &measurement) { at = measurement.time(aneUnits); });
    return at;
  };
  model.prepare = [&backend, &linear, layers, cancelled, on](ops::AneFfn::Shares shares,
                                                          ops::AneFfn::Rows rows,
                                                          bool timeChunks) {
    AneFfnPrepared prepared;
    on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
      // The chunks are timed on a split of their own, of the same program,
      // before this one is made, so that no two splits are held at once.
      if (timeChunks)
        prepared.chunks =
            ops::ane_ffn::Measurement(backend, linear, *layers, ffn, hidden, cancelled).chunks(shares);
      prepared.split =
          std::make_unique<ops::AneFfn>(backend, linear, *layers, shares, rows, cancelled);
      prepared.error = prepared.split->verify(*layers, ffn, hidden);
    });
    return prepared;
  };
  // The CoreAI given's split (RICHENGINE_COREAI_FFN), where the layers take
  // it: a shim or asset it lacks makes prepareCoreAi's split throw, which
  // the start reports as unavailable.
  if (!ops::CoreAiFfn::unsupported(*layers)) {
    model.plannedBytesCoreAi = [layers](uint32_t aneUnits) {
      return ops::CoreAiFfn::plannedBytes(*layers, aneUnits);
    };
    model.prepareCoreAi = [&backend, layers, on](uint32_t aneUnits) {
      AneFfnPrepared prepared;
      on([&](const ops::PrefillFfnBuffers &ffn, const std::array<metal::MetalBuffer, 2> &hidden) {
        prepared.split = std::make_unique<ops::CoreAiFfn>(backend, *layers, aneUnits);
        prepared.error = prepared.split->verify(*layers, ffn, hidden);
      });
      return prepared;
    };
  }
  const std::string key = calibrationKey(*layers) + " device " + backend.capabilities().deviceName +
                          " cores " + std::to_string(backend.capabilities().gpuCoreCount) + " macos " +
                          [[NSProcessInfo processInfo] operatingSystemVersionString].UTF8String + " build " +
                          std::string(buildId) + " most ";
  model.recall = [key](uint32_t maxAneUnits) -> std::optional<ops::ane_ffn::Calibration> {
    const std::optional<std::string> line = ane::recall(key + std::to_string(maxAneUnits));
    return line ? ops::ane_ffn::Calibration::parse(*line) : std::nullopt;
  };
  model.remember = [key](uint32_t maxAneUnits, const ops::ane_ffn::Calibration &calibration) {
    return ane::remember(key + std::to_string(maxAneUnits), calibration.text());
  };
  model.healthy = [&backend] { return backend.healthy(); };
  return model;
}

void connectToGovernor(EngineConfig &config, MemoryGovernor &governor) {
  config.growthPaused = [&governor] {
    return !governor.snapshot().hostGrowthAllowed;
  };
  config.serving = [&governor](bool serving) { governor.setServing(serving); };
}

} // namespace richengine::engine
