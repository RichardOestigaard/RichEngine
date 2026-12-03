// The nemotron_h_moe target's GGUF loader and its layer encoder
// (model/Nemotron.hpp). The HF reference is transformers'
// modeling_nemotron_h.py (NemotronHMamba2Mixer, the NemotronHMoE block);
// llama.cpp's nemotron-h.cpp shows the same layout on the GGUF this
// loader plans.
#include "model/GgufExpertStream.hpp"
#include "model/GgufTarget.hpp"
#include "model/ExpertArena.hpp"
#include "model/ExpertLookaheadControl.hpp"
#include "model/ExpertMajorSchedule.hpp"
#include "model/Nemotron.hpp"
#include "model/NemotronStreaming.hpp"
#include "model/SsdReaders.hpp"
#include "model/TargetLayerEncoder.hpp"
#include "model/TargetLoader.hpp"
#include "model/TargetModelGemmaHelpers.hpp"
#include "model/TargetWeights.hpp"
#include "ops/KernelNames.hpp"
#include "ops/Linear.hpp"
#include "ops/Mamba2.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/RowCopy.hpp"
#include "AwakeClock.hpp"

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
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace richengine::model {
namespace {

// The nemotron_h_moe additions to requireTargetLayout's checks: the two
// layer masks name every block exactly once, and the Mamba-2 geometry
// agrees with the packed in_proj and the conv input it splits into.
void requireNemotronLayout(const TargetLayout &layout) {
  requireTargetLayout(layout, /*affine=*/false);
  if (layout.mambaHeadDimension != 64 || layout.mambaGroups != 8 ||
      layout.mambaStateSize != 128 ||
      layout.mambaInnerSize != layout.mambaHeads * layout.mambaHeadDimension ||
      layout.mambaTimeStepRank != layout.mambaHeads ||
      layout.convolutionDimension !=
          layout.mambaInnerSize +
              2 * layout.mambaGroups * layout.mambaStateSize ||
      layout.convolutionTaps != 4 ||
      layout.packedGdnWidth !=
              (layout.mambaInnerSize + layout.convolutionDimension +
               layout.mambaTimeStepRank + 255) /
                  256 * 256 ||
      layout.attentionLayerCount() + layout.moeLayerCount() +
              layout.gdnStateLayout().layers !=
          layout.layers)
    throw WeightStoreError("nemotron target layout is inconsistent");
}

// A Mamba-2 block's mixer sections: the padded fused in_proj, the
// taps-major conv kernel and its bias, the raw ssm_a (the kernels apply
// -exp), the D skip, the dt bias, the grouped gated norm and the out
// projection.
Mamba2MixerWeights readMambaMixer(WeightFile &file,
                                  const BlockTargetFormat &format,
                                  const TargetLayout &layout) {
  Mamba2MixerWeights mamba;
  mamba.inputProjection =
      format.projection(file, layout.packedGdnWidth, layout.hiddenSize,
                        "mamba-input");
  mamba.convolutionWeights =
      file.section(uint64_t{layout.convolutionDimension} *
                       layout.convolutionTaps * sizeof(uint16_t),
                   "mamba-convolution");
  mamba.convolutionBias = file.section(
      uint64_t{layout.convolutionDimension} * sizeof(uint16_t),
      "mamba-convolution-bias");
  mamba.decay = file.section(
      uint64_t{layout.mambaHeads} * sizeof(float), "mamba-decay");
  mamba.skip = file.section(
      uint64_t{layout.mambaHeads} * sizeof(float), "mamba-skip");
  mamba.timeBias = file.section(
      uint64_t{layout.mambaHeads} * sizeof(uint16_t), "mamba-time-bias");
  mamba.mixerNorm = format.norm(
      file, layout.mambaInnerSize, "mamba-norm");
  mamba.mixerNorm.rmsEpsilon = layout.rmsEpsilon;
  mamba.outputProjection =
      format.projection(file, layout.hiddenSize, layout.mambaInnerSize,
                        "mamba-output");
  return mamba;
}

// A plain GQA attention block: the fused QKV and the out projection; no
// per-head norms, no gate rows.
AttentionMixerWeights readNemotronAttention(
    WeightFile &file, const BlockTargetFormat &format,
    const MixerGeometry &geometry) {
  AttentionMixerWeights attention;
  attention.inputProjection =
      format.fused(file, geometry.packedFullWidth, geometry.hiddenSize,
                   "attention-input", {"attn-q", "attn-k", "attn-v"});
  attention.outputProjection = format.projection(
      file, geometry.hiddenSize, geometry.attentionWidth,
      "attention-output");
  return attention;
}

// A one-segment block projection view of an encoder-side MoE tensor (the
// latent pair, or Bolt's shared expert). The segment handles copy; the layer
// image remains their owner.
ops::Projection moeSegmentProjection(const ops::QuantizedSegment &segment) {
  if (!segment.plane0 || !segment.outputSize || !segment.inputSize)
    throw WeightStoreError("LatentMoE projection segment is empty");
  return {segment.outputSize, segment.inputSize,
          ops::BlockWeights{{segment}}};
}

// The ungated relu-squared MoE block: the F32 router, the F32 per-expert
// selection bias, the expert up/down slabs and the ungated shared
// expert's — the gate slab slots stay empty. Bolt's images then carry the
// latent down/up projections, which Lightning's do not.
ops::MoeWeights readNemotronMoe(WeightFile &file, bool latent, bool streamed) {
  ops::BlockMoeWeights block;
  block.router = readQuantizedSegment(file, "router");
  block.expertBias = readQuantizedSegment(file, "expert-bias");
  if (streamed) {
    block.up.routed = readStreamedQuantizedSegment(file, "experts-up");
    block.down.routed = readStreamedQuantizedSegment(file, "experts-down");
  } else {
    block.up.routed = readQuantizedSegment(file, "experts-up");
    block.down.routed = readQuantizedSegment(file, "experts-down");
  }
  block.up.shared = readQuantizedSegment(file, "shared-expert-up");
  block.down.shared = readQuantizedSegment(file, "shared-expert-down");
  if (latent) {
    block.latentDown = readQuantizedSegment(file, "latent-down");
    block.latentUp = readQuantizedSegment(file, "latent-up");
  }
  return ops::MoeWeights{std::move(block)};
}

struct NemotronExpertStreaming final {
  static constexpr uint32_t kMaxAsyncBatches = 4;

  struct DecodeLayerEvents final {
    metal::SharedEvent routeReady;
    metal::SharedEvent predictionReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches> hitsReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches> stageReady;
    std::array<metal::SharedEvent, kMaxAsyncBatches - 1> passDone;
    uint64_t serial = 0;
  };

  struct AsyncStageJob final {
    uint32_t layer = 0;
    ExpertArena *arena = nullptr;
    PackedExpertStore *store = nullptr;
    std::vector<uint32_t> ids;
    uint64_t load = 0;
    bool finalBatch = false;
    uint32_t tableIndex = 0;
    metal::SharedEvent hitsReady;
    metal::SharedEvent ready;
    uint64_t value = 0;
    AwakeClock::time_point enqueued{};
  };

  struct LookaheadJob final {
    PackedExpertStore *store = nullptr;
    std::vector<uint32_t> ids;
    uint64_t prefetchEpoch = UINT64_MAX;
  };

  struct PredictionBuffers final {
    metal::MetalBuffer scores;
    metal::MetalBuffer ids;
    metal::MetalBuffer weights;
    metal::MetalBuffer tokenHidden;
    metal::MetalBuffer tokenPrevious;
    metal::MetalBuffer tokenValid;
    uint32_t rows = 0;
    uint32_t tokenRows = 0;
  };

  NemotronExpertStreaming();
  ~NemotronExpertStreaming();
  NemotronExpertStreaming(const NemotronExpertStreaming &) = delete;
  NemotronExpertStreaming &operator=(const NemotronExpertStreaming &) = delete;

  void enqueueStage(AsyncStageJob job);
  void workerMain();
  void enqueueLookahead(LookaheadJob job);
  void lookaheadMain();
  void updateVictimScores(uint32_t layer, std::span<const uint32_t> ids,
                          uint32_t expertCount, ExpertArena *arena);

  std::shared_ptr<SsdReaders> readers;
  std::vector<std::unique_ptr<PackedExpertStore>> stores;
  std::vector<std::unique_ptr<ExpertArena>> arenas;
  std::vector<DecodeLayerEvents> decodeEvents;
  std::vector<PredictionBuffers> predictions;
  std::atomic<uint64_t> load{0};
  std::atomic<uint64_t> asyncStageFailures{0};
  std::atomic<uint64_t> asyncStageBatches{0};
  std::atomic<uint64_t> asyncStageNs{0};
  float offload = 0.0F;

  std::mutex workerMutex;
  std::condition_variable workerWake;
  std::deque<AsyncStageJob> workerJobs;
  bool workerStopping = false;
  std::thread worker;
  std::mutex lookaheadMutex;
  std::condition_variable lookaheadWake;
  std::deque<LookaheadJob> lookaheadJobs;
  bool lookaheadStopping = false;
  std::thread lookaheadWorker;
  // Decayed exact-routing frequencies used only to rank cold victim slots.
  // Exact routing remains authoritative; this changes replacement, never
  // which experts execute.
  std::mutex victimMutex;
  std::vector<std::vector<float>> victimScores;
};

// Optional experimental per-layer arena-slot profile. The file is a simple
// whitespace-separated list of `layer slots`; absent layers keep proportional
// sizing. This redistributes a fixed expert-memory budget using measured
// per-layer reuse locality. It never changes routing or output.
const std::unordered_map<uint32_t, uint32_t> &expertCapacityProfile() {
  static const std::unordered_map<uint32_t, uint32_t> profile = [] {
    std::unordered_map<uint32_t, uint32_t> result;
    const char *path = std::getenv("RICHENGINE_EXPERT_CAPACITY_PROFILE");
    if (!path || !*path) return result;
    std::ifstream in(path);
    if (!in)
      throw WeightStoreError(std::string("expert capacity profile cannot be read: ") + path);
    uint32_t layer = 0, slots = 0;
    while (in >> layer >> slots) result[layer] = slots;
    if (!in.eof())
      throw WeightStoreError(std::string("expert capacity profile is malformed: ") + path);
    return result;
  }();
  return profile;
}

bool expertCapacityWaterfillEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_CAPACITY_WATERFILL");
    return !(value && *value && std::string_view(value) == "0");
  }();
  return enabled;
}

struct BoltCapacityReference {
  uint32_t layer;
  uint32_t experts;
  uint32_t slots;
};

// Median cross-domain capacity waterfill for the Bolt expert-stream shape.
// Unlike static expert-frequency placement, this encodes only each layer's
// temporal-reuse elasticity. Leave-one-domain-out validation retained the
// miss reduction on the held-out workload. Values are the reference solution
// at sixty percent aggregate expert residency.
constexpr std::array kBoltCapacityReference = {
    BoltCapacityReference{1, 240, 240},   BoltCapacityReference{3, 240, 240},
    BoltCapacityReference{5, 240, 240},   BoltCapacityReference{8, 304, 304},
    BoltCapacityReference{10, 240, 240},  BoltCapacityReference{12, 240, 240},
    BoltCapacityReference{14, 240, 240},  BoltCapacityReference{17, 304, 289},
    BoltCapacityReference{19, 304, 289},  BoltCapacityReference{21, 432, 249},
    BoltCapacityReference{23, 432, 193},  BoltCapacityReference{26, 240, 225},
    BoltCapacityReference{28, 432, 329},  BoltCapacityReference{30, 304, 257},
    BoltCapacityReference{32, 304, 225},  BoltCapacityReference{34, 432, 121},
    BoltCapacityReference{37, 368, 193},  BoltCapacityReference{39, 368, 241},
    BoltCapacityReference{41, 368, 129},  BoltCapacityReference{43, 432, 161},
    BoltCapacityReference{45, 368, 193},  BoltCapacityReference{48, 496, 209},
    BoltCapacityReference{50, 432, 305},  BoltCapacityReference{52, 240, 217},
    BoltCapacityReference{54, 368, 273},  BoltCapacityReference{56, 368, 297},
    BoltCapacityReference{59, 304, 273},  BoltCapacityReference{61, 240, 225},
    BoltCapacityReference{63, 240, 209},  BoltCapacityReference{65, 240, 209},
    BoltCapacityReference{67, 240, 209},  BoltCapacityReference{70, 368, 193},
    BoltCapacityReference{72, 368, 161},  BoltCapacityReference{74, 432, 169},
    BoltCapacityReference{76, 432, 121},  BoltCapacityReference{79, 496, 161},
    BoltCapacityReference{81, 432, 193},  BoltCapacityReference{83, 432, 217},
    BoltCapacityReference{85, 496, 241},  BoltCapacityReference{87, 368, 297},
};

std::optional<uint32_t> boltCapacityReferenceSlots(uint32_t layer,
                                                   uint32_t experts,
                                                   double residentShare) {
  // The measured reference is for resident share .60 (offload 40). Keep the
  // default narrow rather than extrapolating an unmeasured memory regime; an
  // explicit profile file remains available for experiments at other shares.
  if (!expertCapacityWaterfillEnabled() || residentShare < 0.55 ||
      residentShare > 0.65)
    return std::nullopt;
  for (const BoltCapacityReference &entry : kBoltCapacityReference) {
    if (entry.layer != layer) continue;
    if (entry.experts != experts) return std::nullopt;
    const double scaled =
        double(entry.slots) * residentShare / 0.60;
    return std::clamp(uint32_t(std::llround(scaled)), 1u, experts);
  }
  return std::nullopt;
}

std::vector<uint32_t> routedUnion(const metal::MetalBuffer &selectedExperts,
                                  const ops::MoePlan &plan) {
  const uint32_t rows = plan.rows();
  const uint32_t routes = plan.shape().routesPerToken();
  const uint32_t experts = plan.shape().experts;
  const auto *ids = static_cast<const uint32_t *>(selectedExperts.contents());
  if (!ids) throw std::logic_error("Nemotron MoE routes are not CPU-visible");
  std::vector<uint32_t> result;
  result.reserve(experts);
  std::vector<uint8_t> seen(experts, 0);
  for (uint64_t i = 0; i < uint64_t{rows} * routes; ++i) {
    const uint32_t expert = ids[i];
    if (expert < experts && !seen[expert]) {
      seen[expert] = 1;
      result.push_back(expert);
    }
  }
  return result;
}

uint64_t nanosecondsSince(AwakeClock::time_point start) {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      AwakeClock::now() - start)
                      .count());
}

// Expert-major arena addressing: every region advances by one whole slot
// span. The plane's own base already carries its offset inside that span.
ops::MoeStreamBinding nemotronStreamBinding(
    const ExpertArena &arena, const metal::MetalBuffer &slots = {}) {
  ops::MoeStreamBinding binding{slots ? slots : arena.slotTable(),
                                arena.chunkAddresses(),
                                arena.layout().floorSlots,
                                arena.layout().chunkSlots};
  if (arena.spanBytes() > std::numeric_limits<uint32_t>::max())
    throw WeightStoreError("streamed expert plane stride overflows");
  for (auto &projection : binding.planeStrides)
    projection.fill(static_cast<uint32_t>(arena.spanBytes()));
  return binding;
}

// Measurement-only routing/hidden-state capture. The normal path compiles to
// one disabled-environment check; allocating snapshot buffers and writing
// shards happens only when RICHENGINE_ROUTING_CAPTURE names a directory.
class RoutingCapture final {
public:
  static constexpr uint32_t kMaxExperts = 512;
  static constexpr uint32_t kMaxTopK = 16;
  static constexpr uint32_t kShardHeaderBytes = 128;
  static constexpr uint32_t kSampleHeaderBytes = 128;
  static constexpr uint64_t kShardRotationBytes = 1ULL << 30;

  struct StepInfo final {
    uint64_t stepId = 0;
    uint32_t lanes = 0;
    uint32_t rowCapacity = 0;
    std::vector<uint32_t> liveRows;
    std::vector<uint64_t> requestIds;
    std::vector<uint64_t> positions;
  };

  RoutingCapture() {
    const char *path = std::getenv("RICHENGINE_ROUTING_CAPTURE");
    enabled_ = path && *path;
    if (enabled_) directory_ = path;
    const char *mode = std::getenv("RICHENGINE_ROUTING_CAPTURE_MODE");
    fullScores_ = !mode || !*mode || std::string_view(mode) != "hidden";
    const char *stride = std::getenv("RICHENGINE_ROUTING_CAPTURE_STRIDE");
    if (stride && *stride) {
      const uint32_t parsed = static_cast<uint32_t>(std::atoi(stride));
      stride_ = std::max(1u, parsed);
    }
  }

  bool enabled() const noexcept { return enabled_; }
  bool configured() const noexcept { return configured_; }

  void configure(metal::MetalBackend &backend, const TargetLayout &layout,
                 const std::vector<TargetLayerWeights> &layers,
                 uint64_t modelSourceBytes) {
    if (!enabled_ || configured_) return;
    hiddenWidth_ = layout.hiddenSize;
    maxRows_ = ExecutionLimits::maximumBatchWidth *
               ExecutionLimits::targetVerifyRows;
    if (!hiddenWidth_ || !maxRows_ || layout.expertsPerToken > kMaxTopK ||
        layout.experts > kMaxExperts)
      throw WeightStoreError("routing capture geometry is unsupported");
    recordBytes_ = kSampleHeaderBytes + hiddenWidth_ * sizeof(uint16_t) +
                   kMaxExperts * sizeof(float) + kMaxTopK * sizeof(uint32_t) +
                   kMaxTopK * sizeof(float) + 64 + 64;
    modelSourceBytes_ = modelSourceBytes;
    std::filesystem::create_directories(directory_);

    snapshots_.resize(layout.layers);
    expertCounts_.assign(layout.layers, 0);
    ordinals_.assign(layout.layers, 0);
    uint32_t ordinal = 0;
    std::ofstream routers(directory_ / "router-weights.bin",
                          std::ios::binary | std::ios::trunc);
    std::ofstream biases(directory_ / "router-bias.bin",
                         std::ios::binary | std::ios::trunc);
    if (!routers || !biases)
      throw WeightStoreError("routing capture cannot open router weight exports");
    for (uint32_t index = 0; index < layout.layers; ++index) {
      if (!layout.isMoeLayer(index)) continue;
      const auto *moe = std::get_if<ops::MoeWeights>(&layers[index].ffn);
      if (!moe) throw WeightStoreError("routing capture MoE weights are missing");
      const ops::QuantizedSegment &router = moe->blocks().router;
      const ops::QuantizedSegment &bias = moe->blocks().expertBias;
      if (!router.isFloat() || router.formatId != ops::QuantizedSegment::kFloat32 ||
          !router.plane0.contents())
        throw WeightStoreError("routing capture router weights are not host-visible fp32");
      if (router.outputSize > kMaxExperts || router.inputSize != hiddenWidth_)
        throw WeightStoreError("routing capture router shape mismatch");
      expertCounts_[index] = router.outputSize;
      ordinals_[index] = ordinal++;
      writePaddedMatrix(routers, router.plane0.contents(),
                        uint64_t{router.outputSize} * router.inputSize * sizeof(float),
                        uint64_t{kMaxExperts} * hiddenWidth_ * sizeof(float));
      if (bias.plane0.contents() &&
          bias.plane0.sizeBytes() >= uint64_t{router.outputSize} * sizeof(float))
        writePaddedMatrix(biases, bias.plane0.contents(),
                          uint64_t{router.outputSize} * sizeof(float),
                          uint64_t{kMaxExperts} * sizeof(float));
      else
        writeZeros(biases, uint64_t{kMaxExperts} * sizeof(float));

      LayerSnapshots &snapshots = snapshots_[index];
      for (uint32_t parity = 0; parity < 2; ++parity) {
        SnapshotSet &set = snapshots.parity[parity];
        set.hidden = backend.allocateBuffer(
            uint64_t{maxRows_} * hiddenWidth_ * sizeof(uint16_t),
            metal::BufferStorage::Shared,
            "routing-capture-hidden-" + std::to_string(index));
        set.ids = backend.allocateBuffer(
            uint64_t{maxRows_} * kMaxTopK * sizeof(uint32_t),
            metal::BufferStorage::Shared,
            "routing-capture-ids-" + std::to_string(index));
        set.weights = backend.allocateBuffer(
            uint64_t{maxRows_} * kMaxTopK * sizeof(float),
            metal::BufferStorage::Shared,
            "routing-capture-weights-" + std::to_string(index));
        set.scores = backend.allocateBuffer(
            uint64_t{maxRows_} * kMaxExperts * sizeof(float),
            metal::BufferStorage::Shared,
            "routing-capture-scores-" + std::to_string(index));
        std::memset(set.hidden.contents(), 0, set.hidden.sizeBytes());
        std::memset(set.ids.contents(), 0, set.ids.sizeBytes());
        std::memset(set.weights.contents(), 0, set.weights.sizeBytes());
        std::memset(set.scores.contents(), 0, set.scores.sizeBytes());
      }
    }
    moeLayers_ = ordinal;
    if (!routers.good() || !biases.good())
      throw WeightStoreError("routing capture router export write failed");
    steps_.open(directory_ / "steps.jsonl", std::ios::out | std::ios::trunc);
    if (!steps_) throw WeightStoreError("routing capture cannot open steps.jsonl");
    writeManifest(layout);
    openShard();
    configured_ = true;
    fprintf(stderr,
            "routing-capture enabled dir=%s hidden=%u rows=%u moe=%u record=%u full=%u\n",
            directory_.string().c_str(), hiddenWidth_, maxRows_, moeLayers_, recordBytes_,
            fullScores_ ? 1u : 0u);
  }

  uint64_t beginStep(const TargetModel::VerifyStep &step) {
    if (!enabled_ || !configured_ || step.tree) return 0;
    const uint64_t sequence = ++verifyCounter_;
    if ((sequence - 1) % stride_) return 0;
    StepInfo info = stepInfo(step, sequence);
    const std::lock_guard lock(writeMutex_);
    steps_ << "{\"type\":\"step\",\"verify_step_id\":" << info.stepId
           << ",\"lanes\":" << info.lanes
           << ",\"row_capacity\":" << info.rowCapacity
           << ",\"tree\":0,\"request_ids\":[";
    for (uint32_t lane = 0; lane < info.lanes; ++lane) {
      if (lane) steps_ << ',';
      steps_ << info.requestIds[lane];
    }
    steps_ << "],\"logical_positions\":[";
    for (uint32_t lane = 0; lane < info.lanes; ++lane) {
      if (lane) steps_ << ',';
      steps_ << info.positions[lane];
    }
    steps_ << "],\"live_rows\":[";
    for (uint32_t lane = 0; lane < info.lanes; ++lane) {
      if (lane) steps_ << ',';
      steps_ << info.liveRows[lane];
    }
    steps_ << "]}\n";
    steps_.flush();
    return sequence;
  }

  StepInfo stepInfo(const TargetModel::VerifyStep &step, uint64_t stepId) const {
    StepInfo info;
    info.stepId = stepId;
    info.lanes = step.lanes;
    info.rowCapacity = step.rowCapacity;
    info.liveRows.reserve(step.lanes);
    info.requestIds.reserve(step.lanes);
    info.positions.reserve(step.lanes);
    for (uint32_t lane = 0; lane < step.lanes; ++lane) {
      info.liveRows.push_back(
          lane < step.liveRows.size()
              ? std::max(1u, std::min(step.liveRows[lane], step.rowCapacity))
              : step.rowCapacity);
      info.requestIds.push_back(
          lane < step.requestIds.size() ? step.requestIds[lane] : 0);
      info.positions.push_back(step.chunks[lane].committed_tokens);
    }
    return info;
  }

  void encodeLayer(metal::CommandGraph &graph, const ops::MoeBuffers &buffers,
                   const ops::MoePlan &plan, uint32_t layer,
                   uint64_t captureStep) const {
    if (!enabled_ || !configured_ || !captureStep || layer >= snapshots_.size())
      return;
    const LayerSnapshots &snapshots = snapshots_[layer];
    if (!snapshots.parity[0].hidden) return;
    const SnapshotSet &set = snapshots.parity[captureStep & 1];
    const uint32_t rows = plan.rows();
    if (rows > maxRows_) throw WeightStoreError("routing capture row bound exceeded");
    const ops::MoeShape shape = plan.shape();
    const uint32_t routes = shape.routesPerToken();
    // The decode plan's shape is the model-wide maximum. Bolt mixes narrow
    // 240-expert blocks with wide 304-496-expert blocks, and the router score
    // rows differ in stride (256 versus 512 slots), so capture geometry must
    // come from this layer's exported router width rather than the plan.
    const uint32_t experts = layer < expertCounts_.size() && expertCounts_[layer]
                                 ? expertCounts_[layer]
                                 : shape.experts;
    if (routes > kMaxTopK || experts > kMaxExperts)
      throw WeightStoreError("routing capture route shape mismatch");

    // RowCopy copies raw 16-bit lanes. The u32/fp32 route/score arrays are
    // therefore copied as twice as many bit-preserving bf16 cells; this is a
    // bit copy, not a numeric conversion.
    ops::RowCopy::add(graph, buffers.input,
                      {0, hiddenWidth_, 0}, set.hidden,
                      {0, hiddenWidth_, 0}, rows, hiddenWidth_);
    ops::RowCopy::add(graph, buffers.scratch.selectedExperts,
                      {0, routes * 2, 0}, set.ids,
                      {0, kMaxTopK * 2, 0}, rows, routes * 2);
    ops::RowCopy::add(graph, buffers.scratch.routingWeights,
                      {0, routes * 2, 0}, set.weights,
                      {0, kMaxTopK * 2, 0}, rows, routes * 2);
    if (fullScores_) {
      const uint32_t routerSlots = experts > 256 ? 512 : 256;
      ops::RowCopy::add(graph, buffers.scratch.groupedInput,
                        {0, routerSlots * 2, 0}, set.scores,
                        {0, kMaxExperts * 2, 0}, rows, experts * 2);
    }
  }

  void writeLayer(const StepInfo &info, uint32_t rows, uint32_t routes,
                  uint32_t experts, uint32_t layer, ExpertArena &arena) {
    if (!enabled_ || !configured_ || !info.stepId || layer >= snapshots_.size())
      return;
    const LayerSnapshots &snapshots = snapshots_[layer];
    if (!snapshots.parity[0].hidden) return;
    const SnapshotSet &set = snapshots.parity[info.stepId & 1];
    const uint32_t ordinal = ordinals_[layer];
    // As in encodeLayer, the plan carries the model-wide expert maximum;
    // record metadata and bitmaps describe this layer's true router width.
    if (layer < expertCounts_.size() && expertCounts_[layer])
      experts = expertCounts_[layer];
    const auto *hidden = static_cast<const uint8_t *>(set.hidden.contents());
    const auto *scores = static_cast<const uint8_t *>(set.scores.contents());
    const auto *ids = static_cast<const uint8_t *>(set.ids.contents());
    const auto *weights = static_cast<const uint8_t *>(set.weights.contents());
    if (!hidden || !scores || !ids || !weights)
      throw WeightStoreError("routing capture snapshots are not host-visible");

    const std::lock_guard lock(writeMutex_);
    std::vector<uint8_t> record(recordBytes_);
    constexpr uint32_t hiddenOffset = kSampleHeaderBytes;
    const uint32_t scoresOffset = hiddenOffset + hiddenWidth_ * sizeof(uint16_t);
    const uint32_t idsOffset = scoresOffset + kMaxExperts * sizeof(float);
    const uint32_t weightsOffset = idsOffset + kMaxTopK * sizeof(uint32_t);
    const uint32_t missingOffset = weightsOffset + kMaxTopK * sizeof(float);
    const uint32_t executedOffset = missingOffset + 64;
    uint32_t written = 0;
    for (uint32_t lane = 0; lane < info.lanes; ++lane) {
      for (uint32_t row = 0; row < info.liveRows[lane]; ++row) {
        const uint32_t globalRow = lane * info.rowCapacity + row;
        if (globalRow >= rows) continue;
        std::memset(record.data(), 0, record.size());
        const uint64_t sampleId = nextSampleId_++;
        put64(record.data(), sampleId);
        put64(record.data() + 8, info.stepId);
        put64(record.data() + 16, info.requestIds[lane]);
        put64(record.data() + 24, info.positions[lane] + row);
        put32(record.data() + 32, 0); // token ids are GPU-generated for draft rows
        put16(record.data() + 36, static_cast<uint16_t>(lane));
        put16(record.data() + 38, static_cast<uint16_t>(row));
        put16(record.data() + 40, static_cast<uint16_t>(layer));
        put16(record.data() + 42, static_cast<uint16_t>(ordinal));
        put16(record.data() + 44, static_cast<uint16_t>(info.liveRows[lane]));
        put16(record.data() + 46, static_cast<uint16_t>(info.lanes));
        put32(record.data() + 48, experts);
        put32(record.data() + 52, 0x3); // live row, executed row
        put32(record.data() + 56, fullScores_ ? 2u : 1u);

        const uint64_t hiddenBytes = uint64_t{hiddenWidth_} * sizeof(uint16_t);
        std::memcpy(record.data() + hiddenOffset,
                    hidden + uint64_t{globalRow} * hiddenBytes, hiddenBytes);
        if (fullScores_)
          std::memcpy(record.data() + scoresOffset,
                      scores + uint64_t{globalRow} * kMaxExperts * sizeof(float),
                      uint64_t{kMaxExperts} * sizeof(float));
        std::memcpy(record.data() + idsOffset,
                    ids + uint64_t{globalRow} * kMaxTopK * sizeof(uint32_t),
                    uint64_t{kMaxTopK} * sizeof(uint32_t));
        std::memcpy(record.data() + weightsOffset,
                    weights + uint64_t{globalRow} * kMaxTopK * sizeof(float),
                    uint64_t{kMaxTopK} * sizeof(float));
        auto setBit = [&](uint32_t offset, uint32_t bit) {
          record[offset + bit / 8] |= uint8_t{1} << (bit % 8);
        };
        const auto *expertIds = reinterpret_cast<const uint32_t *>(
            record.data() + idsOffset);
        for (uint32_t k = 0; k < routes; ++k) {
          const uint32_t expert = expertIds[k];
          if (expert >= experts) continue;
          setBit(executedOffset, expert);
          if (arena.slotOf(expert) == UINT32_MAX) setBit(missingOffset, expert);
        }
        writeRecord(record);
        ++written;
      }
    }
    shard_.flush();
    capturedSamples_ += written;
  }

  uint64_t capturedSamples() const noexcept { return capturedSamples_; }

private:
  struct SnapshotSet final {
    metal::MetalBuffer hidden;
    metal::MetalBuffer ids;
    metal::MetalBuffer weights;
    metal::MetalBuffer scores;
  };
  struct LayerSnapshots final {
    std::array<SnapshotSet, 2> parity;
  };

  static void put16(uint8_t *at, uint16_t value) {
    std::memcpy(at, &value, sizeof(value));
  }
  static void put32(uint8_t *at, uint32_t value) {
    std::memcpy(at, &value, sizeof(value));
  }
  static void put64(uint8_t *at, uint64_t value) {
    std::memcpy(at, &value, sizeof(value));
  }

  static void writeZeros(std::ofstream &out, uint64_t bytes) {
    static const std::array<char, 16384> zeros{};
    while (bytes) {
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(bytes, zeros.size()));
      out.write(zeros.data(), static_cast<std::streamsize>(chunk));
      bytes -= chunk;
    }
  }

  static void writePaddedMatrix(std::ofstream &out, const void *values,
                                uint64_t valueBytes, uint64_t paddedBytes) {
    if (valueBytes > paddedBytes)
      throw WeightStoreError("routing capture padded export is too small");
    out.write(static_cast<const char *>(values),
              static_cast<std::streamsize>(valueBytes));
    writeZeros(out, paddedBytes - valueBytes);
  }

  static std::string jsonEscape(const std::string &value) {
    std::string out;
    for (char c : value) {
      if (c == '\\' || c == '"') out.push_back('\\');
      if (c == '\n' || c == '\r') continue;
      out.push_back(c);
    }
    return out;
  }

  void writeManifest(const TargetLayout &layout) const {
    std::ofstream out(directory_ / "manifest.json", std::ios::out | std::ios::trunc);
    if (!out) throw WeightStoreError("routing capture cannot write manifest.json");
    out << "{\n"
        << "  \"format\": \"routeprobe-v1\",\n"
        << "  \"format_version\": 1,\n"
        << "  \"hidden_width\": " << hiddenWidth_ << ",\n"
        << "  \"max_experts\": " << kMaxExperts << ",\n"
        << "  \"max_top_k\": " << kMaxTopK << ",\n"
        << "  \"record_bytes\": " << recordBytes_ << ",\n"
        << "  \"sample_header_bytes\": " << kSampleHeaderBytes << ",\n"
        << "  \"score_mode\": \"" << (fullScores_ ? "full" : "hidden") << "\",\n"
        << "  \"score_floats\": " << kMaxExperts << ",\n"
        << "  \"endianness\": \"little\",\n"
        << "  \"model_source_bytes\": " << modelSourceBytes_ << ",\n"
        << "  \"layers\": " << layout.layers << ",\n"
        << "  \"moe_layers\": " << moeLayers_ << ",\n"
        << "  \"top_k\": " << layout.expertsPerToken << ",\n"
        << "  \"verify_row_compile_cap\": " << ExecutionLimits::targetVerifyRows << ",\n"
        << "  \"maximum_batch_width_compile_cap\": " << ExecutionLimits::maximumBatchWidth << ",\n"
        << "  \"expert_offload_env\": \"" << jsonEscape(std::getenv("RICHENGINE_EXPERT_OFFLOAD") ? std::getenv("RICHENGINE_EXPERT_OFFLOAD") : "") << "\",\n"
        << "  \"verify_tree_env\": \"" << jsonEscape(std::getenv("RICHENGINE_VERIFY_TREE") ? std::getenv("RICHENGINE_VERIFY_TREE") : "") << "\",\n"
        << "  \"layer_map\": [";
    bool first = true;
    for (uint32_t index = 0; index < layout.layers; ++index) {
      if (!layout.isMoeLayer(index)) continue;
      if (!first) out << ',';
      first = false;
      out << "{\"layer\":" << index << ",\"ordinal\":" << ordinals_[index]
          << ",\"experts\":" << expertCounts_[index] << '}';
    }
    out << "],\n"
        << "  \"payload_layout\": {\n"
        << "    \"hidden_bf16_offset\": " << kSampleHeaderBytes << ",\n"
        << "    \"router_scores_fp32_offset\": " << kSampleHeaderBytes + hiddenWidth_ * sizeof(uint16_t) << ",\n"
        << "    \"selected_ids_u32_offset\": " << kSampleHeaderBytes + hiddenWidth_ * sizeof(uint16_t) + kMaxExperts * sizeof(float) << ",\n"
        << "    \"routing_weights_fp32_offset\": " << kSampleHeaderBytes + hiddenWidth_ * sizeof(uint16_t) + kMaxExperts * sizeof(float) + kMaxTopK * sizeof(uint32_t) << ",\n"
        << "    \"missing_bitmap_offset\": " << kSampleHeaderBytes + hiddenWidth_ * sizeof(uint16_t) + kMaxExperts * sizeof(float) + kMaxTopK * sizeof(uint32_t) + kMaxTopK * sizeof(float) << ",\n"
        << "    \"executed_bitmap_offset\": " << kSampleHeaderBytes + hiddenWidth_ * sizeof(uint16_t) + kMaxExperts * sizeof(float) + kMaxTopK * sizeof(uint32_t) + kMaxTopK * sizeof(float) + 64 << "\n"
        << "  },\n"
        << "  \"checksum_policy\": \"zero; fixed-size records and shard sizes are validation\"\n"
        << "}\n";
  }

  void openShard() {
    const std::filesystem::path path =
        directory_ / ("samples-" + std::to_string(shardIndex_) + ".bin");
    shard_.close();
    shard_.open(path, std::ios::binary | std::ios::trunc);
    if (!shard_) throw WeightStoreError("routing capture cannot open a sample shard");
    std::array<uint8_t, kShardHeaderBytes> header{};
    std::memcpy(header.data(), "RPROBE01", 8);
    put32(header.data() + 8, 1);
    put32(header.data() + 12, kShardHeaderBytes);
    put32(header.data() + 16, recordBytes_);
    put32(header.data() + 20, hiddenWidth_);
    put32(header.data() + 24, kMaxExperts);
    put32(header.data() + 28, kMaxTopK);
    put32(header.data() + 32, fullScores_ ? 2 : 1);
    put32(header.data() + 36, 0x7);
    put64(header.data() + 40, modelSourceBytes_);
    put64(header.data() + 48, 0);
    put64(header.data() + 56, nextSampleId_);
    shard_.write(reinterpret_cast<const char *>(header.data()), header.size());
    shardBytes_ = header.size();
  }

  void writeRecord(const std::vector<uint8_t> &record) {
    if (shardBytes_ + record.size() > kShardRotationBytes) {
      ++shardIndex_;
      openShard();
    }
    shard_.write(reinterpret_cast<const char *>(record.data()),
                 static_cast<std::streamsize>(record.size()));
    if (!shard_) throw WeightStoreError("routing capture shard write failed");
    shardBytes_ += record.size();
  }

  bool enabled_ = false;
  bool fullScores_ = true;
  bool configured_ = false;
  uint32_t stride_ = 1;
  std::filesystem::path directory_;
  uint32_t hiddenWidth_ = 0;
  uint32_t maxRows_ = 0;
  uint32_t recordBytes_ = 0;
  uint32_t moeLayers_ = 0;
  uint64_t modelSourceBytes_ = 0;
  std::vector<uint32_t> expertCounts_;
  std::vector<uint32_t> ordinals_;
  std::vector<LayerSnapshots> snapshots_;
  std::ofstream steps_;
  std::ofstream shard_;
  uint32_t shardIndex_ = 0;
  uint64_t shardBytes_ = 0;
  uint64_t nextSampleId_ = 0;
  uint64_t verifyCounter_ = 0;
  uint64_t capturedSamples_ = 0;
  std::mutex writeMutex_;
};

RoutingCapture &routingCapture() {
  static RoutingCapture capture;
  return capture;
}

struct ExpertStreamTimingTotals final {
  std::atomic<uint64_t> calls{0};
  std::atomic<uint64_t> rows{0};
  std::atomic<uint64_t> unionExperts{0};
  std::atomic<uint64_t> batches{0};
  std::atomic<uint64_t> residentHits{0};
  std::atomic<uint64_t> missingExperts{0};
  std::atomic<uint64_t> storeHitExperts{0};
  std::atomic<uint64_t> storeReadExperts{0};
  std::atomic<uint64_t> copyBytes{0};
  std::atomic<uint64_t> initialWaitNs{0};
  std::atomic<uint64_t> routeWaitNs{0};
  std::atomic<uint64_t> routeReadNs{0};
  std::atomic<uint64_t> stageNs{0};
  std::atomic<uint64_t> claimNs{0};
  std::atomic<uint64_t> storeNs{0};
  std::atomic<uint64_t> copyNs{0};
  std::atomic<uint64_t> publishNs{0};
  std::atomic<uint64_t> overlapWaitNs{0};
  std::atomic<uint64_t> passWaitNs{0};
  std::atomic<uint64_t> asyncFallbacks{0};
  std::atomic<uint64_t> routeCallbacks{0};
  std::atomic<uint64_t> routeUnionNs{0};
  std::atomic<uint64_t> firstEnqueueNs{0};
  std::atomic<uint64_t> workerJobs{0};
  std::atomic<uint64_t> workerQueueNs{0};
  std::atomic<uint64_t> hitPublishNs{0};
};

ExpertStreamTimingTotals &expertStreamTotals(PackedExpertUse use) {
  static ExpertStreamTimingTotals prefill;
  static ExpertStreamTimingTotals decode;
  return use == PackedExpertUse::Prefill ? prefill : decode;
}

bool expertStreamTimingEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_STREAM_TIMING");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

bool expertStreamDetailEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_STREAM_DETAIL");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

bool asyncExpertStagingEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_ASYNC_STAGING_OFF");
    return !(value && *value && std::string_view(value) != "0");
  }();
  return enabled;
}

// RICHENGINE_EXPERT_SKIP_THRESHOLD is the low-weight coefficient c in the
// cutoff c / top_k of normalized routed mass. Zero or unset keeps exact
// routing. The experiment is intentionally decode-only: prefill must remain
// exact because its KV is shared by later decode.
float expertCacheSkipCoefficient() {
  static const float coefficient = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_SKIP_THRESHOLD");
    if (!value || !*value) return 0.0F;
    char *end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed) || parsed <= 0.0F)
      return 0.0F;
    return std::clamp(parsed, 0.0F, 4.0F);
  }();
  return coefficient;
}

// RICHENGINE_EXPERT_LOOKAHEAD_TOKEN_LEAD replaces the same-token cross-block
// hint with a same-layer next-token hint. The carrier is row zero of each
// verify lane; a first-order hidden-state delta extrapolates it one token.
bool expertLookaheadTokenLeadEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_LOOKAHEAD_TOKEN_LEAD");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

// RICHENGINE_EXPERT_TOKEN_LEAD_DELTA scales the hidden-state velocity. 1 is
// linear extrapolation, 0 is previous-state replay. The hint never changes
// authoritative routing, so this affects byte economics only.
float expertTokenLeadDelta() {
  static const float delta = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_TOKEN_LEAD_DELTA");
    if (!value || !*value) return 1.0F;
    char *end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed)) return 1.0F;
    return std::clamp(parsed, 0.0F, 2.0F);
  }();
  return delta;
}

// Decayed-frequency victim scoring does not prefetch or alter routing; it
// only protects dynamically frequent experts inside the arena's bounded
// cold-victim scan. Default on: the Bolt ablation reproduced fewer exact
// demand misses at fixed arena capacity, with byte-identical fixed output.
bool expertFrequencyEvictEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_FREQ_EVICT");
    return !value || !*value || std::string_view(value) != "0";
  }();
  return enabled;
}

uint32_t expertFrequencyEvictScan() {
  static const uint32_t scan = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_FREQ_EVICT_SCAN");
    if (!value || !*value) return 16u;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0') return 16u;
    return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, 1, 512));
  }();
  return scan;
}

float expertFrequencyEvictDecay() {
  static const float decay = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_FREQ_EVICT_DECAY");
    if (!value || !*value) return 0.90F;
    char *end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed)) return 0.90F;
    return std::clamp(parsed, 0.50F, 0.999F);
  }();
  return decay;
}

bool expertLookaheadEnabled() {
  // The override environment is interpreted by ExpertLookaheadControl: 1 (or
  // the historical nonzero spelling) forces on, 0 forces off, and unset is
  // adaptive. Memory-control observation can change this atomic state while
  // continuous decode keeps commands in flight; it affects only the next
  // step's encode, and exact routing stays authoritative either way.
  return expertLookaheadActive();
}

uint32_t expertLookaheadExperts() {
  static const uint32_t count = [] {
    // Width 5 with a confidence margin is the measured efficiency knee:
    // useful-byte share rose to about .75 while throughput stayed within the
    // noise of width 9. Wider unions mainly multiply wrong speculative bytes.
    const uint32_t adaptive = 5u;
    const char *value = std::getenv("RICHENGINE_EXPERT_LOOKAHEAD_EXPERTS");
    if (!value || !*value) return adaptive;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0') return adaptive;
    return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, 1, 64));
  }();
  return count;
}

uint32_t expertLookaheadHorizon() {
  static const uint32_t horizon = [] {
    // One MoE block is the conservative experimental horizon. Horizon two
    // preserves useful offline recall (.753 union recall at M=13 against
    // .840 one block out), but end-to-end it kept speculative bytes live
    // longer and still did not pay for their bandwidth. Keep the knob for
    // measurement; do not make the wider horizon the default until it wins.
    const char *value = std::getenv("RICHENGINE_EXPERT_LOOKAHEAD_HORIZON");
    if (!value || !*value) return 1u;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0') return 1u;
    return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, 1, 4));
  }();
  return horizon;
}

float expertLookaheadMargin() {
  static const float margin = [] {
    // Margins measure sigmoid(score)+bias separation from the best unselected
    // expert. Margin .05 discards the unstable tail, raises useful-byte share,
    // and costs no reproducible throughput. Exact routing remains the only
    // correctness input, so filtering only changes prefetch byte economics.
    const float adaptive = 0.050F;
    const char *value = std::getenv("RICHENGINE_EXPERT_LOOKAHEAD_MARGIN");
    if (!value || !*value) return adaptive;
    char *end = nullptr;
    const float parsed = std::strtof(value, &end);
    if (end == value || *end != '\0' || !std::isfinite(parsed)) return adaptive;
    return std::clamp(parsed, 0.0F, 1.0F);
  }();
  return margin;
}

bool prefillExpertPipelineEnabled() {
  static const bool enabled = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_PREFILL_PIPELINE");
    return value && *value && std::string_view(value) != "0";
  }();
  return enabled;
}

uint32_t prefillPipelineExperts() {
  static const uint32_t count = [] {
    const char *value = std::getenv("RICHENGINE_EXPERT_PREFILL_EXPERTS");
    if (!value || !*value) return 12u;
    char *end = nullptr;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0') return 12u;
    return static_cast<uint32_t>(std::clamp<unsigned long>(parsed, 1, 64));
  }();
  return count;
}

struct ExpertStreamDetail final {
  uint64_t routeEncodeNs = 0;
  uint64_t routeReadNs = 0;
  uint64_t overlapEncodeNs = 0;
  uint64_t overlapSubmitNs = 0;
  uint64_t overlapWaitNs = 0;
  uint64_t stageNs = 0;
  uint64_t passEncodeNs = 0;
  uint64_t passFlushNs = 0;
  uint64_t combineEncodeNs = 0;
  uint64_t totalNs = 0;
  double initialGpuSeconds = 0.0;
  double initialCommandWallSeconds = 0.0;
  double overlapGpuSeconds = 0.0;
  double overlapCommandWallSeconds = 0.0;
  double passGpuSeconds = 0.0;
  double passCommandWallSeconds = 0.0;
  uint32_t batches = 0;
  uint32_t residentHits = 0;
  uint32_t missingExperts = 0;
  uint64_t copyBytes = 0;
};

void addExpertStreamTime(std::atomic<uint64_t> &field, uint64_t ns) {
  field.fetch_add(ns, std::memory_order_relaxed);
}

struct ExpertPrefetchTotals final {
  uint64_t requestedBytes = 0;
  uint64_t readBytes = 0;
  uint64_t usefulBytes = 0;
  uint64_t usefulSlices = 0;
};

ExpertPrefetchTotals expertPrefetchTotals(const NemotronExpertStreaming *stream) {
  ExpertPrefetchTotals total;
  if (!stream) return total;
  for (const std::unique_ptr<PackedExpertStore> &store : stream->stores) {
    if (!store) continue;
    const PackedExpertStats stats = store->stats();
    total.requestedBytes += stats.prefetchRequestedBytes;
    total.readBytes += stats.prefetchReadBytes;
    total.usefulBytes += stats.prefetchUsefulBytes;
    total.usefulSlices += stats.prefetchUsefulSlices;
  }
  return total;
}

void printExpertStreamTiming(PackedExpertUse use,
                             const ExpertStreamTimingTotals &t,
                             const NemotronExpertStreaming *stream) {
  const auto read = [](const std::atomic<uint64_t> &field) {
    return field.load(std::memory_order_relaxed);
  };
  const uint64_t calls = read(t.calls);
  if (!calls || calls % 100) return;
  const double perCall = 1.0 / (1000.0 * double(calls));
  const ExpertPrefetchTotals prefetch = expertPrefetchTotals(stream);
  const double mib = 1.0 / (1024.0 * 1024.0);
  fprintf(stderr,
          "expert-stream-%s timing calls=%llu rows/call=%.2f union/call=%.2f "
          "arena-hit/call=%.2f miss/call=%.2f store-hit/call=%.2f "
          "store-read/call=%.2f copy-kib/call=%.1f avg-us initial=%.1f "
          "route-wait=%.1f route-read=%.1f stage=%.1f claim=%.1f store=%.1f "
          "copy=%.1f publish=%.1f overlap-wait=%.1f pass-wait=%.1f "
          "async-fallbacks=%llu route-callbacks=%llu route-union=%.1f "
          "first-enqueue=%.1f worker-queue=%.1f hit-publish=%.1f "
          "prefetch-read-mib=%.1f prefetch-useful-mib=%.1f "
          "prefetch-useful-share=%.2f prefetch-read-kib/call=%.1f "
          "prefetch-useful-kib/call=%.1f prefetch-useful-slices/call=%.2f\n",
          use == PackedExpertUse::Prefill ? "prefill" : "decode",
          static_cast<unsigned long long>(calls), double(read(t.rows)) / calls,
          double(read(t.unionExperts)) / calls,
          double(read(t.residentHits)) / calls,
          double(read(t.missingExperts)) / calls,
          double(read(t.storeHitExperts)) / calls,
          double(read(t.storeReadExperts)) / calls,
          double(read(t.copyBytes)) / calls / 1024.0,
          read(t.initialWaitNs) * perCall, read(t.routeWaitNs) * perCall,
          read(t.routeReadNs) * perCall, read(t.stageNs) * perCall,
          read(t.claimNs) * perCall, read(t.storeNs) * perCall,
          read(t.copyNs) * perCall, read(t.publishNs) * perCall,
          read(t.overlapWaitNs) * perCall, read(t.passWaitNs) * perCall,
          static_cast<unsigned long long>(read(t.asyncFallbacks)),
          static_cast<unsigned long long>(read(t.routeCallbacks)),
          read(t.routeUnionNs) * perCall, read(t.firstEnqueueNs) * perCall,
          read(t.workerQueueNs) * perCall, read(t.hitPublishNs) * perCall,
          prefetch.readBytes * mib, prefetch.usefulBytes * mib,
          prefetch.readBytes ? double(prefetch.usefulBytes) / prefetch.readBytes : 0.0,
          prefetch.readBytes / 1024.0 / calls,
          prefetch.usefulBytes / 1024.0 / calls,
          double(prefetch.usefulSlices) / calls);
}

NemotronExpertStreaming::NemotronExpertStreaming()
    : worker([this] { workerMain(); }),
      lookaheadWorker([this] { lookaheadMain(); }) {}

NemotronExpertStreaming::~NemotronExpertStreaming() {
  {
    std::lock_guard<std::mutex> lock(workerMutex);
    workerStopping = true;
  }
  workerWake.notify_all();
  if (worker.joinable()) worker.join();
  {
    std::lock_guard<std::mutex> lock(lookaheadMutex);
    lookaheadStopping = true;
  }
  lookaheadWake.notify_all();
  if (lookaheadWorker.joinable()) lookaheadWorker.join();
}

void NemotronExpertStreaming::enqueueStage(AsyncStageJob job) {
  {
    std::lock_guard<std::mutex> lock(workerMutex);
    if (workerStopping) throw std::logic_error("expert staging worker stopped");
    workerJobs.push_back(std::move(job));
  }
  workerWake.notify_one();
}

void NemotronExpertStreaming::workerMain() {
  for (;;) {
    AsyncStageJob job;
    {
      std::unique_lock<std::mutex> lock(workerMutex);
      workerWake.wait(lock, [&] {
        return workerStopping || !workerJobs.empty();
      });
      if (workerJobs.empty()) return;
      job = std::move(workerJobs.front());
      workerJobs.pop_front();
    }
    const uint64_t queueNs = nanosecondsSince(job.enqueued);
    const bool timingEnabled =
        expertStreamTimingEnabled() || expertStreamDetailEnabled();
    const auto stageStart = AwakeClock::now();
    ExpertArenaStageTiming stageTiming;
    uint64_t hitPublishNs = 0;
    bool hitPublished = false;
    try {
      job.arena->stageSplit(
          *job.store, job.ids, job.load, PackedExpertUse::Decode,
          [&] {
            if (!hitPublished) {
              hitPublished = true;
              hitPublishNs = nanosecondsSince(stageStart);
            }
            job.hitsReady.signal(job.value);
          },
          timingEnabled ? &stageTiming : nullptr, false, job.tableIndex);
    } catch (const std::exception &error) {
      asyncStageFailures.fetch_add(1, std::memory_order_relaxed);
      fprintf(stderr,
              "Nemotron asynchronous expert staging failed on layer %u: %s\n",
              job.layer, error.what());
    } catch (...) {
      asyncStageFailures.fetch_add(1, std::memory_order_relaxed);
      fprintf(stderr,
              "Nemotron asynchronous expert staging failed on layer %u\n",
              job.layer);
    }
    if (job.finalBatch && !expertLookaheadTokenLeadEnabled()) {
      try {
        // The prediction window for this layer ends with its final exact
        // demand batch. Wrong or unused lookahead slices have no later use;
        // retiring them is what keeps the host cache from accumulating one
        // full cache per MoE layer. Token-lead mode is the deliberate
        // exception: its bounded LRU cache must survive into the next decode
        // step, or the full-token lead is destroyed before use.
        job.store->retirePrefetches();
      } catch (...) {
        // Cache retirement is only a footprint policy. Exact bytes are already
        // in arena slots, and a later stage reports any authoritative store
        // failure through the normal poisoned-store path.
      }
    }
    const uint64_t stageNs = nanosecondsSince(stageStart);
    asyncStageBatches.fetch_add(1, std::memory_order_relaxed);
    asyncStageNs.fetch_add(stageNs, std::memory_order_relaxed);
    if (timingEnabled) {
      ExpertStreamTimingTotals &timing =
          expertStreamTotals(PackedExpertUse::Decode);
      addExpertStreamTime(timing.stageNs, stageNs);
      addExpertStreamTime(timing.claimNs, stageTiming.claimNanoseconds);
      addExpertStreamTime(timing.storeNs, stageTiming.storeNanoseconds);
      addExpertStreamTime(timing.copyNs, stageTiming.copyNanoseconds);
      addExpertStreamTime(timing.publishNs, stageTiming.publishNanoseconds);
      addExpertStreamTime(timing.workerQueueNs, queueNs);
      addExpertStreamTime(timing.hitPublishNs, hitPublishNs);
      timing.workerJobs.fetch_add(1, std::memory_order_relaxed);
      timing.batches.fetch_add(1, std::memory_order_relaxed);
      timing.residentHits.fetch_add(stageTiming.residentHits,
                                    std::memory_order_relaxed);
      timing.missingExperts.fetch_add(stageTiming.missingExperts,
                                      std::memory_order_relaxed);
      timing.storeHitExperts.fetch_add(stageTiming.storeHitExperts,
                                       std::memory_order_relaxed);
      timing.storeReadExperts.fetch_add(stageTiming.storeReadExperts,
                                        std::memory_order_relaxed);
      timing.copyBytes.fetch_add(stageTiming.copyBytes,
                                 std::memory_order_relaxed);
    }
    // Signal even on failure: the store is already poisoned, and leaving a
    // GPU wait unsatisfied would surface as a backend timeout instead of the
    // original SSD failure. beginVerify rejects later steps through
    // asyncStageFailures rather than silently accepting the corruption.
    job.ready.signal(job.value);
  }
}

void NemotronExpertStreaming::updateVictimScores(
    uint32_t layer, std::span<const uint32_t> ids, uint32_t expertCount,
    ExpertArena *arena) {
  if (!expertFrequencyEvictEnabled() || !arena || !expertCount) return;
  const float decay = expertFrequencyEvictDecay();
  std::shared_ptr<std::vector<float>> snapshot;
  {
    const std::lock_guard<std::mutex> lock(victimMutex);
    if (victimScores.size() <= layer) victimScores.resize(layer + 1);
    std::vector<float> &scores = victimScores[layer];
    if (scores.size() != expertCount) scores.assign(expertCount, 0.0F);
    for (float &score : scores) {
      score *= decay;
      // Denormals and ancient zero-frequency tails carry no signal. Keeping
      // exact zeroes also makes scan ties retain ARC's cold order.
      if (score < 1.0e-7F) score = 0.0F;
    }
    for (const uint32_t expert : ids)
      if (expert < expertCount) scores[expert] += 1.0F;
    snapshot = std::make_shared<std::vector<float>>(scores);
  }
  arena->setBeladyVictimScores(snapshot, expertFrequencyEvictScan());
}

void NemotronExpertStreaming::enqueueLookahead(LookaheadJob job) {
  {
    std::lock_guard<std::mutex> lock(lookaheadMutex);
    if (lookaheadStopping) return;
    lookaheadJobs.push_back(std::move(job));
  }
  lookaheadWake.notify_one();
}

void NemotronExpertStreaming::lookaheadMain() {
  for (;;) {
    LookaheadJob job;
    {
      std::unique_lock<std::mutex> lock(lookaheadMutex);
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
      // Lookahead is only a byte-placement hint. Exact routed demand remains
      // authoritative, so a prefetch failure must never affect generation.
    }
  }
}

// nemotron's state strides: the mamba cell's conv FIFO and recurrent
// matrix share the GDN cells' lane layout.
ops::Mamba2StateStrides nemotronState(const TargetModelGeometry &geometry) {
  return {geometry.stateLayout.convolutionLayerBytes(),
          geometry.stateLayout.recurrentLayerBytes(),
          geometry.stateLayout.convolutionBytes()};
}

} // namespace

// The nemotron layer encoder, at namespace scope — not the anonymous one
// — because TargetModel's friend declaration names it.
class NemotronLayerEncoder final : public TargetLayerEncoder {
public:
  explicit NemotronLayerEncoder(const TargetModel &model) : model_(model) {}

  // One block of a prefill chunk: its input norm, then its one sub-layer
  // — the Mamba-2 mixer, the GQA attention block or the MoE — added to
  // the residual in `output`.
  metal::MetalBuffer addPrefillLayer(TargetModel::PrefillStep &step,
                                     uint32_t index,
                                     metal::MetalBuffer input,
                                     metal::MetalBuffer output) const override {
    const TargetLayerWeights &layer = model_.weights_->layers[index];
    if (const auto *mamba =
            std::get_if<Mamba2MixerWeights>(&layer.mixer)) {
      addPrefillMamba(step, *mamba, layer.inputNorm, input, output);
    } else if (const auto *attention =
                   std::get_if<AttentionMixerWeights>(&layer.mixer)) {
      // No FFN follows the attention block: the residual output projection
      // writes the layer output directly, eliding the scratch copy.
      model_.addPrefillMixer(step, *attention, layer.inputNorm, input,
                             output);
    } else {
      addPrefillMoe(step, layer, index, input, output);
    }
    return output;
  }

  void addVerifyLayer(TargetModel::VerifyStep &step, uint32_t index,
                      metal::MetalBuffer input,
                      metal::MetalBuffer output) const override {
    const TargetLayerWeights &layer = model_.weights_->layers[index];
    if (const auto *mamba =
            std::get_if<Mamba2MixerWeights>(&layer.mixer)) {
      addVerifyMamba(step, *mamba, layer.inputNorm, input, output);
    } else if (const auto *attention =
                   std::get_if<AttentionMixerWeights>(&layer.mixer)) {
      model_.addVerifyMixer(step, *attention, layer.inputNorm, input,
                            output);
    } else {
      addVerifyMoe(step, layer, index, input, output);
    }
  }

  void beginVerify(TargetModel::VerifyStep &step) const override {
    step.routingCaptureStep = routingCapture().beginStep(step);
    NemotronExpertStreaming *stream = expertStreaming();
    if (!stream) return;
    if (stream->asyncStageFailures.load(std::memory_order_relaxed))
      throw PackedExpertError("asynchronous expert staging failed");
    if (stream->decodeEvents.size() != stream->arenas.size())
      stream->decodeEvents.resize(stream->arenas.size());
    const bool lookaheadEnabled = expertLookaheadEnabled();
    // Adaptive shutdown stops new prediction work immediately. Event
    // callbacks and encoded dispatches copy the buffer handles they use, so
    // dropping the encoder-side vector here cannot pull memory from under an
    // in-flight hint; it only releases the last unreferenced allocation.
    if (!lookaheadEnabled && !stream->predictions.empty())
      stream->predictions.clear();
    for (size_t index = 0; index < stream->arenas.size(); ++index) {
      if (!stream->arenas[index]) continue;
      NemotronExpertStreaming::DecodeLayerEvents &events =
          stream->decodeEvents[index];
      if (!events.routeReady) events.routeReady = model_.backend_.newSharedEvent();
      if (!events.predictionReady)
        events.predictionReady = model_.backend_.newSharedEvent();
      if (lookaheadEnabled) {
        if (stream->predictions.size() != stream->arenas.size())
          stream->predictions.resize(stream->arenas.size());
        NemotronExpertStreaming::PredictionBuffers &prediction =
            stream->predictions[index];
        constexpr uint32_t kPredictionExperts = 512;
        constexpr uint32_t kPredictionTopK = 16;
        const uint32_t rows = ExecutionLimits::maximumBatchWidth *
                              ExecutionLimits::targetVerifyRows;
        if (prediction.rows < rows) {
          try {
            // Adaptive activation can occur after decode has started. Build
            // the hint buffers transactionally: a pressure-related allocation
            // failure must leave exact routed demand untouched rather than
            // half-installing a hint or failing the request.
            metal::MetalBuffer scores = model_.backend_.allocateBuffer(
                uint64_t{rows} * kPredictionExperts * sizeof(float),
                metal::BufferStorage::Shared,
                "expert-prediction-scores-" + std::to_string(index));
            metal::MetalBuffer ids = model_.backend_.allocateBuffer(
                uint64_t{rows} * kPredictionTopK * sizeof(uint32_t),
                metal::BufferStorage::Shared,
                "expert-prediction-ids-" + std::to_string(index));
            metal::MetalBuffer weights = model_.backend_.allocateBuffer(
                uint64_t{rows} * kPredictionTopK * sizeof(float),
                metal::BufferStorage::Shared,
                "expert-prediction-weights-" + std::to_string(index));
            const uint32_t tokenRows = ExecutionLimits::maximumBatchWidth;
            const uint64_t tokenElements =
                uint64_t{tokenRows} * model_.geometry_.hiddenSize;
            metal::MetalBuffer tokenHidden = model_.backend_.allocateBuffer(
                tokenElements * sizeof(uint16_t), metal::BufferStorage::Shared,
                "expert-token-hidden-" + std::to_string(index));
            metal::MetalBuffer tokenPrevious = model_.backend_.allocateBuffer(
                tokenElements * sizeof(uint16_t), metal::BufferStorage::Shared,
                "expert-token-previous-" + std::to_string(index));
            metal::MetalBuffer tokenValid = model_.backend_.allocateBuffer(
                uint64_t{tokenRows} * sizeof(uint32_t),
                metal::BufferStorage::Shared,
                "expert-token-valid-" + std::to_string(index));
            std::memset(tokenHidden.contents(), 0, tokenHidden.sizeBytes());
            std::memset(tokenPrevious.contents(), 0, tokenPrevious.sizeBytes());
            std::memset(tokenValid.contents(), 0, tokenValid.sizeBytes());
            prediction.scores = std::move(scores);
            prediction.ids = std::move(ids);
            prediction.weights = std::move(weights);
            prediction.tokenHidden = std::move(tokenHidden);
            prediction.tokenPrevious = std::move(tokenPrevious);
            prediction.tokenValid = std::move(tokenValid);
            prediction.rows = rows;
            prediction.tokenRows = tokenRows;
          } catch (const std::exception &error) {
            prediction = NemotronExpertStreaming::PredictionBuffers{};
            if (expertLookaheadTraceEnabled())
              fprintf(stderr,
                      "expert-lookahead prediction allocation failed on layer %zu: %s\n",
                      index, error.what());
          } catch (...) {
            prediction = NemotronExpertStreaming::PredictionBuffers{};
            if (expertLookaheadTraceEnabled())
              fprintf(stderr,
                      "expert-lookahead prediction allocation failed on layer %zu\n",
                      index);
          }
        }
      }
      for (metal::SharedEvent &event : events.hitsReady)
        if (!event) event = model_.backend_.newSharedEvent();
      for (metal::SharedEvent &event : events.stageReady)
        if (!event) event = model_.backend_.newSharedEvent();
      for (metal::SharedEvent &event : events.passDone)
        if (!event) event = model_.backend_.newSharedEvent();
    }
  }

private:
  NemotronExpertStreaming *expertStreaming() const {
    return static_cast<NemotronExpertStreaming *>(
        model_.weights_->expertStreaming.get());
  }

  // Streamed latent experts. Routing is flushed so the host can read the
  // union; latent/shared work then runs on GPU while missing slices read
  // straight into arena slots. Batches that can be evicted by a later batch
  // are flushed, but the final batch remains in the step graph so its expert
  // passes overlap downstream encoding and execution.
  template <class Step, class EncodeOverlap>
  void addStreamedMoe(Step &step, const ops::MoeBuffers &buffers,
                      const ops::MoeWeights &weights,
                      const ops::MoePlan &plan, uint32_t index,
                      PackedExpertUse use, EncodeOverlap &&encodeOverlap) const {
    NemotronExpertStreaming *stream = expertStreaming();
    if (!stream || index >= stream->arenas.size() || !stream->arenas[index])
      throw WeightStoreError("streamed Nemotron expert state is missing");
    ExpertArena &arena = *stream->arenas[index];
    PackedExpertStore &store = *stream->stores[index];
    const bool detailEnabled = expertStreamDetailEnabled();
    const bool timingEnabled = expertStreamTimingEnabled() || detailEnabled;
    ExpertStreamTimingTotals &timing = expertStreamTotals(use);
    ExpertStreamDetail detail;
    const auto detailMark = [&] {
      return detailEnabled ? AwakeClock::now()
                           : AwakeClock::time_point{};
    };
    const auto detailElapsed = [&](AwakeClock::time_point start) {
      return detailEnabled ? nanosecondsSince(start) : uint64_t{0};
    };
    const auto invocationStart = detailMark();
    struct FlushResult final {
      uint64_t hostNs = 0;
      metal::CommandTiming command;
    };
    const auto flush = [&](std::atomic<uint64_t> &waitNs) {
      const auto start = AwakeClock::now();
      const size_t encoded = step.graph.dispatches().size();
      metal::CommandGraph pending = std::move(step.graph);
      step.graph = metal::CommandGraph{encoded};
      metal::CommandTiming command =
          model_.backend_.submitCommandAsync(pending.command()).wait();
      const uint64_t hostNs = nanosecondsSince(start);
      if (timingEnabled) addExpertStreamTime(waitNs, hostNs);
      return FlushResult{hostNs, command};
    };
    const uint32_t routeRows = plan.rows();
    const uint32_t routesPerToken = plan.shape().routesPerToken();
    const uint32_t expertCount = plan.shape().experts;
    // Decode's routed union is bounded by rows * routes. One statically
    // encoded pass pair per arena-sized batch keeps the whole layer in one
    // event-ordered command. Batch n + 1's CPU stage starts only after the
    // GPU signals batch n's passes complete, preserving the eviction rule;
    // batches beyond the routed union receive empty tables and write nothing.
    const uint32_t asyncSlots = arena.layout().slots;
    const uint32_t asyncBatches =
        asyncSlots
            ? static_cast<uint32_t>(
                  (uint64_t{routeRows} * routesPerToken + asyncSlots - 1) /
                  asyncSlots)
            : 0;
    const bool asyncEventsReady = [&] {
      if (!asyncBatches ||
          asyncBatches > NemotronExpertStreaming::kMaxAsyncBatches)
        return false;
      if (index >= stream->decodeEvents.size()) return false;
      const NemotronExpertStreaming::DecodeLayerEvents &events =
          stream->decodeEvents[index];
      if (!events.routeReady) return false;
      for (uint32_t batch = 0; batch < asyncBatches; ++batch)
        if (!events.hitsReady[batch] || !events.stageReady[batch]) return false;
      for (uint32_t batch = 0; batch + 1 < asyncBatches; ++batch)
        if (!events.passDone[batch]) return false;
      return true;
    }();
    const bool asyncDecode =
        use == PackedExpertUse::Decode && asyncExpertStagingEnabled() &&
        asyncBatches && asyncBatches <= NemotronExpertStreaming::kMaxAsyncBatches &&
        asyncEventsReady;
    if (use == PackedExpertUse::Decode && asyncExpertStagingEnabled() && !asyncDecode)
      expertStreamTotals(PackedExpertUse::Decode).asyncFallbacks.fetch_add(
          1, std::memory_order_relaxed);
    const auto routeEncodeStart = detailMark();
    ops::MoeCacheSkipBinding cacheSkip;
    const ops::MoeCacheSkipBinding *cacheSkipPointer = nullptr;
    const float skipCoefficient = expertCacheSkipCoefficient();
    if (use == PackedExpertUse::Decode && skipCoefficient > 0.0F) {
      cacheSkip.slotTable = arena.slotTable();
      cacheSkip.threshold =
          skipCoefficient / float(plan.shape().expertsPerToken);
      cacheSkipPointer = &cacheSkip;
    }
    ops::MoE::addRouting(step.graph, buffers, weights, plan, cacheSkipPointer);
    detail.routeEncodeNs = detailElapsed(routeEncodeStart);
    uint64_t captureStep = 0;
    if constexpr (std::is_same_v<Step, TargetModel::VerifyStep>) {
      captureStep = step.routingCaptureStep;
      if (use == PackedExpertUse::Decode)
        routingCapture().encodeLayer(step.graph, buffers, plan, index,
                                     captureStep);
    }
    if (asyncDecode) {
      NemotronExpertStreaming::DecodeLayerEvents &events =
          stream->decodeEvents[index];
      const uint64_t eventValue = ++events.serial;
      step.graph.signal(events.routeReady, eventValue);
      auto owner = std::static_pointer_cast<NemotronExpertStreaming>(
          model_.weights_->expertStreaming);
      const metal::MetalBuffer selected = buffers.scratch.selectedExperts;
      const auto hitsReady = events.hitsReady;
      const auto stageReady = events.stageReady;
      const auto passDone = events.passDone;
      ExpertArena *arenaPointer = &arena;
      PackedExpertStore *storePointer = &store;
      const uint64_t load =
          stream->load.fetch_add(1, std::memory_order_relaxed) + 1;
      RoutingCapture::StepInfo captureInfo;
      if constexpr (std::is_same_v<Step, TargetModel::VerifyStep>) {
        if (captureStep)
          captureInfo = routingCapture().stepInfo(step, captureStep);
      }
      struct ExactUnionState final {
        std::mutex mutex;
        std::vector<uint32_t> ids;
      };
      auto exactUnionState = std::make_shared<ExactUnionState>();
      events.routeReady.notify(
          eventValue,
          [owner, selected, routeRows, routesPerToken, expertCount, index,
           arenaPointer, storePointer, load, hitsReady, stageReady, passDone,
           eventValue, asyncBatches, asyncSlots, captureInfo,
           exactUnionState]() mutable {
            try {
              const auto callbackStart = AwakeClock::now();
              const auto *ids =
                  static_cast<const uint32_t *>(selected.contents());
              if (!ids)
                throw std::logic_error(
                    "Nemotron MoE routes are not CPU-visible");
              auto unionExperts = std::make_shared<std::vector<uint32_t>>();
              unionExperts->reserve(expertCount);
              std::vector<uint8_t> seen(expertCount, 0);
              for (uint64_t i = 0; i < uint64_t{routeRows} * routesPerToken;
                   ++i) {
                const uint32_t expert = ids[i];
                if (expert < expertCount && !seen[expert]) {
                  seen[expert] = 1;
                  unionExperts->push_back(expert);
                }
              }
              orderExpertMajorResidentFirst(*unionExperts, [&](uint32_t expert) {
                return arenaPointer->slotOf(expert) != UINT32_MAX;
              });
              {
                const std::lock_guard<std::mutex> lock(exactUnionState->mutex);
                exactUnionState->ids = *unionExperts;
              }
              const uint64_t unionNs = nanosecondsSince(callbackStart);
              ExpertStreamTimingTotals &timing =
                  expertStreamTotals(PackedExpertUse::Decode);
              timing.routeCallbacks.fetch_add(1, std::memory_order_relaxed);
              addExpertStreamTime(timing.routeUnionNs, unionNs);
              timing.unionExperts.fetch_add(unionExperts->size(),
                                            std::memory_order_relaxed);
              owner->updateVictimScores(index, *unionExperts, expertCount,
                                        arenaPointer);
              auto enqueueBatch =
                  std::make_shared<std::function<void(uint32_t)>>();
              *enqueueBatch = [owner, unionExperts, index, arenaPointer,
                               storePointer, load, hitsReady, stageReady,
                               eventValue, asyncBatches, asyncSlots,
                               callbackStart](uint32_t batch) mutable {
                try {
                  if (!batch) {
                    addExpertStreamTime(expertStreamTotals(PackedExpertUse::Decode).firstEnqueueNs,
                                        nanosecondsSince(callbackStart));
                  }
                  NemotronExpertStreaming::AsyncStageJob job;
                  job.layer = index;
                  job.arena = arenaPointer;
                  job.store = storePointer;
                  const size_t begin = size_t{batch} * asyncSlots;
                  if (begin < unionExperts->size()) {
                    const size_t end = std::min(
                        begin + size_t{asyncSlots}, unionExperts->size());
                    job.ids.assign(unionExperts->begin() + ptrdiff_t(begin),
                                   unionExperts->begin() + ptrdiff_t(end));
                  }
                  job.load = load + batch;
                  job.finalBatch = batch + 1 == asyncBatches;
                  job.tableIndex = batch;
                  job.hitsReady = hitsReady[batch];
                  job.ready = stageReady[batch];
                  job.value = eventValue;
                  job.enqueued = AwakeClock::now();
                  owner->enqueueStage(std::move(job));
                } catch (...) {
                  owner->asyncStageFailures.fetch_add(
                      1, std::memory_order_relaxed);
                  hitsReady[batch].signal(eventValue);
                  stageReady[batch].signal(eventValue);
                }
              };
              routingCapture().writeLayer(captureInfo, routeRows,
                                          routesPerToken, expertCount, index,
                                          *arenaPointer);
              (*enqueueBatch)(0);
              for (uint32_t batch = 1; batch < asyncBatches; ++batch) {
                passDone[batch - 1].notify(
                    eventValue, [enqueueBatch, batch]() mutable {
                      (*enqueueBatch)(batch);
                    });
              }
            } catch (...) {
              owner->asyncStageFailures.fetch_add(1,
                                                  std::memory_order_relaxed);
              for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
                hitsReady[batch].signal(eventValue);
                stageReady[batch].signal(eventValue);
              }
            }
          });
      const auto overlapEncodeStart = detailMark();
      encodeOverlap(step.graph);
      ops::MoE::addGgufGather(step.graph, buffers, weights, plan);
      // Prediction reuses this block's live-row hidden input with the next
      // MoE block's router, matching qwen4's cross-block hint. It is only a
      // host-cache hint. The next block still routes, validates
      // and demand-stages its own union, so a wrong or incomplete hint can
      // cost bytes/time but never alter output.
      std::vector<uint32_t> liveRows;
      uint32_t laneCount = 0;
      bool chainDecode = false;
      if constexpr (std::is_same_v<Step, TargetModel::VerifyStep>) {
        chainDecode = !step.tree;
        laneCount = step.lanes;
        liveRows.assign(step.liveRows.begin(), step.liveRows.end());
      }
      uint32_t predictionLayer = UINT32_MAX;
      const ops::MoeWeights *predictionWeights = nullptr;
      const bool tokenLead = expertLookaheadTokenLeadEnabled();
      if (expertLookaheadEnabled() && chainDecode) {
        if (tokenLead) {
          // Token-lead prediction targets this same MoE block one decode step
          // ahead. Cross-block prediction remains the default control arm.
          predictionLayer = index;
          predictionWeights = &weights;
        } else {
          const uint32_t horizon = expertLookaheadHorizon();
          uint32_t streamedMoeBlocks = 0;
          for (uint32_t next = index + 1; next < model_.weights_->layers.size();
               ++next) {
            const auto *moe = std::get_if<ops::MoeWeights>(
                &model_.weights_->layers[next].ffn);
            if (!moe) continue;
            if (next >= stream->stores.size() || next >= stream->arenas.size() ||
                !stream->stores[next] || !stream->arenas[next])
              continue;
            ++streamedMoeBlocks;
            if (streamedMoeBlocks < horizon) continue;
            predictionLayer = next;
            predictionWeights = moe;
            break;
          }
        }
      }
      if (predictionWeights && index < stream->predictions.size() &&
          events.predictionReady) {
        NemotronExpertStreaming::PredictionBuffers &prediction =
            stream->predictions[index];
        const bool tokenPrediction =
            tokenLead && laneCount && prediction.tokenRows >= laneCount;
        if (prediction.rows >= (tokenPrediction ? laneCount : routeRows)) {
          uint32_t predictionRouteRows = routeRows;
          uint32_t predictionLaneRows = plan.laneRows();
          std::vector<uint32_t> predictionLiveRows = liveRows;
          std::optional<ops::MoePlan> tokenPlan;
          const ops::MoePlan *selectionPlan = &plan;
          ops::MoeBuffers predictionBuffers = buffers;
          if (tokenPrediction) {
            const uint32_t hiddenWidth = model_.geometry_.hiddenSize;
            step.graph.add(
                std::string(ops::kMoeHiddenDeltaPredict),
                {buffers.input, prediction.tokenPrevious,
                 prediction.tokenValid, prediction.tokenHidden},
                MoeHiddenDeltaParams{laneCount, hiddenWidth,
                                           plan.laneRows(), expertTokenLeadDelta()},
                {uint32_t(uint64_t{laneCount} * hiddenWidth), 1, 1},
                {256, 1, 1});
            tokenPlan = ops::MoE::decodePlan(plan.shape(), laneCount, 1,
                                             plan.configuration());
            selectionPlan = &*tokenPlan;
            predictionRouteRows = laneCount;
            predictionLaneRows = 1;
            predictionLiveRows.clear();
            predictionBuffers.input = prediction.tokenHidden;
          }
          predictionBuffers.scratch.groupedInput = prediction.scores;
          predictionBuffers.scratch.selectedExperts = prediction.ids;
          predictionBuffers.scratch.routingWeights = prediction.weights;
          ops::MoE::addRouteSelection(step.graph, predictionBuffers,
                                      *predictionWeights, *selectionPlan);
          step.graph.signal(events.predictionReady, eventValue);
          const metal::MetalBuffer predictedIds = prediction.ids;
          const metal::MetalBuffer predictedWeights = prediction.weights;
          const metal::MetalBuffer predictedScores = prediction.scores;
          ExpertArena *nextArena = stream->arenas[predictionLayer].get();
          PackedExpertStore *nextStore = stream->stores[predictionLayer].get();
          const uint32_t nextExpertCount =
              predictionWeights->blocks().router.outputSize;
          const ops::QuantizedSegment &expertBias =
              predictionWeights->blocks().expertBias;
          const float *bias =
              expertBias.plane0.contents() &&
                      expertBias.plane0.sizeBytes() >=
                          uint64_t{nextExpertCount} * sizeof(float)
                  ? static_cast<const float *>(expertBias.plane0.contents())
                  : nullptr;
          const uint32_t scoreWidth = nextExpertCount > 256 ? 512u : 256u;
          const float scoreMargin = expertLookaheadMargin();
          const uint32_t lookaheadCount = expertLookaheadExperts();
          events.predictionReady.notify(
              eventValue,
              [owner, predictedIds, predictedWeights, predictedScores, bias,
               scoreWidth, scoreMargin, predictionRouteRows, routesPerToken,
               nextExpertCount, predictionLaneRows, laneCount,
               predictionLiveRows, nextArena, nextStore, lookaheadCount,
               exactUnionState, tokenPrediction]() mutable {
                try {
                  const auto *ids = static_cast<const uint32_t *>(
                      predictedIds.contents());
                  const auto *weights = static_cast<const float *>(
                      predictedWeights.contents());
                  const auto *scores = static_cast<const float *>(
                      predictedScores.contents());
                  if (!ids || !weights || !scores) return;
                  std::vector<float> sums(nextExpertCount, -1.0F);
                  std::vector<float> keys(nextExpertCount);
                  std::vector<uint8_t> selected(nextExpertCount);
                  for (uint32_t row = 0; row < predictionRouteRows; ++row) {
                    const uint32_t lane =
                        predictionLaneRows ? row / predictionLaneRows : row;
                    const uint32_t laneRow =
                        predictionLaneRows ? row % predictionLaneRows : 0;
                    if (lane >= laneCount ||
                        (lane < predictionLiveRows.size() &&
                         laneRow >= predictionLiveRows[lane]))
                      continue;
                    std::fill(selected.begin(), selected.end(), uint8_t{0});
                    for (uint32_t route = 0; route < routesPerToken; ++route) {
                      const uint32_t expert =
                          ids[size_t{row} * routesPerToken + route];
                      if (expert < nextExpertCount) selected[expert] = 1;
                    }
                    const float *rowScores =
                        scores + size_t{row} * scoreWidth;
                    float bestUnselected = -std::numeric_limits<float>::infinity();
                    for (uint32_t expert = 0; expert < nextExpertCount; ++expert) {
                      const float probability =
                          1.0F / (1.0F + std::exp(-rowScores[expert]));
                      keys[expert] = probability + (bias ? bias[expert] : 0.0F);
                      if (!selected[expert])
                        bestUnselected = std::max(bestUnselected, keys[expert]);
                    }
                    for (uint32_t route = 0; route < routesPerToken; ++route) {
                      const size_t at = size_t{row} * routesPerToken + route;
                      const uint32_t expert = ids[at];
                      if (expert >= nextExpertCount) continue;
                      // Low-margin winners are the unstable tail of the
                      // cross-block prediction. Dropping them costs little
                      // recall but removes a large fraction of wrong bytes.
                      if (keys[expert] - bestUnselected < scoreMargin) continue;
                      const float weight = weights[at];
                      sums[expert] = std::max(0.0F, sums[expert]) + weight;
                    }
                  }
                  std::vector<uint32_t> order;
                  order.reserve(nextExpertCount);
                  for (uint32_t expert = 0; expert < nextExpertCount; ++expert)
                    if (sums[expert] >= 0.0F) order.push_back(expert);
                  std::stable_sort(order.begin(), order.end(),
                                   [&](uint32_t a, uint32_t b) {
                                     return sums[a] > sums[b];
                                   });
                  std::vector<uint8_t> exactDemand;
                  if (tokenPrediction) {
                    exactDemand.assign(nextExpertCount, 0);
                    const std::lock_guard<std::mutex> lock(exactUnionState->mutex);
                    for (const uint32_t expert : exactUnionState->ids)
                      if (expert < nextExpertCount) exactDemand[expert] = 1;
                  }
                  std::vector<uint32_t> missing;
                  missing.reserve(std::min<size_t>(order.size(), lookaheadCount));
                  for (uint32_t expert : order) {
                    if (missing.size() >= lookaheadCount) break;
                    // A token-lead hint must not duplicate the batch exact
                    // routing has just started; its bytes are for the next
                    // decode step, not a second copy of current demand.
                    if (tokenPrediction && expert < exactDemand.size() &&
                        exactDemand[expert])
                      continue;
                    if (nextArena->slotOf(expert) == UINT32_MAX)
                      missing.push_back(expert);
                  }
                  if (!missing.empty()) {
                    NemotronExpertStreaming::LookaheadJob job;
                    job.store = nextStore;
                    job.prefetchEpoch = nextStore->prefetchEpoch();
                    job.ids = std::move(missing);
                    owner->enqueueLookahead(std::move(job));
                  }
                } catch (...) {
                  // A hint must never poison exact routed-demand staging.
                }
              });
        }
      }
      detail.overlapEncodeNs = detailElapsed(overlapEncodeStart);
      // Run each batch's resident-hit tiles as soon as their table is
      // published. Missing slices are still reading then; their slots are
      // absent from hitSlotTable, so those tiles write nothing. When the
      // reads finish, missSlotTable contains only the newly arrived experts
      // and the second pass completes them without repeating a hit.
      const auto passEncodeStart = detailMark();
      for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
        step.graph.wait(events.hitsReady[batch], eventValue);
        ops::MoeStreamBinding batchHitBinding =
            nemotronStreamBinding(arena, arena.hitSlotTable(batch));
        batchHitBinding.skipShared = batch != 0;
        ops::MoE::addGgufPasses(step.graph, buffers, weights, plan,
                                &batchHitBinding);
        step.graph.wait(events.stageReady[batch], eventValue);
        ops::MoeStreamBinding batchMissBinding =
            nemotronStreamBinding(arena, arena.missSlotTable(batch));
        batchMissBinding.skipShared = true;
        ops::MoE::addGgufPasses(step.graph, buffers, weights, plan,
                                &batchMissBinding);
        if (batch + 1 < asyncBatches)
          step.graph.signal(events.passDone[batch], eventValue);
      }
      detail.passEncodeNs += detailElapsed(passEncodeStart);
      const auto combineEncodeStart = detailMark();
      ops::MoE::addCombine(step.graph, buffers, weights, plan);
      detail.combineEncodeNs = detailElapsed(combineEncodeStart);
      detail.totalNs = detailElapsed(invocationStart);
      if (detailEnabled) {
        constexpr double us = 1.0 / 1000.0;
        fprintf(stderr,
                "expert-stream-detail async=1 use=decode layer=%u rows=%u "
                "union=pending batches=%u total-us=%.1f route-encode-us=%.1f "
                "overlap-encode-us=%.1f pass-encode-us=%.1f "
                "combine-encode-us=%.1f\n",
                index, routeRows, asyncBatches, detail.totalNs * us,
                detail.routeEncodeNs * us, detail.overlapEncodeNs * us,
                detail.passEncodeNs * us, detail.combineEncodeNs * us);
      }
      if (timingEnabled) {
        timing.calls.fetch_add(1, std::memory_order_relaxed);
        timing.rows.fetch_add(routeRows, std::memory_order_relaxed);
        printExpertStreamTiming(use, timing, stream);
      }
      return;
    }
    // Routing is ordered after the resident work already in this graph, so
    // it does not need a separate submission merely because the host will
    // read its result. One flush both completes the routing input and the
    // routing kernels themselves.
    const FlushResult initialFlush = flush(timing.initialWaitNs);
    detail.initialGpuSeconds = initialFlush.command.gpuSeconds;
    detail.initialCommandWallSeconds = initialFlush.command.wallSeconds;
    const uint64_t initialHostNs = initialFlush.hostNs;
    const auto routeReadStart = AwakeClock::now();
    std::vector<uint32_t> unionExperts =
        routedUnion(buffers.scratch.selectedExperts, plan);
    orderExpertMajorResidentFirst(unionExperts, [&](uint32_t expert) {
      return arena.slotOf(expert) != UINT32_MAX;
    });
    detail.routeReadNs = nanosecondsSince(routeReadStart);
    addExpertStreamTime(timing.routeReadNs, detail.routeReadNs);
    if constexpr (std::is_same_v<Step, TargetModel::VerifyStep>) {
      if (use == PackedExpertUse::Decode && captureStep) {
        const RoutingCapture::StepInfo captureInfo =
            routingCapture().stepInfo(step, captureStep);
        routingCapture().writeLayer(captureInfo, routeRows, routesPerToken,
                                    expertCount, index, arena);
      }
    }
    // The latent projections, dense shared expert and route gather do not
    // need the routed experts. Run them on GPU while the host reads the
    // missing routed slices. Their ticket is consumed before the expert
    // passes are encoded, preserving the backend's one-in-flight contract.
    const auto overlapEncodeStart = detailMark();
    encodeOverlap(step.graph);
    ops::MoE::addGgufGather(step.graph, buffers, weights, plan);
    detail.overlapEncodeNs = detailElapsed(overlapEncodeStart);
    const size_t encoded = step.graph.dispatches().size();
    metal::CommandGraph overlapGraph = std::move(step.graph);
    step.graph = metal::CommandGraph{encoded};
    const auto overlapSubmitStart = detailMark();
    metal::CommandTicket overlapTicket =
        model_.backend_.submitCommandAsync(overlapGraph.command());
    detail.overlapSubmitNs = detailElapsed(overlapSubmitStart);
    bool overlapPending = true;
    metal::CommandTiming overlapCommand;
    const ops::MoeStreamBinding binding = nemotronStreamBinding(arena);
    // One batch must fit the arena: stage() may otherwise evict earlier
    // experts of the same batch, whose tiles would then be skipped.
    const uint32_t batchSlots = arena.layout().slots;
    const std::span<const uint32_t> all(unionExperts);
    const auto recordStage = [&](const ExpertArenaStageTiming &stageTiming,
                                 uint64_t stageNs) {
      if (!timingEnabled) return;
      addExpertStreamTime(timing.stageNs, stageNs);
      addExpertStreamTime(timing.claimNs, stageTiming.claimNanoseconds);
      addExpertStreamTime(timing.storeNs, stageTiming.storeNanoseconds);
      addExpertStreamTime(timing.copyNs, stageTiming.copyNanoseconds);
      addExpertStreamTime(timing.publishNs, stageTiming.publishNanoseconds);
      timing.batches.fetch_add(1, std::memory_order_relaxed);
      timing.residentHits.fetch_add(stageTiming.residentHits,
                                    std::memory_order_relaxed);
      timing.missingExperts.fetch_add(stageTiming.missingExperts,
                                      std::memory_order_relaxed);
      timing.storeHitExperts.fetch_add(stageTiming.storeHitExperts,
                                       std::memory_order_relaxed);
      timing.storeReadExperts.fetch_add(stageTiming.storeReadExperts,
                                        std::memory_order_relaxed);
      timing.copyBytes.fetch_add(stageTiming.copyBytes,
                                 std::memory_order_relaxed);
    };
    const auto consumeOverlap = [&] {
      if (!overlapPending) return;
      const auto overlapStart = AwakeClock::now();
      overlapCommand = overlapTicket.wait();
      detail.overlapWaitNs = nanosecondsSince(overlapStart);
      detail.overlapGpuSeconds = overlapCommand.gpuSeconds;
      detail.overlapCommandWallSeconds = overlapCommand.wallSeconds;
      if (timingEnabled)
        addExpertStreamTime(timing.overlapWaitNs, detail.overlapWaitNs);
      overlapPending = false;
    };
    for (size_t begin = 0; begin < all.size(); begin += batchSlots) {
      const size_t end = std::min(begin + size_t{batchSlots}, all.size());
      const auto stageStart = AwakeClock::now();
      ExpertArenaStageTiming stageTiming;
      arena.stage(store, all.subspan(begin, end - begin),
                  stream->load.fetch_add(1, std::memory_order_relaxed) + 1,
                  use, timingEnabled ? &stageTiming : nullptr);
      const uint64_t stageNs = nanosecondsSince(stageStart);
      if (use == PackedExpertUse::Decode && end == all.size() &&
          !expertLookaheadTokenLeadEnabled()) {
        try {
          // Retire even when adaptive lookahead has just turned off: slices
          // predicted while it was on are inside this layer's usefulness
          // window only, and retirement of an empty cache is a no-op.
          store.retirePrefetches();
        } catch (...) {
          // A footprint hint must not affect exact generation.
        }
      }
      detail.stageNs += stageNs;
      detail.batches += 1;
      detail.residentHits += stageTiming.residentHits;
      detail.missingExperts += stageTiming.missingExperts;
      detail.copyBytes += stageTiming.copyBytes;
      recordStage(stageTiming, stageNs);
      consumeOverlap();
      const auto passEncodeStart = detailMark();
      ops::MoE::addGgufPasses(step.graph, buffers, weights, plan, &binding);
      detail.passEncodeNs += detailElapsed(passEncodeStart);
      // A later batch can evict the experts this batch's kernels read, so it
      // must wait for their submission. The final batch has no such consumer:
      // leave it in the step graph, where downstream work remains ordered
      // after it without another host synchronisation.
      if (end < all.size()) {
        if (use == PackedExpertUse::Prefill && prefillExpertPipelineEnabled()) {
          const size_t nextEnd =
              std::min(end + size_t{batchSlots}, all.size());
          NemotronExpertStreaming::LookaheadJob job;
          job.store = &store;
          job.ids.assign(all.begin() + ptrdiff_t(end),
                         all.begin() + ptrdiff_t(nextEnd));
          auto owner = std::static_pointer_cast<NemotronExpertStreaming>(
              model_.weights_->expertStreaming);
          owner->enqueueLookahead(std::move(job));
        }
        const FlushResult passFlush = flush(timing.passWaitNs);
        detail.passFlushNs += passFlush.hostNs;
        detail.passGpuSeconds += passFlush.command.gpuSeconds;
        detail.passCommandWallSeconds += passFlush.command.wallSeconds;
      }
    }
    const auto combineEncodeStart = detailMark();
    ops::MoE::addCombine(step.graph, buffers, weights, plan);
    detail.combineEncodeNs = detailElapsed(combineEncodeStart);
    detail.totalNs = detailElapsed(invocationStart);
    if (detailEnabled) {
      constexpr double us = 1.0 / 1000.0;
      fprintf(stderr,
              "expert-stream-detail use=%s layer=%u rows=%u union=%zu "
              "batches=%u hits=%u miss=%u copy-kib=%.1f total-us=%.1f "
              "route-encode-us=%.1f initial-host-us=%.1f initial-gpu-us=%.1f "
              "initial-cmdwall-us=%.1f route-read-us=%.1f overlap-encode-us=%.1f "
              "overlap-submit-us=%.1f stage-us=%.1f overlap-wait-us=%.1f "
              "overlap-gpu-us=%.1f overlap-cmdwall-us=%.1f pass-encode-us=%.1f "
              "pass-flush-us=%.1f pass-gpu-us=%.1f pass-cmdwall-us=%.1f "
              "combine-encode-us=%.1f\n",
              use == PackedExpertUse::Prefill ? "prefill" : "decode", index,
              plan.rows(), unionExperts.size(), detail.batches,
              detail.residentHits, detail.missingExperts,
              double(detail.copyBytes) / 1024.0, detail.totalNs * us,
              detail.routeEncodeNs * us, initialHostNs * us,
              detail.initialGpuSeconds * 1e6,
              detail.initialCommandWallSeconds * 1e6, detail.routeReadNs * us,
              detail.overlapEncodeNs * us, detail.overlapSubmitNs * us,
              detail.stageNs * us, detail.overlapWaitNs * us,
              detail.overlapGpuSeconds * 1e6,
              detail.overlapCommandWallSeconds * 1e6,
              detail.passEncodeNs * us, detail.passFlushNs * us,
              detail.passGpuSeconds * 1e6, detail.passCommandWallSeconds * 1e6,
              detail.combineEncodeNs * us);
    }
    if (timingEnabled) {
      timing.calls.fetch_add(1, std::memory_order_relaxed);
      timing.rows.fetch_add(plan.rows(), std::memory_order_relaxed);
      timing.unionExperts.fetch_add(unionExperts.size(),
                                    std::memory_order_relaxed);
      printExpertStreamTiming(use, timing, stream);
    }
  }

  // A Mamba-2 block: input norm, the fused in_proj into the packed rows,
  // the conv/scan/gated-norm chain over every sequence's state cells, and
  // the out projection's residual write into `output`.
  void addPrefillMamba(TargetModel::PrefillStep &step,
                       const Mamba2MixerWeights &mixer,
                       const ops::NormWeights &norm,
                       metal::MetalBuffer input,
                       metal::MetalBuffer output) const {
    const TargetModelPrefillBuffers &b = step.buffers;
    const uint32_t layer = step.gdnLayer++;
    model_.addPrefillNorm(step, input, norm,
                          mixer.inputProjection.layout());
    model_.operators_.linear().addPrefill(
        step.graph, b.normalized, mixer.inputProjection, b.gdnPacked,
        b.projectionSums, step.rows, b.linearScratch);
    for (const TargetModelPrefillSequence &sequence : step.sequences) {
      const auto u16 = [&](const metal::MetalBuffer &buffer,
                           uint32_t width) {
        return rowsOf<uint16_t>(model_.backend_, buffer, sequence.rowBegin,
                                sequence.rows, width);
      };
      const auto f32 = [&](const metal::MetalBuffer &buffer,
                           uint32_t width) {
        return rowsOf<float>(model_.backend_, buffer, sequence.rowBegin,
                             sequence.rows, width);
      };
      ops::Mamba2::addPrefill(
          step.graph,
          {u16(b.gdnPacked, model_.geometry_.packedGdnWidth),
           mixer.convolutionWeights, mixer.convolutionBias,
           sequence.convolutionIn[layer],
           sequence.convolutionOut[layer],
           u16(b.gdnPostConv, model_.geometry_.convolutionDimension),
           f32(b.gdnDecay, model_.geometry_.mambaHeads), mixer.decay,
           mixer.skip, mixer.timeBias, sequence.recurrentIn[layer],
           sequence.recurrentOut[layer],
           u16(b.recurrent, model_.geometry_.mambaInnerSize),
           mixer.mixerNorm,
           u16(b.gdnHidden, model_.geometry_.mambaInnerSize)},
          model_.geometry_.mambaShape(), sequence.rows,
          // The gate's sums pass exists for an affine out-projection alone:
          // a block (GGUF) consumer reads no input sums, so its re-read and
          // write of the hidden rows is dead traffic.
          mixer.outputProjection.layout() == ops::WeightLayout::Affine64
              ? prefillSums(model_.backend_, b.projectionSums,
                            sequence.rowBegin, sequence.rows,
                            model_.geometry_.mambaInnerSize)
              : metal::MetalBuffer{});
    }
    model_.addPrefillOutput(step, b.gdnHidden, mixer.outputProjection,
                            input, output);
  }

  // The MoE block: its input norm feeds the router and the ungated
  // experts; the block's output adds to the block input. Bolt's latent
  // experts keep the router hidden-width, gather the latent-down rows and
  // combine latent-wide; the latent-up projection, true residual and dense
  // shared expert then compose outside the MoE op.
  void addPrefillMoe(TargetModel::PrefillStep &step,
                     const TargetLayerWeights &layer, uint32_t index,
                     metal::MetalBuffer input,
                     metal::MetalBuffer output) const {
    const TargetModelPrefillBuffers &b = step.buffers;
    const ops::MoeWeights &weights = std::get<ops::MoeWeights>(layer.ffn);
    ops::Normalization::addRms(step.graph, input, layer.inputNorm,
                               b.normalized, model_.geometry_.hiddenSize,
                               step.rows);
    if (!model_.geometry_.moeLatentSize) {
      ops::MoE::add(step.graph, {b.normalized, input, output, b.moe, {}, {}},
                    weights, *step.moe);
      return;
    }

    const ops::Linear &linear = model_.operators_.linear();
    const ops::BlockMoeWeights &block = weights.blocks();
    const ops::Projection latentDown = moeSegmentProjection(block.latentDown);
    const ops::Projection latentUp = moeSegmentProjection(block.latentUp);
    const ops::Projection sharedUp = moeSegmentProjection(block.up.shared);
    const ops::Projection sharedDown = moeSegmentProjection(block.down.shared);

    const auto encodeLatentShared = [&](metal::CommandGraph &graph) {
      // gdnHidden is rows x mambaInnerSize (8192 on Bolt) scratch of the
      // Mamba layers. A MoE-only layer never runs a mixer, so it holds the
      // shared expert's narrower intermediate here.
      ops::PreparedInput prepared = linear.addPrefill(
          graph, b.normalized, latentDown, b.moeLatentRows,
          b.projectionSums, step.rows, b.linearScratch);
      // The shared expert's relu² activation folds into its up projection's
      // output store, sparing the elementwise pass over the intermediate.
      linear.addPrefillReluSquared(graph, b.normalized, sharedUp,
                                   b.gdnHidden, b.projectionSums, step.rows,
                                   b.linearScratch, prepared);
    };
    const ops::MoeBuffers moeBuffers{
        .input = b.normalized, .residual = b.moeZeroLatent,
        .output = b.moeLatentOutput, .scratch = b.moe,
        .expertInput = b.moeLatentRows};
    if (expertStreaming())
      addStreamedMoe(step, moeBuffers, weights, *step.moe, index,
                     PackedExpertUse::Prefill, encodeLatentShared);
    else {
      encodeLatentShared(step.graph);
      ops::MoE::add(step.graph, moeBuffers, weights, *step.moe);
    }
    // Residual reads and writes are elementwise at the same output address
    // in every linear tile, so the second residual chain may run in place.
    linear.addPrefillResidual(step.graph, b.moeLatentOutput, latentUp, input,
                              output, b.projectionSums, step.rows,
                              b.linearScratch);
    linear.addPrefillResidual(step.graph, b.gdnHidden, sharedDown, output,
                              output, b.projectionSums, step.rows,
                              b.linearScratch);
  }

  // A verify step's Mamba-2 block: the norm, in_proj, conv/scan/norm and
  // residual out_proj replay from a baked indirect command buffer.
  void addVerifyMamba(TargetModel::VerifyStep &step,
                      const Mamba2MixerWeights &mixer,
                      const ops::NormWeights &norm,
                      metal::MetalBuffer input,
                      metal::MetalBuffer output) const {
    const TargetModelVerifyBuffers &b = step.buffers;
    const ops::Linear &linear = model_.operators_.linear();
    const uint32_t layer = step.gdnLayer++;
    const ops::LinearPlan inputPlan = linear.decodePlan(
        mixer.inputProjection, step.planLanes, ops::LinearEpilogue::None,
        nullptr, step.rowCapacity);
    const ops::LinearPlan outputPlan = linear.decodePlan(
        mixer.outputProjection, step.planLanes,
        ops::LinearEpilogue::Residual, nullptr, step.rowCapacity);
    step.graph.beginBakedSpan();
    const ops::PreparedInput normalized = ops::Normalization::addRms(
        step.graph, input, norm, b.normalized,
        model_.geometry_.hiddenSize, step.rows, b.linearScratch,
        inputPlan.input(), false);
    linear.add(step.graph,
               {.input = b.normalized, .output = b.gdnPacked[layer],
                .scratch = b.linearScratch, .prepared = normalized},
               mixer.inputProjection, inputPlan);
    const ops::Mamba2DecodeBuffers mamba{
        b.gdnPacked[layer], mixer.convolutionWeights, mixer.convolutionBias,
        b.currentGdnStates,
        b.nextGdnStates, b.gdnMixed[layer], mixer.decay, mixer.timeBias,
        b.gdnDecay[layer], mixer.skip, mixer.mixerNorm, b.gdnHidden,
        b.linearScratch, b.gdnTape, b.gdnBeta[layer]};
    // The tape lane record carries byte offsets only — the GDN record and
    // the mamba one are layout-identical, the layer stride aside, and the
    // stride the runtime computes is already the mamba shape's. A tree
    // batch runs no tape fold: tapeLanes is only ever set for a chain.
    ops::Mamba2TapeLanes mambaTape;
    const ops::Mamba2TapeLanes *tape = nullptr;
    if (step.tapeLanes) {
      mambaTape.pending = step.tapeLanes->pending;
      mambaTape.step = step.tapeLanes->step;
      mambaTape.rows = step.tapeLanes->rows;
      mambaTape.layerBytes = step.tapeLanes->layerBytes;
      tape = &mambaTape;
    }
    const ops::PreparedInput hidden =
        step.tree
            ? ops::Mamba2::addDecodeTree(
                  step.graph, mamba, b.treeNodes, b.treeCounts,
                  model_.geometry_.mambaShape(), step.lanes, layer,
                  nemotronState(model_.geometry_), outputPlan.input())
            : ops::Mamba2::addDecode(
                  step.graph, mamba, model_.geometry_.mambaShape(),
                  step.lanes, layer, nemotronState(model_.geometry_),
                  outputPlan.input(), step.liveRows, step.rowCapacity, tape);
    linear.add(step.graph,
               {.input = b.gdnHidden, .output = output, .residual = input,
                .scratch = b.linearScratch, .prepared = hidden},
               mixer.outputProjection, outputPlan);
    step.graph.endBakedSpan();
  }

  void addVerifyMoe(TargetModel::VerifyStep &step,
                    const TargetLayerWeights &layer, uint32_t index,
                    metal::MetalBuffer input,
                    metal::MetalBuffer output) const {
    const TargetModelVerifyBuffers &b = step.buffers;
    const ops::MoeWeights &weights = std::get<ops::MoeWeights>(layer.ffn);
    if (!model_.geometry_.moeLatentSize) {
      step.graph.beginBakedSpan();
      ops::Normalization::addRms(step.graph, input, layer.inputNorm,
                                 b.normalized, model_.geometry_.hiddenSize,
                                 step.rows);
      ops::MoE::add(step.graph,
                    {b.normalized, input, output, b.moe, {}, b.verifyRows},
                    weights, *step.moe);
      step.graph.endBakedSpan();
      return;
    }

    const ops::Linear &linear = model_.operators_.linear();
    const ops::BlockMoeWeights &block = weights.blocks();
    const ops::Projection latentDown = moeSegmentProjection(block.latentDown);
    const ops::Projection latentUp = moeSegmentProjection(block.latentUp);
    const ops::Projection sharedUp = moeSegmentProjection(block.up.shared);
    const ops::Projection sharedDown = moeSegmentProjection(block.down.shared);
    const ops::LinearPlan latentDownPlan = linear.decodePlan(
        latentDown, step.planLanes, ops::LinearEpilogue::None, nullptr,
        step.rowCapacity);
    const ops::LinearPlan latentUpPlan = linear.decodePlan(
        latentUp, step.planLanes, ops::LinearEpilogue::Residual, nullptr,
        step.rowCapacity);
    const ops::LinearPlan sharedUpPlan = linear.decodePlan(
        sharedUp, step.planLanes, ops::LinearEpilogue::ReluSquared, nullptr,
        step.rowCapacity);
    const ops::LinearPlan sharedDownPlan = linear.decodePlan(
        sharedDown, step.planLanes, ops::LinearEpilogue::Residual, nullptr,
        step.rowCapacity);

    const bool bake = !expertStreaming();
    if (bake) step.graph.beginBakedSpan();
    // The router reads the bf16 rows as well as the linear consumer's
    // table, so the row stores must stay on even under RICHENGINE_NORM_NR.
    const ops::PreparedInput normalized = ops::Normalization::addRms(
        step.graph, input, layer.inputNorm, b.normalized,
        model_.geometry_.hiddenSize, step.rows, b.linearScratch,
        latentDownPlan.input(), true);
    const auto encodeLatentShared = [&](metal::CommandGraph &graph) {
      ops::PreparedInput prepared = linear.add(
          graph,
          {.input = b.normalized, .output = b.moeLatentRows,
           .scratch = b.linearScratch, .prepared = normalized},
          latentDown, latentDownPlan);
      // gdnHidden is idle on this MoE-only layer and wide enough for the
      // shared expert's intermediate (8192 >= 5376 on Bolt).
      linear.add(graph,
                 {.input = b.normalized, .output = b.gdnHidden,
                  .scratch = b.linearScratch, .prepared = prepared},
                 sharedUp, sharedUpPlan);
    };
    const ops::MoeBuffers moeBuffers{
        .input = b.normalized, .residual = b.moeZeroLatent,
        .output = b.moeLatentOutput, .scratch = b.moe,
        .verifyRows = b.verifyRows,
        .expertInput = b.moeLatentRows};
    if (expertStreaming()) {
      addStreamedMoe(step, moeBuffers, weights, *step.moe, index,
                     PackedExpertUse::Decode, encodeLatentShared);
    } else {
      encodeLatentShared(step.graph);
      ops::MoE::add(step.graph, moeBuffers, weights, *step.moe);
    }
    // Residual reads and writes are elementwise at the same output address
    // in every linear tile, so the second residual chain may run in place.
    linear.add(step.graph,
               {.input = b.moeLatentOutput, .output = output,
                .residual = input, .scratch = b.linearScratch},
               latentUp, latentUpPlan);
    linear.add(step.graph,
               {.input = b.gdnHidden, .output = output, .residual = output,
                .scratch = b.linearScratch},
               sharedDown, sharedDownPlan);
    if (bake) step.graph.endBakedSpan();
  }

  const TargetModel &model_;
};

TargetModelWeights loadNemotronWeights(metal::MetalBackend &backend,
                                       const TargetLayout &layout,
                                       const TargetFiles &files) {
  requireNemotronLayout(layout);
  // The arch's only source: a nemotron_h_moe GGUF's images. No packed
  // schema or safetensors map covers the tensor set.
  const auto *gguf =
      std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files);
  if (!gguf)
    throw WeightStoreError("nemotron loads from a GGUF only");
  const BlockTargetFormat format;
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  TargetModelWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  std::shared_ptr<NemotronExpertStreaming> streaming;
  const float expertOffload = nemotronExpertOffloadFraction(layout);
  const bool streamExperts =
      layout.moeLatentSize != 0 && gguf->get().streamsExperts() &&
      expertOffload > 0.0F;
  if (streamExperts) {
    streaming = std::make_shared<NemotronExpertStreaming>();
    streaming->readers = std::make_shared<SsdReaders>(kSsdReaders);
    streaming->stores.resize(layout.layers);
    streaming->arenas.resize(layout.layers);
    streaming->offload = expertOffload;
    result.expertStreaming = streaming;
    result.expertMaterializedBytes =
        std::make_shared<std::atomic<uint64_t>>(0);
  }
  for (uint32_t index = 0; index < layout.layers; ++index) {
    WeightFile file = gguf->get().layer(index);
    auto &layer = result.layers.emplace_back();
    layer.inputNorm =
        format.norm(file, layout.hiddenSize, "input-norm");
    layer.inputNorm.rmsEpsilon = layout.rmsEpsilon;
    // The variants' first alternatives (GdnMixerWeights, DenseFfnWeights)
    // are what a default member holds — an unused slot must hold its Empty
    // record or zero projections register in the runtime geometry.
    if (layout.isMoeLayer(index)) {
      layer.mixer = EmptyMixerWeights{};
      layer.ffn = readNemotronMoe(file, layout.moeLatentSize != 0,
                                  streamExperts);
      if (streamExperts) {
        const std::filesystem::path path =
            gguf->get().ensureExpertStream(index);
        GgufExpertStreamFile stream =
            openGgufExpertStream(path, index, gguf->get().sourceBytes());
        PackedExpertTable table = stream.table;
        ExpertSlotPlanes planes{};
        for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
          for (uint32_t plane = 0; plane < kPackedExpertPlanes; ++plane)
            planes[z][plane] =
                table.regions[z * kPackedExpertPlanes + plane].sliceBytes;
        const uint64_t expertBytes = table.expertBytes();
        const uint64_t totalBytes = expertBytes * table.experts;
        const double residentShare = 1.0 - double(streaming->offload);
        uint64_t arenaBytes = std::max(
            expertBytes, uint64_t(double(totalBytes) * residentShare));
        const auto &capacityProfile = expertCapacityProfile();
        if (const auto profile = capacityProfile.find(index);
            profile != capacityProfile.end()) {
          const uint32_t slots = std::clamp(profile->second, 1u, table.experts);
          arenaBytes = std::min(totalBytes, expertBytes * uint64_t{slots});
        } else if (const auto reference = boltCapacityReferenceSlots(
                       index, table.experts, residentShare)) {
          arenaBytes = std::min(totalBytes, expertBytes * uint64_t{*reference});
        }
        PackedExpertStoreOptions storeOptions;
        // The correctness scaffold still stages through the production host
        // cache. Keep it bounded per layer; direct-to-slot reads replace
        // this scaffold in Phase 2.
        // Size the hint cache for the policy that may become active later.
        // These are bounds, not preallocation: adaptive-off performs no
        // speculative reads, while adaptive-on must find the same width-9
        // capacity the pressure-regime measurements used.
        const uint32_t prefetchExperts = std::max(
            expertLookaheadExperts(),
            prefillExpertPipelineEnabled() ? prefillPipelineExperts() : 0);
        storeOptions.cacheBytes =
            prefetchExperts
                ? uint64_t{prefetchExperts} * expertBytes
                : std::max<uint64_t>(16ULL << 20, expertBytes * 2);
        storeOptions.readers = streaming->readers;
        storeOptions.prefetchSlices =
            uint64_t{prefetchExperts} * kPackedExpertRegions;
        streaming->stores[index] = std::make_unique<PackedExpertStore>(
            table, openRowReader(stream.source), storeOptions);
        ExpertArenaOptions arenaOptions;
        arenaOptions.bytes = std::min(totalBytes, arenaBytes);
        arenaOptions.largestBuffer =
            backend.capabilities().maxBufferLengthBytes;
        arenaOptions.experts = table.experts;
        streaming->arenas[index] = std::make_unique<ExpertArena>(
            backend, planes, table, arenaOptions);
        streaming->arenas[index]->setMaterializedAccounting(
            result.expertMaterializedBytes);
        result.expertPlannedBytes += arenaOptions.bytes;
      }
    } else {
      layer.ffn = EmptyFfnWeights{};
      if (layout.isFullAttentionLayer(index))
        layer.mixer =
            readNemotronAttention(file, format, layout.mixerGeometry());
      else
        layer.mixer = readMambaMixer(file, format, layout);
    }
    file.finish();
    result.files.push_back(file.record());
  }
  {
    // The batch commit replays every mamba layer in one dispatch, so its
    // ssm_a operand is the layers' decays stacked in state order.
    const uint32_t cells = layout.gdnStateLayout().layers;
    result.mambaDecays = backend.allocateBuffer(
        uint64_t{cells} * layout.mambaHeads * sizeof(float),
        metal::BufferStorage::Shared, "mamba-decays");
    float *decays = static_cast<float *>(result.mambaDecays.contents());
    uint32_t cell = 0;
    for (const TargetLayerWeights &layer : result.layers)
      if (const auto *mamba =
              std::get_if<Mamba2MixerWeights>(&layer.mixer)) {
        std::memcpy(decays + uint64_t{cell} * layout.mambaHeads,
                    mamba->decay.contents(),
                    layout.mambaHeads * sizeof(float));
        ++cell;
      }
    if (cell != cells)
      throw WeightStoreError("nemotron mamba layer count mismatch");
  }
  {
    WeightFile file = gguf->get().head();
    result.finalNorm =
        format.norm(file, layout.hiddenSize, "final-norm");
    result.finalNorm.rmsEpsilon = layout.rmsEpsilon;
    result.logitsProjection =
        format.projection(file,
                          paddedVocabularySize(layout.vocabularySize),
                          layout.hiddenSize, "logits");
    // bf16 logits would round near-ties together: their spacing is 0.125
    // at logits of 16 to 32.
    result.logitsProjection.destination = ops::FloatOutput::Float32;
    file.finish();
    result.files.push_back(file.record());
  }
  {
    WeightFile file = gguf->get().embedding();
    result.tokenEmbedding =
        format.embedding(file, layout.vocabularySize, layout.hiddenSize);
    file.finish();
    result.files.push_back(file.record());
  }
  result.manifestFingerprintSha256 =
      weightManifestFingerprint(result.files);
  result.actualAllocatedBytes = metal::allocationDelta(
      allocationBaseline, backend.memoryStats().allocatedBytes);
  if (streamExperts)
    routingCapture().configure(backend, layout, result.layers,
                               gguf->get().sourceBytes());
  return result;
}

std::unique_ptr<TargetLayerEncoder>
makeNemotronLayerEncoder(const TargetModel &model) {
  return std::make_unique<NemotronLayerEncoder>(model);
}

} // namespace richengine::model
