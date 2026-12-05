// The streamed routed experts of a GGUF MoE block against the resident
// path: one synthetic packed layer whose Q8_0 planes carry per-expert
// patterns, loaded once as resident WeightFile segments and once through
// PackedExpertStore + ExpertArena. The resident dispatch is ops::MoE::add
// with the fused gate/up tile off (RICHENGINE_MOE_GGUF_FUSED_OFF), so both
// sides run the same three split staged passes and may differ only in how
// a tile's expert resolves its planes — resident segment offsets against
// the arena's slot and chunk tables. The streamed side replays the
// encoder's route-first sequence: routing, host union read, per-round
// stage + passes + combine. Two arena geometries cover the cases: every
// expert resident across a floor and an elastic chunk, and one slot,
// which forces a stage/evict round per expert.

#include "model/ExpertArena.hpp"
#include "model/ExpertStagingPool.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/PackedExpertStore.hpp"
#include "model/SsdReaders.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "model/WeightSource.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

using richengine::model::ExpertArena;
using richengine::model::ExpertArenaOptions;
using richengine::model::ExpertArenaReadaheadPlacement;
using richengine::model::ExpertArenaStageTiming;
using richengine::model::ExpertSlotPlanes;
using richengine::model::ExpertStagingPool;
using richengine::model::GgufPlaneBytes;
using richengine::model::GgufTensorDescriptor;
using richengine::model::ggufPlaneBytes;
using richengine::model::kPackedExpertPlanes;
using richengine::model::kPackedExpertProjections;
using richengine::model::kPackedExpertRegions;
using richengine::model::kSsdReaders;
using richengine::model::kWeightFileAlignment;
using richengine::model::openRowReader;
using richengine::model::packedExpertTable;
using richengine::model::PackedExpertSlices;
using richengine::model::PackedExpertStore;
using richengine::model::PackedExpertStoreOptions;
using richengine::model::PackedExpertUse;
using richengine::model::packedImage;
using richengine::model::readQuantizedSegment;
using richengine::model::SsdReaders;
using richengine::model::WeightFile;
using richengine::model::WeightImages;
using richengine::model::WeightSource;
using richengine::metal::BufferStorage;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::metal::SharedEvent;
using richengine::ops::addGgufFloat;
using richengine::ops::addGgufFloatPairM8;
using richengine::ops::BlockMoeWeights;
using richengine::ops::kMoeScratchFields;
using richengine::ops::moeGgufPrefillTile;
using richengine::ops::MoeBuffers;
using richengine::ops::MoeConfig;
using richengine::ops::MoeExpertTile;
using richengine::ops::MoeGgufTile;
using richengine::ops::MoePlan;
using richengine::ops::MoeScratch;
using richengine::ops::MoeShape;
using richengine::ops::MoeStreamBinding;
using richengine::ops::MoeWeights;
using richengine::ops::MoeWorkspace;
using richengine::ops::MoE;
using richengine::ops::FloatOutput;
using richengine::ops::FloatTile;
using richengine::ops::QuantizedSegment;
using richengine::ops::WeightLayout;

[[noreturn]] void fail(const std::string &message) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string &message) {
    if (!condition) fail(message);
}

// RowReader wrapper whose fixed per-read latency makes speculative piece
// scheduling deterministic enough to test takeover without a timing race.
class DelayedRowReader final : public richengine::model::RowReader {
  public:
    DelayedRowReader(std::unique_ptr<richengine::model::RowReader> inner,
                     std::chrono::microseconds delay)
        : inner_(std::move(inner)), delay_(delay) {}

    void read(uint64_t offset, std::span<uint8_t> bytes) override {
        std::this_thread::sleep_for(delay_);
        inner_->read(offset, bytes);
    }

    void checkUnchanged() override { inner_->checkUnchanged(); }
    [[nodiscard]] uint64_t size() const override { return inner_->size(); }

  private:
    std::unique_ptr<richengine::model::RowReader> inner_;
    std::chrono::microseconds delay_;
};

class TempDirectory final {
public:
    TempDirectory() {
        std::string pattern =
            (std::filesystem::temp_directory_path() /
             "richengine-qwen4exp-stream.XXXXXX").string();
        char *created = mkdtemp(pattern.data());
        if (!created) fail("unable to create temporary directory");
        path_ = created;
    }
    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    [[nodiscard]] const std::filesystem::path &path() const noexcept {
        return path_;
    }
private:
    std::filesystem::path path_;
};

uint64_t alignPacked(uint64_t value) {
    return (value + kWeightFileAlignment - 1) &
        ~(uint64_t{kWeightFileAlignment} - 1);
}

// One tensor of the synthetic packed file: the descriptor's words and its
// plane byte counts.
struct SyntheticTensor {
    std::array<uint32_t, 7> words;
    std::array<uint64_t, 3> planes;
};

SyntheticTensor q8oTensor(uint32_t rows, uint32_t columns,
                          const QuantFormat &format) {
    const GgufPlaneBytes planes = ggufPlaneBytes(format, rows, columns);
    return {{format.ggml_type, rows, columns, format.plane0_bytes,
             format.plane1_bytes, format.meta_bytes, format.meta_groups},
            {planes.plane0, planes.plane1, planes.meta}};
}

SyntheticTensor f32Tensor(uint32_t rows, uint32_t columns) {
    return {{richengine::model::ggml::kF32, rows, columns, 0, 0, 0, 0},
            {uint64_t{rows} * columns * sizeof(float), 0, 0}};
}

// A packed file holding the tensors back to back like the packer's, each
// plane section filled by fill(tensor, plane, byte): plane is 0 plane0,
// 1 plane1, 2 meta; byte its offset inside the plane.
void writePackedGguf(const std::filesystem::path &path,
                     const std::vector<SyntheticTensor> &tensors,
                     const std::function<uint8_t(size_t, size_t, uint64_t)>
                         &fill) {
    std::vector<uint64_t> sizes;
    std::vector<size_t> descriptorSection;
    std::vector<std::array<int64_t, 3>> planeSection(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        planeSection[i] = {-1, -1, -1};
        descriptorSection.push_back(sizes.size());
        sizes.push_back(sizeof(GgufTensorDescriptor));
        for (uint32_t p = 0; p < 3; ++p)
            if (tensors[i].planes[p]) {
                planeSection[i][p] = static_cast<int64_t>(sizes.size());
                sizes.push_back(tensors[i].planes[p]);
            }
    }
    uint64_t offset = 16;
    std::vector<uint64_t> starts;
    for (uint64_t bytes : sizes) {
        starts.push_back(alignPacked(offset));
        offset = starts.back() + bytes;
    }
    const uint64_t fileBytes = alignPacked(offset);
    std::filesystem::create_directories(path.parent_path());
    int descriptor = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC,
                          0600);
    if (descriptor < 0) fail("unable to create synthetic packed file");
    std::array<uint8_t, 16> header{};
    std::memcpy(header.data(), "MDFQ0001", 8);
    if (pwrite(descriptor, header.data(), header.size(), 0) !=
        static_cast<ssize_t>(header.size())) {
        close(descriptor);
        fail("unable to write synthetic packed header");
    }
    if (ftruncate(descriptor, static_cast<off_t>(fileBytes)) != 0) {
        close(descriptor);
        fail("unable to size synthetic packed file");
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        const SyntheticTensor &tensor = tensors[i];
        std::array<uint8_t, sizeof(GgufTensorDescriptor)> bytes{};
        std::memcpy(bytes.data(), tensor.words.data(),
                    tensor.words.size() * sizeof(uint32_t));
        std::memcpy(bytes.data() + 32, tensor.planes.data(),
                    tensor.planes.size() * sizeof(uint64_t));
        if (pwrite(descriptor, bytes.data(), bytes.size(),
                   static_cast<off_t>(starts[descriptorSection[i]])) !=
            static_cast<ssize_t>(bytes.size())) {
            close(descriptor);
            fail("unable to write a synthetic GGUF descriptor");
        }
        for (uint32_t p = 0; p < 3; ++p) {
            const int64_t section = planeSection[i][p];
            if (section < 0) continue;
            const uint64_t planeBytes = tensor.planes[p];
            std::vector<uint8_t> plane(planeBytes);
            for (uint64_t b = 0; b < planeBytes; ++b)
                plane[b] = fill(i, static_cast<size_t>(p), b);
            if (pwrite(descriptor, plane.data(), plane.size(),
                       static_cast<off_t>(starts[section])) !=
                static_cast<ssize_t>(plane.size())) {
                close(descriptor);
                fail("unable to write a synthetic GGUF plane");
            }
        }
    }
    close(descriptor);
}

// The synthetic block: hidden 256, eight experts (the F32 router's addGgufFloat
// needs its output a multiple of 8), top-2 plus the shared route, a 256-wide
// intermediate — every dimension a whole 256-row tile.
constexpr uint32_t kHidden = 256;
constexpr uint32_t kExperts = 512;
constexpr uint32_t kTopK = 10;
// Differ from kHidden: hit/miss repetitions must not alias the gate plane's
// intermediate-width rows with the down pass's hidden-width final rows.
constexpr uint32_t kIntermediate = 512;

// A one-thread function queue with the production asynchronous staging
// worker's shape: event callbacks only enqueue; the worker performs the
// arena mutation and raises the staging events.
class FunctionWorker final {
  public:
    FunctionWorker() : thread_([this] { run(); }) {}
    FunctionWorker(const FunctionWorker &) = delete;
    FunctionWorker &operator=(const FunctionWorker &) = delete;
    ~FunctionWorker() {
        {
            const std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        wake_.notify_one();
        thread_.join();
    }

    void enqueue(std::function<void()> job) {
        {
            const std::lock_guard lock(mutex_);
            jobs_.push_back(std::move(job));
        }
        wake_.notify_one();
    }

  private:
    void run() {
        for (;;) {
            std::function<void()> job;
            {
                std::unique_lock lock(mutex_);
                wake_.wait(lock, [&] { return stopping_ || !jobs_.empty(); });
                if (stopping_ && jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            job();
        }
    }

    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<std::function<void()>> jobs_;
    bool stopping_ = false;
    std::thread thread_;
};

// The file's tensors in readMoeBlock's order. Q8_0 plane0 holds signed
// quants that vary per 256-row expert tile (each tile's slice is 65536
// bytes at hidden 256) and per byte; meta is fp16 1.0 pairs; the floats
// are a small ramp so the router and scalar gate stay finite.
void writeFixtureFile(const std::filesystem::path &path) {
    const QuantFormat &q80 = kQuantFormats[GGUF_FMT_Q80];
    const std::vector<SyntheticTensor> tensors{
        f32Tensor(kExperts, kHidden),
        q8oTensor(kExperts * kIntermediate, kHidden, q80),
        q8oTensor(kExperts * kIntermediate, kHidden, q80),
        q8oTensor(kExperts * kHidden, kIntermediate, q80),
        q8oTensor(kIntermediate, kHidden, q80),
        q8oTensor(kIntermediate, kHidden, q80),
        q8oTensor(kHidden, kIntermediate, q80),
        f32Tensor(1, kHidden),
    };
    const auto fill = [](size_t tensor, size_t plane, uint64_t byte) {
        if (tensor == 0 || tensor == 7) {
            const uint32_t word = static_cast<uint32_t>(byte / 4);
            const uint32_t bits = 0x3C000000u + (word % 1024u) * 0x110u;
            return static_cast<uint8_t>(bits >> ((byte % 4) * 8));
        }
        if (plane == 2)
            return static_cast<uint8_t>((byte & 1) ? 0x3C : 0x00);
        const uint64_t expert = byte / 65536;
        return static_cast<uint8_t>(((byte * 7 + expert * 13 +
                                      tensor * 5) %
                                     17) -
                                    8);
    };
    writePackedGguf(path, tensors, fill);
}

MoeWeights loadWeights(MetalBackend &backend,
                       const std::filesystem::path &packed) {
    WeightImages images(backend);
    WeightFile file = images.load(
        packedImage(packed, "test/layer-0.bin", "MDFQ0001", 0, 0));
    BlockMoeWeights block;
    block.router = readQuantizedSegment(file, "router");
    block.gate.routed = readQuantizedSegment(file, "experts-gate");
    block.up.routed = readQuantizedSegment(file, "experts-up");
    block.down.routed = readQuantizedSegment(file, "experts-down");
    block.gate.shared = readQuantizedSegment(file, "shared-expert-gate");
    block.up.shared = readQuantizedSegment(file, "shared-expert-up");
    block.down.shared = readQuantizedSegment(file, "shared-expert-down");
    block.sharedScalarGate =
        readQuantizedSegment(file, "shared-expert-scalar-gate");
    file.finish();
    return MoeWeights{std::move(block)};
}

// The routed union the encoder reads off selectedExperts: rows *
// routesPerToken ids, routed ids below `experts`, the shared route's id
// `experts`, ~0u padding.
std::vector<uint32_t> routedUnion(const MetalBuffer &selectedExperts,
                                  const MoePlan &plan) {
    const uint32_t rows = plan.rows();
    const uint32_t routes = plan.shape().routesPerToken();
    const uint32_t experts = plan.shape().experts;
    const auto *ids =
        static_cast<const uint32_t *>(selectedExperts.contents());
    require(ids != nullptr, "selectedExperts is not CPU-visible");
    std::vector<uint32_t> unionExperts;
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

struct StepBuffers final {
    MetalBuffer input;
    MetalBuffer residual;
    MetalBuffer output;
    MoeScratch scratch;
    MetalBuffer verifyRows;
};

StepBuffers makeBuffers(MetalBackend &backend, const MoePlan &plan,
                        const MetalBuffer &output, uint32_t liveRows = 0) {
    StepBuffers buffers;
    const uint64_t rowBytes =
        uint64_t{plan.rows()} * plan.shape().hiddenSize * sizeof(uint16_t);
    buffers.input = backend.allocateBuffer(rowBytes, BufferStorage::Shared,
                                           "stream-input");
    buffers.residual = backend.allocateBuffer(rowBytes, BufferStorage::Shared,
                                              "stream-residual");
    std::memset(buffers.residual.contents(), 0, rowBytes);
    buffers.output = output;
    const MoeWorkspace &workspace = plan.workspace();
    for (const auto &field : kMoeScratchFields)
        buffers.scratch.*field.buffer =
            workspace.*field.bytes
                ? backend.allocateBuffer(workspace.*field.bytes,
                                         BufferStorage::Shared,
                                         "stream-moe-scratch")
                : MetalBuffer{};
    // bf16 rows of small mixed values: {1.0, 0.5, -1.0, 2.0} cycling.
    static constexpr uint16_t values[4] = {0x3F80, 0x3F00, 0xBF80, 0x4000};
    auto *input = static_cast<uint16_t *>(buffers.input.contents());
    const uint64_t elements = rowBytes / sizeof(uint16_t);
    for (uint64_t i = 0; i < elements; ++i) input[i] = values[i % 4];
    if (liveRows) {
        buffers.verifyRows = backend.allocateBuffer(
            sizeof(uint32_t), BufferStorage::Shared, "stream-verify-rows");
        *static_cast<uint32_t *>(buffers.verifyRows.contents()) = liveRows;
    }
    return buffers;
}

MoeBuffers moeBuffers(const StepBuffers &buffers) {
    return {buffers.input, buffers.residual, buffers.output, buffers.scratch,
            {}, buffers.verifyRows};
}

// The arena's expert-major span stride. The synthetic experts are whole
// 256-row tiles, so their padded and compact-native plane traversals agree;
// validRows only has to name the gate/up rows per expert.
MoeStreamBinding streamBinding(const ExpertArena &arena,
                               const MetalBuffer &slots) {
    MoeStreamBinding binding{slots, arena.chunkAddresses(),
                             arena.layout().floorSlots,
                             arena.layout().chunkSlots};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
            binding.planeStrides[z][p] =
                static_cast<uint32_t>(arena.spanBytes());
    binding.validRows = kIntermediate;
    return binding;
}

// The encoder's streamed sequence for one block: routing alone, the union
// read, then per arena-sized round a stage and that round's passes, and
// the combine last.
void runStreamed(MetalBackend &backend, const MoeWeights &weights,
                 const MoePlan &plan, ExpertArena &arena,
                 PackedExpertStore &store, const StepBuffers &buffers) {
    CommandGraph route;
    MoE::addRouting(route, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommand(route.dispatches());
    const std::vector<uint32_t> unionExperts =
        routedUnion(buffers.scratch.selectedExperts, plan);
    require(!unionExperts.empty(), "the synthetic routes selected nothing");
    CommandGraph work;
    MoE::addGgufGather(work, moeBuffers(buffers), weights, plan);
    const MoeStreamBinding binding =
        streamBinding(arena, arena.slotTable());
    const uint32_t slots = arena.layout().slots;
    const std::span<const uint32_t> all(unionExperts);
    uint64_t load = 0;
    for (size_t begin = 0; begin < all.size(); begin += slots) {
        const size_t end = std::min(begin + size_t{slots}, all.size());
        arena.stage(store, all.subspan(begin, end - begin), ++load,
                    PackedExpertUse::Prefill, nullptr, true);
        MoE::addGgufPasses(work, moeBuffers(buffers), weights, plan,
                           &binding);
        (void)backend.submitCommand(work.dispatches());
        work = CommandGraph{};
    }
    CommandGraph combine;
    MoE::addCombine(combine, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommand(combine.dispatches());
}

void runResident(MetalBackend &backend, const MoeWeights &weights,
                 const MoePlan &plan, const StepBuffers &buffers) {
    CommandGraph graph;
    MoE::add(graph, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommand(graph.dispatches());
}

// The serialized hit/miss split, validated against the exact routed union
// before either expert pass runs. This is the decisive partition test of the
// asynchronous decode experiment: every routed expert must appear in exactly
// one table, at the slot the arena believes it owns, and no unrouted expert
// may appear in either table.
std::pair<uint32_t, uint32_t>
validateSplitTables(const ExpertArena &arena,
                    const std::vector<uint32_t> &unionExperts) {
    const auto *hits = static_cast<const uint32_t *>(
        arena.hitSlotTable().contents());
    const auto *misses = static_cast<const uint32_t *>(
        arena.missSlotTable().contents());
    require(hits && misses, "split slot tables are not CPU-visible");
    std::vector<uint8_t> routed(kExperts, 0);
    for (const uint32_t expert : unionExperts) routed[expert] = 1;
    uint32_t hitCount = 0;
    uint32_t missCount = 0;
    for (uint32_t expert = 0; expert < kExperts; ++expert) {
        const bool hit = hits[expert] != UINT32_MAX;
        const bool miss = misses[expert] != UINT32_MAX;
        require(!(hit && miss), "an expert appears in both split tables");
        require((hit || miss) == bool(routed[expert]),
                "split table partition does not match the routed union");
        if (hit) {
            require(hits[expert] == arena.slotOf(expert),
                    "hit table slot disagrees with arena residency");
            ++hitCount;
        }
        if (miss) {
            require(misses[expert] == arena.slotOf(expert),
                    "miss table slot disagrees with arena residency");
            ++missCount;
        }
    }
    return {hitCount, missCount};
}

std::vector<uint32_t>
runStreamedSplit(MetalBackend &backend, const MoeWeights &weights,
                 const MoePlan &plan, ExpertArena &arena,
                 PackedExpertStore &store, const StepBuffers &buffers,
                 uint64_t &load) {
    CommandGraph route;
    MoE::addRouting(route, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommand(route.dispatches());
    const std::vector<uint32_t> unionExperts =
        routedUnion(buffers.scratch.selectedExperts, plan);
    require(!unionExperts.empty(), "the synthetic routes selected nothing");
    require(unionExperts.size() <= arena.layout().slots,
            "the split fixture union exceeds the arena");
    arena.stageSplit(store, std::span<const uint32_t>(unionExperts), ++load,
                     PackedExpertUse::Decode, [] {}, nullptr, true);
    validateSplitTables(arena, unionExperts);
    CommandGraph gather;
    MoE::addGgufGather(gather, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommand(gather.dispatches());
    const MoeStreamBinding hitBinding =
        streamBinding(arena, arena.hitSlotTable());
    MoeStreamBinding missBinding =
        streamBinding(arena, arena.missSlotTable());
    missBinding.skipShared = true;
    CommandGraph hit;
    MoE::addGgufPasses(hit, moeBuffers(buffers), weights, plan, &hitBinding);
    (void)backend.submitCommand(hit.dispatches());
    CommandGraph miss;
    MoE::addGgufPasses(miss, moeBuffers(buffers), weights, plan, &missBinding);
    (void)backend.submitCommand(miss.dispatches());
    CommandGraph combine;
    MoE::addCombine(combine, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommand(combine.dispatches());
    return unionExperts;
}

// The production decode form of the same split: routing, the host union
// read, both table publications and both expert repetitions live in one
// event-ordered command. `serialized` mirrors
// RICHENGINE_QWEN4_EXPERT_ASYNC_SPLIT_SERIALIZE: the hits pass also waits
// for the misses' bytes, removing the intended CPU/GPU copy overlap while
// keeping production's single-command encode order.
std::vector<uint32_t>
runStreamedSplitAsync(MetalBackend &backend, const MoeWeights &weights,
                      const MoePlan &plan, ExpertArena &arena,
                      PackedExpertStore &store, const StepBuffers &buffers,
                      uint64_t &load, bool serialized) {
    SharedEvent routeReady = backend.newSharedEvent();
    SharedEvent hitsReady = backend.newSharedEvent();
    SharedEvent stageReady = backend.newSharedEvent();
    const uint64_t value = ++load;
    auto unionOut = std::make_shared<std::vector<uint32_t>>();
    auto errorOut = std::make_shared<std::string>();
    CommandGraph graph;
    MoE::addRouting(graph, moeBuffers(buffers), weights, plan);
    graph.signal(routeReady, value);
    const MetalBuffer selected = buffers.scratch.selectedExperts;
    routeReady.notify(value, [&, selected, unionOut, errorOut, value]() mutable {
        try {
            const std::vector<uint32_t> unionExperts =
                routedUnion(selected, plan);
            *unionOut = unionExperts;
            arena.stageSplit(store, std::span<const uint32_t>(unionExperts),
                             value, PackedExpertUse::Decode,
                             [&] { hitsReady.signal(value); }, nullptr, true);
            stageReady.signal(value);
        } catch (const std::exception &error) {
            *errorOut = error.what();
            hitsReady.signal(value);
            stageReady.signal(value);
        } catch (...) {
            *errorOut = "unknown asynchronous split staging failure";
            hitsReady.signal(value);
            stageReady.signal(value);
        }
    });
    MoE::addGgufGather(graph, moeBuffers(buffers), weights, plan);
    const MoeStreamBinding hitBinding =
        streamBinding(arena, arena.hitSlotTable());
    MoeStreamBinding missBinding =
        streamBinding(arena, arena.missSlotTable());
    missBinding.skipShared = true;
    graph.wait(hitsReady, value);
    if (serialized) graph.wait(stageReady, value);
    MoE::addGgufPasses(graph, moeBuffers(buffers), weights, plan,
                       &hitBinding);
    if (!serialized) graph.wait(stageReady, value);
    MoE::addGgufPasses(graph, moeBuffers(buffers), weights, plan,
                       &missBinding);
    MoE::addCombine(graph, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommandAsync(graph.command()).wait();
    if (!errorOut->empty()) fail(*errorOut);
    require(!unionOut->empty(), "the asynchronous split staged no experts");
    validateSplitTables(arena, *unionOut);
    return *unionOut;
}

// Append one production-shaped asynchronous split block to an already-open
// command graph. The callback stages synchronously on the backend's serial
// event queue; serialized waits make that ordering equivalent to the
// production worker for correctness while keeping the fixture compact.
void appendStreamedSplitAsync(
    CommandGraph &graph, const MoeWeights &weights, const MoePlan &plan,
    ExpertArena &arena, PackedExpertStore &store, const StepBuffers &buffers,
    const SharedEvent &routeReady, const SharedEvent &hitsReady,
    const SharedEvent &stageReady, uint64_t value, uint64_t load,
    bool serialized, std::shared_ptr<std::vector<uint32_t>> unionOut,
    std::shared_ptr<std::string> errorOut) {
    MoE::addRouting(graph, moeBuffers(buffers), weights, plan);
    graph.signal(routeReady, value);
    const MetalBuffer selected = buffers.scratch.selectedExperts;
    routeReady.notify(value, [&, selected, unionOut, errorOut, value, load]() mutable {
        try {
            const std::vector<uint32_t> unionExperts =
                routedUnion(selected, plan);
            *unionOut = unionExperts;
            arena.stageSplit(store, std::span<const uint32_t>(unionExperts),
                             load, PackedExpertUse::Decode,
                             [&] { hitsReady.signal(value); }, nullptr, true);
            stageReady.signal(value);
        } catch (const std::exception &error) {
            *errorOut = error.what();
            hitsReady.signal(value);
            stageReady.signal(value);
        } catch (...) {
            *errorOut = "unknown asynchronous split staging failure";
            hitsReady.signal(value);
            stageReady.signal(value);
        }
    });
    MoE::addGgufGather(graph, moeBuffers(buffers), weights, plan);
    const MoeStreamBinding hitBinding =
        streamBinding(arena, arena.hitSlotTable());
    MoeStreamBinding missBinding =
        streamBinding(arena, arena.missSlotTable());
    missBinding.skipShared = true;
    graph.wait(hitsReady, value);
    if (serialized) graph.wait(stageReady, value);
    MoE::addGgufPasses(graph, moeBuffers(buffers), weights, plan,
                       &hitBinding);
    if (!serialized) graph.wait(stageReady, value);
    MoE::addGgufPasses(graph, moeBuffers(buffers), weights, plan,
                       &missBinding);
    MoE::addCombine(graph, moeBuffers(buffers), weights, plan);
}

// Two adjacent MoE blocks in one event-ordered command, sharing the MoE
// scratch exactly as the verify step's layers do. Their output rows differ
// so each block can be compared with its independent resident execution.
void checkAdjacentSplitChain(MetalBackend &backend, const MoeWeights &weights,
                             PackedExpertStore &store) {
    const MoeShape shape{kHidden, kExperts, kTopK, kIntermediate,
                         WeightLayout::Block32, GGUF_FMT_Q80, true};
    const MoePlan plan =
        MoE::decodePlan(shape, 1, 8,
                        MoeConfig{.expertTile = MoeExpertTile::M8,
                                  .ggufTile = MoeGgufTile::Staged});
    const uint64_t rowBytes =
        uint64_t{plan.rows()} * shape.hiddenSize * sizeof(uint16_t);
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
            planes[z][p] =
                table.regions[z * kPackedExpertPlanes + p].sliceBytes;
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = uint64_t{1} << 40;
    arenaOptions.largestBuffer =
        backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = kExperts;
    arenaOptions.slots = 16;
    ExpertArena arena0(backend, planes, table, arenaOptions);
    ExpertArena arena1(backend, planes, table, arenaOptions);

    MetalBuffer residentOut = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "chain-resident-out");
    const StepBuffers resident = makeBuffers(backend, plan, residentOut, 1);
    runResident(backend, weights, plan, resident);
    MetalBuffer out0 = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "chain-out-0");
    MetalBuffer out1 = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "chain-out-1");
    StepBuffers first = makeBuffers(backend, plan, out0, 1);
    StepBuffers second = makeBuffers(backend, plan, out1, 1);
    second.input = first.input;
    second.residual = first.residual;
    second.scratch = first.scratch;
    second.verifyRows = first.verifyRows;

    const auto runChain = [&](const char *label) {
        CommandGraph graph;
        SharedEvent route0 = backend.newSharedEvent();
        SharedEvent hits0 = backend.newSharedEvent();
        SharedEvent stage0 = backend.newSharedEvent();
        SharedEvent route1 = backend.newSharedEvent();
        SharedEvent hits1 = backend.newSharedEvent();
        SharedEvent stage1 = backend.newSharedEvent();
        auto union0 = std::make_shared<std::vector<uint32_t>>();
        auto union1 = std::make_shared<std::vector<uint32_t>>();
        auto error = std::make_shared<std::string>();
        appendStreamedSplitAsync(graph, weights, plan, arena0, store, first,
                                 route0, hits0, stage0, 1, 1, true,
                                 union0, error);
        appendStreamedSplitAsync(graph, weights, plan, arena1, store, second,
                                 route1, hits1, stage1, 1, 2, true,
                                 union1, error);
        (void)backend.submitCommandAsync(graph.command()).wait();
        require(error->empty(), *error);
        require(*union0 == *union1,
                "adjacent identical blocks selected different expert unions");
        require(std::memcmp(residentOut.contents(), out0.contents(),
                            rowBytes) == 0,
                std::string("adjacent split chain first block differs (") +
                    label + ")");
        require(std::memcmp(residentOut.contents(), out1.contents(),
                            rowBytes) == 0,
                std::string("adjacent split chain second block differs (") +
                    label + ")");
        return *union0;
    };
    const std::vector<uint32_t> unionExperts = runChain("cold");
    const size_t fillerCount = 16 - unionExperts.size() / 2;
    std::vector<uint32_t> fillers;
    for (uint32_t expert = 0; expert < kExperts &&
                               fillers.size() < fillerCount;
         ++expert) {
        if (std::find(unionExperts.begin(), unionExperts.end(), expert) ==
            unionExperts.end())
            fillers.push_back(expert);
    }
    require(fillers.size() == fillerCount,
            "the adjacent split chain ran out of filler experts");
    uint64_t fillerLoad = 100;
    arena0.stage(store, std::span<const uint32_t>(fillers), ++fillerLoad,
                 PackedExpertUse::Decode, nullptr, true);
    arena1.stage(store, std::span<const uint32_t>(fillers), ++fillerLoad,
                 PackedExpertUse::Decode, nullptr, true);
    const std::vector<uint32_t> repeated = runChain("mixed");
    require(repeated == unionExperts,
            "the adjacent split chain union changed between identical runs");
}

// Persistent per-layer events, as production reuses them with monotonically
// increasing values across decode steps.
struct MultiEventSet final {
    static constexpr uint32_t kMaxAsyncBatches = 4;
    SharedEvent routeReady;
    std::array<SharedEvent, kMaxAsyncBatches> hitsReady;
    std::array<SharedEvent, kMaxAsyncBatches> stageReady;
    std::array<SharedEvent, kMaxAsyncBatches - 1> passDone;
    uint64_t serial = 0;
};

// Production's multi-batch asynchronous decode shape. Even an anchor-only
// row plans eight verify rows, so the statically sized worst-case union can
// span several arena batches although the live union usually fits batch
// zero. Later empty batches must clear the split tables only after the
// passDone chain proves batch zero's passes finished.
std::vector<uint32_t> runStreamedSplitAsyncMulti(
    MetalBackend &backend, const MoeWeights &weights, const MoePlan &plan,
    ExpertArena &arena, PackedExpertStore &store, const StepBuffers &buffers,
    FunctionWorker &worker, MultiEventSet &events, uint64_t &load,
    bool serialized) {
    constexpr uint32_t kMaxAsyncBatches = MultiEventSet::kMaxAsyncBatches;
    const uint32_t arenaSlots = arena.layout().slots;
    const uint32_t asyncSlots = arenaSlots > 8 ? arenaSlots - 8 : arenaSlots;
    require(asyncSlots != 0, "multi-batch asynchronous fixture has no slots");
    const uint32_t asyncBatches = static_cast<uint32_t>(
        (uint64_t{plan.rows()} * plan.shape().routesPerToken() + asyncSlots -
         1) /
        asyncSlots);
    require(asyncBatches > 1 && asyncBatches <= kMaxAsyncBatches,
            "multi-batch asynchronous fixture did not plan multiple batches");

    CommandGraph graph;
    if (!events.routeReady) events.routeReady = backend.newSharedEvent();
    for (SharedEvent &event : events.hitsReady)
        if (!event) event = backend.newSharedEvent();
    for (SharedEvent &event : events.stageReady)
        if (!event) event = backend.newSharedEvent();
    for (SharedEvent &event : events.passDone)
        if (!event) event = backend.newSharedEvent();
    const SharedEvent routeReady = events.routeReady;
    auto &hitsReady = events.hitsReady;
    auto &stageReady = events.stageReady;
    auto &passDone = events.passDone;
    const uint64_t value = ++events.serial;
    auto unionOut = std::make_shared<std::vector<uint32_t>>();
    auto errorOut = std::make_shared<std::string>();
    auto errorMutex = std::make_shared<std::mutex>();

    MoE::addRouting(graph, moeBuffers(buffers), weights, plan);
    graph.signal(routeReady, value);
    const MetalBuffer selected = buffers.scratch.selectedExperts;
    auto enqueueBatch = std::make_shared<std::function<void(uint32_t)>>();
    *enqueueBatch = [&, enqueueBatch, unionOut, errorOut, errorMutex,
                     asyncSlots](uint32_t batch) mutable {
        std::vector<uint32_t> ids;
        const size_t begin = size_t{batch} * asyncSlots;
        if (begin < unionOut->size()) {
            const size_t end =
                std::min(begin + size_t{asyncSlots}, unionOut->size());
            ids.assign(unionOut->begin() + ptrdiff_t(begin),
                       unionOut->begin() + ptrdiff_t(end));
        }
        const uint64_t batchLoad = load + batch;
        const SharedEvent hits = hitsReady[batch];
        const SharedEvent ready = stageReady[batch];
        worker.enqueue([&, ids = std::move(ids), batch, batchLoad, hits, ready,
                        errorOut, errorMutex]() mutable {
            try {
                arena.stageSplit(store, std::span<const uint32_t>(ids),
                                 batchLoad, PackedExpertUse::Decode,
                                 [&] { hits.signal(value); }, nullptr, true,
                                 batch);
                ready.signal(value);
            } catch (const std::exception &error) {
                {
                    const std::lock_guard lock(*errorMutex);
                    *errorOut = error.what();
                }
                hits.signal(value);
                ready.signal(value);
            } catch (...) {
                {
                    const std::lock_guard lock(*errorMutex);
                    *errorOut = "unknown multi-batch split staging failure";
                }
                hits.signal(value);
                ready.signal(value);
            }
        });
    };
    routeReady.notify(value, [&, enqueueBatch, unionOut, errorOut, errorMutex,
                              asyncBatches]() mutable {
        try {
            *unionOut = routedUnion(selected, plan);
            (*enqueueBatch)(0);
            for (uint32_t batch = 1; batch < asyncBatches; ++batch) {
                passDone[batch - 1].notify(
                    value, [enqueueBatch, batch]() mutable {
                        (*enqueueBatch)(batch);
                    });
            }
        } catch (const std::exception &error) {
            {
                const std::lock_guard lock(*errorMutex);
                *errorOut = error.what();
            }
            for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
                hitsReady[batch].signal(value);
                stageReady[batch].signal(value);
            }
        }
    });

    MoE::addGgufGather(graph, moeBuffers(buffers), weights, plan);
    for (uint32_t batch = 0; batch < asyncBatches; ++batch) {
        graph.wait(hitsReady[batch], value);
        if (serialized) graph.wait(stageReady[batch], value);
        MoeStreamBinding hitBinding =
            streamBinding(arena, arena.hitSlotTable(batch));
        hitBinding.skipShared = batch != 0;
        MoE::addGgufPasses(graph, moeBuffers(buffers), weights, plan,
                           &hitBinding);
        if (!serialized) graph.wait(stageReady[batch], value);
        MoeStreamBinding missBinding =
            streamBinding(arena, arena.missSlotTable(batch));
        missBinding.skipShared = true;
        MoE::addGgufPasses(graph, moeBuffers(buffers), weights, plan,
                           &missBinding);
        if (batch + 1 < asyncBatches)
            graph.signal(passDone[batch], value);
    }
    MoE::addCombine(graph, moeBuffers(buffers), weights, plan);
    (void)backend.submitCommandAsync(graph.command()).wait();
    {
        const std::lock_guard lock(*errorMutex);
        require(errorOut->empty(), *errorOut);
    }
    require(!unionOut->empty(), "multi-batch split produced no routed union");
    return *unionOut;
}

void checkMultiBatchSplit(MetalBackend &backend, const MoeWeights &weights,
                          PackedExpertStore &store) {
    const MoeShape shape{kHidden, kExperts, kTopK, kIntermediate,
                         WeightLayout::Block32, GGUF_FMT_Q80, true};
    const MoePlan plan =
        MoE::decodePlan(shape, 1, 8,
                        MoeConfig{.expertTile = MoeExpertTile::M8,
                                  .ggufTile = MoeGgufTile::Staged});
    const uint64_t rowBytes =
        uint64_t{plan.rows()} * shape.hiddenSize * sizeof(uint16_t);
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
            planes[z][p] =
                table.regions[z * kPackedExpertPlanes + p].sliceBytes;
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = uint64_t{1} << 40;
    arenaOptions.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = kExperts;
    arenaOptions.slots = 32;
    ExpertArena arena(backend, planes, table, arenaOptions);
    require(arena.layout().slots == 32,
            "multi-batch split fixture did not allocate 32 slots");

    MetalBuffer residentOut = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "multi-resident-out");
    const StepBuffers resident = makeBuffers(backend, plan, residentOut, 1);
    runResident(backend, weights, plan, resident);
    MetalBuffer streamedOut = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "multi-streamed-out");
    const StepBuffers streamed = makeBuffers(backend, plan, streamedOut, 1);
    FunctionWorker worker;
    MultiEventSet events;
    uint64_t load = 1;
    const auto runCompared = [&](const std::string &label) {
        const std::vector<uint32_t> unionExperts =
            runStreamedSplitAsyncMulti(backend, weights, plan, arena, store,
                                       streamed, worker, events, load, true);
        load += 4;
        require(std::memcmp(residentOut.contents(), streamedOut.contents(),
                            rowBytes) == 0,
                std::string("multi-batch split output differs (") + label +
                    ")");
        return unionExperts;
    };
    const std::vector<uint32_t> unionExperts = runCompared("cold");
    const size_t fillerCount = 32 - unionExperts.size() / 2;
    std::vector<uint32_t> fillers;
    for (uint32_t expert = 0;
         expert < kExperts && fillers.size() < fillerCount; ++expert) {
        if (std::find(unionExperts.begin(), unionExperts.end(), expert) ==
            unionExperts.end())
            fillers.push_back(expert);
    }
    require(fillers.size() == fillerCount,
            "multi-batch split fixture ran out of filler experts");
    uint64_t fillerLoad = 100;
    for (uint32_t round = 0; round < 4; ++round) {
        arena.stage(store, std::span<const uint32_t>(fillers), ++fillerLoad,
                    PackedExpertUse::Decode, nullptr, true);
        uint32_t retained = 0;
        for (const uint32_t expert : unionExperts)
            retained += arena.slotOf(expert) != UINT32_MAX;
        require(retained > 0 && retained < unionExperts.size(),
                "multi-batch split fixture did not create a hit/miss mixture");
        const std::vector<uint32_t> repeated =
            runCompared("mixed round " + std::to_string(round));
        require(repeated == unionExperts,
                "multi-batch split union changed between identical runs");
    }
}

// One plan shape's streamed-vs-resident comparison at one arena geometry.
void checkPlan(MetalBackend &backend, const MoeWeights &weights,
               PackedExpertStore &store, uint32_t rows, bool decode,
               uint32_t arenaSlots, uint32_t verifyRows = 8,
               uint32_t liveRows = 0) {
    const MoeShape shape{kHidden, kExperts, kTopK, kIntermediate,
                         WeightLayout::Block32, GGUF_FMT_Q80, true};
    require(shape.valid(), "the synthetic MoE shape is refused");
    const MoePlan plan =
        decode ? MoE::decodePlan(shape, 1, verifyRows,
                                 MoeConfig{.expertTile = MoeExpertTile::M8,
                                           .ggufTile = MoeGgufTile::Staged})
               : MoE::prefillPlan(
                     shape, rows,
                     MoeConfig{.expertTile = moeGgufPrefillTile(
                                   shape, rows, MoeGgufTile::Staged),
                               .ggufTile = MoeGgufTile::Staged});
    const uint64_t rowBytes =
        uint64_t{plan.rows()} * shape.hiddenSize * sizeof(uint16_t);
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
            planes[z][p] =
                table.regions[z * kPackedExpertPlanes + p].sliceBytes;
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = uint64_t{1} << 40;
    arenaOptions.largestBuffer =
        backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = kExperts;
    arenaOptions.slots = arenaSlots;
    ExpertArena arena(backend, planes, table, arenaOptions);
    require(arena.layout().slots == arenaSlots,
            "the arena did not take its slot count");

    MetalBuffer residentOut = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "stream-resident-out");
    MetalBuffer streamedOut = backend.allocateBuffer(
        rowBytes, BufferStorage::Shared, "stream-streamed-out");
    const StepBuffers resident =
        makeBuffers(backend, plan, residentOut, liveRows);
    const StepBuffers streamed =
        makeBuffers(backend, plan, streamedOut, liveRows);
    runResident(backend, weights, plan, resident);
    if (arenaSlots == kExperts) {
        // Cold then warm serialized split passes. The first run places every
        // routed expert in missSlotTable; the second should find the same
        // union in hitSlotTable. Both must be byte-identical to the resident
        // execution, and the table partition validator must hold in each.
        uint64_t splitLoad = 0;
        for (uint32_t round = 0; round < 2; ++round) {
            MetalBuffer splitOut = backend.allocateBuffer(
                rowBytes, BufferStorage::Shared, "stream-split-out");
            const StepBuffers split =
                makeBuffers(backend, plan, splitOut, liveRows);
            runStreamedSplit(backend, weights, plan, arena, store, split,
                             splitLoad);
            require(std::memcmp(residentOut.contents(), splitOut.contents(),
                                rowBytes) == 0,
                    (decode ? "split streamed decode output differs from resident"
                            : "split streamed prefill output differs from resident") +
                        std::string(round ? " (warm)" : " (cold)"));
        }
    } else if (decode && arenaSlots > kTopK) {
        // The production decode case: the union fits in the arena, but the
        // arena does not fit every expert. Warm the union once, stage enough
        // unrouted experts to evict half of it, then rerun the same union as
        // a mixed hit/miss split. This is the residency state the first
        // anchored decode token sees after prefill.
        uint64_t splitLoad = 0;
        const auto runCompared = [&](const char *label) {
            MetalBuffer splitOut = backend.allocateBuffer(
                rowBytes, BufferStorage::Shared, "stream-split-out");
            const StepBuffers split =
                makeBuffers(backend, plan, splitOut, liveRows);
            const std::vector<uint32_t> unionExperts =
                runStreamedSplitAsync(backend, weights, plan, arena, store,
                                      split, splitLoad, true);
            require(std::memcmp(residentOut.contents(), splitOut.contents(),
                                rowBytes) == 0,
                    std::string("split streamed decode output differs from resident (") +
                        label + ")");
            return unionExperts;
        };
        const std::vector<uint32_t> unionExperts = runCompared("warmup");
        require(unionExperts.size() > 1,
                "the mixed split fixture routed fewer than two experts");
        require(unionExperts.size() <= arenaSlots,
                "the mixed split union exceeds its arena");
        const size_t fillerCount =
            arenaSlots - unionExperts.size() / 2;
        std::vector<uint32_t> fillers;
        fillers.reserve(fillerCount);
        for (uint32_t expert = 0; expert < kExperts &&
                                   fillers.size() < fillerCount;
             ++expert) {
            if (std::find(unionExperts.begin(), unionExperts.end(), expert) ==
                unionExperts.end())
                fillers.push_back(expert);
        }
        require(fillers.size() == fillerCount,
                "the mixed split fixture ran out of filler experts");
        arena.stage(store, std::span<const uint32_t>(fillers), ++splitLoad,
                    PackedExpertUse::Decode, nullptr, true);
        uint32_t retained = 0;
        for (const uint32_t expert : unionExperts)
            retained += arena.slotOf(expert) != UINT32_MAX;
        require(retained > 0 && retained < unionExperts.size(),
                "the mixed split fixture did not create a hit/miss mixture");
        const std::vector<uint32_t> repeated = runCompared("mixed");
        require(repeated == unionExperts,
                "the mixed split union changed between identical runs");
        const auto [hits, misses] = validateSplitTables(arena, repeated);
        require(hits > 0 && misses > 0,
                "the mixed split did not execute both hit and miss tables");
    }
    runStreamed(backend, weights, plan, arena, store, streamed);
    require(std::memcmp(residentOut.contents(), streamedOut.contents(),
                        rowBytes) == 0,
            decode ? "streamed decode output differs from resident"
                   : "streamed prefill output differs from resident");
}

// Shared-staging adoption over the synthetic file. The pool is deliberately
// sized to one expert so the second start also proves retired-slot reuse;
// byte comparison validates that adopting complete pieces produces exactly
// the bytes of a fresh demand read.
void checkSharedStagingPool(MetalBackend &backend, const MoeWeights &weights,
                            const std::filesystem::path &packed) {
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = table.expertBytes() * 2;
    storeOptions.readers = std::make_shared<SsdReaders>(kSsdReaders);
    auto store = std::make_shared<PackedExpertStore>(
        table, openRowReader(std::make_shared<WeightSource>(packed)),
        storeOptions);
    ExpertSlotPlanes planes{};
    std::array<uint64_t, kPackedExpertRegions> regionBytes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t p = 0; p < kPackedExpertPlanes; ++p) {
            const uint32_t region = z * kPackedExpertPlanes + p;
            planes[z][p] = table.regions[region].sliceBytes;
            regionBytes[region] = table.regions[region].sliceBytes;
        }
    uint64_t slotBytes = 0;
    for (const uint64_t bytes : regionBytes) {
        slotBytes = (slotBytes + 255) / 256 * 256;
        if (bytes) slotBytes += bytes;
    }
    slotBytes = (slotBytes + 255) / 256 * 256;
    ExpertStagingPool::Options poolOptions;
    poolOptions.bytes = slotBytes;
    poolOptions.copyWorkers = 2;
    poolOptions.readReaders = 2;
    ExpertStagingPool pool(regionBytes, poolOptions);
    require(pool.capacity() == 1,
            "staging fixture did not derive its one-slot capacity");

    const std::vector<uint32_t> predicted{0};
    const uint64_t epoch = pool.layerEpoch(0);
    require(pool.start(0, store, std::span<const uint32_t>(predicted),
                       epoch) == 1,
            "staging fixture did not start its prediction");
    bool complete = false;
    for (uint32_t attempt = 0; attempt < 2000 && !complete; ++attempt) {
        const std::shared_ptr<ExpertStagingPool::Claim> claim =
            pool.claim(0, 0);
        if (claim) {
            complete = true;
            for (uint32_t region = 0; region < kPackedExpertRegions; ++region)
                if (regionBytes[region] && !claim->complete(region))
                    complete = false;
        }
        if (!complete)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(complete, "staging fixture prediction never completed");

    pool.retireLayer(0);
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = uint64_t{1} << 40;
    arenaOptions.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = kExperts;
    arenaOptions.slots = 2;
    ExpertArena arena(backend, planes, table, arenaOptions);
    bool hitsPublished = false;
    ExpertArenaStageTiming timing{};
    arena.stageSplit(*store, std::span<const uint32_t>(predicted), 1,
                     PackedExpertUse::Decode,
                     [&] { hitsPublished = true; }, &timing, false, 0,
                     &pool, 0);
    require(hitsPublished, "staging fixture never published hits");
    require(timing.stagingAdoptedExperts == 1,
            "staging fixture did not adopt its complete expert");
    require(timing.storeReadExperts == 0,
            "staging fixture foreground-read a fully staged expert");

    const PackedExpertSlices reference =
        store->stage(std::span<const uint32_t>(predicted),
                     PackedExpertUse::Decode);
    const uint32_t slot = arena.slotOf(0);
    require(slot != UINT32_MAX, "staging fixture expert is not resident");
    const uint32_t chunk = arena.layout().chunkOf(slot);
    const uint32_t local = slot - arena.layout().first(chunk);
    for (uint32_t region = 0; region < kPackedExpertRegions; ++region) {
        const uint64_t bytes = regionBytes[region];
        if (!bytes) continue;
        const uint32_t z = region / kPackedExpertPlanes;
        const uint32_t plane = region % kPackedExpertPlanes;
        const MetalBuffer &destination = arena.region(chunk, z, plane);
        require(destination && destination.contents(),
                "staging fixture arena region is not host-visible");
        const auto *actual =
            static_cast<const uint8_t *>(destination.contents()) +
            uint64_t{local} * arena.spanBytes() + arena.planeOffset(region);
        require(std::memcmp(actual, reference[0][region],
                            static_cast<size_t>(bytes)) == 0,
                "staging fixture adopted bytes differ from a fresh read");
    }

    const std::vector<uint32_t> stale{2};
    require(pool.start(0, store, std::span<const uint32_t>(stale), epoch) == 0,
            "staging fixture accepted a stale prediction epoch");

    const std::vector<uint32_t> reuse{1};
    require(pool.start(0, store, std::span<const uint32_t>(reuse),
                       pool.layerEpoch(0)) == 1,
            "staging fixture did not reuse its retired slot");
}

// Dynamic waterfill keeps exact-demand correctness independent of host
// pressure: a frozen cache must still grow for a union that does not fit,
// opportunistic capacity may grow under ample headroom, and pressure may
// retire only the never-claimed suffix above the residents.
void checkExpertWaterfill(MetalBackend &backend, const MoeWeights &weights,
                          const std::filesystem::path &packed) {
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = table.expertBytes() * 2;
    storeOptions.readers = std::make_shared<SsdReaders>(kSsdReaders);
    PackedExpertStore store(
        table, openRowReader(std::make_shared<WeightSource>(packed)),
        std::move(storeOptions));
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t plane = 0; plane < kPackedExpertPlanes; ++plane)
            planes[z][plane] =
                table.regions[z * kPackedExpertPlanes + plane].sliceBytes;

    std::atomic<uint64_t> hostAvailable{0};
    ExpertArenaOptions options;
    options.bytes = table.expertBytes() * 8;
    options.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    options.experts = kExperts;
    options.slots = 8;
    options.waterfill = true;
    options.waterfillInitialBytes = table.expertBytes() * 2;
    options.waterfillMinimumSlots = 2;
    options.waterfillFreezeAvailableBytes = 100;
    options.waterfillFullAvailableBytes = 200;
    options.hostAvailableMemory = [&] { return hostAvailable.load(); };
    ExpertArena arena(backend, planes, table, options);
    require(arena.waterfillStats().activeSlots == 2,
            "waterfill fixture did not start at its minimum");

    const std::vector<uint32_t> first{0, 1};
    arena.stage(store, std::span<const uint32_t>(first), 1,
                PackedExpertUse::Decode);
    require(arena.waterfillStats().activeSlots == 2,
            "frozen waterfill grew without headroom");

    const std::vector<uint32_t> wider{0, 1, 2, 3};
    arena.stage(store, std::span<const uint32_t>(wider), 2,
                PackedExpertUse::Decode);
    require(arena.waterfillStats().activeSlots >= 4,
            "frozen waterfill refused mandatory exact-demand growth");

    hostAvailable.store(200);
    const std::vector<uint32_t> opportunistic{4, 5};
    arena.stage(store, std::span<const uint32_t>(opportunistic), 3,
                PackedExpertUse::Decode);
    require(arena.waterfillStats().activeSlots == 8,
            "ample-headroom waterfill did not reach capacity");

    hostAvailable.store(0);
    arena.stage(store, std::span<const uint32_t>(opportunistic), 4,
                PackedExpertUse::Decode);
    const richengine::model::ExpertArenaWaterfillStats shrunk = arena.waterfillStats();
    require(shrunk.activeSlots == 6,
            "pressure waterfill did not retire only its free suffix");
    require(arena.slotOf(0) != UINT32_MAX && arena.slotOf(1) != UINT32_MAX &&
            arena.slotOf(4) != UINT32_MAX && arena.slotOf(5) != UINT32_MAX,
            "pressure waterfill dropped a resident below its occupied suffix");

    require(arena.layout().chunks == 2,
            "waterfill release fixture does not have an elastic chunk");
    const uint64_t allocatedBeforeRelease = arena.allocatedBytes();
    const uint64_t released = arena.releaseAboveFloor();
    require(released > 0, "waterfill release returned no chunk bytes");
    require(arena.allocatedBytes() + released == allocatedBeforeRelease,
            "waterfill release accounting did not subtract its chunk");
    const richengine::model::ExpertArenaWaterfillStats releasedStats =
        arena.waterfillStats();
    require(releasedStats.releasedChunks == 1 &&
            releasedStats.releasedBytes == released,
            "waterfill release telemetry did not count its chunk");
    require(releasedStats.activeSlots == arena.layout().floorSlots,
            "waterfill release did not compact exact demand to its floor");
    require(releasedStats.compactionMovedExperts > 0,
            "waterfill release test did not exercise resident compaction");
    require(arena.region(1, 0, 0).allocatedBytes() == 0,
            "waterfill release left the elastic chunk materialized");

    // Exact demand lazily restores the released backing. This is the same
    // restore path growth takes after pressure has passed.
    hostAvailable.store(200);
    arena.stage(store, std::span<const uint32_t>(wider), 5,
                PackedExpertUse::Decode);
    require(arena.region(1, 0, 0).allocatedBytes() != 0,
            "exact demand did not restore a released waterfill chunk");
    require(arena.slotOf(0) != UINT32_MAX && arena.slotOf(1) != UINT32_MAX &&
            arena.slotOf(2) != UINT32_MAX && arena.slotOf(3) != UINT32_MAX,
            "restored waterfill chunk did not stage its exact residents");
}

// Piece-granular exact takeover. A delayed reader keeps the first speculative
// pieces measurably in flight while their tail remains untaken; exact demand
// must join only those taken pieces, adopt their bytes, and foreground-read
// the untaken tail. The final arena bytes still compare exactly with a fresh
// demand read.
void checkStagingPieceTakeover(MetalBackend &backend, const MoeWeights &weights,
                               const std::filesystem::path &packed) {
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = table.expertBytes() * 2;
    storeOptions.readers = std::make_shared<SsdReaders>(kSsdReaders);
    auto delayedReader = std::make_unique<DelayedRowReader>(
        openRowReader(std::make_shared<WeightSource>(packed)),
        std::chrono::milliseconds(10));
    auto store = std::make_shared<PackedExpertStore>(
        table, std::move(delayedReader), storeOptions);
    ExpertSlotPlanes planes{};
    std::array<uint64_t, kPackedExpertRegions> regionBytes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t plane = 0; plane < kPackedExpertPlanes; ++plane) {
            const uint32_t region = z * kPackedExpertPlanes + plane;
            planes[z][plane] = table.regions[region].sliceBytes;
            regionBytes[region] = table.regions[region].sliceBytes;
        }
    uint64_t slotBytes = 0;
    for (const uint64_t bytes : regionBytes) {
        slotBytes = (slotBytes + 255) / 256 * 256;
        if (bytes) slotBytes += bytes;
    }
    slotBytes = (slotBytes + 255) / 256 * 256;
    ExpertStagingPool::Options poolOptions;
    poolOptions.bytes = slotBytes;
    poolOptions.copyWorkers = 2;
    poolOptions.readReaders = 2;
    poolOptions.pieceBytes = 1024;
    ExpertStagingPool pool(regionBytes, poolOptions);

    const std::vector<uint32_t> predicted{0};
    require(pool.start(0, store, std::span<const uint32_t>(predicted),
                       pool.layerEpoch(0)) == 1,
            "piece-takeover fixture did not start its prediction");
    uint32_t firstRegion = 0;
    while (firstRegion < kPackedExpertRegions && !regionBytes[firstRegion])
        ++firstRegion;
    require(firstRegion < kPackedExpertRegions,
            "piece-takeover fixture has no nonempty region");
    std::shared_ptr<ExpertStagingPool::Claim> prediction;
    bool reading = false;
    for (uint32_t attempt = 0; attempt < 2000 && !reading; ++attempt) {
        prediction = pool.claim(0, 0);
        if (prediction) {
            using PieceState = ExpertStagingPool::Claim::PieceState;
            const PieceState state = prediction->pieceState(firstRegion, 0);
            reading = state == PieceState::Reading;
        }
        if (!reading) std::this_thread::yield();
    }
    require(reading, "piece-takeover fixture never began its first piece");
    require(prediction->pieceCount(firstRegion) > 8,
            "piece-takeover fixture has too few pieces");

    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = uint64_t{1} << 40;
    arenaOptions.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = kExperts;
    arenaOptions.slots = 2;
    ExpertArena arena(backend, planes, table, arenaOptions);
    bool hitsPublished = false;
    ExpertArenaStageTiming timing{};
    arena.stageSplit(*store, std::span<const uint32_t>(predicted), 1,
                     PackedExpertUse::Decode,
                     [&] { hitsPublished = true; }, &timing, false, 0,
                     &pool, 0);
    require(hitsPublished, "piece-takeover fixture never published hits");
    require(timing.stagingPresentExperts == 1,
            "piece-takeover fixture did not see its staged expert");
    require(timing.stagingJoinedPieces > 0,
            "piece-takeover fixture joined no in-flight piece");
    require(timing.stagingAdoptedPieces >= timing.stagingJoinedPieces,
            "piece-takeover fixture did not adopt its joined piece");
    require(timing.stagingAdoptedExperts == 0,
            "piece-takeover fixture treated a partial expert as complete");
    require(timing.storeReadExperts == 1,
            "piece-takeover fixture did not foreground-read its tail");
    using PieceState = ExpertStagingPool::Claim::PieceState;
    require(prediction->pieceState(firstRegion, 0) == PieceState::Complete,
            "piece-takeover fixture's joined piece did not complete");
    const uint32_t lastPiece = prediction->pieceCount(firstRegion) - 1;
    require(prediction->pieceState(firstRegion, lastPiece) == PieceState::Untaken,
            "piece-takeover fixture ran an untaken tail piece");

    const PackedExpertSlices reference =
        store->stage(std::span<const uint32_t>(predicted),
                     PackedExpertUse::Decode);
    const uint32_t slot = arena.slotOf(0);
    require(slot != UINT32_MAX, "piece-takeover fixture expert is not resident");
    const uint32_t chunk = arena.layout().chunkOf(slot);
    const uint32_t local = slot - arena.layout().first(chunk);
    for (uint32_t region = 0; region < kPackedExpertRegions; ++region) {
        const uint64_t bytes = regionBytes[region];
        if (!bytes) continue;
        const uint32_t z = region / kPackedExpertPlanes;
        const uint32_t plane = region % kPackedExpertPlanes;
        const MetalBuffer &destination = arena.region(chunk, z, plane);
        require(destination && destination.contents(),
                "piece-takeover fixture arena region is not host-visible");
        const auto *actual =
            static_cast<const uint8_t *>(destination.contents()) +
            uint64_t{local} * arena.spanBytes() + arena.planeOffset(region);
        require(std::memcmp(actual, reference[0][region],
                            static_cast<size_t>(bytes)) == 0,
                "piece-takeover fixture bytes differ from a fresh read");
    }
}

// Step-targeted horizon entries must survive retirement of earlier decode
// steps, accept renewal to a later target, and reject starts whose target
// step exact routing has already reached. The read itself is small; pruning
// waits only for already-taken writes to end.
void checkStagingTargetSteps(const MoeWeights &weights,
                             const std::filesystem::path &packed) {
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = table.expertBytes() * 2;
    storeOptions.readers = std::make_shared<SsdReaders>(kSsdReaders);
    auto store = std::make_shared<PackedExpertStore>(
        table, openRowReader(std::make_shared<WeightSource>(packed)),
        storeOptions);
    std::array<uint64_t, kPackedExpertRegions> regionBytes{};
    for (uint32_t region = 0; region < kPackedExpertRegions; ++region)
        regionBytes[region] = table.regions[region].sliceBytes;
    uint64_t slotBytes = 0;
    for (const uint64_t bytes : regionBytes) {
        slotBytes = (slotBytes + 255) / 256 * 256;
        if (bytes) slotBytes += bytes;
    }
    slotBytes = (slotBytes + 255) / 256 * 256;
    ExpertStagingPool::Options poolOptions;
    poolOptions.bytes = slotBytes;
    poolOptions.copyWorkers = 1;
    poolOptions.readReaders = 2;
    ExpertStagingPool pool(regionBytes, poolOptions);

    const std::vector<uint32_t> future{0};
    require(pool.start(0, store, std::span<const uint32_t>(future),
                       pool.layerEpoch(0), 2) == 1,
            "target-step fixture did not start its future prediction");
    bool complete = false;
    for (uint32_t attempt = 0; attempt < 2000 && !complete; ++attempt) {
        const std::shared_ptr<ExpertStagingPool::Claim> claim = pool.claim(0, 0);
        if (claim) {
            complete = true;
            for (uint32_t region = 0; region < kPackedExpertRegions; ++region)
                if (regionBytes[region] && !claim->complete(region))
                    complete = false;
        }
        if (!complete) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(complete, "target-step fixture prediction never completed");
    pool.retireLayer(0, 1);
    pool.pruneRetired();
    require(pool.claim(0, 0) != nullptr,
            "target-step fixture retired a future prediction early");

    const uint32_t retargeted =
        pool.retarget(0, std::span<const uint32_t>(future), 3);
    require(retargeted == 1, "target-step fixture did not renew its entry");
    pool.retireLayer(0, 2);
    pool.pruneRetired();
    require(pool.claim(0, 0) != nullptr,
            "target-step fixture retired a renewed prediction early");

    pool.retireLayer(0, 3);
    bool pruned = false;
    for (uint32_t attempt = 0; attempt < 2000 && !pruned; ++attempt) {
        pool.pruneRetired();
        pruned = pool.claim(0, 0) == nullptr;
        if (!pruned) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(pruned, "target-step fixture never pruned its expired entry");

    const std::vector<uint32_t> stale{1};
    require(pool.start(0, store, std::span<const uint32_t>(stale),
                       pool.layerEpoch(0), 3) == 0,
            "target-step fixture accepted an already-expired target");
    require(pool.start(0, store, std::span<const uint32_t>(stale),
                       pool.layerEpoch(0), 4) == 1,
            "target-step fixture rejected its next future target");
}

// The static reserve must be physical, not merely a victim-margin policy:
// exact demand fills only low slots, a completed predicted expert stays in
// its high slot, and an exact hit does not eagerly migrate or duplicate it.
void checkStaticSpeculativeReserve(MetalBackend &backend,
                                   const MoeWeights &weights,
                                   const std::filesystem::path &packed) {
    const auto table = packedExpertTable(
        "test-experts", weights.blocks().gate.routed,
        weights.blocks().up.routed, weights.blocks().down.routed, kExperts);
    PackedExpertStoreOptions storeOptions;
    storeOptions.cacheBytes = table.expertBytes() * 2;
    storeOptions.readers = std::make_shared<SsdReaders>(kSsdReaders);
    storeOptions.prefetchSlices = 4 * kPackedExpertRegions;
    auto store = std::make_shared<PackedExpertStore>(
        table, openRowReader(std::make_shared<WeightSource>(packed)),
        storeOptions);
    ExpertSlotPlanes planes{};
    for (uint32_t z = 0; z < kPackedExpertProjections; ++z)
        for (uint32_t p = 0; p < kPackedExpertPlanes; ++p)
            planes[z][p] =
                table.regions[z * kPackedExpertPlanes + p].sliceBytes;
    ExpertArenaOptions arenaOptions;
    arenaOptions.bytes = uint64_t{1} << 40;
    arenaOptions.largestBuffer = backend.capabilities().maxBufferLengthBytes;
    arenaOptions.experts = kExperts;
    arenaOptions.slots = 4;
    arenaOptions.speculativeSlots = 1;
    ExpertArena arena(backend, planes, table, arenaOptions);
    require(arena.layout().slots == 4, "reserve fixture lost its slot count");
    require(arena.demandSlots() == 3 && arena.speculativeSlots() == 1,
            "reserve fixture did not partition its slots");

    const std::vector<uint32_t> predicted{0};
    const uint64_t token = arena.prepareReadahead();
    ExpertArenaReadaheadPlacement placement{};
    require(arena.startReadahead(store, std::span<const uint32_t>(predicted),
                                 token, &placement),
            "reserve fixture did not start device readahead");
    bool published = false;
    for (uint32_t attempt = 0; attempt < 2000 && !published; ++attempt) {
        (void)arena.prepareReadahead();
        published = arena.slotOf(0) != UINT32_MAX;
        if (!published)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    require(published, "reserve fixture readahead never published");
    const uint32_t reserveSlot = arena.slotOf(0);
    require(reserveSlot >= arena.demandSlots(),
            "reserve fixture published prediction outside the reserve");

    uint64_t load = 0;
    for (uint32_t expert = 1; expert <= 4; ++expert) {
        const std::vector<uint32_t> exact{expert};
        arena.stage(*store, std::span<const uint32_t>(exact), ++load,
                    PackedExpertUse::Decode, nullptr, true);
    }
    require(arena.slotOf(0) == reserveSlot,
            "exact demand displaced the reserve resident");
    uint32_t lowResidents = 0;
    for (uint32_t expert = 1; expert <= 4; ++expert) {
        const uint32_t slot = arena.slotOf(expert);
        if (slot != UINT32_MAX) {
            require(slot < arena.demandSlots(),
                    "exact demand claimed the static reserve");
            ++lowResidents;
        }
    }
    require(lowResidents == arena.demandSlots(),
            "exact demand did not fill only the low slots");

    const std::vector<uint32_t> exactHit{0};
    arena.stage(*store, std::span<const uint32_t>(exactHit), ++load,
                PackedExpertUse::Decode, nullptr, true);
    require(arena.slotOf(0) == reserveSlot,
            "exact consumption eagerly migrated the reserve hit");
}


// The mixed-width QSA indexer pair against the two ordinary dispatches. The
// 512-wide projection takes two 8-column MMA tiles per threadgroup and the
// 128-wide projection one; bitwise equality is required because the pair is
// a dispatch-count optimization, not a numerics change.
void checkGgufFloatPair(MetalBackend &backend) {
    constexpr uint32_t rows = 8, inputSize = 2560;
    constexpr uint32_t querySize = 512, keySize = 128;
    auto bf16 = [](float value) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value));
        std::memcpy(&bits, &value, sizeof(bits));
        return static_cast<uint16_t>(bits >> 16);
    };
    MetalBuffer input = backend.allocateBuffer(uint64_t{rows} * inputSize * 2,
                                               BufferStorage::Shared, "pair-input");
    MetalBuffer queryWeights = backend.allocateBuffer(uint64_t{querySize} * inputSize * 2,
                                                      BufferStorage::Shared, "pair-query-weights");
    MetalBuffer keyWeights = backend.allocateBuffer(uint64_t{keySize} * inputSize * 2,
                                                    BufferStorage::Shared, "pair-key-weights");
    auto *inputValues = static_cast<uint16_t *>(input.contents());
    auto *queryValues = static_cast<uint16_t *>(queryWeights.contents());
    auto *keyValues = static_cast<uint16_t *>(keyWeights.contents());
    require(inputValues && queryValues && keyValues, "pair test inputs are not CPU-visible");
    for (uint32_t r = 0; r < rows; ++r)
        for (uint32_t k = 0; k < inputSize; ++k)
            inputValues[uint64_t{r} * inputSize + k] = bf16(float(int((r * 17 + k * 5) % 19) - 9) * 0.125f);
    for (uint32_t n = 0; n < querySize; ++n)
        for (uint32_t k = 0; k < inputSize; ++k)
            queryValues[uint64_t{n} * inputSize + k] = bf16(float(int((n * 11 + k * 3) % 13) - 6) * 0.03125f);
    for (uint32_t n = 0; n < keySize; ++n)
        for (uint32_t k = 0; k < inputSize; ++k)
            keyValues[uint64_t{n} * inputSize + k] = bf16(float(int((n * 7 + k * 9) % 15) - 7) * 0.0625f);

    const uint64_t queryBytes = uint64_t{rows} * querySize * sizeof(float);
    const uint64_t keyBytes = uint64_t{rows} * keySize * sizeof(float);
    MetalBuffer querySeparate = backend.allocateBuffer(queryBytes, BufferStorage::Shared, "pair-query-separate");
    MetalBuffer keySeparate = backend.allocateBuffer(keyBytes, BufferStorage::Shared, "pair-key-separate");
    MetalBuffer queryPaired = backend.allocateBuffer(queryBytes, BufferStorage::Shared, "pair-query-paired");
    MetalBuffer keyPaired = backend.allocateBuffer(keyBytes, BufferStorage::Shared, "pair-key-paired");
    std::memset(querySeparate.contents(), 0xA5, queryBytes);
    std::memset(keySeparate.contents(), 0xA5, keyBytes);
    std::memset(queryPaired.contents(), 0x5A, queryBytes);
    std::memset(keyPaired.contents(), 0x5A, keyBytes);

    const QuantizedSegment querySegment{queryWeights, {}, {}, querySize, inputSize, 0,
                                        QuantizedSegment::kBfloat16, {}};
    const QuantizedSegment keySegment{keyWeights, {}, {}, keySize, inputSize, 0,
                                      QuantizedSegment::kBfloat16, {}};
    CommandGraph separate;
    addGgufFloat(separate, input, querySegment, querySeparate, rows, querySize, 0,
                 FloatOutput::Float32, FloatTile::Simdgroup);
    addGgufFloat(separate, input, keySegment, keySeparate, rows, keySize, 0,
                 FloatOutput::Float32, FloatTile::Simdgroup);
    (void)backend.submitCommand(separate.dispatches());
    CommandGraph paired;
    require(addGgufFloatPairM8(paired, input, querySegment, queryPaired, querySize, 0,
                               keySegment, keyPaired, keySize, 0, rows, FloatOutput::Float32),
            "the indexer pair rejected its own decode shape");
    (void)backend.submitCommand(paired.dispatches());
    require(!std::memcmp(queryPaired.contents(), querySeparate.contents(), queryBytes),
            "paired query output differs from the unpaired projection");
    require(!std::memcmp(keyPaired.contents(), keySeparate.contents(), keyBytes),
            "paired key output differs from the unpaired projection");

    // The opt-in transposed-load probe is also a memory-instruction experiment
    // only. Exercise the production-reachable BF16-output path: width-16 query
    // and width-8 key outputs must remain bitwise exact.
    const uint64_t queryBf16Bytes = uint64_t{rows} * querySize * sizeof(uint16_t);
    const uint64_t keyBf16Bytes = uint64_t{rows} * keySize * sizeof(uint16_t);
    MetalBuffer queryBf16 = backend.allocateBuffer(queryBf16Bytes, BufferStorage::Shared, "pair-query-bf16");
    MetalBuffer keyBf16 = backend.allocateBuffer(keyBf16Bytes, BufferStorage::Shared, "pair-key-bf16");
    MetalBuffer querySgl = backend.allocateBuffer(queryBf16Bytes, BufferStorage::Shared, "pair-query-sgl");
    MetalBuffer keySgl = backend.allocateBuffer(keyBf16Bytes, BufferStorage::Shared, "pair-key-sgl");
    std::memset(queryBf16.contents(), 0xA5, queryBf16Bytes);
    std::memset(keyBf16.contents(), 0xA5, keyBf16Bytes);
    std::memset(querySgl.contents(), 0x3C, queryBf16Bytes);
    std::memset(keySgl.contents(), 0x3C, keyBf16Bytes);
    CommandGraph scalarBf16;
    addGgufFloat(scalarBf16, input, querySegment, queryBf16, rows, querySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    addGgufFloat(scalarBf16, input, keySegment, keyBf16, rows, keySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    (void)backend.submitCommand(scalarBf16.dispatches());
    setenv("RICHENGINE_GGUF_FLOAT_SGL", "1", 1);
    CommandGraph sgl;
    addGgufFloat(sgl, input, querySegment, querySgl, rows, querySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    addGgufFloat(sgl, input, keySegment, keySgl, rows, keySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    unsetenv("RICHENGINE_GGUF_FLOAT_SGL");
    (void)backend.submitCommand(sgl.dispatches());
    require(!std::memcmp(querySgl.contents(), queryBf16.contents(), queryBf16Bytes),
            "transposed-load query output differs from the scalar-load projection");
    require(!std::memcmp(keySgl.contents(), keyBf16.contents(), keyBf16Bytes),
            "transposed-load key output differs from the scalar-load projection");

    // Contiguous 8x8 tiled-B weights: the repack changes only memory layout.
    // Both fp32 and bf16 outputs must remain bitwise identical to the scalar
    // row-major projection at the production rows=8 tile.
    MetalBuffer queryTiledWeights = backend.allocateBuffer(uint64_t{querySize} * inputSize * 2,
                                                           BufferStorage::Shared, "pair-query-tiled-weights");
    auto *tiledValues = static_cast<uint16_t *>(queryTiledWeights.contents());
    require(tiledValues, "tiled query weights are not CPU-visible");
    constexpr uint64_t columnTiles = querySize / 8;
    for (uint64_t kt = 0; kt < inputSize / 8; ++kt) {
        for (uint64_t ct = 0; ct < columnTiles; ++ct) {
            uint16_t *tile = tiledValues + (kt * columnTiles + ct) * 64;
            for (uint64_t kr = 0; kr < 8; ++kr)
                for (uint64_t column = 0; column < 8; ++column)
                    tile[kr * 8 + column] =
                        queryValues[(ct * 8 + column) * inputSize + kt * 8 + kr];
        }
    }
    const QuantizedSegment queryTiledSegment{queryTiledWeights, {}, {}, querySize, inputSize, 0,
                                             QuantizedSegment::kBfloat16Tiled8x8, {}};
    MetalBuffer queryTiledF32 = backend.allocateBuffer(queryBytes, BufferStorage::Shared, "pair-query-tiled-f32");
    MetalBuffer queryTiledBf16 = backend.allocateBuffer(queryBf16Bytes, BufferStorage::Shared, "pair-query-tiled-bf16");
    std::memset(queryTiledF32.contents(), 0xC3, queryBytes);
    std::memset(queryTiledBf16.contents(), 0x69, queryBf16Bytes);
    CommandGraph tiledF32;
    addGgufFloat(tiledF32, input, queryTiledSegment, queryTiledF32, rows, querySize, 0,
                 FloatOutput::Float32, FloatTile::Simdgroup);
    (void)backend.submitCommand(tiledF32.dispatches());
    require(!std::memcmp(queryTiledF32.contents(), querySeparate.contents(), queryBytes),
            "tiled fp32 query output differs from the row-major projection");
    CommandGraph tiledBf16;
    addGgufFloat(tiledBf16, input, queryTiledSegment, queryTiledBf16, rows, querySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    (void)backend.submitCommand(tiledBf16.dispatches());
    require(!std::memcmp(queryTiledBf16.contents(), queryBf16.contents(), queryBf16Bytes),
            "tiled bf16 query output differs from the row-major projection");

    // Tree verify reaches sixteen rows per lane, which uses the multi-fragment
    // tiled kernel rather than the rows<=8 width-16 form. Compare it exactly as
    // well; the direct tile load must not depend on fragment count.
    constexpr uint32_t treeRows = 16;
    MetalBuffer input16 = backend.allocateBuffer(uint64_t{treeRows} * inputSize * 2,
                                                 BufferStorage::Shared, "pair-input16");
    auto *input16Values = static_cast<uint16_t *>(input16.contents());
    require(input16Values, "sixteen-row tiled input is not CPU-visible");
    for (uint32_t r = 0; r < treeRows; ++r)
        for (uint32_t k = 0; k < inputSize; ++k)
            input16Values[uint64_t{r} * inputSize + k] = bf16(float(int((r * 13 + k * 7) % 23) - 11) * 0.0625f);
    const uint64_t query16Bytes = uint64_t{treeRows} * querySize * sizeof(uint16_t);
    MetalBuffer query16RowMajor = backend.allocateBuffer(query16Bytes, BufferStorage::Shared, "pair-query16-rowmajor");
    MetalBuffer query16Tiled = backend.allocateBuffer(query16Bytes, BufferStorage::Shared, "pair-query16-tiled");
    std::memset(query16RowMajor.contents(), 0x96, query16Bytes);
    std::memset(query16Tiled.contents(), 0x69, query16Bytes);
    CommandGraph rowMajor16;
    addGgufFloat(rowMajor16, input16, querySegment, query16RowMajor, treeRows, querySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    (void)backend.submitCommand(rowMajor16.dispatches());
    CommandGraph tiled16;
    addGgufFloat(tiled16, input16, queryTiledSegment, query16Tiled, treeRows, querySize, 0,
                 FloatOutput::BFloat16, FloatTile::Simdgroup);
    (void)backend.submitCommand(tiled16.dispatches());
    require(!std::memcmp(query16Tiled.contents(), query16RowMajor.contents(), query16Bytes),
            "sixteen-row tiled bf16 output differs from the row-major projection");

    // Opt-in microbenchmark of the exact validated shapes. submitCommand puts
    // both unpaired dispatches in one command buffer, so this includes their
    // GPU-side encode boundary but not the model's host encoder state. Alternate
    // order to avoid handing either form a systematic warm-cache advantage.
    if (std::getenv("RICHENGINE_FLOAT_PROBE_STATS")) {
        constexpr size_t iterations = 41;
        auto once = [&](CommandGraph &graph) { return backend.submitCommand(graph.dispatches()).gpuSeconds; };
        auto median = [](std::vector<double> values) {
            std::sort(values.begin(), values.end());
            return values[values.size() / 2];
        };
        for (size_t i = 0; i < 4; ++i) {
            (void)once(separate);
            (void)once(paired);
            (void)once(scalarBf16);
            (void)once(sgl);
        }
        std::vector<double> separateTimes, pairTimes, scalarTimes, sglTimes;
        for (size_t i = 0; i < iterations; ++i) {
            if (i & 1) {
                pairTimes.push_back(once(paired));
                separateTimes.push_back(once(separate));
                sglTimes.push_back(once(sgl));
                scalarTimes.push_back(once(scalarBf16));
            } else {
                separateTimes.push_back(once(separate));
                pairTimes.push_back(once(paired));
                scalarTimes.push_back(once(scalarBf16));
                sglTimes.push_back(once(sgl));
            }
        }
        std::cout << "float-probe separate=" << median(separateTimes) * 1e6
                  << "us pair=" << median(pairTimes) * 1e6
                  << "us scalar-bf16=" << median(scalarTimes) * 1e6
                  << "us sgl-bf16=" << median(sglTimes) * 1e6 << "us\n";
    }

}

} // namespace

int main(int argc, const char *argv[]) {
    if (argc != 2) {
        std::cerr << "usage: qwen4-exp-stream <metallib>\n";
        return 2;
    }
    // The split passes are what the streamed kernels mirror; the fused
    // gate/up tile is covered by gguf-moe's own numerics tests.
    setenv("RICHENGINE_MOE_GGUF_FUSED_OFF", "1", 1);
    try {
        MetalBackend backend(argv[1]);
        checkGgufFloatPair(backend);
        TempDirectory temporary;
        const auto packed = temporary.path() / "layer-0.bin";
        writeFixtureFile(packed);
        MoeWeights weights = loadWeights(backend, packed);
        const auto table = packedExpertTable(
            "test-experts", weights.blocks().gate.routed,
            weights.blocks().up.routed, weights.blocks().down.routed,
            kExperts);
        PackedExpertStoreOptions storeOptions;
        // Two experts exercise staged-copy grouping: an arena batch wider
        // than the host cache must not evict slices it has not copied yet.
        storeOptions.cacheBytes = table.expertBytes() * 2;
        storeOptions.readers = std::make_shared<SsdReaders>(kSsdReaders);
        storeOptions.prefetchSlices = 4 * kPackedExpertRegions;
        PackedExpertStore store(
            table,
            openRowReader(std::make_shared<WeightSource>(packed)),
            std::move(storeOptions));
        checkExpertWaterfill(backend, weights, packed);
        checkSharedStagingPool(backend, weights, packed);
        checkStagingPieceTakeover(backend, weights, packed);
        checkStagingTargetSteps(weights, packed);
        checkStaticSpeculativeReserve(backend, weights, packed);
        // Every expert resident at once (a floor chunk plus one elastic
        // slot), then one slot, which stages and evicts per expert.
        checkPlan(backend, weights, store, 8, false, kExperts);
        checkPlan(backend, weights, store, 2, false, kExperts);
        checkPlan(backend, weights, store, 0, true, kExperts);
        checkPlan(backend, weights, store, 0, true, 16, 1);
        checkPlan(backend, weights, store, 0, true, 16, 8, 1);
        checkAdjacentSplitChain(backend, weights, store);
        checkMultiBatchSplit(backend, weights, store);
        checkPlan(backend, weights, store, 0, true, 1);
        checkPlan(backend, weights, store, 2, false, 1);
    } catch (const std::exception &error) {
        fail(error.what());
    }
    std::cout << "qwen4-exp-stream: ok\n";
    return 0;
}
