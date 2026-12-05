#pragma once

#include "MetalBackend.hpp"
#include "Tuning.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <concepts>
#include <algorithm>
#include <list>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace richengine::metal {

// The buffers one dispatch binds, in index order. Inline storage keeps a
// braced binding list allocation-free; larger lists move to the heap.
using BufferList = InlineVector<MetalBuffer, kInlineBufferBindings>;

// Bindings a caller collected in a std::vector rather than a BufferList.
template <class Buffers>
concept BufferVector =
    std::same_as<std::remove_cvref_t<Buffers>, std::vector<MetalBuffer>>;

// An ordered dispatch list for one command, with the event steps that order
// it against another agent (EventStep); MetalBackend splits a command into
// Metal command buffers at its event signals. Buffers bind at indices
// 0..n-1; an optional parameter struct binds at index n and is copied into
// graph-owned storage until submission.
class CommandGraph final {
public:
  static constexpr uint32_t kDefaultThreads = 256;

  CommandGraph() = default;
  // Reserves room for a graph shape the caller has built before. Inline
  // bindings make dispatch moves costlier, so hot graphs should size this
  // once rather than repeatedly moving spans during vector growth.
  explicit CommandGraph(size_t expectedDispatches) {
    dispatches_.reserve(expectedDispatches);
  }
  // Dispatches point into payload chunks; a copy would keep pointing at the source.
  CommandGraph(const CommandGraph &) = delete;
  CommandGraph &operator=(const CommandGraph &) = delete;
  CommandGraph(CommandGraph &&) noexcept = default;
  CommandGraph &operator=(CommandGraph &&) noexcept = default;

  template <class Pipeline>
  void add(Pipeline &&pipeline, BufferList buffers,
           DispatchSize groups, DispatchSize threads = {kDefaultThreads, 1, 1}) {
    push(std::forward<Pipeline>(pipeline), std::move(buffers), groups, threads);
  }

  template <class Pipeline, BufferVector Buffers>
  void add(Pipeline &&pipeline, Buffers &&buffers, DispatchSize groups,
           DispatchSize threads = {kDefaultThreads, 1, 1}) {
    add(std::forward<Pipeline>(pipeline),
        bufferList(std::forward<Buffers>(buffers)), groups, threads);
  }

  template <class Pipeline, class Params>
  void add(Pipeline &&pipeline, BufferList buffers,
           const Params &params, DispatchSize groups,
           DispatchSize threads = {kDefaultThreads, 1, 1}) {
    static_assert(std::is_trivially_copyable_v<Params>,
                  "dispatch parameters must be plain data");
    static_assert(alignof(Params) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "dispatch parameters exceed the payload chunk alignment");
    void *payload = storePayload(sizeof(Params), alignof(Params));
    std::memcpy(payload, &params, sizeof(Params));
    ComputeDispatch &dispatch =
        push(std::forward<Pipeline>(pipeline), std::move(buffers), groups, threads);
    dispatch.bytes.push_back({static_cast<uint32_t>(dispatch.buffers.size()),
                              payload, sizeof(Params)});
  }

  template <class Pipeline, BufferVector Buffers, class Params>
  void add(Pipeline &&pipeline, Buffers &&buffers, const Params &params,
           DispatchSize groups,
           DispatchSize threads = {kDefaultThreads, 1, 1}) {
    add(std::forward<Pipeline>(pipeline),
        bufferList(std::forward<Buffers>(buffers)), params, groups, threads);
  }

  // A dispatch whose kernel takes two constant payloads after its buffers,
  // `params` at index n and `tail` at n + 1 (the paged attention splits'
  // window_tokens argument).
  template <class Pipeline, class Params, class Tail>
  void addTail(Pipeline &&pipeline, BufferList buffers,
               const Params &params, const Tail &tail, DispatchSize groups,
               DispatchSize threads = {kDefaultThreads, 1, 1}) {
    static_assert(std::is_trivially_copyable_v<Params> &&
                      std::is_trivially_copyable_v<Tail>,
                  "dispatch parameters must be plain data");
    static_assert(alignof(Params) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__ &&
                      alignof(Tail) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "dispatch parameters exceed the payload chunk alignment");
    void *first = storePayload(sizeof(Params), alignof(Params));
    std::memcpy(first, &params, sizeof(Params));
    void *second = storePayload(sizeof(Tail), alignof(Tail));
    std::memcpy(second, &tail, sizeof(Tail));
    ComputeDispatch &dispatch =
        push(std::forward<Pipeline>(pipeline), std::move(buffers), groups, threads);
    const uint32_t at = static_cast<uint32_t>(dispatch.buffers.size());
    dispatch.bytes.push_back({at, first, sizeof(Params)});
    dispatch.bytes.push_back({at + 1, second, sizeof(Tail)});
  }

  template <class Pipeline, BufferVector Buffers, class Params, class Tail>
  void addTail(Pipeline &&pipeline, Buffers &&buffers, const Params &params,
               const Tail &tail, DispatchSize groups,
               DispatchSize threads = {kDefaultThreads, 1, 1}) {
    addTail(std::forward<Pipeline>(pipeline),
            bufferList(std::forward<Buffers>(buffers)), params, tail, groups,
            threads);
  }

  // A dispatch whose parameter payload binds at `paramsIndex`, which may sit
  // before the last buffer: `buffers` holds the payload-free indices in
  // order — the entry that would land at `paramsIndex` binds at
  // paramsIndex + 1 instead (canvas_entropy_accept keeps a device buffer at
  // index 7 behind its constant parameters at index 6).
  template <class Pipeline, class Params>
  void addParamsAt(Pipeline &&pipeline, BufferList buffers,
                   const Params &params, uint32_t paramsIndex,
                   DispatchSize groups,
                   DispatchSize threads = {kDefaultThreads, 1, 1}) {
    static_assert(std::is_trivially_copyable_v<Params>,
                  "dispatch parameters must be plain data");
    static_assert(alignof(Params) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__,
                  "dispatch parameters exceed the payload chunk alignment");
    if (paramsIndex > buffers.size()) {
      throw std::invalid_argument(
          "dispatch parameter index past the buffer list");
    }
    ComputeDispatch &dispatch = push(std::forward<Pipeline>(pipeline), {},
                                   groups, threads);
    dispatch.buffers.reserve(buffers.size());
    for (uint32_t index = 0; index < buffers.size(); ++index) {
      const uint32_t at = index < paramsIndex ? index : index + 1;
      dispatch.buffers.push_back({at, std::move(buffers[index])});
    }
    void *payload = storePayload(sizeof(Params), alignof(Params));
    std::memcpy(payload, &params, sizeof(Params));
    dispatch.bytes.push_back({paramsIndex, payload, sizeof(Params)});
  }

  template <class Pipeline, BufferVector Buffers, class Params>
  void addParamsAt(Pipeline &&pipeline, Buffers &&buffers,
                   const Params &params, uint32_t paramsIndex,
                   DispatchSize groups,
                   DispatchSize threads = {kDefaultThreads, 1, 1}) {
    addParamsAt(std::forward<Pipeline>(pipeline),
                bufferList(std::forward<Buffers>(buffers)), params,
                paramsIndex, groups, threads);
  }

  // The two-payload form of addPatchable().
  template <class Pipeline, class Params, class Tail>
  void addPatchableTail(Pipeline &&pipeline,
                        BufferList buffers,
                        const Params &params, const Tail &tail,
                        DispatchSize groups,
                        DispatchSize threads = {kDefaultThreads, 1, 1}) {
    addTail(std::forward<Pipeline>(pipeline), std::move(buffers), params, tail,
            groups, threads);
    static const bool disabled = tuning().patchableOff;
    if (disabled) {
      dispatches_.back().bakeable = false;
    } else {
      dispatches_.back().patchableBytes = true;
    }
  }

  template <class Pipeline, BufferVector Buffers, class Params, class Tail>
  void addPatchableTail(Pipeline &&pipeline, Buffers &&buffers,
                        const Params &params, const Tail &tail,
                        DispatchSize groups,
                        DispatchSize threads = {kDefaultThreads, 1, 1}) {
    addPatchableTail(std::forward<Pipeline>(pipeline),
                     bufferList(std::forward<Buffers>(buffers)), params,
                     tail, groups, threads);
  }

  // Event steps after the dispatches added so far (EventStep): signal once
  // all earlier work has completed, or hold all later work until the event
  // reaches value.
  void signal(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Signal);
  }
  void wait(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Wait);
  }
  // A wait that must begin a new Metal command-buffer piece. Unlike the
  // measurement-only global wait splitting switch, this is part of the
  // producer/consumer contract selected by the caller.
  void waitSplit(SharedEvent event, uint64_t value) {
    step(std::move(event), value, EventStep::Kind::Wait, true);
  }
  // A host step after the dispatches added so far: `work` runs on the CPU
  // between the GPU work before and after it. See EventStep for the memory
  // and failure contract.
  void host(std::function<void()> work,
            std::function<void(const HostStepTiming &)> timed = {},
            HostStepGpu gpu = HostStepGpu::Idle,
            std::function<void()> then = {}) {
    events_.push_back({dispatches_.size(), {}, 0, EventStep::Kind::Host,
                       false, std::move(work), std::move(timed), gpu,
                       std::move(then)});
  }

  // Like add(), but marks the dispatch's parameter payload as changing
  // between submissions: a baked span containing it replays with the
  // payload rewritten in place rather than re-baking (see
  // ComputeDispatch::patchableBytes). RICHENGINE_PATCHABLE_OFF makes the
  // dispatch non-bakeable instead — the pre-patchable behavior of a
  // suspension — for A/B measurement.
  template <class Pipeline, class Params>
  void addPatchable(Pipeline &&pipeline, BufferList buffers,
                    const Params &params, DispatchSize groups,
                    DispatchSize threads = {kDefaultThreads, 1, 1}) {
    add(std::forward<Pipeline>(pipeline), std::move(buffers), params, groups, threads);
    static const bool disabled = tuning().patchableOff;
    if (disabled) {
      dispatches_.back().bakeable = false;
    } else {
      dispatches_.back().patchableBytes = true;
    }
  }

  template <class Pipeline, BufferVector Buffers, class Params>
  void addPatchable(Pipeline &&pipeline, Buffers &&buffers,
                    const Params &params, DispatchSize groups,
                    DispatchSize threads = {kDefaultThreads, 1, 1}) {
    addPatchable(std::forward<Pipeline>(pipeline),
                 bufferList(std::forward<Buffers>(buffers)), params, groups,
                 threads);
  }

  // Like add(), but the threadgroup count is read on the GPU from `grid` —
  // an MTLDispatchThreadgroupsIndirectArguments (three uint32s) at the
  // view's start — written by an earlier kernel of the same command or a
  // previous command. `groups` remains the recorded bound the snapshots
  // compare. Indirect dispatches cannot join a span.
  template <class Pipeline, class Params>
  void addIndirect(Pipeline &&pipeline, BufferList buffers,
                   const Params &params, MetalBuffer grid,
                   DispatchSize threads = {kDefaultThreads, 1, 1},
                   DispatchSize groups = {1, 1, 1}) {
    add(std::forward<Pipeline>(pipeline), std::move(buffers), params, groups, threads);
    ComputeDispatch &dispatch = dispatches_.back();
    if (dispatch.bakeable || dispatch.gpuSpan)
      throw std::invalid_argument("indirect dispatch cannot join a span");
    dispatch.indirectGrid = std::move(grid);
  }

  template <class Pipeline, BufferVector Buffers, class Params>
  void addIndirect(Pipeline &&pipeline, Buffers &&buffers,
                   const Params &params, MetalBuffer grid,
                   DispatchSize threads = {kDefaultThreads, 1, 1},
                   DispatchSize groups = {1, 1, 1}) {
    addIndirect(std::forward<Pipeline>(pipeline),
                bufferList(std::forward<Buffers>(buffers)), params,
                std::move(grid), threads, groups);
  }

  // Like add() with no parameter payload, but GPU-sized as addIndirect().
  template <class Pipeline>
  void addIndirect(Pipeline &&pipeline, BufferList buffers,
                   MetalBuffer grid,
                   DispatchSize threads = {kDefaultThreads, 1, 1}) {
    ComputeDispatch &dispatch =
        push(std::forward<Pipeline>(pipeline), std::move(buffers), {1, 1, 1},
             threads);
    if (dispatch.bakeable || dispatch.gpuSpan)
      throw std::invalid_argument("indirect dispatch cannot join a span");
    dispatch.indirectGrid = std::move(grid);
  }

  template <class Pipeline, BufferVector Buffers>
  void addIndirect(Pipeline &&pipeline, Buffers &&buffers, MetalBuffer grid,
                   DispatchSize threads = {kDefaultThreads, 1, 1}) {
    addIndirect(std::forward<Pipeline>(pipeline),
                bufferList(std::forward<Buffers>(buffers)), std::move(grid),
                threads);
  }

  // A GPU-written replay range (two uint32s: location, length —
  // MTLIndirectCommandBufferExecutionRange) at the view's start for the
  // span the next added dispatch opens (ComputeDispatch::indirectRange).
  void setIndirectRange(MetalBuffer range) {
    pendingRange_ = std::move(range);
  }

  // Assigns the host-side encode phase of subsequently added dispatches.
  void setEncodePhase(EncodePhase phase) noexcept { encodePhase_ = phase; }

  // Marks the dispatches added between the calls as one replayable span.
  // Every buffer binding, parameter payload and geometry of the span must be
  // identical on each submission that reuses it; the backend revalidates and
  // falls back to direct encoding when it is not. The exception is a
  // dispatch added through addPatchable(): its payload may change and is
  // rewritten into the span's staged parameters on every replay. Spans nest
  // (an inner begin/end pair leaves the outer span open).
  void beginBakedSpan() { ++bakedSpanDepth_; }
  void endBakedSpan() {
    if (!bakedSpanDepth_)
      throw std::logic_error("CommandGraph baked span was not open");
    --bakedSpanDepth_;
  }
  // Excludes dispatches from any enclosing span — spans nest, so ending an
  // inner span cannot remove dispatches from an outer one; a suspension
  // leaves them out of every span. Nests like the spans.
  void suspendBakedSpan() { ++bakedSpanSuspend_; }
  void resumeBakedSpan() {
    if (!bakedSpanSuspend_)
      throw std::logic_error("CommandGraph baked span was not suspended");
    --bakedSpanSuspend_;
  }

  // Marks the dispatches added between the calls as one GPU-encoded span:
  // MetalBackend stages their descriptors and lets the gpu_encode kernel
  // write the indirect commands on device (ComputeDispatch::gpuSpan).
  // Spans nest like the baked ones; a gpu span's dispatches are never
  // bakeable.
  void beginGpuSpan() { ++gpuSpanDepth_; }
  void endGpuSpan() {
    if (!gpuSpanDepth_)
      throw std::logic_error("CommandGraph gpu span was not open");
    --gpuSpanDepth_;
  }

  [[nodiscard]] bool empty() const noexcept { return dispatches_.empty(); }
  // The dispatches or event steps alone; command() has both.
  [[nodiscard]] std::span<const ComputeDispatch> dispatches() const noexcept {
    return dispatches_;
  }
  [[nodiscard]] std::span<const EventStep> events() const noexcept {
    return events_;
  }
  [[nodiscard]] Command command() const noexcept {
    return {dispatches_, events_};
  }

private:
  template <BufferVector Buffers>
  static BufferList bufferList(Buffers &&buffers) {
    BufferList list;
    list.reserve(buffers.size());
    for (auto &buffer : buffers) {
      if constexpr (std::is_lvalue_reference_v<Buffers>)
        list.push_back(buffer);
      else
        list.push_back(std::move(buffer));
    }
    return list;
  }

  std::string_view pipelineView(std::string_view pipeline) noexcept {
    return pipeline;
  }
  std::string_view pipelineView(const char *pipeline) noexcept {
    return pipeline;
  }
  std::string_view pipelineView(std::string &&pipeline) {
    ownedPipelineNames_.push_back(std::move(pipeline));
    return ownedPipelineNames_.back();
  }
  std::string_view pipelineView(const std::string &pipeline) {
    ownedPipelineNames_.push_back(pipeline);
    return ownedPipelineNames_.back();
  }

  template <class Pipeline>
  ComputeDispatch &push(Pipeline &&pipeline, BufferList buffers,
                        DispatchSize groups, DispatchSize threads) {
    ComputeDispatch &dispatch = dispatches_.emplace_back();
    dispatch.pipelineName = pipelineView(std::forward<Pipeline>(pipeline));
    dispatch.threadgroups = groups;
    dispatch.threadsPerThreadgroup = threads;
    dispatch.bakeable =
        bakedSpanDepth_ > 0 && !bakedSpanSuspend_ && !gpuSpanDepth_;
    dispatch.gpuSpan = gpuSpanDepth_ > 0;
    dispatch.encodePhase = encodePhase_;
    dispatch.indirectRange = std::exchange(pendingRange_, {});
    dispatch.buffers.reserve(buffers.size());
    for (uint32_t index = 0; index < buffers.size(); ++index) {
      dispatch.buffers.push_back({index, std::move(buffers[index])});
    }
    return dispatch;
  }

  // Returns payload bytes stable for the graph's lifetime. Chunks never
  // resize or move after allocation, unlike the former one-vector-per-
  // parameter deque, so a graph pays a small number of chunk allocations.
  void *storePayload(size_t size, size_t alignment) {
    size_t offset = (payloadUsed_ + alignment - 1) & ~(alignment - 1);
    if (payloadChunks_.empty() || offset + size > payloadChunkBytes_) {
      payloadChunkBytes_ = std::max(kPayloadChunkBytes, size);
      payloadChunks_.push_back(
          std::make_unique_for_overwrite<std::byte[]>(payloadChunkBytes_));
      offset = 0;
    }
    payloadUsed_ = offset + size;
    return payloadChunks_.back().get() + offset;
  }

  void step(SharedEvent event, uint64_t value, EventStep::Kind kind,
            bool splitBefore = false) {
    events_.push_back(
        {dispatches_.size(), std::move(event), value, kind, splitBefore});
  }

  static constexpr size_t kPayloadChunkBytes = 16 * 1024;
  uint32_t bakedSpanDepth_ = 0;
  uint32_t bakedSpanSuspend_ = 0;
  uint32_t gpuSpanDepth_ = 0;
  MetalBuffer pendingRange_;
  EncodePhase encodePhase_ = EncodePhase::Other;
  std::vector<std::unique_ptr<std::byte[]>> payloadChunks_;
  size_t payloadChunkBytes_ = 0;
  size_t payloadUsed_ = 0;
  std::list<std::string> ownedPipelineNames_;
  std::vector<ComputeDispatch> dispatches_;
  std::vector<EventStep> events_;
};

} // namespace richengine::metal
