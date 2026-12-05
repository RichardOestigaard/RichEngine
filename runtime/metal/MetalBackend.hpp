#pragma once

#include "metal/DeviceCapabilities.hpp"
#include "metal/InlineVector.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace richengine::metal {

enum class AllocationFailure : uint8_t {
  None,
  EngineBudget,
  HostPressure,
  DriverRejected,
};

struct AllocationResult final {
  AllocationFailure failure = AllocationFailure::None;
  // Granted.
  AllocationResult() noexcept = default;
  AllocationResult(AllocationFailure reason) noexcept : failure(reason) {}
  [[nodiscard]] explicit operator bool() const noexcept {
    return failure == AllocationFailure::None;
  }
};

[[nodiscard]] constexpr const char *allocationFailureName(
    AllocationFailure failure) noexcept {
  switch (failure) {
  case AllocationFailure::None: return "none";
  case AllocationFailure::EngineBudget: return "engine memory budget exceeded";
  case AllocationFailure::HostPressure: return "host memory reserve protected";
  case AllocationFailure::DriverRejected:
    return "Metal driver rejected allocation";
  }
  return "unknown allocation failure";
}

// Allocators use this callback to obtain engine-governed headroom
// without depending on the engine policy type. The operation runs while the
// caller's reservation is held; the callback returns the refusal's cause,
// with no side effects, when admission is denied.
using AllocationAdmission =
    std::function<AllocationResult(uint64_t, const std::function<void()> &)>;

enum class BufferStorage {
  Shared,
  Private,
};

class MetalBackend;
class CommandTicket;

// A cheap, copyable reference to a backend-owned Metal allocation. Views keep
// the base allocation alive and do not increase the tracked allocation count.
class MetalBuffer final {
public:
  MetalBuffer();
  ~MetalBuffer();
  MetalBuffer(const MetalBuffer &);
  MetalBuffer &operator=(const MetalBuffer &);
  MetalBuffer(MetalBuffer &&) noexcept;
  MetalBuffer &operator=(MetalBuffer &&) noexcept;

  [[nodiscard]] explicit operator bool() const noexcept;
  [[nodiscard]] uint64_t sizeBytes() const noexcept;
  // The base allocation's MTLResource.allocatedSize, as memoryStats() counts
  // it; views of one allocation all report it.
  [[nodiscard]] uint64_t allocatedBytes() const noexcept;
  [[nodiscard]] BufferStorage storage() const noexcept;
  // Returns nullptr for private buffers and released memory
  // (MetalBackend::releaseMemory). The pointer covers this view only.
  [[nodiscard]] void *contents() const noexcept;
  // GPU address of the view's first byte, for kernels that reach a buffer
  // through an address another buffer holds.
  [[nodiscard]] uint64_t gpuAddress() const noexcept;
  // The base allocation's id<MTLBuffer> as a void* for Objective-C++ or
  // foreign-API callers (ops::CoreAiFfn binds it into CoreAI NDArrays);
  // offsetBytes() is the view's offset into it, 0 for a base allocation.
  [[nodiscard]] void *nativeHandle() const noexcept;
  [[nodiscard]] uint64_t offsetBytes() const noexcept;
  // Allocation identity and exact view range, including Private storage.
  // This compares metadata only; it never maps or reads device contents.
  [[nodiscard]] bool sameView(const MetalBuffer &other) const noexcept;
  // A view of this view's range, offset and length in bytes; the result
  // covers [offsetBytes, offsetBytes + lengthBytes) of this view and keeps
  // the same base allocation alive.
  [[nodiscard]] MetalBuffer subview(uint64_t offsetBytes, uint64_t lengthBytes) const;

private:
  struct Impl;
  explicit MetalBuffer(std::shared_ptr<Impl> impl);

  std::shared_ptr<Impl> impl_;

  friend class MetalBackend;
};

// A shared event another agent, such as the Neural Engine, waits on or
// signals. Copies name the same event. nativeHandle() is its
// id<MTLSharedEvent> for Objective-C++ callers. Its value never decreases:
// Metal ignores a signal below it, from the CPU as from the GPU.
class SharedEvent final {
public:
  SharedEvent();
  ~SharedEvent();
  SharedEvent(const SharedEvent &);
  SharedEvent &operator=(const SharedEvent &);
  SharedEvent(SharedEvent &&) noexcept;
  SharedEvent &operator=(SharedEvent &&) noexcept;

  [[nodiscard]] explicit operator bool() const noexcept;
  [[nodiscard]] void *nativeHandle() const noexcept;
  // Raises the event to `value` from the CPU.
  void signal(uint64_t value) const noexcept;
  // The highest value the device or CPU has published so far.
  [[nodiscard]] uint64_t signaledValue() const noexcept;
  // Calls `callback` once, when the event reaches `value`, promptly if it
  // already has. Callbacks run on a serial dispatch queue of the backend
  // that created the event, one at a time and never within notify(); they
  // must not throw.
  void notify(uint64_t value, std::function<void()> callback) const;

private:
  struct Impl;
  explicit SharedEvent(std::shared_ptr<Impl> impl);

  std::shared_ptr<Impl> impl_;

  friend class MetalBackend;
};

struct DispatchSize {
  uint64_t x = 1;
  uint64_t y = 1;
  uint64_t z = 1;
};

struct BufferBinding {
  uint32_t index = 0;
  MetalBuffer buffer;
  bool writable = true;
};

// The pointed-to data only needs to remain valid until submit() returns.
struct BytesBinding {
  uint32_t index = 0;
  const void *data = nullptr;
  uint64_t sizeBytes = 0;
};

// Host-side encode phase metadata for dispatch-chain profiling. It never
// reaches the GPU and does not participate in baked-span identity.
enum class EncodePhase : uint8_t {
  Other,
  Draft,
  Selector,
  TargetInput,
  TargetForward,
  TargetPolicy,
  Acceptance,
  Commit,
  Predraft,
};

// Dispatches up to these binding counts keep their bindings inline, so
// encoding one allocates nothing; a larger dispatch moves them to the heap.
// Twenty-eight covers the widest production width-eight state commits.
inline constexpr size_t kInlineBufferBindings = 28;
// Production dispatches normally bind one parameter struct. Tests and
// two-payload dispatches fall back to heap growth.
inline constexpr size_t kInlineBytesBindings = 1;

struct ComputeDispatch {
  std::string_view pipelineName;
  InlineVector<BufferBinding, kInlineBufferBindings> buffers;
  InlineVector<BytesBinding, kInlineBytesBindings> bytes;
  DispatchSize threadgroups;
  DispatchSize threadsPerThreadgroup;
  // A GPU-written grid: when set, the dispatch's threadgroup count comes
  // from the MTLDispatchThreadgroupsIndirectArguments (three uint32s) at
  // the start of this buffer view, so a prior kernel can size the launch
  // without a host readback. `threadgroups` still must be nonzero — it is
  // the recorded bound the command and span snapshots compare. Indirect
  // grids never join baked or GPU-encoded spans: indirect commands bake
  // literal sizes.
  MetalBuffer indirectGrid{};
  // On the first dispatch of a baked or GPU-encoded span run only, a
  // GPU-written replay range: the MTLIndirectCommandBufferExecutionRange
  // (two uint32s, location then length) at the view's start replaces the
  // literal {0, span length} of the replayed commands, so a kernel can
  // shrink or drop the span's tail at replay. Ignored when the run encodes
  // directly; setting it on a dispatch that cannot open a span throws.
  MetalBuffer indirectRange{};
  // True while a CommandGraph baked span is open: a maximal run of these is
  // eligible for replay through a cached indirect command buffer (see
  // CommandGraph::beginBakedSpan). Submission revalidates every field of the
  // run against the baked snapshot and falls back to normal encoding on any
  // drift, so the flag only ever names a candidate.
  bool bakeable = false;
  // Set by CommandGraph::addPatchable: every bytes payload of this dispatch
  // may change between submissions while its index and size stay the same.
  // Inside a baked span the payload is still staged and bound in the span's
  // parameter arena — the submission just rewrites the staged bytes instead
  // of re-baking, so the binding itself never drifts.
  bool patchableBytes = false;
  // Set by CommandGraph::beginGpuSpan: the dispatch joins a GPU-encoded
  // span — an indirect command buffer the gpu_encode kernel fills on device
  // (kernels/shared/gpu_dispatch.metal) instead of the host bake, so runs
  // that cannot replay from a host-baked ICB still ride one. Unlike
  // bakeable it is a commitment, not a candidate: the encoder stages the
  // run's bindings and parameter payloads every submission.
  bool gpuSpan = false;
  EncodePhase encodePhase = EncodePhase::Other;
};

// A host step's measured CPU work. The minimal host-step implementation
// reports the work itself; pickup and resume remain zero.
struct HostStepTiming {
  double pickupSeconds = 0.0;
  double workSeconds = 0.0;
  double resumeSeconds = 0.0;
};

// What the GPU does through a host step. The current vertical slice always
// lets the GPU idle; Awake is API-compatible with the upstream contract and
// reserved for the spinning implementation.
enum class HostStepGpu : uint8_t {
  Idle,
  Awake,
};

// Orders a command against another agent or the CPU after the first `before`
// of its dispatches. A Signal raises the event to `value` once all earlier
// work has completed; a Wait holds all later work until the event reaches
// `value`. A Host step runs `work` on the CPU once all earlier work has
// completed and holds all later work until it returned. A command is split
// into Metal command buffers at its signals and host steps, so a signal is
// never held back behind the dispatches that follow it, and a signal is
// delivered even when the work before it fails.
//
// Host steps run serially on a backend queue. `work` must not call the
// backend; it may touch Shared buffer contents and its own state only. A
// throwing step still releases the following GPU work so the command can
// finish, and the ticket reports the failure. `then` runs after the release,
// when the GPU no longer waits for it.
struct EventStep {
  enum class Kind : uint8_t { Signal, Wait, Host };

  size_t before = 0;
  SharedEvent event;
  uint64_t value = 0;
  Kind kind = Kind::Signal;
  // A Wait with splitBefore starts a new Metal command-buffer piece before
  // the wait. Targeted producer/consumer chains use this when the preceding
  // piece carries a bounded device-side bridge: encoding the wait into that
  // same piece can prevent the bridge from running at all.
  bool splitBefore = false;
  std::function<void()> work{};
  std::function<void(const HostStepTiming &)> timed{};
  HostStepGpu gpu = HostStepGpu::Idle;
  std::function<void()> then{};
};

// What one submission encodes: its dispatches in order, and the event steps
// between them in the order of their `before`.
struct Command {
  std::span<const ComputeDispatch> dispatches;
  std::span<const EventStep> events;
};

// One operation of a blit command, encoded in submission order through an
// MTLBlitCommandEncoder: a byte fill or a buffer-to-buffer copy. Offsets
// and lengths are bytes relative to the named view; the whole range must
// stay inside it. Fill writes `fillValue` to every byte of the range (the
// KV-clear shape); Copy moves `length` bytes from `source` at
// `sourceOffset` to `destination` at `destinationOffset`.
struct BlitOperation {
  enum class Kind : uint8_t { Fill, Copy };

  MetalBuffer destination;
  uint64_t destinationOffset = 0;
  uint64_t length = 0;
  // Copy's source view and offset; ignored by Fill.
  MetalBuffer source;
  uint64_t sourceOffset = 0;
  // Fill's byte value; ignored by Copy.
  uint8_t fillValue = 0;
  Kind kind = Kind::Fill;
};

// What one blit submission encodes: its operations in order, and the event
// steps between them — `before` counts operations exactly as Command's
// counts dispatches.
//
// Blit commands always encode on the backend's Metal 3 command queue:
// Metal 4 has no blit encoder. While the Metal 4 submission path is
// active (the default), a blit therefore shares no implicit ordering with
// compute submissions — hazard tracking cannot see the GPU-address
// bindings the Metal 4 encoder uses. Order a blit against compute
// explicitly: a compute command's EventStep::Signal raises a SharedEvent
// the blit waits on, and the blit's own Signal holds a later compute
// command's EventStep::Wait, or the caller waits the compute ticket first.
// Interleaving blit operations inside a compute Command is the intended
// next step (PreparedBlit/commitBlit in MetalBackendImpl.hpp are the
// seam); until then a blit is its own submission.
struct BlitCommand {
  std::span<const BlitOperation> operations;
  std::span<const EventStep> events;
};

struct CommandTiming {
  // From the GPU start of a command's first Metal command buffer to the end
  // of its last: a command split at event signals (EventStep) also counts the
  // time its later buffers wait for the other agent.
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
  // Of gpuSeconds, the image encodes' a prefill command ran after; left none
  // while encodes ride inside the command itself.
  double encodeGpuSeconds = 0.0;
  // Of a command split at event signals, its longest buffer and its buffers'
  // median, each from its GPU start to its end: a buffer's wait for the other
  // agent counts in it.
  double longestBufferSeconds = 0.0, medianBufferSeconds = 0.0;
  // CPU work of the command's host steps. The GPU may idle for longer than
  // this; the upstream pickup/resume split is not implemented yet.
  double hostSeconds = 0.0;
};

// Move-only ownership of one submitted Metal command. Completion is signalled
// without blocking the submitting thread; wait() is normally called only
// after the host event loop receives the completion notification.
// Destroying or replacing an unfinished ticket waits for GPU completion and
// retains its allocations throughout that wait. Each of these waits runs the
// command watchdog every second: once the watchdog gives up on the command,
// wait() throws MetalBackendError and destruction or replacement returns,
// leaving the allocations to the command's completion handler.
class CommandTicket final {
public:
  CommandTicket();
  ~CommandTicket();
  CommandTicket(const CommandTicket &) = delete;
  CommandTicket &operator=(const CommandTicket &) = delete;
  CommandTicket(CommandTicket &&) noexcept;
  CommandTicket &operator=(CommandTicket &&) noexcept;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] CommandTiming wait();

private:
  struct State;
  explicit CommandTicket(std::shared_ptr<State> state);

  std::shared_ptr<State> state_;

  friend class MetalBackend;
};

using CommandCompletion = std::function<void()>;

// Bytes one allocation added between two memoryStats() readings.
[[nodiscard]] inline uint64_t allocationDelta(uint64_t before, uint64_t after) {
  if (after < before)
    throw std::logic_error("Metal allocation accounting moved backwards");
  return after - before;
}

struct MetalMemoryStats {
  // Sum of MTLResource.allocatedSize for live base buffers created through
  // this backend. Views share their base allocation and add no bytes.
  uint64_t allocatedBytes = 0;
  uint64_t peakAllocatedBytes = 0;

  // Most recently sampled Metal device-wide process counter. Allocation and
  // command lifecycle boundaries refresh it; status reads never synchronize
  // with an in-flight GPU command.
  uint64_t deviceCurrentAllocatedBytes = 0;
  // Highest sampled device.currentAllocatedSize. Sampled after allocations
  // and pipeline creation, on host-side retirement and whenever admission
  // refreshes the stats.
  uint64_t devicePeakAllocatedBytes = 0;
};

class MetalBackendError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// A normal capacity failure. Callers may evict cache or return a retryable
// admission error; the Metal backend remains healthy. MemoryGovernor's
// allocationAdmission is the one place it becomes a value (AllocationResult).
class MetalAllocationError final : public MetalBackendError {
public:
  explicit MetalAllocationError(
      std::string message,
      AllocationFailure failure = AllocationFailure::DriverRejected)
      : MetalBackendError(std::move(message)), failure_(failure) {}
  [[nodiscard]] AllocationFailure failure() const noexcept { return failure_; }
private:
  AllocationFailure failure_;
};

// The capabilities a backend reads, without loading kernels or allocating:
// enough to refuse an unsupported Mac before a model is downloaded.
[[nodiscard]] DeviceCapabilities probeDeviceCapabilities();

// How long a command may run before the backend gives up on it, in time the
// Mac is awake (AwakeClock). Tests substitute a shorter one through TestConfig.
inline constexpr double kCommandTimeoutSeconds = 120.0;
// How long every buffer stays wired after the last command by default (see
// allocateBuffer), also the default of the engine's idle release
// (RuntimeResourcesConfig::idleReleaseSeconds).
inline constexpr double kResidencyKeepAliveSeconds = 600.0;
static_assert(kCommandTimeoutSeconds > 0.0 && kResidencyKeepAliveSeconds > 0.0);

// Permits exactly one submitted-but-not-applied command on its command queue.
// One thread submits, allocates and looks up pipelines; checkHealth(),
// healthy(), unhealthyReason(), memoryStats() and commandInFlight() may be
// called from any thread.
class MetalBackend final {
public:
  // Buffers stay wired for residencyKeepAliveSeconds after the last command;
  // an infinite keep-alive holds them while the backend lives.
  explicit MetalBackend(std::string metallibPath,
                        double residencyKeepAliveSeconds = kResidencyKeepAliveSeconds);
  ~MetalBackend();
  // Invoked before allocations and submissions; may throw to stop bootstrap.
  void setOperationGuard(std::function<void()> guard);
  // Asked between the slices of a ticket's wait(); true gives up the wait as
  // the watchdog does and marks the backend unhealthy: the process is
  // shutting down. Destroying or replacing a ticket still waits for its
  // command.
  void setWaitInterrupt(std::function<bool()> shuttingDown);
  void checkOperation() const;
  // Stop new submissions before teardown. Commands already committed to the
  // GPU retain their normal lifetime.
  void stop() noexcept;

  MetalBackend(const MetalBackend &) = delete;
  MetalBackend &operator=(const MetalBackend &) = delete;
  MetalBackend(MetalBackend &&) = delete;
  MetalBackend &operator=(MetalBackend &&) = delete;

  [[nodiscard]] const DeviceCapabilities &capabilities() const noexcept;
  // The backend's id<MTLDevice>, borrowed (the backend outlives callers), for
  // bridges that bind Metal objects — ops::CoreAiFfn's shim takes one.
  [[nodiscard]] void *nativeDevice() const noexcept;

  // Every buffer the backend allocates belongs to one residency set, attached
  // to the command queue, until its memory is released or its last view is
  // gone. Metal by itself wires a buffer only while a command uses it and a
  // few seconds after, so memory pressure could compress idle state and the
  // next request would wait to get it back. A member is wired from
  // its allocation on until the keep-alive passes without a command, and
  // again from the next command: memory goes back to macOS when the engine
  // releases it, not when macOS chooses. Kernels may also reach a Shared
  // buffer only through its GPU address held in another buffer, as they
  // reach KV extents: residency makes it resident for every command, so no
  // command names it.
  [[nodiscard]] MetalBuffer
  allocateBuffer(uint64_t bytes, BufferStorage storage,
                 std::string_view label);
  // A buffer handle with no memory yet: contents are null and the GPU
  // address 0 until restoreMemory materializes it. Views created before
  // materialization share the allocation and become valid with it. Memory
  // joins the residency set and the accounting only when it exists, so a
  // reserved capacity costs no wired pages.
  [[nodiscard]] MetalBuffer
  reserveBuffer(uint64_t bytes, BufferStorage storage,
                std::string_view label);
  // RICHENGINE_HEAP_ARENA=1 opts allocateBuffer into placement-heap
  // suballocation (HeapArena.hpp): eligible sizes come out of shared MTLHeaps
  // whose freed ranges recycle, so disjoint transient allocations alias the
  // same physical pages. Off by default — hazard semantics differ — and every
  // heap-backed buffer still joins the residency set as an ordinary
  // MTLBuffer. RICHENGINE_HEAP_ARENA_MIN_BYTES/_MAX_BYTES bound the eligible
  // range (defaults 256 KiB and 1 GiB, 0 disables either bound),
  // _GROW_MB sizes new heaps (default 512), _TRACKED=1 makes heaps
  // hazard-tracked (default untracked — tracked heaps serialize all
  // suballocated accesses), and _WC=1/_WC_MIN_BYTES put large Shared
  // buffers on a write-combined heap.
  // A Shared buffer over whole pages of memory another agent also reads or
  // writes, such as an IOSurface of the Neural Engine, without a copy. Metal
  // keeps `owner` until it lets the buffer go; the memory is the owner's, so
  // releaseMemory refuses it.
  [[nodiscard]] MetalBuffer wrapSharedMemory(void *address, uint64_t bytes,
                                             std::shared_ptr<void> owner,
                                             std::string_view label);

  [[nodiscard]] MetalBuffer view(const MetalBuffer &base, uint64_t offsetBytes,
                                 uint64_t lengthBytes) const;
  // An event at value 0, whose notify() callbacks run on this backend's
  // event queue.
  [[nodiscard]] SharedEvent newSharedEvent();

  // Frees the memory of a buffer from allocateBuffer while no command is in
  // flight: it leaves the residency set and the accounting. Its views stay
  // valid handles of no memory: a command that binds one fails, and their
  // contents are null and GPU addresses 0, until restoreMemory allocates the
  // buffer's memory again, at another GPU address, its contents undefined
  // until written.
  void releaseMemory(const MetalBuffer &buffer);
  void restoreMemory(const MetalBuffer &buffer);

  // Encodes exactly one compute dispatch, commits it, waits for completion,
  // and reports both GPU and end-to-end wall time.
  [[nodiscard]] CommandTiming submit(const ComputeDispatch &dispatch);

  // Encodes an ordered dispatch list into one command buffer and waits for it.
  [[nodiscard]] CommandTiming
  submitCommand(std::span<const ComputeDispatch> dispatches);

  // Encodes and commits without waiting. The completion callback only
  // notifies host control flow; command results and errors are consumed from
  // the returned ticket. A second command is rejected until wait() consumes
  // the first ticket, preserving the one-in-flight runtime invariant.
  [[nodiscard]] CommandTicket submitAsync(const ComputeDispatch &dispatch);

  // Encodes a blit command's operations through an MTLBlitCommandEncoder,
  // commits it, waits for completion, and reports GPU and wall time like
  // submit(). See BlitCommand for the ordering contract.
  [[nodiscard]] CommandTiming submitBlit(const BlitCommand &command);

  // Encodes and commits a blit command without waiting, under the same
  // ticket contract as submitCommandAsync: the submit-ahead ring admits it
  // beside one in-flight compute command, and its buffers order against
  // other Metal 3 submissions but not implicitly against Metal 4 ones.
  [[nodiscard]] CommandTicket
  submitBlitAsync(const BlitCommand &command,
                  CommandCompletion completion = {});

  // Encodes a command into Metal command buffers, one more than it has event
  // signals (EventStep), and commits them without waiting. The completion
  // callback only notifies host control flow; command results and errors are
  // consumed from the returned ticket, which reports the error of the first
  // of its buffers that failed. A second command is rejected until wait()
  // consumes the first ticket, preserving the one-in-flight runtime
  // invariant.
  [[nodiscard]] CommandTicket
  submitCommandAsync(const Command &command, CommandCompletion completion = {});
  // A command of these dispatches without event steps: one command buffer.
  [[nodiscard]] CommandTicket
  submitCommandAsync(std::span<const ComputeDispatch> dispatches,
                     CommandCompletion completion = {});

  // Startup: compiles now the pipelines a later submission of these
  // dispatches would compile. Validates them as submission does and throws
  // as it would, but encodes and commits nothing.
  void preparePipelines(std::span<const ComputeDispatch> dispatches);

  [[nodiscard]] MetalMemoryStats memoryStats() const noexcept;
  // Explicit safe-point refresh for memory admission/reclamation code. A
  // control-plane status query must use memoryStats() so it can never wait
  // behind an active Metal command.
  [[nodiscard]] MetalMemoryStats refreshMemoryStats() const noexcept;
  // True from a submission until its ticket has been consumed: while memory
  // the command reaches through addresses must stay allocated.
  [[nodiscard]] bool commandInFlight() const noexcept;
  [[nodiscard]] bool healthy() const noexcept;
  // Serving-loop check of the command in flight. Terminal results may invoke
  // completion here if the driver callback is delayed.
  // Timeout marks the backend unhealthy without releasing in-flight resources.
  // A synchronous ticket wait runs the same command watchdog.
  void checkHealth();
  [[nodiscard]] std::string unhealthyReason() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  // CommandTicket::State replays a dropped command buffer through Impl's
  // encode path, and CommandReplay snapshots its prepared-dispatch types.
  friend class CommandTicket;
  friend struct CommandReplay;
  friend class BackendInstrumentation;
};

// RICHENGINE_OP_TIMINGS=1 instruments the encode loop with timestamp
// sampling around every dispatch; dumpOpTimings() prints the accumulated
// per-pipeline GPU table to stderr. resetOpTimings() is measurement-harness
// state clearing only; it changes no encoding behavior.
void resetOpTimings();
void dumpOpTimings();

} // namespace richengine::metal
