#pragma once

// MetalBackend's private implementation: the device/allocation helpers,
// MetalBuffer::Impl, MetalAllocation, CommandTicket::State and the complete
// MetalBackend::Impl. Shared by MetalBackend.mm (lifecycle, buffers,
// tickets), MetalArena.mm (allocation) and MetalEncode.mm (pipelines,
// baked spans, submission); everything here is TU-local per includer.

#import "MetalBackend.hpp"
#include "AwakeClock.hpp"
#include "CommandWatchdog.hpp"
#include "Env.hpp"
#include "HeapArena.hpp"
#include "Residency.hpp"
#include "TestConfig.hpp"
// DispatchTiming is part of Impl's layout, so the struct is included
// unconditionally: its methods exist only in the instrumented build, but the
// layout must match it in every translation unit.
#include "BackendInstrumentation.hpp"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

// Metal 4 command encoding exists from macOS 26, below the engine's macOS
// 27 floor, so header availability is the only gate.
#if __has_include(<Metal/MTL4CommandQueue.h>)
#define RICHENGINE_MTL4_AVAILABLE 1
#else
#define RICHENGINE_MTL4_AVAILABLE 0
#endif

#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <new>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <unistd.h>

namespace richengine::metal {
namespace {

// The accelerator entry that backs a Metal device publishes gpu-core-count.
// The device's registry ID names that entry or a child of it; the first
// IOAccelerator service is the fallback, since Apple silicon Macs have one
// GPU. Zero means the property was not found anywhere.
[[maybe_unused]] uint32_t gpuCoreCountForDevice(uint64_t registryId) noexcept {
    uint32_t count = 0;
    const auto read = [&](io_registry_entry_t entry) {
        if (!entry) return false;
        CFTypeRef value = IORegistryEntryCreateCFProperty(
            entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (value) {
            int64_t number = 0;
            if (CFGetTypeID(value) == CFNumberGetTypeID() &&
                CFNumberGetValue(static_cast<CFNumberRef>(value),
                                 kCFNumberSInt64Type, &number) &&
                number > 0 && number <= 4096) {
                count = static_cast<uint32_t>(number);
            }
            CFRelease(value);
        }
        return count != 0;
    };
    io_registry_entry_t entry = IOServiceGetMatchingService(
        kIOMainPortDefault, IORegistryEntryIDMatching(registryId));
    for (int depth = 0; entry && depth < 4 && !read(entry); ++depth) {
        io_registry_entry_t parent = MACH_PORT_NULL;
        if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) !=
            KERN_SUCCESS) {
            parent = MACH_PORT_NULL;
        }
        IOObjectRelease(entry);
        entry = parent;
    }
    if (entry) IOObjectRelease(entry);
    if (!count) {
        io_registry_entry_t accelerator = IOServiceGetMatchingService(
            kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
        if (accelerator) {
            read(accelerator);
            IOObjectRelease(accelerator);
        }
    }
    return count;
}
[[maybe_unused]] std::string stringFromNSString(NSString *value) {
    if (!value) return {};
    const char *utf8 = value.UTF8String;
    return utf8 ? utf8 : "";
}
[[maybe_unused]] std::string errorDescription(NSError *error) {
    if (!error) return "unknown Metal error";
    std::string result = stringFromNSString(error.localizedDescription);
    return result.empty() ? "unknown Metal error" : result;
}
[[maybe_unused]] void readMacosVersion(DeviceCapabilities &capabilities) {
    const NSOperatingSystemVersion os =
        NSProcessInfo.processInfo.operatingSystemVersion;
    const auto component = [](NSInteger value) {
        return value > 0 ? static_cast<uint32_t>(value) : 0U;
    };
    capabilities.macosMajor = component(os.majorVersion);
    capabilities.macosMinor = component(os.minorVersion);
    capabilities.macosPatch = component(os.patchVersion);
}

// The backend and probeDeviceCapabilities() share one reading of the device,
// so the probe judges a Mac by the values the engine validates.
[[maybe_unused]] void readDeviceCapabilities(id<MTLDevice> device,
                            DeviceCapabilities &capabilities) {
    capabilities.deviceName = stringFromNSString(device.name);
    capabilities.chipGeneration = parseChipGeneration(capabilities.deviceName);
    capabilities.gpuCoreCount = gpuCoreCountForDevice(device.registryID);
    // Apple GPU families nest, so the device's is the last one supported
    // counting up from Apple7.
    uint32_t family = 0;
    for (uint32_t next = 7;
         [device supportsFamily:static_cast<MTLGPUFamily>(1000 + next)]; ++next)
        family = next;
    capabilities.appleGpuFamily = family;
    capabilities.physicalMemoryBytes = NSProcessInfo.processInfo.physicalMemory;
    capabilities.recommendedMaxWorkingSetBytes =
        device.recommendedMaxWorkingSetSize;
    capabilities.maxBufferLengthBytes = device.maxBufferLength;
    capabilities.maxThreadgroupMemoryBytes = device.maxThreadgroupMemoryLength;
    MTLSize maximumThreads = device.maxThreadsPerThreadgroup;
    capabilities.maxThreadgroupWidth = maximumThreads.width;
    capabilities.hasUnifiedMemory = device.hasUnifiedMemory;
}

// Every uint64_t size, offset and length passes to Metal as it is.
static_assert(sizeof(NSUInteger) == sizeof(uint64_t),
              "RichEngine builds for arm64 only");
[[maybe_unused]] MTLSize metalSize(const DispatchSize &size, std::string_view field) {
    if (!size.x || !size.y || !size.z) {
        throw MetalBackendError(std::string(field) + " must be non-zero");
    }
    return MTLSizeMake(size.x, size.y, size.z);
}
[[maybe_unused]] bool multiplyOverflows(uint64_t left, uint64_t right) {
    return right && left > std::numeric_limits<uint64_t>::max() / right;
}

// Entries of a kernel's buffer argument table on every Apple GPU family.
constexpr uint32_t kBufferArgumentEntries = 31;
// How long a ticket waits for its command before it asks the watchdog.
constexpr auto kTicketWaitSlice = std::chrono::seconds(1);
// The queue's outstanding command buffers; a command takes one per event
// signal and one more.
constexpr NSUInteger kMaximumCommandBuffers = 512;
// A command whose buffer macOS dropped for the display
// (droppedForInteractivity) is encoded and committed again this many times
// at most; each try waits kDroppedRetryBackoffSeconds longer than the one
// before, so the window server's work goes first.
constexpr uint32_t kDroppedCommandRetries = 2;
constexpr double kDroppedRetryBackoffSeconds = 0.25;

// Refuses the event steps of a command of `dispatches` dispatches that its
// submission cannot encode.
[[maybe_unused]] void checkEvents(std::span<const EventStep> events, size_t dispatches) {
    size_t before = 0;
    NSUInteger splits = 0;
    for (const EventStep &step : events) {
        if (step.kind == EventStep::Kind::Host) {
            if (!step.work)
                throw MetalBackendError("host step needs work");
        } else if (!step.event || !step.value) {
            throw MetalBackendError(
                "event step needs an event and a nonzero value");
        }
        if (step.before < before)
            throw MetalBackendError("event steps are out of dispatch order");
        if (step.before > dispatches)
            throw MetalBackendError(
                "event step follows more dispatches than its command has");
        before = step.before;
        if (step.kind != EventStep::Kind::Wait) ++splits;
    }
    if (splits >= kMaximumCommandBuffers)
        throw MetalBackendError("Metal command splits at more events than its "
                                "queue holds command buffers");
}

[[maybe_unused]] bool hasHostSteps(std::span<const EventStep> events) noexcept {
    return std::ranges::any_of(events, [](const EventStep &step) {
        return step.kind == EventStep::Kind::Host;
    });
}
[[maybe_unused]] double awakeSeconds() noexcept {
    return std::chrono::duration<double>(AwakeClock::now().time_since_epoch()).count();
}
[[maybe_unused]] const char *commandStatusName(MTLCommandBufferStatus status) noexcept {
    switch (status) {
    case MTLCommandBufferStatusNotEnqueued: return "not_enqueued";
    case MTLCommandBufferStatusEnqueued: return "enqueued";
    case MTLCommandBufferStatusCommitted: return "committed";
    case MTLCommandBufferStatusScheduled: return "scheduled";
    case MTLCommandBufferStatusCompleted: return "completed";
    case MTLCommandBufferStatusError: return "error";
    }
    return "unknown";
}

// The one command-buffer death a submission may come back from: while the
// display or another client needs the GPU, macOS can end an in-flight
// command buffer instead of preempting it. The driver reports it as a
// MTLCommandBufferErrorDomain error whose text carries the IOGPU callback
// code 0x0000000e, kIOGPUCommandBufferCallbackErrorImpactingInteractivity
// ("Internal Error (0000000e:...)", also written "Impacting
// Interactivity"): the work dropped is not at fault, and the same commands
// rerun once the GPU yields (locals/hybrid_batch.py met it mid-prefill and
// rereads the chunk). Every other error — a page fault, a timeout, a
// revoked or removed device, an internal error without the interactivity
// code — stays fatal.
[[maybe_unused]] bool droppedForInteractivity(NSError *error) noexcept {
    if (!error ||
        ![error.domain isEqualToString:MTLCommandBufferErrorDomain])
        return false;
    const auto mentions = [](NSString *text) {
        return text &&
               ([text rangeOfString:@"0000000e"].location != NSNotFound ||
                [text rangeOfString:@"nteractivit"
                            options:NSCaseInsensitiveSearch]
                        .location != NSNotFound);
    };
    // The callback code surfaces in the command buffer error's own text or
    // in an underlying IOGPU error's.
    for (NSError *candidate = error; candidate;
         candidate = candidate.userInfo[NSUnderlyingErrorKey]) {
        if (mentions(candidate.localizedDescription) ||
            mentions(candidate.localizedFailureReason) ||
            mentions(candidate.localizedRecoverySuggestion))
            return true;
    }
    return false;
}

template <typename T>
void raisePeak(std::atomic<T> &peak, T value) noexcept {
    T current = peak.load(std::memory_order_relaxed);
    while (value > current &&
           !peak.compare_exchange_weak(current, value,
                                       std::memory_order_relaxed)) {}
}

// Hashes pipeline names as views, so a cache lookup builds no string.
struct PipelineNameHash {
    using is_transparent = void;
    size_t operator()(std::string_view name) const noexcept {
        return std::hash<std::string_view>{}(name);
    }
};
// The pipeline caches' shape: pipeline name → state object, probed by
// view so a lookup builds no string.
using PipelineCache =
    std::unordered_map<std::string, id<MTLComputePipelineState>,
                       PipelineNameHash, std::equal_to<>>;
[[maybe_unused]] NSString *checkedNSString(std::string_view value, std::string_view field) {
    NSString *result = [[NSString alloc]
        initWithBytes:value.data()
        length:value.size()
        encoding:NSUTF8StringEncoding];
    if (!result) {
        throw MetalBackendError(std::string(field) + " is not UTF-8");
    }
    return result;
}

}  // namespace

struct AllocationAccounting {
    std::atomic<uint64_t> allocatedBytes{0};
    std::atomic<uint64_t> peakAllocatedBytes{0};
};

// Size-class free lists for the small Shared buffers baked/GPU spans use as
// argument, descriptor and parameter arenas. A span cache eviction usually
// leaves the span pinned by a prepared command or ticket, so the allocation
// cannot be reused early; once the last reference does go away, its MTLBuffer
// comes here instead of returning a one-page region to the accelerator
// driver. A later span of the same class takes the whole buffer object.
// Pooled memory stays logically freed: it leaves accounting and residency
// with its allocation, and the cap bounds the driver memory the cache holds.
struct SpanBufferPool {
    // Apple silicon backs even a byte-sized buffer with whole pages. Round
    // classes by the host page so reuse is broad without allocating pages an
    // exact-size buffer would not already occupy. Beyond 256 KiB the buffers
    // are outside the small-region churn this pool exists for.
    static constexpr uint64_t kMaxBufferBytes = 256 * 1024;
    static constexpr uint64_t kMaxPoolBytes = 32 * 1024 * 1024;

    static uint64_t quantum() noexcept {
        static const uint64_t value = [] {
            const long page = getpagesize();
            return page > 4096 ? static_cast<uint64_t>(page)
                               : uint64_t{4096};
        }();
        return value;
    }

    // Zero means the size is outside the pool; callers allocate it exactly.
    static uint64_t sizeClass(uint64_t bytes) noexcept {
        if (!bytes || bytes > kMaxBufferBytes) return 0;
        const uint64_t page = quantum();
        return ((bytes - 1) / page + 1) * page;
    }

    // Takes a free buffer of the size class covering `bytes`. `backingBytes`
    // is the class size whether or not one is free, so a miss allocates the
    // reusable size rather than the exact request.
    id<MTLBuffer> take(uint64_t bytes, uint64_t &backingBytes) noexcept {
        backingBytes = sizeClass(bytes);
        if (!backingBytes) return nil;
        std::lock_guard lock(mutex);
        auto bucket = buckets.find(backingBytes);
        if (bucket == buckets.end() || bucket->second.empty()) return nil;
        id<MTLBuffer> result = bucket->second.back();
        bucket->second.pop_back();
        pooledBytes -= backingBytes;
        if (bucket->second.empty()) buckets.erase(bucket);
        return result;
    }

    // Offers a detached buffer back to its class. Buffers are always class-
    // sized because every pooled allocation came through take()'s contract;
    // anything else is outside the pool. When the cache is full the strong
    // parameter leaves scope and the buffer releases normally.
    void put(id<MTLBuffer> buffer) noexcept {
        if (!buffer) return;
        const uint64_t classBytes = sizeClass(buffer.length);
        if (!classBytes || classBytes != buffer.length) return;
        try {
            std::lock_guard lock(mutex);
            if (pooledBytes + classBytes > kMaxPoolBytes) return;
            buckets[classBytes].push_back(buffer);
            pooledBytes += classBytes;
        } catch (...) {
            // Detach is noexcept: a free-list allocation failure simply lets
            // the buffer release, which is the pre-pool behavior.
        }
    }

    std::mutex mutex;
    std::unordered_map<uint64_t, std::vector<id<MTLBuffer>>> buckets;
    uint64_t pooledBytes = 0;
};

struct MetalAllocation {
    // Nil while the memory is released (MetalBackend::releaseMemory).
    __strong id<MTLBuffer> buffer = nil;
    std::shared_ptr<AllocationAccounting> accounting;
    // What the buffer adds to the accounting: its allocated size, or zero
    // while released.
    uint64_t bytes = 0;
    // The length, storage and label a restored buffer is allocated with.
    uint64_t length = 0;
    BufferStorage storage = BufferStorage::Shared;
    __strong NSString *label = nil;
    // The owner of wrapped memory (MetalBackend::wrapSharedMemory), which is
    // never released: our views keep it as well as Metal's deallocator.
    std::shared_ptr<void> owner;
    // The residency set the buffer belongs to, held weakly as allocations
    // may outlive the backend. The set retains the buffer, and with it its
    // memory, so the last view takes it out.
    std::weak_ptr<Residency> residency;
    // Small-span buffer pool, present only on the internal span arenas
    // MetalEncode allocates. The buffer joins it after the last owner drops;
    // ordinary backend buffers have no pool and release exactly as before.
    std::shared_ptr<SpanBufferPool> spanPool;
    // Heap-arena placement (RICHENGINE_HEAP_ARENA, HeapArena.hpp): the
    // range this buffer occupies inside `heap`, returned to the arena's
    // free list when the allocation detaches so a later transient
    // allocation may alias the same pages. All four stay empty for
    // direct device allocations, which is every allocation while the
    // flag is off.
    std::shared_ptr<HeapArena> heapArena;
    __strong id<MTLHeap> heap = nil;
    uint64_t heapOffset = 0;
    uint64_t heapSize = 0;
    // Submitting-thread dedupe stamps, one per prepared-command pass:
    // submitEpoch marks the retained set, matchEpoch marks an allocation
    // whose identity a command or span snapshot already proved this pass.
    // Compared, never synchronized.
    uint64_t submitEpoch = 0;
    uint64_t matchEpoch = 0;

    // Takes the buffer, which joins the residency set and the accounting.
    void attach(id<MTLBuffer> allocated) {
        buffer = allocated;
        bytes = allocated.allocatedSize;
        static const bool allocTrace = [] {
            const char *env = std::getenv("RICHENGINE_METAL_ALLOC_TRACE");
            return env && env[0] == '1';
        }();
        if (allocTrace && bytes <= 65536) {
            fprintf(stderr, "metal-alloc bytes=%llu label=%s\n",
                    (unsigned long long)bytes,
                    label ? [label UTF8String] : "(none)");
        }
        // Experiment: expert-arena chunks may opt out of residency wiring so
        // the wired GPU footprint tracks the dense working set alone.
        static const bool expertChunksUnwired = [] {
            const char *env = std::getenv("RICHENGINE_EXPERT_CHUNKS_UNWIRED");
            return env && env[0] == '1';
        }();
        const bool skipResidency =
            expertChunksUnwired && label &&
            [label hasPrefix:@"expert-chunk-"];
        if (!skipResidency)
            if (auto kept = residency.lock()) kept->add(buffer);
        raisePeak(accounting->peakAllocatedBytes,
                  accounting->allocatedBytes.fetch_add(
                      bytes, std::memory_order_relaxed) + bytes);
    }
    // Lets the buffer go: it leaves the residency set and the accounting,
    // and its heap range — when it has one — goes back to the arena's
    // free list for aliasing reuse. A direct small-span buffer instead keeps
    // its MTLBuffer in the span pool, where a later span can reuse the whole
    // object; all other memory releases exactly as before.
    void detach() noexcept {
        if (!buffer) return;
        if (auto kept = residency.lock()) kept->remove(buffer);
        accounting->allocatedBytes.fetch_sub(bytes, std::memory_order_relaxed);
        const bool pooled = spanPool && !owner && !heapArena;
        id<MTLBuffer> released = buffer;
        buffer = nil;
        bytes = 0;
        if (heapArena) {
            heapArena->freeRange(heap, heapOffset, heapSize);
            heapArena.reset();
            heap = nil;
            heapOffset = heapSize = 0;
        }
        if (pooled) spanPool->put(released);
    }

    ~MetalAllocation() { detach(); }
};

// Every Impl has an allocation, whose buffer is nil only while its memory is
// released: only allocateBuffer, wrapSharedMemory and view create one.
struct MetalBuffer::Impl {
    std::shared_ptr<MetalAllocation> allocation;
    uint64_t offsetBytes = 0;
    uint64_t lengthBytes = 0;
};

struct SharedEvent::Impl {
    __strong id<MTLSharedEvent> event = nil;
    // The listener of the backend that created the event, which runs its
    // notify() callbacks; the backend and each of its events hold it.
    __strong MTLSharedEventListener *listener = nil;
};

struct BackendAsyncState {
    explicit BackendAsyncState(double commandTimeoutSeconds)
        : commandTimeoutSeconds_(commandTimeoutSeconds) {
        if (!std::isfinite(commandTimeoutSeconds) || commandTimeoutSeconds <= 0.0)
            throw std::invalid_argument(
                "command timeout must be finite and positive");
    }

    // One GPU command submitted and not yet released. Commands complete in
    // submission order on the single queue; the ring admits a bounded number
    // so the next command can be committed while this one still runs.
    struct InFlight {
        uint64_t sequence = 0;
        size_t dispatchCount = 0;
        __weak id<MTLCommandBuffer> command = nil;
        std::function<void(id<MTLCommandBuffer>)> completion;
        // The Metal 4 path has no command object whose status the watchdog
        // can read: its commit feedback is the only completion signal, so an
        // expired watch there is always a timeout.
        bool mtl4 = false;
        double deadlineSeconds = 0.0;
        // Stops the watch on GPU completion even if the model ticket keeps
        // waiting for CPU work; release drops the entry itself.
        bool watching = false;
        // Set between a dropped command's detection (beginReplay) and its
        // re-commit (commitReplay) or the replay's failure (endReplay). The
        // recorded command is the killed one, so the watchdog must not
        // finish the ticket from its terminal status; the deadline still
        // bounds the resubmission.
        bool replaying = false;
    };

    __strong id<MTLDevice> device = nil;
    mutable std::atomic<uint64_t> deviceCurrentAllocatedBytes{0};
    mutable std::atomic<uint64_t> devicePeakAllocatedBytes{0};
    std::atomic<bool> healthy{true};
    mutable std::mutex healthMutex;
    std::string healthReason;
    mutable std::mutex gateMutex;
    uint64_t nextSequence = 0;
    std::deque<InFlight> inFlight;
    const double commandTimeoutSeconds_;
    bool stopping = false;
    // MetalBackend::setWaitInterrupt's predicate.
    std::function<bool()> waitInterrupt;
    // The newest sequence whose buffers were committed. A replay is allowed
    // only while it is the killed submission's own: anything committed later
    // already ran behind the killed buffer and may have consumed the state
    // it left half-written, which a re-commit cannot put right.
    uint64_t committedSequence = 0;
    // Submissions whose commit waits for a dropped command's replay to land:
    // their work orders after it on the queue exactly as it ordered after
    // the killed one, so they still read the state it restores.
    uint32_t pendingReplays = 0;
    std::condition_variable replayIdle;
    // Replays begun; BackendInstrumentation reports it.
    std::atomic<uint64_t> droppedCommandReplays{0};

    void sampleDeviceMemory() const noexcept {
        if (!device) return;
        uint64_t current = static_cast<uint64_t>(device.currentAllocatedSize);
        deviceCurrentAllocatedBytes.store(current, std::memory_order_relaxed);
        raisePeak(devicePeakAllocatedBytes, current);
    }

    [[noreturn]] void throwUnhealthy() const {
        std::lock_guard lock(healthMutex);
        throw MetalBackendError("Metal backend is unhealthy: " + healthReason);
    }

    void ensureHealthy() const {
        if (!healthy.load(std::memory_order_acquire)) throwUnhealthy();
    }

    void markUnhealthy(std::string reason) {
        {
            std::lock_guard lock(healthMutex);
            if (healthReason.empty()) healthReason = std::move(reason);
        }
        healthy.store(false, std::memory_order_release);
    }

    uint64_t beginSubmission(size_t dispatchCount, size_t maximumInFlight = 1) {
        ensureHealthy();
        std::lock_guard lock(gateMutex);
        if (stopping)
            throw MetalBackendError("Metal backend is stopping");
        if (inFlight.size() >= maximumInFlight) {
            throw MetalBackendError(
                "Metal backend already has an in-flight command");
        }
        const uint64_t sequence = ++nextSequence;
        InFlight entry;
        entry.sequence = sequence;
        entry.dispatchCount = dispatchCount;
        entry.deadlineSeconds = awakeSeconds() + commandTimeoutSeconds_;
        entry.watching = true;
        inFlight.push_back(std::move(entry));
        return sequence;
    }

    void commitSubmission(uint64_t sequence,
                          const std::vector<id<MTLCommandBuffer>> &leading,
                          id<MTLCommandBuffer> command,
                          std::function<void(id<MTLCommandBuffer>)> completion) {
        std::unique_lock lock(gateMutex);
        // A dropped command's replay lands first: this submission readied
        // while the killed one was still the newest on the queue, so it
        // must not overtake the resubmission and see the dropped work's
        // hole instead of its results.
        replayIdle.wait(lock, [this] { return pendingReplays == 0; });
        InFlight &entry = inFlightEntry(sequence);
        entry.command = command;
        entry.completion = std::move(completion);
        for (id<MTLCommandBuffer> earlier : leading) [earlier commit];
        [command commit];
        committedSequence = std::max(committedSequence, sequence);
    }

    // Commits the already-encoded prefix pieces of a host-step command while
    // its submission is still encoding the suffix. The host callback cannot
    // run before those pieces reach the queue, and the suffix must encode
    // asynchronously behind its release event rather than after the host
    // work. Taking the same replay gate keeps the pieces behind a pending
    // dropped-command replay, exactly as commitSubmission keeps whole
    // commands behind it.
    void commitHostPieces(uint64_t sequence,
                          const std::vector<id<MTLCommandBuffer>> &pieces) {
        std::unique_lock lock(gateMutex);
        replayIdle.wait(lock, [this] { return pendingReplays == 0; });
        (void)inFlightEntry(sequence);
        for (id<MTLCommandBuffer> piece : pieces) [piece commit];
        committedSequence = std::max(committedSequence, sequence);
    }

    // Whether beginReplay may adopt the killed submission: Started — the
    // replay owns the ticket's completion now; Busy — a replay of it is
    // already pending (a second terminal result of the same kill, from the
    // watchdog recovering what the driver's callback also delivered);
    // Refused — it cannot be resubmitted without breaking order.
    enum class ReplayStart : uint8_t { Started, Busy, Refused };

    // Adopts the submission for a dropped-command replay, or reports why it
    // cannot. A replay re-commits the same work ahead of everything that
    // commits later — allowed only while nothing later reached the queue
    // (committedSequence), since a submission that already ran behind the
    // killed buffer may have consumed the half-written state it left. A
    // submission begun but not yet committed instead waits at the gate in
    // commitSubmission and lands after the replay, reading the restored
    // state — the ordering it would have had anyway.
    [[nodiscard]] ReplayStart beginReplay(uint64_t sequence) {
        std::lock_guard lock(gateMutex);
        for (InFlight &entry : inFlight) {
            if (entry.sequence != sequence) continue;
            if (entry.replaying) return ReplayStart::Busy;
            // The Metal 4 path commits no serializable MTLCommandBuffer
            // sequence (queue4 commits are not implicitly ordered), so its
            // kills stay fatal; a dropped buffer without an entry or a
            // stopping backend has nothing left to replay into.
            if (stopping || entry.mtl4 || committedSequence != sequence)
                return ReplayStart::Refused;
            entry.replaying = true;
            // The rerun gets a fresh watch: the recorded command's terminal
            // status belongs to the killed buffer, and the replay's backoff
            // and re-encode ride this deadline until commitReplay replaces
            // it. The watchdog may have recovered the kill and stopped the
            // watch before the driver's own callback arrived; replaying
            // resumes it either way.
            entry.watching = true;
            entry.deadlineSeconds = awakeSeconds() + commandTimeoutSeconds_;
            ++pendingReplays;
            droppedCommandReplays.fetch_add(1, std::memory_order_relaxed);
            return ReplayStart::Started;
        }
        return ReplayStart::Refused;
    }

    // Lands a replay's buffers behind the killed command and ahead of every
    // submission the gate held, then frees the gate. The entry may be gone —
    // a ticket whose wait gave up releases its submission — and the work is
    // still committed: it recomputes only what the killed run would have.
    void commitReplay(uint64_t sequence,
                      const std::vector<id<MTLCommandBuffer>> &leading,
                      id<MTLCommandBuffer> command,
                      std::function<void(id<MTLCommandBuffer>)> completion) {
        std::lock_guard lock(gateMutex);
        for (InFlight &entry : inFlight) {
            if (entry.sequence != sequence) continue;
            entry.command = command;
            entry.completion = std::move(completion);
            entry.deadlineSeconds = awakeSeconds() + commandTimeoutSeconds_;
            entry.replaying = false;
            break;
        }
        for (id<MTLCommandBuffer> earlier : leading) [earlier commit];
        [command commit];
        if (pendingReplays && --pendingReplays == 0) replayIdle.notify_all();
    }

    // Frees the gate and the watch flag a replay held when its resubmission
    // is given up — a refused or failed re-encode never reaches
    // commitReplay.
    void endReplay(uint64_t sequence) noexcept {
        std::lock_guard lock(gateMutex);
        for (InFlight &entry : inFlight)
            if (entry.sequence == sequence) entry.replaying = false;
        if (pendingReplays && --pendingReplays == 0) replayIdle.notify_all();
    }

    // The MTL4 equivalent of commitSubmission: the caller commits on its
    // queue right after this registers the watch.
    void commitSubmission4(uint64_t sequence) {
        std::lock_guard lock(gateMutex);
        inFlightEntry(sequence).mtl4 = true;
    }

    void releaseSubmission(uint64_t sequence) noexcept {
        std::lock_guard lock(gateMutex);
        for (auto it = inFlight.begin(); it != inFlight.end(); ++it) {
            if (it->sequence == sequence) {
                inFlight.erase(it);
                return;
            }
        }
    }

    void completeSubmission(uint64_t sequence) noexcept {
        std::lock_guard lock(gateMutex);
        for (InFlight &entry : inFlight)
            if (entry.sequence == sequence) entry.watching = false;
    }

    // Runs the command watchdog. A terminal command whose callback is late
    // is completed here; one still running past its timeout marks the
    // backend unhealthy, and the answer is then true: the backend gave up on
    // that command.
    [[nodiscard]] bool commandAbandoned() noexcept {
        std::vector<std::pair<std::function<void(id<MTLCommandBuffer>)>,
                              id<MTLCommandBuffer>>>
            recovered;
        {
            std::lock_guard lock(gateMutex);
            const double now = awakeSeconds();
            bool expired = false;
            for (InFlight &entry : inFlight) {
                if (!entry.watching || now < entry.deadlineSeconds) continue;
                // A submission being replayed recorded the killed buffer,
                // whose terminal status must neither finish the ticket nor
                // read as progress; only a resubmission that never lands
                // (past its own deadline) still gives up.
                if (entry.replaying) {
                    markUnhealthy(
                        "Metal command replay timed out before resubmission");
                    return true;
                }
                expired = true;
                id<MTLCommandBuffer> command = entry.command;
                const auto status = command ? command.status
                                            : MTLCommandBufferStatusNotEnqueued;
                // Recover terminal results even if the driver has not
                // delivered its callback. Finish outside the gate: it takes
                // the ticket lock. The Metal 4 path publishes completion only
                // through its commit feedback, which has already run finish()
                // when it arrives, so a still-watching Metal 4 command always
                // counts as timed out.
                if (command && (status == MTLCommandBufferStatusCompleted ||
                                status == MTLCommandBufferStatusError)) {
                    entry.watching = false;
                    recovered.emplace_back(entry.completion, command);
                } else {
                    // Waits that must not throw run this too: the reason
                    // drops its details when they cannot be formatted.
                    std::string reason = "Metal command completion timed out";
                    try {
                        std::ostringstream message;
                        message << reason << " after " << commandTimeoutSeconds_
                                << " seconds (sequence=" << entry.sequence
                                << ", status="
                                << (command ? commandStatusName(status)
                                            : (entry.mtl4 ? "mtl4" : "unavailable"))
                                << ", dispatches=" << entry.dispatchCount << ')';
                        reason = message.str();
                    } catch (const std::bad_alloc &) {
                    }
                    markUnhealthy(std::move(reason));
                    return true;
                }
            }
            if (!expired) return false;
        }
        for (auto &[complete, command] : recovered)
            if (complete) complete(command);
        return false;
    }

    void checkCommandHealth() {
        static_cast<void>(commandAbandoned());
        ensureHealthy();
    }

    // True when the process is shutting down; the waiter decides whether
    // that gives its command up.
    [[nodiscard]] bool waitInterrupted() const noexcept {
        return waitInterrupt && waitInterrupt();
    }

    [[nodiscard]] bool hasActiveSubmission() const noexcept {
        std::lock_guard lock(gateMutex);
        return !inFlight.empty();
    }

private:
    InFlight &inFlightEntry(uint64_t sequence) {
        for (InFlight &entry : inFlight)
            if (entry.sequence == sequence) return entry;
        throw MetalBackendError("Metal submission sequence is not in flight");
    }
};

// RICHENGINE_OP_TIMINGS: merges one dispatch's measured GPU seconds into
// the per-pipeline table (MetalEncode.mm).
void recordOpTiming(const std::string &name, double gpuSeconds);

#if RICHENGINE_MTL4_AVAILABLE
// What a Metal 4 command split at event steps shares across its commits:
// commit feedback is per commit and covers only that commit's buffers, so
// every piece reports its GPU start and its error here, and the final
// commit's finishCommand4 reports the whole command — the same aggregate
// finishCommand reads off its leading buffers.
struct SplitFeedback4 {
    std::atomic<double> gpuStart{std::numeric_limits<double>::infinity()};
    std::mutex mutex;
    __strong NSError *error = nil;
    // Each commit's GPU span, for the per-buffer longest and median
    // finishCommand reads off its leading buffers.
    std::vector<double> durations;

    // Merges one commit's feedback: the earliest start and the first
    // error win, matching the leading-buffers scan of finishCommand.
    void record(id<MTL4CommitFeedback> feedback) {
        const double start = feedback.GPUStartTime;
        double current = gpuStart.load(std::memory_order_relaxed);
        while (start < current &&
               !gpuStart.compare_exchange_weak(current, start,
                                               std::memory_order_relaxed)) {}
        const double duration = feedback.GPUEndTime - start;
        std::lock_guard lock(mutex);
        if (NSError *failure = feedback.error; failure && !error) error = failure;
        durations.push_back(duration);
    }
};
#endif

// Defined after MetalBackend::Impl, whose prepared-dispatch and span types
// it snapshots (MetalEncode.mm makes the plan when a command is committed).
struct CommandReplay;

struct CommandTicket::State {
    std::shared_ptr<BackendAsyncState> backend;
    std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
    CommandCompletion completion;
    mutable std::mutex mutex;
    std::condition_variable condition;
    uint64_t sequence = 0;
    CommandTiming timing;
    AwakeClock::time_point wallStart;
    // Command buffers committed before the last one, split at event signals.
    std::vector<id<MTLCommandBuffer>> leadingCommands;
    // The run as it was submitted, kept while the command may still be
    // asked back from a display kill (MetalEncode.mm encodeSubmission):
    // dispatches with every caller-owned pointer copied, event steps, spans
    // and bound allocations, and the encode decisions of the first commit.
    // Null when a replay cannot be ordered safely — while the Metal 4 path
    // is enabled, under dispatch profiling, or with
    // RICHENGINE_DROP_REPLAY_OFF.
    std::shared_ptr<CommandReplay> replay;
    // Resubmissions still allowed after a dropped buffer; the ticket
    // completes with the last try's result.
    uint32_t replaysLeft = kDroppedCommandRetries;
    // The delayed retry locks this to reach the state: the completion
    // handlers keep it strong, the scheduling block must not.
    std::weak_ptr<State> self;
#if RICHENGINE_MTL4_AVAILABLE
    // Set by commit4 while event steps split the command into several
    // commits: the leading commits' starts and errors land here for the
    // final commit's finishCommand4.
    std::shared_ptr<SplitFeedback4> split4;
#endif
    std::string error;
    // Host-step accounting, under mutex. The final GPU completion necessarily
    // happens after the host release event, so these writes are already done
    // when finish() merges them into the ticket result.
    std::string hostError;
    double hostWorkSeconds = 0.0;
    bool completed = false;
    bool released = false;

    void recordHostStep(double workSeconds, std::string failure) {
        std::lock_guard lock(mutex);
        hostWorkSeconds += workSeconds;
        if (!failure.empty() && hostError.empty())
            hostError = std::move(failure);
    }

    // Both defined in MetalEncode.mm, where the encode they reschedule
    // lives: scheduleReplay queues the rerun after the attempt's backoff,
    // replayEncode encodes and commits the plan on the replay queue.
    void scheduleReplay() noexcept;
    void replayEncode() noexcept;

    void finishCommand(id<MTLCommandBuffer> command) {
        auto wallEnd = AwakeClock::now();
        CommandTiming timing;
        const double gpuStart = leadingCommands.empty()
            ? command.GPUStartTime : leadingCommands.front().GPUStartTime;
        timing.gpuSeconds = command.GPUEndTime - gpuStart;
        if (!std::isfinite(timing.gpuSeconds) || timing.gpuSeconds < 0.0) {
            timing.gpuSeconds = 0.0;
        }
        timing.wallSeconds =
            std::chrono::duration<double>(wallEnd - wallStart).count();
        if (!leadingCommands.empty()) {
            std::vector<double> buffers;
            for (id<MTLCommandBuffer> buffer : leadingCommands) {
                buffers.push_back(buffer.GPUEndTime - buffer.GPUStartTime);
            }
            buffers.push_back(command.GPUEndTime - command.GPUStartTime);
            std::ranges::nth_element(buffers, buffers.begin() + buffers.size() / 2);
            timing.medianBufferSeconds = buffers[buffers.size() / 2];
            timing.longestBufferSeconds = std::ranges::max(buffers);
        }

        // RICHENGINE_METAL_GPU_TIMELINE=1: one line per command-buffer piece.
        // Metal's GPU timestamps and AwakeClock are both mach-uptime based, so
        // these lines join PackedExpertStore's SSD and Qwen4Exp's host-stage
        // microsecond timelines without a calibration constant.
        static const bool gpuTimeline = envFlag("RICHENGINE_METAL_GPU_TIMELINE");
        if (gpuTimeline) {
            const auto micros = [](double seconds) -> uint64_t {
                return seconds > 0.0 && std::isfinite(seconds)
                           ? static_cast<uint64_t>(std::llround(seconds * 1e6))
                           : 0;
            };
            const uint64_t hostUs = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    wallEnd.time_since_epoch()).count());
            std::vector<id<MTLCommandBuffer>> pieces = leadingCommands;
            pieces.push_back(command);
            for (size_t part = 0; part < pieces.size(); ++part) {
                id<MTLCommandBuffer> piece = pieces[part];
                const uint64_t start = micros(piece.GPUStartTime);
                const uint64_t end = micros(piece.GPUEndTime);
                const char *label = piece.label ? piece.label.UTF8String : "";
                fprintf(stderr,
                        "metal-gpu-buffer seq=%llu part=%zu/%zu start-us=%llu "
                        "end-us=%llu dur-us=%llu host-complete-us=%llu label=%s\n",
                        static_cast<unsigned long long>(sequence), part,
                        pieces.size(), static_cast<unsigned long long>(start),
                        static_cast<unsigned long long>(end),
                        static_cast<unsigned long long>(end > start ? end - start : 0),
                        static_cast<unsigned long long>(hostUs), label);
            }
        }

        std::string error;
        // The first buffer that failed names the error: the buffers after a
        // failed one still run, as its signal is delivered (EventStep).
        id<MTLCommandBuffer> failed =
            command.status != MTLCommandBufferStatusCompleted ? command : nil;
        for (id<MTLCommandBuffer> earlier : leadingCommands) {
            if (earlier.status == MTLCommandBufferStatusError) {
                failed = earlier;
                break;
            }
        }
        if (failed) {
            std::ostringstream message;
            message << "Metal command " << sequence << " failed";
            if (failed.error) {
                message << ": " << errorDescription(failed.error);
            }
            error = message.str();
            // macOS kills an in-flight buffer for the display without the
            // work being at fault (droppedForInteractivity): encode and
            // commit the same command again instead of going unhealthy. A
            // replay is refused when order can no longer be guaranteed —
            // a later submission already committed behind the killed buffer
            // may have read the state it left half-written — and the
            // failure stays fatal exactly as before, as it does once the
            // retries are spent.
            if (replaysLeft && replay &&
                droppedForInteractivity(failed.error)) {
                switch (backend->beginReplay(sequence)) {
                case BackendAsyncState::ReplayStart::Started:
                    --replaysLeft;
                    scheduleReplay();
                    return;
                case BackendAsyncState::ReplayStart::Busy:
                    // A second terminal result of the same kill; the
                    // pending replay finishes this ticket.
                    return;
                case BackendAsyncState::ReplayStart::Refused:
                    break;
                }
            }
        }

        finish(timing, std::move(error));
    }

#if RICHENGINE_MTL4_AVAILABLE
    // The Metal 4 commit feedback carries the same terminal state the Metal 3
    // completed handler reads off its command buffer.
    void finishCommand4(id<MTL4CommitFeedback> feedback) {
        auto wallEnd = AwakeClock::now();
        CommandTiming timing;
        double gpuStart = feedback.GPUStartTime;
        NSError *failure = feedback.error;
        // A command split at event steps committed once per piece: the
        // leading commits report through split4, which completes what
        // this commit's own feedback covers — the whole command's start
        // and its first error, like finishCommand's leading-buffers scan.
        std::vector<double> buffers;
        if (split4) {
            const double earlier =
                split4->gpuStart.load(std::memory_order_relaxed);
            if (earlier < gpuStart) gpuStart = earlier;
            std::lock_guard lock(split4->mutex);
            if (split4->error) failure = split4->error;
            buffers = split4->durations;
        }
        timing.gpuSeconds = feedback.GPUEndTime - gpuStart;
        if (!std::isfinite(timing.gpuSeconds) || timing.gpuSeconds < 0.0) {
            timing.gpuSeconds = 0.0;
        }
        timing.wallSeconds =
            std::chrono::duration<double>(wallEnd - wallStart).count();
        if (split4) {
            buffers.push_back(feedback.GPUEndTime - feedback.GPUStartTime);
            std::ranges::nth_element(buffers, buffers.begin() + buffers.size() / 2);
            timing.medianBufferSeconds = buffers[buffers.size() / 2];
            timing.longestBufferSeconds = std::ranges::max(buffers);
        }

        std::string error;
        if (failure) {
            std::ostringstream message;
            message << "Metal command " << sequence << " failed: "
                    << errorDescription(failure);
            error = message.str();
        }

        finish(timing, std::move(error));
    }
#endif

    void finish(CommandTiming result, std::string failure) {
        CommandCompletion notify;
        {
            std::lock_guard lock(mutex);
            // Host recovery, late callbacks, and discarded commands all share
            // this completion path; only the first result may publish or notify.
            if (completed) return;
            result.hostSeconds = hostWorkSeconds;
            if (!hostError.empty()) {
                if (failure.empty()) failure = hostError;
                else failure += "; host step failed: " + hostError;
            }
            backend->completeSubmission(sequence);
            if (!failure.empty()) backend->markUnhealthy(failure);
            timing = result;
            error = std::move(failure);
            completed = true;
            notify = completion;
            // A terminal result has no retry left to encode. Drop the replay
            // plan here: its copied bindings otherwise keep the command's
            // allocations alive until the driver callback returns, even after
            // the consumer released the ticket.
            replay.reset();
        }
        if (notify) {
            try {
                notify();
            } catch (...) {
                backend->markUnhealthy(
                    "Metal completion callback threw an exception");
            }
        }
        condition.notify_all();
    }

    void release() noexcept {
        bool shouldRelease = false;
        {
            std::lock_guard lock(mutex);
            if (!released) {
                released = true;
                retainedAllocations.clear();
                shouldRelease = true;
            }
        }
        if (shouldRelease && backend) {
            // Refresh the cached device telemetry, which status reports, on
            // the consuming thread after GPU completion; admission samples
            // its own (refreshMemoryStats).
            if (backend->healthy.load(std::memory_order_acquire))
                backend->sampleDeviceMemory();
            backend->releaseSubmission(sequence);
        }
    }

    // Waits for the command in kTicketWaitSlice slices. Between them, outside
    // `mutex` (the watchdog may finish this ticket through finishCommand), it
    // asks the backend whether to stop, and with honorShutdown also whether
    // the process is shutting down. False when the backend gave up on a
    // command that never completed: the GPU may still use the retained
    // allocations, which the command's completion handler keeps alive with
    // this state.
    [[nodiscard]] bool awaitCompletion(bool honorShutdown) noexcept {
        std::unique_lock lock(mutex);
        while (!condition.wait_until(lock, AwakeClock::now() + kTicketWaitSlice,
                                     [this] { return completed; })) {
            lock.unlock();
            const bool abandoned = backend->commandAbandoned();
            const bool interrupted =
                !abandoned && honorShutdown && backend->waitInterrupted();
            lock.lock();
            if (completed) break;
            // A shutdown gives the command up only here, where the lock shows
            // it unfinished: one that completed meanwhile leaves the backend
            // healthy.
            if (interrupted) backend->markUnhealthy(shutdownReason());
            if (abandoned || interrupted) return false;
        }
        return true;
    }

    // Why the backend is unhealthy once a shutdown gave this command up.
    [[nodiscard]] std::string shutdownReason() const noexcept {
        std::string reason = "shutdown requested while waiting for a Metal command";
        try {
            reason = "shutdown requested while waiting for Metal command " +
                     std::to_string(sequence);
        } catch (const std::bad_alloc &) {
        }
        return reason;
    }

    // An abandoned command keeps its allocations until its completion
    // handler lets go of this state; the unhealthy backend admits no more.
    // A shutdown does not give up this wait: teardown waits for the command,
    // as long as the watchdog lets it.
    void abandon() noexcept {
        if (awaitCompletion(false)) release();
    }
};

struct MetalBackend::Impl {

    struct BakedSpan;
    struct GpuSpan;

    // One dispatch of a command, validated and resolved to its pipeline.
    struct PreparedDispatch {
        const ComputeDispatch *source = nullptr;
        MTLSize groups{};
        MTLSize threads{};
        uint64_t threadCount = 0;
        // The argument table entries its buffers take, one bit each.
        uint32_t bufferIndices = 0;
        __strong id<MTLComputePipelineState> pipeline = nil;
        // When this dispatch opens a replayable span, the baked indirect
        // command buffer covering it; commit() skips the span's dispatches.
        const BakedSpan *span = nullptr;
        // When this dispatch opens a GPU-encoded span, the span whose ICB
        // the gpu_encode kernel fills; commit() skips the run likewise.
        const GpuSpan *gpuSpan = nullptr;
    };

    // A baked indirect command buffer replaying one CommandGraph baked span,
    // plus the snapshot of the run it was baked from. Submission replays the
    // span only while the run still matches the snapshot field for field;
    // drift re-bakes. Indirect commands bind no bytes, so every parameter
    // payload of the run is staged in paramsAllocation, 256-byte aligned —
    // matching covers the payload's index and size but never its contents,
    // which a replay restages (the gpu span contract).
    struct BakedSpan {
        struct BufferSnapshot {
            // Weak so a cached span never keeps a dropped buffer's memory:
            // every replay binds only buffers already retained by the
            // in-flight ticket, validated identical to the snapshot.
            std::weak_ptr<MetalAllocation> allocation;
            // The MTLBuffer bound at bake time: memory released or restored
            // since then mismatches and re-bakes. Weak so the snapshot never
            // keeps released memory alive.
            __weak id<MTLBuffer> object = nil;
            uint64_t offsetBytes = 0;
            uint64_t lengthBytes = 0;
        };
        struct BytesSnapshot {
            uint32_t index = 0;
            // Unused: payload contents never take part in matching — every
            // bytes binding restages into paramsAllocation on replay.
            std::vector<std::byte> data;
            // The payload's staged copy inside paramsAllocation, which a
            // replay rewrites on every submission.
            uint64_t paramsOffset = 0;
            uint64_t sizeBytes = 0;
        };
        struct DispatchSnapshot {
            std::string pipelineName;
            DispatchSize threadgroups{};
            DispatchSize threadsPerThreadgroup{};
            // Kept for snapshot fidelity: payload contents never take part
            // in matching — every bytes binding restages on replay
            // (ComputeDispatch::patchableBytes).
            bool patchableBytes = false;
            std::vector<uint32_t> bufferIndices;
            std::vector<BufferSnapshot> buffers;
            std::vector<BytesSnapshot> bytes;
        };
        // Two banks, selected by submission parity: a replay may run while
        // the previous command is still reading its parameter arena, so each
        // bank has its own arena and its own ICB binding it. Bank 1 is built
        // on first use — a backend that never overlaps never pays for it.
        mutable __strong id<MTLIndirectCommandBuffer> icb[2] = {nil, nil};
        mutable std::shared_ptr<MetalAllocation> paramsAllocation[2];
        // The run's staged payload bytes, so a bank built later can size and
        // fill its arena from the snapshot alone.
        uint64_t paramsBytes = 0;
        // The highest buffer index any command binds plus one.
        uint32_t maxBindCount = 0;
        // The barrier each command needs, from the run's byte ranges.
        std::vector<uint8_t> barrierPlan;
        std::vector<DispatchSnapshot> dispatches;
        // The distinct buffers the span binds: the encoder declares their
        // usage at replay so its hazard tracking sees the span's accesses.
        std::vector<__weak id<MTLBuffer>> usedBuffers;
        uint64_t touched = 0;
    };

    // A GPU-encoded indirect command buffer covering one gpu span's run
    // (CommandGraph::beginGpuSpan): dispatches that cannot replay from a
    // host-baked ICB still ride one — the gpu_encode kernel writes the
    // commands on device from staged descriptors (kernels/shared/
    // gpu_dispatch.metal). Descriptors bind the run's buffer addresses and
    // a staged-parameter arena, so a matching submission reuses the whole
    // span while only the bytes payloads are restaged.
    struct GpuSpan {
        mutable __strong id<MTLIndirectCommandBuffer> icb[2] = {nil, nil};
        // The gpu_encode kernel's argument buffer (the ICB object plus the
        // run's indirect-capable pipeline table).
        mutable std::shared_ptr<MetalAllocation> argsAllocation[2];
        // The descriptor table the encoder reads; its header holds the run's
        // command count (abi/GpuDispatch.h).
        mutable std::shared_ptr<MetalAllocation> descAllocation[2];
        // The bytes payloads every descriptor binds by address, restaged
        // per submission like a baked span's patchable arena.
        mutable std::shared_ptr<MetalAllocation> paramsAllocation[2];
        uint64_t paramsBytes = 0;
        uint32_t maxBindCount = 0;
        std::vector<std::pair<std::string, uint32_t>> pipelineTable;
        std::vector<uint32_t> dispatchPipelines;
        std::vector<BakedSpan::DispatchSnapshot> dispatches;
        // The distinct buffers the span binds, including the parameter
        // arena: the encoder declares their usage at replay.
        std::vector<__weak id<MTLBuffer>> usedBuffers;
        uint64_t touched = 0;
        // The ICB's commands were written: gpu_encode's output derives only
        // from the descriptor table, which gpuSpanMatches holds static for
        // the span's lifetime, so replays after the first skip the encode
        // pass — the byte payloads it binds restage into the params arena
        // without touching a command.
        mutable bool encoded[2] = {false, false};
    };

    // A command as submission encodes it: its dispatches and every
    // allocation they bind, which its ticket retains.
    struct PreparedCommand {
        std::vector<PreparedDispatch> ownedDispatches;
        std::span<const PreparedDispatch> dispatches;
        const std::vector<uint8_t> *barrierPlan = nullptr;
        std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
        // Keeps the spans dispatches[].span points at alive: the baked
        // cache may evict one while a prepared command still names it.
        std::vector<std::shared_ptr<const BakedSpan>> spanRefs;
        // The same for dispatches[].gpuSpan (gpuSpans, the GPU-encoded
        // span cache below).
        std::vector<std::shared_ptr<const GpuSpan>> gpuSpanRefs;
    };

    // A command's shape as last submitted, validated field-for-field like a
    // baked span: on a match the prepared command is reused — pipelines,
    // geometries and resolved spans — and only the new run's views and
    // payloads are read at encode, so validation, pipeline lookup, the
    // retained-set build and per-span resolution all skip. Patchable
    // payloads never take part in the match.
    struct CachedCommand {
        using BufferSnapshot = BakedSpan::BufferSnapshot;
        struct BytesSnapshot {
            uint32_t index = 0;
            uint64_t sizeBytes = 0;
            // Unused: payload contents never take part in matching — a
            // span's replay restages them, a direct dispatch binds its own.
            std::vector<std::byte> data;
        };
        struct DispatchSnapshot {
            std::string pipelineName;
            DispatchSize threadgroups{};
            DispatchSize threadsPerThreadgroup{};
            bool bakeable = false;
            bool patchableBytes = false;
            bool gpuSpan = false;
            // Indirect dispatch parameter views (ComputeDispatch): empty
            // snapshots mean the dispatch encodes literal values.
            BufferSnapshot indirectGrid;
            BufferSnapshot indirectRange;
            std::vector<uint32_t> bufferIndices;
            std::vector<BufferSnapshot> buffers;
            std::vector<BytesSnapshot> bytes;
        };
        std::vector<DispatchSnapshot> dispatches;
        // The prepared form to reuse; its source pointers are rebound to
        // the new run on every hit.
        std::vector<PreparedDispatch> prepared;
        // The retained set of the snapshotted run: a hit's bindings proved
        // identical to the snapshot's, so its retained allocations are the
        // same and the per-binding walk skips. Weak like the buffer
        // snapshots — a cached shape must not pin its run's buffers, or
        // every held alternate keeps transient workspaces alive past their
        // views and the accounting reads the pile as unclassified growth.
        std::vector<std::weak_ptr<MetalAllocation>> retainedAllocations;
        std::vector<uint8_t> barrierPlan;
        std::vector<std::shared_ptr<const BakedSpan>> spanRefs;
        std::vector<std::shared_ptr<const GpuSpan>> gpuSpanRefs;
        uint64_t touched = 0;
    };

    std::function<void()> operationGuard;

    // Always present, whatever the translation unit's instrumentation flag:
    // the instrumented and plain objects that share an Impl must agree on
    // its layout.
    bool dispatchProfiling = false;
    std::vector<DispatchTiming> dispatchProfile;
    std::function<void(uint64_t)> bufferAdmission;
    __strong id<MTLDevice> device = nil;
    __strong id<MTLCommandQueue> queue = nil;
    // Runs the notify() callbacks of the backend's shared events, on a
    // serial dispatch queue.
    __strong MTLSharedEventListener *eventListener = nil;
#if RICHENGINE_MTL4_AVAILABLE
    // The Metal 4 submission path, used only while mtl4Enabled() opted in.
    // The submit-ahead ring keeps two commands in flight, so the allocator
    // and the staging buffer the host writes come in two banks selected by
    // submission parity; the argument table snapshots at each dispatch and
    // is shared.
    __strong id<MTL4CommandQueue> queue4 = nil;
    __strong id<MTL4CommandAllocator> allocator4[2] = {nil, nil};
    __strong id<MTL4ArgumentTable> argumentTable4 = nil;
    // The Metal 4 compiler, created on first use: stitched pipelines and the
    // |opt: name flags are the MTL4 compiler pathway's clients.
    __strong id<MTL4Compiler> compiler4 = nil;
    // MTL4ArgumentTable binds GPU addresses and has no setBytes equivalent:
    // every BytesBinding payload is staged here, 256-byte aligned, and bound
    // as an address into this buffer. Grown to a submission's total.
    std::shared_ptr<MetalAllocation> staging4[2];
    // RICHENGINE_OP_TIMINGS on Metal 4: a timestamp pair brackets each
    // encoded unit of a submission and resolves in the final commit's
    // feedback. Banked like the allocator: a submission's heap is resolved
    // before the bank's next reuse. Grown to 2 entries per dispatch.
    __strong id<MTL4CounterHeap> counterHeap4[2] = {nil, nil};
    NSUInteger counterHeap4Count[2] = {0, 0};
    // The Metal 4 compiler, created on first use: stitched pipelines and
    // the |opt: name flags are the MTL4 compiler pathway's clients. The
    // pipeline batch's workers reach it through here, so the lazy create
    // takes pipelineCreateMutex.
    id<MTL4Compiler> ensureCompiler4() {
        std::lock_guard lock(pipelineCreateMutex);
        if (!compiler4) {
            NSError *error = nil;
            compiler4 = [device newCompilerWithDescriptor:
                            [MTL4CompilerDescriptor new]
                                        error:&error];
            if (!compiler4)
                throw MetalBackendError(
                    "unable to create a Metal 4 compiler: " +
                    errorDescription(error));
        }
        return compiler4;
    }
#endif
    // Allocations hold it weakly: they may outlive the backend.
    std::shared_ptr<Residency> residency;
    __strong id<MTLLibrary> library = nil;
    // Looked up for every dispatch when its command is prepared, which the
    // GPU may be waiting for; a hit allocates nothing. Used only by the
    // submitting thread.
    PipelineCache pipelines;
    // Baked indirect-command spans of earlier submissions, keyed by the
    // run's position, length and first pipeline. Four alternates per key
    // keep interleaved graph shapes — parities alternate their bindings —
    // from re-baking each other every step.
    std::unordered_map<std::string,
                       std::vector<std::shared_ptr<BakedSpan>>>
        bakedSpans;
    // GPU-encoded spans of earlier submissions, keyed like bakedSpans.
    std::unordered_map<std::string, std::vector<std::shared_ptr<GpuSpan>>>
        gpuSpans;
    // Prepared commands of earlier submissions, keyed by a fingerprint of
    // the dispatch count and the run's first and last pipeline; alternates
    // per key as the spans. The fingerprint only buckets — commandMatches
    // still validates field-for-field, so a collision costs a scan, never
    // a wrong reuse.
    std::unordered_map<uint64_t,
                       std::vector<std::unique_ptr<CachedCommand>>>
        preparedCache;
    uint64_t bakedClock = 0;
    // The baked-span bank the last submission used. A replay while that
    // command is still in flight takes the other bank, so bank 1 exists only
    // once something overlaps; with nothing in flight the bank is reused.
    uint32_t lastSpanBank = 0;
    // Epoch counters stamping allocations once per pass: retained-set
    // dedupe and snapshot identity checks.
    uint64_t submitEpoch = 0;
    uint64_t matchEpoch = 0;
    // Pipelines baked spans bind: only an indirect-command-capable pipeline
    // (supportIndirectCommandBuffers) may be set on an indirect command.
    PipelineCache icbPipelines;
    // Stitched libraries behind stitched pipeline names, keyed by the hook
    // bindings that built them.
    std::unordered_map<std::string, id<MTLLibrary>,
                       PipelineNameHash, std::equal_to<>>
        stitchedLibraries;
    // The one write a pipeline creation makes off the submitting thread —
    // a stitched library's registration, the Metal 4 compiler's lazy
    // create — takes this; createPipelineBatch's workers compile without
    // it.
    std::mutex pipelineCreateMutex;

    DeviceCapabilities capabilities;
    std::shared_ptr<AllocationAccounting> accounting =
        std::make_shared<AllocationAccounting>();
    std::shared_ptr<BackendAsyncState> asyncState =
        std::make_shared<BackendAsyncState>(
            testConfig().commandTimeoutSeconds.value_or(kCommandTimeoutSeconds));

    void sampleDeviceMemory() const noexcept {
        asyncState->sampleDeviceMemory();
    }

    void ensureHealthy() const {
        asyncState->ensureHealthy();
    }

    void markUnhealthy(std::string reason) {
        asyncState->markUnhealthy(std::move(reason));
    }

    id<MTLBuffer> newBuffer(uint64_t bytes, BufferStorage storage,
                            NSString *label);

    // One small Shared span arena, taken from the backend's size-class pool
    // when a detached span left one there. MetalEncode.mm defines it.
    std::shared_ptr<MetalAllocation>
    allocateSpanBuffer(uint64_t bytes, NSString *label);

    // allocateBuffer/restoreMemory's allocation path: identical to
    // newBuffer() while RICHENGINE_HEAP_ARENA is off; with it on, buffers
    // in the eligible size range are suballocated from a placement heap
    // (HeapArena.hpp) so transient scratch aliases physical pages, and
    // `placement` reports the range for MetalAllocation's free-list
    // return. Always writes `placement` — empty when the buffer is a
    // direct device allocation. newBuffer() itself stays heap-free: the
    // span arenas and staging buffers MetalEncode.mm allocates through it
    // are long-lived and report no placement.
    id<MTLBuffer> newBufferPlaced(uint64_t bytes, BufferStorage storage,
                                  NSString *label,
                                  HeapArena::Placement *placement);

    // The lazily created heap arena for a buffer's class — heapArenas[0]
    // Private, [1] Shared, [2] Shared write-combined for large
    // read-mostly buffers (RICHENGINE_HEAP_ARENA_WC). Defined in
    // MetalArena.mm.
    std::shared_ptr<HeapArena> heapArenaFor(BufferStorage storage,
                                            uint64_t bytes);

    // Heap arenas by class, created on first use. Arena construction
    // cannot fail — heaps are created lazily inside allocate() — so a
    // non-null entry always serves or falls back per allocation.
    std::shared_ptr<HeapArena> heapArenas[3];

    // Backend-local free lists for detached span arenas. Allocations hold it
    // too, so one that outlives the backend can still release normally.
    std::shared_ptr<SpanBufferPool> spanBufferPool =
        std::make_shared<SpanBufferPool>();


    // The base allocation of a buffer, which must be a whole buffer of this
    // backend.
    MetalAllocation &baseAllocation(const MetalBuffer &buffer) const;


    id<MTLComputePipelineState> pipeline(std::string_view name);


    id<MTLComputePipelineState> newPipeline(std::string_view name);


    // Pipeline-name grammar beyond the plain function name: call-site
    // stitching (`entry[hook=impl:arity,...]`) and Metal 4 compiler pipeline
    // options (`entry|persistent,fp=weak,...`). See MetalEncode.mm.
    id<MTLComputePipelineState> newSpecializedPipeline(std::string_view name);


    // The pipeline a baked indirect command binds: the same function as
    // pipeline(), created with indirect command buffer support, which the
    // default pipeline object does not carry.
    id<MTLComputePipelineState> indirectPipeline(std::string_view name);


    // pipeline()'s and indirectPipeline()'s creation halves, cache-free:
    // a plain function's pipeline or the stitched/optioned one the name's
    // extended grammar selects, and the indirect-command-capable variant.
    // createPipelineBatch's workers run them concurrently: each reads the
    // device and the library and writes only under pipelineCreateMutex.
    id<MTLComputePipelineState> createDispatchPipeline(std::string_view name);


    id<MTLComputePipelineState> createIndirectPipeline(std::string_view name);


    // Creates the pipelines of `names` the `cache` lacks — each once, in
    // the order given — kPipelinesCreatedAtOnce at a time, caches each
    // creation and throws the first failure in name order. `indirect`
    // selects indirectPipeline()'s pipelines over pipeline()'s. Only this
    // thread touches `cache`: a worker creates a pipeline state and
    // nothing else.
    void createPipelineBatch(PipelineCache &cache, bool indirect,
                             std::span<const std::string_view> names);


    // The escape hatch: baked indirect dispatch is off entirely.
    [[nodiscard]] static bool icbDisabled() noexcept;


    // The Metal 4 encoder is opt-in (RICHENGINE_MTL4=1) while it is benchmarked
    // against the Metal 3 path it mirrors.
    [[nodiscard]] static bool mtl4Enabled() noexcept;


    [[nodiscard]] bool useMtl4() const noexcept;


    // Proves a bound view's allocation identity once per allocation per
    // pass: a previous successful check's epoch stamp stands in for the
    // weak lock and object load below. The stamp must fail for released
    // memory so a later validation reports it — the nil check cannot tell
    // released from never-attached.
    [[nodiscard]] bool
    bindingIdentity(const std::weak_ptr<MetalAllocation> &saved,
                    __weak id<MTLBuffer> savedObject,
                    const MetalBuffer::Impl &view) noexcept;


    // Byte-for-byte identity of a run against a baked snapshot; the buffer
    // identity check catches released-and-restored memory the MetalBuffer
    // view metadata alone would miss.
    [[nodiscard]] bool
    snapshotMatches(const BakedSpan &span,
                    std::span<const ComputeDispatch> run) noexcept;


    // Bakes one validated run into an indirect command buffer. The commands
    // carry their pipeline and buffer objects directly (nothing is
    // inherited).
    std::shared_ptr<BakedSpan>
    bakeSpan(std::span<const ComputeDispatch> run);


    // The barrier each command of a span run needs, from the byte ranges it
    // binds: commit4's frontier rule, resolved once at bake time.
    static std::vector<uint8_t>
    spanBarrierPlan(std::span<const ComputeDispatch> run);


    // Builds one bank of a baked span: its parameter arena (staged from the
    // run's current payloads) and the indirect command buffer binding it.
    // Bank 0 is built by bakeSpan; bank 1 the first time a replay needs it,
    // which is the first submission that overlaps another.
    void encodeBank(const BakedSpan &span, uint32_t bank,
                    std::span<const ComputeDispatch> run);


    // Identity of a run against a gpu span's snapshot: same checks as
    // snapshotMatches except payload contents — every bytes payload is
    // restaged on replay, so contents never participate.
    [[nodiscard]] bool
    gpuSpanMatches(const GpuSpan &span,
                   std::span<const ComputeDispatch> run) noexcept;


    // Builds a gpu span for the run: the ICB, the gpu_encode kernel's
    // argument buffer (ICB + indirect-capable pipelines), the staged
    // descriptor table and the parameter arena. Returns nullptr when the
    // run exceeds the ABI's limits.
    std::shared_ptr<GpuSpan>
    bakeGpuSpan(std::span<const ComputeDispatch> run);


    // Finds a gpu span matching this run or bakes a new one; nullptr means
    // the run encodes directly.
    std::shared_ptr<const GpuSpan>
    resolveGpuSpan(size_t begin, std::span<const ComputeDispatch> run);


    // Builds one bank of a gpu span: its ICB, argument buffer, descriptor
    // table and parameter arena.
    void encodeGpuBank(const GpuSpan &span, uint32_t bank);

    // Rewrites a gpu span's staged parameters from the run's payloads —
    // every bytes binding, patchable or not, since the descriptors bind
    // the arena by address.
    static void stageGpuSpanParams(const GpuSpan &span,
                                   std::span<const PreparedDispatch> run,
                                   uint32_t bank);


    // The escape hatch: GPU-encoded spans are off unless
    // RICHENGINE_GPU_SPANS is set.
    [[nodiscard]] static bool gpuSpansEnabled() noexcept;


    // Rewrites a span's staged parameters from the run's current patchable
    // payloads: the indirect commands bind the parameter arena by address,
    // so the same commands replay with the new parameters. The arena is the
    // submission's parity bank, which the command two submissions back (the
    // one that used it) has finished reading.
    static void patchSpanParams(const BakedSpan &span,
                                std::span<const PreparedDispatch> run,
                                uint32_t bank);


    // Finds a baked span matching this run or bakes a new one. Returns
    // nullptr when the span cannot bake; the run then encodes directly.
    std::shared_ptr<const BakedSpan>
    resolveBakedSpan(size_t begin,
                     std::span<const ComputeDispatch> run);


    PreparedCommand prepare(std::span<const ComputeDispatch> dispatches);


    // Stamps every bound allocation into the submission's retained set,
    // once. Cheaper than sort-and-unique over the run's bindings.
    void retainBound(std::span<const ComputeDispatch> dispatches,
                     std::vector<std::shared_ptr<MetalAllocation>> &retained);


    // Whole-command identity of a run against a cached prepared command;
    // covers every field prepare() resolves — so a match implies every
    // baked span it references still matches its run too.
    [[nodiscard]] bool
    commandMatches(const CachedCommand &cached,
                   std::span<const ComputeDispatch> run) noexcept;


    // Snapshots a run the way commandMatches validates it.
    std::unique_ptr<CachedCommand>
    snapshotCommand(std::span<const ComputeDispatch> run,
                    PreparedCommand &command);


    // The escape hatch for the prepared-command cache only.
    [[nodiscard]] static bool preparedCacheDisabled() noexcept;


    // prepare(), or its cached equivalent when the run is field-for-field
    // identical to a recent submission: reuse skips validation, pipeline
    // lookups, the retained-set build and every baked-span resolution.
    PreparedCommand prepared(std::span<const ComputeDispatch> dispatches);


    // Encodes and commits prepared dispatches and the event steps between
    // them; the ticket retains `retained` until it is consumed. `origin` is
    // the prepared command the dispatches came from: its span references
    // join the ticket's replay plan, which a dropped command buffer is
    // resubmitted from (CommandReplay). Null under dispatch profiling,
    // which makes the command's tickets unreplayable.
    // Whether span replay leaves every event boundary visible: boundaries
    // strictly inside a replayed span would be skipped with its dispatches.
    static bool spanReplayCompatibleWithEvents(
        std::span<const PreparedDispatch> dispatches,
        std::span<const EventStep> events);

    CommandTicket commit(std::span<const PreparedDispatch> dispatches,
                         std::span<const EventStep> events,
                         std::vector<std::shared_ptr<MetalAllocation>> retained,
                         CommandCompletion completion,
                         const PreparedCommand *origin = nullptr);

    // --- Blit command groundwork (MetalArena.mm) ---------------------
    // One validated BlitOperation resolved to absolute offsets inside its
    // base MTLBuffer — what a blit encoder binds. `destination` is set for
    // both kinds; `source` only for Copy.
    struct PreparedBlit {
        BlitOperation::Kind kind = BlitOperation::Kind::Fill;
        std::shared_ptr<MetalAllocation> destination;
        uint64_t destinationOffset = 0;
        uint64_t length = 0;
        std::shared_ptr<MetalAllocation> source;
        uint64_t sourceOffset = 0;
        uint8_t fillValue = 0;
    };

    // A blit command as submission encodes it: its operations and every
    // allocation they touch, which its ticket retains.
    struct PreparedBlitCommand {
        std::vector<PreparedBlit> operations;
        std::vector<std::shared_ptr<MetalAllocation>> retainedAllocations;
    };

    // Resolves one blit view to its base allocation and the absolute
    // offset of `offset` inside it, checking the range stays inside the
    // view. Throws MetalBackendError on an empty, foreign, released or
    // out-of-range buffer.
    void blitRange(const MetalBuffer &view, uint64_t offset, uint64_t length,
                   const char *role,
                   std::shared_ptr<MetalAllocation> *allocation,
                   uint64_t *absoluteOffset);

    // Validates a blit command's operations the way prepare() validates
    // dispatches.
    PreparedBlitCommand prepareBlit(std::span<const BlitOperation> operations);

    // Encodes and commits prepared blit operations and the event steps
    // between them; the ticket retains `retained` until it is consumed.
    // Always the Metal 3 queue — MTL4 has no blit encoder — so while the
    // Metal 4 submission path is active a blit orders against compute
    // only through explicit EventStep shared events or host-side ticket
    // waits, never implicitly.
    CommandTicket commitBlit(std::span<const PreparedBlit> operations,
                             std::span<const EventStep> events,
                             std::vector<std::shared_ptr<MetalAllocation>>
                                 retained,
                             CommandCompletion completion);

    // What encodeSubmission needs beyond the dispatch list itself: the
    // queue, the ticket whose sequence the commit lands under, the encode
    // decisions commit() already made, and — for the Metal 4-style pieces
    // a replay cannot re-derive — the pieces captured at the first encode.
    // A replayed submission passes the plan's copies: the same flags and
    // bank, because a retry must not re-decide under changed overlap.
    struct EncodeRequest {
        __strong id<MTLCommandQueue> queue = nil;
        std::shared_ptr<Residency> residency;
        BackendAsyncState *asyncState = nullptr;
        CommandTicket::State *ticket = nullptr;
        std::span<const PreparedDispatch> dispatches;
        std::span<const EventStep> events;
        uint32_t spanBank = 0;
        bool replaySpans = false;
        bool replayGpuSpans = false;
        // RICHENGINE_OP_TIMINGS splits the command into one buffer per
        // encoded unit; a replay repeats that shape.
        bool opTimings = false;
        // The gpu_encode pipeline when a GPU span's ICB must be written:
        // the pipeline cache at the first encode, the plan's captured
        // object on a retry — the backend may already be gone.
        std::function<id<MTLComputePipelineState>()> gpuEncode;
        // Marks the backend unhealthy and throws when encoding cannot
        // begin; the replay's variant throws to its caller's catch.
        std::function<void(std::string)> fail;
        // The backend on the first encode (span banks bake through it);
        // null on a replay, whose banks the first encode already built.
        Impl *host = nullptr;
        // True on a resubmission: the commit goes through commitReplay —
        // which lands ahead of the submissions waiting at the gate —
        // instead of commitSubmission.
        bool replay = false;
    };

    // The encode-and-commit body of commit() and of a dropped command's
    // replay: dispatches and event steps into fresh command buffers on
    // request.queue, committed against the ticket's sequence. Defined in
    // MetalEncode.mm.
    static void encodeSubmission(const EncodeRequest &request);

    // Snapshots the run `dispatches` encodes so a dropped command buffer
    // can be resubmitted from it (CommandReplay). Built while the caller's
    // storage is still valid: a BytesBinding's data lives only until
    // submit() returns, and the prepared dispatch list belongs to the
    // prepared-command cache or the submission's frame.
    static std::shared_ptr<CommandReplay>
    makeReplayPlan(id<MTLCommandQueue> queue,
                   const std::shared_ptr<Residency> &residency,
                   std::span<const PreparedDispatch> dispatches,
                   std::span<const EventStep> events,
                   const PreparedCommand &origin,
                   const std::vector<std::shared_ptr<MetalAllocation>>
                       &retained,
                   uint32_t spanBank, bool replaySpans, bool replayGpuSpans,
                   bool opTimings);


#if RICHENGINE_MTL4_AVAILABLE
    static std::vector<uint8_t>
    computeBarrierPlan(std::span<const PreparedDispatch> dispatches,
                       bool replaySpans, bool replayGpuSpans);

    // The Metal 4 encoding of commit(): same prepared dispatches, same
    // event steps, same ticket contract, encoded through one reused
    // allocator and argument table and committed with a commit-feedback
    // handler in place of the completed handler. Event steps map to
    // queue-level signalEvent/waitForEvent between the split's commits.
    CommandTicket commit4(std::span<const PreparedDispatch> dispatches,
                          const std::vector<uint8_t> *cachedBarrierPlan,
                          std::span<const EventStep> events,
                          std::vector<std::shared_ptr<MetalAllocation>> retained,
                          CommandCompletion completion);

#endif

    // Commits every dispatch of the command as its own command and waits
    // for it, then hands back an already-completed ticket with the summed
    // timing, so callers observe the usual asynchronous contract. The flag
    // selecting it is unconditional, so the method is too.
    CommandTicket submitProfiled(const Command &command,
                                 CommandCompletion completion);
};

// The run a killed command buffer is resubmitted from
// (CommandTicket::State::replay, droppedForInteractivity). Snapshotted at
// commit time because the caller's data does not outlive submit():
// BytesBinding payloads are valid only until submit returns, and the
// prepared dispatch list belongs to the prepared-command cache or the
// submission's stack. The copies rebind the resolved dispatches' sources,
// so the replay's encode reads exactly what the first encode did — buffer
// views keep their allocations alive, spans their arenas, and the queue,
// residency set and gpu_encode pipeline are held so the replay outlives
// the backend itself.
struct CommandReplay {
    // Stable storage the copied BytesBindings point into; deque so the
    // pointers survive the dispatches vector's growth.
    std::deque<std::vector<std::byte>> payloads;
    std::vector<ComputeDispatch> dispatches;
    std::vector<MetalBackend::Impl::PreparedDispatch> prepared;
    std::vector<EventStep> events;
    std::vector<std::shared_ptr<const MetalBackend::Impl::BakedSpan>> spanRefs;
    std::vector<std::shared_ptr<const MetalBackend::Impl::GpuSpan>> gpuSpanRefs;
    std::vector<std::shared_ptr<MetalAllocation>> retained;
    std::shared_ptr<Residency> residency;
    __strong id<MTLCommandQueue> queue = nil;
    __strong id<MTLComputePipelineState> gpuEncodePipeline = nil;
    uint32_t spanBank = 0;
    bool replaySpans = false;
    bool replayGpuSpans = false;
    bool opTimings = false;
};

} // namespace richengine::metal
