#pragma once

// The routed experts of one packed MoE block, kept in their source file and
// read an expert at a time: a bounded host cache of expert slices, read on
// the engine's SSD readers (model::SsdReaders), which model::ExpertArena
// copies into its device slots. The production port of the staged qwen4
// reference's host side (runtime/qwen4/model/ExpertStore.cpp); the packed
// Q8_0 slabs need no repacking — an expert's plane slice in the file is
// already the byte range the expert kernels read, so a slice copies
// verbatim into a slot.
//
// A block's routed gate, up and down segments each hold `experts` experts
// of outputSize / experts rows: plane0, plane1 (none for Q8_0) and meta,
// each one contiguous file range per expert (the packed layout's
// expert-major slabs). The store knows the nine (projection, plane) regions
// of a block; stage() makes every region's slice of every requested expert
// CPU-resident and returns pointers into the cache, valid until the next
// stage() or prefetch() that evicts them — the arena copies them before
// either runs.
//
// A slice enters the cache only after the source file was checked unchanged
// after it was read (RowReader). A stage's failed read, a short file, or a
// source written since it was opened poisons the store: that stage and every
// later one throw PackedExpertError. A prefetch is a hint: a slice it fails
// to read is dropped, and the stage that needs it reads it again.

#include "model/SsdReaders.hpp"
#include "model/SparseRowStore.hpp" // RowReader, openRowReader
#include "ops/Weights.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace richengine::model {

class WeightSource;

class PackedExpertError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

// The nine (projection, plane) regions of a block's routed experts, in the
// kernels' order: gate, up, down, each plane0, plane1, meta. A plane a
// format does not have (Q8_0's plane1) is an empty region.
inline constexpr uint32_t kPackedExpertProjections = 3;
inline constexpr uint32_t kPackedExpertPlanes = 3;
inline constexpr uint32_t kPackedExpertRegions =
    kPackedExpertProjections * kPackedExpertPlanes;
inline constexpr uint32_t kPackedExpertRegionsMask =
    (uint32_t{1} << kPackedExpertRegions) - 1;

// One region's file range and per-expert slice: expert e's bytes are
// [offset + e * sliceBytes, offset + (e + 1) * sliceBytes).
struct PackedExpertRegion final {
  uint64_t offset = 0;     // absolute file offset of expert 0's slice
  uint64_t sliceBytes = 0; // bytes per expert, contiguous
  uint64_t regionBytes = 0;// experts * sliceBytes
  // Bytes between one expert's slice and the next's. Zero means the tightly
  // packed sliceBytes: regions whose slices interleave with others, like the
  // expert-major expert-stream sidecar spans, carry the whole span here.
  uint64_t expertStride = 0;
};

// The file offset of one expert's slice of a region.
inline uint64_t packedExpertSliceOffset(const PackedExpertRegion &region,
                                        uint32_t expert) {
  return region.offset +
         uint64_t{expert} *
             (region.expertStride ? region.expertStride : region.sliceBytes);
}

// A block's routed-expert file layout, derived from its three QuantizedSegments
// (gate, up, down routed) by packedExpertTable(): region (z * 3 + plane).
struct PackedExpertTable final {
  std::string name;
  uint32_t experts = 0;
  std::array<PackedExpertRegion, kPackedExpertRegions> regions{};
  // Bytes one expert occupies over all its regions.
  [[nodiscard]] uint64_t expertBytes() const noexcept;
  void validate() const;
};

// The table of a block whose routed segments are `gate`, `up`, `down`, each
// holding `experts` experts of QuantizedSegment::outputSize / experts rows.
// Throws std::invalid_argument when a segment is a float or its planes do
// not hold whole expert slices.
[[nodiscard]] PackedExpertTable
packedExpertTable(std::string name, const ops::QuantizedSegment &gate,
                  const ops::QuantizedSegment &up,
                  const ops::QuantizedSegment &down, uint32_t experts);

struct PackedExpertStoreOptions final {
  // The cache and working-memory reservation (committedBytes): the cached
  // slices with their index and recency links, plus read staging. Not a
  // bound on all host allocations.
  uint64_t cacheBytes = 0;
  // The readers its reads run on besides the calling thread: the engine's
  // one pool, which the other streamed weights and KV reads share.
  std::shared_ptr<SsdReaders> readers;
  // The most expert slices prefetches may have queued or in flight.
  uint32_t prefetchSlices = 0;
  // Reader-pool concurrency of one prefetch batch. Zero selects the
  // historical conservative eight-reader share.
  uint32_t prefetchReaders = 0;
};

// What a stage or prefetch was for, which its statistics are kept by.
enum class PackedExpertUse : uint8_t { Prefill, Decode };
inline constexpr uint32_t kPackedExpertUses = 2;

struct PackedExpertStageResult final {
  uint32_t uniqueExperts = 0; // experts staged: distinct ids
  uint32_t hitExperts = 0;    // of them, wholly cached
  uint32_t readExperts = 0;   // of them, with slices read from the source
  uint64_t nanoseconds = 0;
};

struct PackedExpertStats final {
  std::string table;
  uint64_t tableBytes = 0;   // experts * expertBytes
  uint64_t cacheBytes = 0;   // cache and working-memory reservation
  uint64_t cachedSlices = 0;
  uint64_t cachedBytes = 0;
  struct Use final {
    uint64_t stages = 0;
    uint64_t requestedExperts = 0;
    uint64_t uniqueExperts = 0;
    uint64_t hitExperts = 0;
    uint64_t readExperts = 0;
  };
  Use uses[kPackedExpertUses];
  uint64_t readBytes = 0;
  uint64_t readRetries = 0;
  uint64_t readErrors = 0;
  uint64_t evictions = 0;
  uint64_t prefetchRequestedExperts = 0;
  uint64_t prefetchReadExperts = 0;
  uint64_t prefetchDroppedExperts = 0;
  uint64_t prefetchRequestedBytes = 0;
  uint64_t prefetchReadBytes = 0;
  // Demand bytes copied or adopted from completed speculative reads. This is
  // the avoided exact-demand read traffic, not merely prefetched traffic.
  uint64_t prefetchUsefulBytes = 0;
  uint64_t prefetchUsefulSlices = 0;
  bool poisoned = false;
  std::string failure;
};

// expertIds.size() slices of a stage, one per requested id in order; slice
// r of expert i is regions[r]'s bytes.
using PackedExpertSlices =
    std::vector<std::array<const uint8_t *, kPackedExpertRegions>>;

// One slice of a background direct read. The destination must stay valid
// until the returned batch is finished or stopped; ExpertArena's device-slot
// readahead uses these for whole expert slices written straight into slots.
struct PackedExpertDirectSlice final {
  uint32_t expert = 0;
  uint32_t region = 0;
  std::span<uint8_t> destination;
  // Byte offset inside the expert's region slice. Zero with a whole-slice
  // destination is the legacy task; nonzero offsets let speculative reads use
  // upstream-sized pieces while keeping completion ownership exact.
  uint64_t sliceOffset = 0;
};

class PackedExpertStore final {
public:
  // Allocates the cache now. Throws std::invalid_argument when the table is
  // invalid, its regions end past the reader's file, the options name no
  // readers, or no expert fits in options.cacheBytes.
  PackedExpertStore(PackedExpertTable table, std::unique_ptr<RowReader> reader,
                    PackedExpertStoreOptions options);
  ~PackedExpertStore();
  PackedExpertStore(const PackedExpertStore &) = delete;
  PackedExpertStore &operator=(const PackedExpertStore &) = delete;

  [[nodiscard]] const PackedExpertTable &table() const noexcept;
  // Cache bytes plus the fixed working-memory reservation, at most
  // options.cacheBytes; not the store's measured allocation high-water mark.
  [[nodiscard]] uint64_t committedBytes() const noexcept;

  // Makes every region's slice of every distinct id of `ids` (any order,
  // repeats allowed) CPU-resident and returns slices[i][r] for ids[i]'s
  // region r, valid until the next stage() or prefetch(). Blocks until every
  // slice is in place. Throws PackedExpertError when a slice cannot be read
  // (and poisons the store) or an id is past the table, std::invalid_argument
  // on misuse. Stages are serialized.
  PackedExpertSlices stage(std::span<const uint32_t> ids, PackedExpertUse use,
                           PackedExpertStageResult *result = nullptr);

  // Reads every region's slice of every distinct id straight into the
  // destination `destination(expert, region)` returns, without touching the
  // host cache. The destination is called from reader threads and must be
  // thread-safe; its spans for distinct slices must not overlap. Blocks until
  // every read completes. Failure poisons the store exactly as stage() does.
  void readDirect(std::span<const uint32_t> ids, PackedExpertUse use,
                  const std::function<std::span<uint8_t>(uint32_t, uint32_t)>
                      &destination,
                  PackedExpertStageResult *result = nullptr);

  // readDirect with piece-granular omission: `needed(expert, region)` false
  // leaves that region's destination untouched. Byte-level staging adopters
  // use this to foreground-read only the pieces speculation had not already
  // completed. The source validation, ordering, failure and poisoning
  // contracts are exactly readDirect's.
  void readDirectRegions(
      std::span<const uint32_t> ids, PackedExpertUse use,
      const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
      const std::function<bool(uint32_t, uint32_t)> &needed,
      PackedExpertStageResult *result = nullptr);

  // Byte-range form used with speculative piece adoption. `needed(expert,
  // region, offset, bytes)` selects individual source ranges; omitted ranges
  // leave their destination bytes untouched. Completed host-cache and
  // prefetch slices still satisfy their ranges by memcpy, while truly missing
  // ranges enter the foreground batch as independent reads.
  void readDirectPieces(
      std::span<const uint32_t> ids, PackedExpertUse use,
      const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
      const std::function<bool(uint32_t, uint32_t, uint64_t, uint64_t)> &needed,
      uint64_t pieceBytes, PackedExpertStageResult *result = nullptr,
      std::function<void()> earlyComplete = nullptr);

  // Starts whole-slice direct reads in the readers' background queue. The
  // batch's failures belong to its caller: unlike readDirect(), a speculative
  // read that fails does not poison the store. The caller finishes or stops
  // the batch before the destinations die. Whole slices keep the readahead
  // publication granularity exact: a task either wrote its complete slice or
  // wrote none of it.
  [[nodiscard]] std::shared_ptr<SsdReaders::Batch> startDirectRead(
      std::span<const PackedExpertDirectSlice> slices, unsigned readers);
  void haltDirectRead(SsdReaders::Batch &batch);
  void resumeDirectRead(const std::shared_ptr<SsdReaders::Batch> &batch);
  void finishDirectRead(SsdReaders::Batch &batch);
  void stopDirectRead(SsdReaders::Batch &batch);
  // Throws when the source changed since it was opened. Direct-read adopters
  // check this once the batch completes; exact demand still performs its own
  // poisoning checks through readDirect().
  void checkSourceUnchanged();

  // Starts reading the slices of `ids` that are not cached into the cache,
  // in the background. Returns at once. Slices beyond the bound of queued
  // slices, and slices it fails to read, are dropped and counted. Ids past
  // the table are ignored (a prefetch is only a hint). A source written
  // since it was opened poisons the store, which the next stage reports.
  // `expectedEpoch`, when given, drops a prediction that demand has already
  // retired; this keeps stale cross-block hints from allocating cache memory
  // after their one-layer usefulness window closed.
  void prefetch(std::span<const uint32_t> ids,
                uint64_t expectedEpoch = UINT64_MAX);

  // The store's prefetch retirement epoch.
  [[nodiscard]] uint64_t prefetchEpoch() const noexcept;

  // Ends the current prediction window: untaken prefetch reads are halted,
  // taken ones finish, and every cached prefetch slice is dropped. Demand
  // reads copy cached slices out of the cache, so nothing here is needed by
  // a later exact stage. This is what bounds lookahead memory to the layers
  // whose predictions are still useful.
  void retirePrefetches();

  // Finishes the prefetches queued or in flight: tests wait for prefetched
  // slices so.
  void drainPrefetch();

  [[nodiscard]] PackedExpertStats stats() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  void readDirectImpl(
      std::span<const uint32_t> ids, PackedExpertUse use,
      const std::function<std::span<uint8_t>(uint32_t, uint32_t)> &destination,
      const std::function<bool(uint32_t, uint32_t)> &regionNeeded,
      const std::function<bool(uint32_t, uint32_t, uint64_t, uint64_t)>
          &pieceNeeded,
      uint64_t pieceBytes, PackedExpertStageResult *result,
      std::function<void()> earlyComplete = nullptr);
};

} // namespace richengine::model
