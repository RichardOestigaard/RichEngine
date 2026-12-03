#include "model/ane/DSparkMemory.hpp"

#include <stdexcept>
#include <utility>

namespace richengine::model::ane {

DSparkMemory::DSparkMemory(
    metal::MetalBackend &backend,
    std::shared_ptr<StateAllocationTracker> tracker,
    const DSparkGeometry &geometry)
    : tracker_(std::move(tracker)), geometry_(geometry) {
  if (!tracker_)
    throw std::invalid_argument("ANE DSpark allocation tracker is empty");
  requireDSparkGeometry(geometry_);
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const uint64_t rows = uint64_t{geometry_.lanes} * geometry_.queryRows;
  const uint64_t hiddenBytes = rows * geometry_.hiddenSize * 2;
  const uint64_t ropeBytes = rows * (geometry_.headDimension / 2) * 2;
  const uint64_t contextBytes =
      uint64_t{geometry_.lanes} * geometry_.ringModulus * 2;
  const uint64_t blockBytes = uint64_t{geometry_.lanes} * geometry_.queryRows *
                              geometry_.queryRows * 2;
  embedded_ = backend.allocateBuffer(hiddenBytes, metal::BufferStorage::Shared,
                                     "ane-dspark-embedded");
  ropeCos_ = backend.allocateBuffer(ropeBytes, metal::BufferStorage::Shared,
                                    "ane-dspark-rope-cos");
  ropeSin_ = backend.allocateBuffer(ropeBytes, metal::BufferStorage::Shared,
                                    "ane-dspark-rope-sin");
  contextMask_ = backend.allocateBuffer(
      contextBytes, metal::BufferStorage::Shared, "ane-dspark-context-mask");
  blockMask_ = backend.allocateBuffer(blockBytes, metal::BufferStorage::Shared,
                                      "ane-dspark-block-mask");
  finalHidden_ = backend.allocateBuffer(
      hiddenBytes, metal::BufferStorage::Shared, "ane-dspark-final-hidden");
  scalars_ = backend.allocateBuffer(256, metal::BufferStorage::Shared,
                                    "ane-dspark-scalars");
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DSparkMemory::~DSparkMemory() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

} // namespace richengine::model::ane
