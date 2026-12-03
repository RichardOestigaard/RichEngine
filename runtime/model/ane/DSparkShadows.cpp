#include "model/ane/DSparkShadows.hpp"

#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace richengine::model::ane {

DSparkShadows::DSparkShadows(
    metal::MetalBackend &backend,
    std::shared_ptr<StateAllocationTracker> tracker,
    const DSparkGeometry &geometry)
    : tracker_(std::move(tracker)), geometry_(geometry),
      dirty_(geometry.lanes, 1) {
  if (!tracker_)
    throw std::invalid_argument("ANE DSpark allocation tracker is empty");
  requireDSparkGeometry(geometry_);
  if (geometry_.lanes > RICHENGINE_MAXIMUM_BATCH_WIDTH)
    throw std::invalid_argument("ANE DSpark lanes exceed the runtime batch ABI");
  if (geometry_.ringModulus != geometry_.slidingWindow &&
      geometry_.ringModulus != RICHENGINE_DRAFT_SLIDING_WINDOW)
    throw std::invalid_argument("ANE DSpark ring modulus must be the compact window or physical ring");
  const uint64_t before = backend.memoryStats().allocatedBytes;
  const uint64_t bytes =
      uint64_t{geometry_.layers} * geometry_.lanes * tensorBytes();
  keys_ = backend.allocateBuffer(bytes, metal::BufferStorage::Shared,
                                 "ane-dspark-shadow-keys");
  values_ = backend.allocateBuffer(bytes, metal::BufferStorage::Shared,
                                   "ane-dspark-shadow-values");
  actualAllocatedBytes_ =
      metal::allocationDelta(before, backend.memoryStats().allocatedBytes);
  tracker_->bytes.fetch_add(actualAllocatedBytes_, std::memory_order_relaxed);
}

DSparkShadows::~DSparkShadows() {
  tracker_->bytes.fetch_sub(actualAllocatedBytes_, std::memory_order_relaxed);
}

uint64_t DSparkShadows::tensorBytes() const noexcept {
  return uint64_t{geometry_.kvHeads} * geometry_.ringModulus *
         geometry_.headDimension * 2;
}

void DSparkShadows::requireLayerLane(uint32_t layer, uint32_t lane) const {
  if (layer >= geometry_.layers || lane >= geometry_.lanes)
    throw std::invalid_argument("ANE DSpark shadow layer or lane is out of range");
}

metal::MetalBuffer DSparkShadows::layerKeys(uint32_t layer) const {
  requireLayerLane(layer, 0);
  const uint64_t bytes = uint64_t{geometry_.lanes} * tensorBytes();
  return keys_.subview(uint64_t{layer} * bytes, bytes);
}

metal::MetalBuffer DSparkShadows::layerValues(uint32_t layer) const {
  requireLayerLane(layer, 0);
  const uint64_t bytes = uint64_t{geometry_.lanes} * tensorBytes();
  return values_.subview(uint64_t{layer} * bytes, bytes);
}

metal::MetalBuffer DSparkShadows::laneKeys(uint32_t layer,
                                           uint32_t lane) const {
  requireLayerLane(layer, lane);
  const uint64_t index = uint64_t{layer} * geometry_.lanes + lane;
  return keys_.subview(index * tensorBytes(), tensorBytes());
}

metal::MetalBuffer DSparkShadows::laneValues(uint32_t layer,
                                             uint32_t lane) const {
  requireLayerLane(layer, lane);
  const uint64_t index = uint64_t{layer} * geometry_.lanes + lane;
  return values_.subview(index * tensorBytes(), tensorBytes());
}

bool DSparkShadows::dirty(uint32_t lane) const {
  if (lane >= geometry_.lanes)
    throw std::invalid_argument("ANE DSpark shadow lane is out of range");
  return dirty_[lane] != 0;
}

void DSparkShadows::markDirty(uint32_t lane) {
  if (lane >= geometry_.lanes)
    throw std::invalid_argument("ANE DSpark shadow lane is out of range");
  dirty_[lane] = 1;
}

void DSparkShadows::markAllDirty() {
  std::fill(dirty_.begin(), dirty_.end(), uint8_t{1});
}

void DSparkShadows::markClean(uint32_t lane) {
  if (lane >= geometry_.lanes)
    throw std::invalid_argument("ANE DSpark shadow lane is out of range");
  dirty_[lane] = 0;
}

void DSparkShadows::requireShape(ops::DraftAttentionShape shape) const {
  if (shape.kvHeads != geometry_.kvHeads ||
      shape.headDimension != geometry_.headDimension)
    throw std::invalid_argument("draft attention shape does not match ANE DSpark shadows");
}

void DSparkShadows::addPrefillUpdate(
    metal::CommandGraph &graph, uint32_t layer, uint32_t lane,
    metal::MetalBuffer sourceKeys, metal::MetalBuffer sourceValues,
    uint32_t tokens, uint32_t startPosition,
    ops::DraftAttentionShape shape) const {
  requireLayerLane(layer, lane);
  requireShape(shape);
  ops::DraftAttention::addAneShadowPrefill(
      graph, std::move(sourceKeys), std::move(sourceValues), laneKeys(layer, lane),
      laneValues(layer, lane), tokens, startPosition, shape,
      geometry_.ringModulus);
}

void DSparkShadows::addCommitUpdate(
    metal::CommandGraph &graph, uint32_t layer,
    std::span<const metal::MetalBuffer> sourceKeys,
    std::span<const metal::MetalBuffer> sourceValues,
    metal::MetalBuffer retainedCounts,
    std::span<const uint32_t> startPositions,
    ops::DraftAttentionShape shape, uint32_t queryRows) const {
  requireLayerLane(layer, 0);
  requireShape(shape);
  ops::DraftAttention::addAneShadowCommit(
      graph, sourceKeys, sourceValues, layerKeys(layer), layerValues(layer),
      std::move(retainedCounts), startPositions, shape,
      geometry_.ringModulus, queryRows);
}

void DSparkShadows::addRebuild(
    metal::CommandGraph &graph, uint32_t layer,
    std::span<const metal::MetalBuffer> sourceKeys,
    std::span<const metal::MetalBuffer> sourceValues,
    ops::DraftAttentionShape shape) const {
  requireLayerLane(layer, 0);
  requireShape(shape);
  ops::DraftAttention::addAneShadowRebuild(
      graph, sourceKeys, sourceValues, layerKeys(layer), layerValues(layer),
      geometry_.lanes, shape, geometry_.ringModulus);
}

} // namespace richengine::model::ane
