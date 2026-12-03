#pragma once

#include "model/Model.hpp"
#include "model/ane/DSparkContract.hpp"
#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <memory>

namespace richengine::model::ane {

// The fixed runtime tensors a DSpark ANE backbone evaluation binds. The
// class owns storage and accounting only; conversion and mask construction
// are graph operations, and backend selection remains DSparkPolicy's job.
class DSparkMemory final {
public:
  DSparkMemory(metal::MetalBackend &backend,
               std::shared_ptr<StateAllocationTracker> tracker,
               const DSparkGeometry &geometry);
  ~DSparkMemory();
  DSparkMemory(const DSparkMemory &) = delete;
  DSparkMemory &operator=(const DSparkMemory &) = delete;

  [[nodiscard]] const DSparkGeometry &geometry() const noexcept {
    return geometry_;
  }
  // [lanes][queryRows][hidden] fp16.
  [[nodiscard]] const metal::MetalBuffer &embedded() const noexcept {
    return embedded_;
  }
  // [lanes][queryRows][headDimension / 2] fp16 each.
  [[nodiscard]] const metal::MetalBuffer &ropeCos() const noexcept {
    return ropeCos_;
  }
  [[nodiscard]] const metal::MetalBuffer &ropeSin() const noexcept {
    return ropeSin_;
  }
  // [lanes][ringModulus] fp16 additive context mask.
  [[nodiscard]] const metal::MetalBuffer &contextMask() const noexcept {
    return contextMask_;
  }
  // [lanes][queryRows][queryRows] fp16 additive block mask.
  [[nodiscard]] const metal::MetalBuffer &blockMask() const noexcept {
    return blockMask_;
  }
  // [lanes][queryRows][hidden] fp16.
  [[nodiscard]] const metal::MetalBuffer &finalHidden() const noexcept {
    return finalHidden_;
  }
  // Transport-specific scalar parameters and cache metadata.
  [[nodiscard]] const metal::MetalBuffer &scalars() const noexcept {
    return scalars_;
  }
  [[nodiscard]] uint64_t allocatedBytes() const noexcept {
    return actualAllocatedBytes_;
  }

private:
  std::shared_ptr<StateAllocationTracker> tracker_;
  DSparkGeometry geometry_;
  metal::MetalBuffer embedded_;
  metal::MetalBuffer ropeCos_;
  metal::MetalBuffer ropeSin_;
  metal::MetalBuffer contextMask_;
  metal::MetalBuffer blockMask_;
  metal::MetalBuffer finalHidden_;
  metal::MetalBuffer scalars_;
  uint64_t actualAllocatedBytes_ = 0;
};

} // namespace richengine::model::ane
