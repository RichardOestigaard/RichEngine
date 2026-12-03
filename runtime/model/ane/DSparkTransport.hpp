#pragma once

#include "metal/MetalBackend.hpp"

#include <cstdint>
#include <functional>

namespace richengine::model::ane {

// One fixed-shape backbone evaluation. Every MetalBuffer is copied into the
// job, so asynchronous transport work never depends on caller-owned spans or
// tensor lifetimes beyond the buffers themselves.
struct DSparkEvaluation final {
  metal::MetalBuffer embedded;
  metal::MetalBuffer ropeCos;
  metal::MetalBuffer ropeSin;
  metal::MetalBuffer contextMask;
  metal::MetalBuffer blockMask;
  metal::MetalBuffer contextKeys;
  metal::MetalBuffer contextValues;
  metal::MetalBuffer finalHidden;
};

// Narrow asynchronous transport contract shared by the CoreML, CoreAI and
// private-ANE prototypes. Implementations hide framework-specific feature
// providers, async values and request objects. The shared-event protocol is
// the same one ops::CoreAiFfn and ane::Handoff use: evaluation may begin
// after `wait`, and completion must raise `signal` exactly once.
class DSparkTransport {
public:
  using Report = std::function<void(bool)>;

  virtual ~DSparkTransport() = default;
  virtual void enqueue(DSparkEvaluation evaluation,
                       const metal::SharedEvent &event, uint64_t wait,
                       uint64_t signal, Report report) = 0;
  // Drains queued work and releases transport resources. After close the
  // implementation reports no new work as healthy.
  virtual void close() = 0;
};

} // namespace richengine::model::ane
