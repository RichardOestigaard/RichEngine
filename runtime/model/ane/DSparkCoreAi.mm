#include "model/ane/DSparkCoreAi.hpp"

#include "ops/CoreAiDSparkBridge.h"

#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace richengine::model::ane {
namespace {

struct ShimApi final {
  decltype(&coreai_dspark_open) open = nullptr;
  decltype(&coreai_dspark_start) start = nullptr;
  decltype(&coreai_dspark_close) close = nullptr;
};

const ShimApi *shim() {
  static const std::optional<ShimApi> api = []() -> std::optional<ShimApi> {
    std::vector<std::string> candidates;
    if (const char *env = std::getenv("RICHENGINE_COREAI_SHIM")) candidates.emplace_back(env);
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string executable(size, '\0');
    if (_NSGetExecutablePath(executable.data(), &size) == 0)
      candidates.emplace_back(executable.substr(0, executable.find_last_of('/') + 1) +
                              "librichengine_coreai.dylib");
    candidates.emplace_back("librichengine_coreai.dylib");
    for (const std::string &candidate : candidates) {
      void *library = dlopen(candidate.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!library) continue;
      ShimApi loaded{
          reinterpret_cast<decltype(&coreai_dspark_open)>(dlsym(library, "coreai_dspark_open")),
          reinterpret_cast<decltype(&coreai_dspark_start)>(dlsym(library, "coreai_dspark_start")),
          reinterpret_cast<decltype(&coreai_dspark_close)>(dlsym(library, "coreai_dspark_close"))};
      if (loaded.open && loaded.start && loaded.close) return loaded;
      dlclose(library);
    }
    return std::nullopt;
  }();
  return api ? &*api : nullptr;
}

coreai_dspark_buf bind(const metal::MetalBuffer &buffer) {
  return {buffer.nativeHandle(), buffer.offsetBytes()};
}

struct JobState final {
  DSparkEvaluation evaluation;
  metal::SharedEvent event;
  DSparkTransport::Report report;
};

} // namespace

std::optional<std::string> DSparkCoreAi::unavailable() {
  if (!shim()) return "the CoreAI shim librichengine_coreai.dylib does not load";
  return std::nullopt;
}

DSparkCoreAi::DSparkCoreAi(metal::MetalBackend &backend, const DSparkGeometry &geometry,
                           std::string artifactPath, std::string functionName,
                           metal::SharedEvent event)
    : geometry_(geometry), artifactPath_(std::move(artifactPath)),
      functionName_(std::move(functionName)), event_(std::move(event)) {
  requireDSparkGeometry(geometry_);
  if (const std::optional<std::string> why = unavailable())
    throw std::runtime_error(*why);
  if (!event_)
    throw std::invalid_argument("CoreAI DSpark transport needs a shared event");
  const char *error = nullptr;
  function_ = shim()->open(artifactPath_.c_str(), functionName_.c_str(), backend.nativeDevice(),
                           event_.nativeHandle(), geometry_.lanes, geometry_.queryRows,
                           geometry_.hiddenSize, geometry_.layers, geometry_.kvHeads,
                           geometry_.headDimension, geometry_.ringModulus, &error);
  if (!function_)
    throw std::runtime_error("the CoreAI DSpark function did not load: " +
                             std::string(error ? error : "an unknown error"));
}

DSparkCoreAi::~DSparkCoreAi() { close(); }

void DSparkCoreAi::enqueue(DSparkEvaluation evaluation, const metal::SharedEvent &event,
                           uint64_t wait, uint64_t signal, Report report) {
  if (!function_ || !event_ || event.nativeHandle() != event_.nativeHandle()) {
    report(false);
    return;
  }
  const coreai_dspark_job job{bind(evaluation.embedded),      bind(evaluation.ropeCos),
                              bind(evaluation.ropeSin),       bind(evaluation.contextMask),
                              bind(evaluation.blockMask),     bind(evaluation.contextKeys),
                              bind(evaluation.contextValues), bind(evaluation.finalHidden),
                              wait,                           signal};
  auto *state = new JobState{std::move(evaluation), event, std::move(report)};
  if (!shim()->start(function_, &job,
                     [](void *ctx, int ok) {
                       std::unique_ptr<JobState> state(static_cast<JobState *>(ctx));
                       state->report(ok != 0);
                     },
                     state)) {
    std::unique_ptr<JobState> failed(state);
    failed->report(false);
  }
}

void DSparkCoreAi::close() {
  if (!function_) return;
  shim()->close(function_);
  function_ = nullptr;
}

} // namespace richengine::model::ane
