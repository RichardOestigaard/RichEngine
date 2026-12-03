#pragma once

#include "model/ane/DSparkContract.hpp"
#include "model/ane/DSparkTransport.hpp"

#include <optional>
#include <string>

namespace richengine::model::ane {

// CoreAI implementation of the asynchronous DSpark transport. The Swift half
// lives in librichengine_coreai.dylib and is dlopen'ed so Macs without the
// CoreAI framework can still run every GPU path.
class DSparkCoreAi final : public DSparkTransport {
public:
  DSparkCoreAi(metal::MetalBackend &backend, const DSparkGeometry &geometry,
               std::string artifactPath, std::string functionName,
               metal::SharedEvent event);
  DSparkCoreAi(const DSparkCoreAi &) = delete;
  DSparkCoreAi &operator=(const DSparkCoreAi &) = delete;
  ~DSparkCoreAi() override;

  // Null when usable. This probes only the shim library and symbols; artifact
  // and geometry failures surface from the constructor.
  [[nodiscard]] static std::optional<std::string> unavailable();

  void enqueue(DSparkEvaluation evaluation, const metal::SharedEvent &event,
               uint64_t wait, uint64_t signal, Report report) override;
  void close() override;

private:
  DSparkGeometry geometry_;
  std::string artifactPath_;
  std::string functionName_;
  metal::SharedEvent event_;
  void *function_ = nullptr;
};

} // namespace richengine::model::ane
