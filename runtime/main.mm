#include "AwakeClock.hpp"
#include "Env.hpp"
#include "StderrLine.hpp"
#include "wire/FdTransport.hpp"
#include "engine/Bootstrap.hpp"
#include "wire/Status.hpp"
#include "model/Model.hpp"
#include "model/ModelDescriptor.hpp"

#include <IOKit/pwr_mgt/IOPMLib.h>
#include <dispatch/dispatch.h>
#include <mach-o/dyld.h>
#include <mach/mach_error.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <limits.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

// The embedded build id, compiled once (dispatch.mm): both verify-geometry
// variants share it so the binary records a single identity string.
const char *richengineBuildId() noexcept;

namespace richengine {
namespace {

// Temporary host/driver allocation failures can recover during startup.
// Preserve the desktop reserve and bound retries; configuration and compute
// failures remain immediate and fail-closed.
constexpr auto kStartupMemoryRecoveryTimeout = std::chrono::seconds(30);
constexpr auto kStartupMemoryRecoveryPoll = std::chrono::seconds(1);
class UsageError final : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

struct NativeArguments final {
  std::filesystem::path modelRoot;
  model::ModelDescriptor model;
  uint32_t maxContext = 0;
  uint64_t maxMemoryBytes = 0;
  uint64_t maxCacheDiskBytes = 0;
  // --cache-dir: where the cache tier keeps its files for the next process;
  // empty for temporary ones.
  std::filesystem::path persistentCacheRoot;
  kv::Format kvFormat = kv::Format::Int8;
  double decodeShare = engine::EngineConfig{}.decodeShare;
  uint32_t maxImagePatches = ops::kMaximumImagePatches;
  // --idle-release SECONDS|off, infinite for off.
  double idleReleaseSeconds = engine::RuntimeResourcesConfig{}.idleReleaseSeconds;
  // --idle-sleep prevent|allow: whether the engine keeps the Mac from sleeping
  // automatically while it holds a request.
  bool preventIdleSleep = true;
  // --ane on|off: whether a dense target's prefill FFN may split with the
  // Neural Engine when that is faster (richengine serve --disable-ane turns
  // it off).
  bool neuralEngine = true;
  // --recalibrate-ane on|off: calibrate this Mac's ANE FFN split again, none
  // of what it remembered of the model serving (richengine serve
  // --recalibrate-ane).
  bool recalibrateAne = false;
  // --moe-union EXPERTS: the decode step's routed-expert budget per MoE
  // dispatch — a verify pass's rows share that many experts, the rest of
  // their routes dropped. 0 keeps every route.
  uint32_t moeUnionCap = 0;
  // --weight-layout auto|block|affine: the weight layout the engine
  // prefers; block forces block-packed kernels, affine keeps the MLX
  // affine layout (richengine serve --weight-layout).
  std::string weightLayout = "auto";
};

// One observer spans bootstrap and serving. The dispatch queue only records
// pressure and wakes control; all allocation/reclaim decisions stay on the
// native thread. RAII also covers failed or interrupted startup.
class MemoryPressureMonitor final {
public:
  explicit MemoryPressureMonitor(std::function<void()> notify)
      : pending_(std::make_shared<std::atomic<engine::MemoryPressure>>(
            engine::MemoryPressure::Normal)),
        queue_(dispatch_queue_create("com.richengine.memory-pressure",
                                     DISPATCH_QUEUE_SERIAL)) {
    source_ = dispatch_source_create(
        DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
        DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN |
            DISPATCH_MEMORYPRESSURE_CRITICAL, queue_);
    if (!source_)
      throw std::runtime_error("unable to create memory-pressure monitor");
    const auto pending = pending_;
    const auto source = source_;
    dispatch_source_set_event_handler(source_, ^{
      const unsigned long event = dispatch_source_get_data(source);
      engine::MemoryPressure pressure = engine::MemoryPressure::Normal;
      if (event & DISPATCH_MEMORYPRESSURE_CRITICAL)
        pressure = engine::MemoryPressure::Critical;
      else if (event & DISPATCH_MEMORYPRESSURE_WARN)
        pressure = engine::MemoryPressure::Warning;
      pending->store(pressure, std::memory_order_release);
      notify();
    });
    dispatch_activate(source_);
    timer_ = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, queue_);
    if (!timer_) {
      dispatch_source_cancel(source_);
      dispatch_sync(queue_, ^{});
      throw std::runtime_error("unable to create memory-pressure timer");
    }
    // Notifications are coarse. The same safe-point control handler also
    // samples live host headroom twice a second, without dispatch-thread IO.
    dispatch_source_set_timer(
        timer_, dispatch_time(DISPATCH_TIME_NOW, 500 * NSEC_PER_MSEC),
        500 * NSEC_PER_MSEC, 100 * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(timer_, ^{ notify(); });
    dispatch_activate(timer_);
  }
  ~MemoryPressureMonitor() {
    dispatch_source_cancel(timer_);
    dispatch_source_cancel(source_);
    dispatch_sync(queue_, ^{});
  }
  MemoryPressureMonitor(const MemoryPressureMonitor &) = delete;
  MemoryPressureMonitor &operator=(const MemoryPressureMonitor &) = delete;
  [[nodiscard]] engine::MemoryPressure pressure() const noexcept {
    // Notifications select individual processes and may arrive late. Sample
    // the current system level at the same safe points as host availability.
    return engine::querySystemMemoryPressure().value_or(
        pending_->load(std::memory_order_acquire));
  }

private:
  std::shared_ptr<std::atomic<engine::MemoryPressure>> pending_;
  dispatch_queue_t queue_;
  dispatch_source_t source_;
  dispatch_source_t timer_;
};

// Keeps the Mac from sleeping automatically while held, as `caffeinate -i`
// does: the display may still sleep, and the lid, the Sleep command or a low
// battery still sleep the Mac; requests continue when it wakes. Without the
// assertion the engine serves on and says so once.
class IdleSleepAssertion final {
public:
  IdleSleepAssertion() = default;
  ~IdleSleepAssertion() { hold(false); }
  IdleSleepAssertion(const IdleSleepAssertion &) = delete;
  IdleSleepAssertion &operator=(const IdleSleepAssertion &) = delete;

  void hold(bool held) noexcept {
    if (held == (assertion_ != kIOPMNullAssertionID))
      return;
    if (!held) {
      IOPMAssertionRelease(assertion_);
      assertion_ = kIOPMNullAssertionID;
      return;
    }
    const IOReturn result = IOPMAssertionCreateWithName(
        kIOPMAssertPreventUserIdleSystemSleep, kIOPMAssertionLevelOn,
        CFSTR("RichEngine is serving a request"), &assertion_);
    if (result == kIOReturnSuccess)
      return;
    assertion_ = kIOPMNullAssertionID;
    if (reported_)
      return;
    reported_ = true;
    // Formatted without allocating: hold() must not throw, and logLine's
    // allocation failure is swallowed with the notice.
    logLine(dim("RichEngine cannot keep the Mac awake while requests run ("),
            mach_error_string(result), dim("); it may sleep during one."));
  }

private:
  IOPMAssertionID assertion_ = kIOPMNullAssertionID;
  bool reported_ = false;
};

void printUsage(std::string_view executable) {
  writeStderrLine(
      "usage: " + std::string(executable) +
      " serve-native MODEL_DIRECTORY"
      " MAX_CONTEXT|auto MAX_MEMORY_BYTES|auto [MAX_CACHE_DISK_BYTES]"
      " [--kv-format int8|int4|bf16|fp8e4m3] [--decode-share SHARE]"
      " [--max-image-patches PATCHES] [--cache-dir DIRECTORY]"
      " [--idle-release SECONDS|off] [--idle-sleep prevent|allow] [--ane on|off]"
      " [--moe-union EXPERTS] [--weight-layout auto|block|affine]");
}

template <typename T>
bool parsePositive(std::string_view value, T &result) {
  const char *end = value.data() + value.size();
  auto parsed = std::from_chars(value.data(), end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end && result != 0;
}

uint64_t parseMaxMemory(std::string_view value) {
  if (value == "auto")
    return 0;
  uint64_t result = 0;
  if (!parsePositive(value, result))
    throw UsageError("MAX_MEMORY_BYTES must be auto or a positive integer");
  return result;
}

uint32_t parseMaxContext(std::string_view value,
                         const model::ModelCapabilities &capabilities) {
  if (value == "auto")
    return 0;
  uint32_t result = 0;
  if (!parsePositive(value, result) ||
      result > capabilities.maximumContextTokens) {
    throw UsageError("MAX_CONTEXT must be auto or an integer in [1, " +
                     std::to_string(capabilities.maximumContextTokens) + "]");
  }
  return result;
}

uint32_t parseMaxImagePatches(std::string_view value) {
  uint32_t result = 0;
  if (!parsePositive(value, result) || result % 4 ||
      result > ops::kMaximumImagePatches)
    throw UsageError("--max-image-patches requires a positive multiple of 4 "
                     "up to " + std::to_string(ops::kMaximumImagePatches));
  return result;
}

bool parseFinite(std::string_view value, double &result) {
  const char *end = value.data() + value.size();
  auto parsed = std::from_chars(value.data(), end, result);
  return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(result);
}

double parseIdleRelease(std::string_view value) {
  if (value == "off")
    return std::numeric_limits<double>::infinity();
  double result = 0.0;
  if (!parseFinite(value, result) || result <= 0.0)
    throw UsageError("--idle-release requires off or a positive number of seconds");
  return result;
}

double parseDecodeShare(std::string_view value) {
  double result = 0.0;
  if (!parseFinite(value, result) || result < 0.0)
    throw UsageError("--decode-share requires a nonnegative number");
  return result;
}

std::filesystem::path requireModelRoot(std::string_view argument) {
  std::error_code error;
  const std::filesystem::path root =
      std::filesystem::canonical(std::filesystem::path(argument), error);
  if (error || !std::filesystem::is_directory(root, error))
    throw UsageError("MODEL_DIRECTORY must name an existing directory");
  // A draft-less model (Granite) holds target/ alone.
  if (!std::filesystem::is_directory(root / "target", error))
    throw UsageError(
        "MODEL_DIRECTORY must hold the model's target/ directory");
  return root;
}

NativeArguments parseArguments(int argc, char **argv) {
  if (argc < 5 || std::string_view(argv[1]) != "serve-native") {
    throw UsageError("expected the serve-native command");
  }
  NativeArguments result;
  int next = 5;
  if (next < argc && !std::string_view(argv[next]).starts_with("--")) {
    const std::string_view quota(argv[next++]);
    if (quota != "0" && !parsePositive(quota, result.maxCacheDiskBytes))
      throw UsageError("MAX_CACHE_DISK_BYTES must be a nonnegative integer");
  }
  // Options follow as --name value pairs; a missing value fails its check.
  for (; next < argc; next += 2) {
    const std::string_view option(argv[next]);
    const std::string_view value(next + 1 < argc ? argv[next + 1] : "");
    if (option == "--kv-format") {
      if (value != "int8" && value != "int4" && value != "bf16" &&
          value != "fp8" && value != "fp8e4m3")
        throw UsageError("--kv-format requires int8, int4, bf16 or fp8e4m3");
      result.kvFormat = value == "int8"                          ? kv::Format::Int8
                        : value == "int4"                        ? kv::Format::Int4
                        : value == "fp8" || value == "fp8e4m3"   ? kv::Format::Float8E4M3
                                                                 : kv::Format::BFloat16;
    } else if (option == "--decode-share") {
      result.decodeShare = parseDecodeShare(value);
    } else if (option == "--max-image-patches") {
      result.maxImagePatches = parseMaxImagePatches(value);
    } else if (option == "--cache-dir") {
      if (value.empty())
        throw UsageError("--cache-dir requires a directory");
      result.persistentCacheRoot = std::filesystem::absolute(std::filesystem::path(value));
    } else if (option == "--idle-release") {
      result.idleReleaseSeconds = parseIdleRelease(value);
    } else if (option == "--idle-sleep") {
      if (value != "prevent" && value != "allow")
        throw UsageError("--idle-sleep requires prevent or allow");
      result.preventIdleSleep = value == "prevent";
    } else if (option == "--moe-union") {
      if (value != "0" && !parsePositive(value, result.moeUnionCap))
        throw UsageError("--moe-union requires a nonnegative expert count");
    } else if (option == "--ane") {
      if (value != "on" && value != "off")
        throw UsageError("--ane requires on or off");
      result.neuralEngine = value == "on";
    } else if (option == "--recalibrate-ane") {
      if (value != "on" && value != "off")
        throw UsageError("--recalibrate-ane requires on or off");
      result.recalibrateAne = value == "on";
    } else if (option == "--weight-layout") {
      if (value != "auto" && value != "block" && value != "affine")
        throw UsageError("--weight-layout requires auto, block or affine");
      result.weightLayout = std::string(value);
    } else {
      throw UsageError("unexpected argument " + std::string(option));
    }
  }
  if (!result.persistentCacheRoot.empty() && !result.maxCacheDiskBytes)
    throw UsageError("--cache-dir requires a MAX_CACHE_DISK_BYTES quota");
  result.modelRoot = requireModelRoot(argv[2]);
  result.model = model::inspectModelPackage(result.modelRoot);
  result.maxContext = parseMaxContext(argv[3], result.model.capabilities);
  result.maxMemoryBytes = parseMaxMemory(argv[4]);
  return result;
}

std::filesystem::path executablePath() {
  uint32_t size = PATH_MAX;
  std::vector<char> buffer(size);
  if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
    buffer.resize(size);
    if (_NSGetExecutablePath(buffer.data(), &size) != 0) {
      throw std::runtime_error("could not resolve executable path");
    }
  }
  std::error_code error;
  std::filesystem::path path = std::filesystem::canonical(buffer.data(), error);
  if (error) {
    throw std::runtime_error("could not canonicalize executable path: " +
                             error.message());
  }
  return path;
}

engine::RuntimeBootstrapConfig
bootstrapConfig(const NativeArguments &arguments) {
  engine::RuntimeBootstrapConfig config;
  // Each verify geometry ships its own metallib: the kernel ABI bakes the
  // verify/draft row counts, so a build compiled at eight rows reads
  // different parameter layouts and tile shapes than one at sixteen.
#if RICHENGINE_TARGET_VERIFY_ROWS == 8
  constexpr char kMetallibName[] = "richengine8.metallib";
#else
  constexpr char kMetallibName[] = "richengine.metallib";
#endif
  config.resources.metallibPath =
      executablePath().parent_path() / kMetallibName;
  config.resources.modelRoot = arguments.modelRoot;
  config.resources.model = arguments.model;
  config.resources.buildId = richengineBuildId();
  config.resources.maximumMemoryBytes = arguments.maxMemoryBytes;
  config.resources.maximumCacheDiskBytes = arguments.maxCacheDiskBytes;
  config.resources.persistentCacheRoot = arguments.persistentCacheRoot;
  config.resources.kvFormat = arguments.kvFormat;
  config.resources.maximumImagePatches = arguments.maxImagePatches;
  config.resources.idleReleaseSeconds = arguments.idleReleaseSeconds;
  config.resources.aneFfn.enabled = arguments.neuralEngine;
  config.resources.aneFfn.recalibrate = arguments.recalibrateAne;
  // RICHENGINE_ANE_D1=<share>: a d1 decision model's opt-in split — measured
  // up to 2x slower than the GPU (docs/ANE_EXPERIMENTS.md), serving for the
  // GPU work it frees. 0 or unset leaves the GPU alone.
  if (const double share = envDouble("RICHENGINE_ANE_D1", 0.0); share > 0.0) {
    if (share > 1.0) throw UsageError("RICHENGINE_ANE_D1 wants a share in (0, 1]");
    config.resources.aneFfn.d1 = engine::AneFfnSetting::Given{share};
  }
  // RICHENGINE_COREAI_FFN=<share>: the opt-in split over the public CoreAI
  // framework's encode() — needs the shim (librichengine_coreai.dylib beside
  // the binary) and a .aimodel of the model's functions
  // (RICHENGINE_COREAI_ASSET, dev/tools/gen_coreai_ffn.py). Measured ~30%
  // faster per evaluation than the private program (docs/ANE_EXPERIMENTS.md).
  // 0 or unset leaves it off.
  if (const double share = envDouble("RICHENGINE_COREAI_FFN", 0.0); share > 0.0) {
    if (share > 1.0) throw UsageError("RICHENGINE_COREAI_FFN wants a share in (0, 1]");
    config.resources.aneFfn.coreai = engine::AneFfnSetting::Given{share};
  }
  // RICHENGINE_ANE_FFN=<share>[,<minimumRows>]: the opt-in private-program
  // split without calibrating — the measured winner where the calibration's
  // chunk margin stays conservative (on the 20-core M5 Pro a share of 0.5
  // takes the 512-row chunk the calibrated 0.38/minimum-684 refuses: ~8%
  // faster prefill on Qwen3.8-27B). 0 or unset calibrates as usual.
  if (const char *env = std::getenv("RICHENGINE_ANE_FFN"); env && *env) {
    char *end = nullptr;
    const double share = std::strtod(env, &end);
    if (!(share > 0.0 && share <= 1.0))
      throw UsageError("RICHENGINE_ANE_FFN wants a share in (0, 1]");
    uint32_t minimumRows = ops::FfnSplit::kMinimumRows;
    if (end && *end == ',') {
      char *rowsEnd = nullptr;
      const unsigned long rows = std::strtoul(end + 1, &rowsEnd, 10);
      if (rowsEnd == end + 1)
        throw UsageError("RICHENGINE_ANE_FFN wants integer minimum rows after the comma");
      minimumRows = static_cast<uint32_t>(rows);
      end = rowsEnd;
    }
    if (end && *end)
      throw UsageError("RICHENGINE_ANE_FFN wants <share>[,<minimumRows>]");
    config.resources.aneFfn.given = engine::AneFfnSetting::Given{share, minimumRows};
  }
  config.resources.moeUnionCap = arguments.moeUnionCap;
  config.preferBlockWeights = arguments.weightLayout == "block";
  config.nativeLoop.engine.maxContext = arguments.maxContext;
  config.nativeLoop.engine.decodeShare = arguments.decodeShare;
  return config;
}

// SIGTERM, SIGINT and SIGHUP end the transport loop instead of killing the
// process, so the normal destructors run. An inherited ignored SIGHUP (nohup)
// stays ignored, as it does for the server. SIGPIPE is ignored: a closed
// parent pipe surfaces as EPIPE, which the transport already reports as an
// I/O failure.
std::atomic<engine::FdTransport *> gShutdownTransport{nullptr};

void requestShutdownFromSignal(int) {
  const int savedErrno = errno;
  if (engine::FdTransport *transport =
          gShutdownTransport.load(std::memory_order_acquire)) {
    transport->requestShutdown();
  }
  errno = savedErrno;
}

// Keep shutdown idempotent through process teardown. Detach the transport before
// it is destroyed; later stop signals remain harmless until process exit.
class ShutdownSignals final {
public:
  explicit ShutdownSignals(engine::FdTransport &transport) {
    gShutdownTransport.store(&transport, std::memory_order_release);
    struct sigaction action {};
    action.sa_handler = requestShutdownFromSignal;
    sigemptyset(&action.sa_mask);
    action.sa_flags = 0;
    for (const int number : {SIGTERM, SIGINT, SIGHUP}) {
      struct sigaction inherited {};
      if (number == SIGHUP && sigaction(number, nullptr, &inherited) == 0 &&
          inherited.sa_handler == SIG_IGN)
        continue;
      sigaction(number, &action, nullptr);
    }
    std::signal(SIGPIPE, SIG_IGN);
  }
  ShutdownSignals(const ShutdownSignals &) = delete;
  ShutdownSignals &operator=(const ShutdownSignals &) = delete;
  ~ShutdownSignals() {
    gShutdownTransport.store(nullptr, std::memory_order_release);
  }
};

// The time a clean stop gives the newest restore points of a persistent
// cache to reach the disk before it closes the cache. The server waits
// longer for the engine to exit (server/runtime.py `_shutdown_grace_seconds`).
constexpr std::chrono::seconds kFlushBudget{6};

// A clean stop of a persistent cache: the newest restore points reach the
// disk, then the cache closes. An engine that fails meanwhile writes nothing
// more, and its cache counts as ending uncleanly.
void closePersistentCache(engine::FdTransport &transport,
                          engine::RuntimeBootstrap &bootstrap) {
  engine::NativeRuntime &loop = bootstrap.nativeLoop();
  const bool flushed = transport.runFlush(loop, kFlushBudget);
  if (!loop.engineHealthy()) {
    writeErrorLine("the engine failed while it saved its newest restore points (" +
                  loop.engineFailure() + ")");
    return;
  }
  if (!flushed)
    logLine("Persistent cache: stopping before every newest restore point reached the "
            "disk.");
  if (!bootstrap.resources().closePersistentCache())
    writeErrorLine("the persistent cache did not reach the disk; the next start takes it back "
                  "on probation.");
}

int runNative(const NativeArguments &arguments) {
  engine::FdTransport transport(STDIN_FILENO, STDOUT_FILENO);
  ShutdownSignals signals(transport);
  MemoryPressureMonitor pressureMonitor(transport.controlNotifier());
  IdleSleepAssertion idleSleep;
  engine::RuntimeMetrics metrics;
  engine::RuntimeBootstrap *published = nullptr;
  auto statusProvider = [&] {
    return published->statusJson(
        metrics.snapshot(),
        engine::NativeLoopTiming{transport.maxTickMilliseconds()});
  };

  engine::StartupRetryWindow recovery(kStartupMemoryRecoveryTimeout);
  bool reportedRecoveryWait = false;
  std::unique_ptr<engine::RuntimeBootstrap> bootstrap;
  while (!bootstrap) {
    if (transport.shutdownRequested())
      return static_cast<int>(engine::NativeProcessExit::CleanEof);
    engine::RuntimeBootstrapConfig config = bootstrapConfig(arguments);
    config.resources.memoryPressure = [&] { return pressureMonitor.pressure(); };
    config.resources.cancelled = [&] { return transport.shutdownRequested(); };
    config.nativeLoop.metrics = &metrics;
    if (arguments.preventIdleSleep)
      config.nativeLoop.holdingRequests = [&](bool held) { idleSleep.hold(held); };
    try {
      bootstrap = engine::RuntimeBootstrap::start(
          std::move(config), transport.outputSink(), statusProvider);
    } catch (const engine::RuntimeBootstrapError &error) {
      if (transport.shutdownRequested())
        return static_cast<int>(engine::NativeProcessExit::CleanEof);
      const auto now = AwakeClock::now();
      const auto recoveryDeadline = recovery.retryUntil(error.report(), now);
      if (!recoveryDeadline)
        throw;
      if (!reportedRecoveryWait) {
        logLine(dim("Waiting for sufficient available memory to start; "
                    "the macOS reserve remains protected..."));
        reportedRecoveryWait = true;
      }
      const auto resumeAt = std::min(now + kStartupMemoryRecoveryPoll, *recoveryDeadline);
      while (AwakeClock::now() < resumeAt &&
             !transport.shutdownRequested()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
    }
  }
  if (transport.shutdownRequested())
    return static_cast<int>(engine::NativeProcessExit::CleanEof);
  published = bootstrap.get();

  transport.setControlHandler([&pressureMonitor, published] {
    return published->controlPass(pressureMonitor.pressure());
  });
  transport.setControlObserver([&pressureMonitor, published] {
    published->observeMemoryPressure(pressureMonitor.pressure());
  });
  const auto exit = transport.run(bootstrap->nativeLoop());
  switch (exit) {
  case engine::NativeProcessExit::CleanEof:
    if (bootstrap->resources().cache().persistent())
      closePersistentCache(transport, *bootstrap);
    break;
  case engine::NativeProcessExit::ProtocolFailure:
    writeErrorLine(
        "native transport stopped after a protocol failure");
    break;
  case engine::NativeProcessExit::EngineFailure:
    writeErrorLine(
        "native transport stopped after an engine failure (" +
        (transport.failure().empty() ? bootstrap->nativeLoop().engineFailure()
                                     : transport.failure()) +
        ")");
    // A command the backend gave up on may never complete; teardown would
    // wait for it. The OS and the driver reclaim everything, as after
    // SIGKILL.
    if (!bootstrap->resources().backend().healthy()) {
      writeErrorLine(
          "the Metal backend is unhealthy; exiting without teardown");
      _exit(static_cast<int>(exit));
    }
    break;
  case engine::NativeProcessExit::IoFailure:
    writeErrorLine(
        "native transport stopped after an I/O failure (" + transport.failure() +
        ")");
    break;
  }
  return static_cast<int>(exit);
}

void printBootstrapError(const engine::RuntimeBootstrapReport &report) {
  writeErrorLine(report.describe());
  if (!report.memoryPlanJson.empty())
    writeStderrLine("memory_plan_json: " + report.memoryPlanJson);
}

// The engine's device rule, which the launcher runs before any download:
// serve-native applies it only once the model is prepared.
int checkDevice() {
  const auto message = metal::probeDeviceCapabilities().validationMessage();
  if (!message)
    return 0;
  writeErrorLine(*message);
  return static_cast<int>(engine::NativeProcessExit::EngineFailure);
}

} // namespace

// The variant's whole entry point: dispatch.mm's main() calls the namespace's
// serveMain for the verify geometry the model's draft trains at, so each
// process runs exactly one geometry.
int serveMain(int argc, char **argv) {
  @autoreleasepool {
    try {
      if (argc == 2 && std::string_view(argv[1]) == "device-check")
        return richengine::checkDevice();
      richengine::NativeArguments arguments = richengine::parseArguments(argc, argv);
      return richengine::runNative(arguments);
    } catch (const richengine::UsageError &error) {
      richengine::writeErrorLine(error.what());
      richengine::printUsage(argc > 0 ? argv[0] : "richengine");
      return static_cast<int>(
          richengine::engine::NativeProcessExit::ProtocolFailure);
    } catch (const richengine::engine::RuntimeBootstrapError &error) {
      richengine::printBootstrapError(error.report());
      return static_cast<int>(
          richengine::engine::NativeProcessExit::EngineFailure);
    } catch (const std::system_error &error) {
      richengine::writeErrorLine(
          std::string("native runtime I/O failed: ") + error.what());
      return static_cast<int>(richengine::engine::NativeProcessExit::IoFailure);
    } catch (const std::exception &error) {
      richengine::writeErrorLine(error.what());
      return static_cast<int>(
          richengine::engine::NativeProcessExit::EngineFailure);
    }
  }
}

} // namespace richengine
