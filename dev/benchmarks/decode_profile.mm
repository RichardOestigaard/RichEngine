// Per-kernel GPU time attribution for the production executor.
//
//   decode-profile METALLIB MODEL_ROOT [--prompt-tokens N] [--cycles K] [--kv-format int8|bf16]
//
// Drives the real model runtime with Metal dispatch profiling enabled, so
// every dispatch of a packed prefill command and B1 through B4 DFlash cycles
// is replayed as its own command and attributed to its pipeline.
// The fused (unprofiled) GPU time of the same work is reported alongside, so
// the gap between the sum of parts and the fused command shows how much a
// cycle pays in dispatch boundaries rather than kernel work.

#include "engine/Types.hpp"
#include "assembly/AneFfnStartup.hpp"
#include "engine/RuntimeResources.hpp"
#include "engine/memory/MemoryPlan.hpp"
#include "model/Runtime.hpp"
#include "ops/PageStorage.hpp"
#include "metal/BackendInstrumentation.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ModelFactory.hpp"
#include "engine/memory/MemoryGovernor.hpp"
#include "model/CompositeStateStorage.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

using namespace richengine;
using namespace richengine::engine;
using metal::BackendInstrumentation;

namespace {

struct Attribution final {
  uint64_t dispatches = 0;
  double gpuSeconds = 0.0;
};

using Table = std::map<std::string, Attribution>;

void accumulate(Table &table, std::span<const metal::DispatchTiming> timings) {
  for (const metal::DispatchTiming &timing : timings) {
    Attribution &entry = table[timing.pipelineName];
    ++entry.dispatches;
    entry.gpuSeconds += timing.gpuSeconds;
  }
}

// `fusedGpuSeconds` is already per unit of work; the table accumulated
// `divisor` units.
void print(const std::string &title, const Table &table, double divisor,
           double fusedGpuSeconds) {
  std::vector<std::pair<std::string, Attribution>> rows(table.begin(),
                                                        table.end());
  std::sort(rows.begin(), rows.end(), [](const auto &left, const auto &right) {
    return left.second.gpuSeconds > right.second.gpuSeconds;
  });
  double total = 0.0;
  uint64_t dispatches = 0;
  for (const auto &[_, entry] : rows) {
    total += entry.gpuSeconds;
    dispatches += entry.dispatches;
  }
  std::printf("\n== %s: %.2f ms fused, %.2f ms as %llu separate dispatches ==\n",
              title.c_str(), fusedGpuSeconds * 1e3, total * 1e3 / divisor,
              static_cast<unsigned long long>(dispatches / divisor));
  std::printf("%-44s %9s %10s %6s\n", "pipeline", "count", "gpu_ms", "share");
  for (const auto &[name, entry] : rows) {
    std::printf("%-44s %9.1f %10.3f %5.1f%%\n", name.c_str(),
                entry.dispatches / divisor, entry.gpuSeconds * 1e3 / divisor,
                entry.gpuSeconds / total * 100.0);
  }
}

std::vector<uint32_t> pageRange(uint32_t first, uint32_t count) {
  std::vector<uint32_t> result(count);
  for (uint32_t index = 0; index < count; ++index)
    result[index] = first + index;
  return result;
}

// A chat-formatted request that asks for a long answer, so decode cycles keep
// producing tokens instead of a stop token right after prefill. The user text
// repeats one sentence until the prompt reaches the requested length.
std::vector<uint32_t> chatPrompt(uint32_t tokens) {
  static constexpr std::array<uint32_t, 3> kUserHeader{248045, 846, 198};
  static constexpr std::array<uint32_t, 17> kSentence{
      7734, 264, 11346, 11,    7072,  12, 26829, 8627, 883,
      279,  3712, 314,   279,   12386, 19825, 13,    220};
  static constexpr std::array<uint32_t, 9> kAssistantHeader{
      248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271};
  if (tokens < kUserHeader.size() + kAssistantHeader.size() + 1)
    throw std::invalid_argument("prompt is too short for a chat request");
  std::vector<uint32_t> prompt(kUserHeader.begin(), kUserHeader.end());
  const uint32_t body = tokens - kUserHeader.size() - kAssistantHeader.size();
  for (uint32_t index = 0; index < body; ++index)
    prompt.push_back(kSentence[index % kSentence.size()]);
  prompt.insert(prompt.end(), kAssistantHeader.begin(), kAssistantHeader.end());
  return prompt;
}

// Raw little-endian u32 tokens, as written by a tokenizer script — used to
// profile decode on a workload the built-in prompt cannot express, like an
// echo request whose output repeats the prompt.
std::vector<uint32_t> filePrompt(const char *path) {
  FILE *file = std::fopen(path, "rb");
  if (!file)
    throw std::invalid_argument(std::string("cannot open prompt file: ") + path);
  std::fseek(file, 0, SEEK_END);
  const long size = std::ftell(file);
  std::fseek(file, 0, SEEK_SET);
  if (size <= 0 || size % 4)
    throw std::invalid_argument("prompt file is not u32 tokens");
  std::vector<uint32_t> result(static_cast<size_t>(size) / 4);
  if (std::fread(result.data(), 4, result.size(), file) != result.size())
    throw std::invalid_argument("prompt file is truncated");
  std::fclose(file);
  return result;
}

uint32_t parseCount(std::string_view text, std::string_view label) {
  uint32_t value = 0;
  auto result = std::from_chars(text.data(), text.data() + text.size(), value);
  if (result.ec != std::errc{} || result.ptr != text.data() + text.size() ||
      !value) {
    throw std::invalid_argument(std::string(label) + " must be positive");
  }
  return value;
}

struct Lane final {
  uint64_t id = 0;
  uint32_t stateLane = 0;
  uint64_t position = 0;
  std::vector<uint32_t> pages;
  // The pages never change, so the page table keeps its first revision.
  uint64_t pageTableRevision = 1;
  std::vector<uint32_t> emitted;
  // The exact prompt plus generated tokens, as the engine's lanes hand the
  // runtime. qwen4exp's PLE verify hash reads this prefix.
  std::vector<uint32_t> exactTokens;
};

void beginLane(model::Runtime &executor, Lane &lane,
               std::span<const uint32_t> prompt) {
  EngineRequest request;
  request.id = lane.id;
  request.prompt.assign(prompt.begin(), prompt.end());
  request.maxNewTokens = 256;
  lane.exactTokens.assign(prompt.begin(), prompt.end());
  executor.beginColdRequest(request.modelView(), lane.stateLane);
}

uint32_t prefillChunk(model::Runtime &executor, Lane &lane,
                      std::span<const uint32_t> prompt, uint32_t offset,
                      uint32_t count) {
  BatchPlan plan{.kind = WorkKind::Prefill,
                 .items = {{lane.id, count, offset}},
                 .decodeStage = DecodeStage::Regular};
  ModelBatchItem item{.requestId = lane.id,
                      .logicalPosition = offset,
                      .tokenCount = count,
                      .pageTable = lane.pages,
                      .pageTableRevision = lane.pageTableRevision,
                      .requestTokens = prompt};
  item.inputTokens = prompt.subspan(offset, count);
  auto results =
      executor.prefill(plan, std::span<const ModelBatchItem>(&item, 1));
  if (results.size() != 1 || results[0].consumedPromptTokens != count)
    throw std::runtime_error("prefill consumed the wrong row count");
  if (!results[0].failure.empty())
    throw std::runtime_error(results[0].failure);
  return count;
}

void prefill(model::Runtime &executor, Lane &lane,
             std::span<const uint32_t> prompt) {
  beginLane(executor, lane, prompt);
  uint32_t offset = 0;
  while (offset < prompt.size()) {
    const uint32_t count = std::min<uint32_t>(
        model::ExecutionLimits::prefillTokenBudget,
        static_cast<uint32_t>(prompt.size()) - offset);
    offset += prefillChunk(executor, lane, prompt, offset, count);
  }
  lane.position = prompt.size();
}

struct CycleTiming final {
  double gpuSeconds = 0.0;
  double wallSeconds = 0.0;
  uint64_t tokens = 0;
  uint64_t commands = 0;
};

CycleTiming decodeCycle(metal::MetalBackend &backend,
                        model::Runtime &executor,
                        std::span<Lane> lanes) {
  const uint64_t submissionsBefore =
      BackendInstrumentation::submittedCommands(backend);
  const auto started = std::chrono::steady_clock::now();
  BatchPlan plan;
  plan.kind = WorkKind::Decode;
  std::vector<ModelBatchItem> items;
  for (Lane &lane : lanes) {
    plan.items.push_back({lane.id, 0, 0});
    items.push_back(ModelBatchItem{.requestId = lane.id,
                                   .logicalPosition = lane.position,
                                   .tokenCount = 0,
                                   .pageTable = lane.pages,
                                   .pageTableRevision = lane.pageTableRevision,
                                   .requestTokens = lane.exactTokens});
  }
  auto results = executor.decode(plan, items);
  if (results.size() != lanes.size())
    throw std::runtime_error("decode width changed");
  uint64_t tokens = 0;
  for (size_t index = 0; index < lanes.size(); ++index) {
    if (!results[index].failure.empty())
      throw std::runtime_error(results[index].failure);
    if (results[index].finished)
      throw std::runtime_error("the answer ended before profiling finished");
    tokens += results[index].outputTokens.size() -
              results[index].outputTokensWithoutKv;
    lanes[index].position += results[index].outputTokens.size() -
                             results[index].outputTokensWithoutKv;
    lanes[index].emitted.insert(lanes[index].emitted.end(),
                                results[index].outputTokens.begin(),
                                results[index].outputTokens.end());
    lanes[index].exactTokens.insert(lanes[index].exactTokens.end(),
                                    results[index].outputTokens.begin(),
                                    results[index].outputTokens.end());
  }
  const auto finished = std::chrono::steady_clock::now();
  return {executor.telemetry().lastDecodeGpuSeconds,
          std::chrono::duration<double>(finished - started).count(), tokens,
          BackendInstrumentation::submittedCommands(backend) - submissionsBefore};
}

} // namespace

int main(int argc, char **argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  @autoreleasepool {
    try {
      if (argc < 3) {
        std::cerr << "usage: decode-profile METALLIB MODEL_ROOT "
                     "--memory-cap-mib MIB "
                     "[--prompt-tokens N] [--cycles K] [--kv-format int8|bf16] "
                     "[--prompt-file PATH] [--dump-tokens PATH] [--fused-only 1] [--max-width N] "
                     "[--mixed-rows N] [--mixed-decode-per-prefill N] [--mixed-rounds N] "
                     "[--weight-layout auto|affine|block] "
                     "[--ane-ffn-share SHARE|auto] "
                     "[--ane-ffn-minimum-rows N]\n";
        return 2;
      }
      uint32_t promptTokens = 512;
      uint32_t cycles = 4;
      // The guarded launcher's memory ceiling for the backend's buffers, in
      // MiB; required so every allocation the model makes is admitted.
      uint32_t memoryCapMiB = 0;
      const char *promptFile = nullptr;
      const char *dumpTokens = nullptr;
      kv::Format format = kv::Format::Int8;
      bool blockWeights = false;
      // The prefill FFN's Neural Engine split: a share in [0, 1) serves it as
      // given without calibrating, "auto" calibrates and remembers.
      std::optional<double> aneFfnShare;
      std::optional<uint32_t> aneFfnMinimumRows;
      bool aneFfnCalibrate = false;
      bool fusedOnly = false;
      uint32_t maxWidth = 4;
      uint32_t mixedRows = 0;
      uint32_t mixedDecodePerPrefill = 4;
      uint32_t mixedRounds = 4;
      for (int index = 3; index < argc; index += 2) {
        const std::string_view option(argv[index]);
        if (index + 1 >= argc)
          throw std::invalid_argument(std::string(option) + " requires a value");
        if (option == "--prompt-tokens")
          promptTokens = parseCount(argv[index + 1], "--prompt-tokens");
        else if (option == "--prompt-file")
          promptFile = argv[index + 1];
        else if (option == "--dump-tokens")
          dumpTokens = argv[index + 1];
        else if (option == "--cycles")
          cycles = parseCount(argv[index + 1], "--cycles");
        else if (option == "--mixed-rows") {
          const std::string_view text(argv[index + 1]);
          mixedRows = text == "0" ? 0 : parseCount(text, "--mixed-rows");
        }
        else if (option == "--mixed-decode-per-prefill")
          mixedDecodePerPrefill = parseCount(argv[index + 1], "--mixed-decode-per-prefill");
        else if (option == "--mixed-rounds")
          mixedRounds = parseCount(argv[index + 1], "--mixed-rounds");
        else if (option == "--max-width") {
          maxWidth = parseCount(argv[index + 1], "--max-width");
          if (maxWidth > 4) throw std::invalid_argument("--max-width exceeds 4");
        } else if (option == "--fused-only") {
          if (std::string_view(argv[index + 1]) != "1")
            throw std::invalid_argument("--fused-only takes 1");
          fusedOnly = true;
        }
        else if (option == "--kv-format") {
          const std::string_view value(argv[index + 1]);
          if (value != "int8" && value != "bf16")
            throw std::invalid_argument("--kv-format takes int8 or bf16");
          format = value == "int8" ? kv::Format::Int8 : kv::Format::BFloat16;
        } else if (option == "--weight-layout") {
          const std::string_view value(argv[index + 1]);
          if (value != "auto" && value != "affine" && value != "block")
            throw std::invalid_argument("--weight-layout takes auto, affine or block");
          blockWeights = value == "block";
        } else if (option == "--ane-ffn-share") {
          const std::string_view value(argv[index + 1]);
          if (value == "auto") {
            aneFfnCalibrate = true;
          } else {
            const char *text = argv[index + 1];
            char *end = nullptr;
            aneFfnShare = std::strtod(text, &end);
            if (end == text || *end || !(*aneFfnShare >= 0.0 && *aneFfnShare < 1.0))
              throw std::invalid_argument("--ane-ffn-share takes a share in [0, 1) or auto");
          }
        } else if (option == "--ane-ffn-minimum-rows")
          aneFfnMinimumRows = parseCount(argv[index + 1], "--ane-ffn-minimum-rows");
        else if (option == "--memory-cap-mib")
          memoryCapMiB = parseCount(argv[index + 1], "--memory-cap-mib");
        else
          throw std::invalid_argument("unknown option");
      }
      if (!memoryCapMiB)
        throw std::invalid_argument(
            "--memory-cap-mib is required; launch via the guarded recipe "
            "(make benchmark-decode-profile)");
      // The Neural Engine split allocates outside the backend's accounting,
      // so admission could never see it: auto calibration and a nonzero
      // given share are refused while the cap governs (an explicit 0 is a
      // no-op and allowed).
      if (aneFfnCalibrate || (aneFfnShare && *aneFfnShare != 0.0))
        throw std::invalid_argument(
            "--ane-ffn-share is unsupported with --memory-cap-mib: the "
            "Neural Engine allocates outside the backend's memory "
            "accounting (pass 0 or omit the option)");

      constexpr uint64_t MiB = 1024 * 1024;
      // Headroom the host keeps for everything but this process.
      constexpr uint64_t hostReserve = 6 * 1024 * MiB;
      metal::MetalBackend backend(argv[1]);
      const std::filesystem::path root(argv[2]);
      const uint64_t cap = std::min(
          uint64_t{memoryCapMiB} * MiB,
          backend.capabilities().recommendedMaxWorkingSetBytes);
      // Every buffer the backend allocates is admitted against the cap, the
      // host reserve and the system memory pressure; a refusal throws out of
      // the allocation, before Metal commits the memory.
      const std::function<void(uint64_t)> admission =
          [&backend, cap](uint64_t pending) {
        const auto stats = backend.memoryStats();
        const uint64_t used =
            std::max(stats.allocatedBytes, stats.deviceCurrentAllocatedBytes);
        const auto available = queryHostAvailableMemory();
        if (querySystemMemoryPressure() != MemoryPressure::Normal ||
            !available || *available < hostReserve ||
            pending > *available - hostReserve || used > cap ||
            pending > cap - used) {
          throw std::runtime_error(
              "decode-profile memory admission denied "
              "(cap, host reserve, or pressure)");
        }
      };
      BackendInstrumentation::setBufferAdmission(backend, admission);
      admission(0);
      model::ModelPackage model =
          model::loadModelPackage(backend, root, model::inspectModelPackage(root), blockWeights);
      admission(0);
      ops::ExecutionPlans operators(backend.capabilities());

      const std::vector<uint32_t> prompt =
          promptFile ? filePrompt(promptFile) : chatPrompt(promptTokens);
      std::vector<uint32_t> mixedPrompt;
      size_t mixedPromptTokens = 0;
      if (mixedRows) {
        if (mixedRows > model::ExecutionLimits::prefillTokenBudget)
          throw std::invalid_argument("--mixed-rows exceeds the prefill token budget");
        mixedPromptTokens = size_t(mixedRows) * (mixedRounds + 1);
        mixedPrompt = promptFile ? filePrompt(promptFile) : chatPrompt(mixedPromptTokens);
        if (mixedPrompt.size() < mixedPromptTokens)
          throw std::invalid_argument("prompt file is too short for the mixed probe");
      }
      // Enough Page32 pages for measured lanes, the mixed prompt, and their
      // generated rows.
      const uint32_t promptStorageTokens = static_cast<uint32_t>(
          std::max(prompt.size(), mixedPromptTokens));
      const uint32_t pagesPerLane =
          (promptStorageTokens + 256 +
           model::ExecutionLimits::targetVerifyRows) /
              kv::kPageTokens +
          2;
      // Whole extents of the largest size the pool rule picks, as a large
      // pool's would be.
      const kv::Layout kvLayout = model.targetKvLayout(format);
      const uint32_t extentPages = kvLayout.maximumExtentPages();
      const uint32_t laneCount = mixedRows ? 4 : maxWidth;
      const uint32_t pageCount =
          (pagesPerLane * laneCount + extentPages - 1) / extentPages * extentPages;
      MemoryGovernor governor(backend, cap, hostReserve,
                              queryHostAvailableMemory, 0);
      kv::PageStorage pages(backend, governor.allocationAdmission(), kvLayout,
                            pageCount, extentPages);
      for (uint32_t extent = 0; extent < pageCount / extentPages; ++extent) {
        if (!pages.allocateExtent(extent))
          throw std::runtime_error("could not allocate the KV extents");
      }
      model::CompositeStateStorage states(backend,
                                      governor.allocationAdmission(),
                                      model.stateLayout(), nullptr);

      // The prefill FFN's Neural Engine split (--ane-ffn-share), prepared as
      // a start prepares it (engine::startAneFfn, engine::finishAneFfn once
      // the runtime has prefilled a full chunk on the GPU alone): a given
      // share serves without calibrating, "auto" calibrates once and
      // remembers. The pages above are already committed, so the memory plan
      // here only checks the split leaves the model's own footprint room,
      // not the pool's.
      engine::AneFfnStart started;
      std::unique_ptr<ops::FfnSplit> aneFfn;
      if (aneFfnShare || aneFfnCalibrate) {
        if (aneFfnCalibrate && aneFfnMinimumRows)
          throw std::invalid_argument(
              "--ane-ffn-minimum-rows takes a share given by --ane-ffn-share");
        const model::ModelMemoryPlan executorPlan =
            model::plannedRuntimeMemory(backend.capabilities(), model, operators, format);
        const auto planMemory = [&](uint64_t aneFfnBytes) {
          ModelMemoryFootprint footprint{model.targetActualAllocatedBytes(),
                                         model.draftActualAllocatedBytes(),
                                         model.visionActualAllocatedBytes(),
                                         executorPlan,
                                         model.descriptor.draft.kind != model::DraftKind::Null,
                                         0, aneFfnBytes};
          ModelMemoryProfile profile{model.name(), model.maximumContextTokens(),
                                     model.targetKvLayout(format), footprint};
          return evaluateEngineMemoryPlan(backend.capabilities(), profile, 0);
        };
        const engine::AneFfnSetting setting =
            aneFfnCalibrate
                ? engine::AneFfnSetting{}
                : engine::AneFfnSetting::fromGiven(aneFfnShare, aneFfnMinimumRows);
        started = engine::startAneFfn(
            engine::aneFfnModel(backend, model, operators, format, "decode-profile", {}),
            setting, 0, planMemory, {});
        std::printf("ane-ffn %s: %s\n",
                    std::string(engine::aneFfnOutcomeName(started.outcome.kind)).c_str(),
                    started.outcome.reason.c_str());
        if (started.outcome.kind == engine::AneFfnOutcome::Kind::Unavailable)
          throw std::runtime_error("the Neural Engine split is unavailable: " + started.outcome.reason);
        aneFfn = std::move(started.split);
      }
      model::RuntimeContext context{backend, model, pages, states, operators, aneFfn.get()};
      model::Runtime executor(context);
      admission(0);
      // A split the start left pending is set up once the runtime has
      // prefilled a full chunk on the GPU alone, whose GPU time gives the
      // mixer, on the runtime's own prefill buffers, which then takes it.
      if (started.outcome.kind == engine::AneFfnOutcome::Kind::Pending) {
        const double before = executor.telemetry().totalPrefillGpuSeconds;
        admission(0);
        static_cast<void>(executor.warmupPrefill(ops::FfnSplit::kMaximumRows));
        const double prefillMilliseconds =
            1000.0 * (executor.telemetry().totalPrefillGpuSeconds - before);
        engine::AneFfnTiming timing;
        timing.buffers = [&](const engine::AneFfnTiming::Use &use) { executor.withPrefillFfn(use); };
        engine::AneFfnFinished finished = engine::finishAneFfn(
            engine::aneFfnModel(backend, model, operators, format, "decode-profile", timing),
            started, prefillMilliseconds, {});
        std::printf("ane-ffn-finished %s: %s\n",
                    std::string(engine::aneFfnOutcomeName(finished.outcome.kind)).c_str(),
                    finished.outcome.reason.c_str());
        if (finished.outcome.kind == engine::AneFfnOutcome::Kind::Unavailable)
          throw std::runtime_error("the Neural Engine split is unavailable: " + finished.outcome.reason);
        aneFfn = std::move(finished.split);
        executor.setAneFfn(aneFfn.get());
      }

      std::printf("device %s, %u prompt tokens, %u cycles per width\n",
                  backend.capabilities().deviceName.c_str(), promptTokens,
                  cycles);

      std::array<Lane, 4> lanes;
      for (uint32_t index = 0; index < maxWidth; ++index) {
        lanes[index] = {index + 1, index, 0,
                        pageRange(index * pagesPerLane, pagesPerLane), 1, {}, {}};
      }
      // Warm prefill and B1 decode with real work before measuring.
      admission(0);
      const std::span<const uint32_t> warmPrompt(prompt);
      prefill(executor, lanes[0], fusedOnly ? warmPrompt.first(std::min<size_t>(
          warmPrompt.size(), model::ExecutionLimits::prefillTokenBudget)) : warmPrompt);
      admission(0);
      static_cast<void>(decodeCycle(backend, executor, std::span<Lane>(&lanes[0], 1)));
      executor.end(lanes[0].id);

      // Prefill: fused timing first, then the attributed replay. Both cover
      // every chunk of the prompt.
      const double prefillBefore = executor.telemetry().totalPrefillGpuSeconds;
      admission(0);
      const auto prefillStart = std::chrono::steady_clock::now();
      prefill(executor, lanes[0], prompt);
      const double prefillWall =
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        prefillStart)
              .count();
      const double prefillFused =
          executor.telemetry().totalPrefillGpuSeconds - prefillBefore;
      std::printf("prefill %u rows: fused gpu %.2f ms, wall %.2f ms\n",
                  promptTokens, prefillFused * 1e3, prefillWall * 1e3);
      if (!fusedOnly) executor.end(lanes[0].id);
      if (!fusedOnly && aneFfn && aneFfn->splits(std::min<uint32_t>(
              prompt.size(), model::ExecutionLimits::prefillTokenBudget))) {
        // A chunk the Neural Engine split takes encodes event steps, which
        // dispatch profiling cannot replay — the fused time above is the
        // split's measure. The lane still wants a live request for the B1
        // cycles, as the profiled prefill's would leave it.
        std::printf("prefill %u rows: dispatch profiling skipped (Neural Engine split)\n",
                    promptTokens);
        admission(0);
        prefill(executor, lanes[0], prompt);
      } else if (!fusedOnly) {
        BackendInstrumentation::setDispatchProfiling(backend, true);
        admission(0);
        prefill(executor, lanes[0], prompt);
        BackendInstrumentation::setDispatchProfiling(backend, false);
        Table prefillTable;
        accumulate(prefillTable,
                   BackendInstrumentation::takeDispatchProfile(backend));
        print("prefill " + std::to_string(promptTokens) + " rows", prefillTable,
              1.0, prefillFused);
      }

      auto profileWidth = [&](const char *title, std::span<Lane> active) {
        std::vector<CycleTiming> fused;
        for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
          admission(0);
          fused.push_back(decodeCycle(backend, executor, active));
        }
        std::sort(fused.begin(), fused.end(),
                  [](const CycleTiming &left, const CycleTiming &right) {
                    return left.gpuSeconds < right.gpuSeconds;
                  });
        const CycleTiming median = fused[fused.size() / 2];
        uint64_t tokens = 0;
        double gpuTotal = 0.0, wallTotal = 0.0;
        for (const CycleTiming &cycle : fused) {
          tokens += cycle.tokens;
          gpuTotal += cycle.gpuSeconds;
          wallTotal += cycle.wallSeconds;
        }
        std::printf("\n%s: median fused gpu %.2f ms, wall %.2f ms, %llu "
                    "command(s) per cycle, %.1f tokens/gpu s, %.1f tokens/wall s\n",
                    title, median.gpuSeconds * 1e3, median.wallSeconds * 1e3,
                    static_cast<unsigned long long>(median.commands),
                    tokens / gpuTotal, tokens / wallTotal);
        if (fusedOnly) return;
        BackendInstrumentation::setDispatchProfiling(backend, true);
        for (uint32_t cycle = 0; cycle < cycles; ++cycle) {
          admission(0);
          static_cast<void>(decodeCycle(backend, executor, active));
        }
        BackendInstrumentation::setDispatchProfiling(backend, false);
        Table table;
        accumulate(table,
                   BackendInstrumentation::takeDispatchProfile(backend));
        print(title, table, cycles, median.gpuSeconds);
      };
      profileWidth("B1 decode cycle", std::span<Lane>(&lanes[0], 1));
      // Add one lane at a time so M16 and M24 paths are measured too.
      for (uint32_t index = 1; index < maxWidth; ++index) {
        admission(0);
        prefill(executor, lanes[index], prompt);
        const std::string title = "B" + std::to_string(index + 1) + " decode cycle";
        profileWidth(title.c_str(), std::span<Lane>(lanes.data(), index + 1));
      }

      if (mixedRows) {
        std::printf("\nmixed probe: %u prefill rows after every %u B1 decode cycle(s), %u rounds\n",
                    mixedRows, mixedDecodePerPrefill, mixedRounds);
        // Lane three is the spare prefill lane. At width four its profiling
        // request occupies the state lane, so retire that request first.
        if (maxWidth == 4 && lanes[3].id) {
          executor.end(lanes[3].id);
          lanes[3].id = 0;
        }
        uint64_t mixedRequestId = 100;
        auto freshPrefillLane = [&]() {
          Lane lane{mixedRequestId++, 3, 0,
                    pageRange(3 * pagesPerLane, pagesPerLane), 1, {}, {}};
          beginLane(executor, lane, mixedPrompt);
          return lane;
        };
        auto prefillRows = [&](Lane &lane, uint32_t offset) {
          const auto started = std::chrono::steady_clock::now();
          prefillChunk(executor, lane, mixedPrompt, offset, mixedRows);
          return CycleTiming{executor.telemetry().lastPrefillGpuSeconds,
                             std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - started)
                                 .count(),
                             mixedRows, 1};
        };
        auto totalTiming = [](const std::vector<CycleTiming> &steps) {
          CycleTiming total;
          for (const CycleTiming &step : steps) {
            total.gpuSeconds += step.gpuSeconds;
            total.wallSeconds += step.wallSeconds;
            total.tokens += step.tokens;
            total.commands += step.commands;
          }
          return total;
        };
        std::span<Lane> decodeLane(&lanes[0], 1);
        std::vector<CycleTiming> isolatedDecode;
        const uint32_t decodeCount = mixedDecodePerPrefill * mixedRounds;
        for (uint32_t index = 0; index < decodeCount; ++index) {
          admission(0);
          isolatedDecode.push_back(decodeCycle(backend, executor, decodeLane));
        }
        std::vector<CycleTiming> isolatedPrefill;
        {
          Lane lane = freshPrefillLane();
          admission(0);
          static_cast<void>(prefillRows(lane, 0)); // warm this row shape
          for (uint32_t round = 0; round < mixedRounds; ++round) {
            admission(0);
            isolatedPrefill.push_back(
                prefillRows(lane, (round + 1) * mixedRows));
          }
          executor.end(lane.id);
        }
        std::vector<CycleTiming> alternatingDecode;
        std::vector<CycleTiming> alternatingPrefill;
        double alternatingWall = 0.0;
        {
          Lane lane = freshPrefillLane();
          admission(0);
          static_cast<void>(prefillRows(lane, 0)); // warm this row shape
          for (uint32_t round = 0; round < mixedRounds; ++round) {
            for (uint32_t index = 0; index < mixedDecodePerPrefill; ++index) {
              admission(0);
              alternatingDecode.push_back(decodeCycle(backend, executor, decodeLane));
            }
            admission(0);
            alternatingPrefill.push_back(
                prefillRows(lane, (round + 1) * mixedRows));
          }
          executor.end(lane.id);
        }
        for (const CycleTiming &step : alternatingDecode)
          alternatingWall += step.wallSeconds;
        for (const CycleTiming &step : alternatingPrefill)
          alternatingWall += step.wallSeconds;
        const CycleTiming decodeTotal = totalTiming(isolatedDecode);
        const CycleTiming prefillTotal = totalTiming(isolatedPrefill);
        const CycleTiming alternatingDecodeTotal = totalTiming(alternatingDecode);
        const CycleTiming alternatingPrefillTotal = totalTiming(alternatingPrefill);
        const double isolatedGpu = decodeTotal.gpuSeconds + prefillTotal.gpuSeconds;
        const double isolatedWall = decodeTotal.wallSeconds + prefillTotal.wallSeconds;
        const double alternatingGpu =
            alternatingDecodeTotal.gpuSeconds + alternatingPrefillTotal.gpuSeconds;
        std::printf("mixed isolated decode %u cycles: gpu %.2f ms, wall %.2f ms\n",
                    decodeCount, decodeTotal.gpuSeconds * 1e3,
                    decodeTotal.wallSeconds * 1e3);
        std::printf("mixed isolated prefill %u chunks: gpu %.2f ms, wall %.2f ms\n",
                    mixedRounds, prefillTotal.gpuSeconds * 1e3,
                    prefillTotal.wallSeconds * 1e3);
        std::printf("mixed alternating same work: gpu %.2f ms, wall %.2f ms; "
                    "isolated-sum gpu %.2f ms, wall %.2f ms; gpu overhead %.2f ms\n",
                    alternatingGpu * 1e3, alternatingWall * 1e3,
                    isolatedGpu * 1e3, isolatedWall * 1e3,
                    (alternatingGpu - isolatedGpu) * 1e3);
      }

      admission(0);
      for (Lane &lane : std::span(lanes).first(maxWidth)) {
        if (lane.id) executor.end(lane.id);
      }
      if (dumpTokens) {
        FILE *file = std::fopen(dumpTokens, "wb");
        if (!file) throw std::runtime_error("cannot open --dump-tokens path");
        for (const Lane &lane : lanes)
          static_cast<void>(std::fwrite(lane.emitted.data(), sizeof(uint32_t),
                                        lane.emitted.size(), file));
        std::fclose(file);
      }
      const auto finalStats = backend.memoryStats();
      std::printf("peak memory: %llu accounted bytes, %llu device bytes\n",
                  static_cast<unsigned long long>(finalStats.peakAllocatedBytes),
                  static_cast<unsigned long long>(finalStats.devicePeakAllocatedBytes));
      return 0;
    } catch (const std::exception &error) {
      std::cerr << "decode-profile: " << error.what() << '\n';
      return 1;
    }
  }
}
