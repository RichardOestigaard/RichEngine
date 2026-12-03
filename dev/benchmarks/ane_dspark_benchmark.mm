// DSpark backbone transport benchmark. Loads the fixed-shape CoreAI artifact,
// binds preallocated shared-memory tensors through the production bridge, and
// prices the same GPU/shared-event/ANE round trip the runtime would use.
//   ane-dspark-benchmark <metallib> <artifact.aimodel> [rounds]
#include "AwakeClock.hpp"
#include "ane/Handoff.hpp"
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "model/ane/DSparkBackbone.hpp"
#include "AneDSparkFixture.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

namespace {

using richengine::AwakeClock;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBackend;
using richengine::model::ane::DSparkGeometry;
using namespace richengine;

constexpr auto kHandoffBound = std::chrono::seconds(4);

double milliseconds(AwakeClock::duration duration) {
  return std::chrono::duration<double, std::milli>(duration).count();
}

double percentile(std::vector<double> values, double fraction) {
  std::sort(values.begin(), values.end());
  const size_t index = std::min(values.size() - 1,
                                size_t(std::ceil(fraction * double(values.size()))) - 1);
  return values[index];
}

double median(const std::vector<double> &values) { return percentile(values, 0.5); }

uint64_t checksum(const metal::MetalBuffer &buffer) {
  const auto *words = static_cast<const uint16_t *>(buffer.contents());
  uint64_t hash = 1469598103934665603ull;
  const uint64_t count = buffer.sizeBytes() / 2;
  for (uint64_t index = 0; index < count; ++index) {
    hash ^= words[index];
    hash *= 1099511628211ull;
  }
  return hash;
}

int run(MetalBackend &backend, const char *path, uint32_t rounds,
        const char *dumpPath = nullptr) {
  const DSparkGeometry geometry =
      model::ane::readDSparkArtifactContract(path).geometry;
  requireDSparkGeometry(geometry);
  const metal::MetalBuffer kick = backend.allocateBuffer(4, metal::BufferStorage::Shared, "kick");
  ane::Handoff handoff(backend, kHandoffBound);

  const auto openStart = AwakeClock::now();
  auto tracker = std::make_shared<model::StateAllocationTracker>();
  model::ane::DSparkBackbone backbone(backend, tracker, geometry, path, handoff.event());
  const double openMs = milliseconds(AwakeClock::now() - openStart);
  benchmark::fillHalfs(backbone.memory().embedded(), benchmark::elements(geometry, "embedded"), 1);
  benchmark::fillHalfs(backbone.memory().ropeCos(), benchmark::elements(geometry, "rope_cos"), 2);
  benchmark::fillHalfs(backbone.memory().ropeSin(), benchmark::elements(geometry, "rope_sin"), 3);
  benchmark::fillHalfs(backbone.memory().contextMask(), benchmark::elements(geometry, "context_mask"), 4);
  benchmark::fillHalfs(backbone.memory().blockMask(), benchmark::elements(geometry, "block_mask"), 5);
  std::memset(backbone.shadows().keys().contents(), 0, backbone.shadows().keys().sizeBytes());
  std::memset(backbone.shadows().values().contents(), 0, backbone.shadows().values().sizeBytes());
  std::memset(backbone.memory().finalHidden().contents(), 0, backbone.memory().finalHidden().sizeBytes());
  const auto startJob = [&](const metal::SharedEvent &event, uint64_t wait, uint64_t signal,
                            ane::Handoff::Report report) {
    backbone.enqueue(event, wait, signal, std::move(report));
  };

  const auto evaluate = [&] {
    // Mutate one scalar per round. Production inputs change in-place through
    // the shadow-ring writes; the transport itself performs no input copy.
    static_cast<_Float16 *>(backbone.memory().embedded().contents())[0] = _Float16(0.001f * float(handoff.next() & 0xff));
    CommandGraph graph;
    graph.add("residency_kick", {kick}, {1, 1, 1}, {1, 1, 1});
    const uint64_t ready = handoff.next(), done = handoff.next();
    graph.signal(handoff.event(), ready);
    graph.wait(handoff.event(), done);
    handoff.queue(ready, done, startJob);
    const auto start = AwakeClock::now();
    static_cast<void>(backend.submitCommandAsync(graph.command()).wait());
    const auto ran = handoff.finish();
    if (!ran) throw std::runtime_error("CoreAI DSpark evaluation failed: " + handoff.reason());
    const auto finish = AwakeClock::now();
    return std::pair{milliseconds(finish - start), milliseconds(ran->total)};
  };

  double firstWall = 0, firstAgent = 0;
  for (uint32_t index = 0; index < 3; ++index) {
    const auto [wall, agent] = evaluate();
    if (!index) firstWall = wall, firstAgent = agent;
  }
  std::vector<double> wallMs, agentMs;
  for (uint32_t round = 0; round < rounds; ++round) {
    const auto [wall, agent] = evaluate();
    wallMs.push_back(wall);
    agentMs.push_back(agent);
  }
  backbone.close();

  const double wall = median(wallMs), agent = median(agentMs);
  const uint64_t inputBytes = backbone.memory().embedded().sizeBytes() +
                              backbone.memory().ropeCos().sizeBytes() * 2 +
                              backbone.memory().contextMask().sizeBytes() +
                              backbone.memory().blockMask().sizeBytes() +
                              backbone.shadows().keys().sizeBytes() +
                              backbone.shadows().values().sizeBytes();
  std::printf("dspark CoreAI transport (%u rounds, function dspark_backbone_l%u)\n\n",
              rounds, geometry.lanes);
  std::printf("  geometry                       %ux%ux%u, %u layers, ring %u\n",
              geometry.lanes, geometry.queryRows, geometry.hiddenSize, geometry.layers,
              geometry.ringModulus);
  std::printf("  input/output MiB               %.2f / %.2f\n",
              double(inputBytes) / 1048576.0, double(backbone.memory().finalHidden().sizeBytes()) / 1048576.0);
  std::printf("  artifact open+warmup           %9.3f ms\n", openMs);
  std::printf("  first post-open wall/agent     %9.3f / %.3f ms\n", firstWall, firstAgent);
  std::printf("  wall p50/p95/min/max           %9.3f / %.3f / %.3f / %.3f ms\n",
              wall, percentile(wallMs, 0.95), *std::min_element(wallMs.begin(), wallMs.end()),
              *std::max_element(wallMs.begin(), wallMs.end()));
  std::printf("  agent p50/p95                  %9.3f / %.3f ms\n", agent, percentile(agentMs, 0.95));
  std::printf("  gpu+handoff overhead           %9.3f ms\n", wall - agent);
  std::printf("  evaluations/s                  %9.1f\n", 1000.0 / wall);
  std::printf("  output checksum                %016llx\n", (unsigned long long)checksum(backbone.memory().finalHidden()));
  if (dumpPath) {
    FILE *file = std::fopen(dumpPath, "wb");
    if (!file) throw std::runtime_error(std::string("cannot open dump path: ") + dumpPath);
    const uint64_t bytes = backbone.memory().finalHidden().sizeBytes();
    if (std::fwrite(backbone.memory().finalHidden().contents(), 1, bytes, file) != bytes)
      throw std::runtime_error("cannot write final-hidden dump");
    std::fclose(file);
  }
  return 0;
}

} // namespace

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    if (argc < 3 || argc > 5) {
      std::cerr << "usage: ane-dspark-benchmark <metallib> <artifact.aimodel> [rounds] [final-hidden.bin]\n";
      return 2;
    }
    try {
      MetalBackend backend(argv[1]);
      return run(backend, argv[2], argc > 3 ? uint32_t(std::stoul(argv[3])) : 30,
                 argc > 4 ? argv[4] : nullptr);
    } catch (const std::exception &error) {
      std::cerr << "ane-dspark-benchmark: " << error.what() << '\n';
      return 1;
    }
  }
}
