// Times the host side of a command without model weights: building a
// CommandGraph whose dispatches each bind N buffers and one parameter struct,
// submitCommandAsync up to its return, and graph destruction. Every dispatch
// runs one no-op kernel, so GPU time stays out of the measurement.
//
// usage: graph-encode-benchmark METALLIB [--dispatches N] [--repeat N]
#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using richengine::metal::CommandGraph;
using richengine::metal::MetalBuffer;

constexpr const char *kPipeline = "graph_encode_benchmark_noop_dispatch";
constexpr richengine::metal::DispatchSize kGroups{1, 1, 1};
constexpr uint32_t kWarmupGraphs = 3;
constexpr std::array<uint32_t, 8> kBindingCounts{3, 6, 9, 12, 18, 22, 25, 28};
constexpr uint32_t kMostBindings = 28;

struct Params { std::array<uint32_t, 16> values{}; };
using Buffers = std::array<MetalBuffer, kMostBindings>;

template <size_t... Index>
void addDispatch(CommandGraph &graph, const Buffers &buffers,
                 const Params &params, std::index_sequence<Index...>) {
  graph.add(kPipeline, {buffers[Index]...}, params, kGroups);
}

template <size_t Bindings>
void addDispatches(CommandGraph &graph, const Buffers &buffers,
                   uint32_t dispatches) {
  Params params;
  for (uint32_t dispatch = 0; dispatch < dispatches; ++dispatch) {
    params.values[0] = dispatch;
    addDispatch(graph, buffers, params,
                std::make_index_sequence<Bindings>{});
  }
}

void addDispatches(uint32_t bindings, CommandGraph &graph,
                   const Buffers &buffers, uint32_t dispatches) {
  switch (bindings) {
  case 3: return addDispatches<3>(graph, buffers, dispatches);
  case 6: return addDispatches<6>(graph, buffers, dispatches);
  case 9: return addDispatches<9>(graph, buffers, dispatches);
  case 12: return addDispatches<12>(graph, buffers, dispatches);
  case 18: return addDispatches<18>(graph, buffers, dispatches);
  case 22: return addDispatches<22>(graph, buffers, dispatches);
  case 25: return addDispatches<25>(graph, buffers, dispatches);
  case 28: return addDispatches<28>(graph, buffers, dispatches);
  default: throw std::logic_error("untimed binding count");
  }
}

double median(std::vector<double> values) {
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}
double nanoseconds(Clock::duration duration) {
  return std::chrono::duration<double, std::nano>(duration).count();
}

struct Figures { double build = 0, submit = 0, destroy = 0; };
Figures timeGraphs(richengine::metal::MetalBackend &backend,
                   const Buffers &buffers, uint32_t bindings,
                   uint32_t dispatches, uint32_t repeat) {
  std::vector<double> build, submit, destroy;
  for (uint32_t index = 0; index < kWarmupGraphs + repeat; ++index) {
    const auto start = Clock::now();
    auto graph = std::make_unique<CommandGraph>(dispatches);
    addDispatches(bindings, *graph, buffers, dispatches);
    const auto built = Clock::now();
    auto ticket = backend.submitCommandAsync(graph->dispatches());
    const auto submitted = Clock::now();
    static_cast<void>(ticket.wait());
    const auto released = Clock::now();
    graph.reset();
    const auto destroyed = Clock::now();
    if (index < kWarmupGraphs) continue;
    build.push_back(nanoseconds(built - start) / dispatches);
    submit.push_back(nanoseconds(submitted - built) / dispatches);
    destroy.push_back(nanoseconds(destroyed - released) / dispatches);
  }
  return {median(build), median(submit), median(destroy)};
}

uint32_t number(std::string_view text, std::string_view option) {
  uint32_t value = 0;
  const auto [end, error] =
      std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size() || !value)
    throw std::invalid_argument(std::string(option) + " takes a positive integer");
  return value;
}
} // namespace

int main(int argc, const char *argv[]) {
  try {
    if (argc < 2) {
      std::cerr << "usage: graph-encode-benchmark METALLIB [--dispatches N] [--repeat N]\n";
      return 64;
    }
    uint32_t dispatches = 1000, repeat = 25;
    for (int index = 2; index < argc; ++index) {
      const std::string_view option(argv[index]);
      if (index + 1 >= argc)
        throw std::invalid_argument(std::string(option) + " needs a value");
      if (option == "--dispatches") dispatches = number(argv[++index], option);
      else if (option == "--repeat") repeat = number(argv[++index], option);
      else throw std::invalid_argument("unknown option " + std::string(option));
    }
    richengine::metal::MetalBackend backend(argv[1]);
    Buffers buffers;
    for (MetalBuffer &buffer : buffers)
      buffer = backend.allocateBuffer(256, richengine::metal::BufferStorage::Shared,
                                      "graph-encode-benchmark");
    std::cout << std::fixed << std::setprecision(1) << dispatches
              << " dispatches a graph, median of " << repeat
              << " graphs, ns per dispatch\n"
              << "bindings     build    submit   destroy     total\n";
    for (const uint32_t bindings : kBindingCounts) {
      const Figures f = timeGraphs(backend, buffers, bindings, dispatches, repeat);
      std::cout << std::setw(8) << bindings << std::setw(10) << f.build
                << std::setw(10) << f.submit << std::setw(10) << f.destroy
                << std::setw(10) << f.build + f.submit + f.destroy << '\n';
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "graph-encode-benchmark: " << error.what() << '\n';
    return 1;
  }
}
