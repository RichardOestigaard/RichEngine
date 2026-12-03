#include "TestChecks.hpp"
#include "metal/abi/MoE.h"
#include "model/WeightLayout.hpp"
#include "ops/DraftSelector.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/Sampling.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

using richengine::test::require;

template <class Function> void rejects(Function function) {
  try {
    (void)function();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid workspace request was accepted");
}

void attention() {
  using namespace richengine;
  for (const uint32_t queryHeads : {16U, 24U}) {
    kv::Layout layout{1, queryHeads == 16 ? 2U : 4U, 256};
    layout.attentionCore =
        queryHeads == 16 ? kv::Core::Kv2Group8 : kv::Core::Kv4Group6;
    uint32_t maximumSlots = 0;
    for (uint32_t rows = 1; rows <= 2048; ++rows) {
      // Split counts decrease as the M8 tile count grows, so a shorter
      // request can need more scratch than the exact requested row count.
      const uint32_t tiles = (rows + 7) / 8;
      const uint32_t splits = std::clamp(32U / tiles, 1U, 32U);
      maximumSlots = std::max(maximumSlots, tiles * splits);
      const auto workspace = ops::PagedAttention::prefillWorkspace(rows, queryHeads, layout);
      require(workspace.partialsBytes == uint64_t{maximumSlots} * 8 * queryHeads * 256 * 2,
              "prefill partial workspace differs from the maximum over actual row counts");
      require(workspace.statisticsBytes == uint64_t{maximumSlots} * 8 * queryHeads * 2 * 4,
              "prefill statistics workspace differs from the maximum over actual row counts");
      const auto plan = ops::PagedAttention::prefillPlan(rows, queryHeads, layout);
      require(workspace.partialsBytes >= plan.workspace.partialsBytes &&
                  workspace.statisticsBytes >= plan.workspace.statisticsBytes,
              "prefill workspace omitted the plan of its own rows");
    }
    const auto maximum = ops::PagedAttention::prefillWorkspace(2048, queryHeads, layout);
    require(maximum.partialsBytes == (queryHeads == 24 ? 24U : 16U) * uint64_t{1024 * 1024},
            "2048-row prefill partial workspace changed");
    for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
      const auto workspace =
          ops::PagedAttention::verifyWorkspace(lanes, queryHeads, layout);
      // The bound covers a tree lane's RICHENGINE_TREE_VERIFY_NODES row slots.
      const uint64_t values =
          uint64_t{lanes} * RICHENGINE_TREE_VERIFY_NODES *
          kv::kVerifyMaximumSplits * queryHeads;
      require(workspace.partialsBytes == values * 256 * 2,
              "verify partial workspace is not sized for the maximum split count");
      require(workspace.statisticsBytes == values * 2 * 4,
              "verify statistics workspace is not sized for the maximum split count");
    }
    rejects([&] { return ops::PagedAttention::prefillWorkspace(0, queryHeads, layout); });
    rejects([&] { return ops::PagedAttention::prefillWorkspace(2049, queryHeads, layout); });
    rejects([&] { return ops::PagedAttention::verifyWorkspace(0, queryHeads, layout); });
    rejects([&] { return ops::PagedAttention::verifyWorkspace(5, queryHeads, layout); });
    rejects([&] { return ops::PagedAttention::verifyWorkspace(1, 0, layout); });
  }
}

// Expert ids, route rows and grouped routes are uint32, routing weights fp32
// and activations bf16. The grouped input first holds the router's fp32
// scores, one row of 256 per token. The split prefill plan parks its gate in
// expertOutput, so that field spans the wider of the hidden and intermediate
// widths.
void checkMoe(richengine::ops::MoeWorkspace workspace,
              richengine::ops::MoeShape shape, uint32_t rows, uint32_t tileRows,
              uint32_t outputWidth) {
  using richengine::model::kBFloat16Bytes;
  constexpr uint64_t kRouterScores = 256;
  const uint64_t routes = uint64_t{rows} * shape.routesPerToken();
  const uint64_t tiles = richengine::ops::moeMaximumTiles(rows, shape, tileRows);
  const uint64_t grouped = tiles * tileRows;
  require(workspace.selectedExpertsBytes == routes * sizeof(uint32_t) &&
              workspace.routingWeightsBytes == routes * sizeof(float) &&
              workspace.tileDescriptorsBytes == tiles * sizeof(MoeTileDescriptor) &&
              workspace.tileCountBytes == sizeof(uint32_t) &&
              workspace.groupedRoutesBytes == grouped * sizeof(uint32_t) &&
              workspace.routeRowsBytes == routes * sizeof(uint32_t) &&
              workspace.groupedInputBytes == std::max(grouped * shape.hiddenSize * kBFloat16Bytes,
                                                      uint64_t{rows} * kRouterScores * sizeof(float)) &&
              workspace.expertIntermediateBytes ==
                  grouped * shape.expertIntermediateSize * kBFloat16Bytes &&
              workspace.expertOutputBytes == grouped * outputWidth * kBFloat16Bytes &&
              workspace.groupedSumsBytes == 0,
          "MoE workspace changed from baseline");
}

void moe() {
  using namespace richengine::ops;
  for (const MoeShape shape : {MoeShape{256, 8, 2, 512},
                               MoeShape{2048, 256, 8, 512}}) {
    const uint32_t splitWidth =
        std::max(shape.hiddenSize, shape.expertIntermediateSize);
    for (uint32_t rows = 1; rows <= 2048; ++rows)
      checkMoe(MoE::prefillPlan(shape, rows, {MoeExpertTile::M32}).workspace(), shape, rows, 32, splitWidth);
    const auto single = MoE::decodePlan(shape, 1, 8, {MoeExpertTile::M8}).workspace();
    for (uint32_t lanes = 1; lanes <= 4; ++lanes) {
      const auto workspace = MoE::decodePlan(shape, lanes, 8, {MoeExpertTile::M8}).workspace();
      checkMoe(workspace, shape, lanes * 8, 8, shape.hiddenSize);
      require(workspace.groupedInputBytes <= lanes * single.groupedInputBytes &&
                  workspace.tileDescriptorsBytes <=
                      lanes * single.tileDescriptorsBytes,
              "packed decode workspace exceeds per-lane allocation bound");
    }
    rejects([&] { return MoE::prefillPlan(shape, 0, {MoeExpertTile::M32}); });
    rejects([&] { return MoE::prefillPlan(shape, 2049, {MoeExpertTile::M32}); });
    rejects([&] { return MoE::decodePlan(shape, 0, 8, {MoeExpertTile::M8}); });
    rejects([&] { return MoE::decodePlan(shape, 5, 8, {MoeExpertTile::M8}); });
  }

  // MiniCPM5-MoE: a gated SwiGLU expert block whose shared expert routes at
  // constant weight 1. It must not take Nemotron's dense shared passes; its
  // shared rows join the grouped tiles as expert id `experts`.
  const MoeShape miniCpm5{2048, 160, 16, 512, WeightLayout::Block32,
                          GGUF_FMT_AF4, true, false, true, 512, 3.66F};
  require(miniCpm5.valid() && !miniCpm5.usesDenseSharedExpert(),
          "MiniCPM5-MoE shared-expert semantics changed");
  checkMoe(MoE::prefillPlan(miniCpm5, 128, {MoeExpertTile::M32}).workspace(),
           miniCpm5, 128, 32,
           std::max(miniCpm5.hiddenSize, miniCpm5.expertIntermediateSize));
  const auto miniDecode =
      MoE::decodePlan(miniCpm5, 1, 8, {MoeExpertTile::M8}).workspace();
  checkMoe(miniDecode, miniCpm5, 8, 8, miniCpm5.hiddenSize);
  require(miniDecode.sharedInputBytes == 0,
          "grouped shared expert allocated dense-pass input scratch");

  // Nemotron's ungated unit-weight form keeps the dense shared passes.
  const MoeShape nemotron{2048, 128, 8, 768, WeightLayout::Block32,
                          GGUF_FMT_Q80, true, true, true, 1024, 2.5F};
  require(nemotron.valid() && nemotron.usesDenseSharedExpert(),
          "Nemotron shared-expert semantics regressed");
  require(MoE::decodePlan(nemotron, 1, 8, {MoeExpertTile::M8})
                  .workspace()
                  .sharedInputBytes != 0,
          "Nemotron dense shared expert lost its input scratch");
  rejects([] { return MoE::prefillPlan({}, 1, {MoeExpertTile::M32}); });
}

void sampling() {
  using richengine::ops::DraftSelector;
  using richengine::ops::Sampling;
  // Independent ABI formulas, including one lane and B1-B4 packed
  // extents. No backend, allocation or GPU graph is needed to size buffers.
  for (uint32_t rows : {1U, 8U, 16U, 24U, 32U,
                        std::numeric_limits<uint32_t>::max()}) {
    const auto workspace = Sampling::workspace(rows);
    const uint64_t count = rows;
    require(workspace.argmaxValuesBytes == count * 16 * 4 &&
                workspace.argmaxIndicesBytes == count * 16 * 4 &&
                workspace.partialMassesBytes == count * 16 * 12 &&
                workspace.vocabularyRowsBytes == count * 16 &&
                workspace.vocabularyRangesBytes == count * 256 * 8 &&
                workspace.vocabularyArrivalsBytes == count * 4,
            "target sampling workspace changed from the shipped 16-shard ABI");
  }
  for (uint32_t positions : {1U, 7U, 14U, 21U, 28U,
                             std::numeric_limits<uint32_t>::max()}) {
    const auto workspace = DraftSelector::workspace(positions);
    // Sixteen candidates and a 128-slot DSpark pool per position; the
    // partial values carry the larger of the candidates-squared DFlash edge
    // table and the pool-squared DSpark table behind the shard partials.
    const uint64_t candidates = uint64_t{positions} * 16;
    const uint64_t pool = uint64_t{positions} * 128;
    require(workspace.partialIdsBytes == candidates * 8 * 4 &&
                workspace.partialValuesBytes ==
                    (candidates * 8 +
                     std::max(candidates * 16, pool * 128)) * 4 &&
                workspace.candidatesBytes == candidates * 4 &&
                workspace.unaryBytes == candidates * 4 &&
                workspace.proposalProbabilitiesBytes == pool * 4,
            "draft sampling workspace changed from the shipped 8-shard ABI");
  }
  rejects([] { return Sampling::workspace(0); });
  rejects([] { return DraftSelector::workspace(0); });
}

} // namespace

int main() {
  try {
    attention();
    moe();
    sampling();
    std::cout << "operator workspace: PASS\n";
  } catch (const std::exception &error) {
    std::cerr << "operator workspace: FAIL: " << error.what() << '\n';
    return 1;
  }
}
