#pragma once

#include "metal/CommandGraph.hpp"
#include "metal/MetalBackend.hpp"
#include "ops/Sampling.hpp"

#include <array>
#include <cstdint>
#include <span>

namespace richengine::ops {

struct DraftSelectorWorkspace final {
  uint64_t partialIdsBytes = 0;
  uint64_t partialValuesBytes = 0;
  uint64_t candidatesBytes = 0;
  uint64_t unaryBytes = 0;
  uint64_t proposalProbabilitiesBytes = 0;
};

// Extra operands only LiLiCorr's scorer consumes. `anchors` is indexed by
// dispatch lane but each entry is the lane's persistent state-lane anchor
// row. `scratch` is the packed lanes' LILICORR_SCRATCH_STRIDE image.
struct DraftLiLiCorrBuffers final {
  metal::MetalBuffer finalHidden;
  metal::MetalBuffer tokenEmbedding;
  uint32_t tokenEmbeddingFormat = 0;
  metal::MetalBuffer scratch;
  std::array<metal::MetalBuffer, RICHENGINE_MAXIMUM_BATCH_WIDTH> anchors{};
};

struct DraftSelectorBuffers final {
  // fp32 [rows][vocabulary].
  metal::MetalBuffer logits;
  metal::MetalBuffer partialIds;
  metal::MetalBuffer partialValues;
  metal::MetalBuffer candidates;
  metal::MetalBuffer unary;
  metal::MetalBuffer selectorHidden;
  metal::MetalBuffer uniforms;
  metal::MetalBuffer proposedTokens;
  metal::MetalBuffer proposalProbabilities;
  // fp32 [lanes][RICHENGINE_DRAFT_PROPOSAL_TOKENS]: each lane's confidence at
  // each proposal position, the largest probability among the position's
  // candidates (VerifyRowsParams in metal/abi/Sampling.h), which the verify
  // row budget reads. The chain-mode select kernels write it; the tree
  // variants do not.
  metal::MetalBuffer confidence;
  // Tree-verify tables (draft_select_tree): per lane the node descriptors,
  // node tokens and node count of its verify tree
  // (RICHENGINE_TREE_VERIFY_NODES stride). Unused by chain-only selection.
  metal::MetalBuffer treeNodes;
  metal::MetalBuffer treeTokens;
  metal::MetalBuffer treeCounts;
  // The lanes' packed draft input rows (DraftInputTokens): row 0 of each
  // lane's query stride is its anchor. The DSpark kernels read the anchor
  // from here rather than the parameter block, so a GPU-chained predraft
  // (whose anchor the encode cannot know) selects correctly; the host paths
  // write the same token there.
  metal::MetalBuffer draftInput;
  // qwen4exp DMTP greedy chain mode: draftInput row 1 carries the native T1,
  // which chain proposal 0 repeats while the tail walk shifts one row.
  bool dmtp = false;
  // Non-null only for LiLiCorr; the other draft kinds ignore it.
  const DraftLiLiCorrBuffers *lilicorr = nullptr;
  // The chained MTP lanes' written pass counts, when the runtime supplies
  // them. Empty selects the draft layout's unconditional chain depth.
  std::span<const uint32_t> passLimits{};
};

// What a decode cycle's verify rows follow (DraftSelector::addVerifyRows,
// VerifyRowsParams): the acceptance model logit(p) = slope *
// logit(confidence) + intercepts[position], and costs[R], the cost of a
// cycle whose lanes verify R rows in all, for R from the lane count to
// sixteen rows a lane, in any unit. With everyRow, each lane verifies its
// maximum instead.
struct VerifyRowsModel final {
  static constexpr uint32_t kCosts =
      RICHENGINE_DRAFT_QUERY_ROWS * RICHENGINE_MAXIMUM_BATCH_WIDTH + 1;
  float slope = 1.0F;
  std::array<float, RICHENGINE_DRAFT_PROPOSAL_TOKENS> intercepts{};
  std::array<float, kCosts> costs{};
  bool everyRow = true;
};

// The draft's selector codebooks, which score the edge from a proposal
// position's predecessor candidate to each of its candidates.
struct DraftCodebooks final {
  metal::MetalBuffer predecessor;
  metal::MetalBuffer successor;
};

// A DSpark draft's Markov head: the previous-token feature table
// (markov_w1, [vocabulary][rank]) and the bias projection (markov_w2,
// [vocabulary][rank]), both bf16 row-major. rank is the head's declared
// markov_rank — RICHENGINE_DRAFT_SELECTOR_RANK on the shipped drafts,
// 512 on Nemotron-3.5-Lightning's — which the edge kernel reads from the
// batch parameters rather than a compiled constant.
struct DraftMarkovHead final {
  metal::MetalBuffer embedding;
  metal::MetalBuffer projection;
  uint32_t rank = RICHENGINE_DRAFT_SELECTOR_RANK;
};

// The DFlash draft's proposal policy (draft_select_* in
// metal/kernels/decode/sampling.metal): each lane keeps the
// RICHENGINE_DRAFT_CANDIDATES most likely draft tokens of every proposal
// position, scores each candidate with its edge from the previous position's
// choice, and walks the RICHENGINE_DRAFT_PROPOSAL_TOKENS positions greedily or,
// for a sampling lane, drawing at its temperature.
class DraftSelector final {
public:
  // vocabulary is the token bound; logitsStride the row stride of the logits
  // buffer the top-16 kernels index — a padded vocabulary's storage stride.
  explicit DraftSelector(uint32_t vocabulary, uint32_t logitsStride = 0);

  // Exact scratch/output bytes for that many proposal positions.
  [[nodiscard]] static DraftSelectorWorkspace workspace(uint32_t positions);

  void add(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
           const DraftCodebooks &codebooks, std::span<const uint32_t> anchors,
           std::span<const SamplingPolicy> policies,
           uint32_t queryRows =
               RICHENGINE_DRAFT_QUERY_ROWS) const;
  // Greedy DMTP chain: native T1 at proposal 0, DFlash tail rows after it.
  void addDmtp(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
               const DraftCodebooks &codebooks,
               std::span<const uint32_t> anchors,
               std::span<const SamplingPolicy> policies,
               uint32_t queryRows =
                   RICHENGINE_DRAFT_QUERY_ROWS) const;
  // The same pipeline plus draft_select_tree, which emits each lane's verify
  // tree tables. treeMask marks the lanes whose comb leaves are emitted
  // (greedy lanes of a tree-capable draft); other lanes get a linear table.
  void addTree(metal::CommandGraph &graph, const DraftSelectorBuffers &buffers,
               const DraftCodebooks &codebooks,
               std::span<const uint32_t> anchors,
               std::span<const SamplingPolicy> policies,
               uint32_t treeMask,
               uint32_t queryRows =
                   RICHENGINE_DRAFT_QUERY_ROWS) const;
  // The plain DFlash draft's selection (draft_select_top16_sharded +
  // draft_select_plain): per position the best or a drawn candidate of the
  // draft logits, with no predecessor/successor codebooks. The codebookless
  // buffers' selectorHidden and unary are unused.
  void addPlain(metal::CommandGraph &graph,
                const DraftSelectorBuffers &buffers,
                std::span<const uint32_t> anchors,
                std::span<const SamplingPolicy> policies,
                uint32_t queryRows =
                    RICHENGINE_DRAFT_QUERY_ROWS,
                uint32_t rowOffset = 0) const;
  // The same plain selection ending in draft_select_plain_tree: treeMask
  // lanes additionally write each position's rank-1 candidate as a sibling
  // leaf of the verify comb.
  void addPlainTree(metal::CommandGraph &graph,
                    const DraftSelectorBuffers &buffers,
                    std::span<const uint32_t> anchors,
                    std::span<const SamplingPolicy> policies,
                    uint32_t treeMask,
                    uint32_t queryRows =
                        RICHENGINE_DRAFT_QUERY_ROWS,
                    uint32_t rowOffset = 0) const;
  // The DSpark draft's selection (dspark_select_top16_sharded +
  // draft_select_dspark_markov): like the plain path, but position p reads
  // logits row p + rowOffset (0 on anchor-first drafts, whose anchor row
  // already predicts a token; 1 on bonus-anchor ones, whose anchor row
  // reproduces the anchor like a DFlash draft's) and each position's
  // candidates are rescored with the Markov bias of the previously sampled
  // token. The walk scores its four slots per lane against the chosen
  // predecessor inline — only that one predecessor row is ever read — so no
  // edge table pass or pool-squared scratch is needed. selectorHidden is
  // unused; unary holds the merged top-16 logits.
  void addDSpark(metal::CommandGraph &graph,
                 const DraftSelectorBuffers &buffers,
                 const DraftMarkovHead &markov,
                 std::span<const uint32_t> anchors,
                 std::span<const SamplingPolicy> policies,
                 uint32_t queryRows =
                     RICHENGINE_DRAFT_QUERY_ROWS,
                 uint32_t rowOffset = 0) const;
  // The same DSpark pipeline ending in draft_select_dspark_markov_tree,
  // which emits each lane's verify tree tables: the chain plus, for lanes
  // in treeMask, every position's biased runner-up as a sibling leaf.
  void addDSparkTree(metal::CommandGraph &graph,
                    const DraftSelectorBuffers &buffers,
                    const DraftMarkovHead &markov,
                    std::span<const uint32_t> anchors,
                    std::span<const SamplingPolicy> policies,
                    uint32_t treeMask,
                    uint32_t queryRows =
                        RICHENGINE_DRAFT_QUERY_ROWS,
                    uint32_t rowOffset = 0) const;
  // The DFlash2 selector over the whole shard pool
  // (dflash_select_pool_edges + the shared draft_select_dspark pool walk):
  // the hidden-conditioned codebook edge scores all 128 partial slots per
  // position instead of the merged top-16, so a pick the merge truncated can
  // still win the walk. Greedy batches only — a sampled lane's residual draw
  // stages kDraftCandidates entries, so callers must check the policies
  // first. candidates and unary are unused.
  void addPool(metal::CommandGraph &graph,
               const DraftSelectorBuffers &buffers,
               const DraftCodebooks &codebooks,
               std::span<const uint32_t> anchors,
               std::span<const SamplingPolicy> policies,
               uint32_t queryRows =
                   RICHENGINE_DRAFT_QUERY_ROWS) const;
  // The same pool pipeline ending in the shared draft_select_dspark_tree
  // walk: treeMask lanes get each position's biased pool runner-up as a
  // sibling leaf.
  void addPoolTree(metal::CommandGraph &graph,
                   const DraftSelectorBuffers &buffers,
                   const DraftCodebooks &codebooks,
                   std::span<const uint32_t> anchors,
                   std::span<const SamplingPolicy> policies,
                   uint32_t treeMask,
                   uint32_t queryRows =
                       RICHENGINE_DRAFT_QUERY_ROWS) const;
  // After the selector: each lane's verify rows (a uint32 per lane in
  // `verifyRows`) by `model` from its confidences, at most
  // maximumRows[lane] of them (its live rows). confMin, when nonzero,
  // additionally caps a lane at its confidence prefix (VerifyRowsParams's
  // conf_min, RICHENGINE_DRAFT_CONF_MIN).
  static void addVerifyRows(metal::CommandGraph &graph,
                            const metal::MetalBuffer &confidence,
                            const metal::MetalBuffer &verifyRows,
                            const VerifyRowsModel &model,
                            std::span<const uint32_t> maximumRows,
                            float confMin = 0.0F);

private:
  uint32_t vocabulary_ = 0;
  uint32_t logitsStride_ = 0;
};

} // namespace richengine::ops
