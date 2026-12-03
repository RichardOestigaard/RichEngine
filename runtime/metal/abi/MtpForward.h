#pragma once

// Parameters of the standalone Qwen4exp native-MTP proof kernels
// (kernels/shared/mtp_forward.metal, model/Qwen4MtpRunner.cpp). These are
// deliberately small correctness kernels for the M3 reference slice, not the
// production continuation geometry.
#include "metal/abi/ExecutionGeometry.h"
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#define RICHENGINE_MTP_PROOF_MAX_TOKENS 16u
// Dense runner-scratch KV capacity. The proof kernels started at 16 tokens;
// the DMTP integration slice uses the same dense correctness layout as an
// explicitly bounded interim cache while target-page KV is still unwired.
// 2048 matches the indexer selection plane (4 * 512 blocks + 3 tail tokens).
#define RICHENGINE_MTP_PROOF_MAX_CONTEXT 2048u
#define RICHENGINE_MTP_HIDDEN 2560u
#define RICHENGINE_MTP_STREAMS 4u
#define RICHENGINE_MTP_WIDE_HIDDEN 10240u
#define RICHENGINE_MTP_HC_RANK 320u
#define RICHENGINE_MTP_HEADS 24u
#define RICHENGINE_MTP_KV_HEADS 2u
#define RICHENGINE_MTP_HEAD_DIM 256u
#define RICHENGINE_MTP_QGATE_DIM 512u
#define RICHENGINE_MTP_INDEXER_HEADS 4u
#define RICHENGINE_MTP_INDEXER_DIM 128u
#define RICHENGINE_MTP_INDEXER_PROJECTION 640u
#define RICHENGINE_MTP_INDEXER_BLOCK 4u
#define RICHENGINE_MTP_INDEXER_SELECTION 2051u
#define RICHENGINE_MTP_EXPERTS 512u
#define RICHENGINE_MTP_ROUTES 10u
#define RICHENGINE_MTP_EXPERT_INTERMEDIATE 640u
#define RICHENGINE_MTP_EXPERT_FUSED_INTERMEDIATE 1280u
#define RICHENGINE_MTP_MAX_PROOF_EXPERTS 64u

// rows/input/output plus one operation-specific word. Linear kernels use the
// first three fields; expert kernels use `extra` as the resident proof-expert
// slot count; indexer kernels use it as the sequence's block capacity.
struct MtpForwardParams {
  uint32_t rows;
  uint32_t inputSize;
  uint32_t outputSize;
  uint32_t extra;
};

static_assert(sizeof(MtpForwardParams) == 16,
              "MTP proof parameters are 16 bytes on both sides");

// Continuation proof geometry. Logical ordinals index the dense proof caches;
// checkpoint/RoPE positions travel in the input position rows themselves.
// contextStride is the probability-matrix column stride (normally the final
// sequence length so columns for not-yet-visible future tokens remain zero).
struct MtpForwardContinuationParams {
  uint32_t rows;
  uint32_t logicalStart;
  uint32_t contextStride;
  uint32_t maxBlocks;
};

static_assert(sizeof(MtpForwardContinuationParams) == 16,
              "MTP continuation parameters are 16 bytes on both sides");

// DMTP T1 head-input staging. dispatch lane i gathers state lane
// stateLanes[i]'s fp32 hmtp row into compact bf16 row i of the shared
// vocabulary-head input; rows lanes..rows-1 are zero padding for the decode
// tile's storage rows.
struct DmtpT1GatherParams {
  uint32_t rows;
  uint32_t lanes;
  uint32_t hidden;
  // Decode-head lane row stride. Row lane*rowStride is the lane's hmtp row;
  // the remaining activation rows are zero padding required by the decode GEMM.
  uint32_t rowStride;
  uint32_t stateLanes[RICHENGINE_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DmtpT1GatherParams) ==
                  16 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "DMTP T1 gather parameters match on host and shader sides");

// Greedy T1 extraction from the compact fp32 vocabulary rows. The winner of
// dispatch row i lands in the persistent token slot of stateLanes[i], so a
// later batch permutation cannot misattribute it.
struct DmtpT1ArgmaxParams {
  uint32_t lanes;
  uint32_t vocabulary;
  uint32_t stride;
  // Decode-head lane row stride. Lane i's real logits begin at
  // (i*rowStride)*stride; the stride's other rows are decode-tile padding.
  uint32_t rowStride;
  uint32_t stateLanes[RICHENGINE_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DmtpT1ArgmaxParams) ==
                  16 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "DMTP T1 argmax parameters match on host and shader sides");

// Row-1 T1 injection into a packed draft input. dispatch lane i reads the
// persistent token of stateLanes[i] and overwrites draftInput[i*queryRows+1].
struct DmtpDraftInputParams {
  uint32_t lanes;
  uint32_t queryRows;
  uint32_t stateLanes[RICHENGINE_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DmtpDraftInputParams) ==
                  8 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "DMTP draft input parameters match on host and shader sides");

// Row-1 conditioner inputs. hmtp is indexed by persistent state lane; the
// draft embedding rows are packed by dispatch lane at queryRows stride.
struct DmtpConditionerParams {
  uint32_t lanes;
  uint32_t queryRows;
  uint32_t hidden;
  float epsilon;
  uint32_t stateLanes[RICHENGINE_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(DmtpConditionerParams) ==
                  16 + 4 * RICHENGINE_MAXIMUM_BATCH_WIDTH,
              "DMTP conditioner parameters match on host and shader sides");
