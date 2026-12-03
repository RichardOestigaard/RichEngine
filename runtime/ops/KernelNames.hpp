#pragma once

// The Metal pipeline names the host dispatch code encodes, one constant per
// kernel (CommandGraph::add takes std::string, so add sites wrap these in
// std::string(); helpers taking const char * take .data()). Names that end
// in "_" or feed suffixes (e.g. "_vh32", "_m32", a format tag) are stems the
// ops assemble into the compiled instantiations.
#include <string_view>

namespace richengine::ops {

// Sampling (decode/, verify/ kernels).
inline constexpr std::string_view kDecodeSamplePenalize = "decode_sample_penalize";
inline constexpr std::string_view kDecodeSamplePenalizeVerify = "decode_sample_penalize_verify";
inline constexpr std::string_view kDecodeHeadArgmaxReduceTiles = "decode_head_argmax_reduce_tiles";
inline constexpr std::string_view kDecodeHeadArgmaxReduceTilesGguf = "decode_head_argmax_reduce_tiles_gguf";
inline constexpr std::string_view kDecodeHeadArgmaxReduceTilesT256 = "decode_head_argmax_reduce_tiles_t256";
inline constexpr std::string_view kDecodeHeadArgmaxQ4KsplitWrite = "decode_head_argmax_q4_ksplit_write";
inline constexpr std::string_view kDecodeHeadArgmaxQ4KsplitFinish = "decode_head_argmax_q4_ksplit_finish";
inline constexpr std::string_view kDecodeSampleArgmaxSharded = "decode_sample_argmax_sharded";
inline constexpr std::string_view kDecodeSampleArgmaxReduce = "decode_sample_argmax_reduce";
inline constexpr std::string_view kDecodeSampleMassSharded = "decode_sample_mass_sharded";
inline constexpr std::string_view kDecodeSampleVocabularySearch = "decode_sample_vocabulary_search";
inline constexpr std::string_view kDecodeSampleVocabularyDraw = "decode_sample_vocabulary_draw";
inline constexpr std::string_view kDecodeAcceptDflash = "decode_accept_dflash";
// GPU-DFA constraint admission (kernels/decode/dfa.metal): row-state chain,
// token-walk next-state rows, committed-state advance and the commit-stage
// forced-span pair.
inline constexpr std::string_view kDecodeDfaMask = "decode_dfa_mask";
inline constexpr std::string_view kDecodeDfaMaskGrid = "decode_dfa_mask_grid";
inline constexpr std::string_view kDecodeDfaChain = "decode_dfa_chain";
inline constexpr std::string_view kDecodeDfaTrunc = "decode_dfa_truncate";
inline constexpr std::string_view kDecodeDfaArgmaxSharded = "decode_dfa_argmax_sharded";
inline constexpr std::string_view kDecodeDfaArgmaxReduce = "decode_dfa_argmax_reduce";
inline constexpr std::string_view kDecodeDfaAdvance = "decode_dfa_advance";
inline constexpr std::string_view kDecodeDfaForcedBytes = "decode_dfa_forced_bytes";
inline constexpr std::string_view kDecodeDfaForcedTokens = "decode_dfa_forced_tokens";
inline constexpr std::string_view kDecodeDfaSpanApply = "decode_dfa_span_apply";
inline constexpr std::string_view kDecodeAcceptTree = "decode_accept_tree";
// The RICHENGINE_DEVICE_VERIFY_PARAMS step bridge (kernels/decode/
// step_pack.metal): the committed step's last dispatch mirrors the
// acceptance results into the next step's device params block.
inline constexpr std::string_view kDecodeStepPack = "decode_step_pack";
// The GPU-chained predraft's staging pass (same file): the pack lanes just
// written become the next step's draft input rows and rotary positions.
inline constexpr std::string_view kDraftPredraftPack = "draft_predraft_pack";
inline constexpr std::string_view kDecodeLogitSoftcap = "decode_logit_softcap";
inline constexpr std::string_view kDecodeHeadArgmaxQ4 = "decode_head_argmax_q4";
inline constexpr std::string_view kTreeLeafPatch = "tree_leaf_patch";

// Draft attention heads and stages.
inline constexpr std::string_view kDraftConv = "draft_conv";
inline constexpr std::string_view kDraftConvH2048 = "draft_conv_h2048";
inline constexpr std::string_view kDraftConvH4096 = "draft_conv_h4096";
inline constexpr std::string_view kDraftConvH2560 = "draft_conv_h2560";
inline constexpr std::string_view kDraftResidualAdd = "draft_residual_add";
inline constexpr std::string_view kDraftAttentionQkv = "draft_attention_qkv";
inline constexpr std::string_view kDraftAttentionQkvQ16k2 = "draft_attention_qkv_q16k2";
inline constexpr std::string_view kDraftAttentionQkvQ32k8d64i = "draft_attention_qkv_q32k8d64i";
inline constexpr std::string_view kDraftAttentionQkvQ8k2d256 = "draft_attention_qkv_q8k2d256";
inline constexpr std::string_view kDraftAttentionQkvQ32k2 = "draft_attention_qkv_q32k2";
inline constexpr std::string_view kDraftAttentionBf16Split = "draft_attention_bf16_split";
inline constexpr std::string_view kDraftAttentionBf16SplitQ16k2 = "draft_attention_bf16_split_q16k2";
inline constexpr std::string_view kDraftAttentionBf16SplitQ32k8d64i = "draft_attention_bf16_split_q32k8d64i";
inline constexpr std::string_view kDraftAttentionBf16SplitQ8k2d256 = "draft_attention_bf16_split_q8k2d256";
inline constexpr std::string_view kDraftAttentionBf16SplitQ32k2 = "draft_attention_bf16_split_q32k2";
inline constexpr std::string_view kDraftAttentionBf16Reduce = "draft_attention_bf16_reduce";
inline constexpr std::string_view kDraftAttentionBf16ReduceQ16k2 = "draft_attention_bf16_reduce_q16k2";
inline constexpr std::string_view kDraftAttentionBf16ReduceQ32k8d64i = "draft_attention_bf16_reduce_q32k8d64i";
inline constexpr std::string_view kDraftAttentionBf16ReduceQ8k2d256 = "draft_attention_bf16_reduce_q8k2d256";
inline constexpr std::string_view kDraftAttentionBf16ReduceQ32k2 = "draft_attention_bf16_reduce_q32k2";
inline constexpr std::string_view kDraftContextKvCommit = "draft_context_kv_commit";
inline constexpr std::string_view kDraftContextKvCommitQ16k2 = "draft_context_kv_commit_q16k2";
inline constexpr std::string_view kDraftContextKvCommitQ32k8d64i = "draft_context_kv_commit_q32k8d64i";
inline constexpr std::string_view kDraftContextKvCommitQ8k2d256 = "draft_context_kv_commit_q8k2d256";
inline constexpr std::string_view kPrefillDraftContextKv = "prefill_draft_context_kv";
inline constexpr std::string_view kPrefillDraftContextKvQ16k2 = "prefill_draft_context_kv_q16k2";
inline constexpr std::string_view kPrefillDraftContextKvQ32k8d64i = "prefill_draft_context_kv_q32k8d64i";
inline constexpr std::string_view kPrefillDraftContextKvQ8k2d256 = "prefill_draft_context_kv_q8k2d256";
inline constexpr std::string_view kDraftAneShadowCommit = "draft_ane_shadow_commit";
inline constexpr std::string_view kDraftAneShadowCommitQ16k2 = "draft_ane_shadow_commit_q16k2";
inline constexpr std::string_view kDraftAneShadowCommitQ32k8d64i = "draft_ane_shadow_commit_q32k8d64i";
inline constexpr std::string_view kDraftAneShadowCommitQ8k2d256 = "draft_ane_shadow_commit_q8k2d256";
inline constexpr std::string_view kDraftAneShadowCommitQ32k2 = "draft_ane_shadow_commit_q32k2";
inline constexpr std::string_view kPrefillDraftAneShadow = "prefill_draft_ane_shadow";
inline constexpr std::string_view kPrefillDraftAneShadowQ16k2 = "prefill_draft_ane_shadow_q16k2";
inline constexpr std::string_view kPrefillDraftAneShadowQ32k8d64i = "prefill_draft_ane_shadow_q32k8d64i";
inline constexpr std::string_view kPrefillDraftAneShadowQ8k2d256 = "prefill_draft_ane_shadow_q8k2d256";
inline constexpr std::string_view kPrefillDraftAneShadowQ32k2 = "prefill_draft_ane_shadow_q32k2";
inline constexpr std::string_view kDraftAneShadowRebuild = "draft_ane_shadow_rebuild";
inline constexpr std::string_view kDraftAneEmbeddedFp16 = "draft_ane_embedded_fp16";
inline constexpr std::string_view kDraftAneRopeFp16 = "draft_ane_rope_fp16";
inline constexpr std::string_view kDraftAneZeroFp16 = "draft_ane_zero_fp16";
inline constexpr std::string_view kDraftAneContextMask = "draft_ane_context_mask";
inline constexpr std::string_view kDraftAneFinalBf16 = "draft_ane_final_bf16";

// Draft candidate selection.
inline constexpr std::string_view kDraftSelectTop16Sharded = "draft_select_top16_sharded";
inline constexpr std::string_view kDraftSelectEdges = "draft_select_edges";
inline constexpr std::string_view kDraftSelectDflash = "draft_select_dflash";
inline constexpr std::string_view kDraftSelectTree = "draft_select_tree";
inline constexpr std::string_view kDraftSelectPlain = "draft_select_plain";
inline constexpr std::string_view kDraftSelectPlainTree = "draft_select_plain_tree";
inline constexpr std::string_view kDraftSelectDspark = "draft_select_dspark";
inline constexpr std::string_view kDraftSelectDsparkTree = "draft_select_dspark_tree";
inline constexpr std::string_view kDraftSelectDsparkMarkov = "draft_select_dspark_markov";
inline constexpr std::string_view kDraftSelectDsparkMarkovTree = "draft_select_dspark_markov_tree";
inline constexpr std::string_view kDraftVerifyRows = "draft_verify_rows";
inline constexpr std::string_view kDraftConfScore = "draft_conf_score";
inline constexpr std::string_view kDsparkSelectTop16Sharded = "dspark_select_top16_sharded";
inline constexpr std::string_view kDflashSelectPoolEdges = "dflash_select_pool_edges";
// The predecessor-only fused selectors (kernels/decode/
// draft_select_dflash.metal): the walk scores the chosen predecessor's edge
// row inline instead of the table pass scoring every predecessor — bit
// identical outputs, one dispatch fewer.
inline constexpr std::string_view kDraftSelectDflashFused = "draft_select_dflash_fused";
inline constexpr std::string_view kDraftSelectTreeFused = "draft_select_tree_fused";
inline constexpr std::string_view kDflashSelectPoolFused = "dflash_select_pool_fused";
inline constexpr std::string_view kDflashSelectPoolTreeFused = "dflash_select_pool_tree_fused";

// Row movement and tables.
inline constexpr std::string_view kCopyRowsBf16 = "copy_rows_bf16";
inline constexpr std::string_view kReluSquaredRowsBf16 = "relu_squared_rows_bf16";
inline constexpr std::string_view kRopeBuildTables = "rope_build_tables";
inline constexpr std::string_view kGegluMultiply = "geglu_multiply";

// Gated delta net.
inline constexpr std::string_view kPrefillGdnPrepare = "prefill_gdn_prepare";
inline constexpr std::string_view kPrefillGdnPrepareVh32 = "prefill_gdn_prepare_vh32";
inline constexpr std::string_view kPrefillGdnScan = "prefill_gdn_scan";
inline constexpr std::string_view kPrefillGdnScanVh32 = "prefill_gdn_scan_vh32";
inline constexpr std::string_view kPrefillGdnGate = "prefill_gdn_gate";
inline constexpr std::string_view kPrefillGdnGateSums = "prefill_gdn_gate_sums";
inline constexpr std::string_view kPrefillGdnGateVh32 = "prefill_gdn_gate_vh32";
inline constexpr std::string_view kPrefillGdnGateSumsVh32 = "prefill_gdn_gate_sums_vh32";
// Stems: the chunked kernels take a "_c<factor>" suffix.
inline constexpr std::string_view kGdnChunkedPrep = "gdn_chunked_prep";
inline constexpr std::string_view kGdnChunkedScan = "gdn_chunked_scan";
// Stems: the fused verifies take a table suffix then an optional "_vh32".
inline constexpr std::string_view kVerifyGdnFused = "verify_gdn_fused";
inline constexpr std::string_view kVerifyGdnFusedVh32 = "verify_gdn_fused_vh32";
inline constexpr std::string_view kVerifyTreeGdnFused = "verify_tree_gdn_fused";
inline constexpr std::string_view kVerifyGdnCommit = "verify_gdn_commit";
inline constexpr std::string_view kVerifyGdnCommitVh32 = "verify_gdn_commit_vh32";
// The RICHENGINE_GDN_ZSPLIT path: the fused kernel without its gate phase
// (conv/z/tail projections carved apart), the standalone gate apply, and the
// commit that reads the carved conv rows.
inline constexpr std::string_view kVerifyGdnFusedSplit = "verify_gdn_fused_split";
inline constexpr std::string_view kGdnGateApply = "gdn_gate_apply";
inline constexpr std::string_view kVerifyGdnCommitSplit = "verify_gdn_commit_split";
inline constexpr std::string_view kVerifyGdnCommitSplitVh32 = "verify_gdn_commit_split_vh32";
inline constexpr std::string_view kVerifyGdnCommitTree = "verify_gdn_commit_tree";
inline constexpr std::string_view kVerifyGdnCommitTreeVh32 = "verify_gdn_commit_tree_vh32";

// Mamba-2 (nemotron's mixers). The fused verify and gate names take the
// norm-weights "_f32" tag; the fused verify also takes the table suffixes.
inline constexpr std::string_view kPrefillMamba2Prepare = "prefill_mamba2_prepare";
inline constexpr std::string_view kPrefillMamba2Scan = "prefill_mamba2_scan";
inline constexpr std::string_view kPrefillMamba2Gate = "prefill_mamba2_gate";
inline constexpr std::string_view kPrefillMamba2GateSums = "prefill_mamba2_gate_sums";
inline constexpr std::string_view kVerifyMamba2Fused = "verify_mamba2_fused";
inline constexpr std::string_view kVerifyMamba2Prepare = "verify_mamba2_prepare";
inline constexpr std::string_view kVerifyMamba2Scan = "verify_mamba2_scan";
inline constexpr std::string_view kVerifyMamba2Gate = "verify_mamba2_gate";
inline constexpr std::string_view kVerifyTreeMamba2Fused = "verify_tree_mamba2_fused";
inline constexpr std::string_view kVerifyMamba2Commit = "verify_mamba2_commit";
inline constexpr std::string_view kVerifyMamba2CommitTree = "verify_mamba2_commit_tree";

// RMS norms (normKernel() appends the epsilon/width tags).
inline constexpr std::string_view kNormRms = "norm_rms";
inline constexpr std::string_view kNormRmsStaged = "norm_rms_staged";
inline constexpr std::string_view kPrefillNormRmsSums32 = "prefill_norm_rms_sums32";

// LFM short convolutions.
inline constexpr std::string_view kPrefillLfmConv = "prefill_lfm_conv";
inline constexpr std::string_view kPrefillLfmConvV4 = "prefill_lfm_conv_v4";
inline constexpr std::string_view kVerifyLfmConv = "verify_lfm_conv";
inline constexpr std::string_view kVerifyLfmConvV4 = "verify_lfm_conv_v4";
inline constexpr std::string_view kVerifyLfmConvV4Table16 = "verify_lfm_conv_v4_table16";
inline constexpr std::string_view kVerifyLfmConvTree = "verify_lfm_conv_tree";
inline constexpr std::string_view kCommitLfmConv = "commit_lfm_conv";
inline constexpr std::string_view kCommitLfmConvV4 = "commit_lfm_conv_v4";
inline constexpr std::string_view kCommitLfmConvTree = "commit_lfm_conv_tree";

// Vision tower and merger.
inline constexpr std::string_view kVisionLayerNorm = "vision_layer_norm";
inline constexpr std::string_view kVisionPatchify = "vision_patchify";
inline constexpr std::string_view kVisionPreparePositions = "vision_prepare_positions";
inline constexpr std::string_view kVisionQkvPrepare = "vision_qkv_prepare";
inline constexpr std::string_view kVisionAttention = "vision_attention";
inline constexpr std::string_view kVisionAttentionPack = "vision_attention_pack";
inline constexpr std::string_view kVisionGemmM64n128 = "vision_gemm_m64n128";
inline constexpr std::string_view kVisionGemmM64n128Residual = "vision_gemm_m64n128_residual";
inline constexpr std::string_view kVisionGemmM64n128GeluTanh = "vision_gemm_m64n128_gelu_tanh";
inline constexpr std::string_view kVisionGemmM64n128GeluErf = "vision_gemm_m64n128_gelu_erf";
inline constexpr std::string_view kVisionGemmM32n256 = "vision_gemm_m32n256";
inline constexpr std::string_view kVisionGemmM32n256GeluErf = "vision_gemm_m32n256_gelu_erf";
inline constexpr std::string_view kVisionGemmM32n256ReluSquared = "vision_gemm_m32n256_relu_squared";

// The LFM3-VL tower (lfm_vision.metal); its dense GEMMs and the projector's
// input LayerNorm reuse the vision_* pipelines above.
inline constexpr std::string_view kLfmVisionPatchify = "lfm_vision_patchify";
inline constexpr std::string_view kLfmVisionPrepare = "lfm_vision_prepare";
inline constexpr std::string_view kLfmVisionRmsnormEmbed = "lfm_vision_rmsnorm_embed";
inline constexpr std::string_view kLfmVisionRmsnorm = "lfm_vision_rmsnorm";
inline constexpr std::string_view kLfmVisionQkvPrepare = "lfm_vision_qkv_prepare";
inline constexpr std::string_view kLfmVisionAttention = "lfm_vision_attention";
inline constexpr std::string_view kLfmVisionAttentionPack = "lfm_vision_attention_pack";
inline constexpr std::string_view kLfmVisionConv2d = "lfm_vision_conv2d";

// The Nemotron Omni tower (nemotron_vision.metal); its dense GEMMs,
// LayerNorm and projector RMSNorm reuse the vision/lfm pipelines above.
inline constexpr std::string_view kNemotronVisionPatchify = "nemotron_vision_patchify";
inline constexpr std::string_view kNemotronVisionPrepare = "nemotron_vision_prepare";
inline constexpr std::string_view kNemotronVisionQkvPrepare = "nemotron_vision_qkv_prepare";
inline constexpr std::string_view kNemotronVisionAttention = "nemotron_vision_attention";
inline constexpr std::string_view kNemotronVisionAttentionPack = "nemotron_vision_attention_pack";
inline constexpr std::string_view kNemotronVisionMerge = "nemotron_vision_merge";
inline constexpr std::string_view kLfmVisionSiluMul = "lfm_vision_silu_mul";
inline constexpr std::string_view kLfmVisionGemmM64n128SiluUp = "lfm_vision_gemm_m64n128_silu_up";
inline constexpr std::string_view kLfmVisionGemmQkv = "lfm_vision_gemm_qkv";
inline constexpr std::string_view kLfmVisionMerge = "lfm_vision_merge";

// The lfm3a audio encoder (lfm_audio.metal); its dense GEMMs, block
// RMSNorms and SiLU-gated FFN reuse the vision_* and lfm_vision_*
// pipelines above.
inline constexpr std::string_view kLfmAudioMelPack = "lfm_audio_mel_pack";
inline constexpr std::string_view kLfmAudioConvWt = "lfm_audio_conv_wt";
inline constexpr std::string_view kLfmAudioStage1Im2col = "lfm_audio_stage1_im2col";
inline constexpr std::string_view kLfmAudioStage1Mm = "lfm_audio_stage1_mm";
inline constexpr std::string_view kLfmAudioConvDown = "lfm_audio_conv_down";
inline constexpr std::string_view kLfmAudioSilu = "lfm_audio_silu";
inline constexpr std::string_view kLfmAudioFlatten = "lfm_audio_flatten";
inline constexpr std::string_view kLfmAudioPrepare = "lfm_audio_prepare";
inline constexpr std::string_view kLfmAudioGemmQkv = "lfm_audio_gemm_qkv";
inline constexpr std::string_view kLfmAudioGemmLinOut = "lfm_audio_gemm_lin_out";
inline constexpr std::string_view kLfmAudioQkvPrepare = "lfm_audio_qkv_prepare";
inline constexpr std::string_view kLfmAudioAttention = "lfm_audio_attention";
inline constexpr std::string_view kLfmAudioAttentionPack = "lfm_audio_attention_pack";
inline constexpr std::string_view kLfmAudioConvBcx = "lfm_audio_conv_bcx";
inline constexpr std::string_view kLfmAudioLayerNorm = "lfm_audio_layer_norm";

// Paged attention stems (the format tag, split/store/gate role and layout
// suffix are appended by the PagedAttention helpers).
inline constexpr std::string_view kPrefillAttention = "prefill_attention";
inline constexpr std::string_view kPrefillAttentionQkv = "prefill_attention_qkv";
inline constexpr std::string_view kPrefillAttentionReduce = "prefill_attention_reduce";
inline constexpr std::string_view kVerifyAttention = "verify_attention";
inline constexpr std::string_view kVerifyAttentionQkv = "verify_attention_qkv";
inline constexpr std::string_view kVerifyAttentionReduce = "verify_attention_reduce";
inline constexpr std::string_view kVerifyAttentionReduceGate = "verify_attention_reduce_gate";
inline constexpr std::string_view kVerifyAttentionReduceGather = "verify_attention_reduce_gather";
inline constexpr std::string_view kVerifyAttentionGate = "verify_attention_gate";
inline constexpr std::string_view kVerifyTreeAttention = "verify_tree_attention";
inline constexpr std::string_view kVerifyTreeAttentionReduce = "verify_tree_attention_reduce";
inline constexpr std::string_view kVerifyTreeAttentionReduceGate = "verify_tree_attention_reduce_gate";
inline constexpr std::string_view kVerifyAttentionReduceHeadGate = "verify_attention_reduce_headgate";
inline constexpr std::string_view kVerifyTreeAttentionReduceHeadGate = "verify_tree_attention_reduce_headgate";
inline constexpr std::string_view kPrefillAttentionReduceCanvasGemmaH256 = "prefill_attention_reduce_canvas_gemma_h256";
inline constexpr std::string_view kPrefillAttentionReduceCanvasGemmaHd512 = "prefill_attention_reduce_canvas_gemma_hd512";

// Named instantiations of the paged attention family used by tests.
inline constexpr std::string_view kPrefillAttentionQ8Store = "prefill_attention_q8_store";
inline constexpr std::string_view kPrefillAttentionQ8Split = "prefill_attention_q8_split";
inline constexpr std::string_view kPrefillAttentionInt4Split = "prefill_attention_int4_split";
inline constexpr std::string_view kPrefillAttentionBf16Split = "prefill_attention_bf16_split";
inline constexpr std::string_view kPrefillAttentionFp8Split = "prefill_attention_fp8_split";
inline constexpr std::string_view kPrefillAttentionReduceGemmaHd512 = "prefill_attention_reduce_gemma_hd512";
inline constexpr std::string_view kPrefillAttentionQ8SplitCanvasSwaHd512 = "prefill_attention_q8_split_canvas_swa_hd512";
inline constexpr std::string_view kPrefillAttentionQ8SplitCanvasSwaHd512M2 = "prefill_attention_q8_split_canvas_swa_hd512_m2";
inline constexpr std::string_view kVerifyAttentionQ8Store = "verify_attention_q8_store";
inline constexpr std::string_view kVerifyAttentionQ8Split = "verify_attention_q8_split";
inline constexpr std::string_view kVerifyAttentionInt4Split = "verify_attention_int4_split";
inline constexpr std::string_view kVerifyAttentionBf16Split = "verify_attention_bf16_split";
inline constexpr std::string_view kVerifyAttentionFp8Split = "verify_attention_fp8_split";
inline constexpr std::string_view kVerifyAttentionReduceGemmaHd512 = "verify_attention_reduce_gemma_hd512";
inline constexpr std::string_view kVerifyAttentionQ8SplitSwaHd512 = "verify_attention_q8_split_swa_hd512";
inline constexpr std::string_view kVerifyAttentionQ8SplitSwaHd512M2 = "verify_attention_q8_split_swa_hd512_m2";

// The QSA block indexer (shared/block_indexer.metal, ops::BlockIndexer) and
// the block lists the sparse attention's tiles list their blocks from
// (shared/sparse_attention.metal, ops::PagedAttention::addBlockLists).
inline constexpr std::string_view kBlockIndexerProject = "block_indexer_project";
inline constexpr std::string_view kBlockIndexerPool = "block_indexer_pool";
inline constexpr std::string_view kBlockIndexerScore = "block_indexer_score";
inline constexpr std::string_view kBlockIndexerSelect = "block_indexer_select";
inline constexpr std::string_view kBlockIndexerTopk = "block_indexer_topk";
inline constexpr std::string_view kBlockIndexerWindow = "block_indexer_window";
inline constexpr std::string_view kBlockIndexerPending = "block_indexer_pending";
inline constexpr std::string_view kBlockIndexerCommit = "block_indexer_commit";
inline constexpr std::string_view kAttentionBlockLists = "attention_block_lists";

// Embeddings (stems take the format or hidden-width suffix).
inline constexpr std::string_view kGgufEmbedRotatedPq20 = "gguf_embed_rotated_pq20";
inline constexpr std::string_view kGgufEmbed = "gguf_embed_";
inline constexpr std::string_view kEmbeddingQ4H = "embedding_q4_h";
inline constexpr std::string_view kEmbeddingQ4tH = "embedding_q4t_h";
inline constexpr std::string_view kEmbeddingQ4ScaledH = "embedding_q4_scaled_h";
inline constexpr std::string_view kVerifyInputTokens = "verify_input_tokens";
inline constexpr std::string_view kVerifyInputTokensDev = "verify_input_tokens_dev";
inline constexpr std::string_view kVerifyInputTreeTokens = "verify_input_tree_tokens";
inline constexpr std::string_view kTreeCaptureGather = "tree_capture_gather";

// The qwen4exp PLE n-gram embedding (kernels/prefill/ngram_embedding.metal
// for the gate, convolution and in-command history; kernels/decode/
// ngram_embedding.metal for the verify-step hash and commit).
inline constexpr std::string_view kNgramEmbeddingGate = "ngram_embedding_gate";
inline constexpr std::string_view kNgramEmbeddingConv = "ngram_embedding_conv";
inline constexpr std::string_view kNgramEmbeddingHistory = "ngram_embedding_history";
inline constexpr std::string_view kNgramEmbeddingCommit = "ngram_embedding_commit";
inline constexpr std::string_view kNgramEmbeddingHash = "ngram_embedding_hash";

// GGUF linear tiles (stems take format, row count and epilogue tags).
inline constexpr std::string_view kGgufRotate = "gguf_rotate";
inline constexpr std::string_view kGgufPackHalf = "gguf_pack_half";
inline constexpr std::string_view kDecodeLinearGgufPrepare = "decode_linear_gguf_prepare";
inline constexpr std::string_view kGgufDecode = "gguf_decode_";
inline constexpr std::string_view kGgufDecodeSg = "gguf_decode_sg_";
inline constexpr std::string_view kGgufDecodeFusedM = "gguf_decode_fused_m";
inline constexpr std::string_view kGgufDecodeSgFused = "gguf_decode_sg_fused";
inline constexpr std::string_view kGgufPrefill = "gguf_prefill_";
inline constexpr std::string_view kGgufFloat = "gguf_float_";
inline constexpr std::string_view kGgufFloatNa = "gguf_float_na_";
inline constexpr std::string_view kGgufDecodeQ4kM8AF32 = "gguf_decode_q4k_m8_a_f32";
inline constexpr std::string_view kGgufPrefillQ5kR = "gguf_prefill_q5k_r";

// Affine Q4/int8 linear tiles.
inline constexpr std::string_view kPrefillLinearI8Quant = "prefill_linear_i8_quant";
inline constexpr std::string_view kPrefillLinearI8N256 = "prefill_linear_i8_n256";
inline constexpr std::string_view kPrefillLinearI8N256Residual = "prefill_linear_i8_n256_residual";
inline constexpr std::string_view kPrefillLinearI8N256UpSiluSums = "prefill_linear_i8_n256_up_silu_sums";
inline constexpr std::string_view kDecodeLinearQ4Prepare = "decode_linear_q4_prepare";
inline constexpr std::string_view kPrefillLinearQ4Sums32 = "prefill_linear_q4_sums32";
inline constexpr std::string_view kPrefillLinearQ4N128 = "prefill_linear_q4_n128";
inline constexpr std::string_view kPrefillLinearQ4N256 = "prefill_linear_q4_n256";
inline constexpr std::string_view kPrefillLinearQ4N128Sg4 = "prefill_linear_q4_n128_sg4";
inline constexpr std::string_view kPrefillLinearQ4N128Residual = "prefill_linear_q4_n128_residual";
inline constexpr std::string_view kPrefillLinearQ4N256Residual = "prefill_linear_q4_n256_residual";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualSg4 = "prefill_linear_q4_n128_residual_sg4";
inline constexpr std::string_view kPrefillLinearQ4N128UpSiluSumsSg4 = "prefill_linear_q4_n128_up_silu_sums_sg4";
inline constexpr std::string_view kPrefillLinearQ4N256UpSiluSums = "prefill_linear_q4_n256_up_silu_sums";
inline constexpr std::string_view kPrefillLinearQ4N128M64 = "prefill_linear_q4_n128_m64";
inline constexpr std::string_view kPrefillLinearQ4N256M64 = "prefill_linear_q4_n256_m64";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualM64 = "prefill_linear_q4_n128_residual_m64";
inline constexpr std::string_view kPrefillLinearQ4N256ResidualM64 = "prefill_linear_q4_n256_residual_m64";
inline constexpr std::string_view kPrefillLinearQ4N256UpSiluSumsM64 = "prefill_linear_q4_n256_up_silu_sums_m64";
// Opt-in prefill experiments (ops::Linear's baseline): _ksplit splits K over
// the grid's third dimension with fp32 partials and a last-arrival reduce,
// _persist loops column tiles inside params.groups threadgroups per row
// tile (dispatched through the MTL4 "|persistent" pipeline option).
inline constexpr std::string_view kPrefillLinearQ4N128Ksplit = "prefill_linear_q4_n128_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N256Ksplit = "prefill_linear_q4_n256_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualKsplit = "prefill_linear_q4_n128_residual_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N256ResidualKsplit = "prefill_linear_q4_n256_residual_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N256UpSiluSumsKsplit = "prefill_linear_q4_n256_up_silu_sums_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128Sg4Ksplit = "prefill_linear_q4_n128_sg4_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualSg4Ksplit = "prefill_linear_q4_n128_residual_sg4_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128UpSiluSumsSg4Ksplit = "prefill_linear_q4_n128_up_silu_sums_sg4_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128M64Ksplit = "prefill_linear_q4_n128_m64_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N256M64Ksplit = "prefill_linear_q4_n256_m64_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualM64Ksplit = "prefill_linear_q4_n128_residual_m64_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N256ResidualM64Ksplit = "prefill_linear_q4_n256_residual_m64_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N256UpSiluSumsM64Ksplit = "prefill_linear_q4_n256_up_silu_sums_m64_ksplit";
inline constexpr std::string_view kPrefillLinearQ4N128Persist = "prefill_linear_q4_n128_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N256Persist = "prefill_linear_q4_n256_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualPersist = "prefill_linear_q4_n128_residual_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N256ResidualPersist = "prefill_linear_q4_n256_residual_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N256UpSiluSumsPersist = "prefill_linear_q4_n256_up_silu_sums_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N128Sg4Persist = "prefill_linear_q4_n128_sg4_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualSg4Persist = "prefill_linear_q4_n128_residual_sg4_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N128UpSiluSumsSg4Persist = "prefill_linear_q4_n128_up_silu_sums_sg4_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N128M64Persist = "prefill_linear_q4_n128_m64_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N256M64Persist = "prefill_linear_q4_n256_m64_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N128ResidualM64Persist = "prefill_linear_q4_n128_residual_m64_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N256ResidualM64Persist = "prefill_linear_q4_n256_residual_m64_persist|persistent";
inline constexpr std::string_view kPrefillLinearQ4N256UpSiluSumsM64Persist = "prefill_linear_q4_n256_up_silu_sums_m64_persist|persistent";
inline constexpr std::string_view kDecodeLinearQ4Sg = "decode_linear_q4_sg";
inline constexpr std::string_view kDecodeLinearQ4SgGateUp = "decode_linear_q4_sg_gate_up";
inline constexpr std::string_view kDecodeLinearQ4SgGateUpT64 = "decode_linear_q4_sg_gate_up_t64";
inline constexpr std::string_view kDecodeLinearQ4SgResidual = "decode_linear_q4_sg_residual";
inline constexpr std::string_view kDecodeLinearQ4SgResidualPsum =
    "decode_linear_q4_sg_residual_psum";
inline constexpr std::string_view kDecodeLinearQ4N128 = "decode_linear_q4_n128";
inline constexpr std::string_view kDecodeLinearQ4N128M16 = "decode_linear_q4_n128_m16";
inline constexpr std::string_view kDecodeLinearQ4N128M24 = "decode_linear_q4_n128_m24";
inline constexpr std::string_view kDecodeLinearQ4N128M32 = "decode_linear_q4_n128_m32";
inline constexpr std::string_view kDecodeLinearQ4N128M48 = "decode_linear_q4_n128_m48";
inline constexpr std::string_view kDecodeLinearQ4N128M64 = "decode_linear_q4_n128_m64";
inline constexpr std::string_view kDecodeLinearQ4N128Paired = "decode_linear_q4_n128_paired";
inline constexpr std::string_view kDecodeLinearQ4N128M24Sg4 = "decode_linear_q4_n128_m24_sg4";
inline constexpr std::string_view kDecodeLinearQ4N128Residual = "decode_linear_q4_n128_residual";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualM16 = "decode_linear_q4_n128_residual_m16";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualM24 = "decode_linear_q4_n128_residual_m24";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualM32 = "decode_linear_q4_n128_residual_m32";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualM48 = "decode_linear_q4_n128_residual_m48";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualM64 = "decode_linear_q4_n128_residual_m64";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualPaired = "decode_linear_q4_n128_residual_paired";
inline constexpr std::string_view kDecodeLinearQ4N128ResidualM24Sg4 = "decode_linear_q4_n128_residual_m24_sg4";
inline constexpr std::string_view kDecodeLinearQ4N128Split = "decode_linear_q4_n128_split";
inline constexpr std::string_view kDecodeLinearQ4N128SplitM16 = "decode_linear_q4_n128_split_m16";
inline constexpr std::string_view kDecodeLinearQ4N128SplitM24 = "decode_linear_q4_n128_split_m24";
inline constexpr std::string_view kDecodeLinearQ4N128SplitM32 = "decode_linear_q4_n128_split_m32";
inline constexpr std::string_view kDecodeLinearQ4N128SplitM48 = "decode_linear_q4_n128_split_m48";
inline constexpr std::string_view kDecodeLinearQ4N128SplitM64 = "decode_linear_q4_n128_split_m64";
inline constexpr std::string_view kDecodeLinearQ4N128SplitResidual = "decode_linear_q4_n128_split_residual";
inline constexpr std::string_view kDecodeLinearQ4N128SplitResidualM16 = "decode_linear_q4_n128_split_residual_m16";
inline constexpr std::string_view kDecodeLinearQ4N128SplitResidualM24 = "decode_linear_q4_n128_split_residual_m24";
inline constexpr std::string_view kDecodeLinearQ4N128SplitResidualM32 = "decode_linear_q4_n128_split_residual_m32";
inline constexpr std::string_view kDecodeLinearQ4N128SplitResidualM48 = "decode_linear_q4_n128_split_residual_m48";
inline constexpr std::string_view kDecodeLinearQ4N128SplitResidualM64 = "decode_linear_q4_n128_split_residual_m64";
inline constexpr std::string_view kDecodeLinearQ4N128SplitUpSilu = "decode_linear_q4_n128_split_up_silu";
inline constexpr std::string_view kDecodeLinearQ4N128SplitUpSiluM16 = "decode_linear_q4_n128_split_up_silu_m16";
inline constexpr std::string_view kDecodeLinearQ4N128SplitUpSiluM24 = "decode_linear_q4_n128_split_up_silu_m24";
inline constexpr std::string_view kDecodeLinearQ4N128SplitUpSiluM32 = "decode_linear_q4_n128_split_up_silu_m32";
inline constexpr std::string_view kDecodeLinearQ4N128SplitUpSiluM48 = "decode_linear_q4_n128_split_up_silu_m48";
inline constexpr std::string_view kDecodeLinearQ4N128SplitUpSiluM64 = "decode_linear_q4_n128_split_up_silu_m64";
inline constexpr std::string_view kDecodeLinearQ4N256 = "decode_linear_q4_n256";
inline constexpr std::string_view kDecodeLinearQ4N256M16 = "decode_linear_q4_n256_m16";
inline constexpr std::string_view kDecodeLinearQ4N256M24 = "decode_linear_q4_n256_m24";
inline constexpr std::string_view kDecodeLinearQ4N256M32 = "decode_linear_q4_n256_m32";
inline constexpr std::string_view kDecodeLinearQ4N256M48 = "decode_linear_q4_n256_m48";
inline constexpr std::string_view kDecodeLinearQ4N256M64 = "decode_linear_q4_n256_m64";
inline constexpr std::string_view kDecodeLinearQ4N256M64Sg16 = "decode_linear_q4_n256_m64_sg16";
inline constexpr std::string_view kDecodeLinearQ4N256GateUp = "decode_linear_q4_n256_gate_up";
inline constexpr std::string_view kDecodeLinearQ4N256GateUpM16 = "decode_linear_q4_n256_gate_up_m16";
inline constexpr std::string_view kDecodeLinearQ4N256PairedSg4 = "decode_linear_q4_n256_paired_sg4";
inline constexpr std::string_view kDecodeLinearQ4N256UpSiluM24 = "decode_linear_q4_n256_up_silu_m24";
inline constexpr std::string_view kDecodeLinearQ4N256UpSiluM32 = "decode_linear_q4_n256_up_silu_m32";
inline constexpr std::string_view kDecodeLinearQ4N256UpSiluM48 = "decode_linear_q4_n256_up_silu_m48";
inline constexpr std::string_view kDecodeLinearQ4N256UpSiluM64 = "decode_linear_q4_n256_up_silu_m64";
inline constexpr std::string_view kDecodeLinearQ4N256UpSiluM64Sg16 = "decode_linear_q4_n256_up_silu_m64_sg16";

// Mixture of experts.
inline constexpr std::string_view kMoePrepareTable16 = "moe_prepare_table16";
inline constexpr std::string_view kMoeRouteSelectF32 = "moe_route_select_f32";
// The wide (_e512) routing family for a block of more than 256 experts
// (MOE_WIDE_EXPERT_SLOTS, metal/abi/MoE.h).
inline constexpr std::string_view kMoeRouteSelectF32E512 = "moe_route_select_f32_e512";
inline constexpr std::string_view kMoeRouteSelectSigmoidE512 = "moe_route_select_sigmoid_e512";
inline constexpr std::string_view kMoeRouteSelectSigmoidSharedE512 = "moe_route_select_sigmoid_shared_e512";
inline constexpr std::string_view kMoeRouteCapE512 = "moe_route_cap_e512";
inline constexpr std::string_view kMoeGroupRoutesE512 = "moe_group_routes_e512";
inline constexpr std::string_view kMoeGroupRoutesVerifiedE512 = "moe_group_routes_verified_e512";
inline constexpr std::string_view kMoeRouteSelectSigmoid = "moe_route_select_sigmoid";
inline constexpr std::string_view kMoeRouteScoresQ8M8 = "moe_route_scores_q8_m8";
inline constexpr std::string_view kMoeRouteScoresQ8M16 = "moe_route_scores_q8_m16";
inline constexpr std::string_view kMoeRouteScoresQ8M32 = "moe_route_scores_q8_m32";
inline constexpr std::string_view kMoeRouteSelectQ8 = "moe_route_select_q8";
inline constexpr std::string_view kMoeRouteCap = "moe_route_cap";
inline constexpr std::string_view kMoeRouteCacheSkip = "moe_route_cache_skip";
inline constexpr std::string_view kMoeHiddenDeltaPredict = "moe_hidden_delta_predict";
inline constexpr std::string_view kMoeRouteGroupSigmoid = "moe_route_group_sigmoid";
inline constexpr std::string_view kMoeGroupRoutes = "moe_group_routes";
inline constexpr std::string_view kMoeGroupRoutesVerified = "moe_group_routes_verified";
inline constexpr std::string_view kMoePadRows = "moe_pad_rows";
inline constexpr std::string_view kMoeGatherTable16 = "moe_gather_table16";
inline constexpr std::string_view kMoeGatherPacked = "moe_gather_packed";
inline constexpr std::string_view kMoeGatherRows = "moe_gather_rows";
inline constexpr std::string_view kMoeGatherRowsSmall = "moe_gather_rows_small";
inline constexpr std::string_view kMoeGatherRowsGgufSparse = "moe_gather_rows_gguf_sparse";
inline constexpr std::string_view kMoeCombine = "moe_combine";
// The dense shared-expert dispatches of a decode plan under
// RICHENGINE_MOE_SHARED_DENSE (params.shared == 2 in the grouping).
inline constexpr std::string_view kMoeSharedGateUpQ4M8 = "moe_shared_gate_up_q4_m8";
inline constexpr std::string_view kMoeSharedDownQ4M8 = "moe_shared_down_q4_m8";
inline constexpr std::string_view kMoeSharedGateUpQ4M16 = "moe_shared_gate_up_q4_m16";
inline constexpr std::string_view kMoeSharedDownQ4M16 = "moe_shared_down_q4_m16";
inline constexpr std::string_view kMoeSharedGateUpQ4M8Sg4 = "moe_shared_gate_up_q4_m8_sg4";
inline constexpr std::string_view kMoeSharedDownQ4M8Sg4 = "moe_shared_down_q4_m8_sg4";
inline constexpr std::string_view kMoeSharedGateUpQ4M16Sg4 = "moe_shared_gate_up_q4_m16_sg4";
inline constexpr std::string_view kMoeSharedDownQ4M16Sg4 = "moe_shared_down_q4_m16_sg4";
inline constexpr std::string_view kMoeRouteScoresGemma = "moe_route_scores_gemma";
inline constexpr std::string_view kMoeRouteScoresGemmaVec = "moe_route_scores_gemma_vec";
inline constexpr std::string_view kMoeRouteSelectGemma = "moe_route_select_gemma";
// Stems: "_m<rows>" or a register-tile suffix then "_a"/"_g" and the packed
// "_p"/native "_n" tag.
inline constexpr std::string_view kMoeExpertGgufM = "moe_expert_gguf_m";
inline constexpr std::string_view kMoeExpertGgufSg = "moe_expert_gguf_sg";
inline constexpr std::string_view kMoeExpertGateUpQ4M8 = "moe_expert_gate_up_q4_m8";
inline constexpr std::string_view kMoeExpertDownQ4M8 = "moe_expert_down_q4_m8";
inline constexpr std::string_view kMoeExpertGateUpQ4M8N128Sg4 = "moe_expert_gate_up_q4_m8_n128_sg4";
inline constexpr std::string_view kMoeExpertDownQ4M8N256Sg4 = "moe_expert_down_q4_m8_n256_sg4";
inline constexpr std::string_view kMoeExpertGateUpQ4M8Gelu = "moe_expert_gate_up_q4_m8_gelu";
inline constexpr std::string_view kMoeExpertGateUpQ4M8GeluN128Sg4 = "moe_expert_gate_up_q4_m8_gelu_n128_sg4";
inline constexpr std::string_view kMoeExpertGateUpQ4M8Indirect = "moe_expert_gate_up_q4_m8_indirect";
inline constexpr std::string_view kMoeExpertGateUpQ4M8N128Sg4Indirect = "moe_expert_gate_up_q4_m8_n128_sg4_indirect";
inline constexpr std::string_view kMoeExpertGateUpQ4M8GeluIndirect = "moe_expert_gate_up_q4_m8_gelu_indirect";
inline constexpr std::string_view kMoeExpertGateUpQ4M8GeluN128Sg4Indirect = "moe_expert_gate_up_q4_m8_gelu_n128_sg4_indirect";
inline constexpr std::string_view kPrefillMoeExpertQ4N256 = "prefill_moe_expert_q4_n256";
inline constexpr std::string_view kPrefillMoeExpertQ4N256M16 = "prefill_moe_expert_q4_n256_m16";
inline constexpr std::string_view kPrefillMoeExpertQ4N256M32 = "prefill_moe_expert_q4_n256_m32";
inline constexpr std::string_view kPrefillMoeExpertQ4N256Indirect = "prefill_moe_expert_q4_n256_indirect";
inline constexpr std::string_view kPrefillMoeExpertQ4N256IndirectM16 = "prefill_moe_expert_q4_n256_indirect_m16";
inline constexpr std::string_view kPrefillMoeExpertQ4N256IndirectM32 = "prefill_moe_expert_q4_n256_indirect_m32";
inline constexpr std::string_view kPrefillMoeExpertQ4N256UpSiluIndirect = "prefill_moe_expert_q4_n256_up_silu_indirect";
inline constexpr std::string_view kPrefillMoeExpertQ4N256UpSiluIndirectM16 = "prefill_moe_expert_q4_n256_up_silu_indirect_m16";
inline constexpr std::string_view kPrefillMoeExpertQ4N256UpSiluIndirectM32 = "prefill_moe_expert_q4_n256_up_silu_indirect_m32";
inline constexpr std::string_view kPrefillMoeExpertQ4N256UpGeluIndirectM16 = "prefill_moe_expert_q4_n256_up_gelu_indirect_m16";
inline constexpr std::string_view kPrefillMoeExpertQ4N256UpGeluIndirectM32 = "prefill_moe_expert_q4_n256_up_gelu_indirect_m32";

// ANE FFN split support (stems take the plane suffix and rotation tag).
inline constexpr std::string_view kAneFfnRotate = "ane_ffn_rotate";
inline constexpr std::string_view kAneFfnPack = "ane_ffn_pack";
inline constexpr std::string_view kAneFfnJoin = "ane_ffn_join";
inline constexpr std::string_view kAneFfnRowScale = "ane_ffn_row_scale";
inline constexpr std::string_view kAneFfnWeights = "ane_ffn_weights";
// The CoreAI split's variants: weight and scale kernels without the Hadamard,
// the bf16->fp16 activation cast, and the row-major y join.
inline constexpr std::string_view kCoreAiFfnCast = "coreai_ffn_cast";
inline constexpr std::string_view kCoreAiFfnJoin = "coreai_ffn_join";
inline constexpr std::string_view kCoreAiFfnRowScale = "coreai_ffn_row_scale";
inline constexpr std::string_view kCoreAiFfnWeights = "coreai_ffn_weights";
// Block-32 quantizations (RICHENGINE_COREAI_QUANT=b32|si4): the weights
// kernel takes each 32-input block's own scale and needs no row_scale pass.
inline constexpr std::string_view kCoreAiFfnWeightsB32 = "coreai_ffn_weights_b32";
inline constexpr std::string_view kCoreAiFfnWeightsSi4 = "coreai_ffn_weights_si4";

// Canvas (diffusion decoding).
inline constexpr std::string_view kCanvasUniformNoise = "canvas_uniform_noise";
inline constexpr std::string_view kCanvasLogitsScale = "canvas_logits_scale";
inline constexpr std::string_view kCanvasLogitSoftcap = "canvas_logit_softcap";
inline constexpr std::string_view kCanvasRowStats = "canvas_row_stats";
inline constexpr std::string_view kCanvasRowStatsFused = "canvas_row_stats_fused";
inline constexpr std::string_view kCanvasEntropyAccept = "canvas_entropy_accept";
inline constexpr std::string_view kCanvasSoftEmbedHistogram = "canvas_soft_embed_histogram";
inline constexpr std::string_view kCanvasSoftEmbedExact = "canvas_soft_embed_exact";
inline constexpr std::string_view kCanvasSoftEmbedTopk = "canvas_soft_embed_topk";
inline constexpr std::string_view kCanvasSelfCondition = "canvas_self_condition";

// Test/benchmark kernels and the deliberately-unresolved pipeline name.
inline constexpr std::string_view kTestCopyU32 = "test_copy_u32";
inline constexpr std::string_view kTestFillU32 = "test_fill_u32";
inline constexpr std::string_view kTestAddU32 = "test_add_u32";
inline constexpr std::string_view kTestAddHookU32 = "test_add_hook_u32";
inline constexpr std::string_view kTestWriteGrid = "test_write_grid";
inline constexpr std::string_view kTestWriteRange = "test_write_range";
inline constexpr std::string_view kTestMarkGridU32 = "test_mark_grid_u32";
// The stage_barrier.h self-test kernels (dev/tests/engine/
// stage_barrier_test.metal).
inline constexpr std::string_view kTestStageBarrierSync = "test_stage_barrier_sync";
inline constexpr std::string_view kTestStageBarrierProduce = "test_stage_barrier_produce";
inline constexpr std::string_view kTestStageBarrierConsume = "test_stage_barrier_consume";
inline constexpr std::string_view kAddressedWriteU32 = "addressed_write_u32";
inline constexpr std::string_view kAddressedCheckU32 = "addressed_check_u32";
inline constexpr std::string_view kDoesNotExist = "does_not_exist";
inline constexpr std::string_view kResidencyKick = "residency_kick";
inline constexpr std::string_view kGgufTestDequant = "gguf_test_dequant_";
inline constexpr std::string_view kGgufTestDequantMxfp4n = "gguf_test_dequant_mxfp4n";
inline constexpr std::string_view kMppAttentionThreadgroup = "mpp_attention_threadgroup";
inline constexpr std::string_view kMppAttentionSimdgroup = "mpp_attention_simdgroup";
inline constexpr std::string_view kRichengineFp8QuantizeKvPage = "richengine_fp8_quantize_kv_page";
inline constexpr std::string_view kRichengineFp8DequantizeKvPage = "richengine_fp8_dequantize_kv_page";
inline constexpr std::string_view kRichengineFp8GatherLogicalKvPage = "richengine_fp8_gather_logical_kv_page";
inline constexpr std::string_view kRichengineQ8QuantizeKvPage = "richengine_q8_quantize_kv_page";
inline constexpr std::string_view kRichengineQ8DequantizeKvPage = "richengine_q8_dequantize_kv_page";
inline constexpr std::string_view kRichengineQ8GatherLogicalKvPage = "richengine_q8_gather_logical_kv_page";
inline constexpr std::string_view kProbeInt4Qk = "probe_int4_qk";
inline constexpr std::string_view kProbeInt4PvNn = "probe_int4_pv_nn";
inline constexpr std::string_view kBenchMoeN128M32 = "bench_moe_n128_m32";
inline constexpr std::string_view kBenchMoeN64M32 = "bench_moe_n64_m32";
inline constexpr std::string_view kBenchMoeN128GateIndirectM32 = "bench_moe_n128_gate_indirect_m32";
inline constexpr std::string_view kBenchMoeN64GateIndirectM32 = "bench_moe_n64_gate_indirect_m32";
inline constexpr std::string_view kBenchMoeN128UpGeluIndirectM32 = "bench_moe_n128_up_gelu_indirect_m32";
inline constexpr std::string_view kBenchMoeN64UpGeluIndirectM32 = "bench_moe_n64_up_gelu_indirect_m32";
inline constexpr std::string_view kBenchMoeN256Sg4UpGeluIndirectM32 = "bench_moe_n256_sg4_up_gelu_indirect_m32";
inline constexpr std::string_view kBenchMoeN128Sg4UpGeluIndirectM32 = "bench_moe_n128_sg4_up_gelu_indirect_m32";
inline constexpr std::string_view kBenchMoeN256UpGeluIndirectM16 = "bench_moe_n256_up_gelu_indirect_m16";
inline constexpr std::string_view kBenchMoeN256UpGeluPipeM32 = "bench_moe_n256_up_gelu_pipe_m32";
inline constexpr std::string_view kBenchMoeUpGeluKsplit2M32 = "bench_moe_up_gelu_ksplit2_m32";
inline constexpr std::string_view kBenchMoeUpGeluKsplit4M32 = "bench_moe_up_gelu_ksplit4_m32";
inline constexpr std::string_view kBenchDenseQ4N256Pipe = "bench_dense_q4_n256_pipe";
inline constexpr std::string_view kBenchDenseQ4N256Sg4 = "bench_dense_q4_n256_sg4";
inline constexpr std::string_view kBenchDenseQ4N256M64Sg4 = "bench_dense_q4_n256_m64_sg4";

// mHC (the maxwell_moe manifold-constrained hyper-connection,
// kernels/shared/mhc.metal, ops::Mhc): the per-row mapping gates and
// Sinkhorn residual matrix, the streams' weighted contraction (a block's
// input and the head reduce), the in-place expand-and-mix, and the
// head's contraction weights.
inline constexpr std::string_view kMhcModule = "mhc_module";
inline constexpr std::string_view kMhcMappings = "mhc_mappings";
inline constexpr std::string_view kMhcWeightedSum = "mhc_weighted_sum";
inline constexpr std::string_view kMhcExpandMix = "mhc_expand_mix";
inline constexpr std::string_view kMhcHeadWeights = "mhc_head_weights";
inline constexpr std::string_view kMhcProject = "mhc_project";

// MBSA (maxwell_moe's multi-block sparse attention indexer,
// kernels/shared/mbsa_indexer.metal, ops::Mbsa): the fused index
// projection — normalized, rotated group queries to the queries scratch and
// the shared head's per-token keys to the index plane — and the per-group
// route emit into the sparse attention's block lists.
inline constexpr std::string_view kMbsaIndexProject = "mbsa_index_project";
inline constexpr std::string_view kMbsaRoute = "mbsa_route";

// The nemotron target's KV2 group-16 core of 128 (kv::Core::Kv2Group16D128,
// suffix _k2q16d128): its QKV prepare and no-gate gather pipelines — the
// split/reduce names compose the shared stems with the suffix.
inline constexpr std::string_view kPrefillAttentionQkvK2q16d128 = "prefill_attention_qkv_k2q16d128";
inline constexpr std::string_view kPrefillAttentionGatherK2q16d128 = "prefill_attention_gather_k2q16d128";
inline constexpr std::string_view kVerifyAttentionQkvK2q16d128 = "verify_attention_qkv_k2q16d128";
inline constexpr std::string_view kVerifyAttentionGatherK2q16d128 = "verify_attention_gather_k2q16d128";

// The ungated MoE of NVIDIA Nemotron (ops::MoE's ungatedExperts +
// sharedExpertUnitWeight): the sigmoid+bias select that appends the shared
// expert's route at weight 1, the "_r" (EpReluSquared) epilogue tag of the
// staged expert stem kMoeExpertGgufM — moe_expert_gguf_m8_r[_n] and
// _m32_r[_n] — and the stem of the dense unit-weight shared-expert passes,
// moe_shared_gguf_m8 and moe_shared_gguf_m32.
inline constexpr std::string_view kMoeRouteSelectSigmoidShared = "moe_route_select_sigmoid_shared";
inline constexpr std::string_view kMoeSharedGgufM = "moe_shared_gguf_m";

} // namespace richengine::ops
