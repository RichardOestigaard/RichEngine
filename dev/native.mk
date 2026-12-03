ENGINE_TEST_BUILD := $(BUILD)/engine-tests
ENGINE_TEST_CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Werror -Iruntime -Idev \
	$(MACOS_TARGET_FLAG) $(EXTRA_DEFINES) $(TEST_EXTRA_DEFINES)
# Production flags less -O3, so Metal optimizes at its default -O2. With
# metal 32023 the kernels built with them get the same AIR as at -O3, but
# three production kernels do not (shared/gguf_linear, moe_gguf,
# normalization): a test that recompiles those needs PROD_METALFLAGS.
TEST_METALFLAGS := $(filter-out -O3,$(PROD_METALFLAGS))
# Include the shared tools and production flags: some tests also link the
# production library or metallib, and all share ENGINE_LINKFLAGS.
TEST_CONFIG_DIGEST := $(shell printf '%s\0' $(CONFIG_DIGEST) \
	$(call shell-quote,$(ENGINE_TEST_CXXFLAGS)) \
	$(call shell-quote,$(TEST_METALFLAGS)) | shasum -a 256 | cut -c1-16)
ENGINE_SANITIZER_BUILD := $(BUILD)/sanitizers
ENGINE_SANITIZER_CXXFLAGS := -std=c++20 -O1 -g -fno-omit-frame-pointer \
	-Wall -Wextra -Werror -Iruntime -Idev $(MACOS_TARGET_FLAG)
SANITIZER_CONFIG_DIGEST := $(shell printf '%s\0' $(CONFIG_DIGEST) \
	$(call shell-quote,$(ENGINE_SANITIZER_CXXFLAGS)) \
	| shasum -a 256 | cut -c1-16)
# Offline kernel tuning lives outside the production library. The dev tool
# and its tests compile these sources directly.
TUNING_SOURCES := \
	dev/tuning/Tuning.cpp \
	dev/tuning/Measurement.cpp \
	dev/tuning/LinearTuning.cpp \
	dev/tuning/TuningWorkloads.cpp
# Control-plane tests compile the runtime sources they check: their sanitizer
# builds cannot use the unsanitized engine library, and none links a framework.
CACHE_SOURCES := \
	runtime/engine/cache/KvPool.cpp \
	runtime/engine/cache/KvCache.cpp \
	runtime/engine/cache/StateCache.cpp \
	runtime/engine/cache/Cache.cpp \
	runtime/engine/cache/CacheAdoption.cpp \
	runtime/engine/cache/CacheProbe.cpp \
	runtime/engine/memory/WriteBehind.cpp
BACKEND_CONTROL_SOURCES := \
	runtime/engine/Scheduler.cpp \
	runtime/model/DraftContextPlan.cpp \
	$(CACHE_SOURCES) \
	runtime/engine/Engine.cpp
NATIVE_RUNTIME_SOURCES := $(BACKEND_CONTROL_SOURCES) \
	runtime/wire/Protocol.cpp \
	runtime/wire/NativeRuntime.cpp
TEST_SLOT_FILE_ASAN := $(ENGINE_SANITIZER_BUILD)/slot-file-asan-ubsan
TEST_SLOT_FILE_TSAN := $(ENGINE_SANITIZER_BUILD)/slot-file-tsan
TEST_CACHE_DIRECTORY_ASAN := $(ENGINE_SANITIZER_BUILD)/cache-directory-asan-ubsan
TEST_CACHE_DIRECTORY_TSAN := $(ENGINE_SANITIZER_BUILD)/cache-directory-tsan
TEST_PERSISTENT_CACHE_ASAN := $(ENGINE_SANITIZER_BUILD)/persistent-cache-asan-ubsan
TEST_PERSISTENT_CACHE_TSAN := $(ENGINE_SANITIZER_BUILD)/persistent-cache-tsan
TEST_BACKEND_ASAN := $(ENGINE_SANITIZER_BUILD)/kv-first-engine-asan-ubsan
TEST_BACKEND_TSAN := $(ENGINE_SANITIZER_BUILD)/kv-first-engine-tsan
TEST_FD_TRANSPORT_ASAN := $(ENGINE_SANITIZER_BUILD)/native-fd-asan-ubsan
TEST_FD_TRANSPORT_TSAN := $(ENGINE_SANITIZER_BUILD)/native-fd-tsan
TEST_OPERATOR_TUNING_ASAN := $(ENGINE_SANITIZER_BUILD)/operator-tuning-asan-ubsan
TEST_OPERATOR_TUNING_TSAN := $(ENGINE_SANITIZER_BUILD)/operator-tuning-tsan
TEST_OPERATOR_MEASUREMENT_ASAN := $(ENGINE_SANITIZER_BUILD)/operator-measurement-asan-ubsan
TEST_OPERATOR_MEASUREMENT_TSAN := $(ENGINE_SANITIZER_BUILD)/operator-measurement-tsan
TEST_ANE_FFN_CALIBRATION_ASAN := $(ENGINE_SANITIZER_BUILD)/ane-ffn-calibration-asan-ubsan
TEST_ANE_FFN_CALIBRATION_TSAN := $(ENGINE_SANITIZER_BUILD)/ane-ffn-calibration-tsan
TEST_MEMORY_TEST := $(ENGINE_TEST_BUILD)/engine-memory-plan
TEST_VISION_PREPARATION := $(ENGINE_TEST_BUILD)/vision-preparation
TEST_AFFINE_PREPARATION := $(ENGINE_TEST_BUILD)/affine-preparation
TEST_PACKED_CACHE := $(ENGINE_TEST_BUILD)/packed-cache
TEST_AFFINE_CHECKPOINT := $(ENGINE_TEST_BUILD)/affine-checkpoint
TEST_AFFINE_BLOCK := $(ENGINE_TEST_BUILD)/affine-block
TEST_OQ_CHECKPOINT := $(ENGINE_TEST_BUILD)/oq-checkpoint
TEST_OQ_WRITE := $(ENGINE_TEST_BUILD)/oq-write
TEST_WEIGHT_SOURCE := $(ENGINE_TEST_BUILD)/weight-source
TEST_SPARSE_ROW_STORE := $(ENGINE_TEST_BUILD)/sparse-row-store
TEST_EXPERT_CHUNK_LAYOUT := $(ENGINE_TEST_BUILD)/expert-chunk-layout
TEST_EXPERT_SLOT_RECYCLER := $(ENGINE_TEST_BUILD)/expert-slot-recycler
TEST_GGUF_FILE := $(ENGINE_TEST_BUILD)/gguf-file
TEST_GGUF_PROJECTION := $(ENGINE_TEST_BUILD)/gguf-projection
TEST_GGUF_I4B := $(ENGINE_TEST_BUILD)/gguf-i4b
TEST_GGUF_OQI4B := $(ENGINE_TEST_BUILD)/gguf-oqi4b
TEST_GGUF_PREFILL_INT8 := $(ENGINE_TEST_BUILD)/gguf-prefill-int8
TEST_ANE_FFN := $(ENGINE_TEST_BUILD)/ane-ffn
TEST_ANE_FFN_CALIBRATION := $(ENGINE_TEST_BUILD)/ane-ffn-calibration
TEST_ANE_FFN_STARTUP := $(ENGINE_TEST_BUILD)/ane-ffn-startup
TEST_ANE_PROGRAM_FAULTS := $(ENGINE_TEST_BUILD)/ane-program-faults
TEST_GGUF_DEQUANT := $(ENGINE_TEST_BUILD)/gguf-dequant
TEST_GGUF_ROTATION := $(ENGINE_TEST_BUILD)/gguf-rotation
TEST_TRELLIS := $(ENGINE_TEST_BUILD)/trellis
TEST_GGUF_MOE := $(ENGINE_TEST_BUILD)/gguf-moe
TEST_GGUF_REFERENCE := $(ENGINE_TEST_BUILD)/gguf-reference
TEST_GGUF_PLANNER := $(ENGINE_TEST_BUILD)/gguf-planner
TEST_GGUF_PREPARATION := $(ENGINE_TEST_BUILD)/gguf-preparation
TEST_GGUF_TRELLIS_IMAGE := $(ENGINE_TEST_BUILD)/gguf-trellis-image
TEST_GGUF_DEQUANT_AIR := $(ENGINE_TEST_BUILD)/gguf-dequant.air
TEST_GGUF_DEQUANT_LIB := $(ENGINE_TEST_BUILD)/gguf-dequant.metallib
# The oQ (oMLX) format checks dispatch both production and dequant test
# kernels, so their library links the production AIRs and the test one.
TEST_OQ_FORMATS := $(ENGINE_TEST_BUILD)/oq-formats
TEST_OQ_FORMATS_LIB := $(ENGINE_TEST_BUILD)/oq-formats.metallib
# Every hash the weight tests compare against, and how to update them.
WEIGHT_GOLDENS := dev/tests/fixtures/weight-goldens/goldens.json
TEST_KV_PAGE_CACHE_TEST := $(ENGINE_TEST_BUILD)/kv-page-cache
TEST_KV_FIRST_CACHE_TEST := $(ENGINE_TEST_BUILD)/kv-first-cache
TEST_DRAFT_CONTEXT_PLAN_TEST := $(ENGINE_TEST_BUILD)/draft-context-plan
TEST_RAGGED_SCHEDULER_TEST := $(ENGINE_TEST_BUILD)/ragged-scheduler
TEST_NGRAM_INDEX_TEST := $(ENGINE_TEST_BUILD)/ngram-index
TEST_MODEL_POLICY_TEST := $(ENGINE_TEST_BUILD)/model-policy
TEST_KV_FIRST_ENGINE_TEST := $(ENGINE_TEST_BUILD)/kv-first-engine
TEST_ELASTIC_KV_TEST := $(ENGINE_TEST_BUILD)/elastic-kv-pool
TEST_PROTOCOL_TEST := $(ENGINE_TEST_BUILD)/protocol
TEST_NATIVE_LOOP_TEST := $(ENGINE_TEST_BUILD)/native-engine-loop
TEST_FD_TRANSPORT_TEST := $(ENGINE_TEST_BUILD)/native-fd-transport
TEST_BOOTSTRAP_TEST := $(ENGINE_TEST_BUILD)/runtime-bootstrap
TEST_RESOURCES_TEST := $(ENGINE_TEST_BUILD)/runtime-resources
TEST_KV_PAGE_TIER_TEST := $(ENGINE_TEST_BUILD)/kv-page-tier
TEST_METRICS_TEST := $(ENGINE_TEST_BUILD)/runtime-metrics
TEST_MODEL_PACKAGE_TEST := $(ENGINE_TEST_BUILD)/model-package
TEST_MINICPM5_MOE := $(ENGINE_TEST_BUILD)/minicpm5-moe
TEST_QWEN4_EXP_PACKAGE_TEST := $(ENGINE_TEST_BUILD)/qwen4-exp-package
TEST_QWEN4_EXP_STREAM := $(ENGINE_TEST_BUILD)/qwen4-exp-stream
TEST_MTP_FUSION := $(ENGINE_TEST_BUILD)/mtp-fusion
TEST_MTP_FUSION_GOLDEN := $(ENGINE_TEST_BUILD)/mtp_golden.bin
TEST_MTP_CONTINUATION_GOLDEN := $(ENGINE_TEST_BUILD)/mtp_continuation_golden.bin
TEST_QWEN4_MTP_RUNNER := $(ENGINE_TEST_BUILD)/qwen4-mtp-runner
TEST_MEMORY_AUDIT_TEST := $(ENGINE_TEST_BUILD)/memory-audit
TEST_MEMORY_GOVERNOR_TEST := $(ENGINE_TEST_BUILD)/memory-governor
TEST_COMPOSITE_STATE_TEST := $(ENGINE_TEST_BUILD)/composite-state-storage
TEST_STATUS_TEST := $(ENGINE_TEST_BUILD)/runtime-status
TEST_Q8_CPU_TEST := $(ENGINE_TEST_BUILD)/q8-paged-kv
TEST_Q8_METAL_TEST := $(ENGINE_TEST_BUILD)/q8-paged-kv-metal
TEST_Q8_STORAGE_TEST := $(ENGINE_TEST_BUILD)/q8-page-storage
TEST_Q8_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/q8-flash-attention
TEST_Q8_PREFILL_TEST := $(ENGINE_TEST_BUILD)/q8-chunked-prefill
TEST_FP8_METAL_TEST := $(ENGINE_TEST_BUILD)/fp8-paged-kv-metal
TEST_FP8_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/fp8-flash-attention
TEST_Q4_SGMATRIX_TEST := $(ENGINE_TEST_BUILD)/q4-sgmatrix
TEST_Q4_BATCH_TEST := $(ENGINE_TEST_BUILD)/q4-batched-projection
TEST_Q4_PREFILL_TEST := $(ENGINE_TEST_BUILD)/q4-prefill-projection
TEST_MOE_METAL_TEST := $(ENGINE_TEST_BUILD)/moe-metal
TEST_GDN_METAL_TEST := $(ENGINE_TEST_BUILD)/gdn-metal
TEST_QWEN4EXP_SMOKE := $(ENGINE_TEST_BUILD)/qwen4exp-smoke
TEST_OPERATOR_WORKSPACE := $(ENGINE_TEST_BUILD)/operator-workspace
TEST_OPERATOR_TUNING := $(ENGINE_TEST_BUILD)/operator-tuning
TEST_OPERATOR_MEASUREMENT := $(ENGINE_TEST_BUILD)/operator-measurement
TEST_EXECUTION_PLANS := $(ENGINE_TEST_BUILD)/execution-plans
TEST_MODEL_EXECUTION_PLANS := $(ENGINE_TEST_BUILD)/model-execution-plans
TEST_GEMMA4_TARGET := $(ENGINE_TEST_BUILD)/gemma4-target
TEST_DIFFUSION_GEMMA := $(ENGINE_TEST_BUILD)/diffusion-gemma
TEST_ATTENTION_PLAN := $(ENGINE_TEST_BUILD)/paged-attention-plan
TEST_HD512_ATTENTION := $(ENGINE_TEST_BUILD)/hd512-attention
TEST_LINEAR_PLAN := $(ENGINE_TEST_BUILD)/linear-plan
TEST_LINEAR_TUNING := $(ENGINE_TEST_BUILD)/linear-tuning
TEST_TUNING_WORKLOADS := $(ENGINE_TEST_BUILD)/tuning-workloads
TUNE_KERNELS := $(ENGINE_TEST_BUILD)/tune-kernels
TEST_DFLASH_BATCH_CONTROL_TEST := $(ENGINE_TEST_BUILD)/dflash-batch-control
TEST_DRAFT_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/draft-attention
TEST_ANE_DSPARK_MEMORY_TEST := $(ENGINE_TEST_BUILD)/ane-dspark-memory
TEST_GDN_DECODE_TEST := $(ENGINE_TEST_BUILD)/gdn-decode
TEST_MAMBA2_DECODE_TEST := $(ENGINE_TEST_BUILD)/mamba2-decode
TEST_DRAFT_SELECTOR_TEST := $(ENGINE_TEST_BUILD)/draft-selector
TEST_TARGET_SAMPLING_TEST := $(ENGINE_TEST_BUILD)/target-sampling
TEST_VERIFY_INPUT_TEST := $(ENGINE_TEST_BUILD)/verify-input
TEST_CANVAS_KERNELS_TEST := $(ENGINE_TEST_BUILD)/canvas-kernels
TEST_ATTENTION_LANE_ABI := $(ENGINE_TEST_BUILD)/attention-lane-abi
TEST_GELU_SATURATION_TEST := $(ENGINE_TEST_BUILD)/gelu-saturation
TEST_MAMBA2_H128_PIPELINE_TEST := $(ENGINE_TEST_BUILD)/mamba2-h128-pipelines
TEST_Q4_PREFILL_PROFILE := $(ENGINE_TEST_BUILD)/q4-prefill-profile
TEST_Q4_DECODE_PROFILE := $(ENGINE_TEST_BUILD)/q4-decode-profile
TEST_I8_PREFILL_AB := $(ENGINE_TEST_BUILD)/i8-prefill-ab
TEST_GGUF_DECODE_SWEEP := $(ENGINE_TEST_BUILD)/gguf-decode-sweep
TEST_BACKEND_BENCHMARK := $(ENGINE_TEST_BUILD)/backend-benchmark
TEST_DFA_BENCHMARK := $(ENGINE_TEST_BUILD)/dfa-benchmark
TEST_DFA_LANE_ABI := $(ENGINE_TEST_BUILD)/dfa-lane-abi
TEST_LANE_BINDINGS := $(ENGINE_TEST_BUILD)/lane-bindings
TEST_TREE_LEAF_PATCH := $(ENGINE_TEST_BUILD)/tree-leaf-patch
TEST_DECODE_PROFILE := $(ENGINE_TEST_BUILD)/decode-profile
# The same profiler linked against the namespaced block-8 engine archive;
# production qwen4exp dispatch selects that geometry, so the width-four tool
# is not an apples-to-apples decode measurement.
TEST_DECODE_PROFILE8 := $(ENGINE_TEST_BUILD)/decode-profile8
TEST_ATTENTION_SWEEP := $(ENGINE_TEST_BUILD)/attention-sweep
TEST_SWA_ATTENTION_BENCH := $(ENGINE_TEST_BUILD)/swa-attention-bench
TEST_QSA_INDEXER_BENCH := $(ENGINE_TEST_BUILD)/qsa-indexer-bench
TEST_MBSA_ROUTE_BENCH := $(ENGINE_TEST_BUILD)/mbsa-route-bench
TEST_DSPARK_SELECT_AB := $(ENGINE_TEST_BUILD)/dspark-select-ab
TEST_GDN_CHUNKED_BENCH := $(ENGINE_TEST_BUILD)/gdn-chunked-bench
TEST_GGUF_PROJECTION_BENCHMARK := $(ENGINE_TEST_BUILD)/gguf-projection-benchmark
TEST_MIXED_GEMM_BENCH := $(ENGINE_TEST_BUILD)/mixed-gemm-bench
TEST_GGUF_PREFILL_TILE_BENCH := $(ENGINE_TEST_BUILD)/gguf-prefill-tile-bench
TEST_GGUF_PREFILL_TILE_AIR := $(ENGINE_TEST_BUILD)/gguf-prefill-tile-bench.air
TEST_GGUF_PREFILL_TILE_LIB := $(ENGINE_TEST_BUILD)/gguf-prefill-tile-bench.metallib
TEST_Q4_NAXR_AB := $(ENGINE_TEST_BUILD)/q4-naxr-ab
TEST_Q4_NAXR_AB_BASE_AIR := $(ENGINE_TEST_BUILD)/q4-naxr-ab-base.air
TEST_Q4_NAXR_AB_BASE_LIB := $(ENGINE_TEST_BUILD)/q4-naxr-ab-base.metallib
TEST_Q4_NAXR_AB_NAXR_AIR := $(ENGINE_TEST_BUILD)/q4-naxr-ab-naxr.air
TEST_Q4_NAXR_AB_NAXR_LIB := $(ENGINE_TEST_BUILD)/q4-naxr-ab-naxr.metallib
TEST_GGUF_MOE_BENCHMARK := $(ENGINE_TEST_BUILD)/gguf-moe-benchmark
TEST_ANE_MOE_BENCHMARK := $(ENGINE_TEST_BUILD)/ane-moe-benchmark
TEST_ANE_FORWARD_BENCHMARK := $(ENGINE_TEST_BUILD)/ane-forward-benchmark
TEST_ANE_PREDRAFT_BENCHMARK := $(ENGINE_TEST_BUILD)/ane-predraft-benchmark
TEST_ANE_DSPARK_BENCHMARK := $(ENGINE_TEST_BUILD)/ane-dspark-benchmark
TEST_COREAI_SHIM := $(ENGINE_TEST_BUILD)/libcoreai_shim.dylib
TEST_MTL4_BENCHMARK := $(ENGINE_TEST_BUILD)/mtl4-benchmark
TEST_GRAPH_ENCODE_BENCHMARK := $(ENGINE_TEST_BUILD)/graph-encode-benchmark
TEST_ML_ENCODER_BENCH := $(ENGINE_TEST_BUILD)/ml-encoder-bench
TEST_MODEL_RUNTIME_ORACLE := $(ENGINE_TEST_BUILD)/model-runtime-oracle
TEST_AFFINE_SOURCE_ORACLE := $(ENGINE_TEST_BUILD)/affine-source-oracle
WEIGHT_DIGESTS := $(ENGINE_TEST_BUILD)/weight-digests
TEST_VISION_ENCODER_TEST := $(ENGINE_TEST_BUILD)/vision-encoder
TEST_Q8_AIR := $(ENGINE_TEST_BUILD)/q8-paged-kv.air
TEST_Q8_LIB := $(ENGINE_TEST_BUILD)/q8-paged-kv.metallib
# Prototype only: the per-simdgroup cooperative-tensor attention tile has its
# own library and test so the production path never links it.
TEST_MPP_ATTENTION_TEST := $(ENGINE_TEST_BUILD)/mpp-simdgroup-attention
TEST_MPP_ATTENTION_AIR := $(ENGINE_TEST_BUILD)/mpp-simdgroup-attention.air
TEST_MPP_ATTENTION_LIB := $(ENGINE_TEST_BUILD)/mpp-simdgroup-attention.metallib
# The accumulator-precision probe: bfloat vs float MPP PV destinations.
TEST_ACC16_PROBE_TEST := $(ENGINE_TEST_BUILD)/acc16-probe
TEST_ACC16_PROBE_AIR := $(ENGINE_TEST_BUILD)/acc16-probe.air
TEST_ACC16_PROBE_LIB := $(ENGINE_TEST_BUILD)/acc16-probe.metallib
# The stage-barrier self-test: mutual and producer/consumer dispatches of
# kernels/common/stage_barrier.h, plus the bounded-failure case.
TEST_STAGE_BARRIER_TEST := $(ENGINE_TEST_BUILD)/stage-barrier-test
TEST_STAGE_BARRIER_AIR := $(ENGINE_TEST_BUILD)/stage-barrier-test.air
TEST_STAGE_BARRIER_LIB := $(ENGINE_TEST_BUILD)/stage-barrier-test.metallib
# Both Q8 tests share the attention and store kernels of both phases.
TEST_Q8_KERNEL_SOURCES := \
	runtime/metal/kernels/prefill/paged_attention.metal \
	runtime/metal/kernels/decode/paged_attention.metal \
	runtime/metal/kernels/prefill/paged_attention_store.metal \
	runtime/metal/kernels/decode/paged_attention_store.metal \
	runtime/metal/kernels/decode/attention_qkv.metal
TEST_Q8_KERNEL_AIRS := $(patsubst runtime/metal/kernels/%.metal,$(ENGINE_TEST_BUILD)/kernels/%.air,$(TEST_Q8_KERNEL_SOURCES))
TEST_FP8_AIR := $(ENGINE_TEST_BUILD)/fp8-paged-kv.air
TEST_FP8_LIB := $(ENGINE_TEST_BUILD)/fp8-paged-kv.metallib
# The fp8 tier's split and store kernels; the fp8 attention test also links
# the shared reduce and q8 splits for its read-path comparison.
TEST_FP8_KERNEL_SOURCES := \
	runtime/metal/kernels/decode/fp8_attention.metal \
	runtime/metal/kernels/prefill/fp8_attention.metal \
	runtime/metal/kernels/decode/fp8_attention_store.metal \
	runtime/metal/kernels/prefill/fp8_attention_store.metal
TEST_FP8_KERNEL_AIRS := $(patsubst runtime/metal/kernels/%.metal,$(ENGINE_TEST_BUILD)/kernels/%.air,$(TEST_FP8_KERNEL_SOURCES))
TEST_FP8_ATTENTION_LIB := $(ENGINE_TEST_BUILD)/fp8-attention.metallib
# Bench-only MoE expert-pass variants (canvas-step tuning); production
# dispatch never names them.
TEST_MOE_PREFILL_BENCH := $(ENGINE_TEST_BUILD)/moe-prefill-bench
TEST_MOE_PREFILL_AIR := $(ENGINE_TEST_BUILD)/moe-prefill-bench.air
TEST_MOE_PREFILL_LIB := $(ENGINE_TEST_BUILD)/moe-prefill-bench.metallib
# Every library a MetalBackend loads has the kernel that ends its residency;
# the test libraries built without the production kernels link it in.
TEST_RESIDENCY_AIR := $(ENGINE_TEST_BUILD)/kernels/shared/residency.air
TEST_Q8_ATTENTION_LIB := $(ENGINE_TEST_BUILD)/q8-attention.metallib
TEST_METAL_BACKEND_TEST := $(ENGINE_TEST_BUILD)/metal-backend
TEST_HANDOFF_TEST := $(ENGINE_TEST_BUILD)/handoff
TEST_METAL_BACKEND_AIR := $(ENGINE_TEST_BUILD)/metal-backend.air
TEST_GPU_DISPATCH_AIR := $(ENGINE_TEST_BUILD)/kernels/shared/gpu_dispatch.air
TEST_METAL_BACKEND_LIB := $(ENGINE_TEST_BUILD)/metal-backend.metallib
TEST_PRODUCTION_LIB := $(ENGINE_TEST_BUILD)/production-and-test.metallib

TEST_SLOT_FILE := $(ENGINE_TEST_BUILD)/slot-file
TEST_VERIFY_BUDGET := $(ENGINE_TEST_BUILD)/verify-budget
TEST_ANE_DSPARK_CONTRACT := $(ENGINE_TEST_BUILD)/ane-dspark-contract
TEST_ANE_DSPARK_POLICY := $(ENGINE_TEST_BUILD)/ane-dspark-policy
TEST_CACHE_DIRECTORY := $(ENGINE_TEST_BUILD)/cache-directory
TEST_PERSISTENT_CACHE := $(ENGINE_TEST_BUILD)/persistent-cache

TEST_CPU_TARGETS := $(TEST_SLOT_FILE) $(TEST_VERIFY_BUDGET) $(TEST_ANE_DSPARK_CONTRACT) $(TEST_ANE_DSPARK_POLICY) $(TEST_CACHE_DIRECTORY) $(TEST_VISION_PREPARATION) $(TEST_PACKED_CACHE) $(TEST_AFFINE_CHECKPOINT) $(TEST_AFFINE_BLOCK) $(TEST_OQ_CHECKPOINT) $(TEST_OQ_WRITE) $(TEST_WEIGHT_SOURCE) $(TEST_SPARSE_ROW_STORE) $(TEST_EXPERT_CHUNK_LAYOUT) $(TEST_EXPERT_SLOT_RECYCLER) $(TEST_OPERATOR_WORKSPACE) \
	$(TEST_GGUF_FILE) \
	$(TEST_GGUF_REFERENCE) $(TEST_GGUF_PLANNER) \
	$(TEST_TUNING_WORKLOADS) \
	$(TEST_LINEAR_PLAN) $(TEST_LINEAR_TUNING) \
	$(TEST_OPERATOR_TUNING) \
	$(TEST_OPERATOR_MEASUREMENT) \
	$(TEST_ANE_FFN_CALIBRATION) \
	$(TEST_ANE_FFN_STARTUP) \
	$(TEST_EXECUTION_PLANS) \
	$(TEST_MODEL_EXECUTION_PLANS) \
	$(TEST_GEMMA4_TARGET) \
	$(TEST_DIFFUSION_GEMMA) \
	$(TEST_MEMORY_TEST) \
	$(TEST_KV_PAGE_CACHE_TEST) \
	$(TEST_KV_FIRST_CACHE_TEST) \
	$(TEST_PERSISTENT_CACHE) \
	$(TEST_DRAFT_CONTEXT_PLAN_TEST) \
	$(TEST_RAGGED_SCHEDULER_TEST) \
	$(TEST_NGRAM_INDEX_TEST) \
	$(TEST_MODEL_POLICY_TEST) \
	$(TEST_KV_FIRST_ENGINE_TEST) \
	$(TEST_ELASTIC_KV_TEST) \
	$(TEST_PROTOCOL_TEST) \
	$(TEST_NATIVE_LOOP_TEST) \
	$(TEST_FD_TRANSPORT_TEST) \
	$(TEST_BOOTSTRAP_TEST) \
	$(TEST_METRICS_TEST) \
	$(TEST_MEMORY_AUDIT_TEST) \
	$(TEST_MEMORY_GOVERNOR_TEST) \
	$(TEST_STATUS_TEST) \
	$(TEST_Q8_CPU_TEST)

TEST_METAL_TARGETS := $(TEST_AFFINE_PREPARATION) \
	$(TEST_Q4_SGMATRIX_TEST) $(TEST_TUNING_WORKLOADS) \
	$(TEST_GGUF_PROJECTION) $(TEST_GGUF_PREFILL_INT8) $(TEST_GGUF_I4B) $(TEST_GGUF_OQI4B) \
	$(TEST_ANE_FFN) \
	$(TEST_ANE_PROGRAM_FAULTS) \
	$(TEST_GGUF_DEQUANT) \
	$(TEST_OQ_FORMATS) \
	$(TEST_GGUF_ROTATION) \
	$(TEST_TRELLIS) \
	$(TEST_GGUF_MOE) \
	$(TEST_GGUF_PREPARATION) \
	$(TEST_GGUF_TRELLIS_IMAGE) \
	$(TEST_LINEAR_TUNING) \
	$(TEST_ATTENTION_PLAN) \
	$(TEST_HD512_ATTENTION) \
	$(TEST_LINEAR_PLAN) \
	$(TEST_RESOURCES_TEST) \
	$(TEST_KV_PAGE_TIER_TEST) \
	$(TEST_MODEL_PACKAGE_TEST) \
	$(TEST_MINICPM5_MOE) \
	$(TEST_QWEN4_EXP_PACKAGE_TEST) \
	$(TEST_QWEN4_EXP_STREAM) \
	$(TEST_COMPOSITE_STATE_TEST) \
	$(TEST_Q8_METAL_TEST) \
	$(TEST_Q8_STORAGE_TEST) \
	$(TEST_Q8_ATTENTION_TEST) \
	$(TEST_Q8_PREFILL_TEST) \
	$(TEST_FP8_METAL_TEST) \
	$(TEST_FP8_ATTENTION_TEST) \
	$(TEST_Q4_BATCH_TEST) \
	$(TEST_Q4_PREFILL_TEST) \
	$(TEST_MOE_METAL_TEST) \
	$(TEST_GDN_METAL_TEST) \
	$(TEST_QWEN4EXP_SMOKE) \
	$(TEST_DFLASH_BATCH_CONTROL_TEST) \
	$(TEST_DRAFT_ATTENTION_TEST) \
	$(TEST_ANE_DSPARK_MEMORY_TEST) \
	$(TEST_GDN_DECODE_TEST) \
	$(TEST_MAMBA2_DECODE_TEST) \
	$(TEST_DRAFT_SELECTOR_TEST) \
	$(TEST_TARGET_SAMPLING_TEST) \
	$(TEST_VERIFY_INPUT_TEST) \
	$(TEST_DFA_LANE_ABI) \
	$(TEST_LANE_BINDINGS) \
	$(TEST_TREE_LEAF_PATCH) \
	$(TEST_ATTENTION_LANE_ABI) \
	$(TEST_CANVAS_KERNELS_TEST) \
	$(TEST_GELU_SATURATION_TEST) \
	$(TEST_MAMBA2_H128_PIPELINE_TEST) \
	$(TEST_METAL_BACKEND_TEST) \
	$(TEST_HANDOFF_TEST) \
	$(TEST_STAGE_BARRIER_TEST) $(TEST_STAGE_BARRIER_LIB) \
	$(LIB) $(TEST_METAL_BACKEND_LIB) $(TEST_PRODUCTION_LIB) $(TEST_Q8_LIB) $(TEST_Q8_ATTENTION_LIB) \
	$(TEST_FP8_LIB) $(TEST_FP8_ATTENTION_LIB) \
	$(TEST_GGUF_DEQUANT_LIB) \
	$(TEST_OQ_FORMATS_LIB)

# Keep every output that uses a flag set together, including standalone
# benchmarks, real-model tests and intermediate test AIRs/metallibs.
TEST_CONFIG_TARGETS := $(filter-out $(LIB),$(sort $(TEST_CPU_TARGETS) $(TEST_METAL_TARGETS))) \
	$(TEST_MTP_FUSION) $(TEST_QWEN4_MTP_RUNNER) \
	$(TEST_MODEL_RUNTIME_ORACLE) $(TEST_VISION_ENCODER_TEST) $(TEST_AFFINE_SOURCE_ORACLE) \
	$(TEST_DECODE_PROFILE) $(TEST_ATTENTION_SWEEP) $(TEST_SWA_ATTENTION_BENCH) $(TEST_QSA_INDEXER_BENCH) $(TEST_MBSA_ROUTE_BENCH) $(TEST_DSPARK_SELECT_AB) $(TEST_GDN_CHUNKED_BENCH) \
	$(TEST_GGUF_DECODE_SWEEP) \
	$(TEST_GGUF_PROJECTION_BENCHMARK) $(TEST_MIXED_GEMM_BENCH) \
	$(TEST_GGUF_MOE_BENCHMARK) \
	$(TEST_ANE_MOE_BENCHMARK) $(TEST_ANE_FORWARD_BENCHMARK) \
	$(TEST_ANE_PREDRAFT_BENCHMARK) \
	$(TEST_ANE_DSPARK_BENCHMARK) \
	$(TEST_MTL4_BENCHMARK) $(TEST_ML_ENCODER_BENCH) $(TEST_GRAPH_ENCODE_BENCHMARK) \
	$(TEST_Q8_AIR) $(TEST_Q8_KERNEL_AIRS) $(TEST_FP8_AIR) $(TEST_RESIDENCY_AIR) $(TEST_METAL_BACKEND_AIR) \
	$(TEST_GGUF_DEQUANT_AIR) \
	$(TEST_MPP_ATTENTION_TEST) $(TEST_MPP_ATTENTION_AIR) $(TEST_MPP_ATTENTION_LIB) \
	$(TEST_ACC16_PROBE_TEST) $(TEST_ACC16_PROBE_AIR) $(TEST_ACC16_PROBE_LIB) \
	$(TEST_STAGE_BARRIER_TEST) $(TEST_STAGE_BARRIER_AIR) $(TEST_STAGE_BARRIER_LIB) \
	$(TEST_MOE_PREFILL_BENCH) $(TEST_MOE_PREFILL_AIR) $(TEST_MOE_PREFILL_LIB) \
	$(TEST_GGUF_PREFILL_TILE_BENCH) $(TEST_GGUF_PREFILL_TILE_AIR) $(TEST_GGUF_PREFILL_TILE_LIB) \
	$(TEST_Q4_NAXR_AB) $(TEST_Q4_NAXR_AB_BASE_LIB) $(TEST_Q4_NAXR_AB_NAXR_LIB)
# Benchmarks and the tuning tool that build with the production flags.
PRODUCTION_FLAG_TOOLS := $(TEST_Q4_PREFILL_PROFILE) $(TEST_Q4_DECODE_PROFILE) \
	$(TEST_I8_PREFILL_AB) \
	$(TEST_BACKEND_BENCHMARK) $(TEST_DFA_BENCHMARK) $(TUNE_KERNELS) $(WEIGHT_DIGESTS)
PRODUCTION_CONFIG_TARGETS += $(PRODUCTION_FLAG_TOOLS)
SANITIZER_CONFIG_TARGETS := $(TEST_SLOT_FILE_ASAN) $(TEST_SLOT_FILE_TSAN) \
	$(TEST_CACHE_DIRECTORY_ASAN) $(TEST_CACHE_DIRECTORY_TSAN) \
	$(TEST_PERSISTENT_CACHE_ASAN) $(TEST_PERSISTENT_CACHE_TSAN) \
	$(TEST_BACKEND_ASAN) $(TEST_BACKEND_TSAN) \
	$(TEST_FD_TRANSPORT_ASAN) $(TEST_FD_TRANSPORT_TSAN) \
	$(TEST_OPERATOR_TUNING_ASAN) $(TEST_OPERATOR_TUNING_TSAN) \
	$(TEST_OPERATOR_MEASUREMENT_ASAN) $(TEST_OPERATOR_MEASUREMENT_TSAN) \
	$(TEST_ANE_FFN_CALIBRATION_ASAN) $(TEST_ANE_FFN_CALIBRATION_TSAN)

# These binaries compile runtime, tuning and test sources directly. Header
# prerequisites and the force dependency are not compiler input files.
ENGINE_TEST_HEADERS := $(filter %.h %.hpp,$(PRODUCTION_ENGINE_INPUTS)) \
	$(wildcard dev/tuning/*.hpp dev/tests/engine/*.hpp)
TEST_INPUTS = $(filter-out %.h %.hpp,$(BUILD_INPUTS))
$(filter-out %.air %.metallib,$(TEST_CONFIG_TARGETS)) $(PRODUCTION_FLAG_TOOLS) \
	$(SANITIZER_CONFIG_TARGETS): $(ENGINE_TEST_HEADERS)

$(ENGINE_TEST_BUILD):
	mkdir -p $@

$(ENGINE_SANITIZER_BUILD):
	mkdir -p $@

$(TEST_WEIGHT_SOURCE): dev/tests/engine/weight_source_test.cpp runtime/model/WeightSource.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_SPARSE_ROW_STORE): dev/tests/engine/sparse_row_store_test.cpp runtime/model/SparseRowStore.cpp \
		runtime/model/SsdReaders.cpp runtime/model/WeightSource.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_EXPERT_CHUNK_LAYOUT): dev/tests/engine/expert_chunk_layout_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< -o $@

$(TEST_EXPERT_SLOT_RECYCLER): dev/tests/engine/expert_slot_recycler_test.cpp runtime/model/ExpertSlotRecycler.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_AFFINE_CHECKPOINT): dev/tests/engine/affine_checkpoint_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_AFFINE_BLOCK): dev/tests/engine/affine_block_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_OQ_CHECKPOINT): dev/tests/engine/oq_checkpoint_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_OQ_WRITE): dev/tests/engine/oq_write_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_AFFINE_PREPARATION): dev/tests/engine/affine_preparation_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_PACKED_CACHE): dev/tests/engine/packed_cache_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_VISION_PREPARATION): dev/tests/engine/vision_preparation_test.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_FILE): dev/tests/engine/gguf_file_test.cpp runtime/model/GgufFile.cpp runtime/model/GgufTrellis.cpp runtime/model/WeightSource.cpp \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_GGUF_PROJECTION): dev/tests/engine/gguf_projection_test.mm $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_I4B): dev/tests/engine/gguf_i4b_test.mm $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_OQI4B): dev/tests/engine/gguf_oqi4b_test.mm $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_PREFILL_INT8): dev/tests/engine/gguf_prefill_int8_test.mm $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_ANE_FFN): dev/tests/engine/ane_ffn_test.mm \
	$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_ANE_PROGRAM_FAULTS): dev/tests/engine/ane_program_faults_test.mm \
	$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_INSTRUMENTED_ANE_OBJECT) $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_ANE_FFN_STARTUP): dev/tests/engine/ane_ffn_startup_test.cpp \
	$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_HANDOFF_TEST): dev/tests/engine/handoff_test.mm \
	$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_DEQUANT): dev/tests/engine/gguf_dequant_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_ROTATION): dev/tests/engine/gguf_rotation_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_TRELLIS): dev/tests/engine/trellis_test.mm $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_REFERENCE): dev/tests/engine/gguf_reference_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_PLANNER): dev/tests/engine/gguf_planner_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_PREPARATION): dev/tests/engine/gguf_preparation_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_TRELLIS_IMAGE): dev/tests/engine/gguf_trellis_image_test.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# Production flags, not TEST_METALFLAGS: gguf-dequant checks the shipped
# dequantizer bitwise, so it compiles as production does (its AIR does not
# depend on -O3 with metal 32023, but that of some kernels does).
$(TEST_GGUF_DEQUANT_AIR): dev/tests/engine/gguf_dequant_test.metal \
		$(KERNEL_HEADERS) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

$(TEST_GGUF_DEQUANT_LIB): $(TEST_GGUF_DEQUANT_AIR) $(TEST_RESIDENCY_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

# The production kernels and the dequant test kernels in one library: the oQ
# checks dispatch both gguf_embed_* and gguf_test_dequant_*.
$(TEST_OQ_FORMATS_LIB): $(PRODUCTION_AIRS) $(TEST_GGUF_DEQUANT_AIR) $(LIB)
	$(RUN_CONFIGURED) $(METALLIB) $(filter %.air,$^) -o $@

$(TEST_OQ_FORMATS): dev/tests/engine/oq_formats_test.mm \
	$(ENGINE_LIBRARY) $(TEST_OQ_FORMATS_LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MEMORY_TEST): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/memory/MemoryPlan.cpp \
		dev/tests/engine/engine_memory_plan_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_KV_PAGE_CACHE_TEST): runtime/engine/cache/KvPool.cpp \
		runtime/engine/cache/KvCache.cpp \
		dev/tests/engine/kv_page_cache_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_DRAFT_CONTEXT_PLAN_TEST): runtime/model/DraftContextPlan.cpp \
		dev/benchmarks/PrefillWork.hpp \
		dev/tests/engine/draft_context_plan_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_RAGGED_SCHEDULER_TEST): runtime/engine/Scheduler.cpp \
		dev/tests/engine/ragged_scheduler_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_NGRAM_INDEX_TEST): runtime/model/NgramIndex.hpp \
		dev/tests/engine/ngram_index_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_MODEL_POLICY_TEST): runtime/model/ModelPolicy.hpp runtime/model/ModelTuning.hpp \
		dev/tests/engine/model_policy_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_KV_FIRST_CACHE_TEST): $(CACHE_SOURCES) runtime/model/SlotFile.cpp \
		dev/tests/engine/kv_first_cache_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_ELASTIC_KV_TEST): runtime/engine/cache/KvPool.cpp \
		dev/tests/engine/elastic_kv_pool_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_PROTOCOL_TEST): runtime/wire/Protocol.cpp \
		dev/tests/engine/ProtocolPeer.cpp dev/tests/engine/protocol_test.cpp \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_NATIVE_LOOP_TEST): $(NATIVE_RUNTIME_SOURCES) \
		runtime/engine/memory/MemoryGovernor.cpp runtime/engine/memory/MemoryControl.cpp \
		runtime/model/ExpertLookaheadControl.cpp \
		dev/tests/engine/ProtocolPeer.cpp \
		dev/tests/engine/native_engine_loop_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_BOOTSTRAP_TEST): dev/tests/engine/runtime_bootstrap_test.mm \
		dev/tests/engine/ProtocolPeer.cpp $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		dev/tests/engine/ProtocolPeer.cpp $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_RESOURCES_TEST): dev/tests/engine/runtime_resources_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_KV_PAGE_TIER_TEST): dev/tests/engine/kv_page_tier_test.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_METRICS_TEST): dev/tests/engine/runtime_metrics_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_MODEL_PACKAGE_TEST): dev/tests/engine/model_package_test.cpp \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MINICPM5_MOE): dev/tests/engine/minicpm5_moe_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_QWEN4_EXP_PACKAGE_TEST): dev/tests/engine/qwen4_exp_package_test.cpp \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_QWEN4_EXP_STREAM): dev/tests/engine/qwen4_exp_stream_test.cpp \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MTP_FUSION): dev/tests/engine/mtp_fusion_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< -o $@

$(TEST_QWEN4_MTP_RUNNER): dev/tests/engine/qwen4_mtp_runner_test.cpp \
	$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MTP_FUSION_GOLDEN): scratch/dmtp/golden_to_bin.py \
		scratch/dmtp/mtp_golden.npz | $(ENGINE_TEST_BUILD)
	$(PYTHON) scratch/dmtp/golden_to_bin.py \
		--input scratch/dmtp/mtp_golden.npz --output $@

$(TEST_MTP_CONTINUATION_GOLDEN): scratch/dmtp/golden_to_bin.py \
		scratch/dmtp/mtp_continuation_golden.npz | $(ENGINE_TEST_BUILD)
	$(PYTHON) scratch/dmtp/golden_to_bin.py \
		--input scratch/dmtp/mtp_continuation_golden.npz --output $@

$(TEST_MEMORY_AUDIT_TEST): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/memory/MemoryPlan.cpp runtime/engine/memory/MemoryAudit.cpp \
		dev/tests/engine/memory_audit_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_MEMORY_GOVERNOR_TEST): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/memory/MemoryPlan.cpp runtime/engine/memory/MemoryGovernor.cpp \
		runtime/model/ExpertLookaheadControl.cpp \
		dev/tests/engine/memory_governor_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_COMPOSITE_STATE_TEST): dev/tests/engine/composite_state_storage_test.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_STATUS_TEST): runtime/metal/DeviceCapabilities.cpp \
		runtime/engine/memory/MemoryPlan.cpp runtime/engine/memory/MemoryAudit.cpp \
		runtime/wire/Status.cpp \
		dev/tests/engine/runtime_status_test.cpp | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(TEST_Q8_CPU_TEST): dev/tests/engine/q8_paged_kv_test.cc | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< -o $@

$(TEST_Q8_AIR): dev/tests/engine/q8_page_format_oracle.metal runtime/metal/abi/ExecutionGeometry.h \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_Q8_LIB): $(TEST_Q8_AIR) $(TEST_RESIDENCY_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(ENGINE_TEST_BUILD)/kernels/%.air: runtime/metal/kernels/%.metal \
		$(KERNEL_HEADERS) \
		| $(ENGINE_TEST_BUILD)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_Q8_ATTENTION_LIB): $(TEST_Q8_KERNEL_AIRS)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_Q8_ATTENTION_TEST): dev/tests/engine/q8_flash_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_Q8_ATTENTION_LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MPP_ATTENTION_AIR): dev/tests/engine/mpp_simdgroup_attention_test.metal \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_MPP_ATTENTION_LIB): $(TEST_MPP_ATTENTION_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_MPP_ATTENTION_TEST): dev/tests/engine/mpp_simdgroup_attention_test.mm \
		$(TEST_MPP_ATTENTION_LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

$(TEST_MOE_PREFILL_AIR): dev/tests/engine/moe_prefill_bench.metal \
		$(KERNEL_HEADERS) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_MOE_PREFILL_LIB): $(TEST_MOE_PREFILL_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_MOE_PREFILL_BENCH): dev/tests/engine/moe_prefill_bench_metal_test.mm \
		$(TEST_MOE_PREFILL_LIB) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

# A benchmark, not a parity gate: no MTL_SHADER_VALIDATION — it inflates
# every kernel ~10x. Parity still runs inside the binary (exit non-zero on
# failure); for a validated run, prefix MTL_SHADER_VALIDATION=1 by hand.
.PHONY: test-moe-prefill-bench
test-moe-prefill-bench: $(TEST_MOE_PREFILL_BENCH) $(TEST_MOE_PREFILL_LIB) $(LIB)
	$(TEST_MOE_PREFILL_BENCH) $(LIB) $(TEST_MOE_PREFILL_LIB)

$(TEST_ACC16_PROBE_AIR): dev/tests/engine/acc16_probe.metal \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_ACC16_PROBE_LIB): $(TEST_ACC16_PROBE_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_ACC16_PROBE_TEST): dev/tests/engine/acc16_probe.mm \
		$(TEST_ACC16_PROBE_LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

$(TEST_STAGE_BARRIER_AIR): dev/tests/engine/stage_barrier_test.metal \
		runtime/metal/kernels/common/stage_barrier.h | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_STAGE_BARRIER_LIB): $(TEST_STAGE_BARRIER_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_STAGE_BARRIER_TEST): dev/tests/engine/stage_barrier_test.mm \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

.PHONY: test-stage-barrier
test-stage-barrier: $(TEST_STAGE_BARRIER_TEST) $(TEST_STAGE_BARRIER_LIB)
	$(METAL_TEST_ENV) $(TEST_STAGE_BARRIER_TEST) $(TEST_STAGE_BARRIER_LIB)

# The prototype check runs on demand only; it is not part of test-engine-metal.
.PHONY: test-mpp-attention
test-mpp-attention: $(TEST_MPP_ATTENTION_TEST) $(TEST_MPP_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_MPP_ATTENTION_TEST) $(TEST_MPP_ATTENTION_LIB) $(MPP_ATTENTION_ARGS)

.PHONY: test-acc16-probe
test-acc16-probe: $(TEST_ACC16_PROBE_TEST) $(TEST_ACC16_PROBE_LIB)
	$(METAL_TEST_ENV) $(TEST_ACC16_PROBE_TEST) $(TEST_ACC16_PROBE_LIB)

.PHONY: test-q8-attention
test-q8-attention: $(TEST_Q8_ATTENTION_TEST) $(TEST_Q8_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_ATTENTION_TEST) $(TEST_Q8_ATTENTION_LIB)

$(TEST_Q8_PREFILL_TEST): dev/tests/engine/q8_chunked_prefill_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_Q8_ATTENTION_LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_FP8_AIR): dev/tests/engine/fp8_page_format_oracle.metal \
		runtime/metal/abi/ExecutionGeometry.h | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

$(TEST_FP8_LIB): $(TEST_FP8_AIR) $(TEST_RESIDENCY_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

# The fp8 kernels plus the two attention translation units that carry the
# shared reduce and the q8 splits the fp8 benchmark compares against.
$(TEST_FP8_ATTENTION_LIB): $(TEST_FP8_KERNEL_AIRS) \
		$(ENGINE_TEST_BUILD)/kernels/decode/paged_attention.air \
		$(ENGINE_TEST_BUILD)/kernels/prefill/paged_attention.air \
		$(TEST_RESIDENCY_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_FP8_METAL_TEST): dev/tests/engine/fp8_paged_kv_metal_test.mm | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LINKFLAGS) -o $@

$(TEST_FP8_ATTENTION_TEST): dev/tests/engine/fp8_flash_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(TEST_FP8_ATTENTION_LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_Q4_SGMATRIX_TEST): dev/tests/engine/q4_sgmatrix_metal_test.mm $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_Q4_BATCH_TEST): dev/tests/engine/q4_batched_projection_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_Q4_PREFILL_TEST): dev/tests/engine/q4_prefill_projection_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MOE_METAL_TEST): dev/tests/engine/moe_metal_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_MOE): dev/tests/engine/gguf_moe_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GDN_METAL_TEST): dev/tests/engine/gdn_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# Builds a synthetic qwen4exp package in a temp directory — every tensor
# family at the compiled kernels' fixed geometry, shrunken elsewhere — then
# loads it through the production loader and drives a prefill through the
# production TargetModel encoder. Needs the production metallib as argv[1].
$(TEST_QWEN4EXP_SMOKE): dev/tests/engine/qwen4exp_smoke_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_OPERATOR_WORKSPACE): dev/tests/engine/operator_workspace_test.cc \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_EXECUTION_PLANS): dev/tests/engine/execution_plans_test.cc \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MODEL_EXECUTION_PLANS): dev/tests/engine/model_execution_plan_test.cpp \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GEMMA4_TARGET): dev/tests/engine/gemma4_target_test.cpp \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DIFFUSION_GEMMA): dev/tests/engine/diffusion_gemma_test.cpp \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_LINEAR_TUNING): dev/tests/engine/linear_tuning_test.cc $(TUNING_SOURCES) \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) \
		$(ENGINE_LINKFLAGS) -o $@

$(TEST_TUNING_WORKLOADS): dev/tests/engine/tuning_workloads_test.cpp $(TUNING_SOURCES) \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) \
		$(ENGINE_LINKFLAGS) -o $@

$(TUNE_KERNELS): dev/tuning/tune_kernels.mm $(TUNING_SOURCES) \
		$(ENGINE_LIBRARY) $(BUILD_ID_HEADER) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) -Idev -fobjc-arc -include $(BUILD_ID_HEADER) \
		$(TEST_INPUTS) $(ENGINE_LINKFLAGS) -o $@

# Offline kernel measurement for this device and model: reports every key
# where a precompiled candidate beats the policy default in runtime/ops.
# Run on an idle host after a kernel or policy change.
.PHONY: tune-kernels
tune-kernels: preflight $(TARGET) $(TUNE_KERNELS) $(LIB)
	$(TUNE_KERNELS) $(LIB) "$(MODEL_ROOT)" $(TUNE_ARGS)

$(TEST_ATTENTION_PLAN): dev/tests/engine/paged_attention_plan_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The hd512 (Gemma 4 global) split kernels' one-pass vs two-pass parity and
# timing, dispatched straight against the production metallib. Standalone:
# the kernels live in $(LIB) and the test pool uses only the inline ABI
# placement helpers, so it links no engine objects.
$(TEST_HD512_ATTENTION): dev/tests/engine/hd512_attention_metal_test.mm \
		$(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

$(TEST_LINEAR_PLAN): dev/tests/engine/linear_plan_test.mm $(TUNING_SOURCES) \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(TUNING_SOURCES) \
		$(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DFLASH_BATCH_CONTROL_TEST): dev/tests/engine/dflash_batch_control_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DRAFT_ATTENTION_TEST): dev/tests/engine/draft_attention_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_ANE_DSPARK_MEMORY_TEST): dev/tests/engine/ane_dspark_memory_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GDN_DECODE_TEST): dev/tests/engine/gdn_decode_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MAMBA2_DECODE_TEST): dev/tests/engine/mamba2_decode_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DRAFT_SELECTOR_TEST): dev/tests/engine/draft_selector_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_TARGET_SAMPLING_TEST): dev/tests/engine/target_sampling_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_VERIFY_INPUT_TEST): dev/tests/engine/verify_input_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DFA_LANE_ABI): dev/tests/engine/dfa_lane_abi_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_LANE_BINDINGS): dev/tests/engine/lane_bindings_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_TREE_LEAF_PATCH): dev/tests/engine/tree_leaf_patch_metal_test.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# Focused width-native DFA ABI check. In the default build this is width 4;
# test-dfa-lane-abi-width8 rebuilds it in a separate width-8 tree.
.PHONY: test-dfa-lane-abi
test-dfa-lane-abi: $(TEST_DFA_LANE_ABI) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DFA_LANE_ABI) $(LIB)

.PHONY: test-dfa-lane-abi-width8
test-dfa-lane-abi-width8:
	$(MAKE) --no-print-directory BUILD=build-width8-dfa \
		EXTRA_DEFINES="$(EXTRA_DEFINES) -DRICHENGINE_MAXIMUM_BATCH_WIDTH=8u" \
		test-dfa-lane-abi

# The width-native lane binding ABI of the MTP/NMTP draft rings, anchors and
# attention plus the LFM conv verify/commit state lanes. Width 4 in the
# default build; test-lane-bindings-width8 rebuilds it in the width-8 tree.
.PHONY: test-lane-bindings
test-lane-bindings: $(TEST_LANE_BINDINGS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_LANE_BINDINGS) $(LIB)

.PHONY: test-lane-bindings-width8
test-lane-bindings-width8:
	$(MAKE) --no-print-directory BUILD=build-width8-dfa \
		EXTRA_DEFINES="$(EXTRA_DEFINES) -DRICHENGINE_MAXIMUM_BATCH_WIDTH=8u" \
		test-lane-bindings

# The comb leaf patch's lane and row placement. The default build covers
# production lane width 4 at verify geometry 16; the recursive targets cover
# experimental lane width 8 and the block-8 verify geometry.
.PHONY: test-tree-leaf-patch
test-tree-leaf-patch: $(TEST_TREE_LEAF_PATCH) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TREE_LEAF_PATCH) $(LIB)

.PHONY: test-tree-leaf-patch-width8
test-tree-leaf-patch-width8:
	$(MAKE) --no-print-directory BUILD=build-width8-dfa \
		EXTRA_DEFINES="$(EXTRA_DEFINES) -DRICHENGINE_MAXIMUM_BATCH_WIDTH=8u" \
		test-tree-leaf-patch

.PHONY: test-tree-leaf-patch-verify8
test-tree-leaf-patch-verify8:
	$(MAKE) --no-print-directory BUILD=build8 \
		EXTRA_DEFINES="$(EXTRA_DEFINES) $(VERIFY8_DEFINES)" \
		test-tree-leaf-patch

# Width-native verify attention ABI reflection: every physical page table
# occupies its lane slot before masks, block lists, per-lane parameters and
# policy/window payloads. Standalone because the production metallib is the
# system under test.
$(TEST_ATTENTION_LANE_ABI): dev/tests/engine/attention_lane_abi_metal_test.mm \
	$(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

.PHONY: test-attention-lane-abi
test-attention-lane-abi: $(TEST_ATTENTION_LANE_ABI) $(LIB)
	$(METAL_TEST_ENV) $(TEST_ATTENTION_LANE_ABI) $(LIB)

.PHONY: test-attention-lane-abi-width8
test-attention-lane-abi-width8:
	$(MAKE) --no-print-directory BUILD=build-width8-dfa \
		EXTRA_DEFINES="$(EXTRA_DEFINES) -DRICHENGINE_MAXIMUM_BATCH_WIDTH=8u" \
		test-attention-lane-abi

# Standalone like the mpp probe: the kernels live in the production
# metallib, so the test links no engine objects and takes $(LIB) as argv[1].
$(TEST_CANVAS_KERNELS_TEST): dev/tests/engine/canvas_kernels_metal_test.mm \
	$(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

# CANVAS_KERNELS_ARGS passes the metallib path then [reps].
.PHONY: test-canvas-kernels
test-canvas-kernels: $(TEST_CANVAS_KERNELS_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_CANVAS_KERNELS_TEST) $(LIB) $(CANVAS_KERNELS_ARGS)

.PHONY: test-gelu-saturation
test-gelu-saturation: $(TEST_GELU_SATURATION_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GELU_SATURATION_TEST) $(LIB)

$(TEST_GELU_SATURATION_TEST): dev/tests/engine/gelu_saturation_metal_test.mm \
	$(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

.PHONY: test-mamba2-h128-pipelines
test-mamba2-h128-pipelines: $(TEST_MAMBA2_H128_PIPELINE_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_MAMBA2_H128_PIPELINE_TEST) $(LIB)

.PHONY: test-mamba2-h128-pipelines8
test-mamba2-h128-pipelines8: $(TEST_MAMBA2_H128_PIPELINE_TEST) $(LIB8)
	$(METAL_TEST_ENV) $(TEST_MAMBA2_H128_PIPELINE_TEST) $(LIB8)

$(TEST_MAMBA2_H128_PIPELINE_TEST): dev/tests/engine/mamba2_h128_pipeline_test.mm \
	$(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

$(TEST_Q4_PREFILL_PROFILE): dev/benchmarks/q4_prefill_profile.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_Q4_DECODE_PROFILE): dev/benchmarks/q4_decode_profile.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_I8_PREFILL_AB): dev/benchmarks/i8_prefill_ab.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GGUF_DECODE_SWEEP): dev/benchmarks/gguf_decode_sweep.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_Q8_METAL_TEST): dev/tests/engine/q8_paged_kv_metal_test.mm | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LINKFLAGS) -o $@

$(TEST_Q8_STORAGE_TEST): dev/tests/engine/q8_page_storage_test.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_METAL_BACKEND_AIR): dev/tests/engine/metal_backend_test.metal \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(TEST_METALFLAGS) -c $< -o $@

# gpu_dispatch.metal joins the test library so the GPU-encoded span path
# (RICHENGINE_GPU_SPANS) can encode through gpu_encode in backend tests and
# the mtl4 benchmark's gpuspan graph; the kernels/%.air pattern rule builds it.
$(TEST_METAL_BACKEND_LIB): $(TEST_METAL_BACKEND_AIR) $(TEST_RESIDENCY_AIR) \
		$(TEST_GPU_DISPATCH_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

# The production kernels and the test kernels of metal_backend_test.metal in
# one library, for the kernel tests that order a test copy between production
# dispatches. It relinks whenever the production library does.
$(TEST_PRODUCTION_LIB): $(PRODUCTION_AIRS) $(TEST_METAL_BACKEND_AIR) $(LIB)
	$(RUN_CONFIGURED) $(METALLIB) $(filter %.air,$^) -o $@

$(TEST_METAL_BACKEND_TEST): dev/tests/engine/metal_backend_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_VISION_ENCODER_TEST): dev/tests/engine/vision_encoder_test.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The oracle remembers the split's calibration under the build, as the engine does.
$(TEST_MODEL_RUNTIME_ORACLE): dev/tests/engine/model_runtime_oracle_test.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_ANE_OBJECT) \
		$(ENGINE_LIBRARY) $(LIB) $(BUILD_ID_HEADER) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc \
		-include $(BUILD_ID_HEADER) $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_ANE_OBJECT) \
		$(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# Compares the affine images loaded from an MLX model with the released
# package, including all padding and metadata bytes. test-engine-cpu builds it
# so it cannot break unnoticed; no target runs it, as it needs an installed MLX
# model and the matching package (DEVELOPMENT.md).
$(TEST_AFFINE_SOURCE_ORACLE): dev/tests/engine/affine_source_oracle_test.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(WEIGHT_DIGESTS): dev/tools/weight_digests.mm $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $< $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DECODE_PROFILE): dev/benchmarks/decode_profile.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DECODE_PROFILE8): BUILD_CONFIG := $(VERIFY8_CONFIG_DIGEST)
$(TEST_DECODE_PROFILE8): dev/benchmarks/decode_profile.mm \
		$(ENGINE8_INSTRUMENTED_METAL_OBJECT) $(ENGINE8_LIBRARY) $(LIB8) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(VERIFY8_DEFINES) \
		$(VERIFY8_NAMESPACE) -fobjc-arc $< \
		$(ENGINE8_INSTRUMENTED_METAL_OBJECT) $(ENGINE8_LIBRARY) \
		$(ENGINE8_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_ATTENTION_SWEEP): dev/benchmarks/attention_sweep.mm \
		dev/benchmarks/DispatchReplay.hpp \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The windowed (sliding-window) verify split+reduce A/B kernel bench on the
# int4 k4q4d128 core: two metallibs, identical inputs, per-pipeline GPU ms
# plus a bitwise output fingerprint per arm. A benchmark, not a parity gate —
# no test- alias, like the other benches.
$(TEST_SWA_ATTENTION_BENCH): dev/tests/engine/swa_attention_bench.mm \
		dev/benchmarks/DispatchReplay.hpp \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The QSA block-indexer scan A/B kernel bench: direct score/select dispatch
# over a synthetic paged index, per-kernel GPU ms plus byte-exact score and
# bitmap fingerprints. A benchmark, not a parity gate, like the other benches.
$(TEST_QSA_INDEXER_BENCH): dev/tests/engine/qsa_indexer_bench.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The Maxwell MBSA route A/B kernel bench: direct mbsa_route dispatch over a
# synthetic shuffled token-index page pool, GPU ms plus byte-exact list and
# count fingerprints. A benchmark, not a parity gate, like the other benches.
$(TEST_MBSA_ROUTE_BENCH): dev/tests/engine/mbsa_route_bench.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DSPARK_SELECT_AB): dev/benchmarks/dspark_select_ab.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The chunked GDN scan's parity-and-time sweep against the serial prefill
# scan (dev/benchmarks/gdn_chunked_bench.mm).
$(TEST_GDN_CHUNKED_BENCH): dev/benchmarks/gdn_chunked_bench.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The GGUF benchmarks call the operators directly; test-engine-cpu builds them
# so they cannot fall behind unnoticed.
$(TEST_GGUF_PROJECTION_BENCHMARK): dev/benchmarks/gguf_projection_benchmark.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# Affine Q4 decode/prefill/mixed-row GEMM ceiling probe
# (dev/benchmarks/mixed_gemm_bench.mm). It times production plans directly;
# the mixed case is a ceiling approximation, not an execution implementation.
$(TEST_MIXED_GEMM_BENCH): dev/benchmarks/mixed_gemm_bench.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The prefill tile-shape sweep: bench-only variant kernels of
# dev/benchmarks/gguf_prefill_tile_bench.metal (production flags, as the
# kernels they mirror) dispatched directly by the harness.
$(TEST_GGUF_PREFILL_TILE_AIR): dev/benchmarks/gguf_prefill_tile_bench.metal \
		$(KERNEL_HEADERS) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

$(TEST_GGUF_PREFILL_TILE_LIB): $(TEST_GGUF_PREFILL_TILE_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_GGUF_PREFILL_TILE_BENCH): dev/benchmarks/gguf_prefill_tile_bench.mm \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

# The NAXR-style register-dequantized Q4 small-M GEMM candidate against the
# production direct-packed tiles (dev/benchmarks/q4_naxr_ab.mm). The baseline
# kernels are the production q4_mpp_tiles.h instantiations at the production
# standard; the candidate needs cooperative-tensor operands, which metal4.1
# rejects (the Makefile's METAL40_FLAGS note), so its library is metal4.0.
# Bench-only: nothing here enters the production metallib.
$(TEST_Q4_NAXR_AB_BASE_AIR): dev/benchmarks/q4_naxr_ab_base.metal \
		$(KERNEL_HEADERS) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

$(TEST_Q4_NAXR_AB_BASE_LIB): $(TEST_Q4_NAXR_AB_BASE_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_Q4_NAXR_AB_NAXR_AIR): dev/benchmarks/q4_naxr_ab_naxr.metal \
		$(KERNEL_HEADERS) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(METAL) $(METAL40_FLAGS) -c $< -o $@

$(TEST_Q4_NAXR_AB_NAXR_LIB): $(TEST_Q4_NAXR_AB_NAXR_AIR)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(TEST_Q4_NAXR_AB): dev/benchmarks/q4_naxr_ab.mm \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		-framework Foundation -framework Metal -o $@

# A benchmark, not a parity gate: no MTL_SHADER_VALIDATION, as the other
# benches. The harness validates both arms against its CPU reference itself
# and exits non-zero on failure.
.PHONY: bench-q4-naxr-ab
bench-q4-naxr-ab: $(TEST_Q4_NAXR_AB) $(TEST_Q4_NAXR_AB_BASE_LIB) $(TEST_Q4_NAXR_AB_NAXR_LIB)
	$(TEST_Q4_NAXR_AB) $(TEST_Q4_NAXR_AB_BASE_LIB) $(TEST_Q4_NAXR_AB_NAXR_LIB) $(Q4_NAXR_AB_ARGS)

$(TEST_GGUF_MOE_BENCHMARK): dev/benchmarks/gguf_moe_benchmark.mm \
		dev/benchmarks/DispatchReplay.hpp \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The ANE MoE probe (docs/ANE_EXPERIMENTS.md): one 35B routed expert through
# the dense split's kernels and machinery against the GPU's own SwiGLU.
$(TEST_ANE_MOE_BENCHMARK): dev/benchmarks/ane_moe_benchmark.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The ANE floor/d1-forward probes (docs/ANE_EXPERIMENTS.md): per-evaluation
# floor anatomy and the LFM2-family d1-3B chained forward model.
$(TEST_ANE_FORWARD_BENCHMARK): dev/benchmarks/ane_forward_benchmark.mm \
		$(ENGINE_LIBRARY) $(LIB) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# The predraft transport A/B (docs/ANE_EXPERIMENTS.md): CoreML predict()
# against an in-memory MIL program over surfaces and CoreAI's public API.
# The CoreAI side is a small @_cdecl Swift shim — the framework exposes no
# C or Objective-C symbols.
$(TEST_COREAI_SHIM): dev/benchmarks/coreai_shim.swift | $(ENGINE_TEST_BUILD)
	swiftc -O -emit-library $< -o $@ -module-name CoreAIShim \
		-framework CoreAI -framework Metal

$(TEST_ANE_PREDRAFT_BENCHMARK): dev/benchmarks/ane_predraft_benchmark.mm \
		$(ENGINE_LIBRARY) $(LIB) $(TEST_COREAI_SHIM) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) \
		-L$(ENGINE_TEST_BUILD) -lcoreai_shim \
		-Wl,-rpath,$(abspath $(ENGINE_TEST_BUILD)) -o $@

$(TEST_ANE_DSPARK_BENCHMARK): dev/benchmarks/ane_dspark_benchmark.mm \
		dev/benchmarks/AneDSparkFixture.hpp \
		$(ENGINE_LIBRARY) $(LIB) $(COREAI_SHIM) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) \
		-L$(BUILD) -lrichengine_coreai \
		-Wl,-rpath,$(abspath $(BUILD)) -o $@

$(TEST_BACKEND_BENCHMARK): dev/benchmarks/backend_benchmark.mm \
		dev/benchmarks/PrefillWork.hpp \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) $(LIB) \
		$(BUILD_ID_HEADER) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) -include $(BUILD_ID_HEADER) $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_DFA_BENCHMARK): dev/benchmarks/dfa_benchmark.mm \
		$(ENGINE_LIBRARY) $(LIB) $(BUILD_ID_HEADER) \
		| $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) -include $(BUILD_ID_HEADER) $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_MTL4_BENCHMARK): dev/benchmarks/mtl4_benchmark.mm \
		$(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TEST_GRAPH_ENCODE_BENCHMARK): dev/benchmarks/graph_encode_benchmark.mm \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

# Standalone MTL4 encoder dispatch probe; engine-independent, so no engine
# library on the link line.
$(TEST_ML_ENCODER_BENCH): dev/tests/engine/ml_encoder_bench.mm | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) -fobjc-arc $< \
		$(ENGINE_LINKFLAGS) -o $@

.PHONY: verify-build-identity
verify-build-identity: $(TARGET) $(BUILD_ID_HEADER) $(BUILD_ID_STAMP)
	$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) check --root . \
		--header $(BUILD_ID_HEADER) --stamp $(BUILD_ID_STAMP) \
		$(BUILD_ID_CONSTANT_ARGS) --binary $(TARGET)

# Metal kernel tests run with GPU-side bounds checking so a kernel that writes
# past host-sized scratch fails here instead of corrupting memory under the
# real model. (The API debug layer is not enabled: it misestimates the 32-row
# prefill kernels' threadgroup memory, which Metal itself reports as 32768.)
METAL_TEST_ENV := MTL_SHADER_VALIDATION=1
test-engine: test-engine-cpu test-engine-metal

test-engine-cpu: $(TEST_CPU_TARGETS) $(TEST_ATTENTION_SWEEP) $(TUNE_KERNELS) \
		$(TEST_GGUF_PROJECTION_BENCHMARK) $(TEST_GGUF_MOE_BENCHMARK) \
		$(TEST_AFFINE_SOURCE_ORACLE) $(WEIGHT_DIGESTS)
	$(TEST_SLOT_FILE)
	$(TEST_VERIFY_BUDGET)
	$(TEST_ANE_DSPARK_CONTRACT)
	$(TEST_ANE_DSPARK_POLICY)
	$(TEST_CACHE_DIRECTORY)
	$(BUILD_ID_PYTHON) dev/tests/engine/run_vision_preparation.py $(TEST_VISION_PREPARATION) $(WEIGHT_GOLDENS)
	$(TEST_AFFINE_CHECKPOINT)
	$(TEST_AFFINE_BLOCK)
	$(TEST_OQ_CHECKPOINT)
	$(TEST_OQ_WRITE)
	$(TEST_WEIGHT_SOURCE)
	$(TEST_SPARSE_ROW_STORE)
	$(TEST_EXPERT_CHUNK_LAYOUT)
	$(TEST_EXPERT_SLOT_RECYCLER)
	$(TEST_GGUF_FILE)
	$(TEST_GGUF_REFERENCE) $(WEIGHT_GOLDENS)
	$(TEST_GGUF_PLANNER)
	$(TEST_TUNING_WORKLOADS)
	$(TEST_LINEAR_PLAN) --cpu
	$(TEST_LINEAR_TUNING) --cpu
	/bin/sh dev/tests/attention_sweep_cli.sh $(TEST_ATTENTION_SWEEP)
	/bin/sh dev/tests/tune_kernels_cli.sh $(TUNE_KERNELS)
	$(TEST_OPERATOR_WORKSPACE)
	$(TEST_OPERATOR_TUNING)
	$(TEST_OPERATOR_MEASUREMENT)
	$(TEST_ANE_FFN_CALIBRATION)
	$(TEST_ANE_FFN_STARTUP)
	$(TEST_EXECUTION_PLANS)
	$(TEST_MODEL_EXECUTION_PLANS)
	$(TEST_GEMMA4_TARGET)
	$(TEST_DIFFUSION_GEMMA)
	$(TEST_MEMORY_TEST)
	$(TEST_KV_PAGE_CACHE_TEST)
	$(TEST_KV_FIRST_CACHE_TEST)
	$(TEST_PERSISTENT_CACHE)
	$(TEST_DRAFT_CONTEXT_PLAN_TEST)
	$(TEST_RAGGED_SCHEDULER_TEST)
	$(TEST_KV_FIRST_ENGINE_TEST)
	$(TEST_ELASTIC_KV_TEST)
	$(TEST_PROTOCOL_TEST) dev/tests/engine/protocol_golden.txt
	$(TEST_NATIVE_LOOP_TEST)
	$(TEST_FD_TRANSPORT_TEST)
	$(TEST_BOOTSTRAP_TEST)
	$(TEST_METRICS_TEST)
	$(TEST_MEMORY_AUDIT_TEST)
	$(TEST_MEMORY_GOVERNOR_TEST)
	$(TEST_STATUS_TEST)
	$(TEST_Q8_CPU_TEST)

.PHONY: test-qwen4-exp-stream
# Shader validation currently deadlocks inside the Metal compiler service for
# this production-library pipeline batch, so this focused test opts out.
test-qwen4-exp-stream: $(TEST_QWEN4_EXP_STREAM) $(TEST_PRODUCTION_LIB)
	env -u MTL_SHADER_VALIDATION $(TEST_QWEN4_EXP_STREAM) $(TEST_PRODUCTION_LIB)

.PHONY: test-mtp-fusion
test-mtp-fusion: $(TEST_MTP_FUSION) $(TEST_MTP_FUSION_GOLDEN)
	$(TEST_MTP_FUSION) scratch/dmtp/mtp.safetensors $(TEST_MTP_FUSION_GOLDEN)

.PHONY: test-qwen4-mtp-runner
test-qwen4-mtp-runner: $(TEST_QWEN4_MTP_RUNNER) $(LIB) $(TEST_MTP_FUSION_GOLDEN) \
		$(TEST_MTP_CONTINUATION_GOLDEN)
	$(TEST_QWEN4_MTP_RUNNER) scratch/dmtp/mtp.safetensors $(LIB) \
		$(TEST_MTP_FUSION_GOLDEN) $(TEST_MTP_CONTINUATION_GOLDEN)

.PHONY: test-gguf-i4b
test-gguf-i4b: $(TEST_GGUF_I4B) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_I4B) $(TEST_PRODUCTION_LIB)

.PHONY: test-gguf-preparation
test-gguf-preparation: $(TEST_GGUF_PREPARATION) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_PREPARATION) $(TEST_PRODUCTION_LIB) $(WEIGHT_GOLDENS)

test-engine-metal: $(TEST_METAL_TARGETS)
	$(METAL_TEST_ENV) $(BUILD_ID_PYTHON) dev/tests/engine/run_affine_preparation.py $(TEST_AFFINE_PREPARATION) $(LIB) \
		$(WEIGHT_GOLDENS)
	$(METAL_TEST_ENV) $(TEST_GGUF_PREPARATION) $(LIB) $(WEIGHT_GOLDENS)
	$(METAL_TEST_ENV) $(TEST_GGUF_TRELLIS_IMAGE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_DEQUANT) $(TEST_GGUF_DEQUANT_LIB)
	$(METAL_TEST_ENV) $(TEST_OQ_FORMATS) $(TEST_OQ_FORMATS_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_ROTATION) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TRELLIS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_PROJECTION) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_PREFILL_INT8) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_I4B) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_ANE_FFN) $(LIB) kernels
	$(TEST_ANE_FFN) $(LIB) split
	$(TEST_ANE_FFN) $(LIB) faults
	$(TEST_ANE_FFN) $(LIB) program
	$(TEST_ANE_PROGRAM_FAULTS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_MOE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TUNING_WORKLOADS) $(LIB)
	$(METAL_TEST_ENV) $(TEST_LINEAR_TUNING) $(LIB)
	$(METAL_TEST_ENV) $(TEST_ATTENTION_PLAN) $(LIB)
	$(METAL_TEST_ENV) $(TEST_HD512_ATTENTION) $(LIB) --quick
	$(METAL_TEST_ENV) $(TEST_LINEAR_PLAN) $(LIB)
	$(TEST_LINEAR_PLAN) --capabilities $(LIB)
	$(METAL_TEST_ENV) $(TEST_RESOURCES_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_KV_PAGE_TIER_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_MODEL_PACKAGE_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_QWEN4_EXP_PACKAGE_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_QWEN4_EXP_STREAM) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_COMPOSITE_STATE_TEST) $(TEST_Q8_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_METAL_TEST) $(TEST_Q8_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_STORAGE_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_ATTENTION_TEST) $(TEST_Q8_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_Q8_PREFILL_TEST) $(TEST_Q8_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_FP8_METAL_TEST) $(TEST_FP8_LIB)
	$(METAL_TEST_ENV) $(TEST_FP8_ATTENTION_TEST) $(TEST_FP8_ATTENTION_LIB)
	$(METAL_TEST_ENV) $(TEST_Q4_BATCH_TEST) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_Q4_PREFILL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_Q4_SGMATRIX_TEST) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_MOE_METAL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GDN_METAL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_QWEN4EXP_SMOKE) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DFLASH_BATCH_CONTROL_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DRAFT_ATTENTION_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_ANE_DSPARK_MEMORY_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_GDN_DECODE_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_MAMBA2_DECODE_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DRAFT_SELECTOR_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_TARGET_SAMPLING_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_VERIFY_INPUT_TEST) $(LIB)
	$(METAL_TEST_ENV) $(TEST_DFA_LANE_ABI) $(LIB)
	$(METAL_TEST_ENV) $(TEST_CANVAS_KERNELS_TEST) $(LIB)
	$(METAL_TEST_ENV) RICHENGINE_MTL4_OFF=1 $(TEST_METAL_BACKEND_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_HANDOFF_TEST) $(TEST_METAL_BACKEND_LIB)
	$(METAL_TEST_ENV) $(TEST_STAGE_BARRIER_TEST) $(TEST_STAGE_BARRIER_LIB)

# The hd512 m2 parity and timing test alone (also part of test-engine-metal).
.PHONY: test-hd512
test-hd512: $(TEST_HD512_ATTENTION) $(LIB)
	$(METAL_TEST_ENV) $(TEST_HD512_ATTENTION) $(LIB)

.PHONY: test-real
# The vision fixture is named after the installed model's family: model.json
# for an upstream model, the manifest's model for a RichEngine package. Nothing is
# printed when the installation serves no vision (model.json's vision_format
# is none: --language-only, or a GGUF without an mmproj); every package has it.
VISION_FIXTURE_FAMILY := import json, pathlib, sys; root = pathlib.Path(sys.argv[1]); \
	record = root / "model.json"; \
	model = json.loads(record.read_text()) if record.is_file() else None; \
	print("" if model and model["vision_format"] == "none" else \
	      (model["family"] if model \
	       else json.loads((root / "manifest.json").read_text())["model"]).lower())
test-real: preflight $(TARGET) $(TEST_MODEL_RUNTIME_ORACLE) \
		$(TEST_VISION_ENCODER_TEST) $(LIB)
	family=$$($(BUILD_ID_PYTHON) -c '$(VISION_FIXTURE_FAMILY)' "$(MODEL_ROOT)") && \
		if test -n "$$family"; then \
			$(METAL_TEST_ENV) $(TEST_VISION_ENCODER_TEST) $(LIB) "$(MODEL_ROOT)" \
				dev/tests/fixtures/vision-parity/$$family; \
		else echo "vision parity: skipped, the installation serves text only"; fi
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)" --ane-ffn-share 0
	$(TEST_MODEL_RUNTIME_ORACLE) $(LIB) "$(MODEL_ROOT)"

.PHONY: benchmark-prefill benchmark-decode benchmark-backend benchmark-dfa \
	benchmark-decode-profile benchmark-decode-profile8 benchmark-attention-sweep benchmark-mixed-gemm \
	benchmark-gguf-projection benchmark-gguf-prefill-tile benchmark-gguf-moe benchmark-gdn-chunked
benchmark-prefill: all $(TEST_Q4_PREFILL_PROFILE)
	$(TEST_Q4_PREFILL_PROFILE) $(LIB)

benchmark-decode: all $(TEST_Q4_DECODE_PROFILE)
	$(TEST_Q4_DECODE_PROFILE) $(LIB)

# decode-profile replays the installed model's prefill and decode commands as
# separate dispatches; DECODE_PROFILE_ARGS passes --prompt-tokens/--cycles.
# The guard refuses to launch without proven host headroom and caps the
# backend's admitted memory at DECODE_PROFILE_MEMORY_MIB.
DECODE_PROFILE_MEMORY_MIB ?= 28672
benchmark-decode-profile: preflight $(TARGET) $(TEST_DECODE_PROFILE) $(LIB)
	$(BUILD_ID_PYTHON) dev/benchmarks/guard_decode_profile.py \
		--memory-cap-mib $(DECODE_PROFILE_MEMORY_MIB) -- \
		$(TEST_DECODE_PROFILE) $(LIB) "$(MODEL_ROOT)" $(DECODE_PROFILE_ARGS)

# The qwen4exp production geometry form. MODEL_ROOT still selects the model;
# MODEL_INSTALL=true is the documented measurement escape when that root is a
# resolved campaign tree rather than this checkout's installed model.
benchmark-decode-profile8: preflight $(TEST_DECODE_PROFILE8) $(LIB8)
	$(BUILD_ID_PYTHON) dev/benchmarks/guard_decode_profile.py \
		--memory-cap-mib $(DECODE_PROFILE_MEMORY_MIB) -- \
		$(TEST_DECODE_PROFILE8) $(LIB8) "$(MODEL_ROOT)" $(DECODE_PROFILE_ARGS)

# Attention kernels alone on one layer of synthetic Q8 history across cache
# lengths; ATTENTION_SWEEP_ARGS passes --histories/--shapes/--lanes/--repeat.
benchmark-attention-sweep: $(TEST_ATTENTION_SWEEP) $(LIB)
	$(TEST_ATTENTION_SWEEP) $(LIB) $(ATTENTION_SWEEP_ARGS)

# One GGUF projection on both decode tiles at every lane count and K split
# (the split tiers of runtime/ops/LinearGguf.cpp), or with prefill=R[,R...]
# on the 128-row prefill tile at each chunk of R rows; GGUF_PROJECTION_ARGS
# passes <fmt[+fmt+fmt]> <N[+N+N]> <K> [none|residual|gateup] [rounds]
# [prefill=R[,R...]|decode=R[,R...]]. Set GGUF_PROJECTION_OUTPUT to capture
# raw BF16 output for byte comparison between metallibs.
GGUF_PROJECTION_ARGS ?= q4k 5120 8192
benchmark-gguf-projection: $(TEST_GGUF_PROJECTION_BENCHMARK) $(LIB)
	$(TEST_GGUF_PROJECTION_BENCHMARK) $(LIB) $(GGUF_PROJECTION_ARGS)

# The affine mixed-row ceiling probe; MIXED_GEMM_ARGS passes
# [prefill-rows] [decode-rows] [rounds].
MIXED_GEMM_ARGS ?=
benchmark-mixed-gemm: $(TEST_MIXED_GEMM_BENCH) $(LIB)
	$(TEST_MIXED_GEMM_BENCH) $(LIB) $(MIXED_GEMM_ARGS)

# The gguf_prefill_tile shape sweep (dev/benchmarks/gguf_prefill_tile_bench.mm):
# GGUF_PREFILL_TILE_ARGS passes <fmt> <N> <K> <rows[,rows...]> [rounds] [check].
GGUF_PREFILL_TILE_ARGS ?= nvfp4 512 512 200,512 4 check
benchmark-gguf-prefill-tile: $(TEST_GGUF_PREFILL_TILE_BENCH) $(TEST_GGUF_PREFILL_TILE_LIB)
	$(TEST_GGUF_PREFILL_TILE_BENCH) $(TEST_GGUF_PREFILL_TILE_LIB) $(GGUF_PREFILL_TILE_ARGS)

# One MoE layer at the 35B shape, GGUF against affine Q4, on the device's
# plans and the other GGUF tile (ops/MoE.cpp); GGUF_MOE_ARGS passes [rounds]
# [gate/up format] [down format] (q4k q5k by default), or `int8` first for
# the staged-vs-int8 prefill A/B (MoeConfig::int8Passes, af4 defaults).
benchmark-gguf-moe: $(TEST_GGUF_MOE_BENCHMARK) $(LIB)
	$(TEST_GGUF_MOE_BENCHMARK) $(LIB) $(GGUF_MOE_ARGS)

# Chunked GDN scan against the serial prefill scan at both compiled head
# layouts, each RICHENGINE_GDN_CHUNKED factor, with a parity gate;
# GDN_CHUNKED_ARGS passes [tokens] [reps] (2048, 5).
GDN_CHUNKED_ARGS ?=
benchmark-gdn-chunked: $(TEST_GDN_CHUNKED_BENCH) $(LIB)
	$(TEST_GDN_CHUNKED_BENCH) $(LIB) $(GDN_CHUNKED_ARGS)

# ANE expert-eval A/B at the 35B shape; ANE_MOE_ARGS passes [rounds].
.PHONY: benchmark-ane-moe
benchmark-ane-moe: $(TEST_ANE_MOE_BENCHMARK) $(LIB)
	$(TEST_ANE_MOE_BENCHMARK) $(LIB) $(ANE_MOE_ARGS)

# ANE eval-floor anatomy + the d1-3B chained-forward model;
# ANE_FORWARD_ARGS passes [rounds].
.PHONY: benchmark-ane-forward
benchmark-ane-forward: $(TEST_ANE_FORWARD_BENCHMARK) $(LIB)
	$(TEST_ANE_FORWARD_BENCHMARK) $(LIB) $(ANE_FORWARD_ARGS)

# DSpark backbone transport: ANE_DSPARK_ARTIFACT names the .aimodel,
# ANE_DSPARK_ARGS optional [rounds].
.PHONY: benchmark-ane-dspark
benchmark-ane-dspark: $(TEST_ANE_DSPARK_BENCHMARK) $(LIB) $(COREAI_SHIM)
	$(TEST_ANE_DSPARK_BENCHMARK) $(LIB) "$(ANE_DSPARK_ARTIFACT)" $(ANE_DSPARK_ARGS)

# Predraft transport A/B: ANE_PREDRAFT_MODEL names the CoreML artifact,
# ANE_PREDRAFT_ARGS optional [rounds].
.PHONY: benchmark-ane-predraft
benchmark-ane-predraft: $(TEST_ANE_PREDRAFT_BENCHMARK) $(LIB)
	$(TEST_ANE_PREDRAFT_BENCHMARK) $(LIB) "$(or $(ANE_PREDRAFT_MODEL),/tmp/predraft_ab.mlmodel)" $(ANE_PREDRAFT_ARGS)

benchmark-backend: preflight $(TARGET) $(TEST_BACKEND_BENCHMARK) $(LIB)
	$(TEST_BACKEND_BENCHMARK) $(LIB) "$(MODEL_ROOT)"

# Real constrained decode through the engine's host-mask and GPU-DFA paths:
# dfa_pack.py writes the packed vocabulary, a production-compiled byte-DFA
# for a tool-call-style JSON schema, and a tokenized prompt; the benchmark
# then runs unconstrained/mask/mask-forced/dfa scenarios, reporting
# wall/GPU time and the DFA counters per run. A/B the GPU flags with
# RICHENGINE_DFA_MODE=forced|full (and _MERGE/_SPAN_SKIP_DRAFT); the pack's
# DFA mirror answers MASK_REQUESTs the way the server does.
DFA_BENCH_PACK := $(BUILD)/dfa-bench.pack
.PHONY: benchmark-dfa
benchmark-dfa: preflight $(TARGET) $(TEST_DFA_BENCHMARK) $(LIB)
	$(PYTHON) dev/benchmarks/dfa_pack.py "$(MODEL_ROOT)" $(DFA_BENCH_PACK)
	$(TEST_DFA_BENCHMARK) $(LIB) "$(MODEL_ROOT)" --pack $(DFA_BENCH_PACK) \
		$(DFA_BENCHMARK_ARGS)

# Weight-free CommandGraph host cost: graph building, submission encoding and
# destruction across the binding counts production dispatches use.
.PHONY: benchmark-graph-encode
benchmark-graph-encode: $(TEST_GRAPH_ENCODE_BENCHMARK) $(TEST_METAL_BACKEND_LIB)
	$(TEST_GRAPH_ENCODE_BENCHMARK) $(TEST_METAL_BACKEND_LIB) \
		$(GRAPH_ENCODE_BENCHMARK_ARGS)

# Metal 3 against Metal 4 submission encode cost on a decode-shaped graph of
# small dispatches; MTL4_BENCHMARK_ARGS passes [dispatches] [rounds].
.PHONY: benchmark-mtl4
benchmark-mtl4: $(TEST_MTL4_BENCHMARK) $(TEST_METAL_BACKEND_LIB)
	$(TEST_MTL4_BENCHMARK) $(TEST_METAL_BACKEND_LIB) $(MTL4_BENCHMARK_ARGS)
	RICHENGINE_MTL4=1 $(TEST_MTL4_BENCHMARK) $(TEST_METAL_BACKEND_LIB) \
		$(MTL4_BENCHMARK_ARGS)

# CPU tests that also run under the sanitizers: each is built three times
# from the same sources.
$(TEST_VERIFY_BUDGET): dev/tests/engine/verify_budget_test.cpp \
		runtime/model/SpeculativeRows.hpp runtime/model/VerifyBudget.cpp
$(TEST_ANE_DSPARK_CONTRACT): dev/tests/engine/ane_dspark_contract_test.cpp \
		runtime/model/ane/DSparkContract.cpp runtime/model/ane/DSparkContract.hpp
$(TEST_ANE_DSPARK_POLICY): dev/tests/engine/ane_dspark_policy_test.cpp \
		runtime/model/ane/DSparkPolicy.cpp runtime/model/ane/DSparkPolicy.hpp
$(TEST_SLOT_FILE) $(TEST_SLOT_FILE_ASAN) $(TEST_SLOT_FILE_TSAN): \
		runtime/model/SlotFile.cpp dev/tests/engine/slot_file_test.cpp
$(TEST_CACHE_DIRECTORY) $(TEST_CACHE_DIRECTORY_ASAN) $(TEST_CACHE_DIRECTORY_TSAN): \
		runtime/engine/cache/CacheDirectory.cpp dev/tests/engine/cache_directory_test.cpp
$(TEST_PERSISTENT_CACHE) $(TEST_PERSISTENT_CACHE_ASAN) $(TEST_PERSISTENT_CACHE_TSAN): \
		$(CACHE_SOURCES) runtime/model/SlotFile.cpp dev/tests/engine/persistent_cache_test.cpp
$(TEST_KV_FIRST_ENGINE_TEST) $(TEST_BACKEND_ASAN) $(TEST_BACKEND_TSAN): \
		$(BACKEND_CONTROL_SOURCES) \
		dev/benchmarks/PrefillWork.hpp \
		dev/tests/engine/kv_first_engine_test.cpp
$(TEST_FD_TRANSPORT_TEST) $(TEST_FD_TRANSPORT_ASAN) $(TEST_FD_TRANSPORT_TSAN): \
		$(NATIVE_RUNTIME_SOURCES) \
		runtime/wire/FdTransport.cpp \
		dev/tests/engine/ProtocolPeer.cpp \
		dev/tests/engine/native_fd_transport_test.cpp
$(TEST_OPERATOR_TUNING) $(TEST_OPERATOR_TUNING_ASAN) $(TEST_OPERATOR_TUNING_TSAN): \
		dev/tuning/Tuning.cpp \
		dev/tests/engine/operator_tuning_test.cpp
$(TEST_OPERATOR_MEASUREMENT) $(TEST_OPERATOR_MEASUREMENT_ASAN) $(TEST_OPERATOR_MEASUREMENT_TSAN): \
		dev/tuning/Tuning.cpp dev/tuning/Measurement.cpp \
		dev/tests/engine/operator_measurement_test.cpp
$(TEST_ANE_FFN_CALIBRATION) $(TEST_ANE_FFN_CALIBRATION_ASAN) $(TEST_ANE_FFN_CALIBRATION_TSAN): \
		runtime/ops/AneFfnCalibration.cpp dev/tests/engine/ane_ffn_calibration_test.cpp

$(TEST_SLOT_FILE) $(TEST_CACHE_DIRECTORY) $(TEST_PERSISTENT_CACHE) $(TEST_KV_FIRST_ENGINE_TEST) \
		$(TEST_FD_TRANSPORT_TEST) $(TEST_OPERATOR_TUNING) $(TEST_OPERATOR_MEASUREMENT) \
		$(TEST_ANE_FFN_CALIBRATION) $(TEST_VERIFY_BUDGET) $(TEST_ANE_DSPARK_CONTRACT) \
		$(TEST_ANE_DSPARK_POLICY): | $(ENGINE_TEST_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_TEST_CXXFLAGS) $(TEST_INPUTS) -o $@

$(filter %-asan-ubsan,$(SANITIZER_CONFIG_TARGETS)): SANITIZERS := address,undefined
$(filter %-tsan,$(SANITIZER_CONFIG_TARGETS)): SANITIZERS := thread
$(SANITIZER_CONFIG_TARGETS): | $(ENGINE_SANITIZER_BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_SANITIZER_CXXFLAGS) -fsanitize=$(SANITIZERS) \
		$(TEST_INPUTS) -o $@

.PHONY: test-sanitizers
ASAN_TEST_ENV := ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
	UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1
TSAN_TEST_ENV := TSAN_OPTIONS=halt_on_error=1
test-sanitizers: $(SANITIZER_CONFIG_TARGETS)
	$(ASAN_TEST_ENV) $(TEST_SLOT_FILE_ASAN)
	$(TSAN_TEST_ENV) $(TEST_SLOT_FILE_TSAN)
	$(ASAN_TEST_ENV) $(TEST_CACHE_DIRECTORY_ASAN)
	$(TSAN_TEST_ENV) $(TEST_CACHE_DIRECTORY_TSAN)
	$(ASAN_TEST_ENV) $(TEST_PERSISTENT_CACHE_ASAN)
	$(TSAN_TEST_ENV) $(TEST_PERSISTENT_CACHE_TSAN)
	$(ASAN_TEST_ENV) $(TEST_BACKEND_ASAN)
	$(TSAN_TEST_ENV) $(TEST_BACKEND_TSAN)
	$(ASAN_TEST_ENV) $(TEST_FD_TRANSPORT_ASAN)
	$(TSAN_TEST_ENV) $(TEST_FD_TRANSPORT_TSAN)
	$(ASAN_TEST_ENV) $(TEST_OPERATOR_TUNING_ASAN)
	$(TSAN_TEST_ENV) $(TEST_OPERATOR_TUNING_TSAN)
	$(ASAN_TEST_ENV) $(TEST_OPERATOR_MEASUREMENT_ASAN)
	$(TSAN_TEST_ENV) $(TEST_OPERATOR_MEASUREMENT_TSAN)
	$(ASAN_TEST_ENV) $(TEST_ANE_FFN_CALIBRATION_ASAN)
	$(TSAN_TEST_ENV) $(TEST_ANE_FFN_CALIBRATION_TSAN)

.PHONY: test-gguf-oqi4b
test-gguf-oqi4b: $(TEST_GGUF_OQI4B) $(TEST_PRODUCTION_LIB)
	$(METAL_TEST_ENV) $(TEST_GGUF_OQI4B) $(TEST_PRODUCTION_LIB)
