export HF_HUB_DISABLE_TELEMETRY := 1
XCRUN := xcrun
CXX := $(XCRUN) -sdk macosx clang++
METAL := $(XCRUN) -sdk macosx metal
METALLIB := $(XCRUN) -sdk macosx metallib
AR := $(XCRUN) -sdk macosx ar
SYSTEM_NAME := $(shell uname -s)
SYSTEM_ARCH := $(shell uname -m)
VENV := .venv
PYTHON = $(VENV)/bin/python
# Holds the hash of the requirements the environment was last installed from.
VENV_STAMP = $(VENV)/.requirements-installed
INSTALL_LOCK = $(VENV).install.lock
REQUIREMENTS := install/requirements.txt
PYTHON_CANDIDATES ?= python3.13 python3 python3.12 python3.14
BUILD_ID_PYTHON ?= python3
RICHENGINE_MAKEFILE := $(abspath $(firstword $(MAKEFILE_LIST)))
MODEL ?=
# MODEL with the installer's source options selects one installation
# (DEVELOPMENT.md, Upstream model loading); every model target passes them.
# LANGUAGE_ONLY=1 selects the text-only installation; 0 or empty, the one
# with vision.
REVISION ?=
DRAFT_MODEL ?=
LANGUAGE_ONLY ?=
MODEL_ARGS = --model "$(MODEL)" $(if $(REVISION),--revision "$(REVISION)") \
	$(if $(DRAFT_MODEL),--draft-model "$(DRAFT_MODEL)") \
	$(if $(filter 1,$(LANGUAGE_ONLY)),--language-only)
MODELS_DIR ?=
# Extra experimental host/shader defines. Keeping these out of
# PROD_METALFLAGS lets the metal4.0 target-specific override still work.
EXTRA_DEFINES ?=
MODEL_INSTALL = $(PYTHON) install/models.py \
	$(if $(MODELS_DIR),--models "$(MODELS_DIR)") $(MODEL_ARGS)
# The installation's selection link, as the installer names it.
MODEL_ROOT = $(if $(MODEL),$(shell $(MODEL_INSTALL) link))
# Where the release targets record the model's results. No ':' in the name:
# CI's artifact upload refuses paths holding one.
MODEL_RESULTS = build/release/$(subst :,--,$(subst /,--,$(MODEL)))

BUILD := build
TARGET := $(BUILD)/richengine
METAL_BUILD := $(BUILD)/metal
# Production kernels are grouped by execution phase under
# runtime/metal/kernels/{prefill,decode,shared}; every .metal file there is
# compiled into the metallib. Templates both phases instantiate live in
# kernels/common/, the host/shader contract in runtime/metal/abi/.
PRODUCTION_KERNEL_SOURCES := $(sort $(wildcard \
	runtime/metal/kernels/prefill/*.metal \
	runtime/metal/kernels/decode/*.metal \
	runtime/metal/kernels/shared/*.metal))
PRODUCTION_KERNEL_NAMES := \
	$(patsubst runtime/metal/kernels/%.metal,%,$(PRODUCTION_KERNEL_SOURCES))
PRODUCTION_AIRS := $(addprefix $(METAL_BUILD)/, \
	$(addsuffix .air,$(PRODUCTION_KERNEL_NAMES)))
KERNEL_HEADERS := $(sort $(wildcard runtime/metal/abi/*.h \
	runtime/metal/kernels/common/*.h))
# macOS 27 is the tested floor: the engine refuses older systems at
# startup, and every binary and metallib records it. The MPP kernels need
# macOS 26.2 or newer, and MPP chooses its code path by this target.
MACOS_MIN_VERSION := 27.2
MACOS_TARGET_FLAG := -mmacosx-version-min=$(MACOS_MIN_VERSION)
HOST_CPU_BRAND := $(shell sysctl -n machdep.cpu.brand_string 2>/dev/null)
M5_CXXFLAGS := $(if $(findstring Apple M5,$(HOST_CPU_BRAND)),-mcpu=apple-m5 -flto=thin)
PROD_METALFLAGS := -std=metal4.1 -O3 -Wall -Wextra -Werror -Iruntime \
	$(MACOS_TARGET_FLAG) $(EXTRA_DEFINES)
# gguf_prefill_int8.metal's int8 cooperative tensors compile under metal4.0
# only: metal4.1 rejects get_destination_cooperative_tensor for ANY
# cooperative-tensor operands (retested on the macOS 27.2 SDK / Xcode 27.2;
# tensor-operand int8 matmuls still compile). The kernel hand-fills its
# fragments, so it cannot take the tensor-operand route without a rewrite.
# moe_int8.metal shares the tile (kernels/common/gguf_prefill_int8_tile.h).
METAL40_FLAGS := $(subst metal4.1,metal4.0,$(PROD_METALFLAGS))
ENGINE_CXXFLAGS := -std=c++20 -O3 $(M5_CXXFLAGS) -Wall -Wextra -Werror -Iruntime \
	$(MACOS_TARGET_FLAG) $(EXTRA_DEFINES)
ENGINE_OBJCXXFLAGS := $(ENGINE_CXXFLAGS) -fobjc-arc
LIB := $(BUILD)/richengine.metallib
# The block-8 verify geometry ships inside the same binary: its objects are
# compiled with the same defines the verify8 target passes plus
# -Drichengine=richengine_8, so both archives link into one richengine whose
# dispatch.mm picks a variant per model from the draft's geometry (what
# server/model_host.py's binary switch did when these were two binaries).
LIB8 := $(BUILD)/richengine8.metallib
METAL8_BUILD := $(BUILD)/metal8
VERIFY8_DEFINES := -DRICHENGINE_DRAFT_QUERY_ROWS=8u \
	-DRICHENGINE_DRAFT_PROPOSAL_TOKENS=7u -DRICHENGINE_TARGET_VERIFY_ROWS=8u
# The opt-in wide decode ABI. It stays a sibling build: the production
# binary and its default width-four lane geometry are unchanged.
WIDTH8_DEFINES := -DRICHENGINE_MAXIMUM_BATCH_WIDTH=8u
VERIFY8_NAMESPACE := -Drichengine=richengine_8
VERIFY8_AIRS := $(addprefix $(METAL8_BUILD)/, \
	$(addsuffix .air,$(PRODUCTION_KERNEL_NAMES)))
.PHONY: all clean force-build-identity install _install \
	install-environment _install-environment \
	platform-check model-selection preflight serve webui

all: $(TARGET) $(TUNE_TOOL) $(COREAI_SHIM)

# The dev/bisection tree at the block-8 geometry: benchmark and profile
# binaries linked against the 8-row archive. The shipped richengine already
# carries both geometries; this target exists for the dev tools that link a
# single-geometry library directly.
.PHONY: verify8
verify8:
	$(MAKE) --no-print-directory BUILD=build8 build8/engine-tests/backend-benchmark build8/engine-tests/decode-profile \
		EXTRA_DEFINES="$(EXTRA_DEFINES) $(VERIFY8_DEFINES)"

# Focused native tests of the same single-geometry verify8 archive. Unlike
# the shipped binary's namespaced engine8 objects, these tests link the
# verify8 build's primary library, so their assertions exercise its row
# geometry directly. EXTRA_DEFINES can still widen the physical lane ABI.
VERIFY8_TEST_TARGETS ?= \
	build8/engine-tests/model-execution-plans \
	build8/engine-tests/execution-plans \
	build8/engine-tests/composite-state-storage \
	build8/engine-tests/gdn-decode \
	build8/engine-tests/mamba2-decode
verify8-tests:
	$(MAKE) --no-print-directory BUILD=build8 $(VERIFY8_TEST_TARGETS) \
		EXTRA_DEFINES="$(EXTRA_DEFINES) $(VERIFY8_DEFINES)"

# The opt-in width-eight serving binary, with both verify-row metallibs as
# siblings under build-w8. Packaging copies this tree's public artifacts into
# engine/w8; `all` remains the width-four production build.
.PHONY: width8
width8:
	$(MAKE) --no-print-directory BUILD=build-w8 build-w8/richengine \
		EXTRA_DEFINES="$(EXTRA_DEFINES) $(WIDTH8_DEFINES)"

install: model-selection platform-check
	@/usr/bin/lockf -k "$(INSTALL_LOCK)" $(MAKE) --no-print-directory \
		-f "$(RICHENGINE_MAKEFILE)" _install

_install: model-selection _install-environment
	$(MODEL_INSTALL) prepare

model-selection:
	@test -n "$(MODEL)" || { \
		echo "error: set MODEL to a model ID as richengine serve --model takes it (OWNER/REPO[:VARIANT])" >&2; \
		exit 1; \
	}
	@case "$(LANGUAGE_ONLY)" in ""|0|1) ;; *) \
		echo "error: LANGUAGE_ONLY is 1 (text only) or 0" >&2; \
		exit 1;; \
	esac

platform-check:
	@test "$(SYSTEM_NAME)" = Darwin && test "$(SYSTEM_ARCH)" = arm64 || { \
		echo "error: RichEngine requires an Apple Silicon Mac" >&2; \
		exit 1; \
	}
	@command -v "$(XCRUN)" >/dev/null 2>&1 || { \
		echo "error: Xcode with Metal tools is required" >&2; \
		exit 1; \
	}
	@for tool in clang++ metal metallib; do \
		"$(XCRUN)" -sdk macosx -f "$$tool" >/dev/null 2>&1 || { \
			echo "error: Xcode with Metal tools is required (missing $$tool)" >&2; \
			exit 1; \
		}; \
	done

install-environment:
	@/usr/bin/lockf -k "$(INSTALL_LOCK)" $(MAKE) --no-print-directory \
		-f "$(RICHENGINE_MAKEFILE)" _install-environment

# The environment is created from the interpreter under the candidate's
# installation prefix (sys.base_prefix). A symlinked launcher, such as uv's,
# names a directory without the standard library, and a resolved path names a
# versioned Homebrew keg that brew upgrade deletes; Homebrew's prefix is its
# stable opt path.
_install-environment:
	@set -eu; \
	if test -f "$(VENV)/pyvenv.cfg" && test -x "$(PYTHON)" \
		&& "$(PYTHON)" -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15) and sys.prefix != sys.base_prefix))' \
			>/dev/null 2>&1 \
		&& "$(PYTHON)" -m pip --version >/dev/null 2>&1; then \
		:; \
	else \
		bootstrap=; \
		for candidate in $(PYTHON_CANDIDATES); do \
			command -v "$$candidate" >/dev/null 2>&1 || continue; \
			base=$$("$$candidate" -c 'import os, sys; path = os.path.join(sys.base_prefix, "bin", "python%d.%d" % sys.version_info[:2]); print(path if os.path.exists(path) else getattr(sys, "_base_executable", sys.executable))') \
				|| continue; \
			"$$base" -c 'import sys; raise SystemExit(not ((3, 12) <= sys.version_info[:2] < (3, 15)))' \
				>/dev/null 2>&1 || continue; \
			bootstrap=$$base; \
			break; \
		done; \
		test -n "$$bootstrap" || { \
			echo "error: Python 3.12, 3.13, or 3.14 is required" >&2; \
			exit 1; \
		}; \
		if test -L "$(VENV)"; then \
			echo "error: refusing to rebuild symlinked environment $(VENV)" >&2; \
			exit 1; \
		fi; \
		if test -e "$(VENV)"; then \
			test -d "$(VENV)" && test -f "$(VENV)/pyvenv.cfg" || { \
				echo "error: refusing to clear non-venv path $(VENV)" >&2; \
				exit 1; \
			}; \
			echo "Rebuilding unsupported or broken environment in $(VENV)..."; \
			"$$bootstrap" -m venv --clear "$(VENV)"; \
		else \
			"$$bootstrap" -m venv "$(VENV)"; \
		fi; \
	fi; \
	hash=$$(shasum -a 256 "$(REQUIREMENTS)" | awk '{print $$1}'); \
	if test "$$(cat "$(VENV_STAMP)" 2>/dev/null)" = "$$hash"; then \
		exit 0; \
	fi; \
	rm -f "$(VENV_STAMP)"; \
	"$(PYTHON)" -m pip install --only-binary=:all: -r "$(REQUIREMENTS)"; \
	"$(PYTHON)" -m pip check; \
	tmp=$$(mktemp "$(VENV_STAMP).tmp.XXXXXX"); \
	trap 'rm -f "$$tmp"' EXIT INT TERM; \
	echo "$$hash" > "$$tmp"; \
	mv "$$tmp" "$(VENV_STAMP)"; \
	trap - EXIT INT TERM

preflight: model-selection
	@test -x $(PYTHON) || { \
		echo "error: RichEngine is not installed; run 'make install MODEL=$(MODEL)' first" >&2; \
		exit 1; \
	}
	@$(MODEL_INSTALL) verify
	@$(PYTHON) -m pip check >/dev/null
	@TRANSFORMERS_VERBOSITY=error $(PYTHON) -c 'import server.server'

serve: preflight $(TARGET)
	./richengine serve $(MODEL_ARGS)

# The SolidJS app builds into server/webui/, which the server serves at /.
webui:
	cd web && pnpm install --frozen-lockfile && pnpm build

$(BUILD):
	mkdir -p $(BUILD)

$(METAL_BUILD): | $(BUILD)
	mkdir -p $@

$(METAL_BUILD)/%.air: runtime/metal/kernels/%.metal $(KERNEL_HEADERS) \
		| $(METAL_BUILD)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) -c $< -o $@

$(METAL_BUILD)/prefill/gguf_prefill_int8.air \
	$(METAL_BUILD)/shared/moe_int8.air \
	$(METAL8_BUILD)/prefill/gguf_prefill_int8.air \
	$(METAL8_BUILD)/shared/moe_int8.air: PROD_METALFLAGS := $(METAL40_FLAGS)

$(LIB): $(PRODUCTION_AIRS)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

$(METAL8_BUILD)/%.air: runtime/metal/kernels/%.metal $(KERNEL_HEADERS)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(METAL) $(PROD_METALFLAGS) $(VERIFY8_DEFINES) -c $< -o $@

$(LIB8): $(VERIFY8_AIRS)
	$(RUN_CONFIGURED) $(METALLIB) $(BUILD_INPUTS) -o $@

ENGINE_BUILD := $(BUILD)/engine
ENGINE_LIBRARY := $(ENGINE_BUILD)/librichengine.a
# The block-8 variant's objects and archive: identical sources, compiled with
# the geometry defines and the namespace rename.
ENGINE8_BUILD := $(BUILD)/engine8
ENGINE8_LIBRARY := $(ENGINE8_BUILD)/librichengine8.a
ENGINE_LINKFLAGS := -framework Foundation -framework Metal -framework IOKit \
	-framework CoreML -framework IOSurface
# Static-init registrations only link when something references them —
# everything reaches them through the registry, so the linker would
# dead-strip them out of the archive. The family objects register both
# their families and their target archs (whose loaders they pull from the
# archive), so they must link directly into every binary that loads a
# model. The glob means a new family file needs no Makefile edit.
ENGINE_FAMILY_SOURCES := $(wildcard runtime/model/families/*.mm)
ENGINE_FAMILY_OBJECTS := $(patsubst runtime/model/families/%.mm,$(ENGINE_BUILD)/model/families/%.o,$(ENGINE_FAMILY_SOURCES))
ENGINE_DEPFLAGS := -MMD -MP
# Configuration belongs to each successful output, not to a shared timestamp:
# macOS make can treat a new stamp and an old binary in the same second as equal.
BUILD_CONFIG_TOOL := dev/tools/build_config.py
BUILD_RULES_DIGEST := $(shell shasum -a 256 Makefile dev/native.mk \
	$(BUILD_CONFIG_TOOL) | shasum -a 256 | cut -c1-16)
shell-quote = '$(subst ','"'"',$(1))'
CONFIG_DIGEST := $(shell printf '%s\0' $(BUILD_RULES_DIGEST) \
	$(call shell-quote,$(CXX)) $(call shell-quote,$(ENGINE_CXXFLAGS)) \
	$(call shell-quote,$(ENGINE_OBJCXXFLAGS)) $(call shell-quote,$(ENGINE_DEPFLAGS)) \
	$(call shell-quote,$(ENGINE_LINKFLAGS)) $(call shell-quote,$(AR)) \
	$(call shell-quote,$(METAL)) $(call shell-quote,$(PROD_METALFLAGS)) \
	$(call shell-quote,$(METALLIB)) | shasum -a 256 | cut -c1-16)
VERIFY8_CONFIG_DIGEST := $(shell printf '%s\0' $(BUILD_RULES_DIGEST) \
	$(call shell-quote,$(CXX)) \
	$(call shell-quote,$(ENGINE_CXXFLAGS) $(VERIFY8_DEFINES) $(VERIFY8_NAMESPACE)) \
	$(call shell-quote,$(ENGINE_OBJCXXFLAGS) $(VERIFY8_DEFINES) $(VERIFY8_NAMESPACE)) \
	$(call shell-quote,$(ENGINE_DEPFLAGS)) \
	$(call shell-quote,$(ENGINE_LINKFLAGS)) $(call shell-quote,$(AR)) \
	$(call shell-quote,$(METAL)) \
	$(call shell-quote,$(PROD_METALFLAGS) $(VERIFY8_DEFINES)) \
	$(call shell-quote,$(METALLIB)) | shasum -a 256 | cut -c1-16)
RUN_CONFIGURED = $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) record \
	--output $(call shell-quote,$@) --config $(BUILD_CONFIG) --
BUILD_INPUTS = $(filter-out force-build-config,$^)
BUILD_ID_SCRIPT := dev/tools/build_identity.py
BUILD_ID_HEADER := $(ENGINE_BUILD)/BuildIdentity.hpp
BUILD_ID_STAMP := $(ENGINE_BUILD)/build-identity.json
PRODUCTION_ENGINE_INPUTS := $(sort $(shell find runtime -type f \
	\( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.h' \
		-o -name '*.hpp' -o -name '*.m' -o -name '*.mm' \) \
	-print))
BUILD_ID_CONSTANT_ARGS = \
	--constant 'runtime=qwen-hybrid-dflash9' \
	--constant 'engine_cxxflags=$(ENGINE_CXXFLAGS)' \
	--constant 'engine_objcxxflags=$(ENGINE_OBJCXXFLAGS)' \
	--constant 'engine_linkflags=$(ENGINE_LINKFLAGS)' \
	--constant 'production_metalflags=$(PROD_METALFLAGS)'
# The autotune's kernel pass: the dev/tuning measurement harness in its own
# shipped binary, still outside librichengine.a. install/paths.py's
# TUNE_BINARY names the same path; install/autotune.py runs it once per
# sweep and applies its winners through RICHENGINE_LINEAR_PLANS.
TUNE_TOOL := $(BUILD)/richengine-tune
TUNE_SOURCES := \
	dev/tuning/Tuning.cpp \
	dev/tuning/Measurement.cpp \
	dev/tuning/LinearTuning.cpp \
	dev/tuning/TuningWorkloads.cpp
TUNE_OBJECTS := $(patsubst dev/tuning/%.cpp,$(ENGINE_BUILD)/tuning/%.o,$(TUNE_SOURCES))
TUNE_MAIN_OBJECT := $(ENGINE_BUILD)/tuning/tune_kernels.o
ENGINE_MAIN_OBJECT := $(ENGINE_BUILD)/main.o
ENGINE_METAL_RUNTIME_OBJECT := $(ENGINE_BUILD)/metal/MetalBackend.o
# MetalBackend with the test seam metal/BackendInstrumentation.hpp declares.
# Only tests and benchmarks link it, ahead of the engine library, whose own
# MetalBackend object the linker then never pulls.
ENGINE_INSTRUMENTED_METAL_OBJECT := $(ENGINE_BUILD)/metal/MetalBackendInstrumented.o
# The same instrumentation seam for the namespaced block-8 engine archive.
ENGINE8_INSTRUMENTED_METAL_OBJECT := $(ENGINE8_BUILD)/metal/MetalBackendInstrumented.o
# Program with the fault seam ane/ProgramInstrumentation.hpp declares, linked
# the same way.
ENGINE_INSTRUMENTED_ANE_OBJECT := $(ENGINE_BUILD)/ane/ProgramInstrumented.o
ENGINE_CPP_SOURCES := \
	runtime/ops/AneFfn.cpp \
	runtime/ops/AneFfnCalibration.cpp \
	runtime/ops/AneFfnMeasurement.cpp \
	runtime/ops/Canvas.cpp \
	runtime/ops/CoreAiFfn.cpp \
	runtime/ops/DeviceTuning.cpp \
	runtime/ops/DraftAttention.cpp \
	runtime/ops/DraftSelector.cpp \
	runtime/ops/draft_cores/Draft16x2x128.cpp \
	runtime/ops/draft_cores/Draft32x8x128.cpp \
	runtime/ops/draft_cores/Draft32x8x64Interleaved.cpp \
	runtime/ops/draft_cores/Draft8x2x256.cpp \
	runtime/ops/draft_cores/Draft32x2x128.cpp \
	runtime/ops/Embedding.cpp \
	runtime/ops/ExecutionPlans.cpp \
	runtime/ops/GDN.cpp \
	runtime/ops/HyperConnection.cpp \
	runtime/ops/LfmConv.cpp \
	runtime/ops/LfmSpeechGen.cpp \
	runtime/ops/Linear.cpp \
	runtime/ops/LinearGguf.cpp \
	runtime/ops/Mamba2.cpp \
	runtime/ops/Mbsa.cpp \
	runtime/ops/Mhc.cpp \
	runtime/ops/MoE.cpp \
	runtime/ops/NgramEmbedding.cpp \
	runtime/ops/Normalization.cpp \
	runtime/ops/PagedAttention.cpp \
	runtime/ops/BlockIndexer.cpp \
	runtime/ops/RoPE.cpp \
	runtime/ops/RowCopy.cpp \
	runtime/ops/Sampling.cpp \
	runtime/metal/DeviceCapabilities.cpp \
	runtime/engine/memory/MemoryPlan.cpp \
	runtime/assembly/AneFfnStartup.cpp \
	runtime/engine/Scheduler.cpp \
	runtime/engine/cache/Cache.cpp \
	runtime/engine/cache/CacheAdoption.cpp \
	runtime/engine/cache/CacheProbe.cpp \
	runtime/engine/cache/CacheProbe.cpp \
	runtime/engine/memory/WriteBehind.cpp \
	runtime/engine/Engine.cpp \
	runtime/engine/EngineFinish.cpp \
	runtime/engine/EngineReclaim.cpp \
	runtime/engine/memory/MemoryGovernor.cpp \
	runtime/engine/memory/MemoryTelemetry.cpp \
	runtime/engine/memory/MemoryControl.cpp \
	runtime/engine/cache/KvPool.cpp \
	runtime/engine/cache/KvCache.cpp \
	runtime/engine/cache/KvPageTier.cpp \
	runtime/engine/cache/CacheDirectory.cpp \
	runtime/engine/cache/StateCache.cpp \
	runtime/model/DraftContextPlan.cpp \
	runtime/model/ane/DSparkContract.cpp \
	runtime/model/ane/DSparkMemory.cpp \
	runtime/model/ane/DSparkPolicy.cpp \
	runtime/model/ane/DSparkShadows.cpp \
	runtime/wire/Protocol.cpp \
	runtime/wire/NativeRuntime.cpp \
	runtime/wire/FdTransport.cpp \
	runtime/engine/memory/MemoryAudit.cpp \
	runtime/wire/Status.cpp \
	runtime/model/WeightStore.cpp \
	runtime/model/GgufFile.cpp \
	runtime/model/GgufTrellis.cpp \
	runtime/model/GgufImage.cpp \
	runtime/model/GgufExpertStream.cpp \
	runtime/model/GgufTarget.cpp \
	runtime/model/AffineTarget.cpp \
	runtime/model/AffinePreparation.cpp \
	runtime/model/AffineToBlock.cpp \
	runtime/model/OqTarget.cpp \
	runtime/model/OqWrite.cpp \
	runtime/model/DraftCheckpoint.cpp \
	runtime/model/WeightSource.cpp \
	runtime/model/WeightImages.cpp \
	runtime/model/GgufPreparation.cpp \
	runtime/model/Dense.cpp \
	runtime/model/Gemma4Moe.cpp \
	runtime/model/Granite.cpp \
	runtime/model/DiffusionGemma.cpp \
	runtime/model/DiffusionSampler.cpp \
	runtime/model/Lfm2.cpp \
	runtime/model/Lfm2Moe.cpp \
	runtime/model/MiniCpm5Moe.cpp \
	runtime/model/Lfm2Moe24B.cpp \
	runtime/model/Lfm3.cpp \
	runtime/model/MaxwellMoe.cpp \
	runtime/model/MaxwellMtpDraft.cpp \
	runtime/model/NemotronMtpDraft.cpp \
	runtime/model/Qwen4MtpDraft.cpp \
	runtime/model/MiniCpmV47.cpp \
	runtime/model/Nemotron.cpp \
	runtime/model/Qwen3_6Moe.cpp \
	runtime/model/Qwen3_8.cpp \
	runtime/model/Qwen4Exp.cpp \
	runtime/model/Qwen4MtpRunner.cpp \
	runtime/model/Ornith9B.cpp \
	runtime/model/LfmVision.cpp \
	runtime/model/LfmVisionLoader.cpp \
	runtime/model/NemotronVision.cpp \
	runtime/model/NemotronVisionLoader.cpp \
	runtime/model/LfmAudio.cpp \
	runtime/model/LfmAudioLoader.cpp \
	runtime/model/LfmGen.cpp \
	runtime/model/LfmGenLoader.cpp \
	runtime/model/QwenVision.cpp \
	runtime/model/VisionPreparation.cpp \
	runtime/model/VisionLoader.cpp \
	runtime/model/TargetModel.cpp \
	runtime/model/TargetModelGemma.cpp \
	runtime/model/TargetModelHybrid.cpp \
	runtime/model/TargetModelLfm3.cpp \
	runtime/model/TargetLoader.cpp \
	runtime/model/LookupProposals.cpp \
	runtime/model/DFlashDraft.cpp \
	runtime/model/DraftFactory.cpp \
	runtime/model/DFlashTwoDraft.cpp \
	runtime/model/LiLiCorrGgufDraft.cpp \
	runtime/model/DFlashTwo8width.cpp \
	runtime/model/DFlashTwo16width.cpp \
	runtime/model/DSparkDraft.cpp \
	runtime/model/DFlashV1Draft.cpp \
	runtime/model/DSplineDraft.cpp \
	runtime/model/ModelFactory.cpp \
	runtime/model/ModelRegistry.cpp \
	runtime/model/SlotFile.cpp \
	runtime/model/SparseRowStore.cpp \
	runtime/model/SsdReaders.cpp \
	runtime/model/PackedExpertStore.cpp \
	runtime/model/ExpertStagingPool.cpp \
	runtime/model/ExpertLookaheadControl.cpp \
	runtime/model/ExpertArena.cpp \
	runtime/model/ExpertSlotRecycler.cpp \
	runtime/model/VerifyBudget.cpp \
	runtime/model/CompositeStateStorage.cpp \
	runtime/model/StateCodec.cpp
ENGINE_MM_SOURCES := \
	runtime/model/AnePredictor.mm \
	runtime/model/ane/DSparkBackbone.mm \
	runtime/model/ane/DSparkCoreAi.mm \
	runtime/ane/Handoff.mm \
	runtime/ane/Program.mm \
	runtime/model/SafetensorsCheckpoint.mm \
	runtime/model/ModelDescriptor.mm \
	runtime/model/families/Qwen.mm \
	runtime/model/families/Qwen4.mm \
	runtime/model/families/Ornith.mm \
	runtime/model/families/MiniCpm.mm \
	runtime/model/families/MiniCpm5Moe.mm \
	runtime/model/families/MiniCpmV.mm \
	runtime/model/families/Lfm2.mm \
	runtime/model/families/Lfm2Moe24B.mm \
	runtime/model/families/Lfm3.mm \
	runtime/model/families/Maxwell.mm \
	runtime/model/families/Granite.mm \
	runtime/model/families/Nemotron.mm \
	runtime/model/families/Gemma.mm \
	runtime/model/Runtime.mm \
	runtime/model/RuntimeDiffusion.mm \
	runtime/model/RuntimeAne.mm \
	runtime/model/RuntimeEncode.mm \
	runtime/model/RuntimeEncodeDraft.mm \
	runtime/model/RuntimeEncodeVerify.mm \
	runtime/model/RuntimeNgram.mm \
	runtime/model/PrefillArena.mm \
	runtime/model/DecodeArena.mm \
	runtime/metal/MetalArena.mm \
	runtime/metal/MetalEncode.mm \
	runtime/ops/LfmVision.mm \
	runtime/ops/NemotronVision.mm \
	runtime/ops/LfmAudioEnc.mm \
	runtime/ops/Vision.mm \
	runtime/ops/PageStorage.mm \
	runtime/engine/RuntimeResources.mm \
	runtime/engine/Bootstrap.mm
ENGINE_OBJECTS := \
	$(patsubst runtime/%.cpp,$(ENGINE_BUILD)/%.o,$(ENGINE_CPP_SOURCES)) \
	$(patsubst runtime/%.mm,$(ENGINE_BUILD)/%.o,$(ENGINE_MM_SOURCES)) \
	$(ENGINE_METAL_RUNTIME_OBJECT)
ENGINE8_OBJECTS := \
	$(patsubst runtime/%.cpp,$(ENGINE8_BUILD)/%.o,$(ENGINE_CPP_SOURCES)) \
	$(patsubst runtime/%.mm,$(ENGINE8_BUILD)/%.o,$(ENGINE_MM_SOURCES)) \
	$(ENGINE8_BUILD)/metal/MetalBackend.o
ENGINE8_FAMILY_OBJECTS := $(patsubst runtime/model/families/%.mm,$(ENGINE8_BUILD)/model/families/%.o,$(ENGINE_FAMILY_SOURCES))
ENGINE8_MAIN_OBJECT := $(ENGINE8_BUILD)/main.o
# dispatch.mm's main() picks the variant; it owns the one embedded build id
# both serveMain bodies read through richengineBuildId().
DISPATCH_OBJECT := $(ENGINE_BUILD)/dispatch.o
# The CoreAI split's Swift bridge (runtime/ops/CoreAiShim.swift): the
# framework exposes no C symbols, so ops::CoreAiFfn dlopens this dylib,
# which sits beside the binary and only loads where CoreAI exists.
COREAI_SHIM := $(BUILD)/librichengine_coreai.dylib
VERIFY8_CONFIG_TARGETS := $(ENGINE8_OBJECTS) $(ENGINE8_MAIN_OBJECT) \
	$(ENGINE8_INSTRUMENTED_METAL_OBJECT) $(ENGINE8_LIBRARY) $(VERIFY8_AIRS) $(LIB8)
PRODUCTION_CONFIG_TARGETS := $(ENGINE_OBJECTS) $(ENGINE_MAIN_OBJECT) \
	$(ENGINE_INSTRUMENTED_METAL_OBJECT) $(ENGINE_INSTRUMENTED_ANE_OBJECT) \
	$(TUNE_OBJECTS) $(TUNE_MAIN_OBJECT) \
	$(ENGINE_LIBRARY) $(PRODUCTION_AIRS) $(LIB) $(TARGET) $(TUNE_TOOL) \
	$(DISPATCH_OBJECT) $(COREAI_SHIM)
ENGINE_DEPFILES := $(ENGINE_OBJECTS:.o=.d) $(ENGINE8_OBJECTS:.o=.d) \
	$(ENGINE_MAIN_OBJECT:.o=.d) $(ENGINE8_MAIN_OBJECT:.o=.d) \
	$(DISPATCH_OBJECT:.o=.d) \
	$(ENGINE_INSTRUMENTED_METAL_OBJECT:.o=.d) $(ENGINE_INSTRUMENTED_ANE_OBJECT:.o=.d) \
	$(TUNE_OBJECTS:.o=.d) $(TUNE_MAIN_OBJECT:.o=.d)

-include $(ENGINE_DEPFILES)

force-build-identity:

$(ENGINE_BUILD): | $(BUILD)
	mkdir -p $@

$(BUILD_ID_STAMP): force-build-identity | $(ENGINE_BUILD)
	@$(BUILD_ID_PYTHON) $(BUILD_ID_SCRIPT) write --root . \
		--header $(BUILD_ID_HEADER) --stamp $(BUILD_ID_STAMP) \
		$(BUILD_ID_CONSTANT_ARGS) >/dev/null

$(BUILD_ID_HEADER): $(BUILD_ID_STAMP)
	@:

$(ENGINE_BUILD)/%.o: runtime/%.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_BUILD)/%.o: runtime/%.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_METAL_RUNTIME_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_INSTRUMENTED_METAL_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DRICHENGINE_BACKEND_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE8_INSTRUMENTED_METAL_OBJECT): runtime/metal/MetalBackend.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(VERIFY8_DEFINES) \
		$(VERIFY8_NAMESPACE) $(ENGINE_DEPFLAGS) \
		-DRICHENGINE_BACKEND_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_INSTRUMENTED_ANE_OBJECT): runtime/ane/Program.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-DRICHENGINE_ANE_INSTRUMENTATION=1 -c $< -o $@

$(ENGINE_MAIN_OBJECT): runtime/main.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) -c $< -o $@

$(DISPATCH_OBJECT): runtime/dispatch.mm $(BUILD_ID_HEADER)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(ENGINE_DEPFLAGS) \
		-include $(BUILD_ID_HEADER) -c $< -o $@

$(ENGINE8_BUILD)/%.o: runtime/%.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) $(VERIFY8_DEFINES) \
		$(VERIFY8_NAMESPACE) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE8_BUILD)/%.o: runtime/%.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(VERIFY8_DEFINES) \
		$(VERIFY8_NAMESPACE) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE8_MAIN_OBJECT): runtime/main.mm
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(VERIFY8_DEFINES) \
		$(VERIFY8_NAMESPACE) $(ENGINE_DEPFLAGS) -c $< -o $@

$(ENGINE_LIBRARY): $(ENGINE_OBJECTS)
	@mkdir -p $(dir $@)
	$(RM) $@
	$(RUN_CONFIGURED) $(AR) rcs $@ $(BUILD_INPUTS)

$(ENGINE8_LIBRARY): $(ENGINE8_OBJECTS)
	@mkdir -p $(dir $@)
	$(RM) $@
	$(RUN_CONFIGURED) $(AR) rcs $@ $(BUILD_INPUTS)

$(ENGINE_BUILD)/tuning/%.o: dev/tuning/%.cpp
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_CXXFLAGS) -Idev $(ENGINE_DEPFLAGS) -c $< -o $@

$(TUNE_MAIN_OBJECT): dev/tuning/tune_kernels.mm $(BUILD_ID_HEADER)
	@mkdir -p $(dir $@)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) -Idev $(ENGINE_DEPFLAGS) \
		-include $(BUILD_ID_HEADER) -c $< -o $@

$(TUNE_TOOL): $(TUNE_MAIN_OBJECT) $(TUNE_OBJECTS) $(ENGINE_LIBRARY) $(LIB) \
		| $(BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(TUNE_MAIN_OBJECT) $(TUNE_OBJECTS) \
		$(ENGINE_LIBRARY) $(ENGINE_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(TARGET): $(DISPATCH_OBJECT) $(ENGINE_MAIN_OBJECT) $(ENGINE8_MAIN_OBJECT) \
		$(ENGINE_LIBRARY) $(ENGINE8_LIBRARY) $(LIB) $(LIB8) | $(BUILD)
	$(RUN_CONFIGURED) $(CXX) $(ENGINE_OBJCXXFLAGS) $(DISPATCH_OBJECT) \
		$(ENGINE_MAIN_OBJECT) $(ENGINE8_MAIN_OBJECT) \
		$(ENGINE_LIBRARY) $(ENGINE8_LIBRARY) \
		$(ENGINE_FAMILY_OBJECTS) $(ENGINE8_FAMILY_OBJECTS) $(ENGINE_LINKFLAGS) -o $@

$(COREAI_SHIM): runtime/ops/CoreAiShim.swift runtime/ops/CoreAiDSparkShim.swift | $(BUILD)
	swiftc -O -emit-library runtime/ops/CoreAiShim.swift \
		runtime/ops/CoreAiDSparkShim.swift -o $@ -module-name RichengineCoreAi \
		-framework CoreAI -framework Metal

clean:
	rm -rf $(BUILD)

-include dev/Makefile

# The dev include extends these output sets. Check each set in one read-only
# process; a mismatched output has a real force dependency even within one
# timestamp tick. Only its successful recipe updates its .config record.
.PHONY: force-build-config
force-build-config:

# Removing a wildcard input removes its timestamp dependency too. Record the
# input names with the affected Metal outputs: header changes recompile AIRs,
# while source-set changes only relink the production metallib.
KERNEL_HEADER_NAMES_DIGEST := $(shell printf '%s\0' $(sort $(KERNEL_HEADERS)) \
	| shasum -a 256 | cut -c1-16)
KERNEL_SOURCE_NAMES_DIGEST := $(shell printf '%s\0' $(sort $(PRODUCTION_KERNEL_SOURCES)) \
	| shasum -a 256 | cut -c1-16)
PRODUCTION_AIR_CONFIG := $(CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)
PRODUCTION_LIB_CONFIG := $(PRODUCTION_AIR_CONFIG)-$(KERNEL_SOURCE_NAMES_DIGEST)
VERIFY8_AIR_CONFIG := $(VERIFY8_CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)
VERIFY8_LIB_CONFIG := $(VERIFY8_AIR_CONFIG)-$(KERNEL_SOURCE_NAMES_DIGEST)
TEST_KERNEL_CONFIG := $(TEST_CONFIG_DIGEST)-$(KERNEL_HEADER_NAMES_DIGEST)
TEST_KERNEL_CONFIG_TARGETS := $(TEST_Q8_KERNEL_AIRS) $(TEST_FP8_KERNEL_AIRS) $(TEST_RESIDENCY_AIR) \
	$(TEST_Q8_ATTENTION_LIB) $(TEST_FP8_ATTENTION_LIB) $(TEST_GGUF_DEQUANT_AIR) $(TEST_GGUF_DEQUANT_LIB)
PRODUCTION_CONFIG_TARGETS := $(filter-out $(PRODUCTION_AIRS) $(LIB),$(PRODUCTION_CONFIG_TARGETS))
VERIFY8_CONFIG_TARGETS := $(filter-out $(VERIFY8_AIRS) $(LIB8),$(VERIFY8_CONFIG_TARGETS))
TEST_CONFIG_TARGETS := $(filter-out $(TEST_KERNEL_CONFIG_TARGETS),$(TEST_CONFIG_TARGETS))

$(PRODUCTION_CONFIG_TARGETS): BUILD_CONFIG := $(CONFIG_DIGEST)
$(VERIFY8_CONFIG_TARGETS): BUILD_CONFIG := $(VERIFY8_CONFIG_DIGEST)
$(TEST_CONFIG_TARGETS): BUILD_CONFIG := $(TEST_CONFIG_DIGEST)
$(SANITIZER_CONFIG_TARGETS): BUILD_CONFIG := $(SANITIZER_CONFIG_DIGEST)
$(PRODUCTION_AIRS): BUILD_CONFIG := $(PRODUCTION_AIR_CONFIG)
$(VERIFY8_AIRS): BUILD_CONFIG := $(VERIFY8_AIR_CONFIG)
$(LIB): BUILD_CONFIG := $(PRODUCTION_LIB_CONFIG)
$(LIB8): BUILD_CONFIG := $(VERIFY8_LIB_CONFIG)
$(TEST_KERNEL_CONFIG_TARGETS): BUILD_CONFIG := $(TEST_KERNEL_CONFIG)
STALE_CONFIG_TARGETS := $(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(CONFIG_DIGEST) $(PRODUCTION_CONFIG_TARGETS)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(VERIFY8_CONFIG_DIGEST) $(VERIFY8_CONFIG_TARGETS)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(TEST_CONFIG_DIGEST) $(TEST_CONFIG_TARGETS)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(SANITIZER_CONFIG_DIGEST) $(SANITIZER_CONFIG_TARGETS)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(PRODUCTION_AIR_CONFIG) $(PRODUCTION_AIRS)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(VERIFY8_AIR_CONFIG) $(VERIFY8_AIRS)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(PRODUCTION_LIB_CONFIG) $(LIB)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(VERIFY8_LIB_CONFIG) $(LIB8)) \
	$(shell $(BUILD_ID_PYTHON) $(BUILD_CONFIG_TOOL) stale \
	--config $(TEST_KERNEL_CONFIG) $(TEST_KERNEL_CONFIG_TARGETS))
ifneq ($(strip $(STALE_CONFIG_TARGETS)),)
$(STALE_CONFIG_TARGETS): force-build-config
endif
