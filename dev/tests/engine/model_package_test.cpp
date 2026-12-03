#include "TestBuffers.hpp"
#include "model/GgufFile.hpp"
#include "model/GgufImageLayout.hpp"
#include "model/ModelFactory.hpp"
#include "model/ModelRegistry.hpp"
#include "model/AffineTarget.hpp"
#include "model/Qwen3_8.hpp"
#include "model/WeightImages.hpp"
#include "model/WeightLayout.hpp"
#include "ops/Embedding.hpp"
#include "ops/KernelNames.hpp"
#include "metal/abi/ExecutionGeometry.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

using richengine::model::DFlashDraftLayout;
using richengine::model::ModelDescriptor;
using richengine::model::WeightFile;
using richengine::model::WeightFileRecord;
using richengine::model::WeightStoreError;
using richengine::model::AttentionMixerWeights;
using richengine::model::GdnMixerWeights;
using richengine::model::TargetLayout;
using richengine::model::Qwen3_8Weights;
using richengine::ops::VisionLayout;
using richengine::model::kWeightFileAlignment;
using richengine::model::loadModelPackage;
using richengine::model::makeModelDescriptor;
using richengine::model::weightManifestFingerprint;
using richengine::metal::BufferStorage;
using richengine::metal::MetalBackend;
using richengine::metal::MetalBuffer;
using richengine::test::sharedBuffer;

constexpr std::string_view kDraftLayerMagic = "MDFD0004";
constexpr std::string_view kGgufImageMagic = "MDGG0001";
constexpr std::string_view kTargetEmbeddingMagic = "MDFE0001";
constexpr std::string_view kTargetHeadMagic = "MDFL0002";
constexpr std::string_view kTargetLayerMagic = "MDFL0006";
constexpr std::string_view kVisionMagic = "MDFV0001";

[[noreturn]] void fail(const std::string &message) {
    std::cerr << "FAIL: " << message << '\n';
    std::exit(1);
}

void require(bool condition, const std::string &message) {
    if (!condition) fail(message);
}


void testMiniCpm5MoeRegistration() {
    using namespace richengine::model;
    const auto *arch = findTargetArch("minicpm5_moe");
    require(arch && arch->loadTarget && arch->affineHooks &&
                arch->affineHooks->planImages &&
                arch->affineHooks->validateConfiguration,
            "MiniCPM5-MoE target arch is not registered with oQ hooks");
    const auto *family = findModelFamily("MiniCPM5-15B-A2.5B");
    require(family && family->modelType == "minicpm5_moe" &&
                family->makeDescriptor && family->draftLayout,
            "MiniCPM5-15B family is not registered");
    const ModelDescriptor descriptor = family->makeDescriptor(std::string(family->name));
    const TargetLayout &target = descriptor.target;
    require(target.layers == 28 && target.hiddenSize == 2048 &&
                target.vocabularySize == 130560 &&
                target.packedFullWidth == 8704 &&
                target.attentionWidth == 4096 &&
                target.attentionQueryHeads == 32 &&
                target.attentionKvHeads == 2 &&
                target.attentionHeadDimension == 128 &&
                target.attentionQueryStride == 2 &&
                !target.attentionQkNorm && target.rotaryPairs == 64 &&
                target.attentionCore == richengine::kv::Core::Kv2Group16D128,
            "MiniCPM5-MoE attention geometry mismatch");
    require(target.denseLayers == 1 && !target.isMoeLayer(0) &&
                target.isMoeLayer(1) && target.isMoeLayer(27) &&
                target.intermediateSize == 8192 && target.experts == 160 &&
                target.expertsPerToken == 16 &&
                target.expertIntermediateSize == 512 &&
                target.sharedIntermediateSize == 512 &&
                target.moeSharedExpert && target.moeSharedExpertUnitWeight &&
                !target.moeUngatedExperts && target.moeRoutedScale == 3.66F,
            "MiniCPM5-MoE mixed FFN geometry mismatch");
    const DFlashDraftLayout &draft = descriptor.draft;
    require(draft.kind == DraftKind::DSpark && draft.layers == 5 &&
                draft.hiddenSize == 2048 && draft.qkvSize == 4608 &&
                draft.attentionSize == 4096 &&
                draft.intermediateSize == 8192 && draft.kvHeads == 2 &&
                draft.attentionHeadDimension == 128 &&
                draft.markovRank == 256 && draft.blockSize == 7 &&
                draft.headCore == richengine::ops::DraftHeadCore::Q32K2D128 &&
                draft.contextCore == richengine::ops::DraftContextCore::Plain2048,
            "MiniCPM5-MoE DSpark draft layout mismatch");
    require(descriptor.valid(), "MiniCPM5-MoE descriptor is invalid");
}

void testStartupCapabilities() {
    using richengine::model::ExecutionLimits;
#if RICHENGINE_MAXIMUM_BATCH_WIDTH == 8u
    constexpr uint32_t expectedBatchWidth = 8;
#else
    constexpr uint32_t expectedBatchWidth = 4;
#endif
    require(ExecutionLimits::maximumBatchWidth == expectedBatchWidth &&
                ExecutionLimits::prefillTokenBudget == 2048 &&
                ExecutionLimits::draftQueryRows == 16 &&
                ExecutionLimits::draftProposalTokens == 15 &&
                ExecutionLimits::targetVerifyRows == 16 &&
                ExecutionLimits::draftContextTokens == 2048 &&
                ExecutionLimits::draftRingCapacity == 4096,
            "DFlash execution contract changed");
}

template <typename Function>
void requirePackedError(Function &&function, const std::string &message) {
    try {
        function();
    } catch (const WeightStoreError &) {
        return;
    }
    fail(message);
}

uint64_t alignPacked(uint64_t value) {
    return (value + kWeightFileAlignment - 1) &
        ~(kWeightFileAlignment - 1);
}

uint64_t checkedProduct(uint64_t left, uint64_t right) {
    if (left && right > std::numeric_limits<uint64_t>::max() / left) {
        fail("synthetic layout size overflow");
    }
    return left * right;
}

uint64_t q4Bytes(uint32_t outputSize, uint32_t inputSize) {
    return checkedProduct(outputSize, inputSize) * 9 / 16;
}

uint64_t declaredBytes(std::span<const WeightFileRecord> records) {
    uint64_t result = 0;
    for (const WeightFileRecord &record : records)
        result += record.declaredBytes;
    return result;
}

class TempDirectory final {
public:
    TempDirectory() {
        std::string pattern =
            (std::filesystem::temp_directory_path() /
             "richengine-model-package.XXXXXX").string();
        char *created = mkdtemp(pattern.data());
        if (!created) fail("unable to create temporary directory");
        path_ = created;
    }

    ~TempDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    [[nodiscard]] const std::filesystem::path &path() const noexcept {
        return path_;
    }

private:
    std::filesystem::path path_;
};

void storeLittleEndian32(uint8_t *destination, uint32_t value) {
    destination[0] = static_cast<uint8_t>(value);
    destination[1] = static_cast<uint8_t>(value >> 8);
    destination[2] = static_cast<uint8_t>(value >> 16);
    destination[3] = static_cast<uint8_t>(value >> 24);
}

uint64_t writeWeightFile(const std::filesystem::path &path,
                         std::string_view magic, uint32_t layer,
                         uint32_t type,
                         std::span<const uint64_t> sections) {
    require(magic.size() == 8, "synthetic magic has the wrong size");
    std::filesystem::create_directories(path.parent_path());
    int descriptor = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC,
                          0600);
    if (descriptor < 0) fail("unable to create synthetic packed file");

    std::array<uint8_t, 16> header{};
    std::memcpy(header.data(), magic.data(), magic.size());
    storeLittleEndian32(header.data() + 8, layer);
    storeLittleEndian32(header.data() + 12, type);
    ssize_t written = pwrite(descriptor, header.data(), header.size(), 0);
    if (written != static_cast<ssize_t>(header.size())) {
        close(descriptor);
        fail("unable to write synthetic packed header");
    }

    uint64_t offset = header.size();
    for (uint64_t bytes : sections) {
        require(bytes > 0, "synthetic section is empty");
        offset = alignPacked(offset) + bytes;
    }
    uint64_t fileBytes = alignPacked(offset);
    if (fileBytes > static_cast<uint64_t>(
                        std::numeric_limits<off_t>::max()) ||
        ftruncate(descriptor, static_cast<off_t>(fileBytes)) != 0) {
        close(descriptor);
        fail("unable to size synthetic packed file");
    }
    close(descriptor);
    return fileBytes;
}

// The aligned section starts writeWeightFile gives a packed section list.
std::vector<uint64_t> packedSectionOffsets(std::span<const uint64_t> sections) {
    constexpr uint64_t headerBytes = 16;
    uint64_t offset = headerBytes;
    std::vector<uint64_t> result;
    result.reserve(sections.size());
    for (uint64_t bytes : sections) {
        offset = alignPacked(offset);
        result.push_back(offset);
        offset += bytes;
    }
    return result;
}

void writeGgufDescriptor(const std::filesystem::path &path, uint64_t offset,
                         uint32_t type, uint32_t rows, uint32_t columns,
                         std::array<uint32_t, 4> planeLayout,
                         std::array<uint64_t, 3> planes) {
    std::array<uint8_t, 64> descriptor{};
    const std::array<uint32_t, 7> words{type, rows, columns, planeLayout[0], planeLayout[1],
                                        planeLayout[2], planeLayout[3]};
    std::memcpy(descriptor.data(), words.data(), sizeof(words));
    std::memcpy(descriptor.data() + 32, planes.data(), sizeof(planes));
    int file = open(path.c_str(), O_WRONLY | O_CLOEXEC);
    require(file >= 0 && pwrite(file, descriptor.data(), descriptor.size(),
                                static_cast<off_t>(offset)) == static_cast<ssize_t>(descriptor.size()),
            "unable to write a synthetic GGUF descriptor");
    close(file);
}

std::vector<uint64_t> targetLayerSections(
    const TargetLayout &layout, bool full) {
    constexpr uint64_t bf16 = 2;
    std::vector<uint64_t> result{
        uint64_t(layout.hiddenSize) * bf16,
        q4Bytes(full ? layout.packedFullWidth : layout.packedGdnWidth,
                layout.hiddenSize),
    };
    if (full) {
        result.insert(result.end(), {
            uint64_t(layout.attentionHeadDimension) * bf16,
            uint64_t(layout.attentionHeadDimension) * bf16,
            q4Bytes(layout.hiddenSize, layout.attentionWidth),
        });
    } else {
        result.insert(result.end(), {
            uint64_t(layout.convolutionDimension) * 4 * bf16,
            uint64_t(layout.gdnValueHeads) * 4,
            uint64_t(layout.gdnValueHeads) * bf16,
            uint64_t(layout.gdnHeadDimension) * bf16,
            q4Bytes(layout.hiddenSize, layout.attentionWidth),
        });
    }
    result.insert(result.end(), {
        uint64_t(layout.hiddenSize) * bf16,
        q4Bytes(layout.intermediateSize, layout.hiddenSize),
        q4Bytes(layout.intermediateSize, layout.hiddenSize),
        q4Bytes(layout.hiddenSize, layout.intermediateSize),
    });
    return result;
}

std::vector<uint64_t> draftLayerSections(const DFlashDraftLayout &layout) {
    constexpr uint64_t bf16 = 2;
    const uint64_t dynamicBytes =
        checkedProduct(layout.dynamicSize, layout.hiddenSize) * sizeof(float);
    return {
        uint64_t(layout.hiddenSize) * bf16,
        uint64_t(4) * layout.hiddenSize * bf16,
        64,          // attention-dynamic GGUF descriptor
        dynamicBytes, // attention-dynamic F32 rows
        q4Bytes(layout.qkvSize, layout.hiddenSize),
        uint64_t(layout.attentionHeadDimension) * bf16,
        uint64_t(layout.attentionHeadDimension) * bf16,
        q4Bytes(layout.hiddenSize, layout.attentionSize),
        uint64_t(layout.hiddenSize) * bf16,
        uint64_t(4) * layout.hiddenSize * bf16,
        64,          // mlp-dynamic GGUF descriptor
        dynamicBytes, // mlp-dynamic F32 rows
        q4Bytes(layout.intermediateSize, layout.hiddenSize),
        q4Bytes(layout.intermediateSize, layout.hiddenSize),
        q4Bytes(layout.hiddenSize, layout.intermediateSize),
    };
}

std::vector<uint64_t> visionSections(const VisionLayout &layout) {
    constexpr uint64_t bf16 = 2;
    auto affine = [&](uint64_t outputSize, uint64_t inputSize,
                      std::vector<uint64_t> &sections) {
        sections.push_back(outputSize * inputSize * bf16);
        sections.push_back(outputSize * bf16);
    };
    auto norm = [&](std::vector<uint64_t> &sections) {
        sections.push_back(uint64_t(layout.hiddenSize) * bf16);
        sections.push_back(uint64_t(layout.hiddenSize) * bf16);
    };
    std::vector<uint64_t> result;
    affine(layout.hiddenSize, layout.patchDimension, result);
    result.push_back(uint64_t(layout.positionGridSide) *
                     layout.positionGridSide * layout.hiddenSize * bf16);
    for (uint32_t block = 0; block < layout.depth; ++block) {
        norm(result);
        affine(uint64_t(3) * layout.hiddenSize, layout.hiddenSize, result);
        affine(layout.hiddenSize, layout.hiddenSize, result);
        norm(result);
        affine(layout.paddedIntermediateSize, layout.hiddenSize, result);
        affine(layout.hiddenSize, layout.paddedIntermediateSize, result);
    }
    norm(result);
    affine(layout.mergedHiddenSize, layout.mergedHiddenSize, result);
    affine(layout.outputHiddenSize, layout.mergedHiddenSize, result);
    return result;
}

struct SyntheticAccounting {
    uint64_t targetBytes = 0;
    uint64_t draftBytes = 0;
    uint64_t visionBytes = 0;
};

SyntheticAccounting writeSyntheticPackage(
    const std::filesystem::path &root, const TargetLayout &target,
    const DFlashDraftLayout &draft, const VisionLayout &vision) {
    SyntheticAccounting result;
    for (uint32_t layer = 0; layer < target.layers; ++layer) {
        bool full = target.isFullAttentionLayer(layer);
        auto sections = targetLayerSections(target, full);
        result.targetBytes += writeWeightFile(
            root / "target" / ("layer-" + std::to_string(layer) + ".bin"),
            kTargetLayerMagic, layer, full ? 1U : 0U, sections);
    }
    std::array<uint64_t, 2> headSections{
        uint64_t(target.hiddenSize) * 2,
        q4Bytes(target.vocabularySize, target.hiddenSize),
    };
    result.targetBytes += writeWeightFile(
        root / "target/head.bin", kTargetHeadMagic, target.layers, 2,
        headSections);
    uint64_t embeddingElements =
        uint64_t(target.vocabularySize) * target.hiddenSize;
    std::array<uint64_t, 3> embeddingSections{
        embeddingElements / 2,
        embeddingElements / 32,
        embeddingElements / 32,
    };
    result.targetBytes += writeWeightFile(
        root / "target/embedding.bin", kTargetEmbeddingMagic,
        target.vocabularySize, target.hiddenSize, embeddingSections);

    for (uint32_t layer = 0; layer < draft.layers; ++layer) {
        auto sections = draftLayerSections(draft);
        const std::filesystem::path path =
            root / "draft" / ("layer-" + std::to_string(layer) + ".bin");
        result.draftBytes += writeWeightFile(
            path, kDraftLayerMagic, layer, 0, sections);
        const std::vector<uint64_t> offsets = packedSectionOffsets(sections);
        const uint64_t dynamicBytes =
            checkedProduct(draft.dynamicSize, draft.hiddenSize) * sizeof(float);
        for (size_t index : {size_t(2), size_t(10)})
            writeGgufDescriptor(path, offsets[index], richengine::model::ggml::kF32,
                                draft.dynamicSize, draft.hiddenSize, {},
                                {dynamicBytes, 0, 0});
    }
    uint64_t codebookBytes =
        uint64_t(draft.vocabularySize) * draft.selectorRank * 2;
    std::array<uint64_t, 6> modelSections{
        q4Bytes(draft.hiddenSize, draft.targetHiddenSize),
        uint64_t(draft.hiddenSize) * 2,
        uint64_t(draft.hiddenSize) * 2,
        q4Bytes(draft.selectorRank, draft.hiddenSize),
        codebookBytes,
        codebookBytes,
    };
    result.draftBytes += writeWeightFile(
        root / "draft/model.bin", kDraftLayerMagic, draft.layers, 1,
        modelSections);
    auto sections = visionSections(vision);
    result.visionBytes += writeWeightFile(
        root / "vision/model.bin", kVisionMagic, vision.depth, 0, sections);
    return result;
}

// A packed file loaded into an image: its sections are aligned views the GPU
// reads and its memory is tracked; once released, a command that binds it
// fails until a restore reads the file again, which fails once the file was
// written.
void testWeightImages(MetalBackend &backend, const std::filesystem::path &root) {
    constexpr uint32_t elementCount = kWeightFileAlignment / sizeof(uint32_t);
    std::array<uint32_t, elementCount> expected{};
    for (uint32_t i = 0; i < elementCount; ++i) expected[i] = i * 17 + 3;
    std::array<uint64_t, 1> sections{sizeof(expected)};
    auto validPath = root / "valid.bin";
    uint64_t fileBytes = writeWeightFile(
        validPath, "TEST0001", 7, 9, sections);
    int descriptor = open(validPath.c_str(), O_WRONLY | O_CLOEXEC);
    require(descriptor >= 0 &&
                pwrite(descriptor, expected.data(), sizeof(expected),
                       kWeightFileAlignment) == static_cast<ssize_t>(sizeof(expected)),
            "unable to write the synthetic payload");
    close(descriptor);
    MetalBuffer output = backend.allocateBuffer(
        sizeof(expected), BufferStorage::Shared, "weight-readback");
    const auto copyBack = [&](const MetalBuffer &input) {
        richengine::metal::ComputeDispatch dispatch;
        dispatch.pipelineName = std::string(richengine::ops::kTestCopyU32);
        dispatch.buffers = {{0, input}, {1, output}};
        dispatch.bytes = {{2, &elementCount, sizeof(elementCount)}};
        dispatch.threadgroups = {(elementCount + 31) / 32, 1, 1};
        dispatch.threadsPerThreadgroup = {32, 1, 1};
        std::memset(output.contents(), 0, sizeof(expected));
        (void)backend.submit(dispatch);
        return std::memcmp(output.contents(), expected.data(), sizeof(expected)) == 0;
    };
    // Metal 4 keeps one reusable byte-parameter staging allocation in each
    // submission bank. Warm both banks before measuring the image baseline:
    // without them, the first copy's lazy cache allocation looks like image
    // memory that release() failed to return.
    {
        MetalBuffer warmup = backend.allocateBuffer(
            sizeof(expected), BufferStorage::Shared, "weight-readback-warmup");
        std::memcpy(warmup.contents(), expected.data(), sizeof(expected));
        require(copyBack(warmup) && copyBack(warmup),
                "unable to warm the copy submission banks");
    }
    const uint64_t baseline = backend.memoryStats().allocatedBytes;
    MetalBuffer retained;
    const auto readBack = [&] { return copyBack(retained); };
    bool allowRestore = true;
    {
        richengine::model::WeightImages images(backend);
        images.setRestoreAdmission(
            [&](uint64_t bytes, const auto &restore) -> richengine::metal::AllocationResult {
                require(bytes == fileBytes, "restore did not request the image size");
                if (!allowRestore) return richengine::metal::AllocationFailure::HostPressure;
                restore();
                return {};
            });
        WeightFile file = images.load(
            richengine::model::packedImage(validPath, "test/valid.bin", "TEST0001", 7, 9));
        WeightFile next = images.load(
            richengine::model::packedImage(validPath, "test/next.bin", "TEST0001", 7, 9));
        retained = file.section(sizeof(expected), "payload");
        require(retained.contents() != nullptr &&
                    reinterpret_cast<uintptr_t>(retained.contents()) % kWeightFileAlignment == 0,
                "an image section is not a 16 KiB-aligned CPU-visible view");
        file.finish();
        static_cast<void>(next.section(sizeof(expected), "payload"));
        next.finish();
        require(backend.memoryStats().allocatedBytes >= baseline + 2 * fileBytes,
                "an image's memory was not tracked");
        require(readBack(), "GPU read of an image section was incorrect");
        images.release();
        require(!retained.contents() && backend.memoryStats().allocatedBytes == baseline,
                "released image memory remains");
        bool refused = false;
        try {
            (void)readBack();
        } catch (const richengine::metal::MetalBackendError &error) {
            refused = std::string_view(error.what()).find("binds released memory") != std::string_view::npos;
        }
        require(refused, "a command bound released image memory");
        // restore() admits one image at a time: the first is back while the
        // second stays released.
        require(!images.restore() && images.released() &&
                    backend.memoryStats().allocatedBytes >= baseline + fileBytes && readBack(),
                "GPU read of a restored image section was incorrect");
        allowRestore = false;
        const uint64_t partial = backend.memoryStats().allocatedBytes;
        bool hostRefused = false;
        try {
            static_cast<void>(images.restore());
        } catch (const richengine::metal::MetalAllocationError &error) {
            hostRefused = error.failure() == richengine::metal::AllocationFailure::HostPressure;
        }
        require(hostRefused &&
                    backend.memoryStats().allocatedBytes == partial &&
                    images.imageBytes("test/next.bin").empty() && readBack(),
                "a refused restore changed memory or lost a restored image");
        allowRestore = true;
        require(images.restore() && !images.released() &&
                    backend.memoryStats().allocatedBytes >= baseline + 2 * fileBytes && readBack() &&
                    !images.imageBytes("test/next.bin").empty(),
                "GPU read of a restored image section was incorrect");
        images.release();
        descriptor = open(validPath.c_str(), O_WRONLY | O_CLOEXEC);
        const uint32_t edit = 1;
        require(descriptor >= 0 &&
                    pwrite(descriptor, &edit, sizeof(edit), kWeightFileAlignment) == sizeof(edit),
                "unable to write the loaded file");
        close(descriptor);
        bool written = false;
        try {
            static_cast<void>(images.restore());
        } catch (const std::runtime_error &error) {
            written = std::string_view(error.what()).find("written while the model is loaded") !=
                      std::string_view::npos;
        }
        require(written, "a restore read a file written since it was opened");
    }
    retained = MetalBuffer{};
    require(backend.memoryStats().allocatedBytes == baseline,
            "a released image buffer remains in backend accounting");

    const auto load = [&](const std::filesystem::path &path, std::string_view magic, uint32_t layer,
                          uint32_t type) {
        richengine::model::WeightImages images(backend);
        return images.load(richengine::model::packedImage(path, "test/" + path.filename().string(), magic, layer, type));
    };
    auto headerPath = root / "header.bin";
    writeWeightFile(headerPath, "TEST0001", 7, 9, sections);
    requirePackedError([&] { (void)load(headerPath, "WRONG000", 7, 9); }, "wrong packed magic was accepted");
    requirePackedError([&] { (void)load(headerPath, "TEST0001", 8, 9); }, "wrong packed layer was accepted");
    requirePackedError([&] { (void)load(headerPath, "TEST0001", 7, 8); }, "wrong packed type was accepted");
    requirePackedError(
        [&] {
            WeightFile truncated = load(headerPath, "TEST0001", 7, 9);
            (void)truncated.section(fileBytes, {});
        },
        "truncated packed section was accepted");

    auto extraPath = root / "extra.bin";
    std::array<uint64_t, 2> extraSections{64, 64};
    writeWeightFile(extraPath, "TEST0001", 1, 2, extraSections);
    requirePackedError(
        [&] {
            WeightFile extra = load(extraPath, "TEST0001", 1, 2);
            (void)extra.section(64, {});
            extra.finish();
        },
        "unconsumed packed bytes were accepted");

    auto unalignedPath = root / "unaligned.bin";
    writeWeightFile(unalignedPath, "TEST0001", 1, 2, sections);
    require(truncate(unalignedPath.c_str(),
                     static_cast<off_t>(fileBytes - 1)) == 0,
            "unable to truncate synthetic file");
    requirePackedError([&] { (void)load(unalignedPath, "TEST0001", 1, 2); },
                       "unaligned packed file size was accepted");
}

// One tensor of a GGUF image: its 64-byte descriptor, then its sections.
std::filesystem::path writeGgufTensor(const std::filesystem::path &path, uint32_t type,
                                      uint32_t rows, uint32_t columns,
                                      std::array<uint32_t, 4> planeLayout,
                                      std::array<uint64_t, 3> planes) {
    std::vector<uint64_t> sections{64};
    for (uint64_t bytes : planes)
        if (bytes) sections.push_back(bytes);
    writeWeightFile(path, kGgufImageMagic, 0, 0, sections);
    writeGgufDescriptor(path, kWeightFileAlignment, type, rows, columns,
                        planeLayout, planes);
    return path;
}

// GGUF image readers hold a tensor to the sizes the layout expects, and a
// token gather writes only into buffers holding its rows.
void testGgufImageLayout(MetalBackend &backend, const std::filesystem::path &root) {
    constexpr uint32_t rows = 256, columns = 256;
    // Q8_0 planes and native rows as the planner lays them out.
    const QuantFormat &q80 = kQuantFormats[GGUF_FMT_Q80];
    const richengine::model::GgufPlaneBytes planes = richengine::model::ggufPlaneBytes(q80, rows, columns);
    const auto projection = writeGgufTensor(root / "projection.bin", q80.ggml_type, rows, columns,
                                            {q80.plane0_bytes, q80.plane1_bytes, q80.meta_bytes, q80.meta_groups},
                                            {planes.plane0, planes.plane1, planes.meta});
    const auto embedding = writeGgufTensor(root / "embedding.bin", q80.ggml_type, rows, columns, {0, 0, 0, 0},
                                           {rows * richengine::model::ggufRowBytes(q80, columns), 0, 0});
    richengine::model::WeightImages images(backend);
    const auto loaded = [&](const std::filesystem::path &path) {
        return images.load(
            richengine::model::packedImage(path, "test/" + path.filename().string(), kGgufImageMagic, 0, 0));
    };
    {
        // finish() proves the reader took exactly the descriptor, plane0 and
        // meta sections; the segment's format comes from the descriptor.
        WeightFile file = loaded(projection);
        const auto read = richengine::model::readBlockProjection(file, rows, columns, "projection");
        file.finish();
        const auto &segment = read.blocks().segments.at(0);
        require(segment.formatId == GGUF_FMT_Q80 && !segment.plane1, "GGUF projection did not read a Q8_0 segment");
    }
    for (const auto [output, input] : {std::pair{2 * rows, columns}, std::pair{rows, 2 * columns}}) {
        requirePackedError(
            [&] {
                WeightFile file = loaded(projection);
                (void)richengine::model::readBlockProjection(file, output, input, "projection");
            },
            "GGUF projection of other sizes than the layout's was accepted");
        requirePackedError(
            [&] {
                WeightFile file = loaded(embedding);
                (void)richengine::model::readBlockEmbedding(file, output, input, "embedding");
            },
            "GGUF embedding of other sizes than the layout's was accepted");
    }
    WeightFile file = loaded(embedding);
    const auto table = richengine::model::readBlockEmbedding(file, rows, columns, "embedding");
    file.finish();
    constexpr uint32_t gathered = 8;
    const MetalBuffer tokens = sharedBuffer(backend, gathered * sizeof(uint32_t));
    const MetalBuffer output =
        sharedBuffer(backend, uint64_t{gathered} * columns * richengine::model::kBFloat16Bytes);
    richengine::metal::CommandGraph graph;
    richengine::ops::Embedding::add(graph, tokens, table, output, gathered);
    for (const auto &[tokenBytes, outputBytes] :
         {std::pair{tokens.sizeBytes() - sizeof(uint32_t), output.sizeBytes()},
          std::pair{tokens.sizeBytes(), output.sizeBytes() - richengine::model::kBFloat16Bytes}}) {
        bool rejected = false;
        try {
            richengine::ops::Embedding::add(graph, backend.view(tokens, 0, tokenBytes), table,
                                        backend.view(output, 0, outputBytes), gathered);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        require(rejected, "token gather past its buffers was accepted");
    }
}

void testSyntheticPackage(MetalBackend &backend,
                          const std::filesystem::path &root) {
    TargetLayout target = richengine::model::qwen38TargetLayout();
    target.layers = 4;
    target.hiddenSize = 256;
    target.vocabularySize = 256;
    target.packedGdnWidth = 256;
    target.packedFullWidth = 256;
    target.convolutionDimension = 192;
    target.gdnKeyHeads = 1;
    target.gdnValueHeads = 1;
    target.gdnHeadDimension = 64;
    target.attentionWidth = 64;
    target.intermediateSize = 256;
    target.attentionQueryHeads = 1;
    target.attentionKvHeads = 1;
    target.attentionHeadDimension = 64;
    target.fullAttentionPeriod = 4;
    target.hiddenCaptureLayers.fill(target.layers - 1);

    DFlashDraftLayout draft;
    draft.layers = 2;
    draft.hiddenSize = 256;
    draft.vocabularySize = 256;
    draft.dynamicSize = draft.hiddenSize / 4;
    draft.qkvSize = 256;
    draft.attentionSize = 64;
    draft.intermediateSize = 256;
    draft.attentionHeadDimension = 64;
    draft.targetHiddenSize = target.capturedHiddenSize();
    draft.selectorRank = 256;
    draft.headCore = richengine::ops::DraftHeadCore::Q32K8D128;
    draft.contextCore = richengine::ops::DraftContextCore::Hidden5120;

    VisionLayout vision;
    vision.depth = 2;
    vision.hiddenSize = 128;
    vision.patchDimension = 1536;
    vision.intermediateSize = 200;
    vision.paddedIntermediateSize = 256;
    vision.mergedHiddenSize = 512;
    vision.outputHiddenSize = 256;
    vision.heads = 2;
    vision.headDimension = 64;
    vision.positionGridSide = 4;
    vision.patchSize = 16;
    vision.spatialMerge = 2;

    SyntheticAccounting expected =
        writeSyntheticPackage(root, target, draft, vision);
    uint64_t baseline = backend.memoryStats().allocatedBytes;
    uint64_t actualTrackedBytes = 0;
    {
        ModelDescriptor descriptor =
            makeModelDescriptor("dense loader oracle", target, draft, vision);
        descriptor.sourceIdentity = "sources";
        auto package = loadModelPackage(backend, root, descriptor);
        const auto &loadedTarget = std::get<Qwen3_8Weights>(package.target);
        const auto &visionWeights =
            std::get<richengine::model::QwenVisionWeights>(package.vision);
        require(loadedTarget.layers.size() == target.layers,
                "target layer vector is incomplete");
        require(std::get<richengine::model::DFlashDraftWeights>(package.draft).layers.size() == draft.layers,
                "draft layer vector is incomplete");
        require(std::holds_alternative<GdnMixerWeights>(
                    loadedTarget.layers[0].mixer),
                "target GDN layer has the wrong typed layout");
        require(std::holds_alternative<AttentionMixerWeights>(
                    loadedTarget.layers[3].mixer),
                "target full-attention layer has the wrong typed layout");
        require(loadedTarget.files.size() == target.layers + 2,
                "target file records are incomplete");
        require(std::get<richengine::model::DFlashDraftWeights>(package.draft).files.size() == draft.layers + 1,
                "draft file records are incomplete");
        require(declaredBytes(loadedTarget.files) == expected.targetBytes,
                "target declared byte accounting is wrong");
        require(declaredBytes(std::get<richengine::model::DFlashDraftWeights>(package.draft).files) == expected.draftBytes,
                "draft declared byte accounting is wrong");
        require(visionWeights.tensors.blocks.size() == vision.depth &&
                    visionWeights.files.size() == 1 &&
                    declaredBytes(visionWeights.files) == expected.visionBytes,
                "vision role records are incomplete");
        require(loadedTarget.actualAllocatedBytes +
                    std::get<richengine::model::DFlashDraftWeights>(package.draft).actualAllocatedBytes +
                    visionWeights.actualAllocatedBytes ==
                    backend.memoryStats().allocatedBytes - baseline,
                "actual package allocation accounting is wrong");
        require(package.manifestFingerprintSha256.size() == 64,
                "manifest SHA-256 has the wrong length");

        std::vector<WeightFileRecord> records = loadedTarget.files;
        records.insert(records.end(), std::get<richengine::model::DFlashDraftWeights>(package.draft).files.begin(),
                       std::get<richengine::model::DFlashDraftWeights>(package.draft).files.end());
        records.insert(records.end(), visionWeights.files.begin(),
                       visionWeights.files.end());
        require(weightManifestFingerprint(records) ==
                    package.manifestFingerprintSha256,
                "combined manifest fingerprint is not reproducible");
        std::reverse(records.begin(), records.end());
        require(weightManifestFingerprint(records) ==
                    package.manifestFingerprintSha256,
                "manifest fingerprint depends on load order");
        records.front().declaredBytes += kWeightFileAlignment;
        require(weightManifestFingerprint(records) !=
                    package.manifestFingerprintSha256,
                "manifest fingerprint ignores declared file sizes");
        records.front().declaredBytes -= kWeightFileAlignment;
        require(std::all_of(records.begin(), records.end(),
                            [](const WeightFileRecord &record) {
                                return record.contentIdentity == "sources";
                            }),
                "an image does not record the sources it was written from");
        records.front().contentIdentity = "other sources";
        require(weightManifestFingerprint(records) !=
                    package.manifestFingerprintSha256,
                "manifest fingerprint ignores the sources' identity");

        require(std::get<richengine::model::DFlashDraftWeights>(package.draft).layers[0].attentionDynamic.outputSize ==
                        draft.dynamicSize &&
                    std::get<richengine::model::DFlashDraftWeights>(package.draft).layers[0].downProjection.outputSize ==
                        draft.hiddenSize,
                "draft projections lost their logical dimensions");
        actualTrackedBytes =
            backend.memoryStats().allocatedBytes - baseline;
        require(actualTrackedBytes >= expected.targetBytes +
                                          expected.draftBytes +
                                          expected.visionBytes,
                "backend actual allocation accounting is below logical bytes");

        // The weights go back to memory as they were loaded.
        std::vector<std::vector<uint8_t>> loaded;
        for (const auto &image : package.images->contents())
            loaded.emplace_back(image.bytes.begin(), image.bytes.end());
        package.images->release();
        require(backend.memoryStats().allocatedBytes - baseline ==
                    actualTrackedBytes - declaredBytes(loadedTarget.files) -
                        declaredBytes(std::get<richengine::model::DFlashDraftWeights>(package.draft).files) - declaredBytes(visionWeights.files),
                "released weights remain in backend accounting");
        // They come back an image at a time, in load order.
        require(!package.images->restore() && !package.images->contents()[0].bytes.empty() &&
                    package.images->contents()[1].bytes.empty(),
                "a restore wrote back other than the next image");
        while (!package.images->restore()) {
        }
        const auto restored = package.images->contents();
        require(restored.size() == loaded.size() &&
                    std::equal(restored.begin(), restored.end(), loaded.begin(),
                               [](const auto &image, const std::vector<uint8_t> &bytes) {
                                   return std::equal(image.bytes.begin(), image.bytes.end(), bytes.begin(),
                                                     bytes.end());
                               }),
                "restored weights differ from the loaded ones");
    }
    require(backend.memoryStats().allocatedBytes == baseline,
            "model package allocations survived package destruction");

    std::cout << "synthetic declared_target=" << expected.targetBytes
              << " declared_draft=" << expected.draftBytes
              << " declared_vision=" << expected.visionBytes
              << " actual_tracked=" << actualTrackedBytes << '\n';
}

void validateRealPackage(MetalBackend &backend,
                         const std::filesystem::path &root) {
    uint64_t baseline = backend.memoryStats().allocatedBytes;
    uint64_t actualTrackedBytes = 0;
    uint64_t targetBytes = 0;
    uint64_t draftBytes = 0;
    uint64_t visionBytes = 0;
    std::string fingerprint;
    std::string name;
    {
        auto package = loadModelPackage(backend, root, richengine::model::inspectModelPackage(root));
        targetBytes = declaredBytes(package.targetFiles());
        draftBytes = declaredBytes(std::get<richengine::model::DFlashDraftWeights>(package.draft).files);
        visionBytes = declaredBytes(package.visionFiles());
        const uint32_t targetLayers = std::visit(
            [](const auto &weights) { return weights.layout.layers; },
            package.target);
        require(package.targetFiles().size() == targetLayers + 2,
                "real target file set is incomplete");
        require(std::get<richengine::model::DFlashDraftWeights>(package.draft).files.size() == std::get<richengine::model::DFlashDraftWeights>(package.draft).layout.layers + 1,
                "real draft file set is incomplete");
        require(package.visionFiles().size() == 1,
                "real vision file set is incomplete");
        require(targetBytes && draftBytes && visionBytes,
                "real package has an empty role");
        actualTrackedBytes =
            backend.memoryStats().allocatedBytes - baseline;
        require(actualTrackedBytes >= targetBytes + draftBytes + visionBytes,
                "real package allocation accounting is below declared bytes");
        fingerprint = package.manifestFingerprintSha256;
        name = package.name();
    }
    require(backend.memoryStats().allocatedBytes == baseline,
            "real model images survived package destruction");
    std::cout << "real model=\"" << name << "\""
              << " declared_target=" << targetBytes
              << " declared_draft=" << draftBytes
              << " declared_vision=" << visionBytes
              << " actual_tracked=" << actualTrackedBytes
              << " manifest_sha256=" << fingerprint << '\n';
}

void testRealPackageMetadata(const std::filesystem::path &root) {
    std::ifstream input(root / "manifest.json");
    require(bool(input), "unable to read model manifest for format test");
    const std::string original{std::istreambuf_iterator<char>(input),
                               std::istreambuf_iterator<char>()};
    const std::string_view originalPrefix = "richengine-packed-q4";
    const size_t offset = original.find(originalPrefix);
    require(offset != std::string::npos, "model manifest lacks a known format");

    TempDirectory temporary;
    std::filesystem::create_directory(temporary.path() / "tokenizer");
    std::filesystem::copy_file(root / "tokenizer/config.json",
                               temporary.path() / "tokenizer/config.json");
    const auto expected = richengine::model::inspectModelPackage(root);
    for (std::string_view name : {std::string_view(expected.name),
                                  std::string_view("Community fine-tune")}) {
        for (std::string_view prefix : {"richengine-packed-q4", "unknown-packed-q4"}) {
            std::string manifest = original;
            manifest.replace(offset, originalPrefix.size(), prefix);
            const std::string originalName = '"' + expected.name + '"';
            const size_t nameOffset = manifest.find(originalName);
            require(nameOffset != std::string::npos,
                    "model manifest lacks the expected display name");
            manifest.replace(nameOffset, originalName.size(),
                             '"' + std::string(name) + '"');
            {
                std::ofstream output(temporary.path() / "manifest.json");
                output << manifest;
                require(bool(output), "unable to write format test manifest");
            }
            try {
                const auto descriptor =
                    richengine::model::inspectModelPackage(temporary.path());
                require(prefix != "unknown-packed-q4",
                        "unknown model format was accepted");
                require(descriptor.name == name &&
                            descriptor.target == expected.target &&
                            descriptor.draft == expected.draft &&
                            descriptor.valid(),
                        "model metadata changed the loaded layout or display name");
            } catch (const std::invalid_argument &error) {
                require(prefix == "unknown-packed-q4" &&
                            std::string_view(error.what()).find("weight format") !=
                                std::string_view::npos,
                        std::string("model metadata failed: ") + error.what());
            }
        }
    }
}

void writeJson(const std::filesystem::path &path, std::string_view text) {
    std::ofstream output(path);
    require(bool(output), "unable to write " + path.string());
    output << text;
}

// A synthetic source package's draft config check: the two DSpark dialects
// (MiniCPM5's flat fields, LFM2.5's dflash_config nesting) must parse to
// their expected layouts.
void testDSparkDescriptors(const std::filesystem::path &root) {
    using richengine::model::DraftKind;
    {
        const std::filesystem::path package = root / "minicpm5";
        std::filesystem::create_directories(package / "draft");
        writeJson(package / "model.json",
                  R"({"version":1,"model":"MiniCPM5-2B","family":"MiniCPM5-2B","target_format":"mlx-affine","vision_format":"none"})");
        writeJson(package / "config.json",
                  R"({"model_type":"llama","hidden_size":2048,"num_hidden_layers":42,"vocab_size":130560,"max_position_embeddings":131072,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144})");
        writeJson(package / "draft" / "config.json",
                  R"({"architectures":["Qwen3DSparkModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":6144,"vocab_size":130560,"hidden_act":"silu","rms_norm_eps":1e-06,"attention_bias":false,"tie_word_embeddings":false,"rope_parameters":{"rope_theta":5000000,"rope_type":"default"},"block_size":7,"mask_token_id":75982,"target_layer_ids":[1,10,20,30,39],"num_target_layers":42,"projector_type":"dspark","markov_rank":256,"markov_head_type":"vanilla","enable_confidence_head":true,"confidence_head_alpha":1.0,"attention_mode":"gqa","layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"]})");
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.target.arch == "dense",
                "MiniCPM5 target is not the dense layout");
        require(descriptor.draft.kind == DraftKind::DSpark,
                "MiniCPM5 draft is not a DSpark layout");
        const auto &d = descriptor.draft;
        require(d.layers == 5 && d.hiddenSize == 2048 &&
                    d.vocabularySize == 130560 && d.intermediateSize == 6144 &&
                    d.attentionSize == 2048 && d.qkvSize == 2560 &&
                    d.kvHeads == 2 && d.attentionHeadDimension == 128 &&
                    d.markovRank == 256 && d.blockSize == 7 &&
                    d.targetHiddenSize == 10240 && !d.ropeInterleaved &&
                    !d.causalLayers && d.rmsEpsilon == 1e-6F &&
                    d.rotaryTheta == 5'000'000.0F && !d.selectorRank &&
                    !d.dynamicSize,
                "MiniCPM5 DSpark layout differs from the config");
        require(descriptor.stateLayout.draft ==
                    richengine::model::DraftStateLayout{5, 2, 128, 2048},
                "MiniCPM5 draft state layout mismatch");
        require(descriptor.valid(), "MiniCPM5 descriptor is invalid");
    }
    {
        const std::filesystem::path package = root / "lfm25";
        std::filesystem::create_directories(package / "draft");
        writeJson(package / "model.json",
                  R"({"version":1,"model":"LFM2.5-2.6B","family":"LFM2.5-2.6B","target_format":"gguf","vision_format":"none"})");
        std::string layers = "[";
        for (uint32_t layer = 0; layer < 30; ++layer) {
            const bool attention =
                layer == 2 || layer == 5 || layer == 9 || layer == 13 ||
                layer == 17 || layer == 21 || layer == 24 || layer == 27;
            layers += layer ? "," : "";
            layers += attention ? "\"full_attention\"" : "\"conv\"";
        }
        layers += "]";
        writeJson(package / "config.json",
                  std::string("{\"model_type\":\"lfm2\",\"hidden_size\":2048,"
                              "\"num_hidden_layers\":30,\"vocab_size\":128000,"
                              "\"max_position_embeddings\":131072,"
                              "\"num_attention_heads\":32,"
                              "\"num_key_value_heads\":8,\"conv_dim\":2048,"
                              "\"conv_L_cache\":3,\"intermediate_size\":10752,"
                              "\"layer_types\":") +
                      layers + "}");
        writeJson(package / "draft" / "config.json",
                  R"({"architectures":["Lfm2DSparkDraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":64,"intermediate_size":6144,"vocab_size":128000,"hidden_act":"silu","rms_norm_eps":1e-05,"rope_theta":10000000.0,"rope_is_neox_style":false,"block_size":9,"dflash_config":{"mask_token_id":125017,"target_layer_ids":[2,9,17,21,27],"num_target_layers":30},"markov_rank":256,"markov_head_type":"vanilla","enable_confidence_head":true,"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"],"mask_token_id":125017})");
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.target.arch == "lfm2",
                "LFM2.5 target is not the LFM2 layout");
        const auto &d = descriptor.draft;
        require(d.kind == DraftKind::DSpark && d.layers == 5 &&
                    d.vocabularySize == 128000 && d.attentionSize == 2048 &&
                    d.qkvSize == 3072 && d.kvHeads == 8 &&
                    d.attentionHeadDimension == 64 && d.markovRank == 256 &&
                    d.blockSize == 9 && d.targetHiddenSize == 10240 &&
                    d.ropeInterleaved && d.rmsEpsilon == 1e-5F &&
                    d.rotaryTheta == 10'000'000.0F,
                "LFM2.5 DSpark layout differs from the config");
        require(descriptor.stateLayout.draft ==
                    richengine::model::DraftStateLayout{5, 8, 64, 2048},
                "LFM2.5 draft state layout mismatch");
        require(descriptor.valid(), "LFM2.5 descriptor is invalid");
    }
    {
        // LFM2.5-8B-A1B ("lfm2_moe"): 24 layers, attention at
        // {2,6,10,14,18,21}, two leading dense-FFN layers then the
        // sigmoid-gated MoE block, and its 8B-A1B DSpark draft.
        const std::filesystem::path package = root / "lfm25moe";
        std::filesystem::create_directories(package / "draft");
        writeJson(package / "model.json",
                  R"({"version":1,"model":"LFM2.5-8B-A1B","family":"LFM2.5-8B-A1B","target_format":"gguf","vision_format":"none"})");
        std::string layers = "[";
        for (uint32_t layer = 0; layer < 24; ++layer) {
            const bool attention =
                layer == 2 || layer == 6 || layer == 10 || layer == 14 ||
                layer == 18 || layer == 21;
            layers += layer ? "," : "";
            layers += attention ? "\"full_attention\"" : "\"conv\"";
        }
        layers += "]";
        writeJson(package / "config.json",
                  std::string("{\"model_type\":\"lfm2_moe\",\"hidden_size\":2048,"
                              "\"num_hidden_layers\":24,\"vocab_size\":128000,"
                              "\"max_position_embeddings\":128000,"
                              "\"num_attention_heads\":32,"
                              "\"num_key_value_heads\":8,\"conv_dim\":2048,"
                              "\"conv_L_cache\":3,\"intermediate_size\":7168,"
                              "\"num_experts\":32,\"num_experts_per_tok\":4,"
                              "\"moe_intermediate_size\":1792,"
                              "\"num_dense_layers\":2,"
                              "\"layer_types\":") +
                      layers + "}");
        writeJson(package / "draft" / "config.json",
                  R"({"architectures":["Lfm2DSparkDraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":64,"intermediate_size":6144,"vocab_size":128000,"hidden_act":"silu","rms_norm_eps":1e-05,"rope_theta":5000000.0,"rope_is_neox_style":false,"block_size":9,"dflash_config":{"mask_token_id":125017,"target_layer_ids":[2,6,10,14,18],"num_target_layers":24},"markov_rank":256,"markov_head_type":"vanilla","enable_confidence_head":true,"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"],"mask_token_id":125017})");
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.target.arch == "lfm2_moe",
                "LFM2.5-8B target is not the LFM2-MoE layout");
        const auto &target = descriptor.target;
        require(target.layers == 24 && target.experts == 32 &&
                    target.expertsPerToken == 4 &&
                    target.expertIntermediateSize == 1792 &&
                    target.intermediateSize == 7168 &&
                    target.attentionLayerCount() == 6 &&
                    target.gdnStateLayout().layers == 18,
                "LFM2.5-8B target layout differs from the config");
        const auto &d = descriptor.draft;
        require(d.kind == DraftKind::DSpark && d.layers == 5 &&
                    d.vocabularySize == 128000 && d.qkvSize == 3072 &&
                    d.kvHeads == 8 && d.attentionHeadDimension == 64 &&
                    d.blockSize == 9 && d.targetHiddenSize == 10240 &&
                    d.ropeInterleaved && d.rmsEpsilon == 1e-5F &&
                    d.rotaryTheta == 5'000'000.0F,
                "LFM2.5-8B DSpark layout differs from the config");
        require(descriptor.valid(), "LFM2.5-8B descriptor is invalid");
    }
    {
        // LFM2.5-24B-A2B ("lfm2_moe"): 40 layers, attention at every fourth
        // index from 2 on ({2,6,...,38}), two leading dense-FFN layers of
        // 11776 then the 64-expert sigmoid-gated MoE block, and its
        // 24B-A2B DSpark draft tapping the full-attention layers
        // {2,10,18,26,34}.
        const std::filesystem::path package = root / "lfm25moe24b";
        std::filesystem::create_directories(package / "draft");
        writeJson(package / "model.json",
                  R"({"version":1,"model":"LFM2.5-24B-A2B","family":"LFM2.5-24B-A2B","target_format":"gguf","vision_format":"none"})");
        std::string layers = "[";
        for (uint32_t layer = 0; layer < 40; ++layer) {
            const bool attention = layer >= 2 && (layer - 2) % 4 == 0;
            layers += layer ? "," : "";
            layers += attention ? "\"full_attention\"" : "\"conv\"";
        }
        layers += "]";
        writeJson(package / "config.json",
                  std::string("{\"model_type\":\"lfm2_moe\",\"hidden_size\":2048,"
                              "\"num_hidden_layers\":40,\"vocab_size\":128000,"
                              "\"max_position_embeddings\":131072,"
                              "\"num_attention_heads\":32,"
                              "\"num_key_value_heads\":8,\"conv_dim\":2048,"
                              "\"conv_L_cache\":3,\"intermediate_size\":11776,"
                              "\"num_experts\":64,\"num_experts_per_tok\":4,"
                              "\"moe_intermediate_size\":1536,"
                              "\"num_dense_layers\":2,"
                              "\"layer_types\":") +
                      layers + "}");
        writeJson(package / "draft" / "config.json",
                  R"({"architectures":["Lfm2DSparkDraftModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":64,"intermediate_size":6144,"vocab_size":128000,"hidden_act":"silu","rms_norm_eps":1e-05,"rope_theta":10000000.0,"rope_is_neox_style":false,"block_size":9,"dflash_config":{"mask_token_id":125017,"target_layer_ids":[2,10,18,26,34],"num_target_layers":40},"markov_rank":256,"markov_head_type":"vanilla","enable_confidence_head":true,"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"],"mask_token_id":125017})");
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.target.arch == "lfm2_moe_24b",
                "LFM2.5-24B target is not the LFM2-MoE 24B layout");
        const auto &target = descriptor.target;
        require(target.layers == 40 && target.experts == 64 &&
                    target.expertsPerToken == 4 &&
                    target.expertIntermediateSize == 1536 &&
                    target.intermediateSize == 11776 &&
                    target.rotaryTheta == 10'000'000.0F &&
                    target.attentionLayerCount() == 10 &&
                    target.gdnStateLayout().layers == 30 &&
                    target.capturedHiddenSize() == 10240,
                "LFM2.5-24B target layout differs from the config");
        const auto &d = descriptor.draft;
        require(d.kind == DraftKind::DSpark && d.layers == 5 &&
                    d.vocabularySize == 128000 && d.qkvSize == 3072 &&
                    d.kvHeads == 8 && d.attentionHeadDimension == 64 &&
                    d.markovRank == 256 && d.blockSize == 9 &&
                    d.targetHiddenSize == 10240 && d.ropeInterleaved &&
                    d.rmsEpsilon == 1e-5F && d.rotaryTheta == 10'000'000.0F,
                "LFM2.5-24B DSpark layout differs from the config");
        require(descriptor.valid(), "LFM2.5-24B descriptor is invalid");
    }
    {
        // A draft-less 24B assembly keeps the Null layout and the n-gram
        // predraft: the declared-draft gate only opens on a draft/config.json.
        const std::filesystem::path package = root / "lfm25moe24b-nodraft";
        std::filesystem::create_directories(package);
        writeJson(package / "model.json",
                  R"({"version":1,"model":"LFM2.5-24B-A2B","family":"LFM2.5-24B-A2B","target_format":"gguf","vision_format":"none"})");
        std::string layers = "[";
        for (uint32_t layer = 0; layer < 40; ++layer) {
            const bool attention = layer >= 2 && (layer - 2) % 4 == 0;
            layers += layer ? "," : "";
            layers += attention ? "\"full_attention\"" : "\"conv\"";
        }
        layers += "]";
        writeJson(package / "config.json",
                  std::string("{\"model_type\":\"lfm2_moe\",\"hidden_size\":2048,"
                              "\"num_hidden_layers\":40,\"vocab_size\":128000,"
                              "\"max_position_embeddings\":131072,"
                              "\"num_attention_heads\":32,"
                              "\"num_key_value_heads\":8,\"conv_dim\":2048,"
                              "\"conv_L_cache\":3,\"intermediate_size\":11776,"
                              "\"num_experts\":64,\"num_experts_per_tok\":4,"
                              "\"moe_intermediate_size\":1536,"
                              "\"num_dense_layers\":2,"
                              "\"layer_types\":") +
                      layers + "}");
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.draft.kind == DraftKind::Null,
                "draft-less LFM2.5-24B draft is not the Null layout");
        require(descriptor.valid(), "draft-less LFM2.5-24B descriptor is invalid");
    }
    {
        // MiniCPM-V 4.7 35B-A3B: the qwen3_5_moe target at the unpadded
        // 248144 vocabulary and its DSpark draft, whose dialect nests the
        // mask/capture fields under dflash_config and the RoPE base under
        // rope_parameters — 8 query heads over 2 KV heads of 256.
        const std::filesystem::path package = root / "minicpmv47";
        std::filesystem::create_directories(package / "draft");
        writeJson(package / "model.json",
                  R"({"version":1,"model":"MiniCPM-V-4.7-35B-A3B","family":"MiniCPM-V-4.7-35B-A3B","target_format":"mlx-affine","vision_format":"none"})");
        std::string layers = "[";
        for (uint32_t layer = 0; layer < 40; ++layer) {
            const bool attention = (layer + 1) % 4 == 0;
            layers += layer ? "," : "";
            layers += attention ? "\"full_attention\"" : "\"linear_attention\"";
        }
        layers += "]";
        writeJson(package / "config.json",
                  std::string("{\"text_config\":{\"model_type\":\"qwen3_5_moe_text\","
                              "\"hidden_size\":2048,\"num_hidden_layers\":40,"
                              "\"vocab_size\":248144,"
                              "\"max_position_embeddings\":262144,"
                              "\"num_attention_heads\":16,"
                              "\"num_key_value_heads\":2,\"head_dim\":256,"
                              "\"linear_num_key_heads\":16,"
                              "\"linear_num_value_heads\":32,"
                              "\"linear_key_head_dim\":128,"
                              "\"linear_value_head_dim\":128,"
                              "\"linear_conv_kernel_dim\":4,"
                              "\"full_attention_interval\":4,"
                              "\"rms_norm_eps\":1e-06,"
                              "\"num_experts\":256,\"num_experts_per_tok\":8,"
                              "\"moe_intermediate_size\":512,"
                              "\"shared_expert_intermediate_size\":512,"
                              "\"attention_bias\":false,"
                              "\"attn_output_gate\":true,"
                              "\"tie_word_embeddings\":false,"
                              "\"hidden_act\":\"silu\","
                              "\"rope_parameters\":{\"rope_theta\":10000000,"
                              "\"partial_rotary_factor\":0.25,"
                              "\"rope_type\":\"default\"},"
                              "\"layer_types\":") +
                      layers + "}}");
        writeJson(package / "draft" / "config.json",
                  R"({"architectures":["Qwen3DSparkModel"],"model_type":"qwen3","hidden_size":2048,"num_hidden_layers":5,"num_attention_heads":8,"num_key_value_heads":2,"head_dim":256,"intermediate_size":6144,"vocab_size":248144,"draft_vocab_size":248144,"hidden_act":"silu","rms_norm_eps":1e-06,"attention_bias":false,"tie_word_embeddings":false,"use_sliding_window":false,"rope_parameters":{"rope_theta":10000000,"rope_type":"default","rope_dim":256},"block_size":15,"num_target_layers":40,"markov_rank":256,"enable_confidence_head":true,"confidence_head_with_markov":true,"dflash_config":{"attention_mode":"gqa","markov_rank":256,"markov_head_type":"vanilla","projector_type":"dspark","mask_token_id":248076,"target_layer_ids":[3,11,19,27,35],"confidence_head_with_markov":true,"enable_confidence_head":true},"layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"]})");
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.target.arch == "minicpm_v47_moe",
                "MiniCPM-V 4.7 target is not the MiniCpmV47 layout");
        const auto &d = descriptor.draft;
        require(d.kind == DraftKind::DSpark && d.layers == 5 &&
                    d.vocabularySize == 248144 && d.intermediateSize == 6144 &&
                    d.attentionSize == 2048 && d.qkvSize == 3072 &&
                    d.kvHeads == 2 && d.attentionHeadDimension == 256 &&
                    d.markovRank == 256 && d.blockSize == 15 &&
                    d.targetHiddenSize == 10240 && !d.ropeInterleaved &&
                    d.rmsEpsilon == 1e-6F && d.rotaryTheta == 10'000'000.0F &&
                    !d.selectorRank && !d.dynamicSize,
                "MiniCPM-V 4.7 DSpark layout differs from the config");
        require(descriptor.stateLayout.draft ==
                    richengine::model::DraftStateLayout{5, 2, 256, 2048},
                "MiniCPM-V 4.7 draft state layout mismatch");
        require(descriptor.valid(), "MiniCPM-V 4.7 descriptor is invalid");
    }
}

// Qwen3.8-Flash-Next (qwen4exp): the family's real DFlash2 draft binds
// through a declared draft/config.json — three sliding layers over hidden
// 2560, dynamic convolutions 640 wide, selector rank 256, block size 8,
// reading the target layers 3, 17, 31 and 47's stream-mean captures —
// while an assembly without one keeps the Null layout and its n-gram
// predraft.
void testQwen4DraftDescriptors(const std::filesystem::path &root) {
    using richengine::model::DraftKind;
    const std::string targetConfig =
        std::string("{\"model_type\":\"qwen4_exp\",\"text_config\":{")
            .append("\"head_dim\":256,\"hidden_size\":2560,")
            .append("\"max_position_embeddings\":262144,")
            .append("\"model_type\":\"qwen4_exp_text\",")
            .append("\"num_attention_heads\":24,\"num_experts\":512,")
            .append("\"num_hidden_layers\":48,\"num_key_value_heads\":2,")
            .append("\"vocab_size\":248320}}");
    const std::string draftConfig =
        R"({"architectures":["DFlash2DraftModel"],"attention_bias":false,)"
        R"("attention_dropout":0.0,"bos_token_id":null,"is_causal":false,)"
        R"("dflash_config":{"block_size":8,"conv_group_size":16,)"
        R"("conv_kernel_size":2,"mask_token_id":248077,"selector_rank":256,)"
        R"("selector_top_k":16,"target_hidden_reduction":"stream_mean",)"
        R"("target_layer_ids":[3,17,31,47]},"dtype":"bfloat16",)"
        R"("eos_token_id":248044,"head_dim":128,"hidden_act":"silu",)"
        R"("hidden_size":2560,"initializer_range":0.02,)"
        R"("intermediate_size":5120,"layer_types":["sliding_attention",)"
        R"("sliding_attention","sliding_attention"],)"
        R"("max_position_embeddings":262144,"max_window_layers":3,)"
        R"("model_type":"qwen3","num_attention_heads":32,)"
        R"("num_hidden_layers":3,"num_key_value_heads":8,)"
        R"("num_target_layers":48,"pad_token_id":248044,)"
        R"("rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":1000000,)"
        R"("rope_type":"default"},"sliding_window":2048,)"
        R"("tie_word_embeddings":false,"use_cache":true,)"
        R"("use_sliding_window":true,"vocab_size":248320})";
    {
        const std::filesystem::path package = root / "qwen4flash";
        std::filesystem::create_directories(package / "draft");
        writeJson(package / "model.json",
                  R"({"version":1,"model":"Qwen3.8-Flash-Next","family":"Qwen3.8-Flash-Next","target_format":"gguf","vision_format":"none"})");
        writeJson(package / "config.json", targetConfig);
        writeJson(package / "draft" / "config.json", draftConfig);
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.target.arch == "qwen4exp",
                "Qwen3.8-Flash-Next target is not the qwen4exp layout");
        require(descriptor.target.capturedHiddenSize() == 10240 &&
                    descriptor.target.maskToken == 248077,
                "Qwen3.8-Flash-Next capture geometry differs");
        const auto &d = descriptor.draft;
        require(d.kind == DraftKind::DFlashTwo && d.layers == 3 &&
                    d.hiddenSize == 2560 && d.vocabularySize == 248320 &&
                    d.dynamicSize == 640 && d.qkvSize == 6144 &&
                    d.attentionSize == 4096 && d.intermediateSize == 5120 &&
                    d.selectorRank == 256 && d.kvHeads == 8 &&
                    d.attentionHeadDimension == 128 &&
                    d.rotaryTheta == 1'000'000.0F && d.blockSize == 8 &&
                    d.targetHiddenSize == 10240 &&
                    d.headCore == richengine::ops::DraftHeadCore::Q32K8D128 &&
                    d.contextCore ==
                        richengine::ops::DraftContextCore::Hidden2560 &&
                    d.queryRows() == 8 && d.proposalLimit() == 7,
                "Qwen3.8-Flash-Next DFlash2 layout differs from the config");
        require(descriptor.stateLayout.draft ==
                    richengine::model::DraftStateLayout{3, 8, 128, 2048},
                "Qwen3.8-Flash-Next draft state layout mismatch");
        require(descriptor.valid(),
                "Qwen3.8-Flash-Next descriptor is invalid");
    }
    {
        // A draft-less assembly keeps the Null layout: the n-gram predraft
        // still proposes.
        const std::filesystem::path package = root / "qwen4flash-nodraft";
        std::filesystem::create_directories(package);
        writeJson(package / "model.json",
                  R"({"version":1,"model":"Qwen3.8-Flash-Next","family":"Qwen3.8-Flash-Next","target_format":"gguf","vision_format":"none"})");
        writeJson(package / "config.json", targetConfig);
        const auto descriptor = richengine::model::inspectModelPackage(package);
        require(descriptor.draft.kind == DraftKind::Null,
                "draft-less Qwen3.8-Flash-Next draft is not the Null layout");
        require(descriptor.valid(),
                "draft-less Qwen3.8-Flash-Next descriptor is invalid");
    }
}

}  // namespace

int main(int argc, const char *argv[]) {
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: model_package_test <test.metallib> [models-root]\n";
        return 2;
    }
    try {
        testMiniCpm5MoeRegistration();
        testStartupCapabilities();
        MetalBackend backend(argv[1]);
        TempDirectory temporary;
        testWeightImages(backend, temporary.path());
        testGgufImageLayout(backend, temporary.path());
        testDSparkDescriptors(temporary.path() / "sources");
        testQwen4DraftDescriptors(temporary.path() / "sources");
        testSyntheticPackage(backend, temporary.path() / "package");
        if (argc == 3) {
            testRealPackageMetadata(argv[2]);
            validateRealPackage(backend, argv[2]);
        }
        std::cout << "PASS ModelPackage\n";
    } catch (const std::exception &error) {
        std::cerr << "FAIL: unexpected exception: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
