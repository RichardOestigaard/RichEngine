#include "model/RuntimeImpl.hpp"
#include "model/YarnRope.hpp"

namespace richengine::model {

  void Runtime::Impl::addRopeTables(CommandGraph &graph, MetalBuffer targetPositions,
                     uint32_t targetRows, MetalBuffer draftPositions,
                     uint32_t draftRows, MetalBuffer targetCos,
                     MetalBuffer targetSin, MetalBuffer draftCos,
                     MetalBuffer draftSin, MetalBuffer targetCosAlt,
                     MetalBuffer targetSinAlt,
                     uint32_t maximumRows) const {
    // A Null draft has no rotary pairs: its IF slot is unallocated, so the
    // draft side borrows the target's (it stays unwritten at 0 draft rows).
    const MetalBuffer draftIf =
        prefillArena->get(geometry.draftRotaryPairs()
                              ? PrefillTensor::DraftInverseFrequencies
                              : PrefillTensor::TargetInverseFrequencies);
    // YaRN's attention factor on the draft's tables: 1 for every draft
    // that declares no yarn rope_parameters.
    const float draftScale =
        yarnAttentionFactor(geometry.draft.ropeFactor,
                            geometry.draft.ropeOriginalMax,
                            geometry.draft.ropeMaxPosition);
    // The dual-geometry target's second target table: the same positions at
    // the alternate pairs and theta; its draft side stays unwritten. A
    // draft-only call (the tree path builds the target's tables later)
    // skips it — a 0/0 request is meaningless.
    if (targetCosAlt && targetRows) {
      ops::RoPE::addTables(
          graph, targetPositions, draftPositions,
          prefillArena->get(PrefillTensor::TargetInverseFrequencies2),
          draftIf,
          std::move(targetCosAlt), std::move(targetSinAlt), draftCos,
          draftSin,
          {targetRows, 0, geometry.target.altRotaryPairs,
           geometry.target.ropeAxes, geometry.draftRotaryPairs(), draftScale},
          maximumRows);
    }
    // A NoPE target (nemotron) leaves its rope tables unallocated: with a
    // rope-less draft there is nothing to build, and with a roped draft
    // the target's zero-dims side borrows the draft's slots — the kernel
    // writes nothing for it.
    if (!geometry.target.rotaryPairs) {
      if (!geometry.draftRotaryPairs())
        return;
      ops::RoPE::addTables(
          graph, std::move(targetPositions), std::move(draftPositions),
          draftIf, draftIf, draftCos, draftSin, std::move(draftCos),
          std::move(draftSin),
          {targetRows, draftRows, 0, geometry.target.ropeAxes,
           geometry.draftRotaryPairs(), draftScale},
          maximumRows);
      return;
    }
    ops::RoPE::addTables(
        graph, std::move(targetPositions), std::move(draftPositions),
        prefillArena->get(PrefillTensor::TargetInverseFrequencies),
        draftIf,
        std::move(targetCos), std::move(targetSin), std::move(draftCos),
        std::move(draftSin),
        {targetRows, draftRows, geometry.target.rotaryPairs,
         geometry.target.ropeAxes, geometry.draftRotaryPairs(), draftScale},
        maximumRows);
  }

  void Runtime::Impl::encodeBatchEmbedding(CommandGraph &graph, DecodeTensor tokens,
                            DecodeTensor output, uint32_t lanes,
                            uint32_t rowFactor, uint32_t rowStride) {
    if (!lanes || lanes * rowFactor > kLaneCount)
      throw std::invalid_argument("invalid embedding batch width");
    const uint32_t storage = lanes * rowFactor;
    const uint32_t rows = lanes * rowFactor * rowStride;
    targetModel.addEmbedding(graph, decodeArena->packed(tokens, storage),
                             decodeArena->packed(output, storage), rows);
  }

  // The draft input rows' gather: the draft's own embed_tokens when it
  // ships one (has_embed_tokens — a DSpark draft's trained mask row is
  // not the target table's), else the target's.
  void Runtime::Impl::encodeDraftInputEmbedding(CommandGraph &graph,
                            DecodeTensor tokens, DecodeTensor output,
                            uint32_t lanes, uint32_t rowFactor,
                            uint32_t rowStride) {
    const ops::EmbeddingWeights *own = nullptr;
    if (const auto *dspark = draftModel->asDSpark();
        dspark && dspark->weights().tokenEmbedding.outputSize)
      own = &dspark->weights().tokenEmbedding;
    if (const auto *dflash = draftModel->asDFlashV1();
        dflash && dflash->weights().tokenEmbedding.outputSize)
      own = &dflash->weights().tokenEmbedding;
    if (!own) {
      encodeBatchEmbedding(graph, tokens, output, lanes, rowFactor, rowStride);
      return;
    }
    if (!lanes || lanes * rowFactor > kLaneCount)
      throw std::invalid_argument("invalid embedding batch width");
    const uint32_t storage = lanes * rowFactor;
    const uint32_t rows = lanes * rowFactor * rowStride;
    ops::Embedding::add(graph, decodeArena->packed(tokens, storage), *own,
                        decodeArena->packed(output, storage), rows);
  }

  Runtime::Impl::PackedPrefillBatch
  Runtime::Impl::preparePackedPrefill(
      std::span<const ModelBatchItem> items,
      std::array<Request *, kLaneCount> &entries,
      uint32_t inputBank) {
    PackedPrefillBatch batch;
    uint32_t totalRows = 0;
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const ModelBatchItem &item = items[lane];
      Request &entry = request(item.requestId);
      if (item.tokenCount > kPrefillRows ||
          item.logicalPosition > entry.promptTokens ||
          item.tokenCount > entry.promptTokens - item.logicalPosition ||
          !entry.resident) {
        throw std::invalid_argument("invalid packed prefill item");
      }
      const LaneMetadata &metadata = states.metadata(entry.stateLane);
      // A chunk submitted ahead of its predecessor's consumption still has
      // the predecessor's rows unapplied: lengths advance only at consume.
      if (metadata.requestId != entry.id ||
          metadata.lengths.targetTokens + entry.prefillUnappliedRows !=
              item.logicalPosition) {
        throw std::logic_error("packed prefill state length is not exact");
      }
      if (item.logicalPosition == 0) {
        states.clearForColdStart(entry.stateLane);
        // Pending tape rows reset with the cold start: a braced block, or
        // the reset rides along every eye-checked non-cold item too.
        gdnPendingRows_[entry.stateLane] = 0;
      }
      if (item.tokenCount > kPrefillRows - totalRows) {
        throw std::invalid_argument("packed prefill exceeds actual-row budget");
      }
      entries[lane] = &entry;
      totalRows += item.tokenCount;
    }
    // Where the split's two-step commands break: the first step's rows of
    // this command (FfnSplit::firstStepRows), or the whole of one that runs
    // one step.
    const uint32_t firstRows =
        aneFfn ? aneFfn->firstStepRows(totalRows) : kPrefillRows;
    // The steps' sequences: an item straddling the first step's rows fills
    // it with a part and lands its rest — the second part — in the next
    // (PrefillArena::groupCell carries its lane's state between the parts).
    uint64_t queryOffsets[2] = {0, 0};
    uint64_t kvOffsets[2] = {0, 0};
    batch.steps.emplace_back();
    for (uint32_t lane = 0; lane < items.size(); ++lane) {
      const ModelBatchItem &item = items[lane];
      Request &entry = *entries[lane];
      uint32_t offset = 0;
      while (offset < item.tokenCount) {
        PackedPrefillStep &step = batch.steps.back();
        const uint32_t capacity =
            batch.steps.size() == 1 ? firstRows : kPrefillRows;
        if (step.rows == capacity) {
          batch.steps.emplace_back();
          continue;
        }
        const uint32_t take =
            std::min(capacity - step.rows, item.tokenCount - offset);
        ModelBatchItem part = item;
        part.logicalPosition += offset;
        part.tokenCount = take;
        part.inputTokens =
            item.inputTokens.subspan(offset, take);
        auto captures = activeDraftCaptures(entry, part);
        const uint32_t capturedRows = captureRows(captures);
        const uint32_t attentionStride =
            ((take + kTileRows - 1) / kTileRows) * kTileRows;
        const ChunkedPrefillParams chunk =
            chunkParams(part.logicalPosition, take, attentionStride,
                        part.pageTable);
        SynchronizedPageTables pageTables = synchronizedPageTable(entry, part);
        const uint32_t at = static_cast<uint32_t>(batch.steps.size() - 1);
        PackedPrefillSequence &sequence = step.sequences.emplace_back(
            PackedPrefillSequence{&entry, &item, std::move(part), lane,
                                  step.rows, attentionStride,
                                  queryOffsets[at], kvOffsets[at],
                                  step.capturedRows, chunk,
                                  std::move(pageTables.base),
                                  std::move(pageTables.window),
                                  std::move(captures), {}, {}});
        static const bool verifyDump2 = envFlag("RICHENGINE_VERIFY_DUMP2");
        if (verifyDump2)
          fprintf(stderr,
                  "dump2 prefill seq=%u id=%llu sl=%u tokens=%u pos=%llu "
                  "astride=%u qoff=%llu kvoff=%llu "
                  "chunk[c=%u t=%u s=%u pte=%u] pt=[",
                  lane, (unsigned long long)item.requestId, entry.stateLane,
                  take,
                  (unsigned long long)part.logicalPosition, attentionStride,
                  (unsigned long long)queryOffsets[at],
                  (unsigned long long)kvOffsets[at], chunk.committed_tokens,
                  chunk.chunk_tokens, chunk.chunk_stride,
                  chunk.page_table_entries);
        if (verifyDump2) {
          for (const auto pt : part.pageTable)
            fprintf(stderr, "%llx ", (unsigned long long)pt);
          fprintf(stderr, "]\n");
        }
        // qwen4exp's n-gram tails and QSA block records span the whole
        // prompt: the chunk's inputTokens alone lacks both.
        if (const auto *qwen4 =
                std::get_if<Qwen4ExpWeights>(&package.target)) {
          sequence.pleRowIds.resize(
              uint64_t{take} * qwen4->layout.pleHeads());
          if (part.requestTokens.size() < part.logicalPosition)
            throw std::invalid_argument(
                "prefill item lacks its request's tokens");
          qwen4ExpPleRows(*qwen4, part.logicalPosition, part.inputTokens,
                          part.requestTokens, sequence.pleRowIds.data());
          for (uint64_t last = part.logicalPosition;
               last < part.logicalPosition + take; ++last) {
            if (last % BLOCK_INDEXER_BLOCK != BLOCK_INDEXER_BLOCK - 1)
              continue;
            const uint64_t first = last - (BLOCK_INDEXER_BLOCK - 1);
            const std::array<uint32_t, 3> rotary =
                ropePosition(entry, first);
            sequence.qsaBlocks.push_back(
                {static_cast<uint32_t>(first),
                 {rotary[0], rotary[1], rotary[2]}});
          }
        }
        step.rows += take;
        step.capturedRows += capturedRows;
        batch.rows += take;
        batch.capturedRows += capturedRows;
        queryOffsets[at] += bytesFor<uint16_t>(
            uint64_t{geometry.target.attentionQueryHeads} * attentionStride *
            geometry.target.attentionHeadDimension);
        kvOffsets[at] += bytesFor<uint16_t>(
            uint64_t{geometry.target.attentionKvHeads} * attentionStride *
            geometry.target.attentionHeadDimension);
        offset += take;
      }
    }
    if (batch.steps.size() > geometry.prefillChunks)
      throw std::logic_error("packed prefill exceeds the command's steps");
    if (batch.steps.back().sequences.empty())
      throw std::invalid_argument("empty packed prefill step");
    for (uint32_t at = 0; at < batch.steps.size(); ++at)
      if (queryOffsets[at] >
              prefillArena->get(PrefillTensor::FullQueries).sizeBytes() ||
          kvOffsets[at] >
              prefillArena->get(PrefillTensor::ChunkKeys).sizeBytes()) {
        throw std::logic_error("packed prefill scratch geometry overflowed");
      }
    if (!batch.rows)
      throw std::logic_error("packed prefill scratch geometry overflowed");

    // The host's inputs of each step, into the step's own views of the
    // host-written tensors.
    for (uint32_t at = 0; at < batch.steps.size(); ++at) {
      const PackedPrefillStep &step = batch.steps[at];
      auto *input =
          contents<uint32_t>(prefillArena->get(PrefillTensor::InputTokens,
                                               at, inputBank),
                             "packed prefill input tokens");
      auto *targetPositions =
          contents<uint32_t>(prefillArena->get(PrefillTensor::TargetPositions,
                                               at, inputBank),
                             "target RoPE positions");
      auto *draftPositions =
          contents<uint32_t>(prefillArena->get(PrefillTensor::DraftPositions,
                                               at, inputBank),
                             "draft RoPE positions");
      for (const PackedPrefillSequence &sequence : step.sequences) {
        const ModelBatchItem &part = sequence.part;
        std::copy(part.inputTokens.begin(), part.inputTokens.end(),
                  input + sequence.rowBegin);
        for (uint32_t localRow = 0; localRow < part.tokenCount; ++localRow) {
          const uint32_t row = sequence.rowBegin + localRow;
          if (input[row] >= geometry.target.vocabularySize) {
            throw std::invalid_argument("prompt token is out of vocabulary");
          }
          const std::array<uint32_t, 3> rotary =
              ropePosition(*sequence.entry, part.logicalPosition + localRow);
          std::copy(rotary.begin(), rotary.end(), targetPositions + row * 3);
        }
        for (const DispatchDraftCaptureSpan &capture : sequence.captures) {
          for (uint32_t row = capture.absoluteBegin; row < capture.absoluteEnd;
               ++row) {
            const uint32_t compactRow = sequence.captureBegin +
                                        capture.compactDestinationRow + row -
                                        capture.absoluteBegin;
            draftPositions[compactRow] = row;
          }
        }
      }
    }
    return batch;
  }

} // namespace richengine::model
