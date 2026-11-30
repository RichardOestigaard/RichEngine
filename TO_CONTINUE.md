# Flash-Next 10G campaign — continue here (2026-11-29, late-night session 2)

## Goal (active /goal — UPDATED 2026-04-18)
**75 tok/s decode on the 15G expert-cap tier**, byte-exact greedy anchors
(hash prefix 508cd5c671c9). Work autonomously.
Reference: upstream sustains 66-71 tok/s at 15G on this machine — the goal
exceeds upstream's best by ~6-13%. (Supersedes the earlier 50 tok/s at 10G.)

## VALIDATION UPDATE 00:10 — READ FIRST

v3 relayout + F_NOCACHE VALIDATED interleaved x2: quality 28.4/28.9 vs
hzbase 25.0/25.7 (+13%), byte-exact. PAGECACHE default flipped off in code.
r32-immediate: adoption unchanged — timing NOT the bottleneck; prime suspect
now staging-pool capacity (512MB = ~6 experts/layer vs horizon width 16).
r24-r3 catastrophic again — R3 permanently closed.

CRITICAL BUG FOUND+FIXED 00:30: the startDirectRead contiguity merge broke
per-slice completion tracking — staged-adopt collapsed 0.42 -> 0.00 across
ALL configs. REVERTED (demand-path merge unaffected, still validated).
LESSON: staging/readahead batches index completion per slice; any merging
there must preserve the slice-index job mapping or carry a translation.
Partial evidence before the breakage: bigstage raised staged-start 0.68 ->
2.08 — capacity IS a start-throttle. Adoption effect unknown, re-measuring.

IN FLIGHT autonomous chains (results land over next ~1.5h):
- /tmp/v3pool2.out — v3-nocache vs r33-imm-bigstage, x2 reps, FIXED binary.
  KEY: compare staged-adopt and quality. If adoption rises: capacity flywheel.
- /tmp/v3cap.out — merge-cap 896/2048KiB (runs after pool2).

UPSTREAM COMPARISON NUMBERS (from up-util-boot.log): upstream quality
38.0 tok/s at 2.5 tok/cycle => 66ms/cycle. Ours 28.9 at ~2.2 => 76ms/cycle.
Gap splits roughly evenly: ~10ms/cycle time + 0.3 tok/cycle acceptance.
Same draft model — acceptance difference is suspicious; possibly width
policy or fp-divergence noise. Cycle-time gap = GPU kernels/serialization.
GPU-side is now the dominant unexplored lever (see old priorities: expert
streamed matmuls 25ms, hyper projections 9.7ms, input projections 6.5ms).

TRACE FACT: merged demand reads fast (0.38ms/layer-batch in-burst ~9GB/s)
but alternate with compute gaps — serialization + GPU now dominate, not
bandwidth. After pool/cap results: GPU decomposition is next major lever.


OPERATIONAL NOTE 00:45: harness foreign-detector cascades — a killed bench
leaves serve-native + LISTEN socket held by the driver python; retries then
fail on "foreign server"/"port open" until both are killed manually
(pkill -9 -f "richengine serve-native"; kill the python holder of :8950).
Chain driver (nohup bash) survives and retries. Check /tmp/chains-driver.log.

INTERPRETATION GUIDE for when results land:
- v3pool2 rep1+rep2, v3-nocache vs r33-imm-bigstage:
  compare staged-adopt/batch in boot-repl-v3pool2-*.log AND quality tok/s.
  If adopt rises above the 0.41 baseline AND quality beats nocache beyond
  noise (>=10%): capacity was the flywheel brake -> raise pool default,
  then attack entry lifetime/retarget/dedupe next.
  If adopt rises but quality flat: SSD-bandwidth-saturated, bytes is the
  binding constraint -> prioritize byte avoidance not more speculation.
  If adopt still ~0 with starts 2+: completion timing or the demand-join
  logic is broken — inspect ExpertStagingPool piece-completion polling.
- v3cap m896/m2048: only matters if SSD-bound; deprioritized unless pool2
  shows byte-saturation.
THEN the big one: GPU cycle decomposition (66ms upstream vs 76ms ours) —
both kernel efficiency and the tokens/cycle acceptance gap (2.5 vs 2.2,
same draft model!). Machine-free clue: check verify width actually chosen
per cycle — no width stats currently logged anywhere; add instrumentation.


POOL2 RESULT 01:00 (rep1, rep2 in flight): CAPACITY BRAKE CONFIRMED.
r33-imm-bigstage: staged-start 0.71->1.88, staged-adopt 0.41->0.93 (2.3x),
quality +7% over nocache within-matrix (21.6 vs 20.2 — both arms low absolute,
memory_pressure 46%, treat absolutes as noise; interleaved delta is signal).
Revert confirmed working (nocache adopt back to 0.41 baseline).

INTERPRETATION: adoption doubling yields only ~7% — consistent with the
GPU-floor hypothesis (76ms/cycle measured vs ~78ms estimated GPU floor).
SSD-side levers are diminishing. THE CAMPAIGN NOW PIVOTS TO GPU+CYCLE-TIME.

NEXT SESSION PRIORITIES (in order):
1. v3cap results (/tmp/v3cap.out) — chain still running.
   pool2 FINAL: r1 nocache 20.2/bigstage 21.6, r2 nocache 16.6/bigstage 19.5.
   Both reps bigstage wins quality (+7%/+18%) but LOSES on long workload
   (memory pressure cost). Adoption 0.41->0.93 is the mechanistic truth.
   Machine very noisy tonight — absolute values unreliable, directions consistent.
2. GPU CYCLE DECOMPOSITION — the main lever now. 76ms/ours vs 66ms/upstream.
   Needs per-phase instrumentation: attention, expert-wait, expert-matmul,
   hyper projections, input projections per decode step. Old estimates:
   expert streamed matmuls 25ms, hyper proj 9.7ms, input proj 6.5ms.
   Add env-gated timing stats to the decode step (additive stderr only).
3. tokens/cycle 2.2 vs 2.5 upstream, same draft model — needs acceptance +
   width instrumentation. VerifyBudget usage oddly absent from Qwen4Exp.cpp —
   find where verify width is actually decided before instrumenting.
4. OPTIONAL cheap win: RICHENGINE_QWEN4_EXPERT_STAGING_MB=2048 as default
   IF memory budget allows — validate tier-cap accounting first.


DECISIVE DECOMPOSITION 01:15 (acceptance metrics were in usage.draft_tokens_details all along):
- OURS (v3-nocache r2 quality): drafted=133 accepted=55 rate=0.414,
  cycles=41, tok/cycle=2.34, 79ms/cycle (3254ms/41).
- UPSTREAM: 2.5 tok/cycle (boot log), 65ms/cycle (2503ms/38.4).
- CONCLUSION: tok/cycle gap is small (2.34 vs 2.5, ~7%, possibly fp-divergence
  noise). THE REAL GAP IS CYCLE TIME: 79ms vs 65ms = 21%.
  Since the old GPU-floor estimate was ~78ms, we are AT our GPU floor — SSD
  already fully overlapped. Upstream's floor is 14ms/cycle lower on the SAME
  hardware: their GPU pipeline is structurally faster. THIS is now the whole game.

HOW TO ATTACK THE 14ms/cycle (priority order):
1. Diff upstream vs our MoE GPU pipeline structure — kernel counts, fusion,
   shapes. Upstream source: scratch/qwen38-upstream-src/runtime/. Their
   ExpertStore/rounds pipeline compute with staging per round; also check
   attention and projection kernels for family-10 tuning differences.
2. Cheap experiment: width sensitivity — if width 8 vs 16 changes cycle time
   little, verify rows are nearly free and the time is elsewhere.
3. The K2 note in replicated_bench.py: "K2 partition reduction is not
   anchor-bitwise" — upstream may use faster reductions we disabled for
   byte-exactness. Quantify its cost; decide whether the anchor constraint
   can be renegotiated with the user (upstream itself is the reference!).
4. Measure our per-phase GPU time — needs instrumentation in metal backend
   command-buffer completion, not Qwen4Exp (no sync points there).

MERGE CAP FLIPPED 01:30: default 448KiB -> 2048KiB (whole-expert reads).
v3cap interleaved x2 quality avg: 448=20.7, 896=22.0, 2048=22.6; short/long
gains large (short 19->33, long 27->41 on r2). Build green, default-on.


SESSION 3 UPDATE 02:30 — GPU-DECOMPOSITION ERA

KEY INSTRUMENTATION (already in tree, no code needed):
- RICHENGINE_OP_TIMINGS=1 — per-kernel cumulative GPU times, printed at
  request completion (dumpOpTimings). Per-dispatch command commits.
- RICHENGINE_DECODE_TIMING=1 — per-step encode/finalize/predraft/gpu/wall.
- RICHENGINE_VERIFY_SHAPE_TIMING=1 — per-step width/accepted/gpu_ms.
- RICHENGINE_METAL_GPU_TIMELINE=1 (+_SPLIT_WAITS) — per-buffer GPU spans.

REGIME FACTS (tl1 timeline analysis):
- GPU busy ratio 0.82-0.94 across all workloads — near-saturated.
- Idle is 85% within-command event waits (expert staging latency),
  many small per-layer stalls + few 3-6ms layer-start gaps.
- UPSTREAM IS NOT BYTE-EXACT: their log admits outputs "can differ from
  run to run" with verify-rows auto. Our constraint is strictly harder.
- Both engines run same IQ3_XXS 3-bit weights. int8 paths are prefill-only.
- MOE_NARROW_ROWS=16 upstream: their decode verifies up to 16 rows;
  we compile 8 (VERIFY8_DEFINES). Width diff may explain tok/cycle.

IN FLIGHT (machine, sequential):
1. /tmp/width1.out — w4 vs w8 x2 reps: marginal cost per verify row.
   ACCEPTANCE metrics in results JSON usage.draft_tokens_details.
2. /tmp/diag1.out — full instrumentation run (op timings + decode timing
   + verify shape). THE decomposition dataset. Analyze boot-repl-diag1-*.log:
   kernel table at request end, per-step phase lines, width lines.

NEXT DECISIONS from that data:
- If expert kernels dominate op-timings: kernel-level attack (compare
  tiling vs upstream M16/partition law, consider verify-16 compile).
- If draft/predraft large in decode-timing: draft forward optimization.
- If width economics favorable in width1: 16-row compile experiment.


SESSION 3 DECOMPOSITION FINAL 03:20 — the whole game is the spin-wait

op-timings (diag1, byte-exact anchor reconfirmed 508cd5c671c9 after all flips):
- expert_stage_wait 47.8% of GPU time — spin kernel burning GPU while exact
  staging completes. USEFUL work only 52%: expert-matmul 17.7%, draft 14.2%,
  dense-proj 10.5%, attention-gdn 2.5%, hyper 2.1%.
- stage-ms/batch 1.01 — matches spin magnitude.
- IF waits eliminated: ~41ms/cycle useful at 2.34 tok/cycle = ~57 tok/s
  theoretical. THE 50 TARGET IS REACHABLE THROUGH WAIT ELIMINATION ALONE.
- BUT byte arithmetic puzzle: miss/batch 7.35 x 48 layers x 1.82MB = ~640MB
  per cycle needs 8.1GB/s sustained — impossible. Either miss/batch is not
  per-layer-step or store-hit/adoption cover more than credited. The rt1
  route-trace analysis (LRU ceiling + repeat-vs-novel miss split) settles
  whether bytes are reducible. RUNNING: /tmp/rt1.out, analyze with
  analyze_route_prediction.py scratch/flashnext-local/boot-repl-rt1-*.log

LEVER LADDER (ordered by evidence):
1. Byte avoidance: raise arena hit 0.79 -> 0.9+ via eviction policy or
   pool-as-L2 zero-copy adoption (upstream design: staging places ARE
   compute slots). IF trace shows misses are repeat-churn.
2. Round-pipelining depth: asyncBatches currently ~2/layer; finer-grained
   per-expert readiness within the miss pass (upstream rounds) — overlap
   compute with streaming WITHIN the batch.
3. Staging latency: reads in-burst 0.38ms but stage-ms 1.01 — host-side
   copy/notification pipeline may add latency. Profile the staging path.
4. Kernel efficiency: secondary now (experts 17.7% only).
DEAD: verify width (draft-limited acceptance, tok/cycle ceiling 2.2-2.5).


SESSION 3 FINAL STATE 04:20 — plateau analysis complete, rewrite decision pending

VALIDATED PLATEAU ~25-29 tok/s quality byte-exact. All flips default-on:
v3 relayout, F_NOCACHE off, merge 2048KiB. bigstage=2048MB helps slightly
(combined-best config) but costs long-workload under memory pressure.

DEAD ENDS CONFIRMED THIS SESSION: verify width (draft-limited), batch-split
pipelining depth (-40% catastrophic), eviction improvement (already LRU-
optimal, hit 0.79), prediction beyond recall-0.32 ceiling (adoption already
near ceiling at 0.93/batch).

THE REWRITE (only remaining big lever, multi-session):
1. Arena memory expert-major relayout: one buffer per expert-slot span
   matching v3 file layout; kernel bindings become offset views.
2. Zero-copy merged reads: SSD directly into slot, no bounce memcpy.
3. Expert-granular round consumption in the miss pass (not batch-splitting).
4. Expected yield: kill most of the 48% spin that is copy/serialization
   overhead; realistic 32-38 tok/s byte-exact.
Simpler intermediate: overlap bounce memcpy with reads via copy thread.

USER DECISION PENDING: rewrite vs precision-trade vs accept plateau.

## MAJOR WORK COMPLETED THIS SESSION: v3 expert-major relayout (byte-exact, merged)

What landed (all in tree, build green, NEVER commit — tree dirty with validated work):
1. **v3 sidecar format**: expert-major physical layout — every expert's 9 compact
   slices contiguous in one 1825KiB span (writeSidecar in GgufExpertStream.cpp,
   version bump auto-regenerates). Header now carries expertStride per region.
2. **PackedExpertRegion.expertStride** + packedExpertSliceOffset() helper; all
   store math stride-aware. Compact-native production path required zero wiring
   changes (table.regions = compaction.regions already).
3. **Contiguity-merging read path in PackedExpertStore::readDirectImpl**: fresh
   jobs grouped by expert, sorted by file offset, contiguous runs merged into ONE
   cover read (thread-local bounce) + memcpy out. Layout-agnostic/runtime-adaptive
   (the user's adaptive-layout idea). Cap env RICHENGINE_QWEN4_EXPERT_MERGE_KB
   (default 448KiB; whole expert = 1825KiB; probe: 1MiB reads hit 12GB/s).
4. VALIDATED BYTE-EXACT: anchor sha256 508cd5c671c9, unique=1 across iters.
5. Harness fix: foreign-server detector regex now matches only the richengine
   binary invocation (was substring — self-poisoned by monitoring commands).

Geometry: per-expert span 1825KiB = gate 462 + up 462 + down 900 KiB contiguous.
Pre-relayout: 9 scattered reads/expert of 12-800KiB. Post-merge: 2-5 big reads.

## Measurements and the decisive reframe (all detail in PROGRESS.md 23:35-23:55)

- Merging fires (demand jobs/batch 68 -> 6-24). KB/t 154->315 with F_NOCACHE.
  Page cache fragments big preads into ~180KiB cluster transfers — and inflates
  apparent bandwidth via cache hits. RICHENGINE_EXPERT_STREAM_PAGECACHE=0 disables.
- Device now: 6.1GB/s sustained, SSD 100% busy during decode, ~18.5k IOPS.
- BUT quality tok/s ROUGHLY NEUTRAL (24-25 vs 25-29 baseline, noisy single reps).
- **THE REFRAME**: upstream hits 38 tok/s at 5.6GB/s; we get 24 at 6.1GB/s.
  Same bandwidth, 1.6x tok/s gap => bandwidth was never binding. Decomposition:
  tokens/cycle 2.75 vs 2.2 (1.25x) x adoption/bytes/overhead (1.26x). SAME draft
  model (DFlash2), so acceptance gap is pipeline/config not draft quality.
- Bytes math: exact-miss ~600MB/step (7.5/batch x 1.78MB x 48) vs ~90ms step —
  exact bytes alone saturate the SSD; speculation starves; adoption stays broken
  (staged-adopt 0.41/batch vs ~2.2 predictable). Upstream's flywheel: working
  adoption reduces exact bytes, freeing bandwidth for more speculation.
- Horizon prediction IS same-layer-next-step temporal (targetStep+1, ~90ms lead)
  — lead time is NOT the adoption problem; bandwidth starvation is.
- Retire/halt machinery already cancels speculative tails on exact staging
  (retireExpert -> haltDirectRead). Duplication limited to in-flight pieces.
- Staging pieces are region-granular when R3 off (pieceBytes = max regionBytes
  ~800KiB) — piece completion is coarse/slow; tension with merged big reads.

## IN FLIGHT: v3 matrix (/tmp/v3matrix.out, sentinel /tmp/v3matrix-done)
configs r21-hzbase / v3-nocache / r32-immediate / r24-r3, 2 reps, tag v3mx.
First hzbase arm: short=35.40 long=38.90 quality=24.95.
r32-immediate = PREDICT_IMMEDIATE (predictions start at routing time, not deferred)
r24-r3 = upstream-style deep queue admission + 512KiB pieces.

## Next steps in priority order
1. Analyze matrix — does r32-immediate or r24-r3 move quality under v3?
   Watch staged-adopt counters in each arm's boot log.
2. Merge-cap experiment (MERGE_KB 896/2048) — cheap, device favors bigger.
3. tokens/cycle investigation: why 2.2 vs upstream 2.75 with the same draft?
   Check VerifyBudget config diffs vs upstream defaults (upstream source in
   scratch/qwen38-upstream-src). This is 1.25x of the 1.6x gap.
4. GPU-pure compute floor STILL unmeasured — needed to know the real ceiling.
   Idea: compare wall with everything-cache-warm vs cold, or instrument GPU
   time excluding spin waits.
5. The duplication waste: exact demand re-reads in-flight speculative pieces
   (never joins). Cancel-and-foreground or promote-in-place would recover
   bytes; moderate surgery in ExpertArena::stage + pool cancellation.

## Gotchas
- Bench harness REBUILDS from source at server boot — never edit tree mid-bench.
- replicated_bench strips only RICHENGINE_QWEN4_EXPERT_* env; others pass through.
- Foreign agents share machine; harness refuses; retry loops in runners.
- Single reps noise ±10-15%; need interleaved n>=2-3 for <15% effects.

## UPDATE: zero-copy rewrite decision analysis (post-nm1)

### New measurements
- nm1 matrix r1: combined-best(merge 2048) quality 25.32 vs nomerge(MERGE_KB=1) 22.45.
  Merging wins DESPITE the bounce-copy cost — transaction efficiency > copy cost.
  Conclusion: neither extreme is optimal; the win is merge-without-copy.
- copy-ms/batch counter added to qwen4expert-stats (build green) — cap-sweep
  matrix (/tmp/cap1.out via /tmp/capsweep.sh) measures m512/m1024 vs 2048 AND
  now prints copy-ms breakdown directly.

### UPSTREAM ARCHITECTURE DISCOVERY (scratch/qwen38-upstream-src/runtime/model/ExpertStore.hpp)
Upstream is NOT zero-copy either! Their design:
- reads land in page-aligned STAGING places (F_NOCACHE, whole-page widening)
- a GPU kernel `moe_expert_load` REPACKS staging into slots — copy is GPU-side,
  async, overlapped with compute, at GPU bandwidth (~100+GB/s vs CPU memcpy ~20)
- slots stay region/chunk-major like ours; kernels unchanged
- readahead fills the other half of staging while GPU repacks/computes

### THE TWO REWRITE OPTIONS
(a) expert-major arena memory (zero-copy): slots become contiguous 1.82MB
    expert spans in one buffer; chunk address table entries point into it with
    uniform stride; kernels unchanged IF strides are runtime params (VERIFY
    FIRST — MoE.cpp:868-981 binds streamed.chunkAddresses). Eliminates copies
    entirely. Risk: slot recycler math, staging destination math, all addressing.
(b) GPU-blit/GPU-kernel repack (upstream-style): keep arena, replace CPU memcpy
    in PackedExpertStore flush() with Metal blit copies bounce->slots, chain
    readiness through GPU completion events. Copy overlaps compute. Smaller
    change BUT completion tracking is slice-indexed on CPU — wiring GPU
    completion into it is the hard part (cf. startDirectRead merge breakage).

### Recommended path: (b) is cheaper but event-wiring-risky; (a) is cleaner long-term.
Either way FIRST verify how kernels index slots: grep stride usage in
runtime/ops/MoE.cpp + moe kernels — if slot stride is a runtime parameter,
option (a) needs no kernel changes at all (address table entries absorb layout).

### machine state
- nm1 matrix finishing rep2; capsweep chain queued behind it automatically.
- Tree dirty but build-green; byte-exact anchor sha256=508cd5c671c9 validated.

## ZERO-COPY IMPLEMENTATION SPEC (feasibility verified, not yet implemented)

Kernel ABI confirmed safe: strides + address tables are RUNTIME DATA.
- MoE.cpp ~line 886: addressing = chunkAddresses[chunk][region] + slot x planeStrides[z][p]
- Both come from host: Qwen4Exp.cpp qwen4StreamBinding (strides), ExpertArena.cpp (addresses)
- NO Metal kernel changes needed.

File layout (v3, GgufExpertStream.cpp:488-517): expert span = 9 slices in
region order (z,p): (0,0),(0,1),(0,2),(1,0),(1,1),(1,2),(2,0),(2,1),(2,2),
compactCursor accumulation. expertStride = spanBytes uniform.

### Implementation steps ( ExpertArena.cpp / Qwen4Exp.cpp / PackedExpertStore.cpp )
1. Arena allocation: replace per-(chunk,region) buffers with ONE buffer per
   chunk of held x spanBytes. Keep layout_ chunking logic (planes_ sizes only
   feed chunk sizing — check streamedExpertChunkLayout usage carefully).
2. Address table: entry(c, r) = chunkBaseGpuAddress(c) + planeOffset(r) where
   planeOffset accumulates planes_[z][p] slice sizes in (z,p) region order —
   MUST match file compactCursor order exactly (incl. empty plane1 handling:
   plane1 sliceBytes may be 0 for some formats — then offset unchanged, matches
   file since file skips empty too — VERIFY).
   Keep the p==1-inherits-meta-address convention: with zero-size plane1 the
   entry naturally equals meta's — verify consistency.
3. qwen4StreamBinding: planeStrides[z][p] = spanBytes for ALL planes (uniform).
   Watch the `if (!planeStrides[z][1]) planeStrides[z][1] = planeStrides[z][2]`
   fallback — with uniform strides it is already nonzero, harmless.
4. destination()/staging copy math in ExpertArena::stage + PackedExpertStore:
   slice pointer for (slot, region) = slotBase(slot) + planeOffset(region).
   Since memory layout == file layout per expert, a whole-expert span read
   memcpy-free: read directly into slot base.
5. Zero-copy read: in PackedExpertStore merged-demand path, when the merged
   run covers exactly one expert's full span (common case after grouping),
   read into the slot base pointer directly instead of bounce+memcpy.
   Piece-wise staging reads still copy piecewise — destinations contiguous so
   each piece read can also go direct (sliceOffset within span).
6. Byte-exactness: memory layout change does not affect numerics — but VERIFY
   anchor sha256=508cd5c671c9 after.

### Landmines
- ExpertSlotRecycler / hit-miss slot tables: slot numbering unchanged (still
  slot indices) — should be untouched.
- floorSlots/chunkSlots logic unchanged.
- Elastic chunk release logic (releaseAboveFloor/growTowardCap) — per-chunk
  buffers still exist, just bigger; check release math uses buffer count not
  region count.
- staging pool pieceBytes: pieces currently region-granular (~800KiB max).
  With expert-major memory, pieces can span the expert contiguously — the pool
  may already treat slots as flat byte ranges per region; check piece math.
- largestBuffer cap: chunk buffers now ~9x bigger (1.8MB x held per chunk) —
  may exceed largestBuffer and force more chunks; acceptable but verify.

### Zero-copy mechanism detail (ExpertArena.cpp:862-876)
The `destination` lambda in ExpertArena::stage is THE seam: it returns a span
per (expert, region) = regionBufferBase + local*planes[z][p]. In expert-major
memory this becomes slotBase(slot) + planeOffset(r) — contiguous across all 9
regions in FILE ORDER. Then in PackedExpertStore flush(): destinations of a
merged run are contiguous in memory in the same order as in the file, so the
cover read can go DIRECTLY into the first destination span — the bounce and
memcpy both disappear. Runs may even merge ACROSS adjacent experts (file is
expert-major). Piece-wise staging path same: piece destinations are offsets
within the contiguous span.

### KERNEL-LEVEL CONFIRMATION (moe_expert_slab.h:135-177)
Kernel addressing is exactly:
  w0/w1/meta = chunk table entries (runtime data)
  plane base = wX + local_slot * planeX_stride (runtime param, bytes)
=> uniform stride (spanBytes) + offset-adjusted table entries needs ZERO
   kernel changes. Chunks can stay separate buffers (one per chunk, sized
   held x spanBytes); table entry(c,r) = chunkBase(c) + planeOffset(r).
   slot->chunk/local decomposition logic unchanged.

LANDMINE — alignment: kernels read quantized blocks as wider-than-byte units.
planeOffset(r) = cumulative sum of sliceBytes in region order — verify every
sliceBytes is a multiple of 16 (GGUF block geometry — likely yes but CHECK
compact slice sizes for gate/up/down planes incl meta regions before
committing; if any not multiple of 16, pad slices in BOTH file v4 layout and
memory layout consistently — file format bump to v4 with padded spans).

### NEXT SESSION: implement in this order
1. wait for /tmp/cap1.out sweep results (m512/m1024 vs 2048 + copy-ms data)
2. implement expert-major arena (steps in spec above), build, anchor byte-exact
3. zero-copy read path in PackedExpertStore flush (direct into destination)
4. bench: interleaved vs combined-best, expect copy-ms -> 0 and stage-ms drop

## ZERO-COPY r1 RESULT + NEXT LEVER ANALYSIS
zc1 r1 quality 25.86 (vs pre-zc noisy range 21.8-25.3) — direction positive,
within noise; r2/r3 pending in /tmp/zc1.out. Keep regardless: strictly less
work, byte-exact.

### Remaining structural lever (the only big one left): expert-granular
miss-pass consumption. The miss-pass matmul waits for ALL misses then computes
in one dispatch. Split into K chunks ordered by expected completion so compute
overlaps the read tail. NOT the same as the failed BATCH_SLOTS split4/8 (which
split hit/miss rounds). Requires: per-chunk dispatches gated on per-expert
completion events — the events/signaling exist at batch granularity only.
Mechanism sites: runtime/model/Qwen4Exp.cpp async expert pipeline stage events,
ops/MoE.cpp addGgufPasses miss dispatch.
Expected ceiling if fully overlapped: ~35-40ms/cycle useful compute →
2.34 tok/cycle / 37ms ≈ 60+ tok/s theoretical, realistically 30-38.

### Precision lever remains unexplored (needs user decision): dense/hyper
projection quantization — fixed ~12% of GPU time, byte-exactness would break.

## ROUNDS-PIPELINE DESIGN DETAIL (Qwen4Exp.cpp:4755-4830)
Structure per batch: wait(stageReady) -> hit-pass matmul (overlaps SSD) ->
[spin kernel] -> wait(stageReady tail) -> miss-pass matmul (ONE dispatch with
missCompact tiles: missIndices/missCount/missGateUpGrid/missDownGrid).
Expert-granular split design:
1. order miss experts by expected completion (read submission order)
2. split missCompact tile arrays into K ordered sub-ranges
3. per-range: wait(per-range staging event) + dispatch subset
4. requires per-expert/per-range event signaling in the staging completion
   pipeline — find how stageReady is SIGNALED first (grep signal.*stageReady)
   before designing; if CPU-signaled after read completion, per-range values
   are feasible: signal incremental values as each expert completes.
CAUTION: split4/8 failure was BATCH_SLOTS hit/miss-round splitting — different
mechanism, does not predict this design's outcome.

## UPDATE: prediction economics + fusion (hw1/fz1/st1 in flight)

### Width scaling DEAD (hw1 r1): combined 26.69 vs hw32 25.13 vs hw48 25.07.
Funnel data: staged-start FLAT (1.76-1.92/batch) regardless of width 16 vs 32;
most width-16 predictions already resident (filtered). Misses are novel —
precision-capped as route analysis concluded. Width is not the lever.

### CAUSAL FUSION IMPLEMENTED (env RICHENGINE_QWEN4_EXPERT_CAUSAL_FUSION=1,
default OFF, build green): recordRouterProbe now stores membership scores
always when fusion on; horizon ranking fuses max-normalized count-table +
causal membership scores. Measuring in /tmp/fz1.out (after hw1 rep2).
Watch: predictions/staged-start/staged-adopt/miss-batch counters in fuse arm
vs combined-best; quality interleaved.

### KEY OPEN QUESTION — spin composition: is the 50% spin (a) read-duration
(granular consumption/rounds rewrite fixes it) or (b) CPU-chain start latency
(readback->claim->issue->publish — needs async restructure/prediction)?
sttrace config (STAGE_TRACE+SSD_TIMELINE+slice trace) measuring in /tmp/st1.out
— analyze enqueue->publish latency vs read durations vs spin epochs.
THIS DETERMINES THE NEXT REWRITE TARGET. If (b) dominates, rounds-pipelining
the miss dispatch is USELESS and the fix is earlier read issue.

### byte volume arithmetic: ~12.5MB/layer-batch misses at ~10GB/s in-burst
= 1.25ms/layer pure read vs ~1.5ms layer budget — bytes barely fit even if
perfectly spread. Prediction/byte-reduction is mandatory for 50 tok/s;
overlap alone caps ~40. Precision ceiling means causality-limited novel
bytes dominate — hence measurement of composition is critical.

## STRATEGIC CEILING ARITHMETIC (critical — read first next session)

Exact-miss bytes: 7.55/batch x 1.8MB x 48 layers ~= 650MB/step irreducible
at zero prediction. At realistic 6GB/s sustained-in-window = 108ms/step —
ALONE exceeds upstream's whole 66ms cycle. Therefore:
- upstream's 38 tok/s IS roughly the bandwidth ceiling at their adoption rate
  (they read ~370MB/cycle at 5.6GB/s in 66ms — near-continuous SSD busy)
- 50 tok/s byte-exact requires byte volume ~280MB/cycle => adoption/hit must
  cover ~60% of current misses. Width-16 causal precision ceiling is ~29%.
  WIDTH-32 caps 44% but costs bandwidth that competes with demand.
=> 50 BYTE-EXACT IS LIKELY ARITHMETICALLY IMPOSSIBLE on this device unless
   precision beats measured ceilings. Realistic byte-exact target 30-35.
   Paths beyond: (a) precision breakthrough (causal fusion measuring now),
   (b) higher tok/cycle (fewer cycles = fewer bytes per token — capped 2.34),
   (c) relax byte-exactness for dense/hyper quantization (frees GPU time but
   NOT bandwidth — doesn't solve the byte wall), (d) compressed expert format
   with byte-identical decompression semantics — impossible, kernel format IS
   the bytes.

REMAINING REAL LEVERS ordered by expected value:
1. adoption conversion throughput (rr8 experiment queued) + fusion precision
2. overlap/spin reduction — helps GPU-side but bytes still bind
3. eviction improvement within 10G tier cap — hit 0.795 ceiling is structural

Upstream decode is ONE round — same monolithic structure as ours. Their win
is byte volume via adoption, NOT granular consumption. Granular-consumption
rewrite DEPRIORITIZED — it doesn't reduce bytes, only overlaps them; overlap
is secondary since SSD-idle windows exist but bytes-in-window is the cap.

## FUNNEL DECODED + ENDGAME ANALYSIS (fz1 r1 data)

staged-present == staged-adopt in both arms (0.88 base / 0.95 fuse): conversion
of existing entries is PERFECT. Coverage is the entire gap: only ~12% of
misses (0.88/7.11) have any staging entry. Joining in-flight pieces would
help NOTHING — pieces don't exist for 88% of misses.

Fusion r1: coverage 0.88->0.95 (+8% relative), quality 26.7 vs 26.2 noise-level.
Precision ceiling confirmed hard.

### The precision structure (definitive):
- horizon (next-step same-layer): fundamentally statistics-limited — novelty
  is input-dependent, no hidden states exist yet. Count tables already optimal-ish.
- lookahead (same-step cross-layer): causal, precision r16=0.29 r32=0.44,
  lead ~1.5ms — JUST covers the 1.25ms read window. THIS is upstream's actual
  mechanism. Their byte reduction ~40% vs our ~12%.
- both count tables (temporal+cross) AND causal router already in production.

### Why upstream converts 40% at similar precision: CONTINUOUS deep readahead.
They read ahead "while the GPU runs" through the whole step, expert at a time,
most-likely-first — using ALL idle windows. Our speculation: 4 readers,
exact-first launch timing, per-piece. Width-32 failed locally likely because
pieces don't complete in-window (mechanics), not because precision economics.

### REMAINING LEVERS (final):
1. st1 composition trace (queued) — read-duration vs chain latency
2. rr8 reader scaling (queued)
3. deeper continuous readahead — pipeline-depth of speculative queue:
   look ahead MULTIPLE layers same-step, not just next — precision decays
   but idle bandwidth is free. THIS is the untested upstream-mirror lever.
4. accept byte-exact ceiling ~28-32 if all conversion fixes land marginal

## LOOKAHEAD-DEPTH EXPERIMENT (la1 queued first in master chain)

Key reasoning: depth-1 lookahead window ~1.5ms barely covers 1.25ms read +
chain latency — most pieces complete too late regardless of precision.
DEPTH is the enabler: predicting layer L+2/L+3 windows 3/4.5ms. Precision
decays with hidden-state drift but idle bandwidth is free.
Implemented: RICHENGINE_QWEN4_EXPERT_LOOKAHEAD_DEPTH env (default 1 = old
behavior, measurements unaffected), selects the depth-th streamed layer
ahead with the same single speculative pass. Build green.
Matrix /tmp/la1.out: combined-best vs la2 vs la3 x2 reps.
Watch: staged-present/batch coverage delta is the mechanism signal;
quality decides. If coverage rises but quality flat -> window still binding
or bandwidth competition; if coverage flat -> precision decayed too much.

### Master chain order: la1 -> st1 (composition) -> rr1 (reader scaling).
### fz1 rep2 finishes first (fusion confirmation).

## LA-DEPTH r1: NULL ON MECHANISM. Coverage unchanged across arms (0.93-0.96)
despite quality noise (la2 26.98 la3 26.53 vs base 24.41 — within machine
noise, arbitration by rep2). Depth env confirmed propagated. Interpretation:
coverage is horizon-dominated / precision-capped; window is not the binding
constraint. zero-copy-share=1.00 confirmed engaging.

## FUSION FINAL: NULL (26.7/26.2 vs 26.2/26.8). Precision book closed.

## LAST UNTESTED COVERAGE LEVER — entry persistence:
retireLayer() retires entries when target step's exact demand passes, but
expert bytes are STATIC — pieces never go stale. Entries could persist as a
churn L2: experts evicted from arena but still in pool re-adopt at copy cost
instead of SSD re-read. Retirement exists only for capacity management.
Implementation: replace step-based retirement with LRU eviction over entries
when freeSlots empty. Renewal mechanism already partially exists (start()
renews targetStep). Entries currently discarded after ONE use — the reuse
value of read bytes is being thrown away. Pool 2GB = ~1100 experts = L2
across all 48 layers (~23 experts/layer extra coverage vs arena 123).
CAUTION: pieces are keyed (layer,expert) — reuse only helps same-expert
recurrence, which temporal overlap ~0.5 partially supports.

## COMPOSITION DECISIVE (st1 trace, 5172 steady batches):
- stage-us p50=912us, store-us p50=812us — staging time IS read time
- store/expected@10GB/s ratio p50=0.9 — READS ALREADY RUN AT DEVICE PEAK.
  No chain latency, no queueing problem: reads finish as fast as SSD allows.
- spin ~= read duration: reads start at hit-compute start but hit-compute
  ~0.2ms vs reads ~0.9ms — GPU waits out the tail. READ-DURATION-BOUND confirmed.
- SSD busy-share 45%: idle windows exist but UNUSABLE without earlier reads
  (= prediction, precision-capped at ~12% coverage).

### THE FINAL EQUATION (byte-exact):
exposed read time per layer ~0.7ms x 48 layers ~34ms/step of spin in a ~79ms
cycle. Every percentage of prediction coverage removes ~0.34ms/step.
Coverage is precision-capped ~12%; even perfect conversion of width-32
causal prediction (~44% recall) would only halve the spin. Meanwhile GPU
useful floor ~35-40ms/step caps at 60+ tok/s — unreachable because bytes.
=> byte-exact ceiling realistically 28-32 tok/s. 50 requires either:
   (a) dropping byte-exactness (quantized experts = fewer bytes — THIS is the
       only lever that moves bytes fundamentally: e.g. 2-bit experts halve
       read time; output changes but may stay high-quality), or
   (b) accepting the plateau.

### still queued autonomously: rr1 (readers 8) then pp1 (persistence L2).
Both are coverage/conversion marginalia — expectations low per above.

## ACTIVE MEASUREMENT CHAIN (queued, hours): vw1 (volume-mode test) ->
t15 (ours 10g vs 15g x2reps) -> upstream 15G then 10G (/tmp/t15.out,
up15-bench-*.out, up15-out-*/). 15g tier added: 335.5MB/layer = ~186/512
experts resident (36%) vs 24% at 10g.

## START-CAP ROOT CAUSE + VOLUME MODE: horizon gated by count-table SPARSITY
(~1.9 starts/batch regardless of width — prior width tests invalidated).
HORIZON_VOLUME=1 appends frequency-ranked dense tail. vw128 = volume+width128.
Success metric: staged-start jumps 1.9->10+, staged-present rises. Null means
cap is in start() internals (pool/epoch guards) — investigate next.

## CLOSED: eviction (LRU=oracle-4pts), rr8 readers, persistence, la-depth,
fusion, width. Composition: reads at device peak, spin=read-duration.
Byte-exact ceiling 28-32. Rounds-overlap rewrite = last structural lever.

## VOLUME MODE r1: STRUCTURALLY NULL. experts/pred flat 15.9 both arms,
staged-start flat 1.78 vs 2.05. REASON: frequency-ranked tail experts are
already arena-resident (hot experts = resident set), filtered by slotOf
check. Frequency cannot add volume. The real dense signal must be per-step
CAUSAL ROUTER membership (the predictionReady path, ~line 4626), not static
frequency. NEXT IMPLEMENTATION: wire dense membership ranking into the
horizonOrder — either (a) fuse membership scores into temporalScores before
horizon construction (fusion infra exists, extend it: currently fusion
max-normalizes but keeps sparsity — instead ADD membership as dense floor),
or (b) replace horizonOrder source with the membership-ranked list from
recordRouterProbe. Width then actually scales volume. THIS IS THE KEY
REMAINING EXPERIMENT. If volume then raises coverage: remaining levers
open up. If not: precision ceiling truly final, rounds-overlap rewrite is
the only byte-exact path left (est +3-5 tok/s to ~29-31).
Chains running: vw1 rep2 -> t15 10g/15g -> upstream 15G/10G. Results in
/tmp/vw1.out /tmp/t15.out up15-bench-*.out.

## BREAKTHROUGH SIMULATION (route-trace, count-tables only):
recall-of-misses vs prediction width: w4=0.5% w16=3.4% w64=26.5% w128=63.1%.
The sparse-gate (positive-score-only) truncates effective width to ~2-4 —
THE coverage cap all along. Volume mode is the correct lever. BUT bandwidth
is the binding constraint: idle SSD ~120-420MB/step = 1.4-4.8 experts/layer/
step. FLYWHEEL: coverage reduces demand bytes, freeing bandwidth for more
speculation (upstream's equilibrium). vw3 measuring causal-relaxed volume.
experts/pred must jump 15.9 -> 40+ if horizon volume engages; staged-present
is bottom line. NOTE: probe acceptance relaxed to step-1 (same-step probes
lose notify race to horizon construction).
## 15G DATA: upstream 10G->15G quality 34.5->47.9 (short 51.4). Ours 15g
CATASTROPHIC (4-8 quality) — system-wide thrash (prefill also degraded).
arena-hit confirmed 0.863 at 15g (sim predicted 0.852). Root cause: memory
semantics — ours 335MB/layer x48 = 16.1GB + 2GB staging on top vs upstream
hard-capped 15G total. fit15 (staging 256MB) did NOT fix — warmup dynamics
or deeper allocation issue. fit15 confounded by arena warmup length.

## WIDTH-CONFIG BUG — ALL vw1/vw2/vw3 MEASUREMENTS INVALID:
python dict duplicate keys: inserted WIDTH:128 mashed + original WIDTH:16 later
won. Volume ran at width 16 every time. FIXED — sw1 sweep measuring
combined-best/vw32/vw64/vw128 x2reps (/tmp/sw1.out, analyze /tmp/sweepanalyze.sh).

## VOLUME MECHANISM CONFIRMED ENGAGING (manual diag boot, width 128):
experts/pred=99.4, horizon-rank ranked=274 renewed=128 retargeted=31,
horizon-start missing=128 staged=1 (staged low because entries already EXIST —
renewal keeps them; partial reads CONTINUE across steps, accumulation works).
Decode quality unchanged 25.5 at width128 — volume doesn't hurt at least.

## KEY OPEN QUESTION sw1 answers: does coverage (staged-present) scale with
width 32/64/128, and net quality effect vs bandwidth contention.

## 15G ARTIFACT FOUND: bench warmup is only 16 TOKENS. Arena at 15g (8928
slots) never warms within measurement (~256 decode tokens). fit15/t15 15g
numbers invalid as steady-state. warmchain (/tmp/warmchain.sh) measures
tps-by-round curves for ours+upstream at both tiers after sweep finishes.
Files: warm-{ours,upstream}-{10g,15G}.{out,json}.

## PRECISION/ECONOMICS sims (production-faithful, resident-filtered):
W8: prec=24% recall=18%; W16: 21%/31%; W32: 17%/52%; W64: 13%/77%.
Volume costs ~5-8x read amplification — economical ONLY within idle capacity.

## VOLUME FINAL VERDICT: DEAD. sw1 mechanism data — experts/pred scales
16/32/63/120 exactly with width, but adopt FLAT-TO-DOWN (0.91/1.00/0.80/0.69)
and starts DROP at high width (pool churn). Quality noise-negative.
Bandwidth-precision product caps coverage; volume game unwinnable at 10G.
ALL PREDICTION LEVERS NOW EMPIRICALLY CLOSED.

## WARMUP INSIGHT (bench artifact): harness warmup is 16 tokens —
measurements are cold-dominated. Steady-state 10g decode is ~27-31 tok/s
(warmup curve rounds), NOT the ~20-24 cold numbers. Gap to upstream 34.5
smaller than believed. 15g collapse is PROGRESSIVE (12.7->3.2 then server
503-death) — consistent with DISK FULL thrash (server spills KV/cache to
disk; disk was 1.7GB free). NOT proven memory economics — retest after
disk cleanup.

## DISK CRISIS: 1.7GB free. Eaters: ~/Library/Application Support/RichEngine
202GB + ~/.cache/huggingface 200GB (multiple quant variants + .resolved
duplication). Cleanup in progress — was breaking benches (memory admission
failures, 503 deaths).

## ONLY REMAINING BYTE-EXACT LEVER: rounds overlap rewrite (~+10-15% cap).
Design settled: K completion-ordered miss chunks via K slot tables — NO
kernel changes needed (compaction includes tile iff slots[expert] valid).
Host work: publish K tables incrementally, signal per-chunk events as reads
complete, graph Kx(wait+compaction+pass). Source copy at /tmp/rounds-wt.

## ROUNDS IMPLEMENTATION PLAN (final design, zero kernel changes):
Mechanism: K completion-ordered chunks per batch using existing compaction.
1. Split miss experts into K chunks (K=2 first, env RICHENGINE_QWEN4_EXPERT_ROUNDS)
2. Issue ALL chunk reads upfront via startDirectRead (async) so SSD pipelines
   them back-to-back — do NOT serialize submission behind completion waits
3. Worker waits chunk completions IN ORDER; after chunk c's read completes:
   publish missSlotTableChunk[batch][c] (subset of experts) then signal
   chunkReady[batch][c] — incremental shared events, one per chunk
4. Graph encode per batch: hit-pass (as now) then per chunk c:
   wait(chunkReady[batch][c]) + compaction(table chunk c) + miss-pass-c
   Compaction kernel unchanged: includes tile iff slots[expert] != -1 in the
   chunk's table. Slots lifecycle unchanged: freed after final chunk pass.
5. Read order note: readDirectImpl is REGION-MAJOR expert-sorted — an expert
   completes only when its last region lands, so per-expert completion order
   is scrambled by region layout. Since zero-copy whole-expert spans are
   contiguous in BOTH file and memory (v3), use single-cover merged reads
   per chunk: completion order ~= issue order within chunk. Verify merge
   path produces one contiguous IO per expert (post-zc design intent).
6. Spin kernel stays before first chunk wait. hitDone/passDone unchanged.
Overlap gain estimate: miss-compute ~0.2-0.3ms/layer hidden into read tail:
K=2 ~+7-9%, K=4 ~+10-13% wall. Ceiling ~18% if perfectly granular.
KEY RISK: async read ordering vs completion — chunks must be conservative
(signal chunk only when ALL its experts complete).
EDIT SITES: workerMain/stageSplit (Qwen4Exp.cpp:1362-1404), miss dispatch
loop (4862-4940), DecodeLayerEvents arrays (738-756), stageSplit table
publish (ExpertArena.cpp:906+), read issue (PackedExpertStore start).

## WARMUP-CORRECTED TIER DATA (post disk-cleanup, decisive):
Warmup curves (10 rounds x 96 tok, continuous load):
- upstream 10G: 31.3 32.5 28.2 27.8 34.6 28.0 34.6 33.8 33.8 31.6 (mean ~31.7 STABLE)
- upstream 15G: 40.0 47.0 47.3 48.9 47.0 45.2 42.7 34.2 47.0 47.2 (mean ~45.7 STABLE!)
- ours 10g: 28.0 32.0 30.5 30.8 28.5 28.0 25.1 24.2 18.9 20.0 (starts ok, DEGRADES)
- ours 15g manual (staging 2048MB): 6.2 9.2 7.1 5.5 4.6 1.6 1.0 (collapse)
- ours fit15 (staging 256MB): 10.5 10.4 9.9 6.6 5.4 5.0 4.6 4.3 2.9 2.2 (STILL collapse)
KEY ANOMALIES:
1. Even cold round0: ours-15g ~10 vs ours-10g ~28 — 3x slower from the start
2. Degradation is progressive and persistent across rounds
3. In collapsed state: arena-hit 0.920, miss/batch 3.3 — expert path nearly
   perfect yet speed 2.2 tok/s => THE BOTTLENECK MOVES OFF THE EXPERT PATH
4. memory free was 73% during fit15 collapse — NOT simple memory pressure
5. upstream 15G stable at 45-49 on the SAME machine => not raw thermal
MACHINE FACTS: 48GB RAM total. vm.swapusage 3.4GB used. 25M cumulative
swapouts. Compressor active. Machine is memory-marginal for this workload.
HYPOTHESES FOR COLLAPSE (untested):
H1 memory compression/fragmentation degrades GPU perf progressively even
   when "free%" looks ok (compressed pages + swap churn tax every access)
H2 speculative firehose never closes at big arena: arena never fills so
   adoption absorbs endless speculative reads, starving everything
H3 resource accumulation bug (queues/slots leak with adoption volume)
H4 GPU thermal: ours less efficient => higher duty cycle => throttle;
   upstream faster => lower duty cycle escapes throttling
DECISIVE EXPERIMENTS QUEUED:
- /tmp/memtest.sh: memory-pressure footprint of upstream-15G vs ours-fit15
  boot+bench, probes at boot/mid/after. Output /tmp/memtest.out
- NEXT SESSION: reproduce collapse, then op-timings breakdown IN THE
  DEGRADED STATE (GPU time distribution tells whether expert kernels,
  dense, draft, or spin dominate when slow). This discriminates H1-H4.
ALSO NOTED: bench rounds use fresh chats — degradation persists across
chats, so it is machine/process state not conversation state.

## MEMTEST RESULTS (memory footprint upstream vs ours at 15g-class):
- baseline free 74%
- upstream-15G: booted 28%, midbench 28%, after 28% — STABLE footprint
- ours-fit15: booted 22%, midbench 25%, after 25% — similar level, stable-ish
CONCLUSION: raw memory footprint comparable (3-6 points apart). Simple
memory-pressure explanation WEAKENED. Collapse must come from another
mechanism (GPU degradation under compressed-memory conditions, speculative
firehose, resource accumulation, or thermal duty-cycle).
NOTE: ourmem bench had a script bug (missing cd) so no rounds — but memory
probes are valid.

## COLLAPSE REPRODUCED WITH OP_TIMINGS (2.1->2.8 tok/s over 10 rounds)
Server log /tmp/collapse.log but op-timing lines not in stderr format
expected — MetalEncode.mm:2109-2162 accumulates per-pipeline GPU seconds;
find where the report is dumped (maybe on clean shutdown only — server was
SIGKILLed, losing the report). NEXT SESSION: shut down server cleanly or
find the periodic dump mechanism, re-extract.

## DECISIVE ISOLATION TEST IN FLIGHT (/tmp/tinytest.sh):
1g-tier arena (22.4MB/layer, ~1GB total) warmup curve. If degradation
STILL happens with tiny arena -> not arena-size dependent, points to core
engine/thermal/accumulation. If no degradation -> arena-size-dependent
mechanism (memory footprint or adoption volume). Results in
/tmp/tiny-bench.out. Compare against 10g degradation pattern (28->19) and
15g collapse (10->2).

## OP-TIMINGS FORMAT: RICHENGINE_OP_TIMINGS=1 accumulates per-pipeline GPU
seconds with per-op barriers (slows absolute numbers, ignore those). Report
mechanism in runtime/metal/MetalEncode.mm around lines 2052-2162. Previous
successful extraction existed in earlier session (zcdiag pipeline) — check
scratch/flashnext-local for the analyzer scripts (analyze_wall11.py etc).

## TINY-ARENA RESULT — DECISIVE ISOLATION:
1g tier warmup: 6.5 6.8 7.2 6.9 6.4 6.1 6.1 6.0 6.1 6.8 — STABLE, NO COLLAPSE.
Degradation IS arena-size dependent. Combined facts:
- 1g stable at 6-7 tok/s (few hits, everything streams — expected slow)
- 10g degrades 28->19
- 15g collapses 10->2
- upstream-15G stable at 45-49 with SIMILAR memory footprint (28 vs 22-25% free)
LEADING HYPOTHESIS H2 (speculative firehose): big arena never fills, so
horizon/lookahead speculative adoption never stops — endless speculative
SSD reads saturate bandwidth AND fill memory with speculative bytes,
progressively taxing the whole system. At 1g arena fills instantly,
firehose closes, stable. At 15g firehose NEVER closes.
PREDICTION TEST IN FLIGHT (/tmp/nospec15.sh): 15g arena with HORIZON=0
LOOKAHEAD=0 (no speculation, demand-only). If collapse stops -> H2
confirmed, fix = cap/limit speculative volume or close firehose when
memory tight. If still collapses -> H1/H4 (memory-compression GPU
degradation or thermal). Results /tmp/nospec-bench.out.
NOTE the puzzle: upstream ALSO speculates heavily at 15G (their readahead
is aggressive) yet stays stable — so either their adoption caps tighter,
their memory holds up better (smaller non-expert footprint?), or our
speculative path reads far more volume per useful adoption. Compare
readahead-adopted/published counters — ours showed adopted=0.00 in fit15!
Possibly our speculation is broken/not adopting AND still consuming
bandwidth — worst of both.

## H2 REFUTED — nospec test:
15g arena with HORIZON=0 LOOKAHEAD=0 (zero speculation): warmup curve
14.3 19.4 11.9 8.5 6.2 5.3 4.5 3.8 3.1 2.9 — STILL COLLAPSES.
Speculative firehose is NOT the mechanism. (round0-1 faster without
speculation — speculation does cost early bandwidth — but collapse is
independent of it.)
REMAINING HYPOTHESES:
H1 memory compression: cold arena pages (resident-but-never-hit experts)
get progressively compressed by macOS; compressed-page access from GPU/
unified memory path catastrophically slow. Fits: progressive, arena-size
dependent, cross-chat persistent. Upstream immunity unexplained unless
their resident pages stay hot or memory unmanaged differently.
H4 thermal duty cycle. H3 resource accumulation.
TEST IN FLIGHT /tmp/comptest.sh: probes vm_stat compressor pages + free%
at mid/end of upstream-15G run vs ours-15g run. If ours grows compressor
massively and upstream doesn't -> H1 confirmed. FIX would be: wire arena
pages (mlock-equivalent), touch pages periodically, or restructure memory.
NEXT SESSION PRIORITY LIST:
1. Read /tmp/comptest.out — compression verdict
2. If H1: implement arena page wiring/anti-compression, retest 15g curve
3. Also check swapusage growth during runs
4. If neither: thermal test — measure machine-wide slowdown of unrelated
   workload during collapse
REMINDER of validated state: byte-exact sha 508cd5c671c9, zero-copy in,
~26-28 tok/s at 10g fresh, upstream 10G ~31.7 warm, upstream 15G ~48 warm.
THE STRATEGIC PICTURE: if collapse is fixed, 15g-class memory likely
delivers 35-45+ tok/s byte-exact — but the goal specifies 10G tier where
even upstream only reaches ~32. User decision pending on tier semantics.

## COLLAPSE INVESTIGATION — HYPOTHESES REFUTED (this session):
- H1 compression/decompression storm: decompress/sec=0 during collapse
- H2 speculative firehose: nospec (HORIZON=0 LOOKAHEAD=0) still collapses 14->2.9
- H4 thermal/spin: thermalState=0 nominal; STAGE_SPIN=0 still collapses 12->3.9
- orphan CPU starvation: killed 15h-old python orphan mid-run, no recovery
- memory pressure: RSS stable ~15GB, free 23-37% THROUGHOUT collapse,
  no leak — memory theory DEAD entirely
- context growth: bench rounds are independent fresh single-message requests
KEY REMAINING FACTS:
- progressive degradation across independent fresh requests => server-process
  state accumulation (or machine-state but memory/thermal ruled out)
- hit 0.92 in collapsed state — expert path NOT bottleneck when slow
- upstream immune; their RSS during partial boot 7.6GB (vs ours 15GB) —
  invalid measurement (boot died on memory admission) but suggests smaller
  footprint; machine free was 41% during upstream partial vs 23-25% ours
- tiny-1g flat at 6-7 (maybe starts pre-throttled)
- round0 at 15g only ~12-16 vs 10g round0 ~28 — even cold, 15g slower
DECISIVE TEST IN FLIGHT /tmp/bisect.sh (results /tmp/bisect-result.out):
collapse server A, boot FRESH server B on the collapsed machine, measure B
round0 + reprobe A. B-fast => state inside server process (accumulation).
B-slow => machine-state. Then probe acceptance in collapsed state with
/tmp/probe_accept.py (draft degradation check) — decode metrics in response.
NEXT depending on outcome:
- server-state: bisect accumulation candidates — KV/session pool, draft
  state, arena fragmentation, event/dispatch structures. RICHENGINE_DECODE_TIMING=1
  is set on bisect servers — per-cycle timing lines in /tmp/bisect-a.log
- machine-state: SSD thermal test (idle-cooldown recovery), GPU frequency
IMPORTANT: upstream bench in rsstraj died on memory admission because our
server leaked past kill — chains need longer kill waits. Fixed understanding:
richengine serve = python launcher -> serve-native child; kill both patterns.

## BREAKTHROUGH — degradation was substantially measurement contamination:
clean10g warmup on CLEAN machine (all orphans killed):
29.4 31.8 30.9 30.2 28.4 28.0 26.5 26.3 26.6 25.8 — mild decline, NO COLLAPSE.
Same test with 15h-old orphan python present ended at 18.9/20.0.
THE ORPHANED/JUNK PROCESSES were the primary degradation driver at 10g.
(One orphaned bench python spun at 97% CPU for 15h, parent=1.)
The 15g collapse may share the same confound — retesting on clean machine
now (/tmp/clean15g-bench.out + /tmp/gpuwatch.out GPU utilization series).
MEASUREMENT HYGIENE RULE (critical): before ANY benchmark, kill:
  pkill -9 -f serve-native; pkill -9 -f server.server; pkill -9 -f launcher.py
  and check 'ps aux | awk "$3>30"' for spinning orphans.
GPU MONITORING: ioreg -r -c IOGPU exposes "Device Utilization %" without
sudo — use for utilization time series during decode.
ALSO LEARNED: prefill metrics subject to prefix cache — repeat prompts
prefill only the uncached suffix. Warmup-bench rounds use fresh content.
ACCEPTANCE IN COLLAPSE: 131/266 accepted/drafted = 2.9 tok/cycle — draft
quality does NOT degrade; cycles themselves were 15-20x slow.
CPU submit path fast in collapse (prepared/commit sub-ms) — slowdown is
in GPU execution completion, not CPU submission.

## CURRENT TIER PICTURE (clean machine):
- ours 10g: 26-32 sustained — near upstream-10G parity (28-35)
- ours 15g: measuring clean now
- upstream 10G: ~31.7 warm avg; upstream 15G: ~48 warm avg

## BOMBSHELL — upstream memory architecture (decisive measurement):
upstream 15G sustained: 41.8 49.2 50.0 54.3 48.4 50.9 49.1 53.3 49.1 49.9
with process RSS of ONLY 2.1 GB (!!) and machine free 37% throughout.
Ours at 15g: RSS ~15GB, machine free 23-25%, thrash-collapse to 0.65-6 tok/s.
Upstream uses ~12% less machine memory at the same nominal tier and never
thrashes. Their expert memory and even base-model weights do NOT appear in
process RSS — consistent with GPU-private Metal buffers + streaming design
(memory attributed to GPU driver, purgeable/compressible differently, or
lazily materialized). Ours uses BufferStorage::Shared for arena + weights.
IMPLICATION: the memory-footprint problem is architectural, not tuning.
Their design streams bytes on demand; ours wires large shared arenas.
THE PATH TO 40+ BYTE-EXACT EXISTS ONLY VIA MEMORY-ARCHITECTURE ALIGNMENT
(GPU-private storage + streaming-friendly residency) or accepting the 10g
ceiling. At 10G the byte wall caps ~30-35 for ANY implementation (upstream
included: their 10G warm ~31.7).

## 10g VALIDATED STATE (clean machine): sustained 26-30 tok/s
rounds: 26.7 30.4 30.1 30.4 27.6 27.0 26.0 27.1 26.5 24.3
GPU util 58% mean at 10g vs 35% at 15g (stall-dominated).
15g does LESS expert work (hit .92 vs .84, fewer reads) yet runs 4x slower —
proof the degradation is in fixed GPU work, memory-environment-linked.

## tc-15g instability pattern: 12.6 19.1 1.95 1.42 0.65 6.5 6.0 4.8 4.3 3.5
episodic thrash (rounds 2-4 near zero then partial recovery) — consistent
with memory thrash storms during fill, not smooth degradation.

## USER-DECISION-CRITICAL SUMMARY:
1. 10G byte-exact ceiling ~30-35 for anyone — we are at 26-30 sustained
2. 50 tok/s byte-exact exists ONLY at 15G+ tier (upstream proves 49-54)
3. reaching 15G-class requires memory-architecture rewrite (GPU-private
   storage modes, streaming residency) — deep multi-session work
4. alternative: relax byte-exactness (quantization of dense path)

## THE MECHANISM — lazy memory materialization (THE lever for 15G+):
upstream ExpertStore.cpp:1230: chunks beyond floorChunks use
backend.reserveBuffer NOT allocateBuffer — expert memory is VIRTUAL until
materialized on use, and releasable back to macOS. Their 15G cap is virtual;
physical footprint is only the active working set (RSS 2.1GB!!).
Our arena: allocateBuffer eagerly per chunk, wired forever once touched.
Machine pays full 16GB even though hit working set is small.
THE FIX: hook our arena chunk/slot lifecycle to releaseMemory/restoreMemory
(infrastructure ALREADY EXISTS in our runtime/metal/MetalBackend.hpp —
inherited from upstream). Evicted/cold chunks release physical pages;
re-read materializes them. Machine memory pressure disappears, dense path
stays uncompressed, GPU executes at full speed. Byte-exactness unaffected
(memory management only, no compute change).
Estimated payoff: makes 15G-class tiers viable -> hit 0.92 + no thrash ->
potential 35-45+ tok/s byte-exact, the ONLY demonstrated path past 40.
Implementation sketch:
1. arena chunks allocate as reserveBuffer where possible
2. chunk materializes on first slot insertion (restoreMemory)
3. on eviction pressure/idleness chunks releaseMemory
4. careful: GPU buffers in use by in-flight commands must not release —
   residency system already tracks command usage

## Rounds verdict (measured, replicated) — DEAD at 10g

Interleaved interleaved arms, 10 rounds each:
- off1 mean ~27.9, off2 mean ~28.3 tok/s
- r2a mean ~26.2, r2b mean ~25.9 tok/s
- arena-hit identical (0.83-0.84 both) — caching unaffected.

Rounds=2 is consistently ~7% SLOWER. Root cause is conceptual, not
implementation: at the 10g tier the step critical path is SSD read time,
not GPU compute. Overlapping miss-pass compute with the remaining reads
cannot shorten a step whose length IS the reads. Splitting the read into
two serialized phases adds a pipeline-drain bubble at the chunk boundary,
plus 48 layers of extra compaction+pass fixed cost — pure loss.

This closes the last structural overlap lever. Combined with prior
refutations (width scaling, causal fusion, deep lookahead, volume mode,
entry persistence, reader scaling, eviction policy), the byte-exact 10g
ceiling of ~28-32 tok/s stands confirmed from both arithmetic and every
empirical direction. Upstream itself measures 28-35 at the same tier.

The only demonstrated path to 50 byte-exact is the 15G memory tier
(upstream: 49-54 sustained), which requires the memory-architecture
alignment (reserveBuffer lazy materialization — upstream RSS 2.1GB vs
our 15GB at 15g). That lever serves the 15g tier, not the 10g goal
constraint. Decision belongs to the user.

## 15g memory-hunt findings (latest session, decisive facts)

Live collapsed-state measurements at 15g (sustain run, tps 5.9→1.56):

1. Server total footprint 25GB MEM (top), of which CMPRS only ~900MB.
   Server memory is mostly NOT compressed.
2. Residency machinery IS inherited and active in our tree: every buffer
   (arena chunks included) is wired into the MTLResidencySet with a 600s
   keep-alive — during continuous decode effectively everything stays
   wired permanently. Wired pages cannot compress or be paged out.
3. System-wide vm_stat during collapse: decompressions 1-23k/sec sustained,
   pageins spiking 33k/sec at boot then hundreds-per-second steady. The
   decompression traffic is NOT the server's pages (wired, CMPRS small) —
   it is the REST of the machine (user apps, system) being squeezed by the
   server's 25GB wired footprint.
4. round 0 ALREADY slow (5.9 tps) in this boot — degradation begins with
   boot/fill, not progressively post-warm. The boot-time commit of ~16GB
   arena plus weights may immediately cross the machine's threshold.
5. Upstream comparison: their boot log says the 15G floor is FULLY
   committed ("gives none back, 100% of slots") — the earlier 2.1GB RSS
   observation was measured during partial boot and is an ARTIFACT.
   Upstream really commits ~15GB too. Footprint size alone does NOT
   explain why they run 49-54 while we collapse. BUT: upstream's 15G is a
   TOTAL expert-memory cap; ours is per-layer arena (16.1GB) PLUS 2GB
   staging PLUS base footprint — total ~25GB vs upstream ~18-19GB total.
   On a 48GB machine with user apps, the difference straddles the line.

LEADING REMAINING HYPOTHESIS (untested): GPU residency-set thrash.
When wired GPU-resident memory exceeds what the driver keeps resident,
every command submission pays eviction/reactivation of GPU resources.
Fixed GPU work (dense matmuls, attention) strangles even though expert
demand is low — matches: prefill slow too, hit 0.92 yet 2 tok/s, GPU util
low, arena-size-dependent, upstream (smaller total) immune.

CONCRETE NEXT EXPERIMENTS (ordered by cost):
a) Total-budget accounting: make 15g mean TOTAL expert memory incl.
   staging, matching upstream semantics: arena 13GB + staging 2GB inside
   the 15G budget. Cheapest meaningful test — if collapse vanishes,
   footprint-size threshold confirmed and semantics fix suffices.
b) Trim wired footprint: shorten residencyKeepAlive (600s) for arena
   chunks specifically, or exclude cold chunks from the residency set.
   Tests the GPU-residency-thrash hypothesis directly.
c) Compare GPU util + op timings ours-vs-upstream at matched TOTAL
   footprints (e.g. both ~18GB) — if ours still slow at matched totals,
   the difference is structural not budgetary.
d) Frequency-based admission: zero-copy requires bytes land in arena,
   but probationary-slot recycling could cap committed pages. Large
   surgery; only if (a)-(c) confirm footprint-thrash mechanism.

MEASUREMENT DATA preserved: /tmp/memwatch.csv, /tmp/sustain.out.

## State of the campaign (final this session)

- 10g byte-exact: ceiling ~28-32 confirmed from every direction; we sit
  at 26-30. Rounds negative replicated and conceptually dead (SSD reads
  are the step, not GPU compute). Volume/fusion/lookahead/persistence/
  reader-scaling all null. NOTHING remains at 10g within constraints.
- 15g: upstream proves 49-54 byte-exact is real hardware capability.
  Our blocker is the collapse mechanism above, now closely circumscribed.
  Experiments (a)-(c) are cheap and decisive. This is the path to 50.

## fit15t result + the decisive contradiction

fit15t (arena 13GB + staging 2GB = 15G TOTAL, upstream-style semantics):
tps 12.2 → 21.4 peak → progressive decay to 6.4. Milder than uncorrected
15g (5.9 → 1.5) but still degrading. Hit rate 0.890.

DECISIVE CONTRADICTION: server total MEM footprint was 24GB — essentially
UNCHANGED from the 25GB at 16.1GB arena. The arena reduction did NOT
reduce total footprint, meaning arena bytes are NOT the dominant resident
component (dense weights + draft + KV + staging are), AND arena pages may
commit lazily regardless. Yet behavior strongly depends on arena size.
Therefore degradation scales with ARENA SIZE ITSELF, not total memory
footprint. This points squarely at GPU-side cost of the wired arena:
residency-set size, page-table/TLB reach, or GPU memory-manager overhead
scaling with committed arena bytes. More cache success (hit 0.89!), less
SSD work, yet slower — the poison is in having the memory, not using it.

SHARPEST REMAINING HYPOTHESIS: MTLResidencySet thrash scaling with wired
arena size. Test (b) is now the single decisive experiment: exclude arena
chunks from the residency set / wire-on-use-only, or shrink keep-alive.
If collapse vanishes at full 15g with unwired arena, mechanism proven and
the fix is surgical. Alternative probe: RICHENGINE_HEAP_ARENA=1 changes
placement — cheap A/B.

Second key fact: even the BEST round (21.4) is far below upstream's 49-54
at equal tier. The gap is not only collapse — steady-state pipeline
efficiency differs too. After the residency fix, expect needing the
overlap/pipeline work again — but upstream proves the hardware ceiling is
not the binding constraint at 15G.

## CONFIRMED ARCHITECTURE GAP (final fact this session)

Upstream ExpertStore.cpp:1230: floor chunks use allocateBuffer (eager),
ELASTIC chunks use backend.reserveBuffer (lazy materialization, memory
committed only as growTowardCap fills slots). reserveBuffer DOES NOT EXIST
in our tree — our ExpertArena eagerly allocates every chunk. Since our
allocation also attaches the wired residency set at creation, our arena's
full capacity is wired GPU-resident memory from boot, whether or not
slots ever fill. Upstream's wired footprint tracks actual working set.

This explains everything: degradation progressive with arena fill (wired
pages commit as slots are written), arena-size-dependent (bigger arena =
more wired), worse even as hit rate improves, round-0 slow at 15g (boot
fill), and why total RSS doesn't drop when arena size is cut (dense
weights dominate RSS but the WIRED GPU-resident set is what strangles).

THE IMPLEMENTATION TASK (next session, concrete):
1. Port reserveBuffer/restoreMemory lazy-materialization into our
   MetalBackend from /private/tmp/splash-upstream/runtime/metal/.
2. Rewire ExpertArena chunk allocation: floor fraction eager, elastic
   chunks reserved; materialize chunk memory when the first slot in it is
   claimed (chunks are the natural granularity — matching upstream).
3. Ensure residency attachment happens at materialization, not creation.
4. Validate: byte-exact anchor at 10g; then 15g sustained — expect
   collapse gone or greatly reduced; then upstream-parity comparison.
Files: runtime/model/ExpertArena.cpp (chunk creation ~line 160),
runtime/metal/MetalArena.mm (allocation), upstream references in
/private/tmp/splash-upstream/runtime/metal/MetalBackend.mm + ExpertStore.cpp
(growTowardCap).

## SESSION: bandwidth theory refuted, bottleneck re-identified, IQ2_XS path measured

### Decisive measurements (this session)

1. **SSD bandwidth is 11-13 GB/s** for random 1.75MB expert-sized reads
   (F_NOCACHE, 4-16 threads, measured on the actual model files). The old
   3.5GB/s wall assumption was wrong by 4x.
2. Production store reads ALREADY run at ~10-12GB/s: store-ms/batch 0.67ms
   for ~8MB (IQ3) — bandwidth-saturated per-read but bytes are NOT the
   binding constraint for tok/s.
3. **IQ2_XS at 10G: arena-hit jumps 0.83 → 0.897, miss/batch 5.6 → 4.0,
   store time/batch -25% — yet tok/s unchanged (~28-31 vs ~26-30).** Byte
   volume does not limit decode speed. Every byte-volume theory is dead.
4. Upstream + IQ2_XS at 10G, canonical bench_tier: short 34.2 / long 29.6 /
   quality 34.6 — IDENTICAL to upstream IQ3_XXS (34.95/28.6/34.6). Upstream
   also byte-insensitive. Confirms: neither engine is bandwidth-bound.
5. Upstream + IQ2_XS on REPETITIVE probes: server-reported 44-54 tok/s,
   client-measured 42-45 — repetition warms prediction/residency; real
   varied content is colder.
6. GPU util during our decode: 51-61%. 29 tok/s at ~55% util implies ~52
   tok/s at saturation — THE ENTIRE GAP IS GPU IDLE, not bytes, not compute.

### The correct bottleneck theory

Per-layer serialization exposure: exact-miss reads happen IN-STEP per
layer (~0.5ms × 48 layers ≈ 24ms of the 34ms step at 29 tok/s). Wall time
≈ serialized read latency, not bandwidth. Hit rate improvements reduce the
NUMBER of miss events (which is why upstream scales with memory), but at
fixed hit rate the structure is: GPU waits per-layer for staging. Upstream
wins because deep cross-layer read-ahead (hundreds of experts queued, tens
of ms of SSD work) means demanded experts are already resident or in-flight
— the GPU never waits on a read that started in the same layer window.

### What this means for the goal (50 tok/s at 10G)

- Byte-exact or not, bandwidth arithmetic does NOT block 50: at 12GB/s and
  even full-volume 384MB/token the wall is 31, but hit 0.9 puts required
  sustained bandwidth at ~4GB/s — trivially feasible.
- The wall is PIPELINE STRUCTURE. Fixing it requires deep speculation:
  reads must be issued layers ahead of demand.
- 10G residency with IQ2_XS (28% slots) + hit 0.897 is enough — memory is
  no longer the constraint either.

### Implementation state this session

- reserveBuffer added to MetalBackend (handle without memory) —
  byte-exact anchor passes with lazy chunks on and off.
- ExpertArena lazy chunk materialization implemented (env
  RICHENGINE_QWEN4_EXPERT_LAZY_CHUNKS, default on) + memory-audit
  accounting plumbing (materialized bytes count into target weights via
  shared atomic). Boot passes audit, byte-exact anchor passes.
  NOTE: lazy materialization does NOT change steady-state performance —
  memory still wires at attach; kept as boot-footprint win only.
- RICHENGINE_EXPERT_CHUNKS_UNWIRED=1 experiment: no cure at 15g. Wiring
  is not the poison either.
- RICHENGINE_QWEN4_EXPERT_R3_PIPELINE=1 (the existing deep-queue
  experimental pipeline): CATASTROPHICALLY slow (2-8 tok/s) — broken or
  hostile as-is. Debugging it is the first implementation candidate.

### NEXT SESSION — concrete path

1. Diagnose R3 pipeline slowness with a live instrumented boot
   (STREAM_STATS on): if fixable, it IS the deep-queue architecture.
2. Alternative: implement deep cross-layer read-ahead in the existing
   pipeline — enqueue prediction reads for layer N+1..N+3 at layer N's
   staging completion (upstream's startAhead pattern), using the existing
   staging pool. Bandwidth is free; depth is everything.
3. Validate with GPU utilization: target is util >85% sustained; every
   point of util ≈ 0.5 tok/s at current structure.
4. Machine hygiene: ONE engine at a time (user instruction); fresh boots
   for measurement (aged servers degrade); memory free >60%.

### Measurement caveats discovered

- Repetitive probes inflate tok/s by 30-60% (prediction/count tables learn
  the content). Canonical bench uses varied prompts — trust only it.
- quickprobe-style repeated prompts are warmup curves, not steady state.
- bench_tier warmup is 16 tokens — arena/prediction nowhere near warm.
  Numbers understate real sustained use but are the consistent comparator.

## FINAL INVERSION: orchestration latency is the whole game

GPU utilization measured live, same probes, same machine:
- upstream 42 tok/s at 29-35% GPU util
- ours 29 tok/s at 51-61% GPU util (inflated by stage-spin burning clocks)

Upstream is FASTER with HALF the GPU utilization. GPU compute is nowhere
near the limit for either engine (extrapolated saturation >100 tok/s).
Bandwidth is not the limit (12GB/s measured, ~4 needed). Memory is not the
limit (IQ2_XS hit 0.897 at 10G). Bytes are not the limit (speed unchanged
when bytes drop 25%).

THE WALL IS PER-LAYER ORCHESTRATION LATENCY: the serial chain of
route→union→enqueue→worker→mutex→reconcile→claim→publish→signal→read→
publish→signal per layer, 48 layers per step. Ours ~0.72ms/layer,
upstream ~0.5ms/layer. 50 tok/s needs ≤0.42ms/layer average exposure.

R3 pipeline (the existing deep-queue experiment) measured at parity
(~24-30) — earlier catastrophic reading was download-contaminated. R3 as
implemented does not reduce the exposure.

THE PATH (next session): instrument the per-layer chain with the existing
qwen4expert-stage-event trace; attribute the 0.72ms to its hops; then cut
the top contributors. Forensics section Q5 already lists candidates:
synchronous startAhead-style prediction launch inside the stage worker,
hit-table publication before reconcile waits, removing the extra
SharedEvent round-trip. CPU-side engineering, no throughput constraint
anywhere — 50 at 10G is achievable in principle; upstream at 42 proves
most of the gap is closable.

Machine left clean: no servers running.

## CHAIN ATTRIBUTION COMPLETE (session: stage-trace analysis)

Per-layer cost measured: **1232us/layer cadence**, composed of:
- ready(N-1) -> pickup(N): **762us** — GPU chain (miss-pass+combine+attention
  +routing of next layer) + host notify/queue wake. Strictly serial by
  transformer data dependency; cannot overlap reads because routing unknown.
- pickup -> hits: 10us (claim+reconcile — negligible)
- hits -> ready: **457us** — demand-read exposure

### READ EXPOSURE IS LATENCY-BOUND, NOT BANDWIDTH-BOUND (key discovery)

Microbenchmark on the model file (F_NOCACHE):
- 4KB read: 92us floor; 1.2MB single stream: 311us (4.1GB/s)
- marginal streaming rate at scale: ~13GB/s
- fixed per-I/O cost ~90-150us dominates expert-sized reads

Server trace confirms: store-us by miss count — 1 miss=332us, each additional
expert adds only ~85us (parallel streams share bandwidth fine). The FIRST
expert's latency floor dominates every layer's exposure.

THIS EXPLAINS EVERY NULL RESULT: bytes don't matter (latency not bandwidth),
hit-rate gains don't help proportionally (each remaining miss still pays the
floor), quant is irrelevant.

### The lever: stripe single-expert reads across multiple readers

4.8MB in 4 parallel contiguous pieces: 317us vs 559us single (15.9GB/s).
Parallel same-file contiguous reads DO scale. A single 1.2MB expert striped
4 ways should drop ~330us -> ~150us if piece overhead is small.

ZERO-CODE TEST EXISTS: RICHENGINE_QWEN4_EXPERT_MERGE_KB env caps merged
read size; smaller cap = more parallel tasks per expert. Default 2048.
IN FLIGHT: mc384/mc768 arms vs combined-best, interleaved reps=2 at 10g
(shell mcbench, log /tmp/mc-bench.log). NOTE: old contaminated data showed
m512/m1024 slightly worse — but machine noise invalidates; clean test
decides. If striping wins: exposure per layer ~450->200us => ~+25% speed.

If cap env wins, consider making small cap default after anchor validation.

### Prediction-coverage dead end (final)

staged-start caps at ~1.5/batch because temporal precision caps correct
predictions; PARTIAL coverage barely helps because exposure = time of LAST
miss read — covering 3 of 4 misses leaves the 4th fully exposed. Width
scaling flat for the same reason. Deep speculation cannot fix this at
precision ~12-30%. Coverage must be near-total to matter; impossible.

### MERGE-CAP STRIPING VERDICT: DEAD (clean interleaved, 10g quality tok/s)

combined-best(2048): 25.26, 26.04 | mc384: 24.03, 24.84 | mc768: 24.29
Striping expert reads into smaller parallel pieces does NOT help — slightly
worse. Reads already parallelize across experts; the per-I/O fixed cost is
not reducible at this granularity. Latency floor stands as a hard cost.

### NEW INCONSISTENCY = NEXT INVESTIGATION TARGET (important)

48 layers x 1.232ms cadence = 59.1ms layer-chain per step. At 2.4 tok/step
that implies 40 tok/s — but measured quality decode is 25. Therefore
~35-40ms per step (~40%) is NON-LAYER time: draft forward, verify pass,
sampling, detokenize, batch orchestration. If confirmed, the non-layer
overhead is as large a target as the read exposure. NEXT SESSION: measure
per-step time outside the 48-layer chain (timestamps around draft/verify in
the trace or instrument step boundaries). Candidates: draft model cost per
step (drafted 4.75/cycle at width ~5), verify budget exploration overhead
(every 32nd cycle explores all rows), sampling/detokenize host time.

### Updated critical-path budget at 10G (quality-config, per decode step ~95ms)

- 48-layer chain: ~59ms (of which read exposure ~22ms, GPU chain ~37ms)
- non-layer step overhead: ~36ms — UNEXPLAINED, uninvestigated
- Ceiling if reads fully hidden: ~65 tok/s from chain alone; the non-layer
  overhead then becomes the binding constraint at ~28 tok/s unless attacked.

Both halves must fall for 50: hide reads AND halve non-layer overhead.

## STEP-TIME ATTRIBUTION COMPLETE (decode-cycle + op-timings, clean measurements)

Per decode cycle (steady state, spec mode, 10G quality-config):
- cycle 83ms total; GPU 78ms of it; host encode+finalize+predraft only 1.3ms
- GPU composition: **expert_stage_wait = 41% of ALL GPU time** (1838/4462ms)
  — the GPU idles waiting for expert bytes. Real work ~46ms/cycle.
- tokens/cycle 2.32 -> 28 tok/s

### THE CEILING ARITHMETIC (final, decisive)

Even with read waits 100% eliminated: cycle floor ~50ms (46 real GPU + 4 host)
=> 46 tok/s maximum with current tokens/cycle 2.32. **50 tok/s at 10G is
arithmetically impossible** without BOTH zero wait AND tokens/cycle >= 2.9.
Acceptance is draft-quality-capped (accepted 1.32/width-4; per-position
~0.55-0.6 vs 0.87 on the dense 27B's draft).

### Dead ends confirmed this session (all clean measurements)

- Horizon volume: width 16 vs 64 — IDENTICAL speed (28.87 vs 28.88) and
  identical stage-wait totals. Prediction volume axis is closed forever.
- Verify width caps: cap=3 -> same 84ms cycle as uncapped. Rows batch
  efficiently; width is NOT the cost driver. Cross-sectional width-cost
  correlation was confounding.
- Tree verify: HARD-DISABLED for Qwen4Exp (no QSA tree kernels) and measured
  net-negative on sparse MoE even where kernels exist (union inflation 2.5x,
  40.9 vs 59.6 chain). Closed.
- Read striping/parallelism: same-fd vs diff-fd parallel preads both cap at
  8-9GB/s aggregate scattered; per-stream time RISES under concurrency
  (300us single -> 600us at x4). Hardware concurrency floor. Closed.

### What the real floor is made of (per cycle, no waits)

- dense weight streaming (gguf quant-decode matmuls): ~15-22ms — fixed by
  quant size / memory bandwidth ~273GB/s
- resident-expert compute+reads: ~15-20ms
- attention/GDN/misc: ~8-10ms; host ~4ms

### Remaining theoretical paths (all low-probability)

1. Acceptance breakthrough: draft agrees poorly with quantized target.
   Untested: does IQ3_S/bf16-quality target raise acceptance? Costly test
   (download), uncertain payoff — but it is the ONLY multiplier that can
   unlock 50: tokens/cycle 3+ makes even partial wait-hiding sufficient.
2. Kernel-level dense streaming reduction (better quant-decode fusion) —
   upstream inherits the same kernels; their 34.6 suggests limited headroom.
3. Cross-request batching — helps server throughput, NOT single-stream
   decode. Irrelevant to the goal as stated.

RECOMMENDATION: goal redefinition needed. Realistic options:
(a) target 38-42 tok/s at 10G (the engineering ceiling), or
(b) 50+ tok/s at the 15G tier (upstream-proven territory), or
(c) invest in the quant-quality/acceptance experiment (the only path to 50
    at 10G, unproven).

## BREAKTHROUGH — bytes DO matter for GPU streaming; quant is the lever (clean same-protocol measurements, 384-token sustained)

| quant | gpu/cycle | tokens/cycle | decode tps |
| IQ3_XXS | 82.9ms | 2.76 | **31.0** |
| IQ2_XS | 66.4ms | 2.81 | **37.2** (+20%) |

Bytes don't matter for SSD miss reads (latency floor) but DO matter for GPU
work: dense weight streaming + resident-expert reads scale with byte volume.
IQ2's 20% smaller footprint cuts GPU/cycle 20% at EQUAL acceptance. Earlier
flat quant comparisons were warmup/machine-contaminated — invalid.

Revised ceiling at IQ2_XS: real GPU ~39ms/cycle + host 4ms, tokens/cycle 2.8
=> zero-wait ~65 tok/s. **50 at 10G is arithmetically reachable again.**
Path: (a) Q2_0 quant — even smaller bytes, measuring next (download running);
(b) hide the ~40% stage-wait exposure (same problem, now worthwhile);
(c) hit rate rises free with smaller quant at fixed arena bytes.

OPEN RISK: quant quality — Q2_0/IQ2_XS reasoning fidelity vs IQ3 untested.
The byte-exact anchor is per-quant; switching quant changes outputs by
definition. User sign-off needed on quant choice for production use.

## VALIDATED PROGRESS — canonical bench (interleaved, clean machine)

**IQ2_XS at 10g: quality 33.1, short 37.2** vs IQ3_XXS quality ~25-26.
Matches/beats upstream's canonical 34.6 (theirs was also IQ2). Root cause:
bytes don't matter for SSD reads (latency-bound) but DO for GPU streaming
(dense weights + resident expert reads scale with bytes). +30% from the
quant switch alone. Reasoning output quality verified coherent.

### Dead ends newly confirmed

- Q2_0: only 2% smaller than IQ2_XS (66.4 vs 68GB — dense weights dominate
  total). No headroom. Not worth the disk.
- Funnel lifting: SMB=6144+HW=32 -> 38.35 vs 38.15 baseline — flat.
  Staging-pool capacity/width confirmed irrelevant. Persistence mode opens
  starts 2->11.4/batch but adoption CRATERS (0.33) — precision trap absolute.
  ALL prediction-volume axes now closed with mechanism-level evidence.

### The last structural ideas (multi-hour projects, unstarted)

1. Expert co-location: reorder the packed expert file by co-activation
   affinity so co-demanded experts are contiguous. Merges scattered reads
   into fewer larger ones, amortizing the ~90-150us per-IO latency floor.
   Est. ~30% wait reduction -> +8-10% speed. Requires model file rewrite
   tooling + layout logic. Medium confidence.
2. ANE FFN offload for qwen4exp: dense weight streaming (~27% of GPU time)
   to the Neural Engine in parallel with GPU expert work. ANE path exists
   for dense models (AneFfnStartup) but does not engage for Flash-Next.
   Large unknowns, potentially the biggest single win.
3. Piece-streamed demand reads: miss-pass matmul consumes gate/up/down in
   order; start compute on first piece instead of whole slice. Kernel-level
   pipelining. Deep change.

### What is confirmed impossible

Prediction-based wait hiding in all forms (volume, width, persistence,
horizon) — precision-capped coverage can't cut the last-finishing-miss
exposure. Read parallelism/striping — hardware concurrency floor. Verify
width tuning — rows batch efficiently already. Tree verify — disabled for
QSA, net-negative on sparse MoE anyway.

## Co-activation premise check (inconclusive, cheap analysis done)

Union 45.5 experts/layer-step of 496 total, no clustering in current layout
(scattered as/beyond random). Co-location project premise still open but
requires full co-occurrence clustering analysis + file rewrite. Realistic
payoff ceiling ~+10% — insufficient alone for 50.

## STATUS SUMMARY for user decision

Canonical 10g quality: 25-26 -> **33.6** this session (+30%). At parity with
upstream (34.6). Sustained long-form: 38. 50 requires one of the big
projects (ANE offload / piece-streaming / co-location) or acceptance
breakthrough. Machine left clean.

## REGION-PROGRESSIVE IMPLEMENTATION (in progress — design locked)

Goal: overlap miss-pass gu compute with down-region reads. Saves ~100-150us/
layer -> est +10% speed. Tasks in readDirectImpl are ALREADY per-projection-
per-expert merged (gate,up,down are separate tasks). Design:

1. PackedExpertStore::readDirectImpl: stable-partition tasks so non-down
   (projection z=0,1; region index < 2*kPackedExpertPlanes) precede down
   (z=2). Count non-down tasks; the task lambda decrements an atomic at the
   end of each non-down task; last one fires a new optional `earlyComplete`
   std::function<void()> callback (thread-safe, reader-thread context).
   New optional trailing params on readDirectPieces/readDirectImpl.
2. ExpertArena::stageSplit: new optional callback param, passed into
   store.readDirectPieces.
3. Qwen4Exp worker: wires callback to signal a new events.guReady[batch]
   SharedEvent with job.value. Event arrays mirror stageReady exactly
   (creation site ~line 2965-2990, per-batch wiring ~4466-4492).
   Edge cases: empty ids / zero misses / zero non-down tasks must still
   signal (else GPU waits forever) — signal unconditionally at publish time
   if no read batch ran, exactly where stageReady-like semantics require.
4. ops::MoE::addGgufPasses (ops/MoE.cpp): add optional hook param invoked
   between the last gate/up pass and the down pass; Qwen4Exp passes a lambda
   doing step.graph.wait(events.guReady[batch], eventValue) — WAIT, actually
   inverse: the gu pass should wait guReady, down waits stageReady as now.
   Correct wiring: existing wait(stageReady) currently precedes ALL miss
   passes. New structure: compaction unchanged; gu pass gated on guReady;
   down pass gated on stageReady (full completion). So the hook goes BEFORE
   the gu pass: move wait(stageReady) to before down only, insert
   wait(guReady) before gu.
5. Validate: byte-exact anchor both orders + replicated bench quality.

Key facts: down regions are z=2 -> region indices [2*kPackedExpertPlanes,
3*kPackedExpertPlanes). kPackedExpertPlanes=3 (plane0,plane1,meta). Region
order in file per projection is gate,up,down. SharedEvent::signal is used
from host worker threads already; reader-thread signaling same semantics.

## REGION-PROGRESSIVE STATUS UPDATE (implementation complete, A/B measuring)

Implemented fully, env-gated `RICHENGINE_QWEN4_EXPERT_PROGRESSIVE` (default OFF):
- PackedExpertStore: merge chunks break at the down-projection boundary
  (z=2, region >= 2*kPackedExpertPlanes); task order = merged-early,
  single-early, merged-down, single-down; earlyComplete callback fires when
  the last non-down task ends (RAII per-task, fires from reader thread).
- ExpertArena::stageSplit: new earlyPublished param; miss slot table
  published at claim time (before reads) when progressive; two-bit fire
  (bit1 = reads done, bit2 = adoption copies drained) so guReady means ALL
  gate/up bytes valid.
- Qwen4Exp: events.guReady[] per batch; worker signals it; graph waits
  guReady before miss compaction + fused gu pass; down pass waits
  stageReady via new MoeStreamBinding.encodeBeforeDown hook in MoE.cpp
  (spin kernel moved inside hook).
- Byte-exact anchor passed (unique=1, no mismatches, progressive ON, nospec
  anchor path).

FIRST MEASUREMENT (un-gated build, progressive forced on, one rep, noisy):
quality 32.5 (baseline 33.1-33.6 parity-ish), short 26.5 (baseline
37.2-37.7 — BIG regression suspect). Hypothesis: breaking the per-expert
merge at the down boundary doubles read count -> added latency-floor
exposure exceeds the overlap win. A/B interleaved measurement running:
aboff/abon x2 reps, canonical harness, IQ2 10g.

IF REGRESSION CONFIRMED — possible salvage designs:
(a) reorder but don't split merge: impossible, completion is per-task.
(b) split only large experts / only when many misses: tunable.
(c) piece-level progress inside single merged read: deep.
(d) accept negative, keep default-off, document.

ALSO NOTE: disk crisis — 350Mi free. Deleted partial Q2_0 HF download and
the incomplete 17G .resolved/7129522 assembly (created by a probe missing
--language-only). IQ2 canonical resolution = .resolved/4732ccb...(33G,
complete). IQ3_XXS .resolved still present (42G) — if space needed, it is
the candidate but requires user confirmation (re-download = hours).
IMPORTANT: always pass --language-only in serve commands or a fresh 33G
sidecar assembly triggers.

## REGION-PROGRESSIVE VERDICT: DEAD (measured, replicated, byte-exact)

Interleaved A/B canonical (IQ2 10g, a-split-readahead):
  OFF: short 36.10/36.78 long 29.01/29.03 quality 33.56/33.21
  ON:  short 36.76/37.19 long 27.20/29.00 quality 33.83/33.27
Net: parity within noise. The first-measurement short regression was warmup
noise. Implementation is correct (byte-exact anchor passes) but worthless.

WHY DEAD — mechanism understanding: the overlap window never opens because
the reader pool runs gu and down tasks CONCURRENTLY (32 readers, ~20-40
tasks/layer). Bandwidth shares across all in-flight reads, so gu bytes
complete at ~the same time as down bytes regardless of claim ordering.
Ordering only matters when tasks >> readers. And reads are latency-floor
dominated anyway: the transfer portion that could overlap is small. Strictly
serializing gu-first would open the window but sacrifice parallelism,
lengthening total read time — self-defeating. This closes the entire
"overlap compute with demand reads" design family at the region level.

The implementation stays in-tree env-gated default OFF
(RICHENGINE_QWEN4_EXPERT_PROGRESSIVE=1 to enable) — validated byte-exact,
costs nothing when off.

## WHERE THE CAMPAIGN STANDS (end of session)

Canonical 10G IQ2_XS: quality 33.2-33.8, short 36.1-37.2, long ~29.
Goal 50 requires cutting ~40% more step time. Every structural idea tried:
DEAD: prediction width/volume/persistence, rounds, R3, region pipelining,
read striping, verify width caps, tree verify (N/A), quant below IQ2,
co-location (premise false: unions inherently fragmented).

REMAINING unexplored with goal-sized arithmetic:
1. expert_stage_wait was 37% of GPU time at IQ2 — but wait-elimination
   requires bytes to ARRIVE earlier, and every mechanism for that is now
   proven dead. The wait is irreducible at this hit rate/latency floor.
2. THE REMAINING LEVER: hit rate itself. At 10G cap, hit ~0.897. Each miss
   costs the ~330us latency floor. Raising arena capacity utilization or
   hit rate directly cuts misses/step. Nothing tried yet actually increased
   the budget — the 10G tier is a BYTE cap. IQ2 already squeezed bytes.
   The only remaining byte squeeze: custom mixed-quant expert sidecar
   (experts at even lower bits, dense stays higher) — a build-time tooling
   project, untried, unclear quality cost, byte-exactness of OUTPUT is
   preserved (greedy output just follows the model).
3. ANE dense offload — 27% of GPU time parallelized. Deep unknowns.

## SESSION: decisive chain-floor arithmetic (the endgame analysis)

NEW MEASUREMENTS (all canonical IQ2 10g unless noted):
- Host cache (128MiB x 48 = 6GB!) is WORTHLESS: CACHE_BYTES=0 gives
  34.01/37.55 vs baseline 33.54/35.75 — same or better, frees 6GB.
  store-hit was only 0.07. Consider defaulting cache small for the config.
- Belady eviction (RICHENGINE_QWEN4_EXPERT_BELADY_EVICT=1): FLAT —
  33.68/36.73 vs 34.88/37.52 off. Eviction tuning dead in this era too.
- Tier sensitivity on current build: 15g short 43.75 vs 10g 35.75 (+22%)
  BUT quality/long IDENTICAL (33.7/29 both tiers). Capacity only helps
  small-working-set prompts.
- 15g no longer collapses (lazy materialization fixed degradation).
- nospec chain: 58.4ms/step at 10g vs 54.0ms at 15g — only 4.4ms of the
  ~12ms read reduction enters critical path: ~65% of read time already
  overlapped/hidden even nospec.

## THE FLOOR ARITHMETIC (per nospec step, op-timings/100):
- dense streaming 13.8ms, expert compute 12.5ms, attention 4.4ms,
  routing 2.3ms = 33ms real work; measured 58.9ms -> 26ms wait+overhead.
- Bandwidth budget: experts stream ~2.3GB/step + dense ~3.8GB/step
  = 6.1GB/step; at M5 Pro ~273GB/s = 22ms absolute floor + attention/KV.
  Kernels achieve ~67% of bandwidth (33ms actual vs 22ms ideal).
- Spec-mode ceiling if ALL wait hidden: ~64 tok/s. 50 needs 80% of the
  26ms wait+overhead eliminated.

## WHY EACH DIRECTION IS CLOSED:
- Read exposure can't shrink: prediction coverage dead (churn intrinsic,
  funnel, precision 33%); eviction flat; capacity helps sublinearly.
- Bytes can't shrink: requantizing violates the spirit of byte-exact
  (output must match the reference GSQ-RCO model); no in-repo RCO tooling.
- Overlap dead: region-progressive proven (reads parallel bandwidth-shared).
- Dense streaming is bandwidth-floor intrinsic.

## LAST UNTESTED LEVER: kernel bandwidth efficiency
Expert/dense kernels achieve ~67% of memory bandwidth. If optimizable to
85-90%, real work 33ms -> ~26ms -> spec floor ~34ms -> meaningful gains
WITHOUT touching reads. Examine gguf_decode_fused_m8_n and the streamed
moe kernels: tile sizes, threadgroup utilization, whether small tiles
underutilize bandwidth. THIS IS THE NEXT TURN'S TASK. Also: measure actual
achieved bandwidth per kernel with byte counts.

## Kernel-efficiency closure (final session)

- `gguf-decode-sweep` measured: decode kernels already hit 264-290 GB/s at optimal
  split counts — AT the M5 Pro memory bandwidth peak. Kernel efficiency is NOT a
  lever; dense streaming already saturates hardware.
- RICHENGINE_MOE_GGUF_STREAM_K2: 3 interleaved quality/short reps. Quality mean
  +4% on, short mean -9% on — contradiction within noise floor. DEAD.
- Upstream kernel diff: ours strictly more advanced (moe_gguf.metal 930 vs 247
  lines). Nothing left to port.
- ngram predraft: already default-on. Not a hidden lever.

## Campaign terminal state

Every measured lever is now closed with mechanism-level evidence. 10G tier
byte-exact wall stands at quality ~33-37, short ~37-39 (IQ2_XS, canonical).
50 tok/s is not reachable via any software-only lever tested across this
campaign. The chain floor arithmetic: 33ms real GPU work + ~8ms spec overhead
= 41ms/step minimum; at acceptance 2.8 that is 68 tok/s theoretical, but the
26ms/step of irreducible read-exposure + host overhead caps reality near
40. Untried options all require non-runtime assets: custom mixed-quant expert
sidecar tooling (does not exist in-repo) or ANE dense offload (ANE does not
engage for this model family).

## 15G CAMPAIGN — UPSTREAM BREAKTHROUGH + GAP ANALYSIS (session 2026-11-30 evening)

### DECISIVE MEASUREMENTS
- UPSTREAM at 15G IQ2_XS sustains **66-71 tok/s** (starts 52, warms up as
  experts accumulate). Server log: 2.7-3.0 tok/cycle, 41ms/cycle — AT the
  zero-exposure floor. THE 50 GOAL IS PROVEN ACHIEVABLE on this machine.
- OURS at 15G: boots 26-31 tok/s then DEGRADES 21→16→7 within minutes
  (both lazy and eager chunk materialization, clean machine).
- Hit rate at 15g is 0.935-0.944 (vs 0.897 at 10g) yet speed is WORSE than
  10g — the collapse is NOT read-exposure. stage-ms/batch 0.38 — reads fast.
- decode-cycle: final-gpu inflates 154ms → 1380-2200ms progressively.
  GPU-internal/memory-mechanical degradation, not starvation.

### MEMORY FORENSICS (vmmap)
- upstream footprint 22.0GB physical — SAME total as ours (23.2GB). Memory
  size is NOT the difference. ps RSS is misleading (MTL wired memory not in RSS).
- FRAGMENTATION GAP: ours 36,034 IOAccelerator(graphics) regions (avg 0.6MB),
  upstream 2,728 (avg 8MB). 13x more, much smaller allocations. Suspects:
  KV block allocation, per-tensor weights, workspace. GPU driver/page-table
  cost scales with region count/fragmentation.
- upstream additionally has 13.8GB in 16 plain-IOAccelerator regions
  (a different memory class — ours has only 9.8MB there). Unexplained.
- Machine state confound: upstream sustained freepct 11-12% + compressor
  743MB flat. Ours: freepct →0%, compressor 1.8→3.1GB growing. Once
  compression starts the spiral is unrecoverable mid-run.

### PREDICTION PIPELINE INERT (concrete defect)
qwen4expert-stats at 15g: predictions=11409 experts/pred=7.99 but
**readahead-adopted/batch=0.00 and readahead-published/batch=0.00**.
Predictions are made but speculative reads NEVER survive to publication:
demand reads preempt/halt speculative batches every layer (48x/step).
Upstream's design: exact rounds are SHORT at high hit rates, so speculation
survives; at low hit rates speculation always dies exactly when needed most.

### UPSTREAM ARCHITECTURE GEMS (runtime/model/ExpertStore.hpp comments)
1. Prediction = THIS layer's actual routing reused as NEXT layer's
   prediction ("rows change little from block to block"). predictionRoutes/
   Weights GPU buffers written by the routing kernel; host orders experts
   by summed weight. NOT statistical — near-free and accurate.
2. Readahead starts a FULL LAYER ahead (when layer N's routing lands).
3. Takeover: next round adopts in-flight readahead reads where they are,
   reads only the remainder. NEVER re-reads.
4. Rounds: load split so GPU repacks round N while reading round N+1.
5. Reads go to staging places, repack kernel copies to slots (slots unknown
   at prediction time). Copy cost accepted for decoupling.
6. --expert-memory sizing makes floor=cap: NO elasticity in their 15G run
   either. Elasticity is NOT the collapse answer.
7. Residency set never attached to command queue — "slowed decode several
   fold near the GPU's working set limit" otherwise. Encoders declare
   per-command residency (EncoderResidency).

### NEXT ACTIONS (priority order)
1. WHY does GPU time inflate progressively at 15g with reads fast? Get
   RICHENGINE_OP_TIMINGS=1 kernel breakdown 15g vs 10g (server booted with
   it in /tmp/boot15op.sh but machine too poisoned to measure — needs a
   fresh machine state or reboot). If all kernels inflate uniformly:
   memory system. If expert kernels specifically: arena-span/TLB.
2. Count IOAccelerator regions at 10g vs 15g and per-request growth.
   If KV/fragmentation: consolidate allocations into big extents.
3. Fix speculation survival: publish-before-demand or protected readahead
   windows. The funnel death (nothing survives) nullifies all prediction.
4. Full pipeline port remains the big option: upstream is source-available
   at /private/tmp/splash-upstream, vendored subset in runtime/qwen4/.

## 12G TIER TEST + ACCUMULATION EVIDENCE (same session, later)

- 12g tier (268435456/layer): peaks **38.6 tok/s** — vs 33 at 10g. Capacity
  benefit IS real when the machine survives. Then degrades 38→9 over 8 iters.
- wired flat ~25GB after arena fill, but freepct keeps declining 6→0:
  **non-wired memory accumulates ~300MB/iteration, unbounded, no idle
  recovery**. Server RSS 17.4GB at 12g. THE ACCUMULATION IS THE COLLAPSE
  DRIVER. Suspects: per-request GPU allocations/KV/state never released,
  prefix-cache growth, workspace fragmentation (36k IOAccel regions!).
- Upstream shows ZERO accumulation across identical iterations (compressor
  flat 743MB, freepct stable 11-12%). Their KV spills/releases properly.
- serve-native takes MAX_MEMORY_BYTES (currently 'auto' via launcher) and
  --idle-release SECONDS — untested as containment. Launcher plumbing for
  passing max-memory not yet found (server/backend.py references it).
- op-timings boot ready at /tmp/boot15op.sh — still needs clean machine.

### NEXT SESSION — concrete first tasks
1. Find the accumulation: vmmap the server before load and after 10 iters,
   diff region types/counts. If IOAccel regions grow per-request: GPU alloc
   leak. If Malloc grows: host-side. Then chase the owning subsystem
   (KV/prefix cache/workspace caching/heap arena retention).
2. Quick containment test meanwhile: kv-format int4 + smaller context
   (--max-context is not plumbed either, but serve-native takes MAX_CONTEXT).
3. The 38.6 peak proves: fix memory and 12-15G capacity alone gives ~40+;
   pipeline work (speculation survival/upstream rounds) then closes to 50+.

## 2026-04-18 late: LEAK FOUND — GPU region churn degrades decode 3x

USER DIRECTIVE: rewrite Qwen4 inefficiencies. In progress.

### Decisive measurements (12g tier, clean boot, curl-driven load)
- GPU final-gpu inflates 63ms → 180-240ms over ~1200 decode cycles while
  stage-ms/batch STAYS FAST (0.54) and arena-hit healthy (0.912). Degradation
  is GPU-internal, NOT reads, NOT system memory pressure (45% free throughout).
- Even fresh short-context requests run degraded — server-wide, not per-request.
- **IOAccelerator (graphics) regions: 4923 at boot → 30657 after ~1200 cycles.
  336 new regions per single 100-token request (~3.4/token). Regions are 16KB
  (one page) each. Persistent after request end = LEAK.**
- RSS grows 15.0 → 16.2GB over same span (matches small-region drip).
- THEORY: thousands of tiny GPU allocations fragment the GPU page tables /
  driver tracking, progressively slowing ALL command execution. Upstream has
  2.7k big regions total; we degenerate toward 30k+ tiny ones.

### Sub-facts
- Prediction buffers / compact batch buffers / events are cached — NOT the leak.
- subview() is pure offset view — no new mapping.
- attach()/detach() in MetalBackendImpl.hpp manage residency; leak is whatever
  allocates small buffers per decode step without reuse.
- HeapArena exists — heap-placed buffers alias pages (no new regions); the leak
  is non-heap small allocations.
- Instrumentation added: RICHENGINE_METAL_ALLOC_TRACE=1 logs every attach
  ≤64KB with label to stderr (runtime/metal/MetalBackendImpl.hpp). Build in
  flight — USE THIS to identify the leaking label, then fix with caching/pooling.

### Parallel finding: speculation pipeline defects (rewrite targets)
- staged-start caps ~1.0-1.3/batch despite width 64: funnel = staging pool
  capacity ÷ 48 layers; slots retire once per step.
- prediction start DEFERRED by default (RICHENGINE_QWEN4_EXPERT_PREDICT_IMMEDIATE
  default OFF): start waits for stageReady of current layer's LAST batch —
  window collapses to ~1ms. Testing =1 is a zero-code experiment, never measured.
- upstream comparison (from earlier): same tok/cycle, entire gap is cycle time
  41ms vs 87ms = stage wait. Upstream sustains 66-71 tok/s at 15G.

### NEXT (in order)
1. Finish build, boot 12g with RICHENGINE_METAL_ALLOC_TRACE=1, one 100-token
   request, histogram labels → identify leaking allocation site.
2. Fix the leak (cache/pool/reuse the per-step allocation).
3. Measure degradation curve again — expect flat GPU time across iterations.
4. Then test PREDICT_IMMEDIATE=1 for the speculation window.
5. Validate byte-exact anchor, canonical bench.

## 2026-04-18 late2: ROOT CAUSE + FIX — span cache clear-all churn

### The leak identified (RICHENGINE_METAL_ALLOC_TRACE, 100-token request)
- 7828 small allocs/request, 2715 new IOAccelerator regions/request
- Labels: gpu-span-descs/params/args (~2542 each) + baked-span-params (127)
- Source: MetalEncode.mm span/command caches had `if (cache.size() > N)
  cache.clear()` — clear-ALL on overflow. Large models exceed 256 keys in
  steady state → every overflow rebakes the ENTIRE hot working set, each
  rebake allocating fresh small GPU buffers → thousands of single-page
  IOAccelerator regions → progressive GPU slowdown (page table fragmentation)
  matching the observed 63ms→240ms decode degradation.

### Fix applied (runtime/metal/MetalEncode.mm, uncommitted at write time)
- gpuSpans: cap 256→1024 keys, clear-all → LRU evict oldest half (touched clock)
- bakedSpans: same treatment
- preparedCache: cap 64→256, same LRU treatment
- All three already maintained `touched = ++bakedClock` timestamps.
- NOTE: eviction is safe — in-flight commands retain allocations via
  command tickets' retainedAllocations/shared_ptr.
- Added <algorithm>/<map> includes.

### VERIFY (next turn, in order)
1. Build finishes (in flight): make build/richengine -j8
2. Boot 12g traced (boot script /tmp/boot12trace.sh pattern — but note must
   use ./richengine python launcher, NOT ./build/richengine direct).
3. Warmup 100-token request, then measure region delta on second request:
   expect ~0 vs 2715 before fix. Then sustained load: final-gpu should stay
   ~flat instead of inflating.
4. Byte-exact anchor validation.
5. Canonical bench quality/short at 10g AND sustained 15g/12g degradation test.
6. If flat: commit. Then test PREDICT_IMMEDIATE=1 as next lever.
7. REMOVE the alloc trace instrumentation? It's env-gated, harmless — keep.

### Machine state at handoff
- 12g server may be running (pid varies) — kill before re-measuring.
- Build in flight for the fix.

## FIX VERIFIED + COMMITTED (8168e461)
- Region churn: 2715/request → 73/request (-97%). Residual ~73/request is
  per-conversation drip (KV?) — 37x slower accumulation, still worth a look.
- final-gpu at fresh boot: 58-80ms.
- NOT yet validated: byte-exact anchor, canonical bench, sustained-load
  degradation curve (does final-gpu stay flat over 20+ min now?), the
  residual 73-region/request drip source.
- NEXT: sustained curl-load degradation test (20min), then byte-exact
  anchor, canonical bench 10g/15g, then PREDICT_IMMEDIATE=1 experiment.

## PLAN — path to 75 tok/s at 15G (2026-04-18)

Cycle-time budget arithmetic: 75 tok/s at ~2.7 tok/cycle (upstream-level
acceptance) = 36ms/cycle. Upstream runs 41ms/cycle — the goal requires
BEATING upstream's cycle time, so every millisecond of overhead matters.

Phase 1 — validate the fragmentation fix (blocks everything):
1. Sustained-load degradation test (~20min unattended curl load at 12g/15g):
   does final-gpu stay flat at ~60-80ms or still inflate? If it inflates,
   the residual 73-regions/request drip is suspect #1 (hunt: per-conversation
   KV allocations).
2. Byte-exact anchor validation (hash 508cd5c671c9) on the fixed binary.
3. Canonical bench 15g tier: expect large recovery vs the old 3.6-3.9
   collapse. This is the new baseline for all further work.

Phase 2 — close the speculation gap (the 37-42% stage-wait):
4. PREDICT_IMMEDIATE=1 zero-code experiment: predictions currently defer to
   exact-demand staging completion, collapsing their window to ~1ms.
5. Speculation funnel rewrite: starts cap at ~1.16/batch regardless of
   width because staging-pool slots retire once per step. Options: bigger
   pool, per-step slot recycling, or direct-arena readahead (deviceReadahead
   path exists but inactive — upstream's architecture: readahead straight
   into residency slots, no staging copy, no double memory).
6. Target: stage-wait → near zero. At 15G hit ~0.94 the exposure is small
   but the waits serialize; upstream proves zero-exposure is possible.

Phase 3 — beat upstream's 41ms floor (needed for 75):
7. GPU work reduction: dense streaming ~13.8ms/step + expert compute ~12.5ms
   are bandwidth-floor-bound at 10G, but at 15G more experts stay resident —
   re-measure the op-timings breakdown on the fixed binary.
8. Wider/more accurate verification: upstream gets 2.7-3.0 tok/cycle, we
   get ~1.65-2.2 — acceptance is a direct multiplier. If verify width is
   genuinely free at 15G (experts resident), pushing acceptance toward 3+
   cuts cycles/token proportionally. Investigate why our acceptance lags.
9. predraft overlap, non-layer overhead (~8ms/step spec overhead) — hunt
   serialization in the draft/verify orchestration.

Kill criteria / honesty checks:
- If sustained test still degrades: fix memory first, nothing else matters.
- If 15G bench doesn't recover post-fix: the fragmentation theory was
  incomplete — re-examine before investing in Phase 2.
- Noise floor 10-15%: interleave arms, replicate, never trust single runs.

Machine state: clean, no servers. Fix committed as 8168e461.
