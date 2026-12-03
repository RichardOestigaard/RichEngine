# ANE speculative drafting

Two opt-in Apple Neural Engine accelerators, both lossless: the target's own
verification stays authoritative, so a wrong, stale or missing ANE result
only wastes Neural Engine cycles — it can never change the emitted tokens.

| Flag | Purpose |
|---|---|
| `RICHENGINE_ANE_MEDUSA=<model>` | CoreML artifact whose outputs replace a tree batch's sibling leaves |
| `RICHENGINE_ANE_PREDRAFT=<model>` | CoreML artifact that produces the next step's proposal chain |
| `RICHENGINE_ANE_WAIT_MS=<ms>` | How long encode waits for a predraft result before falling back to the GPU draft (default 3) |
| `RICHENGINE_ANE_DEBUG=1` | stderr diagnostics: predict failures, guard misses |

Artifacts are `.mlpackage`, `.mlmodel` or compiled `.mlmodelc` paths, loaded
with `MLComputeUnitsCPUAndNeuralEngine`.

Shapes below use the compile-time ABI constants rather than one binary's
numbers. The production geometry is four lanes, 16 target verify rows and
15 proposal-token slots. The block-8 verify geometry compiles eight target
verify rows and seven proposal-token slots. DSpark's `block_size=9` is a
model property, not the storage ABI: its proposals occupy the front of the
padded proposal-token storage.

## Medusa leaves (`RICHENGINE_ANE_MEDUSA`)

Requires `RICHENGINE_VERIFY_TREE=1` — the alternates land in the comb's
sibling-leaf rows. Those rows start at `RICHENGINE_TREE_VERIFY_NODES / 2`:
rows 8..14 in the 16-row geometry and rows 4..6 in the 8-row geometry.

Each completed decode step kicks a job on the predictor's serial queue:

- input `hidden`: fp16
  `[RICHENGINE_MAXIMUM_BATCH_WIDTH, RICHENGINE_TARGET_VERIFY_ROWS, H]` —
  every lane's captured verify rows in path order; rows past the lane's
  retained count are zero (`H` = `hiddenSize`, e.g. 5120).
- input `retained`: int32 `[RICHENGINE_MAXIMUM_BATCH_WIDTH]` — the lane's
  retained path length.
- output `leaf_tokens`: int32
  `[RICHENGINE_MAXIMUM_BATCH_WIDTH, RICHENGINE_DRAFT_PROPOSAL_TOKENS]` — one
  alternate token per proposal slot, or `0xFFFFFFFF` for "keep the draft's
  own leaf". Slot *p* is an alternate for the position the chain's row
  *p+1* occupies.

The job writes the token block, then publishes its serial to a shared flag
with release order. A `tree_leaf_patch` dispatch placed after draft
selection and before the tree input pass splices the alternates **only when
the flag's serial matches the one the encode snapshot** — a job still in
flight leaves the draft's second-best leaves untouched, so there is no host
wait. Verified: token-100 splices landed on every step (`mflag` serials
advancing, `tree=[… 100 100]`) with the output hash identical.

## Speculative pre-draft (`RICHENGINE_ANE_PREDRAFT`)

Kicked the moment a batch commits — the job gets true post-acceptance state:

- input `anchor`: int32 `[RICHENGINE_MAXIMUM_BATCH_WIDTH]` — the next
  step's anchor (last emitted token).
- input `position`: int32 `[RICHENGINE_MAXIMUM_BATCH_WIDTH]` — the next
  step's logical position.
- input `hidden`: fp16
  `[RICHENGINE_MAXIMUM_BATCH_WIDTH, RICHENGINE_TARGET_VERIFY_ROWS, H]` —
  same captured rows as medusa.
- input `retained`: int32 `[RICHENGINE_MAXIMUM_BATCH_WIDTH]` — this step's
  retained counts.
- output `proposals`: int32
  `[RICHENGINE_MAXIMUM_BATCH_WIDTH, RICHENGINE_DRAFT_PROPOSAL_TOKENS]` —
  the next step's proposal chain.

At the next encode the runtime waits up to `RICHENGINE_ANE_WAIT_MS` for the
job, then injects its chain into `ProposedTokens` and **skips the draft
embedding and forward** when every lane still holds the predicted anchor and
position and no lane samples. Otherwise the GPU draft runs as usual. A
predrafted batch is always a chain batch (no tree tables exist). The draft
context commit still runs — it is the only writer of the persistent rings —
so ring state stays exact.

This wait is a host-side latency hazard: a slow artifact can add up to
`RICHENGINE_ANE_WAIT_MS` to an encode even when its result is never used.
It is acceptable for experiments, but a production backbone offload should
publish completion through device-visible events instead.

GPU predraft is tried first and is normally adopted, so this legacy hook is
mostly shadowed. Set `RICHENGINE_GPU_PREDRAFT=0` when measuring the hook in
isolation. N-gram predraft remains a separate fallback.

Verified: a constant-token artifact injected every applicable step
(accepted 0, retained 1, 63 batches) while the output hash stayed
`8845173885570541823` — the verify is authoritative; a garbage draft only
costs latency.

## Losslessness

Both paths only ever replace *candidates*. The target logits decide the
emitted tokens; a spliced leaf is checked against the target argmax like
any draft token, and injected proposals pass the same chain acceptance.
Contract requirements for artifacts:

- Emit only valid vocabulary ids — injected tokens reach the embedding
  table.
- Fixed shapes; the runtime always sends all four lanes, zero-padded.
- Legacy `neuralnetwork` artifacts that export integer outputs as fp32 are
  handled (whole floats round-trip to int32).

## Files

- `runtime/model/AnePredictor.{hpp,mm}` — CoreML load, predict, serial queue.
- `runtime/metal/kernels/decode/sampling.metal` — `tree_leaf_patch`.
- `runtime/ops/Sampling.{hpp,cpp}` — `addTreeLeafPatch`.
- `runtime/model/RuntimeAne.mm` — conversion, `kickAnePredictors`,
  `applyAnePredraft` and predictor-job lifetime.
- `runtime/model/Runtime.mm` — env flags, patch dispatch, draft-forward
  skip.

## Learning-free predraft (RICHENGINE_NGRAM_PREDRAFT)

`RICHENGINE_NGRAM_PREDRAFT=1` enables prompt-lookup drafting with no model at
all. Each lane keeps its token stream (prompt seeded at admission, target
selections appended at commit) plus a last-two-occurrences index over its
3-grams. At encode time the runtime follows the most recent earlier
occurrence of the stream's closing 3-gram — preferring the candidate with
the longest backward extension — and injects its followers into
`ProposedTokens`, skipping the draft embedding and forward exactly like an
ANE predraft hit. `RICHENGINE_NGRAM_DEBUG=1` prints per-lane match counts.

Rules:

- Every lane must produce at least one follower — a lane without a match
  keeps the GPU draft for the whole batch.
- Greedy lanes only, same as the ANE predraft (injected proposals carry no
  probabilities). Constrained batches keep the draft's own path.
- Remaining slots repeat the last follower; a duplicate only loses its row.

Expectation: wins on repetition-heavy work (echo, code edits, RAG,
summarization — copied spans match 3-grams at high rates), and is a no-op
on novel text. On an echo prompt the server logged 6 injections with
byte-identical output. On the decode benchmark (novel text) it never
fired — throughput and hash unchanged.

Measured (`decode-profile --prompt-file`, 868-token echo prompt, B1):
~65% of cycles injected, 67.70 -> 61.57 fused GPU ms/cycle (-9.1%) and
118.1 -> 127.9 tokens/gpu s (+8.3%). The ~6 ms saved per hit is the whole
draft embedding + forward + selector segment; the host-side lookup is
microseconds and synchronous, so wall time tracks GPU time.

### Rejected: draft-tail reuse

Reusing the unrejected proposal tail (Ouroboros-style) was implemented
and measured, then removed: under greedy argmax a rejection means the
draft's whole continuation was conditioned on its own wrong belief — the
tail inherited ~1% acceptance and self-regenerated each step, collapsing
throughput to ~17 tok/s. The tail only makes sense for sampled rejects,
which the predraft path already excludes.

## Files

- `runtime/model/AnePredictor.{hpp,mm}` — CoreML load, predict, serial queue.
- `runtime/metal/kernels/decode/sampling.metal` — `tree_leaf_patch`.
- `runtime/ops/Sampling.{hpp,cpp}` — `addTreeLeafPatch`.
- `runtime/model/RuntimeAne.mm` — conversion, `kickAnePredictors`,
  `applyAnePredraft` and predictor-job lifetime.
- `runtime/model/Runtime.mm` — env flags, `applyNgramPredraft`, patch
  dispatch, draft-forward skip, n-gram history seed/append.
- `dev/tests/ngram_probe.py` — live-server check: echo prompt injects,
  output identical with and without the flag.

## Experimental DSpark backbone (RICHENGINE_ANE_DSPARK)

`RICHENGINE_ANE_DSPARK=/path/to/backbone.aimodel` opts into the fixed-shape
CoreAI DSpark backbone. The artifact boundary starts after draft embedding
and ends after final normalization; embedding, the vocabulary head, Markov
selection, target verification and every fallback remain on the GPU. The
artifact requires a `.anedspark.json` sidecar describing its versioned lane,
row, ring and head contract. The first implementation supports one execution
lane, greedy unconstrained text-only batches and fp16 CoreAI transport.

The runtime maintains fp16 shadow K/V rings beside the canonical bf16 draft
rings. Prefill and decode commits update those shadows on the GPU; snapshots
still serialize only the canonical rings. ANE completion uses shared-event
handoff rather than a host readback. `RICHENGINE_ANE_DEBUG=1` logs each
backend decision and its rejection reason. `/status` exposes lifetime
`ane_dspark` batch, fallback and failure counters.

Current validation status: the runtime-quantized Q4 artifact is active
end-to-end and matches the GPU draft's controlled rollout exactly. The
composite-SDPA artifact preserved the same emitted text, drafted 127 tokens,
accepted 32 tokens and reproduced the GPU draft's 25.2% acceptance. Target
verification preserves correctness. The production exporter uses a compact
2048-slot logical shadow ring rather than the runtime's 4096-slot physical
ring. Positions are stored modulo each ring; RoPE already encodes absolute
position, and the additive mask uses the same compact slot indexing. Prefill
writes only the newest row when a long span aliases a compact slot.

Compacting the ring halves the artifact's K/V input from about 40 MiB to
20 MiB per evaluation. Early measurements appeared to show a 4.7 ms p50, but
those runs were compiler-cache confounded: the first 2048-slot compile happened
while the disk was full, ANE compilation failed, and CoreAI reused an MPSGraph
GPU specialization. Explicit GPU-preferred runs exposed the same 5 ms timing.
A fresh Neural Engine specialization instead contains ANE regions and reports
`GPU adapter present = NO` in its cache manifest.

The manually decomposed attention graph measures about 24.9 ms p50 at 2048
slots. Exporting attention through `torch.nn.functional.scaled_dot_product_attention`
is the decisive graph optimization: CoreAI lowers it to a composite operation,
and the resulting artifact measures about 3.8-4.2 ms p50 with the same 20 MiB
input. Handoff and GPU-side input/output conversion add only about 0.17 ms.
This composite path is validated end-to-end as described above. Use
`--composite-sdpa` together with `--pretranspose` when exporting dense fp16;
omit `--pretranspose` and add `--split-projections --opt-fp8` for the smaller
FP8 variant. An additional
composite-RMSNorm experiment compiled correctly but measured about 4.1 ms, no
better than composite SDPA alone, so it remains opt-in rather than recommended.

Compression remains unfavorable for latency on this workload. Affine Q4
shrinks the artifact substantially but measures about 41.7 ms because
dequantization is real ANE work. Exact palettized Q4 fails in ANE inference,
and the native FP4 toolchain crashed during evaluation. CoreAI FP8 E4M3 is
more successful but still not a latency win: a per-channel compressed artifact
shrinks from about 460 MiB to 231 MiB, executes as a true ANE specialization,
preserves exact emitted text and acceptance, and measures roughly 3.7 ms —
within noise of the dense fp16 artifact. FP8 therefore halves artifact size but
does not solve decode latency. It requires `--split-projections` and cannot be
combined with `--pretranspose`; fused or pretransposed FP8 exports currently
hit MPSGraph canonicalization failures.

End-to-end speed still favors the GPU draft on an otherwise idle machine. A
controlled 64-token rollout reached roughly 166 tok/s with the composite ANE
artifact versus roughly 200 tok/s for GPU drafting, with identical emitted
text and acceptance. GPU predraft adoption itself works (`64 adopted, 7
rejected` in one three-request run). `RICHENGINE_DECODE_TIMING=1` now reports
settled predraft command timing. The complete GPU predraft costs about 2.08
GPU-ms and 2.24 wall-ms. The corresponding composite-ANE predraft command
costs about 5.09 GPU-ms and 5.27 wall-ms because the command serializes the
ANE evaluation, input conversion, output copy and GPU head/selector. Subtracting
the measured 4.0 ms backbone suggests the GPU backbone itself costs roughly
one millisecond, although that decomposition is inferential rather than a
separate kernel measurement. The remaining loss is also structural: the next
draft depends on the just-verified anchor, so the backbone remains in the
decode dependency chain even when the predraft command overlaps host encode
and submission work.

Controlled contention measurements show that the ANE does not isolate the
backbone from unified-memory bandwidth pressure. A continuous q4k 8192x8192
prefill-shaped GPU load slowed a decode-shaped q4k 8192x8192 probe from about
0.175 ms to roughly 0.90-0.95 ms. The same load slowed the FP8 composite-ANE
artifact from about 3.7 ms idle to 19-43 ms busy, with large variance. This
does not mean ANE execution occurs on the GPU; fresh cache manifests still
report no GPU adapter. It means the ANE artifact's memory traffic competes for
the same package bandwidth.

End-to-end contention measurement confirms that result. Interleaving idle and
busy phases inside each server, with memory pressure normal and acceptance
unchanged at 42 of 185 drafted tokens, the GPU draft median fell from about
184 tok/s idle to 17 tok/s busy. The FP8 ANE draft median fell from about 92
tok/s idle to 9.3 tok/s busy. Excluding the first GPU-load ramp request does
not change the ordering: stable busy throughput remained roughly 15-19 tok/s
for GPU drafting versus 9-12 tok/s for ANE drafting. ANE idle throughput was
more variable, but every busy ANE request remained slower than the stable busy
GPU requests. Thus ANE drafting is not a contention workaround; verification
still uses the GPU, and both engines share package memory bandwidth.

`dev/benchmarks/power_metrics.py` is the power-measurement wrapper. It uses
`sudo -n powermetrics`, never prompts for a password, emits plist-parsed JSON
and reports CPU, GPU, ANE and combined mean power plus integrated energy.
Cache credentials first with `sudo -v`. Example:

```sh
sudo -v
.venv/bin/python dev/benchmarks/power_metrics.py --output /tmp/power.json -- \
  .venv/bin/python dev/tests/test_ane_dspark_runtime.py
```

Power comparison is still unmeasured on this machine because root credentials
are unavailable to the agent. That measurement is the remaining possible
product gate: latency favors the GPU draft, measured bandwidth contention also
favors the GPU draft, and FP8 mainly reduces memory footprint.

Tiered short-ring prototypes did not help the manually decomposed graph: a
fresh 512-slot artifact measured about 17 ms p50 despite only 5 MiB of K/V
input, and 1024 slots measured roughly 22 ms. Composite SDPA changes scaling
only modestly. Fresh composite measurements clustered around 4.0-4.9 ms at
2048 slots, 3.6-4.1 ms at 1024 slots and 3.5-4.3 ms at 512 slots, with
substantial thermal/downclocking noise between process lifetimes. Halving K/V
input from 20 MiB to 10 MiB is therefore nearly noise, while even the 5 MiB
512-slot variant saves at most roughly half a millisecond in favorable runs.
The artifact's dense fp16 projection weights dominate every evaluation. Rings
smaller than the draft's trained 2048-token window are also an acceptance or
quality trade-off, so tiered short rings are not worth pursuing before weight
compression.

`RICHENGINE_ANE_DSPARK` forces second-command predraft overlap off by
default because the original 4096-slot artifact reproducibly exposed a Metal
completion stall. With compact artifacts, controlled overlap runs completed
without stalls and preserved exact acceptance, but overlap did not improve
composite-SDPA throughput. It can be re-enabled experimentally with
`RICHENGINE_ANE_DSPARK_OVERLAP=1`. It remains opt-in because the earlier
failure was driver-ordering dependent, and because the current serialized
dependency chain still leaves ANE drafting slower than the GPU draft on an
otherwise idle machine.

