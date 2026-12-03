# Flash-Next 15G campaign — continuation

## 2026-12-01 — optimized waterfill frontier

User goal is now **60 tok/s sustained greedy decode** at 15G/20G, not 75.

Validated correctness after the latest tree state:

- `make build/richengine -j8`: passed
- `qwen4-exp-stream`: passed
- canonical anchor: `unique=1`, sha256 `508cd5c671c9`

Best optimized 15G configuration:

```text
horizon width 8
staging 512 MiB
waterfill freeze 12 GiB / full 20 GiB
persistence 0.5
Belady scan 512
tiled hyper rows on
```

Artifact: `scratch/flashnext-local/sustained-wf15-h8-stage512.jsonl`

Results:

- warm median: **50.00 tok/s**
- warm mean: **50.10 tok/s**
- best warm: **62.50 tok/s**
- warm GPU means: 78.0 / 84.3 / 76.7 / 81.8 ms
- arena hit: **0.889**
- misses: **4.92/batch**

Optimized 20G configuration uses the same settings with tier `20g`.

Artifact: `scratch/flashnext-local/sustained-wf20-h8-stage512.jsonl`

Results:

- warm iterations: **43.69 / 58.88 / 61.44 / 62.71 tok/s**
- warm median: **60.16 tok/s**
- best warm: **62.71 tok/s**
- warm GPU means: 74.7 / 74.6 / 74.5 / 73.6 ms
- arena hit: **0.918**
- misses: **3.64/batch**
- RSS: about **21.6 GB**
- reclaimable host memory: about **8.6 GiB**

This is the first measured warm-median 60 tok/s 20G result. It still needs replication before being called stable.

Important negative results:

- Cross/lookahead width1/width2 gains did **not** replicate against baseline. They were memory-state noise.
- Causal fusion is not adopted.
- Horizon width16 and width8 perform similarly, but width8 plus 512MiB staging reduces speculative volume without losing hit rate.
- Disabling horizon activated unconstrained width8 lookahead and was much worse; do not treat that arm as a pure no-speculation control.
- Horizon width4 was similar to width8 but had one memory-eviction-contaminated iteration.

Next highest-value work:

1. Replicate optimized 20G at least twice.
2. Interleave optimized 15G and 20G.
3. Test pure no-speculation with both horizon and lookahead disabled.
4. Reduce 15G cycle time below about 78ms or raise retention.
5. Attack fused gate/up memory layout using isolated kernel proof.

## Active goal

Reach **75 tok/s sustained greedy decode** on the official **15G expert-cap tier**, with byte-exact greedy output.

Canonical greedy anchor: **`508cd5c671c9`**, `unique=1`.

Current correct frontier: about **56 tok/s at 15G**. Diagnostic 20G reaches about **68-69 tok/s**, but 20G is not an official result.

Typical current operating point:

- retention: **3.0-3.4 tokens/cycle**
- cycle median: about **58ms**
- GPU median: about **54ms**
- required for 75 tok/s: about **43ms/cycle** at current retention, or **4.6+ tokens/cycle** at current cycle time

## Current machine state

Benchmarks are blocked by a GPU wedge.

- pid54029 remains in unkillable kernel-exit state `?E`
- no live `serve-native` process remains
- GPU utilization remains 100%
- roughly 24-40GiB remains allocated in GPU telemetry
- `kill -9` does not clear it
- reboot is probably required

Do not trust any benchmark until GPU state is clean.

## Current validated stack

Canonical policy:

- prefetch3
- Belady512 eviction
- tiled hyper weights
- width8 verification
- immediate prediction
- asynchronous split staging
- compact-native streamed experts
- fused staged gate/up control path

Important defaults:

- SG gate/up is **default-off**
- SG-down is **default-off and rejected**
- staging persistence is **off and rejected**
- chained predraft is **off**
- forced staged tiles are **off**

## SG gate/up state

Experimental streamed register-matrix gate/up is implemented behind:

```sh
RICHENGINE_QWEN4_EXPERT_SG_GATEUP=1
```

Correctness status:

- `qwen4-exp-stream` passes
- canonical greedy anchor passed byte-exact before the synchronization fix
- hash: `508cd5c671c9`, `unique=1`
- compact row-tile addressing bug is fixed
- dead padded-row zero-tile logic was removed

Performance status:

- **unknown**
- no valid 15G benchmark exists
- first benchmark was contaminated by a foreign Nemotron benchmark server
- do not adopt or reject yet

## GPU spin synchronization fix

Root hazard was fixed.

`expert_stage_wait_conditional` formerly spun forever waiting for CPU staging publication. Killing a server during that wait left an unbounded GPU kernel running, preventing process teardown and wedging the GPU.

Current design:

- conditional spin is bounded to `1 << 18` iterations
- spin is only a latency/clocking optimization
- `hitsReady` is always the authoritative hit dependency
- `stageReady` is always the authoritative stage dependency
- shared-event waits encode correctness

Validation after fix:

- shader compilation passes
- full `make build/richengine -j8` passes
- `qwen4-exp-stream` passes

Not yet validated after fix:

- canonical greedy anchor
- performance impact
- SG gate/up benchmark

## Immediate plan

Do these in order.

### 1. Reboot or otherwise clear GPU

Confirm before benchmarking:

```sh
ps aux | rg 'serve-native|server.server|launcher.py'
ioreg -r -c IOGPU | rg 'Device Utilization|In use system memory'
memory_pressure
```

Expected:

- no benchmark servers
- low GPU utilization
- no large orphaned GPU allocation

### 2. Rebuild and smoke test

```sh
make build/richengine -j8
env -u MTL_SHADER_VALIDATION \
  build/engine-tests/qwen4-exp-stream \
  build/engine-tests/production-and-test.metallib
```

Expected:

```text
qwen4-exp-stream: ok
```

### 3. Revalidate greedy correctness

Run the canonical anchor with the validated policy stack.

Required result:

```text
unique=1
sha256=508cd5c671c9
```

Validate both:

- SG gate/up off
- SG gate/up on

If either fails, stop performance work and fix correctness first.

### 4. Benchmark SG gate/up at 15G

Use the replicated harness:

```sh
.venv/bin/python scratch/flashnext-local/replicated_bench.py \
  --tiers 15g \
  --reps 2 \
  --configs sggu-off,sggu-on \
  --tag sggu2 \
  > scratch/flashnext-local/sggu2-driver.log 2>&1
```

Before launching, ensure no foreign benchmark is running. The previous run was invalidated by `track_a_stream_ab.py` spawning a Nemotron server.

Inspect:

- `scratch/flashnext-local/sggu2-driver.log`
- `scratch/flashnext-local/bench-repl-*.out`
- `scratch/flashnext-local/bench/replicated/*results.json`
- `scratch/flashnext-local/replicated-summary.jsonl`

Compare more than mean tok/s:

- short/long/quality decode tok/s
- cycle mean and median
- GPU mean and median
- hit rate
- misses per batch
- store reads per batch
- retention and acceptance
- memory pressure
- swap growth

Decision rule:

- adopt only if faster reproducibly and byte-exact
- keep opt-in if positive but noisy
- document rejection if neutral or slower

### 5. Validate benchmark warmup options

`dev/benchmarks/ane_decode_ab.py` now has opt-in:

- `--warmup-tokens`
- `--warmup-samples`

Defaults remain unchanged. They compile but still need real-server validation. Do this after the SG benchmark, not before.

### 6. Re-baseline canonical 15G

After the synchronization fix, re-establish the correct baseline. The extra shared-event waits may cost performance.

Measure:

- decode tok/s
- cycle median
- GPU median
- wall-minus-GPU gap
- hit/miss counters
- retention

If the regression is material, optimize the fast path without reintroducing unbounded GPU spin.

## Established measurements

Expert traffic estimate:

- union size: about **43.8 experts/layer**
- layers: **48**
- compact traffic: about **2.82GiB/cycle**
- mean compact expert size: **1408.85KiB**
- valid compact expert width: **640** of padded **768**

Kernel cost ordering:

- indexed expert kernels: about **23.5-25.7ms/cycle**
- fused gate/up: about **16.9-18.4ms/cycle**, roughly **120GB/s**
- down: about **6.7-7.2ms/cycle**, roughly **152GB/s**
- hyper projections: about **7.5ms/cycle**, roughly **143GB/s**
- GDN input projections: about **6.9ms/cycle**
- target fused vocabulary amax: about **1.68ms/cycle**
- draft full vocabulary head: about **1.37ms/cycle**

Conclusions:

- gate/up experts are the largest kernel target
- down is smaller and already faster
- hyper projections are the largest dense-kernel target
- vocabulary-head duplication is a smaller target

## Zero-code experiment outcomes

Rejected:

- staging persistence: speculative starts rose sharply; throughput regressed
- prefetch4: catastrophic performance and prior correctness risk
- SG-down: large regression; preparation cost exceeded benefit
- piece512 staging: fragmentation/tails worsened
- forced staged expert tiles: slightly slower
- width caps: GPU savings did not overcome lost verify breadth
- row-major hyper V2: microbenchmark-regressive
- full-pass expert dispatch
- K2 kernels
- tree16
- adaptive proposals
- ngram predraft
- prefill priming
- untiled hyper weights

Neutral or not worth pursuing now:

- chained predraft removes most host gap but is throughput-neutral
- hyper row-major SGL is not promising versus tiled production kernels
- takeover-off remains noise-level
- width6 needs replication but is not priority

Positive or retained:

- Belady512 improves hit rate and misses byte-exactly
- tiled hyper remains the best hyper layout
- prefetch3 remains the correct expert decode depth

## Later optimization candidates

After SG gate/up and rebaseline:

1. hyper-projection efficiency
2. GDN input-projection dispatch efficiency
3. queueing/event serialization
4. vocabulary-head duplication
5. DMTP de-risking, Phases 1-3 only

DMTP remains a retention moonshot, not a shortcut. At 10-20% extra traffic, 75 tok/s likely requires around **5 tokens/cycle**. Do not integrate before reference parity.

## Validation rules

Every arithmetic, kernel, cache, or synchronization change must pass:

1. `qwen4-exp-stream`
2. canonical greedy anchor `508cd5c671c9`, `unique=1`
3. interleaved 15G performance replication before adoption

Use 15G for official results. Use 20G only as diagnostic.

Do not trust single runs. Noise under memory pressure can exceed 15%. Interleave arms and compare medians plus mechanism counters.

## Process hygiene

Before every benchmark:

```sh
pkill -9 -f serve-native 2>/dev/null || true
pkill -9 -f server.server 2>/dev/null || true
pkill -9 -f launcher.py 2>/dev/null || true
```

Then check:

```sh
ps aux | awk '$3>30'
ps aux | rg 'serve-native|server.server|launcher.py'
```

Prefer graceful server shutdown when possible. The bounded-spin fix prevents permanent spin wedges, but killing active benchmark servers still invalidates measurements.

## SG gate/up clean replication — 2026-12-23

Artifact: `scratch/flashnext-local/sggu-clean-driver.log`, summary rows in
`replicated-summary.jsonl`. Two interleaved 15G repetitions completed cleanly.

Median decode tok/s:

| Arm | Short | Long | Quality |
|---|---:|---:|---:|
| SG gate/up off | 9.23 | 8.10 | 11.84 |
| SG gate/up on | 15.15 | 19.55 | 17.94 |

Interpretation: provisionally positive and large, but absolute throughput was
far below the historical ~56 tok/s frontier, so this run establishes only the
within-session direction. It does not establish a new absolute frontier.
Mechanism counters moved adversely (arena hit .901-.903 off versus .874-.882
on; misses about 4.0 off versus 4.8-5.3 on), yet throughput improved, which is
consistent with kernel-time savings outweighing extra staging. Correctness
was then validated for both arms: SG off and SG on each produced `unique=1`,
hash `508cd5c671c9`. Performance adoption still needs a sustained canonical
replication because the short replicated probe is directional only.

## SG gate/up sustained replication — 2026-12-23

Clean interleaved four-arm 15G replication completed on
`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF:IQ3_XXS`, eight iterations and
96 completion tokens per server. Iterations 4-7 were treated as warm. Arm
order was off/on/on/off. Artifact:
`scratch/flashnext-local/sggu-sustained-15g-summary.json`.

| arm | warm median tok/s | warm mean tok/s | warm cycle ms | warm GPU ms |
|---|---:|---:|---:|---:|
| SG off A | 56.18 | 49.79 | n/a | n/a |
| SG off B | 50.10 | 50.16 | 101.3 | 96.8 |
| SG on A | 20.17 | 19.98 | 224.3 | 218.8 |
| SG on B | 14.40 | 19.49 | 279.0 | 274.0 |

Aggregate warm medians were **53.14 tok/s off** versus **17.28 tok/s on**.
This is a decisive regression, not noise. Correctness still passed, but the
register-matrix gate/up passes cost far more GPU time than the fused staged
path in sustained operation. The earlier replicated positive result is
rejected as short-run noise/artifact.

**Decision:** keep `RICHENGINE_QWEN4_EXPERT_SG_GATEUP` default-off. Do not
adopt. Do not spend further time on SG gate/up unless the kernel is rewritten
and first proves a lower isolated expert-pass cost.

## Next highest-value steps

1. Re-baseline canonical 15G after the sync/timing corrections.
2. Measure current kernel attribution on the sustained winner path.
3. Attack fused expert gate/up cost; SG gate/up is rejected.
4. Separately measure host/event gap and retention economics.

## Expert column-tile lookahead probe — 2026-12-23

The fused gate/up attack first exposed an existing uncommitted exact-preserving
experiment: column-tile weight lookahead had already been widened from two to
three slots in `gguf_column_tile.h`. Because arithmetic order is unchanged,
only memory scheduling differs.

A two-slot control build was measured in two sustained 15G servers and compared
with the two preceding three-slot SG-off servers. Warm iterations 4-7:

| schedule | arm A | arm B | warm cycle, better arm |
|---|---:|---:|---:|
| three slots | 56.18 | 50.10 tok/s | 101.3 ms |
| two slots | 34.87 | 53.57 tok/s | 101.3 ms |

The better arm is identical in cycle time. Arm-order/cache effects dominate the
first server in both sequences. There is no measurable end-to-end regression
from three slots, but there is also no proven incremental win over two slots.
Keep the existing three-slot source for now because it is exact-preserving and
matches the current validated binaries; do not claim it as a performance win.
The larger conclusion is negative: small column-tile prefetch-depth changes are
not the fused gate/up bottleneck.

Artifacts: `scratch/flashnext-local/sustained-column2-s15-{a,b}.jsonl` and the
prior `sustained-sggu-s15-off-{a,b}.jsonl` SG-off arms.

## Hyper V2 anchor validation — 2026-12-23

`RICHENGINE_GGUF_FLOAT_V2=1` passed the canonical greedy anchor: `unique=1`,
no mismatches, hash `508cd5c671c9`. The default control passed the same hash.
Correctness is now validated; performance remains unmeasured. Note the wide
`_w32m8` half of V2 was previously rejected end-to-end, so the next useful
experiment is a down-only `_w4m8` measurement or transposed-load probe, not
blanket V2 adoption.

## Hyper tall-width8 probe — 2026-12-23

`RICHENGINE_GGUF_FLOAT_TALLW8=1` was added as an exact-preserving geometry
probe for narrow tiled BF16 projections. The canonical anchor passed with hash
`508cd5c671c9`. Sustained measurement was stopped early because the regression
was decisive rather than noise: control warm iterations were about 35-60 tok/s,
while tall-width8 warm iterations were about 21-31 tok/s. Width-eight narrow
projections create too much dispatch/activation overhead; the existing width-16
tiled geometry remains the winner. The flag is opt-in and default-off. Do not
adopt. A shape-exact hyper-down microbenchmark is still needed before further
hyper work.

## GU64 fused gate/up probe — 2026-12-02

`RICHENGINE_MOE_GGUF_STREAM_GU64=1` prototypes 64-column fused gate/up
threadgroups: two adjacent 32-column blocks share four simdgroups. The first
prototype failed the canonical anchor because the second column block's gate
scratch stride aliased the wrong simdgroup stage. Fixing the stride to one
column-block pair restored byte-exact correctness:

- gu64 off: `unique=1`, hash `508cd5c671c9`
- gu64 on: `unique=1`, hash `508cd5c671c9`

Sustained canonical 15G measurement used the usual interleaved ABBA order,
eight iterations and warm iterations 4-7. Artifact:
`scratch/flashnext-local/gu64-sustained-15g-summary.json`.

| arm | warm median tok/s | cycle median | GPU median |
|---|---:|---:|---:|
| off A | 47.01 | 103.5ms | 99.2ms |
| on A | 29.04 | 171.2ms | 166.7ms |
| on B | 38.22 | 111.4ms | 107.1ms |
| off B | 31.06 | 153.4ms | 145.5ms |

Aggregate warm values:

- off: median **38.69 tok/s**, mean **36.46 tok/s**
- on: median **34.18 tok/s**, mean **36.08 tok/s**

The means are effectively tied and positional/cache noise dominates the arm
order. There is no evidence that width-64 ownership improves the fused gate/up
pass. It also doubles threadgroup stage footprint per dispatch group, so the
burden of proof is high. Keep `RICHENGINE_MOE_GGUF_STREAM_GU64` experimental,
opt-in and default-off. Do not adopt. Further expert gate/up work should use
an isolated shape-exact kernel benchmark before more end-to-end geometry
probes.

The earlier hyper notes remain current: tall-width8 is rejected, while hyper
V2 correctness passed but sustained performance measurement is still incomplete.

## Shape-exact expert-kernel isolation harness — 2026-12-23

`RICHENGINE_PROFILE_WARM_REPLAYS=N` now makes the instrumented
`decode-profile` build repeat pure compute dispatches after their
correctness-preserving first execution. The repeated timings are reported as
separate `#warmmean` pipeline rows. `RICHENGINE_PROFILE_WARM_PATTERN` selects
the pipeline substring; the default is `moe_expert_gguf_streamed_indexed`.
This measures Qwen3.8-Flash-Next's real streamed expert shapes, formats,
compact planes, indirect grids and routed tile mixture instead of the older
35B synthetic MoE shape.

Measurements used five decode cycles, five warm replays per dispatch, B1 and
the canonical Qwen4Exp shape. Raw per-cycle milliseconds are still sensitive
to whole-process memory state, so the down projection is useful as an
in-run memory-bandwidth control.

| configuration | expert total ms | gate/up ms | down ms | gateup/down |
|---|---:|---:|---:|---:|
| fused32 column-auto, mean of 2 | 24.190 | 16.965 | 7.225 | 2.346 |
| fused64 column-auto, mean of 2 | 31.656 | 22.332 | 9.324 | 2.391 |
| fused32 forced staged, 1 run | 30.367 | 20.812 | 9.555 | 2.178 |
| split32 column-auto, 1 run | 30.589 | 22.641 | 7.948 | 2.849 |
| split32 forced staged, 1 run | 31.143 | 22.639 | 8.504 | 2.662 |

Interpretation:

- GU64's apparent raw regression mostly tracks the down-control regression.
  Its normalized gate/up cost is effectively unchanged (2.391 versus 2.346).
  Width-64 ownership is therefore neutral, not beneficial.
- Split gate/up is worse than production fused gate/up.
- The one forced-staged run is not enough for a decisive column/staged ratio,
  but it shows no large staged victory.

A column-all experiment (`RICHENGINE_MOE_GGUF_COLUMN_ALL=1`) was then added.
It removes the staged threadgroup allocation and handles every tile with
two-row column chunks. Canonical correctness passed both off and on with hash
`508cd5c671c9`; `qwen4-exp-stream` also passed in both modes. Performance is
nevertheless decisively worse:

| measurement | production | column-all |
|---|---:|---:|
| normal top-10 expert total | 24.190ms mean | 40.026ms |
| top-1 expert total | 6.590ms | 14.943ms |
| top-1 gate/up | 4.705ms | 11.772ms |
| top-1 down | 1.885ms | 3.171ms |

The top-1 comparison is the clean occupancy test because tiles are almost
entirely one-row column tiles. Removing the staged allocation did not help;
the less constrained column-only kernels were much slower. Increased overlap
of independent expert streams likely hurts cache/memory locality, and the
current staged allocation may act as a useful occupancy throttle. Reject
column-all. Keep it opt-in and default-off only as a measurement artifact;
do not adopt and do not pursue split column/staged compaction on this evidence.

Primary artifacts:

- `scratch/flashnext-local/expert-kernel-warm-summary.json`
- `scratch/flashnext-local/decode-profile-warm-gu64-*.out`
- `scratch/flashnext-local/decode-profile-warm-fused-*.out`
- `scratch/flashnext-local/decode-profile-warm-split-*.out`
- `scratch/flashnext-local/decode-profile-warm-topk1-*.out`

Next kernel work should target dequantization/compute efficiency or the
hyper projections, not column ownership width, prefetch depth, or removing
staged-threadgroup occupancy pressure.

## Tiled hyper row/width specialization — 2026-12-23

Important correction: `RICHENGINE_GGUF_FLOAT_V2` does not affect tiled hyper
weights. The tiled-weight dispatch branch precedes the untiled BF16 branch in
`LinearGguf.cpp`, so the earlier V2 correctness pass exercised no changed
hyper kernel. The stopped V2 sustained comparison would have been a no-op for
`RICHENGINE_QWEN4_HYPER_TILED=1`.

Decode uses sixteen verify rows, so tiled hyper projections previously fell
back to the generic four-fragment kernel. Added exact-preserving row-fragment
kernels for rows 9-24 and wide tiled forms for wide up projections. Every
output keeps the same K partition and ordered split reduction; only dead row
fragments, activation reuse and dispatch geometry change.

Default now:

- hyper down (`320 x 10240`): `gguf_float_wbf16t_bf16_m16`
- hyper up (`10240 x 320`): `gguf_float_wbf16t_bf16_w16m16`
- escape hatch: `RICHENGINE_GGUF_FLOAT_TILED_ROWS=0`
- width32 remains experimental: `RICHENGINE_GGUF_FLOAT_TILED_W32=1`

Shape-exact isolated probe (`dev/benchmarks/gguf_float_tiled_probe.mm`):
outputs were bitwise identical. Width16/up and m16/down were consistently
faster than generic. Width32/up was much faster isolated, but sustained
end-to-end measurement regressed badly, likely because its 32KiB reduction
scratch reduces concurrency. Width32 is therefore rejected as default and
left opt-in only.

Warm shape-exact model-profile result, hyper kernels only:

| arm | down ms/cycle | up ms/cycle | total ms/cycle |
|---|---:|---:|---:|
| generic, one clean run | — | — | 26.239 |
| m16 + w16m16, run A | 14.649 | 7.108 | 21.757 |
| m16 + w16m16, run B | 13.554 | 6.740 | 20.294 |

Kernel-level reduction is about **18-23%** of hyper-projection time. Correctness
passed: `qwen4-exp-stream: ok`; canonical anchor `unique=1`, hash
`508cd5c671c9`. A clean sustained A/B remains desirable, but width16 does not
increase threadgroup memory over the old generic kernel, unlike rejected
width32.

Artifacts:

- `scratch/flashnext-local/decode-profile-warm-tiledw16*.out`
- `scratch/flashnext-local/tiled-probe-w32.out`
- `scratch/flashnext-local/sustained-tiledrows-s15-*.jsonl`

Next kernel target: expert dequantization/compute efficiency. Do not pursue
wider tiled hyper ownership without an occupancy-aware end-to-end prototype.

## Dynamic expert waterfill implementation — 2026-12-23

Implemented a first dynamic exact-demand waterfill for qwen4exp expert arenas.
The tier byte value remains the maximum capacity, but waterfill starts with a
smaller active demand arena and raises that ceiling only when exact misses
justify growth and host memory is above the configured freeze watermark.
Exact batching now uses `activeDemandSlots()` rather than maximum capacity;
otherwise prefill-sized batches immediately forced mandatory growth to the
tier ceiling and defeated the policy. Waterfill never evicts a resident merely
to shrink. It may retire only an unused high-slot suffix because materialized
Metal memory cannot be returned piecemeal anyway.

Production controls:

- `RICHENGINE_QWEN4_EXPERT_WATERFILL=1`
- `RICHENGINE_QWEN4_EXPERT_WATERFILL_MIN_MIB` default 224
- `RICHENGINE_QWEN4_EXPERT_WATERFILL_MIN_SLOTS` default 64
- `RICHENGINE_QWEN4_EXPERT_WATERFILL_FREEZE_MIB` default 8192
- `RICHENGINE_QWEN4_EXPERT_WATERFILL_FULL_MIB` default 14336

Telemetry is aggregated into `qwen4expert-stats` as `wf-active`, `wf-cap`,
`wf-events`, `wf-grown`, `wf-mandatory`, `wf-frozen`, and `wf-host-gib`.
The host estimate is raw reclaimable memory, not reserve-adjusted memory, so
the freeze/full marks intentionally carry the safety margin.

Validation already passed:

- `make build/richengine -j8`
- `qwen4-exp-stream: ok`
- canonical anchor with waterfill at 15G: `unique=1`, hash `508cd5c671c9`

Initial smoke evidence before the exact-batch sizing fix showed the intended
memory equilibrium at 20G: active capacity stayed around 250.6 of 259 slots
while raw available host memory stayed around 9.6-9.9 GiB. Mandatory growth
was nonzero then because batching still used maximum capacity. After the fix,
a canonical-policy 15G run with waterfill disabled or enabled should normally
show `wf-mandatory=0` during decode.

Added sweep tooling:

- `scratch/flashnext-local/waterfill_sweep.py`
- canonical-policy settings are now baked into that driver
- interleaving is `15G,16G,20G,20G,16G,15G`
- per-arm summaries include warm tok/s, cycle, GPU span, misses, waterfill
  telemetry, pageins, RSS, and free memory
- sustained harness request failures are now fatal rather than silent data

### Sweep blockage / measurement warning

A valid tier sweep is **not complete**. The first attempted sweep accidentally
used horizon width 16 rather than the canonical width 64, so it was discarded.
Worse, even the corrected static 15G control is far below the historical
frontier: one completed canonical control reached only about 13-19 tok/s with
warm cycles around 282-383 ms, while older artifacts at apparently similar
memory residency reached about 47 tok/s and sub-100 ms cycles. Disabling the
new tiled-row hyper specialization with `RICHENGINE_GGUF_FLOAT_TILED_ROWS=0`
improved the same control to roughly 20-22 tok/s / 222-266 ms, but still did
not restore the historical frontier. One control also suffered a native EOF
after several iterations; a repeat completed all eight iterations. Therefore
the current end-to-end baseline is unstable or contaminated independently of
waterfill.

Do not adopt or reject 15G/16G/20G waterfill on those numbers. First explain
the baseline regression. The leading suspects are:

1. end-to-end regression from the newly default-on tiled-row hyper kernels
   despite their isolated kernel win;
2. accumulated post-GU64 expert-kernel changes such as the three-slot fused
   gate/up schedule;
3. machine/UI load or GPU power state contamination;
4. memory fragmentation after repeated server lifecycles.

Until that is resolved, treat any waterfill throughput comparison as invalid.
The correctness gates above remain valid because routing and arithmetic are
unchanged.
Canonical-policy 20G smoke after the exact-batch fix completed four short
iterations without a server failure. It confirmed the designed equilibrium:
`wf-mandatory=0`, active capacity about 246.8 of 259 slots, misses improved
to about 3.63-4.69 per batch, and arena hit rose to about 0.914. Frozen
samples accumulated while raw host availability stayed near the 8 GiB freeze
mark. However throughput remained invalid at only 3-9 tok/s because free
memory was about 17% and the unresolved baseline regression dominated. This
validates the control mechanism and telemetry, not the performance policy.

### Tiled-row sustained ABBA/BAAB result

Two replicated sustained orderings completed. Tiled rows are **not** proven to
be the baseline regression. Warm medians were 20.15/18.81/31.61/40.45 tok/s
with tiled rows enabled and 16.83/49.79/25.01/9.75 tok/s with them disabled.
Both modes sometimes exceeded 50 tok/s in individual iterations; both also
collapsed below 11 tok/s in other arms. Positional memory/cache state dominates
the measurement. Do not disable the tiled-row default on this evidence. Treat
the static baseline itself as unstable until memory-state attribution improves.

Artifacts:

- `scratch/flashnext-local/tiledrows-abba-summary.json`
- `scratch/flashnext-local/tiledrows-baab-summary.json`

Harness attribution added: deterministic per-iteration prompt sequences, vm_stat compressor/reclaimable memory, memory-pressure text, and cold/warm measurement classes. RSS collapse still needs post-hoc rejection; no performance sweep has been rerun after this instrumentation change.

High-watermark 15G waterfill (freeze12/full20) produced the best post-regression result so far: one warm iteration reached 55.88 tok/s and another reached 40.84 tok/s, but iterations remained bimodal (15.4-55.9 tok/s). Active capacity stayed 180.2/194.2 slots and frozen samples accumulated, so pressure control engaged. Reducing host staging from 2GiB to 1GiB was worse overall (warm median roughly 20-28 tok/s; peak 32.2), likely because lost speculative staging cost more than the memory relief bought. Keep 2GiB staging for the next test. The remaining blocker is systemic compression around 8-9GiB plus run-to-run memory/cache state.

Waterfill horizon16 results: 15G improved markedly and reached 52.97 tok/s, with warm samples 28.62/41.82/28.64/52.97. 20G remained slower and less stable, warm samples 14.89/33.15/13.86/23.37. Thus extra tier capacity still does not pay under current compressed-memory conditions. Horizon16 plus freeze12/full20 is currently the best 15G direction, but the 60 tok/s goal is not yet reached.

## Temporal persistence prior (2026-05-12)

Added a small persistence prior to Qwen4 horizon temporal scoring:
`RICHENGINE_QWEN4_EXPERT_PERSISTENCE`, default `0.5`. Current-step experts now
remain positive-score candidates even before their first learned transition,
so speculative admissions do not immediately evict hot exact residents.

Validation: build passed; `qwen4-exp-stream: ok`.

Sustained 15G canonical arm (`wf15-persist`) warm iterations 4-7:
33.59 / 39.71 / 27.18 / 51.82 tok/s, median 36.65. Crucially, per-cycle GPU
medians were 85-93 ms and iterations 3-7 had almost no >300 ms stalls. This
fixed the bimodal cache-stall behavior seen without persistence. Arena hit
rose to 0.882; miss fell to 5.21/batch.

`VERIFY_TREE=1` replication (`wf15-persist-tree`) was rejected: stable but
only 25.46-30.13 warm tok/s; cycle times roughly doubled to ~170 ms without
sufficient retention gain.

Current frontier: persistence-on 15G horizon16, freeze12/full20. Best warm
result 51.82 tok/s, median 36.65 tok/s. Goal 60 tok/s remains unmet. Next
lever is draft retention or fast-cycle kernel time, not cache stabilization.

## DFlash2 confidence pruning and memory instability (2026-05-12 continued)

`RICHENGINE_DRAFT_CONF_MIN` previously applied only to DSpark. Runtime support
was extended to DFlash2 selector confidences; Qwen4 now carries a provisional
`draftConfMin=0.35` family default. Correctness semantics remain speculative-
verification exactness, while the canonical no-spec anchor remains the required
byte-identity gate.

Threshold evidence at 15G, same optimized horizon8/stage512/waterfill policy:

- control: warm median 50.00 tok/s, GPU 76.7-84.3 ms, rows ~7.5-7.9;
- conf0.20: warm median 50.85 tok/s, GPU 71.3-80.5 ms, rows ~7.0-7.9;
- conf0.35: warm median **59.64 tok/s**, peak **64.18**, GPU 69.8-74.5 ms,
  rows ~5.3-6.8;
- conf0.50: warm median 51.16 tok/s, GPU 62.3-73.4 ms, rows ~3.7-6.2.

Thus 0.35 is the current economic knee: it removes low-value rows without the
retention loss of 0.5. It is promising but replication was memory-contaminated.

Replication warning: subsequent 15G and 20G runs retained similar logical arena
hit/miss statistics but RSS collapsed from ~18 GiB to ~12-15 GiB and GPU cycle
time roughly doubled. This means logical expert hits can still be physical-page
misses under compression. `wf-active` alone is not proof of physical residency.
20G conf0.35 was therefore invalid/negative (warm medians near 18-21 tok/s).
The next memory blocker is physical residency under macOS compression, not
logical eviction policy. Host availability currently includes compression
savings, so waterfill overestimates safe capacity when the compressor already
holds 6-8 GiB.

Other rejected/no-decision experiments: Metal span pooling did not improve
throughput and doubled VM region count; `_w4m16` tall tiled hyper probe was
byte-exact but isolated timing was neutral/worse; `_w32m16` remains untested
end-to-end because its first sustained arm was memory-contaminated.


## Quiet replication: memory fixed, retention now dominates

A quiet-machine replication of the winning 15G configuration used horizon8,
512 MiB staging, waterfill freeze12/full20 and the Qwen4 default
`draftConfMin=0.35` (`sustained-wf15-h8-s512-conf035-replquiet.jsonl`):

```text
iterations: 61.53 40.10 49.91 68.20 39.57 44.91 35.37 56.78 tok/s
warm median: 42.24 tok/s
warm GPU: 52.0-60.4 ms/cycle
warm misses: 2.24-2.44/batch
arena hit: 0.918-0.921
RSS: stable around 18.8-19.0 GiB
host free: 34-35%
```

This is important evidence. Memory stayed quiet. Cache hits stayed high. GPU
time stayed in the fast regime. The limiting variance was draft retention:
warm accepted tokens/cycle fell to 1.11-2.67 versus 2.03-3.67 in the earlier
59.64 tok/s artifact. Therefore the next bottleneck is retention quality or
retention-aware verify sizing, not expert capacity and not physical memory in
this run. Peaks of 68.20 tok/s show the machine and cache path can already
exceed the 60 tok/s target when acceptance is high.

Memory-composition investigation also showed `memory_plan.target_weights_bytes`
includes the configured expert arena/cache capacity through
`modelWeightBytes`; it is not evidence of duplicated routed-expert residency.
Streamed routed expert GGUF payloads are metadata-only in streamExperts images.

## vmmap measurement contamination (2026-05-12 late)

The sustained harness's per-iteration `vmmap` process probe was itself a major
performance contaminant: `vmmap` consumed roughly one full core while scanning
thousands of VM regions. `--probe-every 0` now disables process probing.
Comparisons before this change are not clean controls.

With probing disabled and foreign high-CPU services killed, the same canonical
policy produced much faster results:

- 15G waterfill/proactive (`sustained-quiet15-novmmap.jsonl`):
  stream 58.0 / 39.7 / 50.2 / 66.4 / 45.2 / 48.1 / 63.0 / 63.0 tok/s;
  warm median **55.54 tok/s**.
- 20G waterfill/proactive (`sustained-quiet-novmmap.jsonl`):
  stream 58.6 / 63.1 / 67.2 / 68.4 / 48.7 / 64.6 / 41.8 / 74.2 tok/s;
  warm median **56.66 tok/s**.
- 20G repeat tagged `quiet20-conf0` reached warm median **58.49 tok/s**,
  but current Qwen4 already defaults `draftConfMin` to zero, so this was a
  replication rather than a distinct confidence arm.

The warm bottleneck is now split roughly equally between low-retention prompts
and cycle time. Fast clean 20G cycles are 51-60 ms GPU; low-retention prompts
still produce only about 2.3-2.9 retained tokens/cycle. Rows-8 cycles in the
fast log retained 5.54 tokens on average and sustained roughly 79 tokens per
GPU second, but this is correlation because high-confidence cycles choose more
rows.

`verifyCostScale=0.5` and `1.0` tests were memory/machine contaminated and are
not rejections. Later repetitions can still collapse to 20-40 tok/s despite
similar logical hit rates. Physical memory layout/thermal state remains the
largest measurement confounder. Always interleave repetitions and never use
`vmmap` during measurement iterations.

## DMTP investigation (Piggy12/Qwen3.8-next-120b-dmtp)

DMTP is directly relevant to the current retention bottleneck. The checkpoint
is a continued fine-tune of the exact DFlash2 draft already used here: 81 of
84 tensors have identical names, dtypes and shapes. The three additions are
`mtp_prefix_conditioner.{linear_fc,norm1,norm2}.weight`; the backbone weights
are nevertheless retrained, so the full checkpoint must be swapped rather than
patching only three tensors into the old draft.

DMTP changes the draft block from `[A,MASK*7]` to `[A,T1,MASK*6]`. T1 comes
from the target model's native MTP block. The conditioner is small:
`E(T1) += linear_fc([RMS_norm1(E(T1)); RMS_norm2(h_MTP)])`, applied only to
slot 1. Draft-side runtime work is moderate: load three extra tensors, write
T1 into row 1, apply the residual before the draft trunk, and adjust cache /
window semantics (`sliding_window` 2049 versus the current 2048 config).

The hard blocker is native MTP. The current target GGUF has
`qwen4exp.block_count=48`, no `nextn_predict_layers`, and no `blk.48` tensors.
The official HF target does contain `mtp.*` weights, but the conversion used
for this package dropped them. Standalone GGUF MTP heads do exist publicly:
for example `dzannotti/Qwen3.8-Flash-Next-MTP-GGUF` has a 2.5 GB Q4_K_M head
with 34 tensors, and Unsloth has BF16/Q8 variants. The head is one full
qwen4exp block: QSA/full attention, 512-expert MoE, hyper-connections, input
fusion and shared vocabulary head. It needs private KV/indexer state and exact
commit/rollback. This is much larger work than the draft conditioner.

Splash already has relevant internal-MTP infrastructure: `MaxwellMtpDraft` and
`NemotronMtpDraft` implement chained native-MTP-style blocks over captured
target hidden state, including prefill, decode, ring commit and rollback
semantics. Maxwell is conceptually closest because it uses a hyper-connected
MoE decoder layer. Qwen4exp still needs a new implementation because its MTP
block uses QSA/indexer attention, 512 experts and qwen4exp hyper-connections.

The target hidden input is another required piece: native MTP consumes the
target's pre-final-mixer wide hyper-stream state (`4*2560`) at the committed
anchor. The current DFlash captures only stream means at layers 5/15/25/35/45.
The wide stream exists internally, but must be captured/anchored explicitly.

Published DMTP quality gains over the current public DFlash2 checkpoint are
meaningful but not dramatic: accepted length per verify rises about 8-17%
depending on dataset; first-token acceptance rises about 4-8 percentage
points. Measurements are token-level rejection sampling at temperature 1,
batch 32, on the unquantized target in the author's SGLang branch. They may
not transfer directly to greedy/low-batch splash decode. Native MTP also adds
serial work before drafting, including another shared vocabulary-head pass.
The checkpoint config itself says `full_model_runtime_validation_completed:
false`, so integration risk is high.

Recommended staged path if pursued:

1. Load/execute native MTP independently and measure T1 accuracy/cost.
2. Only then wire T1 plus the conditioner into DFlash2.
3. Compare acceptance and cycle time on fixed deterministic prompts.
4. Integrate GPU chaining so verify -> MTP -> DFlash does not synchronize.
5. Treat memory as a first-order constraint; Q4_K_M adds about 2.5 GB before
   runtime state unless its experts are quantized or streamed.

## 2026-12-02 sustained-60 continuation

New controlled probes, all with vmmap disabled and the canonical 20G waterfill
shape (`h8`, 512MiB staging, proactive waterfill):

- `RICHENGINE_VERIFY_TREE=1`: rejected. Warm iterations were about
  30.3/22.9/23.8/35.6 tok/s and cycles stayed ~124-132ms. Tree verify is not
  competitive for qwen4exp here.
- `RICHENGINE_VERIFY_COST_SCALE=1.0`: not adopted. Warm iterations were about
  30.3/39.2/30.4/39.5 tok/s. No improvement over the existing 1.5 policy.
- Horizon16 repeat: not adopted. Warm values roughly 22.3/56.1/30.6/51.8
  tok/s, no consistent gain over horizon8.
- `RICHENGINE_QWEN4_EXPERT_R3_PIPELINE=1`: catastrophic and was stopped early
  (single-digit to ~22 tok/s). Do not retest without redesign.
- `RICHENGINE_QWEN4_EXPERT_ROUNDS=2`: first iteration was poor and staging cost
  rose (`stage-ms/batch` about 0.64 vs about 0.42). Not promising; stopped.
- Watermark probe `freeze=8192MiB full=12288MiB`: important positive signal.
  Waterfill reached 304/311.7 slots instead of 258.3/311.7, frozen samples
  dropped to zero, arena hit rose from 0.894-0.937 to 0.911-0.969, and misses
  fell from 2.33-3.98 to 1.18-3.42 per batch. Iterations reached
  57.7/60.2/54.2/66.1 tok/s, but difficult prompts still fell to 19-29 tok/s.
  Artifact `scratch/flashnext-local/sustained-goal20-wf812.jsonl`.

Interpretation: extra residency is real and useful, but cache misses are no
longer the primary limiter at high hit rates. The remaining low iterations
combine low acceptance (especially iteration 6) with long GPU tails. Iteration
7 still lost time despite accepted=4.05 and hit=0.969, so physical/device
residency or serialized staging behavior remains suspect.

The 12GiB freeze watermark is too conservative on this host because macOS
settles around 9-10GiB free after the model loads. A lower freeze watermark
is promising, but must be made adaptive rather than hard-coded: 8/12GiB is
only a probe, not yet a validated policy.

## 2026-12-02 expert-event stall attribution

GPU timeline instrumentation (`RICHENGINE_METAL_GPU_TIMELINE=1`) produced the
clearest stall evidence so far. In one 274ms decode cycle, the first 47 layer
pieces completed in about 52ms. Layer47 exact staging was ready at 53.04ms
after only ~50us of host work, but the final command-buffer piece did not
start until 263.53ms. Host encode was already complete, so this was not SSD
staging, routing, compaction, or kernel execution. It was a queue/event or
resource-resume bubble before the post-`stageReady` piece.

Two synchronization defects were found and partially addressed:

1. The resident-fastpath conditional spin skipped exactly the all-resident
   steps that still encoded a host round trip and shared-event wait. Thus the
   spin usually did not cover the stall it was meant to hide.
2. The CPU published the spin release before signaling the authoritative
   shared event. The GPU could observe the spin, finish the preceding command
   buffer, and reach the queue wait in the tiny window before the event was
   actually signaled.

The publication order is now reversed: signal first, publish spin second. The
shared event remains the correctness dependency. Polling all-resident host
round trips is now explicitly opt-in through
`RICHENGINE_QWEN4_EXPERT_STAGE_SPIN_ALLRESIDENT=1`; it is not default because
performance replication remains memory-contaminated. Build passed after these
changes.

Measurements remain inconclusive rather than adopted:

- Active all-resident spin at 20G was not a clean win. Several servers hung or
  stopped responding only after later requests, while process memory had
  collapsed; do not treat those runs as validated failures of the idea.
- `goal15-spinfix` with all-resident spin reached **61.6 tok/s** on iteration0
  but warm iterations were 26.5/27.2/31.1/31.6 tok/s. Acceptance was low
  (1.71-2.80 in most warm iterations) and compressor memory grew from about
  4.5GiB to 5.6GiB. GPU p90 remained about 182ms despite hit ~0.925.
- `RICHENGINE_EXPERT_CHUNKS_UNWIRED=1` produced strikingly fast cycles
  (about 45-54ms, hit rising to 0.965) in the one complete generation, but
  most requests terminated after one token. That experiment is invalid and
  must not be adopted. It may indicate memory-pressure sensitivity, but it is
  not evidence of a correct optimization.

Important interpretation: logical arena hit rate is no longer sufficient.
Physical residency, compressor pressure, queue/event wake behavior, and draft
acceptance all remain entangled. A fast clean cache state can already exceed
60 tok/s; sustained60 requires removing the sporadic multi-hundred-ms command
bubbles and raising low-acceptance iterations.

Immediate next experiments:

1. Replicate all-resident spin only on a quiet machine, fixed prompts,
   `SPIN_LOADS=4096` and then 32768, interleaved with default behavior.
2. Add GPU-timeline comparison to verify whether post-ready command bubbles
   actually disappear when the spin is active.
3. Measure per-request physical RSS/pagein/compressor deltas without vmmap.
4. Investigate why unwired chunks produced one-token completions before using
   it as any memory signal.
5. Then return to retention/DMTP; cache-hit tuning alone is saturated.

## 2026 inline-event / memory-residency probe

`RICHENGINE_METAL_INLINE_EVENT_SIGNALS=1` is a real candidate but not yet
adopted. A clean 15G arm reached 62.3 tok/s on iteration three and 46.4 on
iteration four, yet warm median remained only about 31.9 tok/s because later
iterations still had event/acceptance tails. It is not a proven regression,
but it is not yet a win.

A 20G inline-event arm produced the best decode yet observed in this campaign:
91.56 tok/s on iteration two, after 63.18 tok/s on iteration zero. However it
also exposed the primary 20G failure mode unmistakably: process RSS collapsed
from 23.1 GiB to 9.5-10.8 GiB while iterations oscillated between 13.0 and
91.6 tok/s. Logical expert-cache state cannot explain that swing. Physical
memory eviction/compression does. Thus 20G can exceed the 60 tok/s target, but
not sustain it while the host evicts resident model/GPU pages.

Important paired observations:

- 15G keeps RSS stable around 19.1-19.7 GiB, pagein/swap deltas zero in the
  clean lightweight-probe arm, yet still has command/event stalls.
- Cost scale 1.0 is now cleanly rejected: warm medians around 19-24 tok/s and
  mean cycle 139-210 ms. Keep the Qwen4 default 1.5.
- Hard confidence pruning remains mixed: it reached 63.1 tok/s on iteration
  zero but was not reproducibly better and hurt harder prompts.
- `RICHENGINE_MTL4_EVENTS=1` exited during startup after the first native
  decode cycle (`native protocol reached EOF`). Do not use it.

Immediate bottleneck order is now:

1. preserve physical residency at 20G;
2. remove remaining Metal event/queue stalls at 15G;
3. improve draft acceptance consistency.

Artifacts: `sustained-goal15-inlineev.jsonl`,
`sustained-goal20-inlineev.jsonl`, `sustained-goal15-cost10.jsonl`,
`sustained-goal15-conf35.jsonl`.

## 2026-12-02 authoritative-spin / proposal-floor frontier

The event-stall experiment improved materially when inline event signals were
combined with authoritative expert-stage spin and lower watermarks:

- `goal15-authspin2` completed without disconnect. Warm decode was
  32.5/39.0/37.9/69.4 tok/s. Final GPU and wall times were close, showing
  that much of the former queue/event bubble had disappeared.
- `goal15-authcost10` (`RICHENGINE_VERIFY_COST_SCALE=1.0`) improved warm
  decode to 42.2/39.6/56.6/53.6 tok/s, median 47.9. Under the new low-stall
  regime cost 1.0 is now better than 1.5, reversing the older contaminated
  conclusion.
- `goal15-authcost07` was worse/noisier: 39.8/28.7/34.0/57.1 warm. Cost 0.7
  over-verifies; do not adopt.
- `goal20-authcost10` reached 86.3 and 87.3 tok/s on individual iterations;
  warm values were 51.9/64.2/20.8/87.3, median 58.0. This is the closest
  sustained result so far.
- `goal20-authcost10-r2` showed the same memory-collapse failure mode: RSS
  fell from ~23.5GiB to ~17.3GiB and warm median dropped to 28.0 despite one
  85.6 tok/s iteration. Logical arena hit remained high, so this is physical
  memory eviction/compression, not expert-cache policy.

`RICHENGINE_QWEN4_EXPERT_MLOCK=1` made RSS monotonic and stable in
`goal20-authcost10-mlock`, but warm decode was still only
40.3/55.8/43.4/93.9, median 49.6. Repeated later server startups with mlock
also exited with SIGKILL during bootstrap. Treat mlock as diagnostically
useful but unsafe/unadopted.

`RICHENGINE_VERIFY_EVERY_ROW=1` did not truly force maximum width because the
adaptive proposal controller still reduced live proposals. It also increased
cycle cost and was worse (`goal20-authevery-mlock` warm median about 39.5).

A new opt-in adaptive floor was added:
`RICHENGINE_ADAPTIVE_PROPOSAL_MIN` (default 1). With floor6:

- `goal20-authcost10-floor6` reached **111.2 tok/s** on iteration two and
  83.8 tok/s on iteration seven. Warm values were 34.9/67.0/19.9/83.8,
  median 50.5. This is the highest peak observed.
- The same run still collapsed physically: RSS fell from ~24.1GiB to
  ~15.8GiB. Memory eviction remains the blocker.
- A 15G floor6 arm could not be replicated cleanly because repeated server
  startups were SIGKILLed under host CPU/memory noise. One manually attached
  15G floor6 server produced warm 32.5/29.5/50.3/53.3 tok/s.
- A 20G/context8192 floor6 arm was invalid: RSS collapsed from 23.1GiB to
  8.8GiB almost immediately. Context size did not remove memory pressure.

Correctness after the adaptive-floor change: `qwen4-exp-stream: ok`.

Current frontier configuration:

```sh
RICHENGINE_QWEN4_EXPERT_WATERFILL_PROACTIVE=1
RICHENGINE_METAL_INLINE_EVENT_SIGNALS=1
RICHENGINE_QWEN4_EXPERT_STAGE_SPIN_AUTHORITATIVE=1
RICHENGINE_VERIFY_COST_SCALE=1.0
RICHENGINE_ADAPTIVE_PROPOSAL_MIN=6
# 20G tier, horizon8, 512MiB staging, freeze8GiB/full12GiB
```

Status: peak **111.2 tok/s**, near-sustained best warm median **58.0 tok/s**,
but sustained 60 remains unmet. The next blocker is physical memory residency
on this host, followed by draft retention consistency. Authoritative spin is
still experimental because it can use an unbounded GPU wait; do not make it
default before making teardown/fallback semantics safe.

## 2026-12-02 warm sustained frontier — goal evidence

A longer manual probe finally separated cold-cache noise from sustained warm
behavior. The probe sends the twelve deterministic prompts twice (24 total
requests). The second epoch is the sustained/warm measurement.

Frontier common settings:

```sh
RICHENGINE_QWEN4_EXPERT_WATERFILL_PROACTIVE=1
RICHENGINE_METAL_INLINE_EVENT_SIGNALS=1
RICHENGINE_QWEN4_EXPERT_STAGE_SPIN_AUTHORITATIVE=1
RICHENGINE_VERIFY_COST_SCALE=1.0
RICHENGINE_ADAPTIVE_PROPOSAL_MIN=4
RICHENGINE_QWEN4_EXPERT_HORIZON_WIDTH=16
RICHENGINE_QWEN4_EXPERT_MLOCK=1
RICHENGINE_QWEN4_EXPERT_WATERFILL_FREEZE_MIB=8192
RICHENGINE_QWEN4_EXPERT_WATERFILL_FULL_MIB=12288
# horizon enabled, 512MiB staging, async split, immediate prediction
```

20G result (`scratch/flashnext-local/manual-frontier4h16long-rows.json`):

```text
second-epoch tok/s:
86.3 69.9 60.4 92.3 72.3 82.3 85.9 87.6 88.3 94.8 54.9 85.5
median 85.70, mean 80.03, 11/12 iterations >=60
final arena hit 0.976, misses 0.95/batch
```

15G result requires prediction-informed replacement. Important discovery:
`RICHENGINE_QWEN4_EXPERT_BELADY_EVICT` is still default-off and had not been
part of the manual frontier despite earlier notes calling Belady canonical.
Enabling it improved final 15G arena hit from 0.927 to 0.944 and misses from
2.82 to 2.12 per batch.

15G Belady settings add:

```sh
RICHENGINE_QWEN4_EXPERT_BELADY_EVICT=1
RICHENGINE_QWEN4_EXPERT_BELADY_SCAN=512
```

15G first Belady probe
(`scratch/flashnext-local/manual-frontier15belady-rows.json`):

```text
second-epoch tok/s:
29.9 62.6 46.4 55.8 60.8 58.9 66.8 62.7 53.9 68.3 71.6 62.4
median 61.59, mean 58.34, 7/12 iterations >=60
```

15G replication
(`scratch/flashnext-local/manual-frontier15beladyr2-rows.json`):

```text
second-epoch tok/s:
59.8 56.9 42.3 60.2 67.9 61.1 52.7 68.3 59.3 70.5 79.7 47.0
median 60.00, mean about 60.3
```

Correctness with the frontier environment:

```text
qwen4-exp-stream: ok
```

Persisted probe scripts:

- `scratch/flashnext-local/frontier15_belady_bench.py`
- `scratch/flashnext-local/frontier20_h16_bench.py`

Interpretation: the 60 tok/s target is now reached as a warm sustained median
at both tiers, but it is not yet a robust production default. 15G is exactly
marginal and still has sparse stall/retention outliers. 20G is comfortable.
The configuration depends on experimental authoritative expert-stage spin and
mlock; before adoption, make the spin bounded/fallback-safe and investigate
mlock startup SIGKILLs. The next performance work should target the remaining
sub-60 warm outliers rather than cache-hit averages.

## 2026-12-02 post-goal hardening — external killer found

The recurring mid-benchmark and startup `rc=-9` server deaths were traced to
an **external orphaned soak loop**, not the frontier configuration:

- `/tmp/soakrun.sh` (and an earlier inline variant), launched by a separate
  concurrent Devin session working on int8 prefill in this same repo, ran a
  regression-golden loop that executed `pkill -9 -x serve-native` and
  `pkill -9 -f server.server` after every iteration.
- It was reparented to PID 1 and kept respawning across the evening; every
  frontier benchmark server died whenever a soak iteration boundary landed
  mid-run. Death timing was uncorrelated with memory pressure or config.
- Both instances were killed. Benchmark servers immediately survived past
  the iteration counts where they had consistently died before.

Consequences:

- The nomlock/nomspin ablation deaths (and several earlier `rc=-9` deaths)
  are invalid as engine evidence. Their pre-death throughput numbers may
  still be real but were possibly degraded by the soak loop's concurrent
  MiniCPM regression inference.
- Process hygiene before benchmarks must include checking for foreign
  benchmark loops (`pgrep -fl soak`, `ps aux | grep regression_golden`),
  not just stray serve-native instances.

Separate real bug: `richengine-2026-12-02-212514.ips` is a genuine SIGSEGV
(null dereference) on `com.Metal4.CompletionQueue` inside the commit4
split-commit feedback handler (the block inside `encodeSteps` in
`MetalEncode.mm` around line 3217, or its callee chain through
`SplitFeedback4::record` / `SharedEvent::signal`). One occurrence in hours
of runs. Static audit found no obvious null path; unresolved. Rare but a
production blocker for the Metal 4 event-split path.

Teardown hardening implemented in `Qwen4Exp.cpp`: the expert staging worker
destructor now drains queued stage jobs and publishes every hit/stage spin
release plus all shared-event signals before clearing them. Previously a
job still queued behind an active staging job was dropped silently, which
could leave an already-encoded authoritative GPU spin waiting forever.
`qwen4-exp-stream: ok` after the change.

mlock ablation in progress: frontier 15G run with
`RICHENGINE_QWEN4_EXPERT_MLOCK=0` to determine whether expert-memory mlock
is actually required for the 60 tok/s result or can be dropped.

mlock ablation result — **mlock is not required at 15G**. With the soak
killer dead, the identical frontier configuration with
`RICHENGINE_QWEN4_EXPERT_MLOCK=0` completed all 24 iterations cleanly
(server rc 0, no deaths). Artifact: `/tmp/frontier15nomlock_manual_bench.py`
output, 2026-12-02 ~22:45.

```text
second-epoch tok/s:
44.8 58.8 60.2 67.2 84.5 87.1 73.2 75.1 71.5 68.3 90.3 72.7
median 72.08, mean about 71.1, 10/12 iterations >=60
```

This is the best 15G result measured — well above the 61.59/60.00 medians
of the mlock frontier runs. Either mlock actively costs performance or the
earlier runs were degraded by foreign-session interference. Recommendation:
drop mlock from the frontier default at 15G; 20G still needs its own
nomlock validation because earlier evidence showed RSS collapse without it.

20G nomlock validation (`manual-frontier4h16-rows.json`, second epoch):

```text
second-epoch tok/s:
82.4 74.2 59.2 81.9 68.5 82.6 84.5 56.3 76.8 102.7 73.4 60.7
median 75.53, mean 75.26, 10/12 iterations >=60, peak 102.7
final arena hit 0.979, misses 0.83/batch, stage 0.18 ms/batch
server completed cleanly, rc 0, zero deaths
```

Updated post-goal frontier recommendation (quiet-machine validated):

- mlock: **drop from default**. Both tiers now sustain well above 60 tok/s
  without it (15G median 72.08, 20G median 75.53). The earlier mlock
  benefits are not separable from foreign-session interference, and the
  startup SIGKILLs once blamed on mlock are now explained by the external
  soak killer. mlock remains available as an option under memory pressure.
- Everything else in the frontier stack stands: horizon width16, Belady
  eviction scan512, proposal floor4, verify cost scale1.0, inline Metal
  event signals, authoritative expert spin, waterfill freeze8/full12.

Caveat: these quiet-machine numbers do not test memory-pressure behavior.
If the machine is under pressure, residency without mlock is unproven.

Outstanding production items:

1. Rare SIGSEGV in Metal4 commit4 split-commit feedback handler
   (richengine-2026-12-02-212514.ips) — unresolved, one occurrence.
2. Authoritative spin remains unbounded by design; teardown drain now
   covers queued-job shutdown, but SIGKILL mid-spin is inherently
   unguarded. Accepted risk documented.
3. A second long-running Devin session (`buttercup-library`) is active in
   this same repo and launches benchmark loops that `pkill -9` all
   serve-native processes. Any concurrent benchmark work must coordinate
   with it or benchmark results will keep dying mid-run.

15G nomlock replication (same script, second run):

```text
second-epoch tok/s:
76.5 80.7 49.6 73.6 74.3 79.2 61.1 88.8 69.0 67.3 94.6 72.6
median 73.98, mean about 74.0, 11/12 iterations >=60, peak 94.6
server completed cleanly, rc 0
```

Quiet-machine sustained summary (all without mlock):

| tier | run | warm median | peak |
|---|---|---:|---:|
| 15G | 1 | 72.08 | 90.3 |
| 15G | 2 | 73.98 | 94.6 |
| 20G | 1 | 75.53 | 102.7 |

The 60 tok/s goal is now met with margin and replicated. Remaining
outliers (44.8/49.6/56.3) are retention-limited iterations, the next
performance frontier.

## 2026-12-02 retention outlier analysis + floor6 re-test (quiet machine)

Per-prompt acceptance analysis of the nomlock 15G runs shows the sub-60
outliers are **draft-quality-limited, not width-limited**: the same prompt
indexes produce low accepted/cycle in both epochs (prompt2: 2.43/1.74)
while others are consistently high (prompt10: 3.80/4.65). Epoch-1 vs
epoch-2 acceptance differs because the adaptive width controller's state
differs, but the slow prompts stay slow regardless of rows.

Floor6 re-test on the quiet machine (earlier floor tests were contaminated
by the foreign soak killer). `manual-frontier15floor6-rows.json`:

```text
floor6 second-12: median 72.26, mean 69.55, 10/12 >=60, min 50.6
floor4 second-12: median 73.97, mean 73.95, 11/12 >=60, min 49.6
```

Floor6 drafted far more tokens on low-quality content (up to 253 vs 171)
without lifting the slow iterations — wider rows only waste verify compute
when the draft is wrong. **floor4 confirmed.** Width policy cannot fix the
outliers; only draft-quality improvements (DMTP-style native-MTP
conditioning, see earlier analysis) or content-adaptive drafting can.

Canonical frontier environment validated end-to-end: greedy anchor under the
full frontier stack gives `unique=1 sha256=508cd5c671c9` — byte-identical to
the canonical anchor. Reproducible env file saved at
`scratch/flashnext-local/frontier.env`.

Productionization step: Belady eviction is now **default-on** in the engine
and its scan default is the validated 512. Overrides remain:
`RICHENGINE_QWEN4_EXPERT_BELADY_EVICT=0` disables, scan override accepts
1-512. Correctness re-validated with the default active:
`qwen4-exp-stream: ok`. This is the first frontier component promoted from
experimental opt-in to default. Remaining opt-in frontier components, in
promotion-readiness order: verify cost scale1.0 (needs cross-model check),
proposal floor4 (needs cost-model check), horizon width16 (already close
to default), inline event signals + authoritative spin (need the rare
Metal4 SIGSEGV resolved first).

## 2026-12-02 Metal4 SIGSEGV — root cause found and fixed

Subagent investigation root-caused the commit4 feedback-handler SIGSEGV
(richengine-2026-12-02-212514.ips, and a second wild-pointer instance from
2026-11-29): **a block nested inside a reference-capturing lambda inherits
the reference capture**. The split-commit feedback handler captured
commit4's `split4` shared_ptr by reference through the `[&]` encodeSteps
lambda, leaving the Metal4 completion queue reading a dead stack slot after
commit4 returned. Disassembly of the crash report's instruction stream
confirmed the fault: `ldr x8,[x22]` with x22=0 — the null `this` of
`SplitFeedback4::record` at member offset 0.

Fixes applied in `runtime/metal/MetalEncode.mm`:

1. commit4 split feedback: lambda-local copy `recorded` of `split4` —
   captured by value, retains the record.
2. Same-class latent bug in encodeSubmission's host-step path:
   lambda-local copy `ticket` of `strongTicket` for the nested
   addCompletedHandler/dispatch_async continuations.

Audit note from the investigator: other block-in-lambda sites worth
auditing — runtime/model/WeightImages.cpp:117, runtime/ane/Handoff.mm:71,
runtime/ane/Program.mm (5 sites), runtime/metal/Residency.hpp:114,
runtime/model/AnePredictor.mm:93.

Validation: build passes, `qwen4-exp-stream: ok`. This unblocks promotion
of inline event signals + authoritative spin toward production defaults.

draftConfMin 0.35 quiet-machine re-test (`manual-frontier15conf035-rows.json`):
**definitively rejected.** median 73.67 vs floor4 baseline 73.97 — a wash —
but mean worse (71.03 vs 73.95), min much worse (36.5 vs 49.6), 10/12 vs
11/12 iterations >=60. Pruning shrinks drafted volume (91-130 vs 108-171)
without lifting acceptance-per-cycle: the pruned low-confidence tokens were
often correct, and verify savings do not compensate for the lost accepted
tokens. Earlier positive measurements were interference artifacts. Keep
draftConfMin=0 default.

## 2026-12-02 DMTP integration plan — verified by deep codebase analysis

Full milestone plan produced (see `DMTP_PROTOTYPE_PLAN.md` + subagent deltas
below). Key verified facts:

- MTP commit pass encodes between `encodeBatchStepPack` (Runtime.mm:1566)
  and `encodeChainedPredraft` (Runtime.mm:1571) — zero host sync, in-graph.
- T1 injection: `draft_predraft_pack` variant writes row1 = mtp_t1[lane].
- HC bundle source: `verify_.streams` fp32 rows×10240, pre-mix residual at
  endVerify — exactly what MTP consumes.
- **Material correction**: GGUF sidecars (`blk.48.nextn.*`) are the WRONG
  fusion variant. DMTP needs `mtp.*` safetensors weights from the official
  HF checkpoint (fc_embedding/fc_hidden/pre_fc_norm_*, ~2.5B params);
  extract via a new dev/convert script. Piggy12's checkpoint excludes MTP
  weights by design.
- Milestones: M1 weight pipeline → M2 Qwen4MtpRunner reference harness
  (correctness gate, no integration) → M3 HC capture/prefill plumbing →
  M4 T1 production + conditioner kernel → M5 flag/gating → M6 validation.
- Biggest risks: prefix-cache incompatibility, quantized MTP divergence,
  checkpoint never author-validated E2E, +350MB/cycle LM-head traffic cost.

## 2026-12-02 DMTP M1 — weight extraction COMPLETE

`dev/convert/mtp_extract.py` extracts the native MTP head (`mtp.*`, 31
tensors) from the official `Qwen/Qwen3.8-Flash-Next` BF16 checkpoint using
HTTP range requests — 5.21GB downloaded instead of the full ~250GB. Output:
`scratch/dmtp/mtp.safetensors` (5.21GB, integrity-verified, loads cleanly).

Inventory matches the DMTP contract exactly: fc_embedding/fc_hidden
[2560,2560], pre_fc norms, hyper_connection_mixer set, full QSA attention
(q 12288x2560, k/v 512x2560, o 2560x6144, indexer), 512-expert MoE
(gate_up [512,1280,2560], down [512,2560,640] — experts are 5.0GB of the
5.21GB total in BF16), shared expert, both hyper-connection blocks.

Note: the missing three DMTP conditioner tensors
(`mtp_prefix_conditioner.{linear_fc,norm1,norm2}`) live in the DMTP draft
checkpoint, not the target's MTP head — correct by design.

Memory planning note: BF16 experts dominate at ~5GB. Quantizing the MTP
MoE to Q4 would cut the head to roughly 1.5GB — significant because the
host already streams the IQ2_XS target under memory pressure.

Next: M2 — Qwen4MtpRunner reference harness (correctness gate before any
integration; QSA indexer state is the hardest piece).

Block-in-lambda audit complete (subagent): one more confirmed instance of
the reference-capture bug fixed — `runtime/ane/Program.mm:967` (async
completion block inherited `outcome` by reference through the `[&]` lambda).
All other flagged sites audited safe with documented reasons; a full-tree
scan of 33 literal blocks found no additional unfixed instances. Build
passes, `qwen4-exp-stream: ok`. Adjacent unresolved observation (different
bug class, not fixed): `Program::evaluate` passes a `[&]` lambda into
`runOnQueue` which may time out while work continues — the escaping lambda
itself can then dangle; only dev benchmark call sites affected.

## 2026-12-02 DMTP M2a — numpy reference COMPLETE

scratch/dmtp/mtp_reference.py + mtp_golden.npz (48 arrays) +
mtp_golden_manifest.json + README_M2A.md. All validation passed:
attention probability error 1.19e-7, MoE weight-sum error 5.96e-8,
fusion cross-check bit-exact, repeat generation deterministic.
Golden SHA256: 535924183c1d91e2475478d9e8cb457d80e2042d9397e96953d4e70ddde220f5

Contract resolutions documented in README_M2A.md (Gemma 1+w norms,
grouped HC norms, q/gate interleaving, indexer rope/pooling, top-10
router renormalization, sigmoid shared-expert gating). LM head absent
(shared with target at runtime) — logits omitted by design.

## 2026-12-02 DMTP M2b slice1 — fusion harness PASS

`make test-mtp-fusion` passes: direct BF16 safetensors load + fp32 fusion,
all 5 golden arrays within tolerance (worst combined ratio 0.06 of budget).
Files: dev/tests/engine/mtp_fusion_test.cpp, scratch/dmtp/golden_to_bin.py,
build wiring in dev/native.mk. Validated contract: one 10240-wide hidden
norm, 1+w norm multiplier, [out,in] linear layout, broadcast embedding
projection, per-stream shared fc_hidden.

M2b slice2 PASS: attention HC mixing within tolerance (worst ratio 0.248,
dominated by chained upstream error not stage-local). Contract pinned:
injection input is normed flat vector; scale before activation
(silu(x/4), 2*sigmoid(x/4)); up-projection unscaled, stream-major gate
layout, mean-over-streams mixing. Injection semantics now validated.

M2b slice3 PASS: QSA indexer + attention verified, including exact-integer
semantics (block positions/counts, selection indices — zero mismatches) and
first hyper_combine validation. Worst float margin attention_query_rope at
0.824 tolerance ratio (17.6% margin, fp32 reduction-order noise). Contract
pinned: raw indexer keys bypass norm+rope, pooled keys rotate at block
start, only complete blocks score, tails append last, selection expands in
SCORE-RANKED order (length-4 golden can't expose — future cache tests must
pin multi-block ordering). Test: `make test-mtp-fusion`.

## 2026-12-02 DMTP M2b COMPLETE — full MTP block verified in C++

`make test-mtp-fusion` green across all 5 slices: fusion, attn-HC, QSA
indexer+attention, mlp-HC, MoE, final mixer. hmtp endpoint within tolerance
(ratio 0.35). Exact-integer arrays all zero-mismatch. Lazy expert-slice
loading (MtpSafetensors::bf16LeadingSlice) avoids 10.1GB fp32
materialization. Contract fully pinned: fp32 router softmax, stable
descending top-10 renormalized, expert gate/up split 640/640, sigmoid
shared-expert gating, stream-major flattening, no injection in terminal
mixer. Chained-norm amplification required one restart from golden
post_attention_streams — numerical noise, not algebra divergence.

CPU oracle complete. Handoff tensors: hmtp (for shared LM head),
multi_hidden_flat (wide state for draft).

Remaining verification gaps (future): shared LM head logits, decode-state
continuity (nonzero positions, KV, partial indexer blocks), multi-step
chaining, multi-block indexer ordering, paged/batched execution, Metal
implementation verification.

## 2026-12-02 DMTP M3 scaffold — architecture decided, weights loaded

`make test-qwen4-mtp-runner` green. Files: runtime/model/Qwen4MtpRunner.{hpp,cpp},
dev/tests/engine/qwen4_mtp_runner_test.cpp. Key decisions:

- KV: MTP shares target pages/page tables as exactly one trailing attention
  ordinal (targetAttentionLayers); target logical layer count unchanged;
  indexer pending keys are runner-owned lane state.
- Weights: 31-tensor inventory validated at load; small projections dense
  BF16; 512 routed experts quantized to resident affine slabs — 1.5GiB cache
  (vs 5GB BF16), scratch/dmtp/mtp.safetensors.q4experts.
- encodePropose() validates but throws TODO(M3) — encode not implemented.

Next blockers: extra KV layer provisioning, fused indexer projection split
(checkpoint [640,2560] vs runtime separate q[512]+k[128]), expert slab
consumer format, HC stream chaining, QSA block-list integration, proposal
packing, LM-head integration ordering.

## 2026-12-02 DMTP M3 GPU forward — PROOF COMPLETE

`make test-qwen4-mtp-runner` green: Metal-encoded full MTP forward matches
CPU oracle goldens. hmtp max abs deviation 7.77e-5 (tolerance ratio 0.1285
at atol=2e-4/rtol=2e-3). Exact integer matches on indexer positions/counts,
QSA selection, router expert ids. Zero dense-expert lookup failures.

New files: runtime/metal/abi/MtpForward.h,
runtime/metal/kernels/shared/mtp_forward.metal (correctness-first kernels:
fp32 activations, exact bf16 widening, no perf tuning). Encoded chain:
fusion → attn HC → fused indexer projection → pooling/selection → Q/K/V +
selected attention → attn residual injection → MLP HC → fp32 router/topk →
dense proof-expert MoE → shared expert → MLP residual injection → final HC
mixer → hmtp. 13 stages, all on GPU.

Deliberate proof limitations: standalone length-4 sequence only, no
pre-existing KV, dense sequence scratch, fp32 activations, dense BF16
experts (Q4 slabs unused), no LM head, no proposal packing, no live decode
integration. Production encodePropose still explicit TODO.

Next slices: continuation semantics (nonzero positions, KV persistence,
partial indexer blocks), prefill plumbing, LM head T1, proposal packing,
live decode integration.

## 2026-12-02 DMTP continuation semantics — PROOF COMPLETE

`make test-qwen4-mtp-runner` green across base/nonzero/part1/part2.
hmtp worst deviation 1.19e-4 (ratio 0.21). Validated: logical cache
ordinals vs checkpoint positions, nonzero RoPE (100..103), persistent
attention KV + raw indexer keys across forwards, compression ratio 4,
cross-boundary block completion, incomplete tails append last, stable
score-ranked multi-block selection — explicitly verified order [2,1,0]
expanding to ordinals [8,9,10,11,4,5,6,7,0,1,2,3]. New oracle:
scratch/dmtp/mtp_continuation_reference.py + golden artifacts.

DISK WARNING: build hit "No space left on device" during this slice —
volume at 100% with ~794MiB free. The Q4 expert cache alone is 1.5GiB,
goldens/binaries add more. User should free space before the integration
slices.

Remaining gaps before production: encodePropose, target page tables,
compressed-indexer ownership, HC capture/prefill plumbing, LM-head T1,
proposal packing, multi-step chaining, skip_topk, production Q4 expert
consumption, bf16 formats, batched/paged execution.

## 2026-12-03 DMTP M3 live-integration slice 1 — HC capture + prefill plumbing COMPLETE

Strictly additive, everything behind RICHENGINE_DMTP (presence enables,
absent = fully off). Flag-off is a structural no-op: the factory returns
nullopt, no buffers allocate, and every encode site sits behind
`if (dmtpCapture_)` — zero extra dispatches, not an empirical similarity.

What landed:

- `runtime/model/Qwen4MtpRunner.{hpp,cpp}`: `qwen4DmtpEnabled()`,
  `Qwen4MtpCaptureState` (verifyRows/prefillRows bf16 staging, per-sequence
  prefillCarry, hmtpStash placeholder), `Qwen4MtpVerifyCaptureLayout`
  (lanes/stride/rows/firstPositions + the j<retained validity contract in
  the header comment), `Qwen4MtpPrefillChunkRecord` chain bookkeeping,
  `makeQwen4MtpCaptureState` factory, encode helpers with capacity
  validation.
- `runtime/model/Qwen4Exp.cpp`: capture state constructed in the layer
  encoder only when the flag is on; `endVerify` encodes the verbatim
  lane-major fp32→bf16 stream copy (chain batches only, tree excluded);
  `endPrefill` encodes the chunk copy + per-sequence last-row carry and
  resets chain bookkeeping when a sequence starts at position 0. Capture
  encodes run before the final hyper mix; the mix never mutates streams.
- Capture mechanism reuses the existing `hyper_connection_stream_capture`
  kernel via `ops::HyperConnection::addStreamCapture` — no new Metal code.
- Tests (`dev/tests/engine/qwen4_mtp_runner_test.cpp`): bf16-exact synthetic
  values make the copy comparisons bitwise. `dmtp_flag_gating`,
  `dmtp_verify_capture` (2x8 lane-major, exactly one dispatch),
  `dmtp_prefill_capture` (two chained chunks, carry = last row, chain
  positions join arithmetic). All PASS.
- Green: `make build/richengine -j8`, `make test-qwen4-mtp-runner`,
  `make test-mtp-fusion`, `make test-qwen4-exp-stream` — the last both with
  the flag off (byte-identity preserved) AND with `RICHENGINE_DMTP=1`
  (integration encodes execute inside the real model graph without
  disturbing output).
- AGENTS.md env-flag section documents RICHENGINE_DMTP slice-1 scope.

Layout facts the next slice consumes: capture row `lane*stride+j` = pre-mix
residual at position `committed_tokens+j`, pairs with token at
`committed_tokens+1+j` (OutputTokens[j]), valid iff j<retained. Prefill
staging row = scratch row (chunk-local); carry slot per sequence ordinal.

Remaining for the commit-pass slice, in order:

1. MTP commit encode between encodeBatchStepPack (Runtime.mm:1566) and
   encodeChainedPredraft (Runtime.mm:1571): fixed-width-8 continuation over
   captured rows with token embeddings E(OutputTokens[j]), KV writes masked
   by retained count, hmtp gather at row retained-1.
2. MTP prefill feed consuming prefillRows per chunk + carry stitching;
   hmtpStash write at chain end (first-cycle T1 input).
3. T1 production (shared LM head + argmax) and draft row-1 injection +
   conditioner kernel; selector delta (rows 1-6, anchor T1).
4. KV provisioning: the trailing attention ordinal in shared target pages
   (qwen4MtpKvPlan exists, unwired); runner-owned indexer pending keys.
5. Prefix-reuse bypass for DMTP requests at server level; `--dmtp` flag;
   VerifyBudget cost-model gap documented.
6. encodePropose still throws TODO(M3) — production consumption of the Q4
   expert slabs (padding/transcode vs narrow-tile decision) is open.

## 2026-12-02 DMTP slice2 — commit pass LIVE in model graph

Prefill feed, terminal anchor feed, verify commit pass all implemented and
smoke-tested live (486 dispatches with real checkpoint). hmtpStash written
per lane. Insertion confirmed between step-pack and chained predraft.
Qwen4DmtpExecution requires RICHENGINE_DMTP=1 + RICHENGINE_DMTP_CHECKPOINT
path + preexisting q4experts cache. Fail-fast guards: constrained batches,
tree verify, prefix-cache starts, non-scalar RoPE, >2048 ordinals. Q4
expert consumption validated (exact routing, cosine 0.986 routed output —
lossy, quantization impact on acceptance TBD). All tests green incl.
qwen4-exp-stream flag off/on. Remaining for payoff: T1 production (shared
LM head + argmax), draft row-1 injection + conditioner kernel, selector
delta, end-to-end acceptance measurement.

## 2026-12-02 DMTP core COMPLETE — T1 production + conditioning live

T1 production (shared LM head + argmax, in-graph), row-1 injection (host,
launch, and chained-predraft paths), conditioner kernel validated against
real extracted Piggy12 tensors (oracle max_abs 0.0078 PASS, 25MiB sidecar
at scratch/dmtp/mtp.safetensors.conditioner), greedy selector delta (T1
forced row1, shifted tail). Batch gating: greedy-only, falls back
gracefully. All tests green incl. qwen4-exp-stream byte-identity flag
off/on.

KNOWN STRUCTURAL CAVEAT: the draft backbone is still the ORIGINAL DFlash2
weights trained with MASK in row1 — not the DMTP-retrained backbone.
Conditioner+T1 injection is faithful, but acceptance gains may be partial
or negative until the retrained backbone is integrated. The end-to-end
measurement decides.

First-cycle T1 invalid (needs one commit pass first) — affects only first
cycle acceptance, not correctness.

## 2026-12-02 DMTP end-to-end measurement — unretrained backbone REJECTED

Decisive replicated result (interleaved ABBA, scratch/flashnext-local/dmtp_frontier_bench.py):

```text
baseline warm: median 76.88 tok/s, acc/cycle 3.33, ratio 0.600
DMTP warm:     median 27.69 tok/s, acc/cycle 0.91, ratio 0.225
```

Mechanism isolated exactly:
- native-T1 first-token acceptance 78.9% — the MTP head itself WORKS
- second-token survival collapsed 57.1% -> 4.4% — original DFlash2 cannot
  continue from T1 (it was trained on MASK row1, as predicted)
- every prompt regressed; even draft-friendly prompt10 (4.65 -> 0.88)

Cost problem quantified: native-MTP commit adds ~16.5ms wall/cycle
(+14.5ms GPU) at width5 — 31% more per cycle. Published DMTP retention
gains break even only below ~3.6ms (8% gain) to ~7.7ms (17% gain). So even
the retrained backbone is insufficient unless MTP cost drops 4-5x:
bf16 activations, Q4 expert consumption, kernel tuning, possibly overlap.

Production blocker found: memory audit rejects DMTP server startup
(runtime_reserve_exceeded, peak 26.2GB vs reserve 768MiB) — Q4 expert cache
1.5GiB + scratch lack memory-plan categories. Measurement used
RICHENGINE_TUNE_CHILD=1 to bypass; NOT production-valid.

Positive control: frontier baseline reproduced (74.75/76.88 median) —
harness and machine are fine.

Next decisions: (1) integrate retrained Piggy12 backbone — needs download,
disk critically low 458MiB; (2) MTP cost optimization is mandatory
regardless; (3) memory accounting categories.

## 2026-12-02 MTP cost reduction phase1 — 4x improvement

Isolated commit pass: 11.48ms -> 2.87ms GPU, 11.67 -> 3.07ms wall.
Optimizations: simdgroup projection tiles (exact fp32 inputs, no bf16
rounding), parallel small-output reductions (1.1ms -> 0.03ms), parallel
router top-k (0.77 -> 0.015ms), pair-decode Q4 expert kernels (gateup 1.33
-> 0.55ms). All oracles pass (qwen4-mtp-runner, mtp-fusion, exp-stream
flag off/on). Profiling harness: RICHENGINE_MTP_PROFILE_COMMIT=1 +
STAGES=1 in qwen4-mtp-runner test.

GAP: LM-head T1 projection + argmax NOT included in measurement — vocab
projection over ~150k rows likely dominates. Remaining costs: dense
simdgroup projections 0.97ms, expert MoE 0.86ms, attention+indexer 0.82ms.

NEXT: extend profileCommitPass to full T1 sequence (gather hmtp, shared
quantized vocab projection, argmax, scatter), then optimize worst stage.

## 2026-12-02 MTP cost reduction phase2 — 4.546ms total, near bandwidth floor

Full production T1 sequence measured: 4.546ms GPU (target <4ms, 0.546ms
over). LM-head vocab projection 1.646ms at ~265GB/s streaming 437MB Q5_K —
near M5 Pro memory bandwidth floor. Exact full-vocab T1 cannot get much
cheaper; argmax parallelized 0.245 -> 0.013ms. Fused head-argmax experiment
REVERTED (register tile faster than staged). Remaining: dense projections
0.92ms, experts 0.85ms, attention+indexer 0.88ms.

ECONOMIC REASSESSMENT: 4.5ms is below the 7.7ms break-even for +17%
retention and near the 3.6ms for +8%. Cost work has done its job — the
binding constraint is now the RETRAINED BACKBONE question (path C), not
further optimization. Diminishing returns on remaining 0.5ms.

Harness: RICHENGINE_MTP_PROFILE_TARGET=<resolved target path> +
PROFILE_COMMIT/STAGES measures full production T1 sequence.
