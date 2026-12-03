#!/usr/bin/env python3
"""A/B benchmark for admission-time n-gram hint packing and scanning."""

import argparse
import collections
import gc
import json
import random
import statistics
import sys
import time
from array import array
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from server import backend as backend_api
from server import protocol as wire


def legacy_pack_tokens(tokens):
    try:
        return array("I", tokens).tobytes()
    except (OverflowError, TypeError, ValueError):
        return b""


class AllocationProxy:
    def __init__(self):
        self.pack_calls = 0
        self.pack_result_bytes = 0
        self.prompt_pack_calls = 0
        self.prompt_pack_result_bytes = 0
        self.output_pack_calls = 0
        self.output_pack_result_bytes = 0
        self.concat_calls = 0
        self.concat_result_bytes = 0

    def record_pack(self, kind, result):
        size = len(result)
        self.pack_calls += 1
        self.pack_result_bytes += size
        if kind == "prompt":
            self.prompt_pack_calls += 1
            self.prompt_pack_result_bytes += size
        else:
            self.output_pack_calls += 1
            self.output_pack_result_bytes += size
        return result

    def record_concat(self, result):
        self.concat_calls += 1
        self.concat_result_bytes += len(result)
        return result

    def as_dict(self):
        return {
            "pack_calls": self.pack_calls,
            "pack_result_bytes": self.pack_result_bytes,
            "prompt_pack_calls": self.prompt_pack_calls,
            "prompt_pack_result_bytes": self.prompt_pack_result_bytes,
            "output_pack_calls": self.output_pack_calls,
            "output_pack_result_bytes": self.output_pack_result_bytes,
            "concat_calls": self.concat_calls,
            "concat_result_bytes": self.concat_result_bytes,
            "allocation_proxy_bytes": self.pack_result_bytes + self.concat_result_bytes,
        }


def metered_legacy_pack(meter, tokens, kind):
    return meter.record_pack(kind, legacy_pack_tokens(tokens))


def legacy_prompt_bytes(meter, job):
    prefix = metered_legacy_pack(meter, job.prefix_tokens, "prompt")
    prompt = metered_legacy_pack(meter, job.prompt_tokens, "prompt")
    return meter.record_concat(prefix + prompt)


def legacy_ngram_hint(meter, job, recent_prompts, recent_outputs):
    """The production hint logic before packed-prompt caching, verbatim in
    control flow and evidence order."""
    if job.response_previous_id:
        return True
    if job.constraint is not None or job.may_call_tools:
        return True
    prompt = legacy_prompt_bytes(meter, job)
    if not prompt:
        return False
    for earlier in recent_prompts:
        if earlier and prompt.startswith(earlier):
            return True
    tail = prompt[-backend_api._NGRAM_SUFFIX_PROBE * 4 :]
    if len(tail) == backend_api._NGRAM_SUFFIX_PROBE * 4:
        for emitted in recent_outputs:
            if emitted.find(tail) >= 0:
                return True
    return False


def make_job(request_id, prompt_tokens, prefix_tokens):
    return backend_api.Job(
        request_id=request_id,
        prompt_tokens=prompt_tokens,
        max_new_tokens=1,
        seed=0,
        sampling=wire.SamplingParameters(),
        deadline=time.monotonic() + 60.0,
        prefix_tokens=prefix_tokens,
    )


def random_tokens(rng, count):
    return [rng.randrange(1, 1 << 31) for _ in range(count)]


def build_workload(args):
    rng = random.Random(args.seed)
    prefix_tokens = tuple(random_tokens(rng, args.prefix_tokens))
    base_prompt = random_tokens(rng, args.prompt_tokens)
    prompts = []
    for index in range(args.requests):
        prompt = list(base_prompt)
        prompt[0] = (1 << 31) + index
        prompts.append(prompt)

    preload_prompts = []
    for index in range(backend_api._NGRAM_HINT_RING):
        prompt = list(base_prompt)
        prompt[0] = (1 << 31) + 0x10000 + index
        preload_prompts.append(backend_api._pack_prompt_tokens(prefix_tokens, prompt))

    preload_outputs = [
        legacy_pack_tokens(random_tokens(rng, args.output_tokens))
        for _ in range(backend_api._NGRAM_HINT_RING)
    ]
    output_tokens = random_tokens(rng, args.output_tokens)
    return {
        "prefix_tokens": prefix_tokens,
        "prompts": prompts,
        "preload_prompts": preload_prompts,
        "preload_outputs": preload_outputs,
        "output_tokens": output_tokens,
    }


def legacy_harness(workload):
    return {
        "prompts": collections.deque(
            workload["preload_prompts"], maxlen=backend_api._NGRAM_HINT_RING
        ),
        "outputs": collections.deque(
            workload["preload_outputs"], maxlen=backend_api._NGRAM_HINT_RING
        ),
    }


def optimized_harness(workload):
    harness = SimpleNamespace(
        recent_prompts=collections.deque(maxlen=backend_api._NGRAM_HINT_RING),
        recent_outputs=collections.deque(maxlen=backend_api._NGRAM_HINT_RING),
        recent_output_bytes=0,
    )
    harness.recent_prompts.extend(workload["preload_prompts"])
    for packed in workload["preload_outputs"]:
        backend_api.NativeBackend._remember_output(harness, packed)
    return harness


def run_legacy(workload):
    harness = legacy_harness(workload)
    jobs = [
        make_job(index + 1, prompt, workload["prefix_tokens"])
        for index, prompt in enumerate(workload["prompts"])
    ]
    meter = AllocationProxy()
    hinted = 0
    scanned_output_bytes = 0
    output_ring_bytes = sum(len(output) for output in harness["outputs"])
    probe_tokens = len(workload["prefix_tokens"]) + len(workload["prompts"][0])
    if probe_tokens < backend_api._NGRAM_SUFFIX_PROBE:
        output_ring_bytes = 0
    gc.collect()
    started = time.perf_counter()
    for job in jobs:
        scanned_output_bytes += output_ring_bytes
        hinted += legacy_ngram_hint(meter, job, harness["prompts"], harness["outputs"])
        harness["prompts"].append(legacy_prompt_bytes(meter, job))
        harness["outputs"].append(
            metered_legacy_pack(meter, workload["output_tokens"], "output")
        )
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed,
        "hinted": hinted,
        "allocation_proxy": meter.as_dict(),
        "final_output_ring_entries": len(harness["outputs"]),
        "final_output_ring_bytes": sum(len(output) for output in harness["outputs"]),
        "scanned_output_bytes": scanned_output_bytes,
    }


def run_optimized(workload):
    harness = optimized_harness(workload)
    jobs = [
        make_job(index + 1, prompt, workload["prefix_tokens"])
        for index, prompt in enumerate(workload["prompts"])
    ]
    meter = AllocationProxy()
    hinted = 0
    scanned_output_bytes = 0
    real_pack_prompt = backend_api._pack_prompt_tokens

    def metered_prompt(prefix_tokens, prompt_tokens):
        return meter.record_pack(
            "prompt", real_pack_prompt(prefix_tokens, prompt_tokens)
        )

    backend_api._pack_prompt_tokens = metered_prompt
    try:
        gc.collect()
        output_ring_bytes = harness.recent_output_bytes
        probe_tokens = len(workload["prefix_tokens"]) + len(workload["prompts"][0])
        if probe_tokens < backend_api._NGRAM_SUFFIX_PROBE:
            output_ring_bytes = 0
        started = time.perf_counter()
        for job in jobs:
            scanned_output_bytes += output_ring_bytes
            hinted += backend_api.NativeBackend._ngram_hint(harness, job)
            harness.recent_prompts.append(backend_api._job_prompt_bytes(job))
            output_ids = workload["output_tokens"]
            if len(output_ids) <= backend_api._NGRAM_HINT_OUTPUT_BYTES // 4:
                packed_output = meter.record_pack(
                    "output", backend_api._pack_tokens(output_ids)
                )
                backend_api.NativeBackend._remember_output(harness, packed_output)
        elapsed = time.perf_counter() - started
    finally:
        backend_api._pack_prompt_tokens = real_pack_prompt
    return {
        "seconds": elapsed,
        "hinted": hinted,
        "allocation_proxy": meter.as_dict(),
        "final_output_ring_entries": len(harness.recent_outputs),
        "final_output_ring_bytes": harness.recent_output_bytes,
        "scanned_output_bytes": scanned_output_bytes,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--prefix-tokens", type=int, default=4096)
    parser.add_argument("--prompt-tokens", type=int, default=16384)
    parser.add_argument("--output-tokens", type=int, default=8192)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument(
        "--output-ring-bytes",
        type=int,
        default=backend_api._NGRAM_HINT_OUTPUT_BYTES,
    )
    args = parser.parse_args()
    if min(args.requests, args.prompt_tokens, args.output_tokens) < 1:
        parser.error("requests, prompt tokens and output tokens must be positive")
    if args.prefix_tokens < 0:
        parser.error("prefix tokens must be non-negative")
    if args.repeats < 1 or args.output_ring_bytes < 1:
        parser.error("repeats and output-ring-bytes must be positive")
    return args


def main():
    args = parse_args()
    backend_api._NGRAM_HINT_OUTPUT_BYTES = args.output_ring_bytes
    workload = build_workload(args)
    arms = {"legacy": [], "optimized": []}
    for repeat in range(args.repeats):
        order = ("legacy", "optimized") if repeat % 2 == 0 else ("optimized", "legacy")
        for arm in order:
            runner = run_legacy if arm == "legacy" else run_optimized
            arms[arm].append(runner(workload))

    summaries = {}
    for arm, runs in arms.items():
        seconds = [run["seconds"] for run in runs]
        summaries[arm] = {
            "runs": runs,
            "median_seconds": statistics.median(seconds),
            "best_seconds": min(seconds),
            "median_ns_per_request": statistics.median(seconds) * 1e9 / args.requests,
        }
    legacy_median = summaries["legacy"]["median_seconds"]
    optimized_median = summaries["optimized"]["median_seconds"]
    legacy_alloc = arms["legacy"][0]["allocation_proxy"]["allocation_proxy_bytes"]
    optimized_alloc = arms["optimized"][0]["allocation_proxy"]["allocation_proxy_bytes"]
    legacy_scanned = arms["legacy"][0]["scanned_output_bytes"]
    optimized_scanned = arms["optimized"][0]["scanned_output_bytes"]
    print(
        json.dumps(
            {
                "schema_version": 1,
                "allocation_proxy_definition": (
                    "metered helper calls and returned byte-object sizes; "
                    "intermediate array backing stores are not counted"
                ),
                "workload": {
                    "requests": args.requests,
                    "prefix_tokens": args.prefix_tokens,
                    "prompt_tokens": args.prompt_tokens,
                    "output_tokens": args.output_tokens,
                    "seed": args.seed,
                    "ring_entries": backend_api._NGRAM_HINT_RING,
                    "output_ring_bytes": args.output_ring_bytes,
                    "scan_shape": (
                        "misses: shared prompt prefixes without hits "
                        "and random output tails"
                    ),
                },
                "arms": summaries,
                "comparison": {
                    "median_speedup": legacy_median / optimized_median,
                    "best_speedup": summaries["legacy"]["best_seconds"]
                    / summaries["optimized"]["best_seconds"],
                    "allocation_proxy_byte_ratio": legacy_alloc / optimized_alloc,
                    "allocation_proxy_bytes_saved_per_request": (
                        legacy_alloc - optimized_alloc
                    )
                    / args.requests,
                    "scanned_output_byte_ratio": (
                        legacy_scanned / optimized_scanned
                        if optimized_scanned
                        else None
                    ),
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
