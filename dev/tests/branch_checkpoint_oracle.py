#!/usr/bin/env python3

"""Real-model numerical oracle for branch-checkpoint state restoration.

The harness drives the native protocol directly.  For every case a unique
synthetic token stream is scored twice in one real engine process:

1. the reference request starts cold, but carries the same branch boundary;
   the scheduler therefore splits prefill at that boundary while the lane
   continues without a restore;
2. the probe request repeats the byte-identical stream after the boundary
   state exists and must start from it.

Requests are serialized, prefill is single-sequence, the ANE split is off,
and both continuations cover the same logical positions.  Consequently the
reference and probe execute the same post-boundary chunk shapes and reduction
orders.  Their raw final-position logit difference isolates snapshot/restore
error rather than ordinary prefill chunking error.  The synthetic stream is
deliberate: it is deterministic and model-independent, while every measured
value still comes from the real model, kernels, cache, and restore path.

The exact-state run is the correctness gate: with representation loss removed,
restoration must be bitwise identical here.  The default int8 codec is lossy by
design, so its run is a numerical regression envelope rather than a bitwise
proof.  Its sampled-ordering check is exact for the scored token subset when
the best reference logit leads by more than twice the maximum per-logit error.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from install import paths as install_paths  # noqa: E402
from server import protocol as wire  # noqa: E402
from server import runtime as engine_runtime  # noqa: E402

PAGE_TOKENS = 32
DEFAULT_BOUNDARY = 1024
DEFAULT_CONTINUATIONS = (1, 64, 128)
DEFAULT_MODEL = (
    install_paths.MODELS / "OBLITERATUS/Ornith-1.5-9B-OBLITERATED:Q4_K_M"
)


class OracleFailure(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise OracleFailure(message)


def deterministic_stream(length: int, case_index: int, modulus: int) -> list[int]:
    """One deterministic stream whose first KV block differs by case."""
    state = (0x9E3779B9 + case_index * 0x45D9F3B) & 0xFFFFFFFF
    result = []
    for _ in range(length):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        result.append(1 + (state >> 8) % (modulus - 1))
    # The first differing token already makes the first cached KV block differ,
    # so no case can inherit the previous case's boundary state.
    result[0] = 1 + (case_index * 733) % (modulus - 1)
    return result


def deterministic_scores(count: int, modulus: int) -> tuple[int, ...]:
    state = 0xC0FFEE11
    result = []
    seen = set()
    while len(result) < count:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        token = 1 + (state >> 7) % (modulus - 1)
        if token not in seen:
            seen.add(token)
            result.append(token)
    return tuple(result)


def status_json(runtime: engine_runtime.MultiplexedRuntime) -> dict[str, Any]:
    return json.loads(runtime.status().json)


def checkpoint_publications(runtime: engine_runtime.MultiplexedRuntime) -> int:
    return int(status_json(runtime).get("cache", {}).get("checkpoint_publications", 0))


def score_frame(
    prompt: tuple[int, ...], scores: tuple[int, ...], boundary: int
) -> wire.RequestFrame:
    return wire.RequestFrame(
        request_id=0,
        priority=wire.RequestPriority.NORMAL,
        absolute_deadline_unix_micros=0,
        remaining_deadline_micros=0,
        logical_max_output_tokens=0,
        prompt_tokens=prompt,
        sampling=wire.SamplingParameters(),
        seed=0,
        constraint=wire.ConstraintMode.NONE,
        image_spans=(),
        image_pixels=b"",
        audio_spans=(),
        audio_mel=b"",
        return_progress=False,
        score_tokens=scores,
        generation_prompt_tokens=0,
        flags=wire.RequestFlag.NGRAM_CORPUS_OPT_OUT,
        shared_prefix_tokens=0,
        branch_boundary_tokens=boundary,
    )


def submit_score(
    runtime: engine_runtime.MultiplexedRuntime,
    prompt: tuple[int, ...],
    scores: tuple[int, ...],
    boundary: int,
    timeout: float,
) -> tuple[wire.DoneEvent, wire.StartEvent]:
    events: list[wire.EngineEvent] = []
    request = engine_runtime.GenerationRequest(
        score_frame(prompt, scores, boundary),
        time.monotonic() + timeout,
        None,
        None,
    )
    call = runtime.submit(request, on_event=lambda _call, event: events.append(event))
    done = call.result(timeout)
    starts = [event for event in events if isinstance(event, wire.StartEvent)]
    require(len(starts) == 1, "score request did not produce exactly one start event")
    require(
        len(done.option_logits) == len(scores),
        f"score logit count mismatch: {len(done.option_logits)} != {len(scores)}",
    )
    require(
        all(math.isfinite(value) for value in done.option_logits),
        "score request returned a non-finite logit",
    )
    return done, starts[0]


def compare_logits(
    reference: tuple[float, ...], probe: tuple[float, ...]
) -> dict[str, Any]:
    require(len(reference) == len(probe), "logit vector shape mismatch")
    differences = [abs(left - right) for left, right in zip(reference, probe)]
    dot = sum(left * right for left, right in zip(reference, probe))
    left_square = sum(left * left for left in reference)
    right_square = sum(right * right for right in probe)
    denominator = math.sqrt(left_square * right_square)
    argmax_reference = max(range(len(reference)), key=reference.__getitem__)
    argmax_probe = max(range(len(probe)), key=probe.__getitem__)
    ordered_reference = sorted(reference, reverse=True)
    sampled_margin = ordered_reference[0] - ordered_reference[1]
    max_abs_error = max(differences)
    return {
        "max_abs_error": max_abs_error,
        "mean_abs_error": sum(differences) / len(differences),
        "rmse": math.sqrt(sum(error * error for error in differences) / len(differences)),
        # A scaled relative error; the max(1, |reference|) denominator avoids
        # exploding near zero while remaining exact for large logits.
        "max_scaled_error": max(
            error / max(1.0, abs(reference[index]))
            for index, error in enumerate(differences)
        ),
        "cosine": dot / denominator if denominator else 1.0,
        "nonzero_differences": sum(error != 0.0 for error in differences),
        "argmax_equal": argmax_reference == argmax_probe,
        "reference_argmax_index": argmax_reference,
        "probe_argmax_index": argmax_probe,
        "reference_sampled_margin": sampled_margin,
        "margin_error_ratio": (
            None if max_abs_error == 0.0 else sampled_margin / (2.0 * max_abs_error)
        ),
        # When the best sampled logit leads the second by more than twice the
        # maximum per-logit error, no restore error can reorder those two.
        "sampled_ordering_guaranteed": sampled_margin > 2.0 * max_abs_error,
    }


def run_case(
    runtime: engine_runtime.MultiplexedRuntime,
    *,
    boundary: int,
    continuation: int,
    case_index: int,
    token_modulus: int,
    scores: tuple[int, ...],
    timeout: float,
) -> dict[str, Any]:
    length = boundary + continuation
    prompt = tuple(deterministic_stream(length, case_index, token_modulus))
    publications_before = checkpoint_publications(runtime)
    reference_done, reference_start = submit_score(
        runtime, prompt, scores, boundary, timeout
    )
    publications_after_reference = checkpoint_publications(runtime)
    probe_done, probe_start = submit_score(runtime, prompt, scores, boundary, timeout)

    publication_delta = publications_after_reference - publications_before
    result = {
        "case": case_index,
        "boundary_tokens": boundary,
        "continuation_tokens": continuation,
        "prompt_tokens": length,
        "scored_position": length,
        "reference_matched_tokens": reference_start.matched_prompt_tokens,
        "probe_matched_tokens": probe_start.matched_prompt_tokens,
        "reference_lane": reference_start.lane,
        "probe_lane": probe_start.lane,
        "checkpoint_publication_delta": publication_delta,
        "reference_prefill_micros": reference_done.prefill_micros,
        "probe_prefill_micros": probe_done.prefill_micros,
        **compare_logits(reference_done.option_logits, probe_done.option_logits),
    }
    require(
        reference_start.matched_prompt_tokens == 0,
        f"reference was cache-contaminated at case {case_index}: "
        f"matched {reference_start.matched_prompt_tokens}",
    )
    require(
        probe_start.matched_prompt_tokens == boundary,
        f"probe did not restore the branch boundary at case {case_index}: "
        f"matched {probe_start.matched_prompt_tokens}, expected {boundary}",
    )
    require(
        publication_delta >= 1,
        f"reference published no checkpoint at case {case_index}",
    )
    return result


def run_format(
    args: argparse.Namespace, cached_states: str, scores: tuple[int, ...]
) -> dict[str, Any]:
    package = args.package.resolve()
    binary = args.binary.resolve()
    cache_directory = None
    command = [
        str(binary),
        "serve-native",
        str(package),
        str(args.max_context),
        "auto",
    ]
    if args.cache_disk_bytes:
        cache_directory = tempfile.TemporaryDirectory(prefix="branch-oracle-cache-")
        command += [str(args.cache_disk_bytes), "--cache-dir", cache_directory.name]
    command += [
        "--kv-format",
        args.kv_format,
        "--ane",
        "off",
    ]
    environment = dict(os.environ)
    # These controls make the oracle measure restoration rather than batching
    # or speculative cross-request variation.  They do not alter production
    # defaults; they are the child process's environment only.
    environment["RICHENGINE_PREFILL_SOLO"] = "1"
    environment["RICHENGINE_NGRAM_CORPUS"] = "0"
    environment["RICHENGINE_CACHED_STATES"] = cached_states

    runtime = engine_runtime.MultiplexedRuntime(
        command,
        startup_timeout=args.startup_timeout,
        env=environment,
    )
    try:
        runtime.wait_ready(args.startup_timeout)
        cases = []
        for case_index, continuation in enumerate(args.continuations):
            cases.append(
                run_case(
                    runtime,
                    boundary=args.boundary,
                    continuation=continuation,
                    case_index=case_index,
                    token_modulus=args.token_modulus,
                    scores=scores,
                    timeout=args.request_timeout,
                )
            )
        final_status = status_json(runtime)
    finally:
        runtime.close()

    max_abs = max(case["max_abs_error"] for case in cases)
    worst_cosine = min(case["cosine"] for case in cases)
    if cached_states == "exact":
        passed = all(case["max_abs_error"] <= args.exact_max_abs for case in cases)
    else:
        passed = all(
            case["max_abs_error"] <= args.int8_max_abs
            and case["cosine"] >= args.int8_min_cosine
            and case["argmax_equal"]
            and case["sampled_ordering_guaranteed"]
            for case in cases
        )
    return {
        "cached_states": cached_states,
        "passed": passed,
        "max_abs_error": max_abs,
        "worst_cosine": worst_cosine,
        "cases": cases,
        "status": {
            "checkpoint_publications": final_status.get("cache", {}).get(
                "checkpoint_publications"
            ),
            "cache_hits": final_status.get("cache", {}).get("hits"),
            "cold_misses": final_status.get("cache", {}).get("cold_misses"),
            "state_entries": final_status.get("state", {}).get("entries"),
            "prefill_batches_by_width": final_status.get("scheduler", {}).get(
                "prefill_batches_by_width"
            ),
        },
    }


def parse_continuations(text: str) -> tuple[int, ...]:
    try:
        values = tuple(int(part) for part in text.split(",") if part)
    except ValueError as error:
        raise argparse.ArgumentTypeError("continuations must be comma-separated integers") from error
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("continuations must be positive integers")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "package",
        type=Path,
        nargs="?",
        default=DEFAULT_MODEL,
        help=f"model package root (default: {DEFAULT_MODEL})",
    )
    parser.add_argument("--binary", type=Path, default=ROOT / "build/richengine")
    parser.add_argument("--max-context", type=int, default=8192)
    parser.add_argument(
        "--cache-disk-bytes",
        type=int,
        default=0,
        help="optional native disk-state quota; zero keeps the oracle RAM-only",
    )
    parser.add_argument("--kv-format", choices=("int8", "bf16"), default="int8")
    parser.add_argument(
        "--cached-states",
        choices=("exact", "int8", "both"),
        default="both",
        help="state cache representation(s) to validate",
    )
    parser.add_argument("--boundary", type=int, default=DEFAULT_BOUNDARY)
    parser.add_argument(
        "--continuations",
        type=parse_continuations,
        default=DEFAULT_CONTINUATIONS,
        help="comma-separated post-boundary continuation lengths",
    )
    parser.add_argument("--score-token-count", type=int, default=255)
    parser.add_argument(
        "--token-modulus",
        type=int,
        default=4000,
        help="synthetic input/score ids stay below this vocabulary modulus",
    )
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--request-timeout", type=float, default=180.0)
    parser.add_argument(
        "--exact-max-abs",
        type=float,
        default=0.0,
        help="pass ceiling for exact-state restore error",
    )
    parser.add_argument(
        "--int8-max-abs",
        type=float,
        default=0.20,
        help="pass ceiling for int8-state restore error in logits",
    )
    parser.add_argument(
        "--int8-min-cosine",
        type=float,
        default=0.999,
        help="pass floor for int8 restored/reference logit cosine",
    )
    parser.add_argument("--json", action="store_true", help="print only the JSON report")
    args = parser.parse_args()
    require(args.boundary > 0 and args.boundary % PAGE_TOKENS == 0,
            "boundary must be a positive multiple of 32 tokens")
    require(2 <= args.score_token_count <= 255,
            "score token count must be in [2, 255]")
    require(args.token_modulus > args.score_token_count + 1,
            "token modulus leaves too few distinct score tokens")
    require(
        args.boundary + max(args.continuations) <= args.max_context,
        "boundary plus continuation exceeds max context",
    )
    return args


def main() -> int:
    try:
        args = parse_args()
        require(args.package.exists(), f"model package does not exist: {args.package}")
        require(args.binary.exists(), f"native binary does not exist: {args.binary}")
        scores = deterministic_scores(args.score_token_count, args.token_modulus)
        formats = ("exact", "int8") if args.cached_states == "both" else (args.cached_states,)
        reports = [run_format(args, cached_states, scores) for cached_states in formats]
        passed = all(report["passed"] for report in reports)
        document = {
            "schema_version": 1,
            "passed": passed,
            "model": str(args.package),
            "binary": str(args.binary),
            "methodology": {
                "comparison": "continuous native reference versus restored probe",
                "same_token_stream": True,
                "same_scored_positions": True,
                "same_post_boundary_chunking": True,
                "serialized_single_sequence_prefill": True,
                "ane": "off",
                "boundary_tokens": args.boundary,
                "continuations": list(args.continuations),
                "score_token_count": len(scores),
                "token_modulus": args.token_modulus,
            },
            "pass_criteria": {
                "exact": {
                    "max_abs_error_leq": args.exact_max_abs,
                },
                "int8": {
                    "max_abs_error_leq": args.int8_max_abs,
                    "cosine_geq": args.int8_min_cosine,
                    "sampled_argmax_equal": True,
                    "sampled_ordering_guaranteed": True,
                },
                "structural": {
                    "reference_matched_tokens": 0,
                    "probe_matched_tokens": args.boundary,
                    "checkpoint_publication_delta_geq": 1,
                },
            },
            "formats": reports,
        }
        if args.json:
            print(json.dumps(document, indent=2, sort_keys=True))
        else:
            for report in reports:
                for case in report["cases"]:
                    print(
                        f"{report['cached_states']} continuation={case['continuation_tokens']}: "
                        f"max_abs={case['max_abs_error']:.9g} "
                        f"mean_abs={case['mean_abs_error']:.9g} "
                        f"rmse={case['rmse']:.9g} cosine={case['cosine']:.9f} "
                        f"nonzero={case['nonzero_differences']}/{len(scores)} "
                        f"restore_match={case['probe_matched_tokens']} "
                        f"argmax_equal={case['argmax_equal']} "
                        f"margin_ratio={case['margin_error_ratio']}",
                        flush=True,
                    )
                print(
                    f"{report['cached_states']}: "
                    f"{'PASS' if report['passed'] else 'FAIL'} "
                    f"max_abs={report['max_abs_error']:.9g} "
                    f"worst_cosine={report['worst_cosine']:.9f}",
                    flush=True,
                )
            print(json.dumps({"passed": passed, "formats": [
                {
                    "cached_states": report["cached_states"],
                    "passed": report["passed"],
                    "max_abs_error": report["max_abs_error"],
                    "worst_cosine": report["worst_cosine"],
                }
                for report in reports
            ]}, sort_keys=True), flush=True)
        return 0 if passed else 1
    except (OracleFailure, engine_runtime.EngineRuntimeError, TimeoutError) as error:
        print(f"branch checkpoint oracle: FAIL: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
