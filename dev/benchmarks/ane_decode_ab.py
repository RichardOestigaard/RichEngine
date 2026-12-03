#!/usr/bin/env python3
"""Controlled ABBA comparison of draft-backend decode modes.

The metric is decode latency per token, so lower is better. Each round starts
its own server, warms it once, records raw samples as JSONL, and compares the
four ABBA rounds with dev/benchmarks/abba.py.

Example:
  .venv/bin/python dev/benchmarks/ane_decode_ab.py \
    --candidate no-gpu-predraft --samples 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import abba  # noqa: E402
import smoke_real  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "ornith-ai/Ornith-1.5-9B-MLX-4bit"

ARM_ENVIRONMENTS = {
    "default": {},
    "no-gpu-predraft": {"RICHENGINE_GPU_PREDRAFT": "0"},
    "no-overlap": {"RICHENGINE_PREDRAFT_OVERLAP_OFF": "1"},
    "legacy-ane": {"RICHENGINE_GPU_PREDRAFT": "0"},
    "ane-dspark": {},
}

STATUS_PATHS = {
    "decode_output_tokens": ("metrics", "decode_output_tokens"),
    "decode_wall_ms": ("metrics", "decode_wall_ms"),
    "drafted_tokens": ("metrics", "drafted_tokens"),
    "accepted_draft_tokens": ("metrics", "accepted_draft_tokens"),
    "gpu_predrafts_armed": ("ngram", "gpu_predrafts_armed"),
    "gpu_predrafts_adopted": ("ngram", "gpu_predrafts_adopted"),
    "gpu_predrafts_rejected": ("ngram", "gpu_predrafts_rejected"),
    "gpu_predrafts_suppressed": ("ngram", "gpu_predrafts_suppressed"),
    "ngram_predrafted_batches": ("ngram", "predrafted_batches"),
}


def varied_prompt() -> str:
    words = (
        "river market committee engine harvest signal border orchard pilot "
        "ledger fabric canvas harbor meadow beacon cellar diagram vertex "
        "pillar margin copper lantern prairie tunnel solder anchor ember "
        "quartz willow furnace granite sparrow needle cipher timber"
    ).split()
    rng = random.Random(20261103)
    sentences = []
    for index in range(150):
        chosen = rng.sample(words, 7)
        sentences.append(
            f"In week {index}, the {chosen[0]} team reviewed the {chosen[1]} "
            f"ledger, shipped {rng.randint(3, 97)} units of {chosen[2]} to "
            f"the {chosen[3]} district, and documented why the {chosen[4]} "
            f"audit changed the {chosen[5]} before the {chosen[6]} review."
        )
    return (
        "Read these field notes, then continue them in the same factual style.\n\n"
        + " ".join(sentences)
    )


class ServerArgs:
    def __init__(self, args: argparse.Namespace, package: Path):
        self.package = package
        self.binary = args.binary.resolve()
        self.model = args.model
        self.max_context = args.max_context
        self.max_memory = args.max_memory
        self.max_cache_disk = None
        self.max_image_pixels = None
        self.kv_format = args.kv_format


def nested_get(document: dict, path: tuple[str, ...]):
    node = document
    for key in path:
        if not isinstance(node, dict):
            return None
        node = node.get(key)
    return node


def status_delta(before: dict, after: dict, path: tuple[str, ...]):
    end = nested_get(after, path)
    start = nested_get(before, path)
    if isinstance(start, (int, float)) and isinstance(end, (int, float)):
        return end - start
    return None


def response_text(body: dict) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content", choice.get("text", ""))
    if isinstance(content, str):
        return content
    return json.dumps(content, sort_keys=True)


def parse_env(items: list[str]) -> dict:
    result = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"environment override needs KEY=VALUE: {item}")
        key, value = item.split("=", 1)
        result[key] = value
    return result


def arm_environment(args: argparse.Namespace, arm_name: str, extra: dict) -> dict:
    env = dict(ARM_ENVIRONMENTS[arm_name])
    if arm_name == "legacy-ane":
        if not args.ane_artifact:
            raise ValueError("legacy-ane requires --ane-artifact")
        env["RICHENGINE_ANE_PREDRAFT"] = str(args.ane_artifact.resolve())
    if arm_name == "ane-dspark":
        if not args.ane_artifact:
            raise ValueError("ane-dspark requires --ane-artifact")
        env["RICHENGINE_ANE_DSPARK"] = str(args.ane_artifact.resolve())
    env.update(extra)
    return env


def stray_server_pids() -> list[int]:
    import subprocess

    out = subprocess.run(
        ["ps", "-axo", "pid=,command="], capture_output=True, text=True, timeout=5
    )
    pids = []
    for line in out.stdout.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        pid, command = int(fields[0]), fields[1]
        if pid == os.getpid():
            continue
        if "server.server" in command and str(ROOT) in command:
            pids.append(pid)
    return pids


def kill_stray_servers() -> list[int]:
    pids = stray_server_pids()
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    return pids


def get_status(port: int) -> dict:
    status, body = smoke_real.request(port, "GET", "/status", timeout=30)
    if status != 200:
        raise smoke_real.SmokeFailure(f"/status returned {status}: {body}")
    return body


def decode_sample(
    port: int, args: argparse.Namespace, prompt: str, completion_tokens: int | None = None
) -> dict:
    before = get_status(port)
    status, body = smoke_real.request(
        port,
        "POST",
        "/v1/chat/completions",
        smoke_real.chat_body(
            args.model,
            prompt,
            max_completion_tokens=completion_tokens or args.completion_tokens,
            temperature=0,
        ),
        timeout=args.request_timeout,
    )
    if status != 200:
        raise smoke_real.SmokeFailure(f"decode returned {status}: {body}")
    after = get_status(port)
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    tokens_per_second = timings.get("predicted_per_second")
    if not tokens_per_second or tokens_per_second <= 0:
        raise smoke_real.SmokeFailure(f"missing decode timing: {body}")
    text = response_text(body)
    record = {
        "tokens_per_second": tokens_per_second,
        "ms_per_token": 1000.0 / tokens_per_second,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "finish_reason": (body.get("choices") or [{}])[0].get("finish_reason"),
        "memory_pressure": after.get("memory_pressure"),
        "system_memory_pressure": nested_get(
            after, ("memory_governor", "system_pressure")
        ),
        "thermal_state": nested_get(after, ("instance", "thermal_state")),
    }
    for name, path in STATUS_PATHS.items():
        record[name] = status_delta(before, after, path)
    drafted = record.get("drafted_tokens") or 0
    accepted = record.get("accepted_draft_tokens") or 0
    completion = record.get("completion_tokens") or 0
    cycles = max(completion - accepted, 1)
    record["acceptance_rate"] = accepted / drafted if drafted else None
    record["decode_cycles"] = cycles
    record["accepted_per_cycle"] = accepted / cycles
    return record


def run_round(
    args: argparse.Namespace,
    package: Path,
    arm_name: str,
    env: dict,
    prompt: str,
) -> list[dict]:
    started = time.monotonic()
    server = smoke_real.RealServer(ServerArgs(args, package), env)
    try:
        smoke_real.validate_status(server.wait_ready(args.startup_timeout), args.kv_format)
        startup_seconds = time.monotonic() - started
        # The warm-up also publishes any first-use caches before measurement.
        for _ in range(args.warmup_samples):
            decode_sample(
                server.port,
                args,
                prompt,
                completion_tokens=min(args.warmup_tokens, args.completion_tokens),
            )
        rows = []
        for index in range(args.samples):
            row = decode_sample(server.port, args, prompt)
            row["server_startup_seconds"] = startup_seconds
            rows.append(row)
        return rows
    finally:
        server.close()
        if args.settle_seconds:
            time.sleep(args.settle_seconds)


def write_markdown(path: Path, result: dict) -> None:
    lines = [
        "# ANE decode ABBA summary",
        "",
        f"- Model: `{result['model']}`",
        f"- Baseline: `{result['baseline_arm']}`",
        f"- Candidate: `{result['candidate_arm']}`",
        f"- Verdict: **{result['comparison']['verdict']}**",
        f"- Regression: {result['comparison']['regression']:+.2%}",
        f"- Bound: {result['comparison']['bound']:.2%}",
        f"- Noise: {result['comparison']['noise']:.2%}",
        f"- Output hashes consistent: {result['output_hash_consistent']}",
        "",
        "| round | arm | samples | median ms/token | median tok/s |",
        "|---:|---|---:|---:|---:|",
    ]
    for index, round_info in enumerate(result["round_summaries"]):
        lines.append(
            f"| {index} | {round_info['arm_role']} | {round_info['samples']} | "
            f"{round_info['median_ms_per_token']:.3f} | "
            f"{round_info['median_tokens_per_second']:.2f} |"
        )
    if result["noise_warnings"]:
        lines.extend(["", "## Noise warnings"])
        lines.extend(f"- {warning}" for warning in result["noise_warnings"])
    lines.extend(["", f"Raw records: `{result['jsonl']}`", ""])
    path.write_text("\n".join(lines))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/richengine")
    parser.add_argument("--package", type=Path)
    parser.add_argument("--baseline", choices=sorted(ARM_ENVIRONMENTS), default="default")
    parser.add_argument("--candidate", choices=sorted(ARM_ENVIRONMENTS), default="no-gpu-predraft")
    parser.add_argument("--baseline-env", action="append", default=[])
    parser.add_argument("--candidate-env", action="append", default=[])
    parser.add_argument("--ane-artifact", type=Path)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--completion-tokens", type=int, default=128)
    parser.add_argument("--warmup-tokens", type=int, default=16)
    parser.add_argument("--warmup-samples", type=int, default=1)
    parser.add_argument("--max-context", type=int, default=16384)
    parser.add_argument("--max-memory")
    parser.add_argument("--kv-format", default="int8")
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=300)
    parser.add_argument("--settle-seconds", type=float, default=20)
    parser.add_argument("--kill-stray", action="store_true")
    args = parser.parse_args()

    if args.samples < 1:
        raise SystemExit("--samples must be positive")
    if args.warmup_samples < 0:
        raise SystemExit("--warmup-samples must be non-negative")
    if args.warmup_tokens < 1:
        raise SystemExit("--warmup-tokens must be positive")
    if args.baseline == args.candidate:
        raise SystemExit("baseline and candidate arms must differ")
    if args.ane_artifact and not args.ane_artifact.exists():
        raise SystemExit(f"missing ANE artifact: {args.ane_artifact}")

    package = args.package or ROOT / "install/models" / args.model
    if not package.exists():
        raise SystemExit(f"missing installed model package: {package}")
    if not args.binary.exists():
        raise SystemExit(f"missing richengine binary: {args.binary}")

    if args.kill_stray:
        killed = kill_stray_servers()
        if killed:
            print(f"killed stray repo servers: {killed}", flush=True)
            time.sleep(max(args.settle_seconds, 5))
    elif stray_server_pids():
        print("warning: stray repo server processes detected", file=sys.stderr)

    baseline_extra = parse_env(args.baseline_env)
    candidate_extra = parse_env(args.candidate_env)
    arms = {
        "baseline": {
            "name": args.baseline,
            "env": arm_environment(args, args.baseline, baseline_extra),
        },
        "candidate": {
            "name": args.candidate,
            "env": arm_environment(args, args.candidate, candidate_extra),
        },
    }
    prompt = args.prompt_file.read_text() if args.prompt_file else varied_prompt()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = args.output_dir or ROOT / "scratch" / "ane-decode-ab"
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"{stamp}-{args.baseline}-vs-{args.candidate}.jsonl"
    summary_path = jsonl_path.with_suffix(".md")

    round_order = ["baseline", "candidate", "candidate", "baseline"]
    rounds: list[list[dict]] = []
    with jsonl_path.open("w") as raw:
        for round_index, role in enumerate(round_order):
            arm = arms[role]
            rows = run_round(args, package, arm["name"], arm["env"], prompt)
            rounds.append(rows)
            for sample_index, row in enumerate(rows):
                record = {
                    "round": round_index,
                    "sample": sample_index,
                    "arm_role": role,
                    "arm_name": arm["name"],
                    "model": args.model,
                    "environment": arm["env"],
                    **row,
                }
                raw.write(json.dumps(record, sort_keys=True) + "\n")
                raw.flush()

    metric_rounds = [[row["ms_per_token"] for row in rows] for rows in rounds]
    comparison = abba.compare_samples(metric_rounds)
    round_summaries = []
    for role, rows in zip(round_order, rounds):
        round_summaries.append(
            {
                "arm_role": role,
                "samples": len(rows),
                "median_ms_per_token": statistics.median(
                    row["ms_per_token"] for row in rows
                ),
                "median_tokens_per_second": statistics.median(
                    row["tokens_per_second"] for row in rows
                ),
            }
        )

    hashes = {
        row["output_sha256"]
        for rows in rounds
        for row in rows
        if row.get("output_sha256")
    }
    pressure_values = {
        (row.get("memory_pressure"), row.get("system_memory_pressure"))
        for rows in rounds
        for row in rows
    }
    noise_warnings = []
    if comparison["verdict"] == abba.INCONCLUSIVE:
        noise_warnings.append("ABBA spread exceeded 5%; rerun on an idle machine")
    if len(pressure_values) > 1:
        noise_warnings.append(f"memory pressure varied across samples: {sorted(pressure_values)!r}")
    if len(hashes) != 1:
        noise_warnings.append("same-width greedy output hashes differed across arms")

    result = {
        "model": args.model,
        "baseline_arm": args.baseline,
        "candidate_arm": args.candidate,
        "comparison": comparison,
        "comparison_description": abba.describe(comparison),
        "round_summaries": round_summaries,
        "output_hash_consistent": len(hashes) == 1,
        "output_hashes": sorted(hashes),
        "noise_warnings": noise_warnings,
        "jsonl": str(jsonl_path),
        "summary": str(summary_path),
    }
    write_markdown(summary_path, result)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if comparison["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
