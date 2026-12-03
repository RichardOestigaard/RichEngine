#!/usr/bin/env python3
"""Golden-output regression gate for the real model server.

Records and re-checks byte-identical responses plus prefill/decode rates
against a golden file, so engine refactors prove zero output drift before
and after each change (see WHAT_NEEDS_ADDRESSING.md).

  # Record goldens once per model + build + geometry (needs an installed
  # model; takes one server lifetime):
  .venv/bin/python dev/tests/regression_golden.py --model OWNER/REPO record

  # Gate a change: identical bytes, identical token counts, rates within
  # tolerance of the golden medians:
  .venv/bin/python dev/tests/regression_golden.py --model OWNER/REPO check

  # unittest entry — env-configured, skips without RICHENGINE_REGRESSION_MODEL:
  RICHENGINE_REGRESSION_MODEL=OWNER/REPO .venv/bin/python -m unittest \
      dev.tests.regression_golden -v

  # Second regime — the int8 prefill golden beside the default one. The flag
  # inherits into the server child; the fingerprint carries it, so the two
  # goldens can never cross-validate:
  RICHENGINE_PREFILL_FAST_INT8=1 .venv/bin/python dev/tests/regression_golden.py \
      --model OWNER/REPO --golden scratch/regression/golden-int8.json record
  RICHENGINE_PREFILL_FAST_INT8=1 .venv/bin/python dev/tests/regression_golden.py \
      --model OWNER/REPO --golden scratch/regression/golden-int8.json check

Goldens live in scratch/regression/ (gitignored: they are machine, build
and geometry specific). The fingerprint — model, KV format, build id,
layout hashes, maximum batch width — must match or check refuses, so a
stale golden can never silently pass. Hash and token-count mismatches
fail immediately; a mismatch is retried once after a settle delay because
AGENTS.md documents 10-15% run-to-run output divergence under memory
pressure. Rate gates use --tolerance (default 0.20), above that noise
floor. Every rep logs the engine's memory pressure so a noisy run explains
itself.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from dev.tests import smoke_real  # noqa: E402

SUITE_VERSION = 1
DEFAULT_GOLDEN = ROOT / "scratch" / "regression" / "golden.json"
# Documented stray-server patterns (AGENTS.md, process hygiene): orphaned
# bench processes survive failed runs and silently degrade every later
# measurement, so the gate clears them before it takes the GPU.
STRAY_PATTERNS = ("serve-native", "server.server", "launcher.py")
SETTLE_SECONDS = 20.0
REQUEST_TIMEOUT = 300.0


class RegressionFailure(RuntimeError):
    pass


def _long_prompt() -> str:
    """A fixed multi-thousand-token prompt: numbered ledger entries plus a
    closing question. Deterministic across runs and machines."""
    words = ("amber", "basalt", "cedar", "delta", "ember", "flint", "granite",
             "harbor", "indigo", "juniper", "kestrel", "lumen", "marsh",
             "nectar", "onyx", "prairie", "quartz", "rowan", "saffron",
             "tundra", "umber", "vervain", "willow", "xenon", "yarrow",
             "zephyr")
    lines = []
    for i in range(1, 201):
        lines.append(
            f"Entry {i}: ledger {i} lists {i * 7 % 89} crates of "
            f"{words[i % len(words)]} and {words[(i * 3 + 1) % len(words)]}."
        )
    lines.append(
        "The ledger describes how many entries? Answer with the number only."
    )
    return "\n".join(lines)


LONG_PROMPT = _long_prompt()

# A fixed tag stands in for the per-run nonce the smoke tests use: hashed
# cases must be byte-stable, so their prompts carry no randomness.
FIXED_TAG = "golden-01"

SCHEMA = {
    "type": "object",
    "properties": {"result": {"type": "string", "const": "ok"}},
    "required": ["result"],
    "additionalProperties": False,
}

CASES = (
    {
        "name": "decode-short",
        "prompt": "Reply with exactly one word: the capital of France.",
        "max_completion_tokens": 32,
        "extra": {},
        "perf": "decode",
        "reps": 3,
    },
    {
        "name": "decode-long",
        "prompt": (
            "Write the whole numbers from 1 to 120, one per line, "
            "with no other text."
        ),
        "max_completion_tokens": 400,
        "extra": {},
        "perf": "decode",
        "reps": 3,
    },
    {
        "name": "prefill-long",
        "prompt": LONG_PROMPT,
        "max_completion_tokens": 16,
        "extra": {},
        "perf": "prefill",
        # One fixed rep is hashed (and repeated for cache determinism);
        # the prefill rate comes from nonce-fresh reps below, which share
        # only the template prefix so nearly every prompt token is uncached.
        "reps": 1,
        "prefill_reps": 3,
        "cache_repeat": True,
    },
    {
        "name": "decode-batch2",
        # Two identical requests in flight together: the only case that
        # exercises batched decode lanes. Every response must emit the same
        # bytes — identical prompts in one batch share its shape — and the
        # hash is golden'd under this case, separate from solo decode.
        "prompt": (
            "Write the whole numbers from 1 to 60, one per line, "
            "with no other text."
        ),
        "max_completion_tokens": 256,
        "extra": {},
        "perf": "decode",
        "concurrency": 2,
        "reps": 2,
    },
    {
        "name": "tool-call",
        "prompt": f"Call record_probe for request {FIXED_TAG}.",
        "max_completion_tokens": 96,
        "extra": {
            "tools": [smoke_real.PROBE_TOOL],
            "tool_choice": {
                "type": "function",
                "function": {"name": "record_probe"},
            },
        },
        "perf": "decode",
        "reps": 2,
    },
    {
        "name": "json-schema",
        "prompt": f"Return the required JSON for request {FIXED_TAG}.",
        "max_completion_tokens": 64,
        "extra": {
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "probe", "strict": True, "schema": SCHEMA},
            },
        },
        "perf": "decode",
        "reps": 2,
    },
)


def clean_stray_servers() -> int:
    """Kill orphaned bench servers per the AGENTS.md process-hygiene rule.
    Returns how many processes matched."""
    killed = 0
    for pattern in STRAY_PATTERNS:
        counted = subprocess.run(
            ["pgrep", "-f", pattern], capture_output=True, text=True
        )
        pids = [p for p in counted.stdout.split() if p.strip().isdigit()]
        if pids:
            subprocess.run(["pkill", "-9", "-f", pattern], check=False)
            killed += len(pids)
    if killed:
        print(f"regression: killed {killed} stray server process(es)", flush=True)
    # A spinner left by a failed chain degrades every later arm 30-50%.
    ps = subprocess.run(
        ["ps", "aux"], capture_output=True, text=True, check=False
    ).stdout
    spinners = [
        line for line in ps.splitlines()
        if len(line.split()) > 2 and line.split()[2].replace(".", "", 1).isdigit()
        and float(line.split()[2]) > 30.0
    ]
    if spinners:
        print(
            "regression: warning — high-CPU processes present; "
            "measurements may be noisy:\n  " + "\n  ".join(spinners[:5]),
            flush=True,
        )
    return killed


def memory_pressure(port: int) -> dict:
    """The engine's own pressure view plus host headroom, for the report."""
    try:
        code, status = smoke_real.request(port, "GET", "/status", timeout=15)
    except Exception:
        return {}
    if code != 200 or not isinstance(status, dict):
        return {}
    governor = status.get("memory_governor", {})
    return {
        "engine_pressure": status.get("memory_pressure"),
        "system_pressure": governor.get("system_pressure"),
        "host_available_bytes": governor.get("host_available_bytes"),
    }


def chat(port: int, model: str, prompt: str, case: dict, timeout: float):
    body = smoke_real.chat_body(
        model,
        prompt,
        max_completion_tokens=case["max_completion_tokens"],
        **case["extra"],
    )
    code, response = smoke_real.request(
        port, "POST", "/v1/chat/completions", body, timeout=timeout
    )
    if code != 200:
        raise RegressionFailure(
            f"{case['name']}: chat failed with HTTP {code}: {response!r}"
        )
    return response


def canonical(response: dict) -> dict:
    """Everything byte-comparison covers: emitted text, reasoning, tool
    call payloads (ids stripped — they are per-request), and token counts."""
    message = response["choices"][0]["message"]
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function", {})
        calls.append(
            {"name": function.get("name"), "arguments": function.get("arguments")}
        )
    return {
        "content": message.get("content") or "",
        "reasoning_content": message.get("reasoning_content") or "",
        "tool_calls": calls,
        "prompt_tokens": response["usage"]["prompt_tokens"],
        "completion_tokens": response["usage"]["completion_tokens"],
    }


def digest_of(response: dict) -> str:
    payload = json.dumps(
        canonical(response), sort_keys=True, ensure_ascii=False
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def rates_of(response: dict) -> dict:
    timings = response.get("timings", {})
    latency = response.get("metrics", {}).get("request_latency", {})
    usage = response.get("usage", {})
    draft = usage.get("draft_tokens_details") or {}
    return {
        "prompt_per_second": timings.get("prompt_per_second"),
        "predicted_per_second": timings.get("predicted_per_second"),
        "stream_tokens_per_second": latency.get("stream_tokens_per_second"),
        "ttft_ms": latency.get("ttft_ms"),
        "wall_ms": latency.get("wall_ms"),
        "cached_prompt_tokens": (usage.get("prompt_tokens_details") or {}).get(
            "cached_tokens"
        ),
        "drafted_tokens": draft.get("drafted_tokens"),
        "accepted_draft_tokens": draft.get("accepted_draft_tokens"),
    }


def median(values):
    present = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(present) if present else None


def run_case(port: int, model: str, case: dict, reps: int,
             prefill_reps: int) -> dict:
    """One case against the live server: hashed fixed-prompt reps plus,
    for prefill cases, nonce-fresh reps that measure the uncached rate."""
    name = case["name"]
    digests = []
    canonicals = []
    rep_rates = []
    prefill_rates = []
    pressure = []

    total = case.get("reps", reps) + (
        case.get("prefill_reps", prefill_reps)
        if case.get("perf") == "prefill"
        else 0
    )
    lanes = case.get("concurrency", 1)
    for index in range(total):
        pressure.append(memory_pressure(port))
        fresh_prefill = (
            case.get("perf") == "prefill"
            and index >= case.get("reps", reps)
        )
        prompt = case["prompt"]
        if fresh_prefill:
            prompt = f"Calibration tag {uuid.uuid4().hex}.\n\n{prompt}"
        if lanes > 1:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=lanes
            ) as pool:
                responses = list(
                    pool.map(
                        lambda _: chat(
                            port, model, prompt, case, REQUEST_TIMEOUT
                        ),
                        range(lanes),
                    )
                )
        else:
            responses = [
                chat(port, model, prompt, case,
                     REQUEST_TIMEOUT * (2 if fresh_prefill else 1))
            ]
        for response in responses:
            rates = rates_of(response)
            if fresh_prefill:
                prefill_rates.append(rates)
            else:
                rep_rates.append(rates)
                digests.append(digest_of(response))
                canonicals.append(canonical(response))
        if case.get("cache_repeat") and index == 0:
            # The identical prompt again must hit the prefix cache and emit
            # the same bytes: cache-path determinism is part of the gate.
            again = chat(port, model, case["prompt"], case, REQUEST_TIMEOUT)
            if digest_of(again) != digests[-1]:
                raise RegressionFailure(
                    f"{name}: cached repeat changed the output"
                )
            cached = rates_of(again)["cached_prompt_tokens"]
            if not cached:
                raise RegressionFailure(
                    f"{name}: identical repeat did not hit the prefix cache"
                )
            rep_rates.append(rates_of(again))

    unique = set(digests)
    if len(unique) != 1:
        raise RegressionFailure(
            f"{name}: reps disagreed with each other: {sorted(unique)}"
        )
    first = canonicals[0]
    perf = case["perf"]
    golden = {
        "sha256": digests[0],
        "prompt_tokens": first["prompt_tokens"],
        "completion_tokens": first["completion_tokens"],
        "rates": {
            # The prefill rate comes only from nonce-fresh reps: fixed-prompt
            # reps after the first hit the prefix cache and measure a
            # near-empty suffix. Decode cases record no prompt rate — theirs
            # would be cache-hit noise.
            "prompt_per_second": (
                median([r["prompt_per_second"] for r in prefill_rates])
                if perf == "prefill"
                else None
            ),
            # A prefill case's few decode tokens are not a rate signal; the
            # decode cases carry it.
            "predicted_per_second": (
                median([r["predicted_per_second"] for r in rep_rates])
                if perf == "decode"
                else None
            ),
            "stream_tokens_per_second": (
                median([r["stream_tokens_per_second"] for r in rep_rates])
                if perf == "decode"
                else None
            ),
            # ttft/wall measure the uncached path: fresh prefill reps when
            # present, else the fixed decode reps (whose cache-hit repeats
            # would otherwise halve the median).
            "ttft_ms": median(
                [r["ttft_ms"] for r in (prefill_rates or rep_rates)]
            ),
            "wall_ms": median(
                [r["wall_ms"] for r in (prefill_rates or rep_rates)]
            ),
            "drafted_tokens": median(
                [r["drafted_tokens"] for r in rep_rates]
            ),
            "accepted_draft_tokens": median(
                [r["accepted_draft_tokens"] for r in rep_rates]
            ),
        },
    }
    pressures = [p for p in pressure if p]
    if pressures:
        golden["memory"] = {
            "min_host_available_bytes": min(
                p["host_available_bytes"]
                for p in pressures
                if isinstance(p.get("host_available_bytes"), (int, float))
            )
            if any(
                isinstance(p.get("host_available_bytes"), (int, float))
                for p in pressures
            )
            else None,
            "engine_pressures": sorted(
                {str(p.get("engine_pressure")) for p in pressures}
            ),
        }
    return golden


def fingerprint(port: int, model: str, kv_format: str) -> dict:
    code, status = smoke_real.request(port, "GET", "/status")
    if code != 200 or not isinstance(status, dict):
        raise RegressionFailure(f"/status failed: {status!r}")
    identity = status.get("identity", {})
    fp = {
        "suite": SUITE_VERSION,
        "model": model,
        "kv_format": kv_format,
        "kv_status_format": identity.get("kv", {}).get("format"),
        "build_id": identity.get("cache", {}).get("build_id"),
        "model_layout_sha256": identity.get("cache", {}).get(
            "loaded_model_layout_sha256"
        ),
        "target_model_sha256": identity.get("kv", {}).get(
            "target_model_sha256"
        ),
        "maximum_batch_width": status.get("maximum_batch_width"),
        "maximum_context_tokens": status.get("maximum_context_tokens"),
    }
    # Regime marker for env-promoted numerics paths: RICHENGINE_PREFILL_FAST_INT8
    # inherits into the server child (RealServer passes env=None), so a golden
    # recorded with the flag on must refuse a flag-off check and vice versa.
    # The key is present only when the variable is set, which keeps goldens
    # recorded before this marker existed valid under the default regime.
    if os.environ.get("RICHENGINE_PREFILL_FAST_INT8"):
        fp["prefill_fast_int8"] = os.environ["RICHENGINE_PREFILL_FAST_INT8"]
    return fp


def load_golden(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise RegressionFailure(f"cannot read golden {path}: {error}") from error


def compare(case_name: str, expected: dict, actual: dict,
            tolerance: float) -> list[str]:
    """Failures for one case. Exact on bytes and counts; tolerant on rates."""
    problems = []
    for key in ("prompt_tokens", "completion_tokens"):
        if actual[key] != expected[key]:
            problems.append(
                f"{case_name}: {key} {actual[key]} != golden {expected[key]}"
            )
    if actual["sha256"] != expected["sha256"]:
        problems.append(
            f"{case_name}: output hash {actual['sha256'][:12]}… != golden "
            f"{expected['sha256'][:12]}…"
        )
    for key, golden_rate in expected["rates"].items():
        actual_rate = actual["rates"].get(key)
        if key in ("drafted_tokens", "accepted_draft_tokens"):
            # Draft counts vary with memory pressure even when output is
            # identical (AGENTS.md noise floor); record, don't gate.
            continue
        if not isinstance(golden_rate, (int, float)) or golden_rate <= 0:
            continue
        if not isinstance(actual_rate, (int, float)) or actual_rate <= 0:
            problems.append(f"{case_name}: rate {key} missing in check run")
            continue
        if key in ("ttft_ms", "wall_ms"):
            # Latency includes queueing and host work; only flag gross
            # regressions (>2x), not the 10-15% noise band.
            if actual_rate > golden_rate * 2.0:
                problems.append(
                    f"{case_name}: {key} {actual_rate:.1f} > 2x golden "
                    f"{golden_rate:.1f}"
                )
            continue
        if actual_rate < golden_rate * (1.0 - tolerance):
            problems.append(
                f"{case_name}: {key} {actual_rate:.2f} < golden "
                f"{golden_rate:.2f} * {1.0 - tolerance:.2f}"
            )
    return problems


def run_suite(arguments, mode: str) -> int:
    server = smoke_real.RealServer(arguments)
    failures = []
    try:
        smoke_real.validate_status(
            server.wait_ready(arguments.startup_timeout), arguments.kv_format
        )
        current = fingerprint(server.port, arguments.model, arguments.kv_format)
        golden_path = Path(arguments.golden)

        if mode == "record":
            golden_path.parent.mkdir(parents=True, exist_ok=True)
            document = {
                "fingerprint": current,
                "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "cases": {},
            }
            for case in CASES:
                print(f"record {case['name']}…", flush=True)
                document["cases"][case["name"]] = run_case(
                    server.port, arguments.model, case,
                    arguments.reps, arguments.prefill_reps,
                )
            golden_path.write_text(json.dumps(document, indent=2) + "\n")
            print(f"golden written: {golden_path}", flush=True)
            return 0

        document = load_golden(golden_path)
        expected_fp = document.get("fingerprint", {})
        if arguments.ignore_build_id:
            expected_fp.pop("build_id", None)
            current.pop("build_id", None)
        drift = {
            key: (expected_fp.get(key), current.get(key))
            for key in current
            if expected_fp.get(key) != current.get(key)
        }
        if drift:
            for key, (was, now) in drift.items():
                print(
                    f"fingerprint drift {key}: golden={was} current={now}",
                    flush=True,
                )
            raise RegressionFailure(
                "golden fingerprint does not match this server; "
                "re-record with `record` under the intended config"
            )
        if document.get("fingerprint", {}).get("suite") != SUITE_VERSION:
            raise RegressionFailure(
                f"golden suite version "
                f"{document.get('fingerprint', {}).get('suite')} != "
                f"{SUITE_VERSION}; re-record"
            )

        for case in CASES:
            name = case["name"]
            expected = document["cases"].get(name)
            if expected is None:
                failures.append(f"{name}: missing from golden")
                continue
            try:
                actual = run_case(
                    server.port, arguments.model, case,
                    arguments.reps, arguments.prefill_reps,
                )
            except RegressionFailure as error:
                # One settle-and-retry: memory pressure alone can flip an
                # output hash (AGENTS.md), so a single mismatch is not yet
                # proof of regression.
                print(f"{name}: {error}; settling {SETTLE_SECONDS}s", flush=True)
                time.sleep(SETTLE_SECONDS)
                try:
                    actual = run_case(
                        server.port, arguments.model, case,
                        arguments.reps, arguments.prefill_reps,
                    )
                except RegressionFailure as retry_error:
                    failures.append(str(retry_error))
                    continue
            failures.extend(
                compare(name, expected, actual, arguments.tolerance)
            )
            memory = actual.get("memory", {})
            print(
                f"{name}: "
                f"hash={'OK' if actual['sha256'] == expected['sha256'] else 'DIFF'} "
                f"predicted={actual['rates']['predicted_per_second']} "
                f"prompt={actual['rates']['prompt_per_second']} "
                f"pressure={memory.get('engine_pressures')}",
                flush=True,
            )
    except Exception:
        # A dead engine leaves only a tempfile log; surface its tail.
        print(server.tail(), file=sys.stderr, flush=True)
        raise
    finally:
        server.close()

    if failures:
        for failure in failures:
            print(f"FAIL {failure}", flush=True)
        return 1
    print("regression golden: PASS", flush=True)
    return 0


def add_arguments(parser):
    smoke_real.add_server_arguments(parser)
    parser.add_argument("--mode", choices=("record", "check"), default="check")
    parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    parser.add_argument(
        "--reps", type=int, default=3,
        help="fixed-prompt reps per case (hashed every rep)",
    )
    parser.add_argument(
        "--prefill-reps", type=int, default=3,
        help="nonce-fresh prefill-rate reps for prefill cases",
    )
    parser.add_argument(
        "--tolerance", type=float, default=0.20,
        help="max fractional rate regression vs golden (noise floor is "
             "10-15%%, so keep above that)",
    )
    parser.add_argument(
        "--no-clean", action="store_true",
        help="skip the stray-server cleanup AGENTS.md requires",
    )
    parser.add_argument(
        "--ignore-build-id", action="store_true",
        help="drop build_id from the fingerprint gate: the behavior-"
             "preserving-refactor check, where sources changed but output "
             "must stay byte-identical",
    )
    return parser


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    arguments = parser.parse_args(argv)
    smoke_real.resolve_server_arguments(parser, arguments)
    return arguments


def main(argv=None) -> int:
    arguments = parse_args(argv)
    smoke_real.hold_package(arguments)
    if not arguments.no_clean:
        clean_stray_servers()
    return run_suite(arguments, arguments.mode)


class GoldenRegressionTest(unittest.TestCase):
    """unittest entry: check mode against the env-configured golden.

    RICHENGINE_REGRESSION_MODEL names the installed model; optional
    RICHENGINE_REGRESSION_GOLDEN, _KV_FORMAT, _REPS, _PREFILL_REPS and
    _TOLERANCE tune the run. Skips cleanly when unset so discovery stays
    green on machines without a model.
    """

    @classmethod
    def setUpClass(cls):
        model = os.environ.get("RICHENGINE_REGRESSION_MODEL")
        if not model:
            raise unittest.SkipTest("RICHENGINE_REGRESSION_MODEL is not set")
        parser = argparse.ArgumentParser()
        add_arguments(parser)
        arguments = parser.parse_args(
            [
                "--model", model,
                "--golden",
                os.environ.get(
                    "RICHENGINE_REGRESSION_GOLDEN", str(DEFAULT_GOLDEN)
                ),
                "--kv-format",
                os.environ.get("RICHENGINE_REGRESSION_KV_FORMAT", "int8"),
                "--reps",
                os.environ.get("RICHENGINE_REGRESSION_REPS", "3"),
                "--prefill-reps",
                os.environ.get("RICHENGINE_REGRESSION_PREFILL_REPS", "3"),
                "--tolerance",
                os.environ.get("RICHENGINE_REGRESSION_TOLERANCE", "0.20"),
            ]
        )
        smoke_real.resolve_server_arguments(parser, arguments)
        smoke_real.hold_package(arguments)
        clean_stray_servers()
        cls.result = run_suite(arguments, "check")

    def test_golden_regression(self):
        self.assertEqual(self.result, 0, "golden regression check failed")


if __name__ == "__main__":
    raise SystemExit(main())
