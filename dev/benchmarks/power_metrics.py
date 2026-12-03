#!/usr/bin/env python3
"""Measure CPU, GPU and ANE power around one benchmark command.

powermetrics needs root. This wrapper uses `sudo -n`, so it never prompts:
cache sudo credentials first with `sudo -v`, or run the wrapper from a root
shell. Output is machine-readable JSON.

Example:
  sudo -v
  .venv/bin/python dev/benchmarks/power_metrics.py \
    --output /tmp/power.json -- \
    .venv/bin/python dev/tests/test_ane_dspark_runtime.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import plistlib
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

SAMPLERS = "cpu_power,gpu_power,ane_power,thermal"


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def power_watts(processor: dict, name: str, elapsed_ns: int | float | None):
    power = processor.get(f"{name}_power")
    if finite(power):
        return power / 1000.0
    energy = processor.get(f"{name}_energy")
    if finite(energy) and finite(elapsed_ns) and elapsed_ns > 0:
        return energy * 1_000_000.0 / elapsed_ns
    return None


def energy_millijoules(processor: dict, name: str, watts, elapsed_ns: int | float | None):
    energy = processor.get(f"{name}_energy")
    if finite(energy):
        return float(energy)
    if finite(watts) and finite(elapsed_ns):
        return watts * elapsed_ns / 1_000_000.0
    return None


def flatten_sample(sample: dict) -> dict:
    processor = sample.get("processor") or {}
    elapsed_ns = sample.get("elapsed_ns")
    row = {
        "timestamp": time.time(),
        "elapsed_ns": elapsed_ns,
        "thermal_pressure": sample.get("thermal_pressure"),
    }
    watts = {}
    for name in ("cpu", "gpu", "ane"):
        watts[name] = power_watts(processor, name, elapsed_ns)
        row[f"{name}_power_w"] = watts[name]
        row[f"{name}_energy_mj"] = energy_millijoules(processor, name, watts[name], elapsed_ns)
    combined = power_watts(processor, "combined", elapsed_ns)
    if combined is None and all(finite(watts[name]) for name in watts):
        combined = sum(watts[name] for name in watts)
    row["combined_power_w"] = combined
    row["combined_energy_mj"] = energy_millijoules(processor, "combined", combined, elapsed_ns)
    if row["combined_energy_mj"] is None and all(finite(row[f"{name}_energy_mj"]) for name in watts):
        row["combined_energy_mj"] = sum(row[f"{name}_energy_mj"] for name in watts)
    return row


def parse_plist_objects(data: bytes) -> list[dict]:
    rows = []
    for chunk in data.split(b"\0"):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            rows.append(plistlib.loads(chunk))
        except (plistlib.InvalidFileException, ValueError):
            continue
    return rows


class PowerMetricsCollector:
    def __init__(self, interval_ms: int):
        self.interval_ms = interval_ms
        self.rows: list[dict] = []
        self.stderr = ""
        self._stop = threading.Event()
        self._process: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None

    def start(self) -> None:
        if sys.platform != "darwin":
            raise RuntimeError("powermetrics is only available on macOS")
        probe = subprocess.run(["sudo", "-n", "true"], capture_output=True, text=True)
        if probe.returncode != 0:
            raise RuntimeError("sudo credentials unavailable; run sudo -v first")
        command = [
            "sudo",
            "-n",
            "/usr/bin/powermetrics",
            "--samplers",
            SAMPLERS,
            "--format",
            "plist",
            "--buffer-size",
            "0",
            "--sample-rate",
            str(self.interval_ms),
            "--sample-count",
            "-1",
        ]
        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        time.sleep(min(0.5, self.interval_ms / 1000.0))
        if self._process.poll() is not None:
            stderr = self._process.stderr.read().decode(errors="replace") if self._process.stderr else ""
            raise RuntimeError(f"powermetrics exited during startup: {stderr.strip()}")

    def _read(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        buffer = b""
        while True:
            chunk = self._process.stdout.read1(65536)
            if not chunk:
                break
            buffer += chunk
            parts = buffer.split(b"\0")
            buffer = parts.pop()
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                try:
                    self.rows.append(flatten_sample(plistlib.loads(part)))
                except (plistlib.InvalidFileException, ValueError):
                    pass

    def stop(self) -> None:
        if self._process is None:
            return
        if self._process.poll() is None:
            try:
                os.killpg(self._process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self._process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self._process.wait(timeout=3)
        if self._process.stderr is not None:
            self.stderr = self._process.stderr.read().decode(errors="replace")
        if self._reader is not None:
            self._reader.join(timeout=2)


def mean(rows: list[dict], key: str):
    values = [row[key] for row in rows if finite(row.get(key))]
    return statistics.fmean(values) if values else None


def summarize(rows: list[dict]) -> dict:
    energy = {}
    power = {}
    for name in ("cpu", "gpu", "ane", "combined"):
        energy_values = [row[f"{name}_energy_mj"] for row in rows if finite(row.get(f"{name}_energy_mj"))]
        energy[name] = sum(energy_values) / 1000.0 if energy_values else None
        power[name] = mean(rows, f"{name}_power_w")
    pressure = {}
    for row in rows:
        value = row.get("thermal_pressure")
        if value:
            pressure[value] = pressure.get(value, 0) + 1
    duration_ns = sum(row["elapsed_ns"] for row in rows if finite(row.get("elapsed_ns")))
    return {
        "sample_count": len(rows),
        "sampled_duration_s": duration_ns / 1e9 if duration_ns else None,
        "mean_power_w": power,
        "energy_j": energy,
        "thermal_pressure_samples": pressure,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval-ms", type=int, default=200)
    parser.add_argument("--output", type=Path, help="write summary JSON here")
    parser.add_argument("--keep-samples", action="store_true", help="include parsed samples in JSON")
    parser.add_argument("--duration", type=float, help="measure for N seconds when no command is given")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    command = list(args.command)
    if command and command[0] == "--":
        command.pop(0)
    if not command and args.duration is None:
        raise SystemExit("power-metrics: pass --duration N or a command after --")
    if args.interval_ms < 10:
        raise SystemExit("power-metrics: --interval-ms must be at least 10")

    collector = PowerMetricsCollector(args.interval_ms)
    try:
        collector.start()
    except RuntimeError as error:
        print(f"power-metrics: {error}", file=sys.stderr)
        return 2

    started = time.time()
    command_rc = 0
    command_stderr = ""
    try:
        if command:
            completed = subprocess.run(command, capture_output=True, text=True)
            command_rc = completed.returncode
            command_stderr = completed.stderr[-4000:]
        else:
            time.sleep(args.duration)
    finally:
        ended = time.time()
        time.sleep(args.interval_ms / 1000.0)
        collector.stop()

    # Samples are timestamped when complete. Include one interval after the
    # workload so the sample straddling its end is not dropped.
    tolerance = args.interval_ms / 1000.0 * 1.5
    rows = [row for row in collector.rows if started - tolerance <= row["timestamp"] <= ended + tolerance]
    if not rows:
        rows = collector.rows
    result = {
        "started": started,
        "ended": ended,
        "wall_duration_s": ended - started,
        "command": command,
        "command_returncode": command_rc if command else None,
        "command_stderr_tail": command_stderr if command else "",
        "powermetrics_stderr_tail": collector.stderr[-2000:],
        "summary": summarize(rows),
    }
    if args.keep_samples:
        result["samples"] = rows
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(encoded)
    return command_rc


if __name__ == "__main__":
    raise SystemExit(main())
