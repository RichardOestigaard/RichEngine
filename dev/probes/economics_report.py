#!/usr/bin/env python3
"""Join probe accuracy with measured async-staging economics and emit a gate report."""
from __future__ import annotations

import argparse
import json
import re
import statistics
import struct
from pathlib import Path
from typing import Dict, List

M_VALUES = ("9", "11", "13", "18", "27")
STREAM_ROOT = Path.home() / "Library/Application Support/RichEngine/models/.resolved/82b3d99f81de143838c9c327be05c914a799b29e3e18976c3d15b78acaad44c5/.packed/gguf-nvfp4-v1/expert-stream"


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def median(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else 0.0


def parse_stream_headers(root: Path = STREAM_ROOT) -> Dict[int, dict]:
    """Return ordinal-keyed expert byte sizes for Bolt's packed expert streams."""
    rows = []
    if not root.exists():
        return {}
    for path in sorted(root.glob("layer-*.bin"), key=lambda p: int(p.stem.split("-")[1])):
        with open(path, "rb") as f:
            data = f.read(536)
        if len(data) < 536:
            continue
        base = struct.unpack_from("<8s9I4xQQ", data, 0)
        off = struct.calcsize("<8s9I4xQQ")
        regions = [struct.unpack_from("<QQQ", data, off + i * 24) for i in range(9)]
        rows.append((base[2], {"physical_layer": base[2], "experts": base[3],
                               "width": base[4], "expert_bytes": sum(r[1] for r in regions)}))
    # Capture ordinals are assigned in increasing physical-layer order.
    return {ordinal: row for ordinal, (_, row) in enumerate(sorted(rows))}


def parse_read_batches(text: str) -> List[dict]:
    pattern = re.compile(
        r"expert-read-batch use=(\S+) experts=(\d+) jobs=(\d+) kib=([0-9.]+) wall-us=([0-9.]+) "
        r"bw-gbps=([0-9.]+) service-us=([0-9.]+) avgq=([0-9.]+) maxq=(\d+) q24=([0-9.]+) q32=([0-9.]+) "
        r"read-us-p50=([0-9.]+) read-us-p90=([0-9.]+) read-us-max=([0-9.]+) small-tail-us=([0-9.]+)")
    out = []
    for line in text.splitlines():
        match = pattern.search(line)
        if not match:
            continue
        v = match.groups()
        out.append({"use": v[0], "experts": int(v[1]), "jobs": int(v[2]),
                    "bytes": float(v[3]) * 1024.0, "wall_us": float(v[4]),
                    "bw_gbps": float(v[5]), "service_us": float(v[6]),
                    "avgq": float(v[7]), "maxq": int(v[8]),
                    "read_us_p50": float(v[11]), "read_us_p90": float(v[12])})
    return out


def parse_decode_cycles(text: str) -> List[dict]:
    out = []
    for line in text.splitlines():
        if not line.startswith("decode-cycle "):
            continue
        row = {}
        for key, value in re.findall(r"([a-z-]+)=([0-9.]+)ms", line):
            row[key] = float(value)
        for key, value in re.findall(r"(retained|accepted|verify-rows|live-max|stride|tree)=(\d+)", line):
            row[key] = int(value)
        if "cycle" in row:
            out.append(row)
    return out


def load_baseline(log_path: str | None, json_path: str | None) -> dict:
    text = Path(log_path).read_text(errors="replace") if log_path and Path(log_path).exists() else ""
    batches = [x for x in parse_read_batches(text) if x["use"] == "decode"]
    cycles = parse_decode_cycles(text)
    responses = []
    if json_path and Path(json_path).exists():
        with open(json_path) as f:
            responses = json.load(f).get("responses", [])
    completion_tokens = sum(int(x.get("completion_tokens") or 0) for x in responses)
    decode_wall = sum(float(x.get("decode_ms") or 0.0) for x in responses) / 1000.0
    accepted = sum(int(x.get("accepted_draft_tokens") or 0) for x in responses)
    drafted = sum(int(x.get("drafted_tokens") or 0) for x in responses)
    if not decode_wall and cycles:
        decode_wall = sum(x["cycle"] for x in cycles) / 1000.0
        completion_tokens = sum(x.get("retained", 0) for x in cycles)
    read_bytes = sum(x["bytes"] for x in batches)
    read_wall = sum(x["wall_us"] for x in batches) / 1e6
    service = sum(x["service_us"] for x in batches) / 1e6
    retained_cycles = sum(x.get("retained", 0) for x in cycles)
    cycle_count = len(cycles)
    utilization_wall = read_wall / decode_wall if decode_wall else 0.0
    # service/32 is a lower, capacity-style utilization estimate. wall-sum is
    # the relevant serial reader-engine occupancy because AsyncStageJob batches
    # are processed one after another even though each batch uses parallel readers.
    utilization_service32 = service / (decode_wall * 32.0) if decode_wall else 0.0
    return {
        "responses": len(responses),
        "completion_tokens": completion_tokens,
        "decode_wall_seconds": decode_wall,
        "accepted_draft_tokens": accepted,
        "drafted_tokens": drafted,
        "acceptance_rate": accepted / drafted if drafted else 0.0,
        "decode_cycles": cycle_count,
        "retained_tokens_in_cycles": retained_cycles,
        "retained_per_cycle": retained_cycles / cycle_count if cycle_count else 0.0,
        "cycle_ms_median": median(x["cycle"] for x in cycles),
        "encode_ms_median": median(x.get("encode", 0.0) for x in cycles),
        "final_gpu_ms_median": median(x.get("final-gpu", 0.0) for x in cycles),
        "read_batches": len(batches),
        "read_bytes": read_bytes,
        "read_wall_seconds": read_wall,
        "read_service_seconds": service,
        "read_bytes_per_token": read_bytes / completion_tokens if completion_tokens else 0.0,
        "read_bytes_per_cycle": read_bytes / cycle_count if cycle_count else 0.0,
        "read_bw_gbps_median": median(x["bw_gbps"] for x in batches),
        "read_bw_gbps_mean": mean(x["bw_gbps"] for x in batches),
        "ssd_utilization_wall": utilization_wall,
        "ssd_utilization_service32": utilization_service32,
    }


def required_precision(recall: float, utilization: float) -> float:
    if utilization >= 1.0:
        return 1.0
    return (recall * utilization) / ((1.0 - utilization) + recall * utilization)


def byte_weighted_aggregates(results: dict, horizon: int, headers: Dict[int, dict]) -> dict:
    ordinals = results.get("ordinals", {})
    models = sorted({name for row in ordinals.values() for name in row.get("models", {})})
    out = {}
    for model in models:
        per_m = {}
        for m in M_VALUES:
            totals = {"weight": 0.0, "recall": 0.0, "precision": 0.0, "mass": 0.0,
                      "miss_recall": 0.0, "union_recall": 0.0, "union_precision": 0.0,
                      "waste_ratio": 0.0}
            predicted_bytes_per_cycle = 0.0
            true_union_bytes_per_cycle = 0.0
            layers = 0
            for source_text, ordinal_result in ordinals.items():
                model_result = ordinal_result.get("models", {}).get(model, {})
                test = model_result.get("test")
                if not test or "per_M" not in test:
                    continue
                target_ordinal = int(source_text) + horizon
                expert_bytes = headers.get(target_ordinal, {}).get("expert_bytes", 1.0)
                rows = max(int(test.get("rows", 0)), 1)
                weight = rows * expert_bytes
                pm = test["per_M"].get(m, {})
                um = test["union"].get(m, {})
                totals["weight"] += weight
                totals["recall"] += weight * pm.get("recall_at_m", 0.0)
                totals["precision"] += weight * pm.get("precision_at_m", 0.0)
                totals["mass"] += weight * pm.get("routed_mass_coverage", 0.0)
                totals["miss_recall"] += weight * pm.get("demand_miss_recall", 0.0)
                totals["union_recall"] += weight * um.get("union_recall", 0.0)
                totals["union_precision"] += weight * um.get("union_precision", 0.0)
                totals["waste_ratio"] += weight * um.get("waste_ratio", 0.0)
                predicted_bytes_per_cycle += um.get("predicted_union_size", 0.0) * expert_bytes
                true_union_bytes_per_cycle += um.get("true_union_size", 0.0) * expert_bytes
                layers += 1
            if totals["weight"]:
                row = {k: v / totals["weight"] for k, v in totals.items() if k != "weight"}
                row["layers"] = layers
                row["predicted_bytes_per_cycle"] = predicted_bytes_per_cycle
                row["true_union_bytes_per_cycle"] = true_union_bytes_per_cycle
                per_m[m] = row
        if per_m:
            out[model] = {"per_M": per_m}
    return out


def build_report(baseline: dict, probe_results: dict, horizon: int) -> dict:
    headers = parse_stream_headers()
    aggregates = byte_weighted_aggregates(probe_results, horizon, headers)
    u = baseline.get("ssd_utilization_wall", 0.0)
    recall_points = (0.25, 0.50, 0.75, 1.0)
    thresholds = {str(r): required_precision(r, u) for r in recall_points}
    read_bytes_cycle = baseline.get("read_bytes_per_cycle", 0.0)
    retained_cycle = baseline.get("retained_per_cycle", 0.0)
    probe_costs = {}
    for model in ("linear", "residual", "mlp"):
        costs = []
        for ordinal_result in probe_results.get("ordinals", {}).values():
            inference = ordinal_result.get("models", {}).get(model, {}).get("training", {}).get("inference", {})
            value = inference.get("milliseconds_per_batch")
            if value:
                costs.append(float(value))
        if costs:
            per_layer = mean(costs)
            probe_costs[model] = {
                "milliseconds_per_layer_batch8": per_layer,
                "milliseconds_per_cycle_40_layers": per_layer * 40.0,
            }
    comparisons = {}
    for model, agg in aggregates.items():
        rows = {}
        for m, pm in agg["per_M"].items():
            true_bytes = pm["true_union_bytes_per_cycle"]
            missing_fraction = min(1.0, read_bytes_cycle / true_bytes) if true_bytes else 0.0
            useful_cycle = pm["union_recall"] * true_bytes * missing_fraction
            speculative_cycle = pm["predicted_bytes_per_cycle"]
            recall_for_gate = pm["miss_recall"]
            required = required_precision(recall_for_gate, u)
            rows[m] = {
                **pm,
                "missing_fraction_estimate": missing_fraction,
                "useful_bytes_per_cycle": useful_cycle,
                "speculative_bytes_per_cycle": speculative_cycle,
                "useful_bytes_per_token": useful_cycle / retained_cycle if retained_cycle else 0.0,
                "speculative_bytes_per_token": speculative_cycle / retained_cycle if retained_cycle else 0.0,
                "gate_recall_used": recall_for_gate,
                "required_precision_at_gate_recall": required,
                "precision_margin": pm["precision"] - required,
                "passes_precision_gate": pm["precision"] >= required,
            }
            cost = probe_costs.get(model, {}).get("milliseconds_per_cycle_40_layers", 0.0)
            wall_per_byte = (baseline.get("read_wall_seconds", 0.0) /
                             max(baseline.get("read_bytes", 0.0), 1.0))
            upper_savings_ms = useful_cycle * wall_per_byte * 1000.0
            rows[m]["probe_cost_ms_per_cycle"] = cost
            rows[m]["upper_bound_read_wall_savings_ms_per_cycle"] = upper_savings_ms
            rows[m]["net_upper_bound_ms_per_cycle"] = upper_savings_ms - cost
        comparisons[model] = {"per_M": rows}

    learned = [m for m in ("linear", "residual", "mlp") if m in comparisons]
    passing = []
    dominance = []
    for model in learned:
        for m, row in comparisons[model]["per_M"].items():
            if (row["passes_precision_gate"] and row["union_recall"] >= 0.25 and
                    row.get("net_upper_bound_ms_per_cycle", 0.0) > 0.0):
                passing.append({"model": model, "M": int(m), "union_recall": row["union_recall"],
                                "precision": row["precision"], "required": row["required_precision_at_gate_recall"]})
        for baseline_name in ("skip", "frequency", "replay"):
            if baseline_name in comparisons:
                # Router-lookahead dominance is a named kill criterion. Compare M=13,
                # the first overfetch point, and M=9 as the no-overfetch point.
                for m in ("9", "13"):
                    if comparisons[model]["per_M"].get(m, {}).get("union_recall", 0.0) <= \
                       comparisons[baseline_name]["per_M"].get(m, {}).get("union_recall", 0.0) + 0.01:
                        dominance.append({"model": model, "baseline": baseline_name, "M": int(m)})
    baseline_valid = bool(baseline.get("read_batches") and baseline.get("decode_cycles"))
    verdict = "GO" if passing and not dominance and baseline_valid else "NO-GO"
    reasons = []
    if not baseline.get("read_batches") or not baseline.get("decode_cycles"):
        reasons.append("baseline invalid: decode-cycle or read-batch telemetry is missing")
    if u >= 0.95:
        reasons.append("saturation kill: measured read-engine utilization is at least 95%")
    if not passing:
        reasons.append("accuracy/precision/latency gate: no trained probe configuration clears the byte-economic threshold with positive net upper-bound time")
    if dominance:
        reasons.append("baseline dominance kill: a trained probe fails to beat skip/frequency/replay by at least one point")
    if verdict == "GO":
        reasons.append("at least one trained configuration clears the conservative offline precision gate")
    return {
        "verdict": verdict,
        "verdict_reasons": reasons,
        "passing_configurations": passing,
        "baseline_dominance_events": dominance,
        "baseline": baseline,
        "break_even": {
            "utilization_used": u,
            "formula": "required_precision = recall*U / ((1-U)+recall*U)",
            "required_precision_by_recall": thresholds,
            "service32_utilization_secondary": baseline.get("ssd_utilization_service32", 0.0),
        },
        "byte_weighted_model_metrics": comparisons,
        "probe_costs": probe_costs,
        "expert_stream_layers": len(headers),
    }


def markdown(report: dict) -> str:
    b = report["baseline"]
    lines = [
        "# Predictive-expert probe measurement gate",
        "",
        f"Verdict: **{report['verdict']}**",
        "",
        "## Current async-staging baseline",
        "",
        f"- decode wall: {b.get('decode_wall_seconds', 0):.2f} s",
        f"- completion tokens: {b.get('completion_tokens', 0)}",
        f"- decode cycles: {b.get('decode_cycles', 0)}",
        f"- median cycle: {b.get('cycle_ms_median', 0):.2f} ms",
        f"- retained tokens/cycle: {b.get('retained_per_cycle', 0):.2f}",
        f"- decode read batches: {b.get('read_batches', 0)}",
        f"- read volume: {b.get('read_bytes', 0) / (1 << 20):.1f} MiB",
        f"- read volume/token: {b.get('read_bytes_per_token', 0) / (1 << 20):.3f} MiB",
        f"- reader-wall utilization U: {b.get('ssd_utilization_wall', 0):.3f}",
        f"- service/32 secondary utilization: {b.get('ssd_utilization_service32', 0):.3f}",
        f"- median batch bandwidth: {b.get('read_bw_gbps_median', 0):.1f} GB/s",
        "",
        "## Break-even precision",
        "",
        "Using `required = recall*U / ((1-U)+recall*U)`:",
        "",
        "| demand-miss recall | required precision |",
        "|---:|---:|",
    ]
    for recall, req in report["break_even"]["required_precision_by_recall"].items():
        lines.append(f"| {float(recall):.0%} | {req:.1%} |")
    lines.extend(["", "## Byte-weighted test metrics", "",
                  "| model | M | union recall | union precision | miss recall | required precision | speculative MiB/token | useful MiB/token | gate |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---|"])
    for model in ("frequency", "replay", "skip", "linear", "residual", "mlp"):
        rows = report["byte_weighted_model_metrics"].get(model, {}).get("per_M", {})
        for m, row in rows.items():
            lines.append(
                f"| {model} | {m} | {row['union_recall']:.3f} | {row['union_precision']:.3f} | "
                f"{row['miss_recall']:.3f} | {row['required_precision_at_gate_recall']:.3f} | "
                f"{row['speculative_bytes_per_token'] / (1 << 20):.3f} | "
                f"{row['useful_bytes_per_token'] / (1 << 20):.3f} | "
                f"{'pass' if row['passes_precision_gate'] else 'fail'} |")
    if report.get("probe_costs"):
        lines.extend(["", "## Probe inference cost", "",
                      "| model | ms/layer, 8 rows | conservative serial ms/cycle |",
                      "|---|---:|---:|"])
        for model, cost in report["probe_costs"].items():
            lines.append(f"| {model} | {cost['milliseconds_per_layer_batch8']:.3f} | {cost['milliseconds_per_cycle_40_layers']:.2f} |")
    lines.extend(["", "## Verdict reasons", ""])
    lines.extend(f"- {x}" for x in report["verdict_reasons"])
    lines.extend(["", "## Caveats", "",
        "- This is an offline gate, not an end-to-end prefetch oracle.",
        "- Union sizes are counted in experts and joined with per-layer packed expert bytes.",
        "- Demand-miss value uses capture-time arena miss bits; integration-time ARC state can differ.",
        "- Reader-wall utilization assumes async stage jobs occupy the reader engine serially; service/32 is reported as a secondary capacity estimate.",
        "- Probe inference latency is not included yet. A positive offline gate still requires shadow-inference cost measurement.",
    ])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-log")
    parser.add_argument("--server-json")
    parser.add_argument("--probe-results", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizon", type=int, default=1)
    args = parser.parse_args()
    with open(args.probe_results) as f:
        probe_results = json.load(f)
    baseline = load_baseline(args.server_log, args.server_json)
    report = build_report(baseline, probe_results, args.horizon)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "economics-report.json").write_text(json.dumps(report, indent=2))
    (out / "PREDICTIVE_PROBE_REPORT.md").write_text(markdown(report))
    print(json.dumps({"verdict": report["verdict"], "utilization": baseline.get("ssd_utilization_wall", 0.0),
                      "passing": report["passing_configurations"]}, indent=2))
    print(f"wrote {out / 'PREDICTIVE_PROBE_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
