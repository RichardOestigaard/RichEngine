"""Convert Bolt route JSONL to a deterministic boltroutes benchmark fixture.

Usage: python dev/benchmarks/bolt_route_fixture.py CAPTURE.jsonl > fixture.txt
Each record: label layer lanes, live counts, then packed row-major expert IDs.
"""

import argparse
import json
from pathlib import Path


def emit(label, layer, captures):
    live = [n for c in captures for n in c["live"]]
    ids = [expert for c in captures for row in c["rows_routes"] for expert in row]
    print(label, layer, len(live), *live, *ids)


def valid(c, expert_count):
    lanes = c["lanes"]
    return (
        1 <= lanes <= 4
        and c["stride"] == 8
        and c["rows"] == len(c["rows_routes"]) == lanes * 8
        and len(c["live"]) == lanes
        and all(1 <= n <= 8 for n in c["live"])
        and c["routes_per_row"] == 9
        and all(
            len(row) == 9
            and len(set(row)) == 9
            and all(0 <= expert < expert_count for expert in row)
            for row in c["rows_routes"]
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()
    with args.capture.open() as f:
        records = [json.loads(line) for line in f if line.strip()]
    layers = {1: 240, 48: 496}
    ran = False
    for layer, experts in layers.items():
        cases = [c for c in records if c.get("type") == "route" and c.get("layer") == layer]
        for c in cases:
            if not valid(c, experts):
                raise ValueError(f"invalid capture for layer {layer}, seq {c.get('seq')}")
        b1 = {}
        wide = {}
        for c in cases:
            if c["lanes"] == 1:
                b1.setdefault(c["live"][0], c)
            else:
                wide.setdefault(c["lanes"], c)
        for n in sorted({5, 8} & b1.keys()) or sorted(b1)[:1]:
            c = b1[n]
            emit(f"seq{c['seq']}", layer, [c])
            ran = True
        for lanes, c in sorted(wide.items()):
            emit(f"seq{c['seq']}", layer, [c])
            ran = True
        if 4 not in wide and 3 in wide and wide[3]["live"][0] in b1:
            a, b = wide[3], b1[wide[3]["live"][0]]
            emit(f"composite{a['seq']}+{b['seq']}", layer, [a, b])
        if 4 not in wide:
            full = [c for c in cases if c["live"] == [8]][:4]
            if len(full) == 4:
                label = "+".join(str(c["seq"]) for c in full)
                emit(f"composite{label}", layer, full)
    if not ran:
        parser.error("no replayable layer 1 or 48 records")


if __name__ == "__main__":
    main()
