#!/usr/bin/env python3
"""Measure memory, cache victim, and recompute counters across long contexts.

Boots one real server, submits short completions over synthetic conversations
of increasing prompt length, and writes JSON samples. This is a measurement
harness, not a quality test.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dev/tests"))
sys.path.insert(0, str(ROOT))
import smoke_real  # noqa: E402
from install import assembly, paths  # noqa: E402


def find(node, name):
    if isinstance(node, dict):
        if name in node:
            return node[name]
        for value in node.values():
            found = find(value, name)
            if found is not None:
                return found
    elif isinstance(node, list):
        for value in node:
            found = find(value, name)
            if found is not None:
                return found
    return None


def status(port):
    code, document = smoke_real.request(port, "GET", "/status", timeout=30)
    if code != 200:
        raise smoke_real.SmokeFailure(f"/status returned HTTP {code}")
    return document


def sample(document, label, elapsed, usage):
    model = find(document, "model") or {}
    memory = document.get("memory_actual") or {}
    kv = document.get("kv") or {}
    cache = document.get("cache") or {}
    disk = document.get("disk") or {}
    return {
        "label": label,
        "elapsed_seconds": round(elapsed, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "current_bytes": memory.get("current_bytes"),
        "peak_bytes": memory.get("peak_bytes"),
        "kv_allocated_bytes": kv.get("allocated_bytes"),
        "kv_reclaimable_bytes": kv.get("reclaimable_bytes"),
        "kv_pages_active": kv.get("pages_active"),
        "kv_pages_cache": kv.get("pages_cache"),
        "sliding_window_tokens": model.get("sliding_window_tokens"),
        "sliding_attention_layers": model.get("sliding_attention_layers"),
        "full_attention_layers": model.get("full_attention_layers"),
        "sliding_attention_kv_page_bytes": model.get("sliding_attention_kv_page_bytes"),
        "full_attention_kv_page_bytes": model.get("full_attention_kv_page_bytes"),
        "cache_lost_state_tokens": cache.get("lost_state_tokens"),
        "cache_victims": cache.get("victims"),
        "disk_written_bytes": disk.get("written_bytes"),
        "disk_read_bytes": disk.get("read_bytes"),
    }


def filler(target_tokens):
    words = (
        "warehouse inventory routing latency thermal sensor batch kernel "
        "checkpoint ledger packet orchard vector manifold assembly spindle "
    ).split()
    pieces = []
    count = max(1, target_tokens // 2)
    for index in range(count):
        pieces.append(words[index % len(words)] + str(index % 97))
    return " ".join(pieces)


def call(port, model, messages, max_tokens):
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=1800) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:500]
        raise smoke_real.SmokeFailure(f"HTTP {error.code}: {detail}") from error


class ServerArgs:
    def __init__(self, args):
        self.package = Path(args.package) if args.package else paths.MODELS / args.model
        self.binary = Path(args.binary)
        self.model = args.model
        self.max_context = args.max_context
        self.max_memory = args.max_memory
        self.max_cache_disk = args.max_cache_disk
        self.max_image_pixels = None
        self.kv_format = args.kv_format


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", nargs="?", default=str(ROOT / "build/richengine"))
    parser.add_argument("--model", default="OBLITERATUS/Ornith-1.5-9B-OBLITERATED:Q4_K_M")
    parser.add_argument("--package")
    parser.add_argument("--lengths", default="8192,32768,65536")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--max-context", type=int, default=160000)
    parser.add_argument("--max-memory", default="30G")
    parser.add_argument("--max-cache-disk", default=None)
    parser.add_argument("--kv-format", default=os.environ.get("KV_FORMAT", "int8"))
    parser.add_argument("--out")
    args = parser.parse_args()

    server_args = ServerArgs(args)
    server_args.package, server_args.held_record = assembly.hold(server_args.package, paths.MODELS)
    server = smoke_real.RealServer(server_args)
    samples = []
    try:
        server.wait_ready(600)
        base = sample(status(server.port), "startup", 0.0, {})
        samples.append(base)
        for length in [int(x) for x in args.lengths.split(",") if x]:
            messages = [{"role": "user", "content": filler(length) + "\nReply briefly."}]
            start = time.monotonic()
            response = call(server.port, args.model, messages, args.max_tokens)
            elapsed = time.monotonic() - start
            usage = response.get("usage") or {}
            samples.append(sample(status(server.port), f"context_{length}", elapsed, usage))
            print(f"{length}: {elapsed:.1f}s, memory={samples[-1]['current_bytes']}", flush=True)
    except Exception as error:
        raise smoke_real.SmokeFailure(f"{error}\nserver tail:\n{server.tail()}") from error
    finally:
        server.close()

    output = {"model": args.model, "kv_format": args.kv_format, "samples": samples}
    text = json.dumps(output, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
