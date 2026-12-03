#!/usr/bin/env python3
"""A/B-count SSE writes and flushes for representative queued token bursts.

The default writer sends every write to /dev/null, matching the unbuffered
write syscall shape of BaseHTTPRequestHandler's wfile without a client.
"""

import argparse
import json
import os
import queue
import statistics
import sys
import time
import types
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from server import backend as backend_api
from server import protocol as native_wire
from server import server as api


SCENARIOS = {
    "isolated": (1,),
    "burst4": (4,),
    "burst16": (16,),
    "mixed": (1, 2, 4, 8),
}


class CountingWriter:
    def __init__(self, fd=None):
        self.fd = fd
        self.payload = bytearray()
        self.writes = 0
        self.flushes = 0

    def write(self, data):
        self.writes += 1
        self.payload.extend(data)
        if self.fd is not None:
            return os.write(self.fd, data)
        return len(data)

    def flush(self):
        self.flushes += 1

    def getvalue(self):
        return bytes(self.payload)


class BurstEvents:
    """A synchronous event queue releasing one already-collected burst per wait."""

    def __init__(self, bursts):
        self.bursts = deque(deque(burst) for burst in bursts)
        self.available = deque()

    def qsize(self):
        return len(self.available)

    def get(self, block=True, timeout=None):
        if not self.available:
            if not block or not self.bursts:
                raise queue.Empty
            self.available = self.bursts.popleft()
        return self.available.popleft()


def legacy_write_sse(handler, frame):
    handler.wfile.write(frame)
    handler.wfile.flush()
    handler._last_sse_write = time.monotonic()


def make_handler(legacy, fd):
    handler = object.__new__(api.FrontendHandler)
    handler.wfile = CountingWriter(fd)
    handler._last_sse_write = time.monotonic()
    handler._response_started = False
    handler._client_disconnected = lambda: False
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    handler.server = SimpleNamespace(
        app=SimpleNamespace(
            response_model="bench-model",
            backend=SimpleNamespace(cancel=mock.Mock()),
        )
    )
    if legacy:
        handler._write_sse = types.MethodType(legacy_write_sse, handler)
    return handler


def token_text(index):
    pieces = ("alpha ", "beta,", " gamma.", "\nNext ", "café ", "delta ")
    return pieces[index % len(pieces)]


def make_bursts(pattern, tokens):
    result = backend_api.NativeResult("stop", 8, tokens, 1.0, 2.0, 3.0)
    bursts = [[("start", None)]]
    index = 0
    step = 0
    while index < tokens:
        width = pattern[step % len(pattern)]
        end = min(tokens, index + width)
        bursts.append(
            [("text", token_text(position)) for position in range(index, end)]
        )
        index = end
        step += 1
    bursts.append([("done", result)])
    return bursts


def run_once(bursts, legacy, fd):
    handler = make_handler(legacy, fd)
    job = backend_api.Job(
        request_id=1,
        prompt_tokens=[1, 2, 3],
        max_new_tokens=512,
        seed=0,
        sampling=native_wire.SamplingParameters(),
        deadline=time.monotonic() + 30,
        public_id="sse-bench",
        created_at=123,
    )
    job.events = BurstEvents(bursts)
    started = time.perf_counter()
    handler._openai_stream(job, {"include_usage": True}, chat=True)
    elapsed = time.perf_counter() - started
    return handler.wfile, elapsed


def summarize(samples):
    return {
        "min_seconds": min(samples),
        "median_seconds": statistics.median(samples),
        "mean_seconds": statistics.fmean(samples),
    }


def benchmark(name, pattern, tokens, rounds, fd, writer_mode):
    bursts = make_bursts(pattern, tokens)
    arms = {}
    for legacy, arm in ((True, "legacy"), (False, "batched")):
        samples = []
        counts = None
        payload = None
        for _ in range(rounds):
            writer, elapsed = run_once(bursts, legacy, fd)
            samples.append(elapsed)
            current = (writer.writes, writer.flushes, len(writer.getvalue()))
            if counts is None:
                counts = current
                payload = writer.getvalue()
            elif counts != current:
                raise RuntimeError(f"{name}/{arm}: counts changed between rounds")
        arms[arm] = {
            "writes": counts[0],
            "flushes": counts[1],
            "bytes": counts[2],
            "payload": payload,
            **summarize(samples),
        }
    byte_equal = arms["legacy"].pop("payload") == arms["batched"].pop("payload")
    legacy_writes = arms["legacy"]["writes"]
    batched_writes = arms["batched"]["writes"]
    legacy_flushes = arms["legacy"]["flushes"]
    batched_flushes = arms["batched"]["flushes"]
    legacy_median = arms["legacy"]["median_seconds"]
    batched_median = arms["batched"]["median_seconds"]
    return {
        "schema": 1,
        "scenario": name,
        "writer": writer_mode,
        "pattern": list(pattern),
        "tokens": tokens,
        "rounds": rounds,
        "byte_equal": byte_equal,
        "legacy": arms["legacy"],
        "batched": arms["batched"],
        "reduction": {
            "writes": legacy_writes - batched_writes,
            "writes_percent": 100.0 * (1.0 - batched_writes / legacy_writes),
            "flushes": legacy_flushes - batched_flushes,
            "flushes_percent": 100.0 * (1.0 - batched_flushes / legacy_flushes),
            "median_speedup": legacy_median / batched_median,
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    parser.add_argument("--writer", choices=["devnull", "memory"], default="devnull")
    args = parser.parse_args()
    if args.tokens <= 0 or args.rounds <= 0:
        raise SystemExit("--tokens and --rounds must be positive")
    fd = os.open(os.devnull, os.O_WRONLY) if args.writer == "devnull" else None
    try:
        names = SCENARIOS if args.scenario == "all" else {args.scenario: None}
        for name in names:
            print(
                json.dumps(
                    benchmark(
                        name, SCENARIOS[name], args.tokens, args.rounds, fd, args.writer
                    ),
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
    finally:
        if fd is not None:
            os.close(fd)


if __name__ == "__main__":
    main()
