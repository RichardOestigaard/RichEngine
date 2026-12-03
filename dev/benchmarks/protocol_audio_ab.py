#!/usr/bin/env python3
"""A/B benchmark for native-protocol AUDIO_PCM parsing.

The legacy arm embeds the pre-optimization parser and the float32
array -> tuple -> array -> bytes decode chain. The optimized arm uses the
production implementation. Output is one JSON object.

Usage: .venv/bin/python dev/benchmarks/protocol_audio_ab.py
"""

import argparse
import array
import gc
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from server import protocol as p


class LegacyFrameParser:
    """The pre-fast-path FrameParser implementation, copied for comparison."""

    def __init__(self):
        self._header = bytearray()
        self._reading_payload = False
        self._current_type = p.FrameType.READY
        self._expected_payload_bytes = 0
        self._payload = bytearray()
        self._terminal_issue = None

    def _fail(self, consumed, issue):
        self._terminal_issue = issue
        return p.ParseStep(consumed, issue=issue)

    def _reset_current_frame(self):
        self._header.clear()
        self._reading_payload = False
        self._expected_payload_bytes = 0
        self._payload.clear()

    def _parse_header(self):
        magic, version, header_bytes, raw_type, flags, payload_bytes, reserved = (
            p._HEADER.unpack(self._header)
        )
        if magic != p._MAGIC:
            return p._issue(
                p.FailureClass.PROTOCOL_FATAL,
                p.IssueCode.BAD_MAGIC,
                "frame magic is not RICH",
            )
        if version != p.PROTOCOL_VERSION:
            return p._issue(
                p.FailureClass.PROTOCOL_FATAL,
                p.IssueCode.UNSUPPORTED_VERSION,
                "unsupported native protocol version",
            )
        if header_bytes != p.FRAME_HEADER_BYTES:
            return p._issue(
                p.FailureClass.PROTOCOL_FATAL,
                p.IssueCode.INVALID_HEADER_SIZE,
                "native protocol frame header must be exactly 24 bytes",
            )
        if raw_type not in p._EVENT_TYPES:
            return p._issue(
                p.FailureClass.PROTOCOL_FATAL,
                p.IssueCode.UNKNOWN_FRAME_TYPE,
                "frame type is not a native protocol event",
            )
        self._current_type = p.FrameType(raw_type)
        if flags:
            return p._issue(
                p.FailureClass.PROTOCOL_FATAL,
                p.IssueCode.NON_ZERO_HEADER_FLAGS,
                "native protocol frame flags must be zero",
            )
        if reserved:
            return p._issue(
                p.FailureClass.PROTOCOL_FATAL,
                p.IssueCode.NON_ZERO_RESERVED_FIELD,
                "native protocol reserved header field must be zero",
            )
        if issue := p._payload_length_issue(self._current_type, payload_bytes):
            return issue
        self._expected_payload_bytes = payload_bytes
        self._payload.clear()
        self._reading_payload = True
        return None

    def consume(self, data):
        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        try:
            view = memoryview(data).cast("B")
        except (TypeError, ValueError) as error:
            return self._fail(
                0,
                p._issue(
                    p.FailureClass.PROTOCOL_FATAL,
                    p.IssueCode.INVALID_PAYLOAD_LENGTH,
                    f"parser input must be a contiguous byte buffer: {error}",
                ),
            )

        consumed = 0
        while consumed < len(view):
            if not self._reading_payload:
                count = min(
                    p.FRAME_HEADER_BYTES - len(self._header), len(view) - consumed
                )
                self._header.extend(view[consumed : consumed + count])
                consumed += count
                if len(self._header) < p.FRAME_HEADER_BYTES:
                    return p.ParseStep(consumed)
                if issue := self._parse_header():
                    return self._fail(consumed, issue)
                if not self._expected_payload_bytes:
                    frame = p.Frame(self._current_type, b"")
                    self._reset_current_frame()
                    return p.ParseStep(consumed, frame)

            needed = self._expected_payload_bytes - len(self._payload)
            count = min(needed, len(view) - consumed)
            try:
                self._payload.extend(view[consumed : consumed + count])
            except MemoryError:
                return self._fail(
                    consumed,
                    p._allocation_issue(
                        "allocation failed while receiving frame payload"
                    ),
                )
            consumed += count
            if len(self._payload) == self._expected_payload_bytes:
                try:
                    payload = bytes(self._payload)
                except MemoryError:
                    return self._fail(
                        consumed,
                        p._allocation_issue(
                            "allocation failed while publishing frame payload"
                        ),
                    )
                frame = p.Frame(self._current_type, payload)
                self._reset_current_frame()
                return p.ParseStep(consumed, frame)
        return p.ParseStep(consumed)

    def finish(self):
        if self._terminal_issue:
            raise RuntimeError("frame parser used after it failed")
        if not self._header and not self._reading_payload:
            return None
        if not self._reading_payload:
            message = f"stream ended after {len(self._header)} of 24 frame-header bytes"
        else:
            message = (
                f"stream ended after {len(self._payload)} of "
                f"{self._expected_payload_bytes} "
                f"{p.frame_type_name(self._current_type)} payload bytes"
            )
        self._terminal_issue = p._issue(
            p.FailureClass.PROTOCOL_FATAL,
            p.IssueCode.TRUNCATED_FRAME,
            message,
        )
        return self._terminal_issue


def legacy_tail(payload, offset, count, code, label, request_id):
    if len(payload) - offset != count * 4:
        p._fatal(
            p.IssueCode.INVALID_PAYLOAD_LENGTH,
            f"{label} count does not match the binary event payload",
            request_id,
        )
    values = array.array(code)
    values.frombytes(payload[offset:])
    return tuple(values)


def legacy_decode_frame(frame):
    frame_type, payload = p._checked_frame(frame)
    if frame_type is not p.FrameType.AUDIO_PCM:
        return p.decode_frame(frame)
    request_id, frame_index, count = p._AUDIO_PCM.unpack_from(payload)
    pcm = legacy_tail(payload, p._AUDIO_PCM.size, count, "f", "pcm sample", request_id)
    if not request_id:
        p._fatal(
            p.IssueCode.INVALID_REQUEST_ID,
            "audio event request id must be non-zero",
        )
    return p.AudioPcmEvent(request_id, frame_index, array.array("f", pcm).tobytes())


def parse_wire(parser_factory, decoder, wire, iterations):
    parser = parser_factory()
    sink = 0
    for _ in range(iterations):
        step = parser.consume(wire)
        if step.issue or step.consumed_bytes != len(wire) or step.frame is None:
            raise RuntimeError("benchmark frame did not parse")
        event = decoder(step.frame)
        sink += len(event.pcm) + event.frame_index
    return sink


def decode_only(decoder, frame, iterations):
    sink = 0
    for _ in range(iterations):
        event = decoder(frame)
        sink += len(event.pcm) + event.frame_index
    return sink


def measure(callback, iterations, repeats):
    callback(4)
    repetitions = []
    for _ in range(repeats):
        gc.collect()
        start = time.perf_counter_ns()
        callback(iterations)
        repetitions.append(time.perf_counter_ns() - start)
    per_frame_ns = [elapsed / iterations for elapsed in repetitions]
    median_ns = statistics.median(per_frame_ns)
    return {
        "median_ns_per_frame": median_ns,
        "min_ns_per_frame": min(per_frame_ns),
        "frames_per_second": 1_000_000_000.0 / median_ns,
        "repetition_ns": repetitions,
    }


def add_throughput(metrics, wire_bytes):
    for arm in ("legacy", "optimized"):
        metrics[arm]["mib_per_second"] = (
            metrics[arm]["frames_per_second"] * wire_bytes / (1024 * 1024)
        )
    metrics["speedup"] = (
        metrics["legacy"]["median_ns_per_frame"]
        / metrics["optimized"]["median_ns_per_frame"]
    )
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--samples", type=int, default=p.MAX_AUDIO_PCM_SAMPLES)
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 1:
        raise SystemExit("iterations and repeats must be positive")
    if not 0 < args.samples <= p.MAX_AUDIO_PCM_SAMPLES:
        raise SystemExit(f"samples must be in [1, {p.MAX_AUDIO_PCM_SAMPLES}]")

    pcm = array.array(
        "f", (math.sin(index * 0.013) * 0.75 for index in range(args.samples))
    ).tobytes()
    payload = p._AUDIO_PCM.pack(91, 7, args.samples) + pcm
    frame = p.Frame(p.FrameType.AUDIO_PCM, payload)
    wire = p.serialize_frame(frame)

    production_frame = p.FrameParser().consume(wire).frame
    legacy_frame = LegacyFrameParser().consume(wire).frame
    outputs_equal = (
        production_frame == legacy_frame
        and p.decode_frame(production_frame) == legacy_decode_frame(legacy_frame)
        and type(p.decode_frame(production_frame).pcm) is bytes
    )

    wire_metrics = {
        "legacy": measure(
            lambda count: parse_wire(
                LegacyFrameParser, legacy_decode_frame, wire, count
            ),
            args.iterations,
            args.repeats,
        ),
        "optimized": measure(
            lambda count: parse_wire(p.FrameParser, p.decode_frame, wire, count),
            args.iterations,
            args.repeats,
        ),
    }
    decode_metrics = {
        "legacy": measure(
            lambda count: decode_only(legacy_decode_frame, frame, count),
            args.iterations,
            args.repeats,
        ),
        "optimized": measure(
            lambda count: decode_only(p.decode_frame, frame, count),
            args.iterations,
            args.repeats,
        ),
    }

    result = {
        "benchmark": "protocol_audio_ab",
        "python": sys.version.split()[0],
        "iterations": args.iterations,
        "repeats": args.repeats,
        "pcm_samples": args.samples,
        "pcm_bytes": len(pcm),
        "payload_bytes": len(payload),
        "wire_bytes": len(wire),
        "outputs_equal": outputs_equal,
        "wire_to_event": add_throughput(wire_metrics, len(wire)),
        "decode_frame_only": add_throughput(decode_metrics, len(wire)),
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
