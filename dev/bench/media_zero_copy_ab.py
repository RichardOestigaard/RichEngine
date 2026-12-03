#!/usr/bin/env python3
"""A/B multimodal request serialization and vectored native-pipe writes."""

import argparse
import gc
import json
import os
import select
import statistics
import sys
import threading
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from server import protocol as wire


def patterned(size, seed):
    base = bytes((index + seed) & 0xFF for index in range(256))
    repeats, tail = divmod(size, len(base))
    return base * repeats + base[:tail]


def media_fixture(images=4, clips=2, grid=64):
    tokens = (grid // 2) * (grid // 2)
    image_size = grid * 16 * grid * 16 * 3
    mel_frames = 1000
    audio_tokens = -(-mel_frames // 8)
    image_chunks = tuple(
        patterned(image_size, 17 + 31 * index) for index in range(images)
    )
    audio_chunks = tuple(
        patterned(mel_frames * 128 * 4, 71 + 19 * index) for index in range(clips)
    )
    offset = 1
    image_spans = []
    for index in range(images):
        image_spans.append(
            wire.ImageSpan(offset, tokens, grid, grid, 1000 + index, 2000 + index)
        )
        offset += tokens
    audio_spans = []
    for index in range(clips):
        audio_spans.append(
            wire.AudioSpan(offset, audio_tokens, mel_frames, 3000 + index, 4000 + index)
        )
        offset += audio_tokens
    prompt = tuple(range(offset + 1))
    base = wire.RequestFrame(
        request_id=77,
        priority=wire.RequestPriority.NORMAL,
        absolute_deadline_unix_micros=1_800_000_000_000_000,
        remaining_deadline_micros=45_000_000,
        logical_max_output_tokens=16,
        prompt_tokens=prompt,
        sampling=wire.SamplingParameters(),
        seed=0,
        constraint=wire.ConstraintMode.NONE,
        image_spans=tuple(image_spans),
        image_pixels=b"",
        audio_spans=tuple(audio_spans),
        audio_mel=b"",
        return_progress=False,
        score_tokens=(),
        generation_prompt_tokens=0,
        flags=wire.RequestFlag(0),
    )
    return base, image_chunks, audio_chunks


def encode_legacy(base, image_chunks, audio_chunks):
    request = replace(
        base,
        image_pixels=b"".join(image_chunks),
        audio_mel=b"".join(audio_chunks),
    )
    return wire.serialize_message(request)


def encode_segmented(base, image_chunks, audio_chunks):
    request = replace(
        base,
        image_pixels=wire.ByteSegments(image_chunks),
        audio_mel=wire.ByteSegments(audio_chunks),
    )
    return wire.serialize_message_segments(request)


def joined(parts):
    if isinstance(parts, bytearray):
        return bytes(parts)
    return b"".join(part.tobytes() for part in parts)


def measure_memory(arm, base, image_chunks, audio_chunks):
    gc.collect()
    tracemalloc.start()
    try:
        encoded = arm(base, image_chunks, audio_chunks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    size = len(joined(encoded))
    del encoded
    gc.collect()
    return peak, size


def write_contiguous(fd, data):
    view = memoryview(data)
    offset = 0
    calls = 0
    while offset < len(view):
        try:
            written = os.write(fd, view[offset:])
        except BlockingIOError:
            select.select([], [fd], [], 1.0)
            continue
        if written <= 0:
            raise BrokenPipeError("pipe accepted zero bytes")
        calls += 1
        offset += written
    return calls


def write_segmented(fd, parts):
    segments = tuple(memoryview(part) for part in parts if len(part))
    index = 0
    segment_offset = 0
    calls = 0
    while index < len(segments):
        vectors = []
        vector_bytes = 0
        for vector_index in range(index, min(len(segments), index + 1024)):
            piece = segments[vector_index]
            if vector_index == index:
                piece = piece[segment_offset:]
            remaining_target = 65536 - vector_bytes
            if len(piece) > remaining_target:
                piece = piece[:remaining_target]
            if piece:
                vectors.append(piece)
                vector_bytes += len(piece)
            if vector_bytes >= 65536:
                break
        try:
            written = os.writev(fd, vectors)
        except BlockingIOError:
            select.select([], [fd], [], 1.0)
            continue
        if written <= 0:
            raise BrokenPipeError("pipe accepted zero bytes")
        calls += 1
        remaining = written
        while remaining:
            available = len(segments[index]) - segment_offset
            advanced = min(available, remaining)
            segment_offset += advanced
            remaining -= advanced
            if segment_offset == len(segments[index]):
                index += 1
                segment_offset = 0
    return calls


def drain_pipe(read_fd, received):
    while chunk := os.read(read_fd, 65536):
        received.append(chunk)


def pipe_write(encoded, vectored):
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    received = []
    reader = threading.Thread(target=drain_pipe, args=(read_fd, received))
    reader.start()
    started = time.perf_counter()
    if vectored:
        calls = write_segmented(write_fd, encoded)
    else:
        calls = write_contiguous(write_fd, encoded)
    elapsed = time.perf_counter() - started
    os.close(write_fd)
    reader.join(2.0)
    os.close(read_fd)
    if reader.is_alive():
        raise RuntimeError("pipe reader did not finish")
    return elapsed, calls, b"".join(received)


def summarize(values):
    return {
        "min_seconds": min(values),
        "median_seconds": statistics.median(values),
        "mean_seconds": statistics.fmean(values),
    }


def ratio(before, after):
    return before / after if after else None


def benchmark(rounds, images, clips, grid):
    base, image_chunks, audio_chunks = media_fixture(images, clips, grid)
    media_bytes = sum(map(len, image_chunks)) + sum(map(len, audio_chunks))
    legacy = encode_legacy(base, image_chunks, audio_chunks)
    segmented = encode_segmented(base, image_chunks, audio_chunks)
    byte_equal = bytes(legacy) == joined(segmented)
    if not byte_equal:
        raise RuntimeError("segmented wire bytes differ from contiguous wire bytes")
    frame_bytes = len(legacy)
    del legacy, segmented
    gc.collect()

    encode_times = {"legacy": [], "segmented": []}
    write_times = {"legacy": [], "segmented": []}
    write_calls = {"legacy": [], "segmented": []}
    for iteration in range(rounds):
        arms = ["legacy", "segmented"]
        if iteration % 2:
            arms.reverse()
        for arm in arms:
            encode = encode_legacy if arm == "legacy" else encode_segmented
            started = time.perf_counter()
            encoded = encode(base, image_chunks, audio_chunks)
            encode_times[arm].append(time.perf_counter() - started)
            elapsed, calls, received = pipe_write(encoded, arm == "segmented")
            if received != joined(encoded):
                raise RuntimeError(f"{arm}: pipe bytes differ from encoded frame")
            write_times[arm].append(elapsed)
            write_calls[arm].append(calls)
            del encoded, received
            gc.collect()

    legacy_peak, legacy_size = measure_memory(
        encode_legacy, base, image_chunks, audio_chunks
    )
    segmented_peak, segmented_size = measure_memory(
        encode_segmented, base, image_chunks, audio_chunks
    )
    if legacy_size != frame_bytes or segmented_size != frame_bytes:
        raise RuntimeError("encoded frame size changed between arms")

    result = {
        "schema": 1,
        "rounds": rounds,
        "images": images,
        "clips": clips,
        "grid": grid,
        "media_bytes": media_bytes,
        "frame_bytes": frame_bytes,
        "byte_equal": byte_equal,
        "legacy": {
            **summarize(encode_times["legacy"]),
            "write": summarize(write_times["legacy"]),
            "write_calls_median": statistics.median(write_calls["legacy"]),
            "serialize_peak_bytes": legacy_peak,
        },
        "segmented": {
            **summarize(encode_times["segmented"]),
            "write": summarize(write_times["segmented"]),
            "write_calls_median": statistics.median(write_calls["segmented"]),
            "serialize_peak_bytes": segmented_peak,
        },
    }
    result["reduction"] = {
        "median_encode_speedup": ratio(
            result["legacy"]["median_seconds"], result["segmented"]["median_seconds"]
        ),
        "median_write_speedup": ratio(
            result["legacy"]["write"]["median_seconds"],
            result["segmented"]["write"]["median_seconds"],
        ),
        "serialize_peak_ratio": ratio(legacy_peak, segmented_peak),
        "median_end_to_end_speedup": ratio(
            result["legacy"]["median_seconds"]
            + result["legacy"]["write"]["median_seconds"],
            result["segmented"]["median_seconds"]
            + result["segmented"]["write"]["median_seconds"],
        ),
        "write_calls_percent": 100.0
        * (
            1.0
            - result["segmented"]["write_calls_median"]
            / result["legacy"]["write_calls_median"]
        ),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--images", type=int, default=4)
    parser.add_argument("--clips", type=int, default=2)
    parser.add_argument("--grid", type=int, default=64)
    args = parser.parse_args()
    if args.rounds <= 0 or args.images <= 0 or args.clips < 0:
        raise SystemExit("rounds/images must be positive and clips non-negative")
    if args.grid < 2 or args.grid % 2:
        raise SystemExit("--grid must be a positive even integer")
    print(
        json.dumps(
            benchmark(args.rounds, args.images, args.clips, args.grid),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
