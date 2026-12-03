#!/usr/bin/env python3
"""A/B-count video temporary-container writes with fake ffmpeg subprocesses."""

import argparse
import contextlib
import gc
import hashlib
import io
import json
import statistics
import struct
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from server import audio as audio_input
from server import video
from server.serving import VideoSpec


PROBE_JSON = json.dumps(
    {
        "streams": [
            {
                "codec_type": "video",
                "width": 32,
                "height": 32,
                "avg_frame_rate": "2/1",
                "r_frame_rate": "2/1",
                "nb_frames": "4",
            },
            {"codec_type": "audio"},
        ],
        "format": {"duration": "2.0"},
    }
).encode()
AUDIO_PCM = struct.pack("<f", 0.01) * 800
REAL_SEEKABLE = video._seekable


class WriteMeter:
    def __init__(self):
        self.events = 0
        self.bytes = 0
        self.seconds = 0.0

    def record(self, payload, seconds):
        self.events += 1
        self.bytes += len(payload)
        self.seconds += seconds


class FakeStdout:
    def __init__(self, data):
        self.data = data
        self.offset = 0
        self.closed = False

    def read(self, size=-1):
        if self.closed:
            raise ValueError("read of closed file")
        if size < 0:
            size = len(self.data) - self.offset
        end = min(len(self.data), self.offset + size)
        chunk = self.data[self.offset : end]
        self.offset = end
        return chunk

    def close(self):
        self.closed = True


class FakePopen:
    def __init__(self, argv, stdout=None, stderr=None):
        scale = next(arg for arg in argv if arg.startswith("scale="))
        width_text, height_text = scale[6:].split(":")[:2]
        width, height = int(width_text), int(height_text)
        data = b"".join(
            bytes((index, 17, 23)) * (width * height) for index in range(4)
        )
        self.stdout = FakeStdout(data)
        self.stderr = io.BytesIO()
        self.returncode = 0

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9


class FakeMel:
    shape = (128, 4)

    def __init__(self):
        self.data = bytes(128 * 4 * 4)

    def tobytes(self):
        return self.data


def fake_run(argv, **kwargs):
    name = Path(argv[0]).name
    if name == "ffprobe":
        return SimpleNamespace(stdout=PROBE_JSON, returncode=0)
    if "f32le" in argv:
        return SimpleNamespace(stdout=AUDIO_PCM, returncode=0)
    raise RuntimeError(f"unexpected subprocess argv: {argv!r}")


def fake_log_mel(samples):
    return FakeMel()


def prepare_three_write(payload, spec, *, soundtrack=True):
    """The pre-reuse orchestration: one temporary container per operation."""
    with video._seekable(payload) as path:
        source = video._probe(path, spec)
    if spec.hd_threshold_pixels:
        rate = video.sample_rate(source, spec)
        if rate != spec.fps:
            spec = replace(spec, fps=rate)
    indices = video.sample_indices(source.total_frames, source.fps, spec)
    temporal = spec.temporal_patch_size
    padded = list(indices)
    if pad := -len(padded) % temporal:
        padded.extend([padded[-1]] * pad)
    if spec.target_patches:
        ph, pw = video.nemotron_frame_patches(source.height, source.width, spec)
        height, width = ph * video.PATCH, pw * video.PATCH
    else:
        height, width = video.smart_resize(
            len(indices), source.height, source.width, spec
        )
    with video._seekable(payload) as path:
        frames = video._decode_frames(path, indices, (width, height), spec)
    pair_pixels, pair_digests = [], []
    for first in range(0, len(frames), temporal):
        second = first + 1 if first + 1 < len(frames) else len(frames) - 1
        pixels = frames[first] + frames[second]
        digest = hashlib.sha256(
            struct.pack("<III", height // video.PATCH, width // video.PATCH, temporal)
            + pixels
        )
        pair_pixels.append(pixels)
        pair_digests.append(struct.unpack_from("<QQ", digest.digest()))
    timestamps = tuple(
        (padded[i] + padded[i + temporal - 1]) / (2 * source.fps)
        for i in range(0, len(padded), temporal)
    )
    track = None
    if soundtrack and source.has_audio:
        with video._seekable(payload) as path:
            decoded = video._soundtrack(path)
        if decoded is not None:
            mel, mel_frames = decoded
            tokens = -(-mel_frames // audio_input.ENCODER_STRIDE)
            track = (mel, mel_frames, video._audio_bounds(padded, source.fps, tokens, spec))
    elif soundtrack:
        raise video.VideoError("use_audio_in_video needs a clip with an audio track")
    return video.PreparedVideo(
        height // video.PATCH,
        width // video.PATCH,
        tuple(pair_pixels),
        tuple(pair_digests),
        timestamps,
        track,
        spec,
        tuple(padded),
        len(indices),
        source.fps,
    )


def metered_seekable(meter):
    @contextlib.contextmanager
    def seekable(payload):
        cm = REAL_SEEKABLE(payload)
        started = time.perf_counter()
        path = cm.__enter__()
        meter.record(payload, time.perf_counter() - started)
        try:
            yield path
        finally:
            cm.__exit__(None, None, None)

    return seekable


def patched_fake_media(meter):
    return mock.patch.multiple(
        video,
        _which=lambda name: f"/fake/{name}",
        _seekable=metered_seekable(meter),
    )


def run_once(arm, payload, spec):
    meter = WriteMeter()
    media_patch = patched_fake_media(meter)
    patches = [
        media_patch,
        mock.patch.object(video.subprocess, "run", fake_run),
        mock.patch.object(video.subprocess, "Popen", FakePopen),
        mock.patch.object(video.audio_input, "log_mel", fake_log_mel),
    ]
    for patch in patches:
        patch.start()
    try:
        started = time.perf_counter()
        if arm == "three_write":
            prepared = prepare_three_write(payload, spec, soundtrack=True)
        else:
            prepared = video.prepare(payload, spec, soundtrack=True)
        elapsed = time.perf_counter() - started
    finally:
        for patch in reversed(patches):
            patch.stop()
    return prepared, meter, elapsed


def fingerprint(prepared):
    return (
        prepared.grid_height,
        prepared.grid_width,
        prepared.pair_pixels,
        prepared.pair_digests,
        prepared.timestamps,
        prepared.soundtrack,
        prepared.indices,
        prepared.sampled,
        prepared.fps,
        prepared.geometry,
    )


def timing_summary(values, prefix):
    return {
        f"{prefix}_min_seconds": min(values),
        f"{prefix}_median_seconds": statistics.median(values),
        f"{prefix}_mean_seconds": statistics.fmean(values),
    }


def arm_summary(samples):
    write_seconds = [sample["write_seconds"] for sample in samples]
    elapsed = [sample["elapsed_seconds"] for sample in samples]
    events = {sample["write_events"] for sample in samples}
    written = {sample["write_bytes"] for sample in samples}
    if len(events) != 1 or len(written) != 1:
        raise RuntimeError("write counts changed between rounds")
    return {
        "write_events": events.pop(),
        "write_bytes": written.pop(),
        **timing_summary(write_seconds, "write"),
        **timing_summary(elapsed, "elapsed"),
    }


def ratio(before, after):
    if before == 0:
        return None
    return before / after


def benchmark_size(payload_bytes, rounds):
    payload = b"v" * payload_bytes
    spec = VideoSpec()
    samples = {"three_write": [], "reuse": []}
    fingerprints = {}
    for iteration in range(rounds):
        gc.collect()
        arms = ["three_write", "reuse"]
        if iteration % 2:
            arms.reverse()
        for arm in arms:
            prepared, meter, elapsed = run_once(arm, payload, spec)
            samples[arm].append(
                {
                    "write_events": meter.events,
                    "write_bytes": meter.bytes,
                    "write_seconds": meter.seconds,
                    "elapsed_seconds": elapsed,
                }
            )
            current = fingerprint(prepared)
            fingerprints.setdefault(arm, current)
            if fingerprints[arm] != current:
                raise RuntimeError(f"{arm}: output changed between rounds")
    byte_equal = fingerprints["three_write"] == fingerprints["reuse"]
    three = arm_summary(samples["three_write"])
    reuse = arm_summary(samples["reuse"])
    return {
        "schema": 1,
        "payload_bytes": payload_bytes,
        "rounds": rounds,
        "byte_equal": byte_equal,
        "three_write": three,
        "reuse": reuse,
        "reduction": {
            "write_events": three["write_events"] - reuse["write_events"],
            "write_bytes": three["write_bytes"] - reuse["write_bytes"],
            "write_bytes_percent": 100.0
            * (1.0 - reuse["write_bytes"] / three["write_bytes"]),
            "median_write_speedup": ratio(
                three["write_median_seconds"], reuse["write_median_seconds"]
            ),
            "median_elapsed_speedup": ratio(
                three["elapsed_median_seconds"], reuse["elapsed_median_seconds"]
            ),
        },
    }


def parse_sizes(value):
    try:
        sizes = [int(part) for part in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("sizes must be comma-separated integers") from error
    if not sizes or any(size <= 0 for size in sizes):
        raise argparse.ArgumentTypeError("sizes must be positive integers")
    return sizes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes-mib", type=parse_sizes, default=parse_sizes("1,8,32"))
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds <= 0:
        raise SystemExit("--rounds must be positive")
    for size_mib in args.sizes_mib:
        result = benchmark_size(size_mib * 1024 * 1024, args.rounds)
        print(json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
