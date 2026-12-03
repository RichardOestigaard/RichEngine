import concurrent.futures
import hashlib
import json
import os
import shlex
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from server import audio as audio_input
from server import video
from server.serving import VideoSpec


FFPROBE = r'''import json
import os
import sys

path = sys.argv[-1]
data = open(path, "rb").read()
entry = {
    "kind": "probe",
    "path": path,
    "size": len(data),
    "argv": sys.argv,
}
name = f"{os.getpid()}-probe.json"
with open(os.path.join(LOG_DIR, name), "w") as stream:
    json.dump(entry, stream)
print(json.dumps({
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
}))
'''


FFMPEG = r'''import json
import os
import struct
import sys

path = sys.argv[sys.argv.index("-i") + 1]
data = open(path, "rb").read()
mode = "frames" if "rawvideo" in sys.argv else "audio"
entry = {
    "kind": mode,
    "path": path,
    "size": len(data),
    "argv": sys.argv,
}
name = f"{os.getpid()}-{mode}.json"
with open(os.path.join(LOG_DIR, name), "w") as stream:
    json.dump(entry, stream)
if mode == "frames" and data.startswith(b"decode-fail"):
    sys.exit(9)
if mode == "frames":
    scale = next(arg for arg in sys.argv if arg.startswith("scale="))
    width_text, height_text = scale[6:].split(":")[:2]
    width, height = int(width_text), int(height_text)
    seed = len(data) % 256
    for index in range(4):
        sys.stdout.buffer.write(bytes((index, seed, 17)) * (width * height))
else:
    sys.stdout.buffer.write(struct.pack("<800f", *([0.01] * 800)))
'''


def frame(index, payload_size, width=32, height=32):
    return bytes((index, payload_size % 256, 17)) * (width * height)


class VideoTempFileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / "bin"
        self.log_dir = self.root / "logs"
        self.bin.mkdir()
        self.log_dir.mkdir()
        for name, source in (("ffprobe", FFPROBE), ("ffmpeg", FFMPEG)):
            helper = self.bin / f"{name}.py"
            helper.write_text(
                source.replace("LOG_DIR", json.dumps(str(self.log_dir)))
            )
            executable = self.bin / name
            executable.write_text(
                "#!/bin/sh\n"
                f"exec {shlex.quote(sys.executable)} "
                f"{shlex.quote(str(helper))} \"$@\"\n"
            )
            executable.chmod(0o755)
        path = os.pathsep.join(
            [str(self.bin), os.environ.get("PATH", os.defpath)]
        )
        patched = mock.patch.dict(os.environ, {"PATH": path})
        patched.start()
        self.addCleanup(patched.stop)

    def entries(self):
        return [
            json.loads(path.read_text())
            for path in sorted(self.log_dir.iterdir())
        ]

    def count_mkstemp(self):
        real_mkstemp = video.tempfile.mkstemp
        calls = []
        lock = threading.Lock()

        def counted(*args, **kwargs):
            result = real_mkstemp(*args, **kwargs)
            with lock:
                calls.append(result[1])
            return result

        return mock.patch.object(
            video.tempfile, "mkstemp", side_effect=counted
        ), calls

    def test_prepare_writes_once_and_reuses_one_seekable_file(self):
        payload = b"video-payload" * 37
        spec = VideoSpec()
        patch, calls = self.count_mkstemp()
        with patch:
            prepared = video.prepare(payload, spec, soundtrack=True)

        self.assertEqual(len(calls), 1)
        entries = self.entries()
        self.assertEqual(
            sorted(entry["kind"] for entry in entries),
            ["audio", "frames", "probe"],
        )
        self.assertEqual({entry["path"] for entry in entries}, {calls[0]})
        self.assertEqual(
            [entry["size"] for entry in entries],
            [len(payload)] * 3,
        )
        self.assertFalse(os.path.exists(calls[0]))

        path = calls[0]
        by_kind = {entry["kind"]: entry for entry in entries}
        self.assertEqual(
            by_kind["probe"]["argv"][1:],
            [
                "-v", "error", "-show_entries",
                "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,"
                "nb_frames:format=duration",
                "-of", "json", path,
            ],
        )
        self.assertEqual(
            by_kind["frames"]["argv"][1:],
            [
                "-v", "error", "-i", path,
                "-vf", "scale=32:32:flags=bicubic",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ],
        )
        self.assertEqual(
            by_kind["audio"]["argv"][1:],
            [
                "-v", "error", "-i", path,
                "-vn", "-ac", "1", "-ar", "16000",
                "-f", "f32le", "pipe:1",
            ],
        )

        frames = [frame(index, len(payload)) for index in range(4)]
        expected_pairs = (
            frames[0] + frames[1],
            frames[2] + frames[3],
        )
        self.assertEqual(prepared.pair_pixels, expected_pairs)
        expected_digests = []
        for pixels in expected_pairs:
            digest = hashlib.sha256(
                struct.pack("<III", 2, 2, 2) + pixels
            ).digest()
            expected_digests.append(struct.unpack_from("<QQ", digest))
        self.assertEqual(prepared.pair_digests, tuple(expected_digests))
        self.assertEqual((prepared.grid_height, prepared.grid_width), (2, 2))
        self.assertEqual(prepared.timestamps, (0.25, 1.25))
        self.assertEqual(prepared.indices, (0, 1, 2, 3))
        self.assertEqual(prepared.sampled, 4)
        self.assertEqual(prepared.fps, 2.0)
        self.assertEqual(prepared.tokens, 1)
        self.assertEqual(prepared.pairs, 2)

        samples = np.full(800, 0.01, dtype=np.float32)
        expected_mel = audio_input.log_mel(samples)
        self.assertIsNotNone(prepared.soundtrack)
        mel, mel_frames, bounds = prepared.soundtrack
        self.assertEqual(mel, expected_mel.tobytes())
        self.assertEqual(mel_frames, expected_mel.shape[1])
        self.assertEqual(bounds, [0, 1, 1])

    def test_decode_error_keeps_message_and_cleans_reused_file(self):
        payload = b"decode-fail" + b"x" * 101
        patch, calls = self.count_mkstemp()
        with patch:
            with self.assertRaises(video.VideoError) as caught:
                video.prepare(payload, VideoSpec(), soundtrack=True)

        self.assertEqual(str(caught.exception), "video could not be decoded (ffmpeg)")
        self.assertEqual(len(calls), 1)
        entries = self.entries()
        self.assertEqual(
            sorted(entry["kind"] for entry in entries), ["frames", "probe"]
        )
        self.assertEqual({entry["path"] for entry in entries}, {calls[0]})
        self.assertFalse(os.path.exists(calls[0]))

    def test_concurrent_prepares_keep_independent_files_and_output_bytes(self):
        sizes = [101, 203, 307, 409]
        payloads = [
            bytes([65 + index]) * size for index, size in enumerate(sizes)
        ]
        patch, calls = self.count_mkstemp()

        def prepare_one(payload):
            return video.prepare(payload, VideoSpec(), soundtrack=True)

        with patch:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=len(payloads)
            ) as pool:
                prepared = list(pool.map(prepare_one, payloads))

        self.assertEqual(len(calls), len(payloads))
        self.assertTrue(all(not os.path.exists(path) for path in calls))
        for payload, result in zip(payloads, prepared, strict=True):
            frames = [frame(index, len(payload)) for index in range(4)]
            self.assertEqual(
                result.pair_pixels,
                (frames[0] + frames[1], frames[2] + frames[3]),
            )
            self.assertEqual(result.timestamps, (0.25, 1.25))
            self.assertIsNotNone(result.soundtrack)

        entries = self.entries()
        self.assertEqual(len(entries), 3 * len(payloads))
        kinds_by_size = {}
        paths_by_size = {}
        for entry in entries:
            kinds_by_size.setdefault(entry["size"], set()).add(entry["kind"])
            paths_by_size.setdefault(entry["size"], set()).add(entry["path"])
        for size in sizes:
            self.assertEqual(kinds_by_size[size], {"probe", "frames", "audio"})
            self.assertEqual(len(paths_by_size[size]), 1)


if __name__ == "__main__":
    unittest.main()
