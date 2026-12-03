import contextlib
import io
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dev.tests.installer_fixtures import MODEL, fake_hub, selection
from install import assembly, hub, launcher, models, upstream


class ThinOfflineTest(unittest.TestCase):
    def test_thin_offline_cache_miss_signature_matches_runtime(self):
        source = (
            launcher.ROOT / "runtime/model/AffinePlan.hpp"
        ).read_text()
        self.assertIn(launcher._THIN_CACHE_MISS, source)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / "hub"

    @staticmethod
    def prepare(chosen):
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            upstream.prepare(chosen)

    def install_thin(self):
        fake_hub(self, self.cache)
        chosen = selection(self.root, thin=True)
        self.prepare(chosen)
        return chosen

    def write_validated_cache(self, chosen, fingerprint="fingerprint"):
        cache_root = self.root / "packed-cache"
        entry = cache_root / "cache-key"
        owner = chosen.link.resolve().name
        (entry / ".validated").mkdir(parents=True)
        (entry / "layer-0.bin").write_bytes(b"weights")
        (entry / ".packed").write_text("layer-0.bin 0 0 0 7\n")
        marker = entry / ".validated" / owner
        marker.write_text(str(chosen.link.resolve()) + "\n" + fingerprint + "\n")
        return cache_root, entry, marker

    def abandon_sources(self, chosen, cache_root):
        payload = chosen.link / "target/model.safetensors"
        payload.unlink()
        with (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="fingerprint"
            ),
        ):
            with models.installation_lock(chosen.models_root):
                result = assembly.abandon_thin_sources(chosen.link, chosen.models_root)
        self.assertFalse(result["already"])
        return result

    def test_thin_offline_rebuild_probe_revalidates_cache(self):
        chosen = self.install_thin()
        payload = chosen.link / "target/model.safetensors"
        payload.unlink()
        cache_root, _entry, marker = self.write_validated_cache(chosen)
        serve_args = SimpleNamespace(weight_layout="block", offline=True)
        probe_commands = []

        def run(command, **options):
            if command[1] == "device-check":
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            probe_commands.append(command)
            self.assertEqual(command[1], "serve-native")
            self.assertEqual(command[2], str(chosen.link.resolve()))
            self.assertEqual(options["stdin"], subprocess.DEVNULL)
            marker.write_text(str(chosen.link.resolve()) + "\nrebuilt\n")
            return subprocess.CompletedProcess(command, 0, stdout=b"", stderr=b"")

        with (
            mock.patch.dict(
                os.environ,
                {
                    "RICHENGINE_PACKED_CACHE_ROOT": str(cache_root),
                    "HF_HUB_OFFLINE": "1",
                },
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="rebuilt"
            ),
            mock.patch.object(launcher.paths, "PACKAGED", True),
            mock.patch.object(launcher.subprocess, "run", side_effect=run),
            mock.patch.object(launcher, "_run_held", return_value=0) as held,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            self.assertFalse(assembly.thin_cache_valid(chosen.link))
            self.assertTrue(assembly.thin_cache_revalidatable(chosen.link))
            launcher._ensure_installed(chosen, serve_args=serve_args)
            self.assertTrue(assembly.thin_cache_valid(chosen.link))
        self.assertIn("revalidate", output.getvalue())
        self.assertIn("revalidated", output.getvalue())
        self.assertEqual(len(probe_commands), 1)
        self.assertIn("--weight-layout", probe_commands[0])
        self.assertIn("block", probe_commands[0])
        held.assert_called_once()

    def test_thin_offline_probe_cache_miss_online_falls_to_reinstall(self):
        chosen = self.install_thin()
        payload = chosen.link / "target/model.safetensors"
        payload.unlink()
        cache_root, _entry, _marker = self.write_validated_cache(chosen)
        serve_args = SimpleNamespace(weight_layout="auto", offline=False)

        def run(command, **options):
            if command[1] == "device-check":
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(
                command,
                2,
                stdout=b"",
                stderr=b"error: thin source is absent and its packed cache missed\n",
            )

        with (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(cache_root)}
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="rebuilt"
            ),
            mock.patch.object(launcher.paths, "PACKAGED", True),
            mock.patch.object(launcher.subprocess, "run", side_effect=run),
            mock.patch.object(launcher, "_run_held", return_value=0) as held,
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            launcher._ensure_installed(chosen, serve_args=serve_args)
        self.assertIn("reinstalling the target payload", output.getvalue())
        held.assert_called_once()

    def test_thin_offline_unrelated_probe_failure_preserves_installation(self):
        chosen = self.install_thin()
        payload = chosen.link / "target/model.safetensors"
        payload.unlink()
        cache_root, _entry, _marker = self.write_validated_cache(chosen)
        serve_args = SimpleNamespace(weight_layout="auto", offline=True)

        def run(command, **options):
            if command[1] == "device-check":
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(
                command,
                2,
                stdout=b"",
                stderr=b"error: insufficient memory for the engine\n",
            )

        with (
            mock.patch.dict(
                os.environ,
                {
                    "RICHENGINE_PACKED_CACHE_ROOT": str(cache_root),
                    "HF_HUB_OFFLINE": "1",
                },
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="rebuilt"
            ),
            mock.patch.object(launcher.paths, "PACKAGED", True),
            mock.patch.object(launcher.subprocess, "run", side_effect=run),
            mock.patch.object(launcher, "_run_held", return_value=0) as held,
        ):
            with self.assertRaisesRegex(
                launcher.LauncherError, "installation was left unchanged"
            ):
                launcher._ensure_installed(chosen, serve_args=serve_args)
        held.assert_not_called()

    def test_thin_offline_probe_cache_miss_abandoned_explains_redownload(self):
        chosen = self.install_thin()
        cache_root, _entry, _marker = self.write_validated_cache(chosen)
        self.abandon_sources(chosen, cache_root)
        serve_args = SimpleNamespace(weight_layout="auto", offline=True)

        def run(command, **options):
            if command[1] == "device-check":
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            return subprocess.CompletedProcess(
                command,
                2,
                stdout=b"",
                stderr=b"error: thin source is absent and its packed cache missed\n",
            )

        with (
            mock.patch.dict(
                os.environ,
                {
                    "RICHENGINE_PACKED_CACHE_ROOT": str(cache_root),
                    "HF_HUB_OFFLINE": "1",
                },
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="rebuilt"
            ),
            mock.patch.object(launcher.paths, "PACKAGED", True),
            mock.patch.object(launcher.subprocess, "run", side_effect=run),
            mock.patch.object(launcher, "_run_held", return_value=1) as held,
        ):
            with self.assertRaisesRegex(
                launcher.LauncherError,
                "must be downloaded again.*offline mode forbids downloads",
            ):
                launcher._ensure_installed(chosen, serve_args=serve_args)
        held.assert_called_once()

    def test_thin_offline_corrupt_cache_abandoned_prepare_is_clear(self):
        chosen = self.install_thin()
        cache_root, entry, _marker = self.write_validated_cache(chosen)
        self.abandon_sources(chosen, cache_root)
        # Structural corruption: the stamp still expects seven bytes. The
        # abandoned snapshot is gone too, as it is after `disk gc`.
        (entry / "layer-0.bin").write_bytes(b"bad")
        shutil.rmtree(self.cache / hub.folder_name(MODEL))

        with (
            mock.patch("huggingface_hub.constants.HF_HUB_OFFLINE", True),
            mock.patch.dict(
                os.environ,
                {
                    "RICHENGINE_PACKED_CACHE_ROOT": str(cache_root),
                    "HF_HUB_OFFLINE": "1",
                },
            ),
            mock.patch.object(
                assembly, "_engine_fingerprint_text", return_value="rebuilt"
            ),
        ):
            with self.assertRaisesRegex(
                models.ModelError,
                "must be downloaded again.*HF_HUB_OFFLINE",
            ):
                upstream.prepare(chosen)


if __name__ == "__main__":
    unittest.main()
