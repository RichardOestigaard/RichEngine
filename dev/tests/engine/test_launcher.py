import contextlib
import fcntl
import io
import json
import os
import select
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from install import launcher
from server import server as api

MODEL_ID = "community/custom-richengine"


def with_stop_held(command, number):
    """The command, started with a stop signal already sent and held, as the
    launcher holds one sent while it starts a program."""
    # A test run as a background job inherits SIGINT ignored, which would
    # discard the signal instead of holding it.
    return [
        sys.executable,
        "-c",
        "import os, signal, sys; "
        f"signal.signal({int(number)}, signal.SIG_DFL); "
        f"signal.pthread_sigmask(signal.SIG_BLOCK, ({int(number)},)); "
        f"os.kill(os.getpid(), {int(number)}); "
        "os.execv(sys.argv[1], sys.argv[1:])",
        *command,
    ]


def keep_stop_signals(test):
    """Give the process its stop-signal handlers and mask back after `test`:
    serve takes the signals, and blocks them for the exec a test stubs."""
    for number in launcher.STOP_SIGNALS:
        test.addCleanup(signal.signal, number, signal.getsignal(number))
    test.addCleanup(
        signal.pthread_sigmask,
        signal.SIG_SETMASK,
        signal.pthread_sigmask(signal.SIG_BLOCK, ()),
    )


def selection(models_root, **options):
    return launcher.model_artifacts.Selection.of(models_root, MODEL_ID, **options)


MODEL_IDS = (
    "incoai/Qwen3.8-27B-RichEngine",
    "incoai/Qwen3.6-35B-A3B-RichEngine",
    "community/custom-richengine",
)


def server_arguments(argv):
    """The server's own arguments in the launcher's command for it."""
    return argv[argv.index("server.server") + 1 :]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        # No serve refreshes the catalog from the Hub into the checkout, and
        # the launcher's defaults ignore the caller's RichEngine settings and
        # per-user configuration.
        self.refresh = self.enterContext(
            mock.patch.object(launcher.catalog, "spawn_refresh")
        )
        self.enterContext(mock.patch.dict(os.environ))
        self.enterContext(
            mock.patch.object(
                launcher.paths, "_configured_models_dir", return_value=None
            )
        )
        for name in (
            "RICHENGINE_PORT",
            "RICHENGINE_API_KEY",
            "RICHENGINE_DEFAULT_REASONING_EFFORT",
            "RICHENGINE_ENGINE",
            "RICHENGINE_MODELS_DIR",
        ):
            os.environ.pop(name, None)
        keep_stop_signals(self)

    def test_serve_requires_exact_repository_id_before_build(self):
        # With no --model a serve starts unloaded and loads one over the
        # API; it is a parse-level success, not a rejection.
        self.assertIsNone(launcher.parse_args(["serve"]).model)
        for arguments in (
            ["serve", "--model", "https://huggingface.co/community/model"],
            ["serve", "--model", "community/../model"],
            ["serve", "--model", "unsloth/Qwen3.6-35B-A3B-GGUF:UD/Q4_K_M"],
        ):
            with (
                self.subTest(arguments=arguments),
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch("sys.stderr", io.StringIO()) as error,
                self.assertRaises(SystemExit) as failed,
            ):
                launcher.parse_args(arguments)
            self.assertEqual(failed.exception.code, 2)
            self.assertIn("--model", error.getvalue())
            install.assert_not_called()
        # A bare name is not rejected at parse: it defers to the local
        # caches at selection time, where a miss reports cleanly and never
        # reaches the installer.
        for model in ("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B"):
            with (
                self.subTest(model=model),
                mock.patch(
                    "install.local.find",
                    side_effect=launcher.model_artifacts.ModelError(
                        "no local model named"
                    ),
                ),
                mock.patch.object(launcher, "_check_port"),
                # The serve lock on the real install root is host-global: a
                # live server holds it and this test must stay hermetic.
                mock.patch("fcntl.flock"),
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch("sys.stderr", io.StringIO()) as error,
            ):
                self.assertEqual(launcher.main(["serve", "--model", model]), 1)
            self.assertIn("no local model named", error.getvalue())
            install.assert_not_called()
        for model in MODEL_IDS:
            self.assertEqual(
                launcher.parse_args(["serve", "--model", model]).model, model
            )

    def test_only_serve_and_clients_are_public(self):
        for command in (
            "start",
            "stop",
            "logs",
            "model",
            "uninstall",
        ):
            with self.subTest(command=command), mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    launcher.parse_args([command])
        self.assertEqual(launcher.parse_args(["models"]).command, "models")
        self.assertEqual(launcher.parse_args(["status"]).command, "status")
        self.assertEqual(launcher.parse_args(["flags"]).command, "flags")
        self.assertEqual(launcher.parse_args(["doctor"]).command, "doctor")
        self.assertEqual(
            launcher.parse_args(["doctor", "--models", "/tmp/models"]).models,
            "/tmp/models",
        )
        args = launcher.parse_args(
            [
                "serve",
                "--model",
                MODEL_ID,
                "--max-memory",
                "28G",
                "--max-context",
                "100K",
            ]
        )
        self.assertEqual(args.model, MODEL_ID)
        self.assertEqual(args.max_memory, 28 * 1024**3)
        self.assertEqual(args.max_context, 102400)
        self.assertEqual(
            launcher.parse_args(["models", "verify", MODEL_ID]).models_command, "verify"
        )
        self.assertEqual(
            launcher.parse_args(
                ["models", "abandon-thin-sources", "--selection", ".selections/" + "a" * 64]
            ).models_command,
            "abandon-thin-sources",
        )
        wiped = launcher.parse_args(
            ["disk", "wipe", "richengine", ".selections/" + "a" * 64, "--yes"]
        )
        self.assertEqual(wiped.store, "richengine")
        migrate = launcher.parse_args(
            ["models", "--models", "/tmp/source", "migrate", "/tmp/destination"]
        )
        with self.assertRaisesRegex(launcher.LauncherError, "omit --models"):
            launcher.list_models(migrate)

    def test_installed_details_and_verbose_models_expose_thin_installs(self):
        from install import autotune

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            assembly = root / ".resolved/assembly"
            assembly.mkdir(parents=True)
            (assembly / "model.json").write_text(
                json.dumps(
                    {
                        "family": "family",
                        "target_format": "mlx-affine",
                        "vision_format": "none",
                        "thin": True,
                        "files": {"target/model.mlx": {"bytes": 42}},
                        "sources": {"target": {"repo": MODEL_ID}},
                    }
                )
            )
            link = root / "owner/repo"
            link.parent.mkdir(parents=True)
            link.symlink_to(assembly, target_is_directory=True)
            with mock.patch.object(
                autotune, "detect_chip", return_value=("chip", 0, 0)
            ):
                entries = launcher._installed_details(root)
            self.assertEqual(entries[0]["thin"], True)
            args = launcher.parse_args(["models", "--models", str(root), "-v"])
            output = io.StringIO()
            with (
                mock.patch.object(
                    launcher.paths, "models_root", return_value=(root, "flag")
                ),
                mock.patch.object(launcher.catalog, "official_ids", return_value=[]),
                mock.patch.object(launcher, "_suggested_models", return_value=[]),
                mock.patch.object(
                    autotune, "detect_chip", return_value=("chip", 0, 0)
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(launcher.list_models(args), 0)
            listing = output.getvalue()
            self.assertIn("THIN", listing)
            self.assertIn("yes", listing)

    def test_disk_lists_option_selections_and_their_exact_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            link = root / ".selections" / ("a" * 64)
            target = root / ".resolved/assembly"
            target.mkdir(parents=True)
            link.parent.mkdir()
            (target / "model.json").write_text(
                json.dumps({"sources": {"target": {"repo": MODEL_ID}}})
            )
            link.symlink_to(target, target_is_directory=True)
            with mock.patch.object(
                launcher.paths, "models_root", return_value=(root, "default")
            ):
                row = next(row for row in launcher._store_rows(calc=False) if row["name"] == "splash")
            entry = next(
                entry for entry in row["models"] if entry.get("selection") == ".selections/" + "a" * 64
            )
            self.assertEqual(entry["name"], MODEL_ID + " (options)")
            self.assertEqual(entry["dedupe"], MODEL_ID)
            self.assertEqual(
                launcher._model_paths("splash", row, entry["selection"]), [link]
            )
            self.assertEqual(launcher._model_paths("splash", row, ".selections/../repo"), [])

    def test_dead_gc_rows_carry_repo_and_revision_sizes(self):
        small = mock.Mock(commit_hash="b" * 40, size_on_disk=10)
        large = mock.Mock(commit_hash="a" * 40, size_on_disk=30)
        repo = mock.Mock(repo_id="owner/dead", size_on_disk=40, revisions=[small, large])
        rows, revisions = launcher._dead_gc_rows(
            {
                "info": mock.Mock(repos=[repo]),
                "dead_repos": ["owner/dead"],
                "dead_revisions": ["a" * 40, "b" * 40],
            }
        )
        self.assertEqual(rows, [(40, "owner/dead")])
        self.assertEqual(
            revisions,
            [(30, "owner/dead@" + "a" * 12), (10, "owner/dead@" + "b" * 12)],
        )

    def test_packed_cache_usage_counts_entries_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            entry = root / "entry"
            entry.mkdir()
            (entry / "weights").write_bytes(b"weights")
            (root / "loose-file").write_bytes(b"not an entry")
            with mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(root)}
            ):
                self.assertEqual(launcher._packed_cache_usage(), (root, 1, 7))

    def test_serve_dry_run_reports_root_layout_and_packed_cache(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "models"
            packed = Path(temporary) / "packed"
            args = launcher.parse_args(
                ["serve", "--model", MODEL_ID, "--models-dir", str(root), "--dry-run"]
            )
            output = io.StringIO()
            with (
                mock.patch.dict(
                    os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(packed)}
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(launcher.serve(args), 0)
            plan = output.getvalue()
            self.assertIn("root", plan)
            self.assertIn(str(root), plan)
            self.assertIn("layout", plan)
            self.assertIn(".resolved assemblies", plan)
            self.assertIn(f"packed cache {packed}", plan)

    def test_models_verify_and_rm_manage_one_installation(self):
        from install import assembly as assembly_module

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            assembly = root / ".resolved/assembly"
            blob = root / ".blobs/blob"
            assembly.mkdir(parents=True)
            blob.parent.mkdir(parents=True)
            blob.write_bytes(b"weights")
            (assembly / "weights").symlink_to(blob)
            record = {
                "version": 1,
                "model": "owner/repo",
                "family": "owner/repo",
                "target_format": "mlx-affine",
                "vision_format": "none",
                "sources": {"target": {"repo": "owner/repo", "revision": None}},
                "files": {"weights": assembly_module.file_record(blob)},
            }
            (assembly / "model.json").write_text(json.dumps(record))
            link = root / "owner/repo"
            link.parent.mkdir(parents=True)
            link.symlink_to(assembly, target_is_directory=True)
            verify = launcher.parse_args(
                ["models", "--models", str(root), "verify", "owner/repo"]
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(launcher.list_models(verify), 0)
            self.assertIn("preflight passed", output.getvalue())
            remove = launcher.parse_args(
                ["models", "--models", str(root), "rm", "owner/repo"]
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(launcher.list_models(remove), 0)
            self.assertFalse(link.exists())
            self.assertFalse(assembly.exists())
            self.assertFalse(blob.exists())

    def test_disk_wipe_selection_removes_only_that_install_link(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            assembly = root / ".resolved/assembly"
            assembly.mkdir(parents=True)
            (assembly / "model.json").write_text("{}")
            plain = root / "owner/repo"
            plain.parent.mkdir(parents=True)
            plain.symlink_to(assembly, target_is_directory=True)
            option = root / ".selections" / ("a" * 64)
            option.parent.mkdir()
            option.symlink_to(assembly, target_is_directory=True)
            row = {
                "name": "splash",
                "title": "Splash/RichEngine",
                "paths": [str(root)],
                "models": [],
                "exists": True,
                "bytes": 0,
            }
            args = SimpleNamespace(
                store="richengine",
                model=".selections/" + "a" * 64,
                yes=True,
                json=True,
                port=8000,
            )
            output = io.StringIO()
            with (
                mock.patch.object(launcher, "_store_rows", return_value=[row]),
                mock.patch.object(launcher, "_serve_owner", return_value=None),
                mock.patch.object(
                    launcher.paths, "models_root", return_value=(root, "default")
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(launcher._disk_wipe(args), 0)
            self.assertFalse(option.exists())
            self.assertTrue(plain.is_symlink())
            self.assertTrue(assembly.is_dir())
            self.assertEqual(json.loads(output.getvalue())["wiped"], "splash")

    def test_flags_list_nested_storage_commands(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            launcher.list_flags(launcher.parse_args(["flags"]))
        listing = output.getvalue()
        for heading in (
            "richengine tune",
            "richengine models verify",
            "richengine models migrate",
            "richengine models rm",
            "richengine disk dedupe",
            "richengine disk wipe",
            "richengine disk gc",
        ):
            with self.subTest(heading=heading):
                self.assertIn(heading, listing)

    def test_host_controls_probe_and_server_independently_of_allowed_host(self):
        for host in (None, "0.0.0.0", "192.0.2.10", "localhost"):
            with (
                self.subTest(host=host),
                tempfile.TemporaryDirectory() as temporary,
                mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
                mock.patch.object(launcher.socket, "socket") as factory,
                mock.patch.object(launcher, "_ensure_installed"),
                mock.patch.object(launcher.os, "execve") as execute,
            ):
                arguments = [
                    "serve",
                    "--model",
                    MODEL_ID,
                    "--port",
                    "9123",
                    "--allowed-host",
                    "proxy.example",
                ]
                if host is not None:
                    arguments.extend(["--host", host])
                launcher.main(arguments)
                expected = host or "127.0.0.1"
                factory.return_value.__enter__.return_value.bind.assert_called_once_with(
                    (expected, 9123)
                )
                served = api.parse_args(server_arguments(execute.call_args.args[1]))
                self.assertEqual(served.host, expected)
                self.assertEqual(served.allowed_host, ["proxy.example"])

    def test_invalid_bind_address_fails_before_model_work(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
            mock.patch.object(launcher, "_ensure_installed") as install,
            mock.patch.object(launcher.os, "execve") as execute,
            mock.patch("sys.stderr", io.StringIO()) as error,
        ):
            self.assertEqual(
                launcher.main(
                    [
                        "serve",
                        "--model",
                        MODEL_ID,
                        "--host",
                        "http://127.0.0.1",
                    ]
                ),
                1,
            )
            self.assertIn("cannot bind http://127.0.0.1:", error.getvalue())
            install.assert_not_called()
            execute.assert_not_called()

    def test_foreground_exec_preserves_terminal_and_holds_lock(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            lock_path = runtime / "serve-8000.lock"
            lock_path.write_text(
                json.dumps(
                    {"pid": os.getpid(), "model": "stale-model" * 100, "port": 65535}
                )
            )
            original_inode = lock_path.stat().st_ino
            owner = {
                "pid": os.getpid(),
                "model": MODEL_ID,
                "port": launcher.PORT,
            }

            def check_install(chosen, **kwargs):
                self.assertEqual(json.loads(lock_path.read_text()), owner)

            def check_exec(binary, argv, environment):
                self.refresh.assert_called_once_with()
                self.assertEqual(binary, str(launcher.paths.PYTHON))
                # test_serve_options.py checks every shared option; these
                # are the launcher's own and the shared options it was given.
                with mock.patch.dict(os.environ, environment):
                    served = api.parse_args(server_arguments(argv))
                self.assertEqual(
                    (served.binary, served.model, served.port),
                    (str(launcher.paths.BINARY), MODEL_ID, launcher.PORT),
                )
                self.assertEqual(
                    (served.max_context, served.max_memory, served.kv_format),
                    (102400, 28 * 1024**3, "bf16"),
                )
                self.assertEqual(
                    served.allowed_origin, [("tauri", "localhost", None), "*"]
                )
                self.assertTrue(served.no_webui)
                self.assertNotIn("start_new_session", environment)
                self.assertFalse(
                    any("test-server-key" in argument for argument in argv)
                )
                self.assertEqual(served.api_key, "test-server-key")
                self.assertEqual(json.loads(lock_path.read_text()), owner)
                self.assertEqual(lock_path.stat().st_ino, original_inode)
                with (runtime / "serve.lock").open("a+") as upgrade:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(upgrade, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(upgrade, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with (runtime / "serve-8000.lock").open("a+") as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)

            with (
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(
                    launcher, "_ensure_installed", side_effect=check_install
                ) as install,
                mock.patch.object(
                    launcher.os, "execve", side_effect=check_exec
                ) as execute,
                mock.patch("sys.stdout", io.StringIO()),
            ):
                launcher.main(
                    [
                        "serve",
                        "--model",
                        MODEL_ID,
                        "--kv-format",
                        "bf16",
                        "--api-key",
                        "test-server-key",
                        "--no-webui",
                        "--max-context",
                        "100K",
                        "--max-memory",
                        "28G",
                        "--allowed-origin",
                        "tauri://localhost",
                        "--allowed-origin",
                        "*",
                    ]
                )
            # serve passes its arguments along so the install can validate
            # the thin cache against what the serve reads.
            install.assert_called_once_with(
                selection(launcher.paths.MODELS), serve_args=mock.ANY
            )
            execute.assert_called_once()
            self.assertEqual(
                {p.name for p in runtime.iterdir()}, {"serve.lock", "serve-8000.lock"}
            )
            with (runtime / "serve-8000.lock").open("a+") as released:
                fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_upgrade_lock_blocks_every_port_before_model_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            with (runtime / "serve.lock").open("a+") as installation:
                installation.write('{"pid":123,"model":"stale/model","port":8000}')
                installation.flush()
                fcntl.flock(installation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (
                    mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                    mock.patch.object(launcher, "_ensure_installed") as install,
                    mock.patch.object(launcher.os, "execve") as execute,
                    mock.patch("sys.stderr", io.StringIO()) as error,
                ):
                    for port in (8000, 9123):
                        self.assertEqual(
                            launcher.main(
                                ["serve", "--model", MODEL_ID, "--port", str(port)]
                            ),
                            1,
                        )
                self.assertIn(
                    "RichEngine is being upgraded; wait for the upgrade to finish",
                    error.getvalue(),
                )
                self.assertNotIn("stale/model", error.getvalue())
                install.assert_not_called()
                execute.assert_not_called()

    def test_duplicate_serve_reports_existing_owner_without_model_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            lock_path = runtime / "serve-8000.lock"
            owner = {
                "pid": os.getpid(),
                "model": "incoai/Qwen3.8-27B-RichEngine",
                "port": 8000,
            }
            with lock_path.open("w+") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                json.dump(owner, held)
                held.flush()
                with (
                    mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                    mock.patch.object(launcher.socket, "socket") as probe,
                    mock.patch.object(launcher, "_ensure_installed") as install,
                    mock.patch.object(launcher.os, "execve") as execute,
                    mock.patch("sys.stderr", io.StringIO()) as error,
                ):
                    self.assertEqual(launcher.main(["serve", "--model", MODEL_ID]), 1)
                self.assertIn(f"PID {os.getpid()}", error.getvalue())
                self.assertIn("model incoai/Qwen3.8-27B-RichEngine", error.getvalue())
                self.assertIn("port 8000", error.getvalue())
                self.assertEqual(json.loads(lock_path.read_text()), owner)
                probe.assert_not_called()
                install.assert_not_called()
                execute.assert_not_called()

    def test_duplicate_serve_tolerates_missing_or_invalid_metadata(self):
        for content in (
            b"",
            b"old lock file",
            b"{",
            b"[]",
            b"null",
            b"\xff",
            b'{"pid": 123}',
            b'{"pid": true, "model": "old", "port": 8000}',
            b'{"pid": 123, "model": "old", "port": "8000"}',
            b'{"pid": 123, "model": "old", "port": 0}',
        ):
            with (
                self.subTest(content=content),
                tempfile.TemporaryDirectory() as temporary,
            ):
                runtime = Path(temporary)
                lock_path = runtime / "serve-8000.lock"
                lock_path.write_bytes(content)
                with lock_path.open("a+") as held:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with (
                        mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                        mock.patch.object(launcher, "_ensure_installed") as install,
                        mock.patch("sys.stderr", io.StringIO()) as error,
                    ):
                        self.assertEqual(
                            launcher.main(["serve", "--model", MODEL_ID]), 1
                        )
                    self.assertEqual(
                        error.getvalue(),
                        "error: RichEngine is already serving; stop it with Ctrl+C first\n"
                        "hint: inspect it with 'richengine status'\n",
                    )
                    self.assertEqual(lock_path.read_bytes(), content)
                    install.assert_not_called()

    def test_busy_port_and_duplicate_serve_fail_before_model_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            with (
                mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
                mock.patch.object(launcher.socket, "socket") as socket,
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch("sys.stderr", io.StringIO()),
            ):
                socket.return_value.__enter__.return_value.bind.side_effect = OSError(
                    "busy"
                )
                self.assertEqual(launcher.main(["serve", "--model", MODEL_ID]), 1)
                with (Path(temporary) / "serve-8000.lock").open("a+") as held:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.assertEqual(launcher.main(["serve", "--model", MODEL_ID]), 1)
                install.assert_not_called()

    def test_real_port_probe_allows_time_wait_but_rejects_live_listener(self):
        for host, closed in (
            ("127.0.0.1", False),
            ("127.0.0.1", True),
            ("0.0.0.0", False),
            ("0.0.0.0", True),
        ):
            with (
                self.subTest(host=host, closed=closed),
                tempfile.TemporaryDirectory() as temporary,
                socket.socket() as listener,
            ):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.settimeout(2)
                listener.bind((host, 0))
                port = listener.getsockname()[1]
                listener.listen()
                if closed:
                    with socket.create_connection(
                        ("127.0.0.1", port), timeout=2
                    ) as client:
                        connection, _ = listener.accept()
                        connection.close()
                        self.assertEqual(client.recv(1), b"")
                    listener.close()
                # Exercise the production probe against a real ephemeral port,
                # without interfering with a user's server on port 8000.
                with (
                    mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
                    mock.patch.object(launcher, "_ensure_installed") as install,
                    mock.patch.object(launcher.os, "execve") as execute,
                    mock.patch("sys.stderr", io.StringIO()),
                ):
                    result = launcher.main(
                        [
                            "serve",
                            "--model",
                            MODEL_ID,
                            "--host",
                            host,
                            "--port",
                            str(port),
                        ]
                    )
                if closed:
                    self.assertIsNone(result)
                    install.assert_called_once()
                    execute.assert_called_once()
                else:
                    self.assertEqual(result, 1)
                    install.assert_not_called()
                    execute.assert_not_called()

    def test_real_port_probe_rejects_a_listener_on_another_address_of_the_port(self):
        # SO_REUSEADDR lets 127.0.0.1 bind beside another process's wildcard
        # listener, IPv4 or dual-stack (python -m http.server), and take its
        # loopback clients; and 0.0.0.0 bind beside a loopback listener,
        # which keeps the clients the launcher connects to 127.0.0.1.
        for listen, host in (
            ("0.0.0.0", "127.0.0.1"),
            ("::", "127.0.0.1"),
            ("127.0.0.1", "0.0.0.0"),
        ):
            family = socket.AF_INET6 if ":" in listen else socket.AF_INET
            with (
                self.subTest(listen=listen, host=host),
                tempfile.TemporaryDirectory() as temporary,
                socket.socket(family) as listener,
            ):
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                listener.bind((listen, 0))
                port = listener.getsockname()[1]
                listener.listen()
                with (
                    mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
                    mock.patch.object(launcher, "_ensure_installed") as install,
                    mock.patch.object(launcher.os, "execve") as execute,
                    mock.patch("sys.stderr", io.StringIO()) as error,
                ):
                    result = launcher.main(
                        ["serve", "--model", MODEL_ID, "--host", host]
                        + ["--port", str(port)]
                    )
                self.assertEqual(result, 1)
                self.assertIn(f"cannot bind {host}:{port}: ", error.getvalue())
                install.assert_not_called()
                execute.assert_not_called()

    def test_port_selection_validates_environment_and_explicit_override(self):
        with mock.patch.dict(os.environ, {"RICHENGINE_PORT": "8123"}):
            self.assertEqual(
                launcher.parse_args(["serve", "--model", MODEL_ID]).port, 8123
            )
            self.assertEqual(
                launcher.parse_args(
                    ["serve", "--model", MODEL_ID, "--port", "9123"]
                ).port,
                9123,
            )
            for name in launcher.clients.INSTALL_URLS:
                args = launcher.parse_args([name, "--port", "7777"])
                self.assertEqual(args.port, 8123)
                self.assertEqual(args.client_args, ["--port", "7777"])
        for value in ("", "0", "-1", "65536", "invalid", "1.5"):
            with (
                self.subTest(value=value),
                mock.patch.dict(os.environ, {"RICHENGINE_PORT": value}),
                mock.patch("sys.stderr", io.StringIO()),
            ):
                for arguments in (["serve", "--model", MODEL_ID], ["claude"]):
                    with self.assertRaises(SystemExit):
                        launcher.parse_args(arguments)
                self.assertEqual(
                    launcher.parse_args(
                        ["serve", "--model", MODEL_ID, "--port", "9123"]
                    ).port,
                    9123,
                )
                with self.assertRaises(SystemExit):
                    launcher.parse_args(["serve", "--model", MODEL_ID, "--port", value])

    def test_distinct_ports_have_independent_locks_and_same_port_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary, socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.close()
            with socket.socket() as second:
                second.bind(("127.0.0.1", 0))
                other_port = second.getsockname()[1]
            self.assertNotEqual(port, other_port)
            runtime = Path(temporary)
            seen = []

            def execute(binary, argv, environment):
                selected = int(argv[argv.index("--port") + 1])
                seen.append(selected)
                lock_path = runtime / f"serve-{selected}.lock"
                self.assertEqual(json.loads(lock_path.read_text())["port"], selected)
                if selected == port:
                    with socket.socket() as active:
                        active.bind(("127.0.0.1", port))
                        active.listen()
                        self.assertEqual(
                            launcher.main(
                                ["serve", "--model", MODEL_ID, "--port", str(port)]
                            ),
                            1,
                        )
                        self.assertIsNone(
                            launcher.main(
                                [
                                    "serve",
                                    "--model",
                                    MODEL_ID,
                                    "--port",
                                    str(other_port),
                                ]
                            )
                        )

            with (
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch.object(launcher.os, "execve", side_effect=execute),
                mock.patch("sys.stderr", io.StringIO()) as error,
            ):
                self.assertIsNone(
                    launcher.main(["serve", "--model", MODEL_ID, "--port", str(port)])
                )
                for selected in (port, other_port):
                    with (runtime / f"serve-{selected}.lock").open("a+") as released:
                        fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertEqual(seen, [port, other_port])
            self.assertEqual(install.call_count, 2)
            self.assertIn(f"port {port}", error.getvalue())

    def test_exec_keeps_installation_locked_until_every_server_exits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "server").mkdir()
            (root / "server/__init__.py").write_text("")
            (root / "server/server.py").write_text(
                "import sys\nprint('ready', flush=True)\nsys.stdin.read()\n"
            )
            runtime = root / "runtime"
            script = (
                "import sys\nfrom pathlib import Path\nfrom install import launcher\n"
                "launcher.ROOT = Path(sys.argv[1])\n"
                "launcher.RUNTIME_DIR = launcher.ROOT / 'runtime'\n"
                "launcher.paths.PYTHON = Path(sys.executable)\n"
                "launcher._ensure_installed = lambda selection, **kwargs: None\n"
                "launcher.model_artifacts.selection_link = lambda *a, **k: launcher.ROOT\n"
                "launcher.catalog.spawn_refresh = lambda: None\n"
                "launcher.main(['serve', '--model', 'test/model', '--port', sys.argv[2]])\n"
            )
            processes = []
            ports = set()
            try:
                while len(ports) < 2:
                    with socket.socket() as probe:
                        probe.bind(("127.0.0.1", 0))
                        port = probe.getsockname()[1]
                    if port in ports:
                        continue
                    ports.add(port)
                    process = subprocess.Popen(
                        [sys.executable, "-c", script, str(root), str(port)],
                        cwd=Path(launcher.__file__).resolve().parents[1],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    processes.append(process)
                    self.assertTrue(select.select([process.stdout], [], [], 10)[0])
                    self.assertEqual(process.stdout.readline(), "ready\n")
                    with (runtime / f"serve-{port}.lock").open("a+") as lock:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with (runtime / "serve.lock").open("a+") as installation:
                    for process in processes:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(installation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        _, error = process.communicate(input="", timeout=10)
                        self.assertEqual(process.returncode, 0, error)
                    fcntl.flock(installation, fcntl.LOCK_EX | fcntl.LOCK_NB)
                for port in ports:
                    with (runtime / f"serve-{port}.lock").open("a+") as lock:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                for process in processes:
                    if process.poll() is None:
                        process.kill()
                    process.communicate(timeout=10)

    def test_clients_discover_and_connect_to_selected_http_port(self):
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, self.headers.get("Authorization")))
                payload = {
                    "data": [
                        {
                            "id": MODEL_ID,
                            "owned_by": "richengine",
                            "context_length": 102400,
                            "input_modalities": ["text", "image", "pdf"],
                        }
                    ]
                }
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with (
            tempfile.TemporaryDirectory() as temporary,
            ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server,
        ):
            port = server.server_port
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with (
                    mock.patch.dict(
                        os.environ,
                        {
                            "RICHENGINE_PORT": str(port),
                            "RICHENGINE_API_KEY": "test-key",
                            "PI_CODING_AGENT_DIR": str(Path(temporary) / "pi"),
                            # Hermes's root.
                            "HOME": temporary,
                        },
                    ),
                    mock.patch.object(
                        launcher.clients, "find_executable", return_value="/bin/echo"
                    ),
                    mock.patch.object(
                        launcher.clients, "command", wraps=launcher.clients.command
                    ) as command,
                    mock.patch.object(launcher.os, "execvpe") as execute,
                    mock.patch("sys.stdout", io.StringIO()),
                ):
                    os.environ.pop("HERMES_HOME", None)
                    for name in launcher.clients.INSTALL_URLS:
                        launcher.main([name])
                        self.assertEqual(
                            command.call_args.args[2], f"http://127.0.0.1:{port}"
                        )
                        self.assertEqual(
                            command.call_args.args[3:5], (MODEL_ID, 102400)
                        )
                    self.assertEqual(
                        execute.call_count, len(launcher.clients.INSTALL_URLS)
                    )
            finally:
                server.shutdown()
                worker.join(timeout=5)
            self.assertEqual(
                requests,
                [("/v1/models", "Bearer test-key")]
                * len(launcher.clients.INSTALL_URLS),
            )

    def test_client_setup_works_while_status_is_unavailable(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/status":
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps(
                    {
                        "data": [
                            {
                                "id": MODEL_ID,
                                "owned_by": "richengine",
                                "context_length": 4096,
                                "input_modalities": ["text"],
                            }
                        ]
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                with (
                    mock.patch.dict(
                        os.environ, {"RICHENGINE_PORT": str(server.server_port)}
                    ),
                    mock.patch.object(
                        launcher.clients, "find_executable", return_value="/bin/echo"
                    ),
                    mock.patch.object(
                        launcher.clients, "command", return_value=(["codex"], {})
                    ) as command,
                    mock.patch.object(launcher.os, "execvpe") as execute,
                    mock.patch("sys.stdout", io.StringIO()),
                ):
                    self.assertIsNone(launcher.main(["codex"]))
            finally:
                server.shutdown()
                worker.join(timeout=5)
        self.assertEqual(command.call_args.args[3:5], (MODEL_ID, 4096))
        execute.assert_called_once()

    def test_source_script_runs_its_checkout_launcher_through_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            checkout = root / "checkout"
            (checkout / "install").mkdir(parents=True)
            (checkout / "install/launcher.py").write_text(
                "import sys\nprint(__file__, *sys.argv[1:])\n"
            )
            (checkout / ".venv/bin").mkdir(parents=True)
            (checkout / ".venv/bin/python").symlink_to(sys.executable)
            script = checkout / "richengine"
            script.write_bytes((launcher.ROOT / "richengine").read_bytes())
            script.chmod(0o755)
            # A relative link into the checkout, reached through an absolute one.
            (root / "bin").mkdir()
            (root / "bin/richengine").symlink_to("../checkout/richengine")
            (root / "path").mkdir()
            (root / "path/richengine").symlink_to(root / "bin/richengine")
            # The relative link through a linked directory: its .. is physical.
            (root / "path/linked").symlink_to("../bin")
            for command in (
                script,
                root / "bin/richengine",
                root / "path/richengine",
                root / "path/linked/richengine",
            ):
                with self.subTest(command=command):
                    result = subprocess.run(
                        [command, "serve", "--help"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(
                        result.stdout,
                        f"{checkout / 'install/launcher.py'} serve --help\n",
                    )

    def test_source_build_lock_covers_make_and_releases_on_failure(self):
        for fail in (False, True):
            with tempfile.TemporaryDirectory() as temporary, self.subTest(fail=fail):
                runtime = Path(temporary)
                calls = []

                def run(command, **options):
                    calls.append(command)
                    with (runtime / "build.lock").open("a+") as probe:
                        if command[0] == "make":
                            with self.assertRaises(BlockingIOError):
                                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                            (descriptor,) = options["pass_fds"]
                            self.assertEqual(
                                os.fstat(descriptor).st_ino,
                                os.fstat(probe.fileno()).st_ino,
                            )
                        else:
                            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return subprocess.CompletedProcess(command, int(fail))

                with (
                    mock.patch.object(launcher.paths, "PACKAGED", False),
                    mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                    mock.patch.object(launcher.subprocess, "run", side_effect=run),
                    mock.patch.object(
                        launcher,
                        "_run_held",
                        side_effect=lambda command, **options: run(command).returncode,
                    ),
                ):
                    if fail:
                        with self.assertRaisesRegex(
                            launcher.LauncherError, "source build failed"
                        ):
                            launcher._ensure_installed(selection(runtime))
                    else:
                        launcher._ensure_installed(selection(runtime))
                self.assertEqual(len(calls), 1 if fail else 4)
                if not fail:
                    # The device check runs on the built binary, unlocked.
                    self.assertEqual(
                        calls[2], [str(launcher.paths.BINARY), "device-check"]
                    )
                with (runtime / "build.lock").open("a+") as probe:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_width8_selection_builds_the_sibling_and_reaches_the_server(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            calls = []

            def run(command, **options):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0)

            with (
                mock.patch.object(launcher.paths, "PACKAGED", False),
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch.object(launcher.subprocess, "run", side_effect=run),
                mock.patch.object(launcher, "_run_held", return_value=0),
            ):
                launcher._ensure_installed(
                    selection(runtime), serve_args=SimpleNamespace(engine="width8")
                )
            self.assertIn(["make", "-j4", "all", "width8"], calls)

            for build in ("build", "build-w8"):
                (runtime / build).mkdir(exist_ok=True)
                for name in (
                    "richengine",
                    "richengine.metallib",
                    "richengine8.metallib",
                ):
                    (runtime / build / name).write_bytes(b"fixture")
            with mock.patch.object(
                launcher.paths, "BINARY", runtime / "build/richengine"
            ):
                probe = launcher._thin_probe_command(
                    runtime / "assembly",
                    SimpleNamespace(engine="width8", weight_layout="auto"),
                )
            self.assertEqual(probe[0], str(runtime / "build-w8/richengine"))

            def execute(_binary, argv, _environment):
                served = api.parse_args(server_arguments(argv))
                self.assertEqual(served.engine, "width8")
                self.assertEqual(served.binary, str(launcher.paths.BINARY))

            with (
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(launcher, "_ensure_installed"),
                mock.patch.object(launcher.os, "execve", side_effect=execute),
            ):
                launcher.main(["serve", "--model", MODEL_ID, "--engine", "width8"])

    def test_source_selection_reaches_installation_and_served_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            draft = runtime / "local-draft"
            draft.mkdir()
            options = {
                "revision": "v2",
                "language_only": True,
                "draft_model": str(draft.resolve()),
            }
            with (
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(launcher, "_ensure_installed") as install,
                mock.patch.object(
                    launcher.model_artifacts,
                    "selection_link",
                    return_value=runtime / "selected",
                ) as root,
                mock.patch.object(launcher.os, "execve") as execute,
            ):
                launcher.main(
                    [
                        "serve",
                        "--model",
                        MODEL_ID,
                        "--revision",
                        "v2",
                        "--draft-model",
                        str(draft),
                        "--language-only",
                    ]
                )
            (chosen,) = install.call_args.args
            self.assertEqual(
                (chosen.model, chosen.link),
                (MODEL_ID, runtime / "selected"),
            )
            # The sticky-thin serve resolves the selection twice: first
            # plainly, then with thin=True so the served root holds only the
            # weights the target reads.
            self.assertEqual(
                root.call_args_list,
                [
                    mock.call(chosen.models_root, MODEL_ID, **options),
                    mock.call(chosen.models_root, MODEL_ID, **options, thin=True),
                ],
            )
            argv = execute.call_args.args[1]
            self.assertEqual(server_arguments(argv)[0], str(runtime / "selected"))

            with (
                mock.patch.object(
                    launcher.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0),
                ),
                mock.patch.object(launcher, "_run_held", return_value=0) as run,
                mock.patch.object(launcher.paths, "PACKAGED", True),
            ):
                launcher._ensure_installed(chosen)
            command = run.call_args.args[0]
            self.assertEqual(run.call_args.kwargs["cwd"], launcher.ROOT)
            parsed = launcher.model_artifacts.parse_args(command[2:])
            self.assertEqual(
                (
                    parsed.command,
                    parsed.model,
                    parsed.revision,
                    parsed.language_only,
                    parsed.draft_model,
                ),
                ("prepare", MODEL_ID, "v2", True, options["draft_model"]),
            )

    def test_offline_serve_forbids_the_hub_to_installer_refresh_and_server(self):
        for offline in (False, True):
            with (
                self.subTest(offline=offline),
                tempfile.TemporaryDirectory() as temporary,
            ):
                runtime = Path(temporary)
                os.environ.pop("HF_HUB_OFFLINE", None)
                seen = {}

                def install(selection, **kwargs):
                    seen["installer"] = os.environ.get("HF_HUB_OFFLINE")

                self.refresh.side_effect = lambda: seen.setdefault(
                    "refresh", os.environ.get("HF_HUB_OFFLINE")
                )
                with (
                    mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                    mock.patch.object(launcher.socket, "socket"),
                    mock.patch.object(
                        launcher, "_ensure_installed", side_effect=install
                    ),
                    mock.patch.object(
                        launcher.model_artifacts,
                        "selection_link",
                        return_value=runtime / "selected",
                    ),
                    mock.patch.object(launcher.os, "execve") as execute,
                ):
                    launcher.main(
                        [
                            "serve",
                            "--model",
                            MODEL_ID,
                            *(["--offline"] if offline else []),
                        ]
                    )
                argv, environment = execute.call_args.args[1:]
                expected = "1" if offline else None
                self.assertEqual(seen, {"installer": expected, "refresh": expected})
                self.assertEqual(environment.get("HF_HUB_OFFLINE"), expected)
                # The server has no such option: the environment carries it.
                self.assertNotIn("--offline", argv)

    def test_server_holds_the_assembly_it_serves(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = Path(temporary)
            assembly = runtime / "models/.resolved/assembly"
            assembly.mkdir(parents=True)
            (assembly / "model.json").write_text("{}")
            selection = runtime / "models/owner/model"
            selection.parent.mkdir()
            selection.symlink_to(assembly)
            held = []

            def execute(program, argv, environment):
                # Installations remove no assembly a server holds.
                with (assembly / "model.json").open("rb") as record:
                    try:
                        fcntl.flock(record, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        held.append(server_arguments(argv)[0])

            with (
                mock.patch.object(launcher, "RUNTIME_DIR", runtime),
                mock.patch.object(launcher.paths, "MODELS", runtime / "models"),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(launcher, "_ensure_installed"),
                mock.patch.object(
                    launcher.model_artifacts, "selection_link", return_value=selection
                ),
                mock.patch.object(launcher.os, "execve", side_effect=execute),
            ):
                launcher.main(["serve", "--model", MODEL_ID])
            self.assertEqual(held, [str(assembly.resolve())])

    def test_serve_takes_the_stop_signals_and_holds_them_across_the_exec(self):
        # A non-interactive shell starts background jobs with SIGINT ignored.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        held = {}

        def execute(*_):
            held["handlers"] = {
                number: signal.getsignal(number) for number in launcher.STOP_SIGNALS
            }
            held["mask"] = signal.pthread_sigmask(signal.SIG_BLOCK, ())

        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
            mock.patch.object(launcher.socket, "socket"),
            mock.patch.object(launcher, "_ensure_installed"),
            mock.patch.object(launcher.os, "execve", side_effect=execute),
        ):
            launcher.main(["serve", "--model", MODEL_ID])
        self.assertEqual(
            held["handlers"], dict.fromkeys(launcher.STOP_SIGNALS, launcher._interrupt)
        )
        self.assertLessEqual(set(launcher.STOP_SIGNALS), held["mask"])

    def test_a_stop_ends_serve_with_the_status_of_its_signal(self):
        for number, status in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
            with (
                self.subTest(signal=number.name),
                tempfile.TemporaryDirectory() as temporary,
                mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
                mock.patch.object(launcher.socket, "socket"),
                mock.patch.object(
                    launcher,
                    "_ensure_installed",
                    side_effect=lambda *a, **k: signal.raise_signal(number),
                ),
            ):
                self.assertEqual(launcher.main(["serve", "--model", MODEL_ID]), status)

    def test_a_held_program_starts_with_the_stop_signals_blocked(self):
        check = (
            "import signal, sys; "
            "sys.exit(not {signal.SIGINT, signal.SIGTERM} "
            "<= signal.pthread_sigmask(signal.SIG_BLOCK, ()))"
        )
        self.assertEqual(launcher._run_held([sys.executable, "-c", check]), 0)
        self.assertFalse(
            set(launcher.STOP_SIGNALS) & signal.pthread_sigmask(signal.SIG_BLOCK, ())
        )

    def test_a_stop_the_launcher_takes_ends_the_held_program(self):
        signal.signal(signal.SIGINT, launcher._interrupt)
        main = threading.main_thread().ident
        popen = subprocess.Popen
        for moment in ("spawn", "run"):
            with self.subTest(moment=moment):
                programs = []

                def spawn(*args, **options):
                    programs.append(popen(*args, **options))
                    if moment == "spawn":
                        # Held: it arrives once the program exists.
                        signal.pthread_kill(main, signal.SIGINT)
                    else:
                        threading.Timer(
                            0.2, signal.pthread_kill, (main, signal.SIGINT)
                        ).start()
                    return programs[-1]

                with (
                    mock.patch.object(launcher.subprocess, "Popen", side_effect=spawn),
                    self.assertRaises(KeyboardInterrupt),
                ):
                    launcher._run_held(
                        [sys.executable, "-c", "import time; time.sleep(60)"]
                    )
                self.assertEqual(programs[0].wait(timeout=5), -signal.SIGKILL)

    def test_programs_take_a_stop_held_from_their_start(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        # Unstopped, each would go on to fail at its first step.
        server = ["-m", "server.server", "model", "--tokenizer", "tokenizer"]
        server += ["--model", MODEL_ID, "--port", "0"]
        installer = ["install/models.py", "--models", home, "--model", MODEL_ID]
        installer.append("prepare")
        environment = {
            **os.environ,
            "HOME": home,
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_VERBOSITY": "error",
        }
        for program, number, status in (
            (server, signal.SIGINT, 0),
            (server, signal.SIGTERM, 0),
            (installer, signal.SIGINT, 130),
        ):
            with self.subTest(program=program[:2], signal=number.name):
                result = subprocess.run(
                    with_stop_held([sys.executable, *program], number),
                    cwd=launcher.ROOT,
                    env=environment,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    (result.returncode, result.stdout, result.stderr), (status, "", "")
                )

    def test_relative_draft_directory_is_resolved_for_the_installer(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            contextlib.chdir(temporary),
        ):
            base = Path(temporary).resolve()
            (base / "drafts/local").mkdir(parents=True)
            for value in ("drafts/local", "./drafts/local", "drafts/../drafts/local"):
                with self.subTest(value=value):
                    args = launcher.parse_args(
                        ["serve", "--model", MODEL_ID, "--draft-model", value]
                    )
                    self.assertEqual(args.draft_model, str(base / "drafts/local"))
                    # The installer, run directly, records the same directory.
                    args = launcher.model_artifacts.parse_args(
                        ["--model", MODEL_ID, "--draft-model", value, "prepare"]
                    )
                    self.assertEqual(args.draft_model, str(base / "drafts/local"))
            repository = "incoai/Qwen3.8-27B-DFlash2"
            args = launcher.parse_args(
                ["serve", "--model", MODEL_ID, "--draft-model", repository]
            )
            self.assertEqual(args.draft_model, repository)
            for value in ("./missing", "missing", "", "drafts/local/../../missing/"):
                with (
                    self.subTest(value=value),
                    mock.patch.object(launcher, "_ensure_installed") as install,
                    mock.patch("sys.stderr", io.StringIO()) as error,
                    self.assertRaises(SystemExit) as failed,
                ):
                    launcher.main(
                        ["serve", "--model", MODEL_ID, "--draft-model", value]
                    )
                self.assertEqual(failed.exception.code, 2)
                self.assertIn(
                    "argument --draft-model: must be a local DFlash2 draft "
                    "directory or a Hugging Face repository ID",
                    error.getvalue(),
                )
                install.assert_not_called()

    def test_packaged_serve_never_invokes_make_or_system_python(self):
        with (
            mock.patch.object(launcher.paths, "PACKAGED", True),
            mock.patch.object(
                launcher.subprocess,
                "run",
                return_value=subprocess.CompletedProcess([], 0),
            ) as run,
            mock.patch.object(launcher, "_run_held", return_value=0) as run_held,
        ):
            launcher._ensure_installed(selection(launcher.paths.MODELS))
        (check,) = (call.args[0] for call in run.call_args_list)
        command = run_held.call_args.args[0]
        self.assertEqual(check, [str(launcher.paths.BINARY), "device-check"])
        self.assertEqual(command[0], str(launcher.paths.PYTHON))
        self.assertIn("prepare", command)
        self.assertNotIn("make", command)

    def test_unsupported_mac_is_refused_before_any_download(self):
        reason = (
            "RichEngine needs Apple GPU family 9 or newer (M3 or later) on macOS 27.0 "
            "or newer; this Mac has Apple M2 Max (Apple GPU family 8) on macOS "
            "27.0.1 (apple_gpu_family_9_required)"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary, python, prepared = (
                root / "richengine",
                root / "python",
                root / "ran",
            )
            python.write_text(f"#!/bin/sh\ntouch '{prepared}'\n")
            python.chmod(0o755)
            # The binary's own line is the error, without its error: prefix;
            # a binary killed before main() is reported whole.
            for check, refusal in (
                (f"echo 'error: {reason}' >&2; exit 70", reason),
                (
                    "echo 'error: Metal device unavailable' >&2; exit 70",
                    "Metal device unavailable",
                ),
                (
                    "printf 'dyld: Symbol not found\\n  Expected in: Metal\\n' >&2; kill -ABRT $$",
                    "the engine's device check failed: dyld: Symbol not found\n"
                    "  Expected in: Metal",
                ),
                ("exit 0", None),
            ):
                with (
                    self.subTest(check=check),
                    mock.patch.object(launcher.paths, "PACKAGED", True),
                    mock.patch.object(launcher.paths, "BINARY", binary),
                    mock.patch.object(launcher.paths, "PYTHON", python),
                ):
                    binary.write_text(
                        f'#!/bin/sh\ntest "$*" = device-check || exit 2\n{check}\n'
                    )
                    binary.chmod(0o755)
                    prepared.unlink(missing_ok=True)
                    if refusal is None:
                        launcher._ensure_installed(selection(root))
                    else:
                        with self.assertRaises(launcher.LauncherError) as refused:
                            launcher._ensure_installed(selection(root))
                        self.assertEqual(str(refused.exception), refusal)
                    # Preparation, which downloads, runs only on a supported Mac.
                    self.assertEqual(prepared.exists(), refusal is None)

    def test_failed_download_never_executes_server(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
            mock.patch.object(launcher.socket, "socket"),
            mock.patch.object(
                launcher,
                "_ensure_installed",
                side_effect=launcher.LauncherError("download failed"),
            ),
            mock.patch.object(launcher.os, "execve") as execute,
            mock.patch("sys.stderr", io.StringIO()),
        ):
            self.assertEqual(launcher.main(["serve", "--model", MODEL_ID]), 1)
            with (Path(temporary) / "serve-8000.lock").open("a+") as released:
                fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute.assert_not_called()

    def test_metadata_write_failure_releases_lock_before_model_work(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            mock.patch.object(launcher, "RUNTIME_DIR", Path(temporary)),
            mock.patch.object(launcher.json, "dump", side_effect=OSError("disk full")),
            mock.patch.object(launcher, "_ensure_installed") as install,
            mock.patch.object(launcher.os, "execve") as execute,
            mock.patch("sys.stderr", io.StringIO()) as error,
        ):
            self.assertEqual(launcher.main(["serve", "--model", MODEL_ID]), 1)
            self.assertIn("disk full", error.getvalue())
            with (Path(temporary) / "serve-8000.lock").open("a+") as released:
                fcntl.flock(released, fcntl.LOCK_EX | fcntl.LOCK_NB)
        install.assert_not_called()
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
