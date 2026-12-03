"""The options `richengine serve` and the server share: each flag's check, help
and default, and how the launcher passes a value on to the server.

Standard library only, with the server modules that are too: the launcher
parses these options before .venv exists.
"""

import argparse
import copy
import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import images, origins, unix_socket
from .http_security import validate_api_key

REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
MAX_CONTEXT_TOKENS = 262144
DEFAULT_MAX_REQUEST_BYTES = 128 * 1024 * 1024
DEFAULT_QUEUE_SIZE = 32
# Where --persistent-cache keeps its files unless --cache-dir says otherwise.
DEFAULT_CACHE_DIR = Path.home() / "Library/Caches/RichEngine/prefix-cache"
ENGINE_METALLIBS = ("richengine.metallib", "richengine8.metallib")


def complete_engine_tree(binary: Path) -> bool:
    """Whether binary's sibling metallib lookup can satisfy both geometries."""
    return binary.is_file() and all(
        (binary.parent / metallib).is_file() for metallib in ENGINE_METALLIBS
    )


def width8_binary(binary: str | Path) -> Path | None:
    """The complete width-eight sibling for a source or packaged width4 binary."""
    path = Path(binary)
    candidates = []
    if path.parent.name == "w8":
        candidates.append(path)
    if path.parent.name == "engine":
        candidates.append(path.parent / "w8" / path.name)
    if path.parent.name == "build":
        candidates.append(path.parent.parent / "build-w8" / path.name)
    # A custom layout may still keep the release shape beside the binary.
    candidates.append(path.parent / "w8" / path.name)
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if complete_engine_tree(candidate):
            return candidate
    return None


_SIZE_UNITS = {
    unit + suffix: 1024**power
    for power, unit in enumerate(("K", "M", "G"), 1)
    for suffix in ("", "B", "IB")
}


def parse_max_context(value):
    """'auto' (None), or a token count; K is 1024 tokens."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    try:
        tokens = (
            int(normalized[:-1]) * 1024 if normalized.endswith("K") else int(normalized)
        )
    except ValueError:
        tokens = 0
    if not 1 <= tokens <= MAX_CONTEXT_TOKENS:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a token count up to 256K, such as 100K"
        )
    return tokens


def parse_max_memory(value):
    """'auto' (None), or a byte count with an optional K, M or G suffix."""
    normalized = value.strip().upper()
    if normalized == "AUTO":
        return None
    multiplier = 1
    for suffix in sorted(_SIZE_UNITS, key=len, reverse=True):
        if normalized.endswith(suffix):
            normalized, multiplier = normalized[: -len(suffix)], _SIZE_UNITS[suffix]
            break
    try:
        size = int(normalized) * multiplier
    except ValueError:
        size = 0
    if not 1 <= size <= 2**63 - 1:
        raise argparse.ArgumentTypeError(
            "must be 'auto' or a positive byte count such as 32G"
        )
    return size


def parse_max_cache_disk(value):
    if value.strip() == "0":
        return 0
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("use 0 to disable, or a size such as 5G")
    return size


def parse_cache_dir(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a directory")
    return Path(value).expanduser().absolute()


def parse_request_size(value):
    try:
        size = parse_max_memory(value)
    except argparse.ArgumentTypeError:
        size = None
    if size is None:
        raise argparse.ArgumentTypeError("must be a positive byte count such as 128M")
    return size


# The units a duration takes after its number; seconds without one.
_DURATION_UNITS = {"s": 1, "m": 60, "h": 3600}


def _duration_seconds(value):
    """A duration in seconds, written as seconds or with an s, m or h suffix;
    None unless positive and finite."""
    text = value.strip().lower()
    unit = _DURATION_UNITS.get(text[-1:])
    try:
        seconds = float(text[:-1]) * unit if unit else float(text)
    except ValueError:
        return None
    return seconds if math.isfinite(seconds) and seconds > 0 else None


def parse_request_timeout(value):
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be a positive duration such as 30m, 2h or 3600"
        )
    return seconds


def parse_idle_release(value):
    """--idle-release in seconds, math.inf for off."""
    if value.strip().lower() == "off":
        return math.inf
    if (seconds := _duration_seconds(value)) is None:
        raise argparse.ArgumentTypeError(
            "must be off or a positive duration such as 30m, 2h or 600"
        )
    return seconds


def idle_release_text(seconds):
    """--idle-release as the server's and the engine's command lines spell it."""
    return "off" if math.isinf(seconds) else str(seconds)


def parse_queue_size(value):
    try:
        size = int(value)
    except ValueError:
        size = 0
    if size <= 0:
        raise argparse.ArgumentTypeError(
            "must be a positive number of requests such as 32"
        )
    return size


def parse_decode_share(value):
    try:
        share = float(value)
    except ValueError:
        share = math.nan
    if not math.isfinite(share) or share < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative number such as 0.5")
    return share


def parse_max_image_pixels(value):
    try:
        pixels = int(value)
    except ValueError:
        pixels = 0
    if not images.MIN_PIXELS <= pixels <= images.MAX_PIXELS:
        raise argparse.ArgumentTypeError(
            f"must be between {images.MIN_PIXELS} and {images.MAX_PIXELS} pixels"
        )
    return pixels


def parse_served_model_name(value):
    if (
        not isinstance(value, str)
        or not value
        or any(not c.isprintable() or c.isspace() or c in "\\%?#" for c in value)
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise argparse.ArgumentTypeError(
            "model alias must be a non-empty name without whitespace or URL delimiters"
        )
    return value


def parse_allowed_origin(value):
    """An --allowed-origin value as the server compares Origin headers with it."""
    try:
        return origins.parse_allowed_origin(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _origin_text(origin):
    """A parsed --allowed-origin value as parse_allowed_origin reads it back."""
    if origin == origins.ANY_ORIGIN:
        return origin
    scheme, host, port = origin
    authority = f"[{host}]" if ":" in host else host
    return f"{scheme}://{authority}" + ("" if port is None else f":{port}")


def parse_api_key(value):
    try:
        return validate_api_key(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def parse_reasoning_effort(value):
    if value not in REASONING_EFFORTS:
        raise argparse.ArgumentTypeError(
            f"must be one of {', '.join(REASONING_EFFORTS)}"
        )
    return value


def parse_host(value):
    """An address to bind, which the bind checks, or unix:PATH with the path
    of a UNIX socket."""
    if unix_socket.path(value) == "":
        raise argparse.ArgumentTypeError(
            "unix: needs the socket's path, such as unix:/tmp/richengine.sock"
        )
    return value


def parse_chat_template_file(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("must name a Jinja chat template file")
    return Path(value).expanduser().absolute()


@dataclass(frozen=True)
class ServeOption:
    """An option of both commands, and how the launcher passes it on."""

    flag: str
    # add_argument's keywords, help included.
    options: dict
    # The environment variable that gives the default.
    environment: str | None = None
    # A secret reaches the server in its environment variable, never on its
    # command line, where other processes can read it.
    secret: bool = False
    # A parsed value as the server's command line spells it.
    text: Callable[[object], str] = str

    @property
    def dest(self):
        return self.flag.removeprefix("--").replace("-", "_")

    def default(self):
        if self.environment is not None:
            return os.environ.get(self.environment, self.options.get("default"))
        return self.options.get("default")


SERVE_OPTIONS = (
    ServeOption(
        "--host",
        dict(
            type=parse_host,
            default="127.0.0.1",
            help="HTTP bind address (default: 127.0.0.1; 0.0.0.0 for all IPv4 "
            "interfaces; unix:PATH for a UNIX socket); clients use an IP "
            "address, localhost or a name given with --allowed-host",
        ),
    ),
    ServeOption(
        "--served-model-name",
        dict(
            action="append",
            default=[],
            type=parse_served_model_name,
            help="additional API model name (repeatable); responses report the "
            "loaded model ID unless --announce-served-name",
        ),
    ),
    ServeOption(
        "--extra-model",
        dict(
            action="append",
            default=[],
            metavar="OWNER/REPO[:VARIANT]",
            help="additional installed model to serve alongside --model "
            "(repeatable); each resident gets its own engine process and is "
            "routed to by the request's model field",
        ),
    ),
    ServeOption(
        "--max-residents",
        dict(
            type=int,
            default=None,
            metavar="N",
            help="cap on concurrently resident models (default: 1 plus each "
            "--extra-model); POST /v1/models/load refuses past it",
        ),
    ),
    ServeOption(
        "--announce-served-name",
        dict(
            action="store_true",
            default=False,
            help="report the first --served-model-name in API responses and list "
            "it first in /v1/models; /status keeps the loaded model ID",
        ),
    ),
    ServeOption(
        "--reasoning-effort",
        dict(
            type=parse_reasoning_effort,
            metavar="EFFORT",
            help="effort of every Chat, Responses and Messages request, whatever "
            "the request asks: "
            + ", ".join(REASONING_EFFORTS[:-1])
            + f" or {REASONING_EFFORTS[-1]}; none turns thinking off (default: "
            "RICHENGINE_REASONING_EFFORT, else each request's own)",
        ),
        environment="RICHENGINE_REASONING_EFFORT",
    ),
    ServeOption(
        "--chat-template-file",
        dict(
            type=parse_chat_template_file,
            default=None,
            metavar="FILE",
            help="a Jinja chat template to render every request with, in place "
            "of the model's own; read once at startup (default: the model's)",
        ),
    ),
    ServeOption(
        "--default-reasoning-effort",
        dict(
            type=parse_reasoning_effort,
            metavar="{" + ",".join(REASONING_EFFORTS) + "}",
            help="Chat/Responses effort when unspecified (default: "
            "RICHENGINE_DEFAULT_REASONING_EFFORT or model template)",
        ),
        environment="RICHENGINE_DEFAULT_REASONING_EFFORT",
    ),
    ServeOption(
        "--cached-states",
        dict(
            choices=("int8", "exact"),
            default="int8",
            help="how cached recurrent states store: int8 codes and bf16 "
            "scales (default: int8, a third the bytes), or the running "
            "layout exactly",
        ),
    ),
    ServeOption(
        "--kv-format",
        dict(
            choices=("int8", "int4", "bf16", "fp8", "fp8e4m3"),
            default="int8",
            help="target KV cache storage (default: int8); int4 is smaller but noisier, bf16 uses more memory; fp8e4m3 is experimental",
        ),
    ),
    ServeOption(
        "--engine",
        dict(
            choices=("width4", "width8"),
            default="width4",
            metavar="WIDTH",
            help="decode engine ABI: width4 (default) or the opt-in width8 "
            "sibling; a missing width8 build falls back to width4 (default: "
            "RICHENGINE_ENGINE, else width4)",
        ),
        environment="RICHENGINE_ENGINE",
    ),
    ServeOption(
        "--weight-layout",
        dict(
            choices=("auto", "block", "affine"),
            default="auto",
            help="weight layout the engine prefers (default: auto, the "
            "engine's own choice — affine for MLX targets today); block asks "
            "for block-packed kernels and falls back to affine where a model "
            "has no block form; GGUF weights are always block",
        ),
    ),
    ServeOption(
        "--max-memory",
        dict(
            type=parse_max_memory,
            default=None,
            help="Metal budget ceiling, e.g. 28G (default: auto)",
        ),
    ),
    ServeOption(
        "--idle-release",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="time without a request before the engine unwires its memory and "
            "frees the weights: seconds, or with an s, m or h suffix, e.g. 30m "
            "(default: 10m); off keeps both",
        ),
        text=idle_release_text,
    ),
    ServeOption(
        "--max-cache-disk",
        dict(
            type=parse_max_cache_disk,
            default=0,
            help="SSD quota for cached KV pages and states, e.g. 5G (default: 0, "
            "disabled)",
        ),
    ),
    ServeOption(
        "--persistent-cache",
        dict(
            action="store_true",
            default=False,
            help="keep the SSD cache across restarts (needs --max-cache-disk)",
        ),
    ),
    ServeOption(
        "--cache-dir",
        dict(
            type=parse_cache_dir,
            default=None,
            metavar="DIRECTORY",
            help="where --persistent-cache keeps its files (default: "
            "~/Library/Caches/RichEngine/prefix-cache)",
        ),
    ),
    ServeOption(
        "--max-context",
        dict(
            type=parse_max_context,
            default=None,
            help="context token limit, up to 256K (K = 1024; default: auto within "
            "the memory budget)",
        ),
    ),
    ServeOption(
        "--decode-share",
        dict(
            type=parse_decode_share,
            default=None,
            help="decode time owed per unit of prefill time while other requests "
            "decode (default: 0.5; 0 alternates one command each)",
        ),
    ),
    ServeOption(
        "--canvas-profile",
        dict(
            choices=("paper", "balanced", "fast"),
            default="paper",
            metavar="PROFILE",
            help="DiffusionGemma canvas tuning bundle: 'paper' keeps the "
            "published schedule (48 steps, strict exits); 'balanced' enables "
            "drift exits at 75 percent settled and caps 32 steps; 'fast' "
            "uses 60 percent and 24 steps (default: paper)",
        ),
    ),
    ServeOption(
        "--specprefill",
        dict(
            action="store_true",
            default=False,
            help="enable experimental SpecPrefill prompt sparsification with "
            "--specprefill-draft-model; changes model inputs and outputs",
        ),
    ),
    ServeOption(
        "--specprefill-draft-model",
        dict(
            default=None,
            metavar="PATH_OR_REPO",
            help="MLX draft model used to score SpecPrefill token importance "
            "(required by --specprefill; default: RICHENGINE_SPECPREFILL_DRAFT_MODEL)",
        ),
        environment="RICHENGINE_SPECPREFILL_DRAFT_MODEL",
    ),
    ServeOption(
        "--specprefill-threshold",
        dict(
            type=int,
            default=8192,
            metavar="TOKENS",
            help="minimum uncached prompt length before SpecPrefill scores it "
            "(default: 8192)",
        ),
    ),
    ServeOption(
        "--specprefill-keep-pct",
        dict(
            type=float,
            default=0.2,
            metavar="FRACTION",
            help="share of scorable prompt chunks SpecPrefill keeps, 0-1 "
            "(default: 0.2; experimental, changes outputs)",
        ),
    ),
    ServeOption(
        "--moe-union",
        dict(
            type=int,
            default=0,
            metavar="EXPERTS",
            help="cap the routed experts one decode step may touch per MoE "
            "layer; the step's verify rows share the budget and routes past "
            "it are dropped (default: 0, every route kept; experimental, "
            "changes outputs)",
        ),
    ),
    ServeOption(
        "--allowed-host",
        dict(
            action="append",
            default=[],
            metavar="HOST",
            help="additional HTTP Host name to accept, e.g. mymac.local; does not "
            "change the bind address (repeatable)",
        ),
    ),
    ServeOption(
        "--allowed-origin",
        dict(
            action="append",
            default=[],
            type=parse_allowed_origin,
            metavar="ORIGIN",
            help="origin whose pages may call the API from a browser or webview, "
            "e.g. tauri://localhost; '*' for any (repeatable)",
        ),
        text=_origin_text,
    ),
    ServeOption(
        "--max-request-size",
        dict(
            type=parse_request_size,
            default=DEFAULT_MAX_REQUEST_BYTES,
            help="maximum HTTP request body size, e.g. 128M (default: 128M); "
            "shared input budget is max(512M, twice this limit)",
        ),
    ),
    ServeOption(
        "--max-image-pixels",
        dict(
            type=parse_max_image_pixels,
            default=images.MAX_PIXELS,
            help=f"maximum resized pixels per image, {images.MIN_PIXELS}–"
            f"{images.MAX_PIXELS} (default: {images.MAX_PIXELS}); bounds the "
            "vision scratch one image needs",
        ),
    ),
    ServeOption(
        "--request-timeout",
        dict(
            type=parse_request_timeout,
            default=None,
            metavar="DURATION",
            help="time before a queued or in-flight request expires with 504: "
            "seconds, or with an s, m or h suffix, e.g. 30m (default: none)",
        ),
    ),
    ServeOption(
        "--queue-size",
        dict(
            type=parse_queue_size,
            default=DEFAULT_QUEUE_SIZE,
            help="requests admitted at once, running or waiting; more get 503 "
            f"(default: {DEFAULT_QUEUE_SIZE})",
        ),
    ),
    ServeOption(
        "--api-key",
        dict(
            type=parse_api_key,
            help="API key (default: RICHENGINE_API_KEY environment variable)",
        ),
        environment="RICHENGINE_API_KEY",
        secret=True,
    ),
    ServeOption(
        "--disable-ane",
        dict(
            action="store_true",
            default=False,
            help="prefill on the GPU alone (default: a dense model's long "
            "prompts also use the Neural Engine when that is faster)",
        ),
    ),
    ServeOption(
        "--recalibrate-ane",
        dict(
            action="store_true",
            default=False,
            help="calibrate the Neural Engine's share of long prompts again at "
            "this start instead of taking the one this Mac kept",
        ),
    ),
    ServeOption(
        "--allow-idle-sleep",
        dict(
            action="store_true",
            default=False,
            help="let the Mac sleep automatically while requests run (default: it "
            "stays awake until they finish; the display may still sleep)",
        ),
    ),
    ServeOption(
        "--models-dir",
        dict(
            metavar="DIRECTORY",
            default=None,
            help="installed models directory for POST /v1/models/load "
            "(default: the RichEngine models cache)",
        ),
    ),
    ServeOption(
        "--unload-idle",
        dict(
            type=parse_idle_release,
            default=None,
            metavar="DURATION",
            help="unload the model after this long without a request, e.g. 30m "
            "(default: never; 'off' also disables)",
        ),
        text=idle_release_text,
    ),
    ServeOption(
        "--shared-prefix-state",
        dict(
            action=argparse.BooleanOptionalAction,
            default=True,
            help="keep a reusable state where requests' shared system prompt "
            "and tools end, so the next request with the same head resumes "
            "there (default: on; --no-shared-prefix-state disables)",
        ),
    ),
    ServeOption(
        "--branch-checkpoint-state",
        dict(
            action=argparse.BooleanOptionalAction,
            default=False,
            help="keep an evict-first checkpoint before the final user turn, "
            "so edited turns and sibling forks resume there (default: off; "
            "experimental)",
        ),
    ),
    ServeOption(
        "--no-webui",
        dict(action="store_true", default=False, help="disable the chat page"),
    ),
)


def add_serve_arguments(parser):
    """Add every shared option to `parser`. Defaults from the environment are
    read now, and checked like a value given on the command line; a list
    default is copied, so no parse returns the table's own list."""
    for option in SERVE_OPTIONS:
        parser.add_argument(
            option.flag, **{**option.options, "default": copy.copy(option.default())}
        )


def check_serve_arguments(parser, args):
    """The checks of the shared options that involve more than one."""
    # argparse validates command-line choices, but not a choice-taking default
    # read from the environment. Validate the engine selection explicitly.
    if getattr(args, "engine", "width4") not in ("width4", "width8"):
        parser.error("--engine (RICHENGINE_ENGINE) must be 'width4' or 'width8'")
    if args.recalibrate_ane and args.disable_ane:
        parser.error(
            "--recalibrate-ane needs the Neural Engine --disable-ane turns off"
        )
    if args.announce_served_name and not args.served_model_name:
        parser.error("--announce-served-name needs --served-model-name")
    if getattr(args, "specprefill", False):
        if not getattr(args, "specprefill_draft_model", None):
            parser.error("--specprefill needs --specprefill-draft-model")
        if getattr(args, "specprefill_threshold", 8192) < 1:
            parser.error("--specprefill-threshold must be positive")
        keep = getattr(args, "specprefill_keep_pct", 0.2)
        if not 0 < keep <= 1:
            parser.error("--specprefill-keep-pct must be in (0, 1]")
    if args.persistent_cache and not args.max_cache_disk:
        parser.error("--persistent-cache needs --max-cache-disk")
    if args.cache_dir is not None and not args.persistent_cache:
        parser.error("--cache-dir needs --persistent-cache")
    if args.reasoning_effort is not None and args.default_reasoning_effort is not None:
        parser.error(
            "--default-reasoning-effort (RICHENGINE_DEFAULT_REASONING_EFFORT) "
            "sets the effort of requests that set none, and --reasoning-effort "
            "(RICHENGINE_REASONING_EFFORT) leaves none: it sets every request's"
        )


def serve_argv(args):
    """The server's command line for the shared options `args` sets to other
    than their defaults; the server reads the defaults itself."""
    argv = []
    for option in SERVE_OPTIONS:
        value = getattr(args, option.dest)
        if option.secret or value == option.default():
            continue
        action = option.options.get("action")
        if action == "store_true":
            argv.append(option.flag)
        elif action == argparse.BooleanOptionalAction:
            argv.append(option.flag if value else f"--no-{option.flag[2:]}")
        elif action == "append":
            argv.extend(f"{option.flag}={option.text(item)}" for item in value)
        else:
            argv.append(f"{option.flag}={option.text(value)}")
    return argv


def serve_environment(args):
    """The environment the server reads the shared secrets from."""
    return {
        option.environment: getattr(args, option.dest)
        for option in SERVE_OPTIONS
        if option.secret and getattr(args, option.dest) is not None
    }
