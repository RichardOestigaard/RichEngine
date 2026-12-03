"""HTTP routes, protocol responses and serving-process startup."""

import argparse
import json
import os
import queue
import re
import secrets
import select
import shlex
import signal
import socket
import sys
import threading
import time
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from huggingface_hub.utils import validate_repo_id

from . import (
    audio,
    disk,
    installer,
    json_codec,
    judgments,
    reply_guards,
    serve_options,
    tuner,
    unix_socket,
)
from . import runtime as engine_runtime
from .api_shapes import (
    anthropic_response,
    anthropic_stop,
    anthropic_to_chat_body,
    anthropic_to_chat_prompt,
    anthropic_usage,
    completion_response,
    finish_reason,
    responses_item,
    responses_item_id,
    responses_output,
    responses_response,
    stream_chunk,
    text_completion_chunk,
    text_completion_response,
)
from .backend import CacheInfo, NativeResult, remaining_request_time
from .chat_templates import ChatTemplateError
from .diagnostics import accent, dim, log_unexpected, print_status
from .errors import APIError, ContextLengthError
from .http_security import (
    OriginRefused,
    authenticate,
    socket_hosts,
    validate_headers,
)
from .latency import LatencyMetrics, RequestLatency
from .metrics import prometheus_metrics, timings_dict, usage_dict
from .model_host import HostPool, ModelHost
from .origins import ANY_ORIGIN
from .output import (
    BlockSequencer,
    ReasoningSplitter,
    StreamingToolCallProjector,
    validate_response_content,
)
from .thermal import start as start_thermal_monitor
from .thermal import state as thermal_state
from .thinking import ThinkingKeyError

# Request bodies held at once, from upload through preparation and, for what
# a generation retains of them, until it ends, take at most max(this, twice
# --max-request-size) bytes, so two of the largest requests always fit.
DEFAULT_REQUEST_BODY_BUDGET = 512 * 1024 * 1024
HTTP_IO_TIMEOUT = 30.0
HTTP_UPLOAD_BYTES_PER_SECOND = 512 * 1024
# Native events wake a waiting request at once; this only bounds how late a
# client disconnect is noticed.
CLIENT_DISCONNECT_POLL = 0.1
# How long a connection refused unread may take its client to close.
REFUSED_LINGER_SECONDS = 2.0
SSE_KEEPALIVE_SECONDS = 2.0
ROOT = Path(__file__).parents[1]
CHAT_HTML = Path(__file__).with_name("chat.html").read_bytes()
# The chat page's brand mark, in its text colors, which the page shows too.
# Browsers, and other clients, ask for a site's icon at /favicon.ico.
FAVICON_SVG = Path(__file__).with_name("favicon.svg").read_bytes()
WEBUI_DIR = Path(__file__).with_name("webui")
# The single-page app `make webui` builds into server/webui/; without it "/"
# falls back to the classic chat page. index.html is read per request — a
# rebuild swaps the hashed asset names it references, and a cached copy
# would pin the previous bundle until the server restarts.
# The suffixes the bundle emits and the content type each is served as.
WEBUI_ASSET_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".map": "application/json",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".webmanifest": "application/manifest+json",
}
# The answer to a connection that gets no slot, or gives up its slot before
# its request is read. With no request path, no API dialect is known: a
# generic server error with its stable diagnostic code.
_CONNECTION_OVERLOADED_PAYLOAD = (
    b'{"error":{"type":"service_unavailable","code":"frontend_overloaded",'
    b'"message":"HTTP connection capacity is exhausted"}}'
)
CONNECTION_OVERLOADED_RESPONSE = (
    b"HTTP/1.1 503 Service Unavailable\r\n"
    b"Content-Type: application/json\r\nConnection: close\r\nRetry-After: 1\r\n"
    b"Content-Length: %d\r\n\r\n%s"
    % (len(_CONNECTION_OVERLOADED_PAYLOAD), _CONNECTION_OVERLOADED_PAYLOAD)
)


def _content_length(value):
    """A Content-Length value as a byte count; None when it is not a
    decimal count, or has more digits than int() converts."""
    if not value.isascii() or not value.isdigit():
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _normalize_path(raw_path):
    """Canonicalize a request target for route and header decisions.

    Strips any query string or fragment, percent-decodes, and resolves
    ``.`` and ``..`` segments so encoded or dotted spellings of a route
    are treated exactly like the route itself.
    """
    decoded = unquote(raw_path.partition("?")[0].partition("#")[0])
    if not decoded.startswith("/"):
        return decoded
    trailing = decoded.endswith("/") and len(decoded) > 1
    segments = []
    for segment in decoded.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if segments:
                segments.pop()
            continue
        segments.append(segment)
    normalized = "/" + "/".join(segments)
    if trailing and normalized != "/":
        normalized += "/"
    return normalized


@dataclass(slots=True)
class Collected:
    """A generation as FrontendHandler._collect gathered it."""

    reasoning: str
    content: str
    tool_calls: list
    result: NativeResult
    # The output ended inside its reasoning.
    reasoning_open: bool
    # The id of the call the token limit cut, whose arguments are
    # unfinished; None when it cut none.
    cut_call: str | None
    # Generated speech: the concatenated fp32 LE PCM of every AudioPcm
    # event, 24 kHz mono; empty when the turn emitted none.
    audio_pcm: bytes = b""


class FrontendHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    methods = "GET, HEAD, POST, DELETE, OPTIONS"

    def setup(self):
        self._response_started = False
        # What the response owes its request's origin, once the request has
        # passed validate_headers.
        self._allow_origin = None
        self._unread_body = 0
        self._last_sse_write = time.monotonic()
        super().setup()
        self.connection.settimeout(HTTP_IO_TIMEOUT)
        self._header_timer = threading.Timer(HTTP_IO_TIMEOUT, self._expire_headers)
        self._header_timer.daemon = True
        self._header_timer.start()

    def _expire_headers(self):
        self.server.connections.expire(self.connection)

    def finish(self):
        self._header_timer.cancel()
        if self._unread_body:
            self._discard_unread_body()
        super().finish()

    def _discard_unread_body(self):
        # Closing with request bytes unread resets the connection, and the
        # reset can destroy the response before a client still uploading
        # reads it. Half-close, then receive the rest of the upload on the
        # terms a body is read, waiting on the client as a connection with
        # no request yet does.
        self.server.connections.draining(self.connection)
        try:
            self.connection.shutdown(socket.SHUT_WR)
            while self._unread_body > 0:
                remaining = self._upload_deadline - time.monotonic()
                if remaining <= 0:
                    return
                self.connection.settimeout(min(remaining, HTTP_IO_TIMEOUT))
                chunk = self.rfile.read1(min(65536, self._unread_body))
                if not chunk:
                    return
                self._unread_body -= len(chunk)
        except OSError:
            pass

    def log_message(self, format, *args):
        pass

    def parse_request(self):
        try:
            parsed = super().parse_request()
        finally:
            self._header_timer.cancel()
        if not self.server.connections.serving(self.connection):
            self.close_connection = True
            return False
        if not parsed:
            return False
        if self.request_version not in {"HTTP/1.0", "HTTP/1.1"}:
            self.close_connection = True
            self.send_error(505, "HTTP version not supported")
            return False
        # The body still to come, which finish() receives if no handler
        # reads it before responding: its stated length or, without a valid
        # one, as much as the server accepts, in the time an upload gets,
        # counted from here.
        lengths = self.headers.get_all("Content-Length", [])
        length = _content_length(lengths[0]) if len(lengths) == 1 else None
        if length is not None:
            self._unread_body = length
        elif lengths or self.headers.get_all("Transfer-Encoding"):
            self._unread_body = self.server.max_request_bytes
        self._upload_deadline = time.monotonic() + self._upload_seconds(
            min(self._unread_body, self.server.max_request_bytes)
        )
        try:
            allowed_hosts = self.server.allowed_hosts | socket_hosts(
                self.connection.getsockname()
            )
            self._allow_origin = validate_headers(
                self.headers, allowed_hosts, self.server.allowed_origins
            )
            public = self.command == "OPTIONS" or (
                self.command in ("GET", "HEAD")
                and (
                    self.route
                    in (
                        "/",
                        "/index.html",
                        "/classic",
                        "/favicon.ico",
                        "/health",
                        "/ready",
                    )
                    # The page's scripts and styles load without the key too.
                    or self.route.startswith("/assets/")
                )
            )
            if not public:
                authenticate(self.headers, self.server.api_key)
        except APIError as error:
            if isinstance(error, OriginRefused):
                self.server.refused_origins.report(error.origin)
            self.close_connection = True
            self._safe_error(error, self.route.startswith("/v1/messages"), log=False)
            return False
        return True

    def send_error(self, code, message=None, explain=None):
        # The stdlib's send_error, which answers requests it cannot parse or
        # route and parse_request's 505, writes an HTML page. After a request
        # line it cannot parse, or HTTP/0.9's, request_version is HTTP/0.9,
        # and it writes that page with no status line or headers. Answer as
        # any other error, over HTTP/1.1.
        self.request_version = self.protocol_version
        self._safe_error(
            APIError(code, message or self.responses[code][0]),
            self.route.startswith("/v1/messages"),
            log=False,
        )

    @property
    def app(self):
        # The Frontend a request's dispatch captured: an in-flight request
        # keeps the model it was admitted under even after an unload swaps
        # the host's app out.
        captured = getattr(self, "_request_app", None)
        return captured if captured is not None else self.server.app

    def _require_app(self):
        app = self.app
        if app is None:
            raise APIError(503, "no model is loaded", "model_not_loaded")
        return app

    def _response_stores(self):
        """Every resident's response store, the resolved app's first: a
        response persists on the resident that served it, so lookups search
        the pool, not only the default app."""
        app = self.app
        host = self.server.host
        stores = [] if host is None else [
            candidate.response_store
            for candidate in host.apps()
            if candidate is not app
        ]
        if app is not None:
            stores.insert(0, app.response_store)
        return stores

    def _find_response(self, response_id):
        """The stored response under `response_id` on any resident."""
        for store in self._response_stores():
            stored = store.get(response_id)
            if stored is not None:
                return stored
        return None

    @property
    def route(self):
        """The request's path as routing, authentication and error dialects
        all read it; empty before a request line parses."""
        return _normalize_path(getattr(self, "path", ""))

    def end_headers(self):
        # A browser hands a page the response from another origin only when
        # the response names that origin, so every response to an admitted
        # origin does, errors and event streams too, and exposes the retry
        # and authentication hints, which CORS hides by default.
        if self._allow_origin is not None:
            self.send_header("Access-Control-Allow-Origin", self._allow_origin)
            if self._allow_origin != ANY_ORIGIN:
                self.send_header("Vary", "Origin")
            self.send_header(
                "Access-Control-Expose-Headers", "Retry-After, WWW-Authenticate"
            )
        super().end_headers()

    def _send(self, status, data, content_type, *, retry_after=False):
        self.send_response(status)
        if retry_after:
            self.send_header("Retry-After", "1")
        if status == 401:
            self.send_header("WWW-Authenticate", "Bearer")
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        route = self.route
        if (
            route == "/v1/systemone"
            or route == "/v1/models"
            or route.startswith("/v1/models/")
        ):
            self.send_header("x-typesafe-request-id", f"req_{secrets.token_hex(12)}")
        self._response_started = True
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, status, payload, *, retry_after=False):
        try:
            data = json_codec.encode(payload)
        except json_codec.JSONEncodingError as error:
            log_unexpected(error)
            self._error(
                APIError(500, "internal server error", "internal_server_error"),
                self.route.startswith("/v1/messages"),
            )
            return
        self._send(status, data, "application/json", retry_after=retry_after)

    def _error(self, error, anthropic=False, *, retry_after=False):
        error_type = error.protocol_type(anthropic)
        message = error.message
        if anthropic and isinstance(error, ContextLengthError):
            message = (
                f"prompt is too long: {error.input_tokens} tokens > "
                f"{error.maximum_input_tokens} maximum input tokens"
            )
            if error.image_tokens_only:
                message += " (image tokens alone; text not yet counted)"
        self._json(
            error.status,
            {"type": "error", "error": {"type": error_type, "message": message}}
            if anthropic
            else {
                "error": {
                    "message": error.message,
                    "type": error_type,
                    "param": None,
                    "code": error.code,
                }
            },
            retry_after=retry_after,
        )

    def _log_api_error(self, error):
        path = "".join(char if char.isprintable() else "?" for char in self.route)
        print_status(f"Error · {error.code} · {self.command} {path[:256]}", error=True)

    def _safe_error(self, error, anthropic=False, *, log=True):
        if self._response_started:
            return
        if log:
            self._log_api_error(error)
        try:
            self._error(error, anthropic, retry_after=error.retryable)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _upload_seconds(self, length):
        # Inactivity allowed at any point, plus the body at the upload rate.
        return HTTP_IO_TIMEOUT + length / HTTP_UPLOAD_BYTES_PER_SECOND

    def _read_json_body(self, deadline):
        if self.headers.get_all("Transfer-Encoding"):
            raise APIError(400, "transfer encoding is not supported")
        encodings = self.headers.get_all("Content-Encoding", [])
        if len(encodings) > 1 or (
            encodings and encodings[0].strip().lower() != "identity"
        ):
            raise APIError(415, "content encoding is not supported")
        content_types = self.headers.get_all("Content-Type", [])
        content_type = self.headers.get_content_type().lower()
        if len(content_types) != 1 or not (
            content_type == "application/json"
            or (
                content_type.startswith("application/")
                and content_type.endswith("+json")
            )
        ):
            raise APIError(415, "Content-Type must be application/json")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            raise APIError(400, "exactly one Content-Length header is required")
        length = _content_length(lengths[0])
        if length is None:
            raise APIError(400, "invalid Content-Length header")
        if length <= 0:
            raise APIError(400, "request body must not be empty")
        if length > self.server.max_request_bytes:
            raise APIError(
                413,
                f"request body is {length} bytes; limit is "
                f"{self.server.max_request_bytes} bytes (--max-request-size)",
                "request_too_large",
            )
        # Bound total upload time even when a client keeps the socket active.
        deadline = min(deadline, time.monotonic() + self._upload_seconds(length))
        self._body_reservation = RequestBodyReservation(
            self.server.request_bodies, length
        )
        payload = bytearray()
        try:
            while len(payload) < length:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError
                self.connection.settimeout(min(remaining, HTTP_IO_TIMEOUT))
                chunk = self.rfile.read1(min(65536, length - len(payload)))
                if not chunk:
                    raise APIError(400, "request body ended before Content-Length")
                payload.extend(chunk)
        finally:
            self._unread_body = length - len(payload)
            self.connection.settimeout(HTTP_IO_TIMEOUT)
        text = payload.decode(json.detect_encoding(payload), "surrogatepass")
        payload.clear()
        return json_codec.loads(text)

    def do_HEAD(self):
        self.do_GET()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Allow", self.methods)
        if (
            self._allow_origin is not None
            and "Access-Control-Request-Method" in self.headers
        ):
            # A browser's preflight, which asks what the request it holds back
            # may use: every method the server has and, as in vLLM, any header.
            self.send_header("Access-Control-Allow-Methods", self.methods)
            requested = self.headers.get("Access-Control-Request-Headers")
            if requested is not None and requested.isprintable():
                self.send_header("Access-Control-Allow-Headers", requested)
            self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def version_string(self):
        return "RichEngine"

    def do_GET(self):
        path = self.route
        if path in ("/", "/index.html", "/classic", "/favicon.ico"):
            if not self.server.webui:
                self._safe_error(APIError(404, "not found", "not_found"))
            elif path == "/favicon.ico":
                self._send(200, FAVICON_SVG, "image/svg+xml")
            elif path == "/classic":
                self._send(200, CHAT_HTML, "text/html; charset=utf-8")
            else:
                try:
                    index = (WEBUI_DIR / "index.html").read_bytes()
                except OSError:
                    index = CHAT_HTML
                self._send(200, index, "text/html; charset=utf-8")
            return
        if path.startswith("/assets/"):
            self._webui_asset(path)
            return
        if path == "/health":
            self._json(200, {"status": "ok"})
            return
        if path == "/ready":
            app = self.app
            ready = app is not None and app.backend.is_ready()
            host = self.server.host
            host_state = host.state if host is not None else None
            body = {
                "status": (
                    "ready"
                    if ready
                    else host_state
                    if host_state in ("loading", "unloaded")
                    else "unavailable"
                )
            }
            residents_ready = (
                getattr(host, "residents_ready", None) if host is not None else None
            )
            if residents_ready is not None:
                body["residents"] = residents_ready()
            self._json(200 if ready else 503, body, retry_after=not ready)
            return
        if path == "/status":
            self._json(200, self.server.status())
            return
        if path == "/metrics":
            self._send(
                200,
                prometheus_metrics(self.server.status()).encode(),
                "text/plain; version=0.0.4; charset=utf-8",
            )
            return
        if path == "/v1/disk":
            self._json(200, disk.stores(self.server.server_port))
            return
        response_match = re.fullmatch(r"/v1/responses/(resp_[A-Za-z0-9_]+)", path)
        if response_match:
            stores = self._response_stores()
            stored = None
            for store in stores:
                stored = store.get(response_match.group(1))
                if stored is not None:
                    break
            if stored is not None:
                self._json(200, stored.response)
            elif stores:
                self._safe_error(APIError(404, "response not found", "not_found_error"))
            else:
                self._safe_error(
                    APIError(503, "no model is loaded", "model_not_loaded")
                )
            return
        if path == "/v1/models/available":
            # Installed selections the load endpoint can serve; imported late,
            # like disk.py, so startup never touches the install package.
            from install import launcher

            try:
                installed = launcher._installed_details(self._models_root())
            except launcher.LauncherError as error:
                self._safe_error(APIError(500, str(error)))
                return
            host = self.server.host
            served = (
                {self.app.model}
                if self.app is not None and host is None
                else set() if host is None else set(host.models())
            )
            reload_pending = (
                host is not None
                and host.assembly_dir is not None
                and host.tuning_requires_reload()
            )
            for entry in installed:
                entry["serving"] = entry["model"] in served
                if reload_pending and entry["serving"]:
                    # A finished tune changed the env after this engine
                    # spawned; the winners sit unapplied until a reload.
                    entry["requires_reload"] = True
            self._json(
                200,
                {
                    "object": "list",
                    "data": installed,
                    "suggested": launcher._suggested_models(),
                },
            )
            return
        if path == "/v1/models/install":
            self._json(200, self._installer().status())
            return
        if path == "/v1/models/tune":
            self._json(200, self._tuner().status())
            return
        if path == "/v1/models" or path.startswith("/v1/models/"):
            host = self.server.host
            models = (
                [self.app]
                if self.app is not None and host is None
                else [] if host is None else host.apps()
            )
            models = [
                {
                    "id": name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "richengine",
                    "max_model_len": app.max_context,
                    "context_length": app.max_context,
                    "vision": app.vision,
                    "decision": app.decision_pathway,
                    "input_modalities": app.input_modalities,
                    "tool_dialect": (
                        app.serving_dialect.name
                        if app.serving_dialect is not None
                        else None
                    ),
                    **(
                        {"root": app.response_model}
                        if name != app.response_model
                        else {}
                    ),
                }
                for app in models
                for name in app.model_names
            ]
            if path == "/v1/models":
                # TypeSafe SDK compatibility: models.list() reads "models" entries.
                typed = [
                    {
                        "name": item["id"],
                        "description": "RichEngine resident model",
                        "release_date": "",
                    }
                    for item in models
                ]
                self._json(200, {"object": "list", "data": models, "models": typed})
            else:
                name = path.removeprefix("/v1/models/")
                model = next((item for item in models if item["id"] == name), None)
                if model is None:
                    self._safe_error(
                        APIError(404, "model not found", "model_not_found")
                    )
                else:
                    self._json(200, model)
            return
        self._safe_error(APIError(404, "not found", "not_found"))

    def _webui_asset(self, path):
        """One file of the built web app. _normalize_path already collapsed
        any traversal; the basename check is defense in depth."""
        name = path.rsplit("/", 1)[-1]
        content_type = WEBUI_ASSET_TYPES.get(Path(name).suffix)
        data = None
        if (
            self.server.webui
            and content_type is not None
            and re.fullmatch(r"[A-Za-z0-9._-]+", name)
        ):
            try:
                data = (WEBUI_DIR / "assets" / name).read_bytes()
            except OSError:
                pass
        if data is None:
            self._safe_error(APIError(404, "not found", "not_found"))
            return
        self._send(200, data, content_type)

    def do_DELETE(self):
        path = self.route
        response_match = re.fullmatch(r"/v1/responses/(resp_[A-Za-z0-9_]+)", path)
        if response_match is None:
            self._safe_error(APIError(404, "not found", "not_found"))
            return
        response_id = response_match.group(1)
        if not any(
            store.delete(response_id) for store in self._response_stores()
        ):
            self._safe_error(APIError(404, "response not found", "not_found_error"))
            return
        self._json(
            200,
            {"id": response_id, "object": "response", "deleted": True},
        )

    def do_POST(self):
        started_at = time.monotonic()
        job = None
        body = None
        self._body_reservation = None
        submitted = False
        path = self.route
        # A keep-alive connection reuses this handler; a captured app must
        # not outlive the request that captured it.
        self._request_app = None
        count_tokens = path == "/v1/messages/count_tokens"
        prompt_only = count_tokens or path in ("/tokenize", "/apply-template")
        anthropic = path == "/v1/messages" or count_tokens
        systemone = path == "/v1/systemone"
        completions = path == "/v1/completions"
        if path not in (
            "/v1/chat/completions",
            "/v1/completions",
            "/v1/responses",
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/tokenize",
            "/apply-template",
            "/v1/judgments",
            "/v1/systemone",
            "/v1/disk/wipe",
            "/v1/disk/dedupe",
            "/v1/disk/gc",
            "/v1/models/load",
            "/v1/models/unload",
            "/v1/models/uninstall",
            "/v1/models/install",
            "/v1/models/install/cancel",
            "/v1/models/tune",
            "/v1/models/tune/cancel",
            "/v1/tools/fetch",
            "/v1/tools/search",
            "/v1/corpus",
            "/v1/embeddings",
        ):
            self._safe_error(APIError(404, "not found", "not_found"))
            return
        if path == "/v1/embeddings":
            # The engine has no embedding head; an OpenAI-style 404, not a
            # fake vector.
            self._safe_error(
                APIError(404, "no embedding model is served", "model_not_found")
            )
            return
        if (
            path.startswith("/v1/disk/")
            or path.startswith("/v1/models/")
            or path == "/v1/tools/fetch"
            or path == "/v1/tools/search"
            or path == "/v1/corpus"
        ):
            # Control endpoints answer while the engine refuses, serves or is
            # unloaded: they hold no generation slot and no refusal gate
            # applies to them.
            self._control(path, started_at)
            return
        # From here the request is a model request; a None app means unloaded.
        app = self.app
        if app is None:
            self._safe_error(
                APIError(503, "no model is loaded", "model_not_loaded"), anthropic
            )
            return
        self._request_app = app
        refusal = None if prompt_only else app.backend.refusal()
        if refusal is not None:
            if systemone and refusal.status == 503:
                refusal = APIError(529, refusal.message, refusal.code)
            self._safe_error(refusal, anthropic, log=False)
            return
        # Hold one ingress slot through body parsing, preparation, and the
        # complete response. Slow uploads/readers cannot accumulate outside
        # the native pending limit, and control endpoints need no such slot.
        admission = self.server.token_counts if prompt_only else self.server.requests
        if not admission.acquire():
            self._safe_error(
                APIError(
                    529 if systemone else 503,
                    "frontend request capacity is exhausted",
                    "frontend_overloaded",
                ),
                anthropic,
            )
            return
        try:
            with self.app.latencies.measure("upload"):
                try:
                    body = self._read_json_body(started_at + self.app.request_timeout)
                except (ValueError, RecursionError):
                    # Text that is not JSON, or JSON nested deeper than the
                    # parser reads.
                    if systemone:
                        raise judgments.SystemOneError(
                            [judgments.detail([], "invalid JSON request body")]
                        ) from None
                    raise APIError(400, "invalid JSON request body") from None
            if not isinstance(body, dict):
                if systemone:
                    raise judgments.SystemOneError(
                        [judgments.detail([], "request body must be an object")]
                    )
                raise APIError(400, "request body must be an object")
            # Route to the resident the body's model names; a request naming
            # none lands on the decision resident for the decision endpoints,
            # else the default — unchanged single-model behavior either way.
            host = self.server.host
            if host is not None:
                resolved = host.app_for(
                    body.get("model"),
                    prefer_decision=systemone or path == "/v1/judgments",
                )
                if resolved is None:
                    raise APIError(
                        404, f"model {body['model']} not found", "model_not_found"
                    )
                if resolved is not app:
                    self._request_app = resolved
                    if not prompt_only:
                        refusal = resolved.backend.refusal()
                        if refusal is not None:
                            if systemone and refusal.status == 503:
                                refusal = APIError(
                                    529, refusal.message, refusal.code
                                )
                            self._safe_error(refusal, anthropic, log=False)
                            return
                if not prompt_only:
                    host.note_request(resolved)
            try:
                deadline = self.app.request_deadline(body, started_at)
            except APIError as error:
                if systemone:
                    raise judgments.SystemOneError(
                        [judgments.detail(["timeout"], error.message)]
                    ) from error
                raise
            if path == "/tokenize":
                self._json(200, self.app.tokenize(body, deadline=deadline))
                return
            if path == "/apply-template":
                self._json(
                    200, {"prompt": self.app.apply_template(body, deadline=deadline)}
                )
                return
            if count_tokens:
                tokens = self.app.count_tokens(
                    anthropic_to_chat_prompt(
                        body, thinking_resolver=self.app.thinking_codec.decode
                    ),
                    deadline=deadline,
                )
                self._json(200, {"input_tokens": tokens})
                return
            if path == "/v1/judgments":
                job, row = self.app.prepare_judgment(
                    body, deadline=deadline, disconnected=self._client_disconnected
                )
                remaining_request_time(deadline)
                if self._client_disconnected():
                    raise ConnectionResetError("client disconnected before submission")
                self.app.backend.submit(job)
                submitted = True
                self._judgment_complete(job, row)
                return
            if systemone:
                self._systemone(body, deadline)
                return
            responses = path == "/v1/responses"
            stream = body.get("stream", False)
            if stream is None and not anthropic:
                stream = False
            return_progress = body.get("return_progress", False)
            if not isinstance(return_progress, bool) or (
                return_progress and stream is not True
            ):
                raise APIError(
                    400, "return_progress requires stream: true and must be a boolean"
                )
            if anthropic:
                chat, thinking_display = anthropic_to_chat_body(
                    body, thinking_resolver=self.app.thinking_codec.decode
                )
                job = self.app.prepare(
                    chat,
                    deadline=deadline,
                    output_field="max_tokens",
                    clamp_output_budget=True,
                    thinking_display=thinking_display,
                )
                stream_options = None
            elif responses:
                job = self.app.prepare_responses(
                    body,
                    deadline=deadline,
                    reserve_input=self._body_reservation.grow,
                    find_response=self._find_response,
                )
                stream_options = None
            else:
                stream_options = body.get("stream_options")
                if stream_options is None:
                    stream_options = {}
                if (
                    not isinstance(stream, bool)
                    or not isinstance(stream_options, dict)
                    or not isinstance(stream_options.get("include_usage", False), bool)
                ):
                    raise APIError(400, "invalid streaming options")
                stream_options = {
                    "include_usage": stream_options.get("include_usage", False)
                }
                if completions:
                    job = self.app.prepare_completion(body, deadline=deadline)
                else:
                    job = self.app.prepare(body, deadline=deadline)
            body = None
            self._body_reservation.retain_for(job)
            self._body_reservation = None
            job.return_progress = return_progress
            job.latency = RequestLatency(self.app.latencies, started_at)
            cohort = self.app.expand(job)
            if len(cohort) > 1 and stream:
                raise APIError(400, "n values above 1 cannot be streamed")
            remaining_request_time(deadline)
            if self._client_disconnected():
                raise ConnectionResetError("client disconnected before submission")
            for sibling in cohort:
                self.app.backend.submit(sibling)
            submitted = True
            if anthropic and stream:
                self._anthropic_stream(job)
            elif anthropic:
                self._anthropic_complete(job)
            elif responses and stream:
                self._responses_stream(job)
            elif responses:
                self._responses_complete(job)
            elif stream:
                self._openai_stream(job, stream_options, chat=not completions)
            elif completions:
                self._text_completion(job)
            else:
                self._complete(job) if len(cohort) == 1 else self._complete_n(job)
        except judgments.SystemOneError as error:
            if submitted:
                self.app.backend.cancel(job)
            self._systemone_error(error)
        except (BrokenPipeError, ConnectionResetError):
            if submitted:
                self.app.backend.cancel(job)
        except TimeoutError:
            if submitted:
                self.app.backend.cancel(job)
            error = APIError(408, "HTTP I/O timed out", "request_timeout")
            self._safe_error(error, anthropic, log=not submitted)
        except APIError as error:
            if submitted:
                self.app.backend.cancel(job)
            if systemone and error.status == 503:
                error = APIError(529, error.message, error.code)
            # The native outcome was already logged; a server-side failure
            # after submission must still reach the console.
            self._safe_error(error, anthropic, log=not submitted or error.status >= 500)
        except Exception as error:
            if submitted:
                self.app.backend.cancel(job)
            log_unexpected(error)
            error = APIError(500, "internal server error", "internal_server_error")
            self._safe_error(error, anthropic, log=False)
        finally:
            body = None
            if self._body_reservation is not None:
                self._body_reservation.release()
                self._body_reservation = None
            admission.release()
            self.app.latencies.observe("http_request", time.monotonic() - started_at)

    def _control(self, path, started_at):
        """A disk or model request, dispatched with its own error and
        accounting path so it runs beside generation rather than inside its
        gates — even while no model is loaded."""
        try:
            app = self.app
            latencies = app.latencies if app is not None else self.server.latencies
            if self.headers.get("Content-Length") is None:
                body = {}
            else:
                with latencies.measure("upload"):
                    try:
                        body = self._read_json_body(
                            started_at
                            + (
                                app.request_timeout
                                if app is not None
                                else HTTP_IO_TIMEOUT
                            )
                        )
                    except (ValueError, RecursionError):
                        # Text that is not JSON, or JSON nested deeper than the
                        # parser reads.
                        raise APIError(400, "invalid JSON request body") from None
            if not isinstance(body, dict):
                raise APIError(400, "request body must be an object")
            if path == "/v1/tools/fetch":
                # Imported late, like install.paths: the endpoint is a web UI
                # tool, not part of every request's serving path.
                from . import webfetch

                self._json(200, webfetch.fetch(body.get("url")))
                return
            if path == "/v1/tools/search":
                from . import websearch

                self._json(
                    200,
                    websearch.search(
                        body.get("query"),
                        provider=body.get("provider", "bing"),
                        api_key=body.get("api_key", ""),
                        instance=body.get("instance", ""),
                        count=body.get("count", 8),
                    ),
                )
                return
            if path == "/v1/corpus":
                app = self._request_app or self.app
                if app is None or app.backend is None:
                    raise APIError(503, "no model is loaded", "model_not_found")
                self._json(200, app.corpus_push(body))
                return
            if path == "/v1/models/load":
                if self.server.host is None:
                    raise APIError(503, "this server cannot load models", "unsupported")
                self._model_load(body)
                return
            if path == "/v1/models/unload":
                if self.server.host is None:
                    raise APIError(
                        503, "this server cannot unload models", "unsupported"
                    )
                model = self.server.host.unload(
                    body.get("model"), force=body.get("force") is True
                )
                self._json(200, {"status": "unloaded", "model": model})
                return
            if path == "/v1/models/uninstall":
                selection = body.get("selection") or body.get("model")
                if not isinstance(selection, str) or not selection:
                    raise APIError(400, '"selection" must be a selection name string')
                if body.get("confirm") is not True:
                    raise APIError(
                        400, "confirmation required", "confirmation_required"
                    )
                host = self.server.host
                served = (
                    {self.app.model}
                    if self.app is not None and host is None
                    else set() if host is None else set(host.models())
                )
                self._json(
                    200,
                    disk.uninstall(self._models_root(), selection, served),
                )
                return
            if path == "/v1/disk/wipe":
                store = body.get("store")
                model = body.get("model")
                if not isinstance(store, str):
                    raise APIError(400, '"store" must be a string')
                if model is not None and not isinstance(model, str):
                    raise APIError(400, '"model" must be a string or null')
                if body.get("confirm") is not True:
                    raise APIError(
                        400, "confirmation required", "confirmation_required"
                    )
                self._json(200, disk.wipe(store, model, self.server.server_port))
                return
            if path == "/v1/disk/gc":
                apply = body.get("apply", False)
                if not isinstance(apply, bool):
                    raise APIError(400, '"apply" must be a boolean')
                if not apply:
                    self._json(200, disk.gc_plan(self._models_root()))
                    return
                if body.get("confirm") is not True:
                    raise APIError(
                        400, "confirmation required", "confirmation_required"
                    )
                if self._installer().status().get("running"):
                    # The download's partial files read as collectible
                    # incomplete entries; deleting them mid-install would
                    # corrupt it.
                    raise APIError(
                        409,
                        "an install is running; wait for it to finish",
                        "engine_busy",
                    )
                self._json(200, disk.gc_apply(self._models_root()))
                return
            if path == "/v1/models/install":
                model = body.get("model")
                if not isinstance(model, str) or not model:
                    raise APIError(400, '"model" must be a model ID string')
                revision = body.get("revision")
                draft_model = body.get("draft_model")
                language_only = body.get("language_only", False)
                thin = body.get("thin", False)
                if revision is not None and not isinstance(revision, str):
                    raise APIError(400, '"revision" must be a string or null')
                if draft_model is not None and not isinstance(draft_model, str):
                    raise APIError(400, '"draft_model" must be a string or null')
                if not isinstance(language_only, bool):
                    raise APIError(400, '"language_only" must be a boolean')
                if not isinstance(thin, bool):
                    raise APIError(400, '"thin" must be a boolean')
                if self._tuner().status().get("running"):
                    # The sweep's measurements would bake the install's
                    # engine noise into the tuning record — and the install
                    # could move the model out from under it.
                    raise APIError(
                        409,
                        "a tune is running; wait for it to finish",
                        "engine_busy",
                    )
                self._json(
                    200,
                    self._installer().start(
                        self._models_root(),
                        model,
                        revision=revision,
                        draft_model=draft_model,
                        language_only=language_only,
                        thin=thin,
                    ),
                )
                return
            if path == "/v1/models/install/cancel":
                cancelled = self._installer().cancel()
                self._json(200, {"status": "cancelled" if cancelled else "idle"})
                return
            if path == "/v1/models/tune":
                model = body.get("model")
                if not isinstance(model, str) or not model:
                    raise APIError(400, '"model" must be a model ID string')
                revision = body.get("revision")
                draft_model = body.get("draft_model")
                language_only = body.get("language_only", False)
                include_quality = body.get("include_quality", False)
                no_interaction = body.get("no_interaction_pass", False)
                agentic = body.get("agentic", False)
                allow_loaded = body.get("allow_loaded", False)
                mode = body.get("mode", "quick")
                selection = body.get("selection")
                interaction_pass = body.get("interaction_pass")
                if revision is not None and not isinstance(revision, str):
                    raise APIError(400, '"revision" must be a string or null')
                if draft_model is not None and not isinstance(draft_model, str):
                    raise APIError(400, '"draft_model" must be a string or null')
                if not isinstance(language_only, bool):
                    raise APIError(400, '"language_only" must be a boolean')
                if not isinstance(include_quality, bool):
                    raise APIError(400, '"include_quality" must be a boolean')
                if not isinstance(no_interaction, bool):
                    raise APIError(400, '"no_interaction_pass" must be a boolean')
                if not isinstance(agentic, bool):
                    raise APIError(400, '"agentic" must be a boolean')
                if not isinstance(allow_loaded, bool):
                    raise APIError(400, '"allow_loaded" must be a boolean')
                if not isinstance(mode, str) or mode not in ("quick", "complete"):
                    raise APIError(400, '"mode" must be "quick" or "complete"')
                if selection is not None and not isinstance(selection, str):
                    raise APIError(400, '"selection" must be a string or null')
                if interaction_pass is not None and not isinstance(
                    interaction_pass, bool
                ):
                    raise APIError(400, '"interaction_pass" must be a boolean or null')
                if interaction_pass is None and no_interaction:
                    interaction_pass = False
                if self._installer().status().get("running"):
                    # An install launches engines too; its noise would bake
                    # into the tuning record.
                    raise APIError(
                        409,
                        "an install is running; wait for it to finish",
                        "engine_busy",
                    )
                host = getattr(self.server, "host", None)
                self._json(
                    200,
                    self._tuner().start(
                        self._models_root(),
                        model,
                        revision=revision,
                        draft_model=draft_model,
                        language_only=language_only,
                        mode=mode,
                        selection=selection,
                        include_quality=include_quality,
                        interaction_pass=interaction_pass,
                        agentic=agentic,
                        allow_loaded=allow_loaded,
                        serving=self.app is not None
                        or getattr(host, "state", None) == "loading",
                    ),
                )
                return
            if path == "/v1/models/tune/cancel":
                cancelled = self._tuner().cancel()
                self._json(200, {"status": "cancelled" if cancelled else "idle"})
                return
            variants = body.get("variants", False)
            apply = body.get("apply", False)
            if not isinstance(variants, bool) or not isinstance(apply, bool):
                raise APIError(400, '"variants" and "apply" must be booleans')
            if apply and body.get("confirm") is not True:
                raise APIError(400, "confirmation required", "confirmation_required")
            self._json(200, disk.dedupe(variants, apply))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except TimeoutError:
            self._safe_error(APIError(408, "HTTP I/O timed out", "request_timeout"))
        except APIError as error:
            self._safe_error(error)
        except Exception as error:
            log_unexpected(error)
            self._safe_error(
                APIError(500, "internal server error", "internal_server_error"),
                log=False,
            )
        finally:
            if self._body_reservation is not None:
                self._body_reservation.release()
                self._body_reservation = None
            app = self.app
            (app.latencies if app is not None else self.server.latencies).observe(
                "http_request", time.monotonic() - started_at
            )

    def _installer(self):
        """The server's one install job runner, created on first use."""
        instance = getattr(self.server, "installer", None)
        if instance is None:
            instance = installer.Installer()
            self.server.installer = instance
        return instance

    def _tuner(self):
        """The server's one tune job runner, created on first use."""
        instance = getattr(self.server, "tuner", None)
        if instance is None:
            instance = tuner.Tuner()
            self.server.tuner = instance
        return instance

    def _models_root(self):
        """Where installs land and loads look: the host's --models-dir when
        the server hosts models, else the install package's default root."""
        host = getattr(self.server, "host", None)
        if host is not None:
            return host._models_root()
        try:
            from install import paths
        except ImportError:
            raise APIError(
                503, "this server cannot install models", "unsupported"
            ) from None
        return paths.models_root()[0]

    def _model_load(self, body):
        """POST /v1/models/load: swap the served model to an installed one."""
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise APIError(400, '"model" must be a model ID string')
        revision = body.get("revision")
        draft_model = body.get("draft_model")
        language_only = body.get("language_only", False)
        thin = body.get("thin", False)
        selection = body.get("selection")
        if revision is not None and not isinstance(revision, str):
            raise APIError(400, '"revision" must be a string or null')
        if draft_model is not None and not isinstance(draft_model, str):
            raise APIError(400, '"draft_model" must be a string or null')
        if not isinstance(language_only, bool):
            raise APIError(400, '"language_only" must be a boolean')
        if not isinstance(thin, bool):
            raise APIError(400, '"thin" must be a boolean')
        if selection is not None and not isinstance(selection, str):
            raise APIError(400, '"selection" must be a string or null')
        app = self.server.host.load(
            model,
            force=body.get("force") is True,
            revision=revision,
            draft_model=draft_model,
            language_only=language_only,
            thin=thin,
            selection=selection,
        )
        self._json(
            200,
            {
                "status": "loaded",
                "model": app.model,
                "context_length": app.max_context,
                "vision": app.vision,
                "input_modalities": app.input_modalities,
            },
        )

    def _await_done(self, job):
        """The result of a score job, which emits only start and done."""
        while (event := self._next_event(job))[0] != "done":
            pass
        return event[1]

    def _judgment_complete(self, job, row):
        result = self._await_done(job)
        self._json(200, self.app.judgment_response(row, job, result))

    def _systemone(self, body, deadline):
        active_job = None
        in_flight = deque()
        started = time.monotonic()
        forward_ms = 0.0
        try:
            entries = self.app.prepare_systemone(
                body, deadline=deadline, disconnected=self._client_disconnected
            )
            remaining_request_time(deadline)
            if self._client_disconnected():
                raise ConnectionResetError("client disconnected before submission")
            answers = {}
            input_tokens = 0
            # The questions share the state prefix, so keep up to the engine
            # bound in flight: the scheduler runs the shared prefill once
            # and the suffixes batch instead of serializing.
            window = max(
                1, getattr(self.app, "preparation_capacity", 4) or 4
            )
            # RICHENGINE_SYSTEMONE_WINDOW narrows the shared-prefix batch
            # width; the frontend parses it at load.
            window_cap = getattr(self.app, "systemone_window", 0) or 0
            if window_cap > 0:
                window = min(window, window_cap)
            pending = deque(entries)
            # A batching pathway's questions share the state prefix: one
            # wire frame submits them all, so the prefix crosses the socket
            # once and the engine schedules every suffix itself.
            if getattr(getattr(self.app, "pathway", None), "batches", False):
                batch = [entry for entry in pending if entry[2] is not None]
                for qid, spec, job in pending:
                    if job is None:
                        answers[qid] = self.app.systemone_answer(spec, None)
                pending = []
                if batch:
                    self.app.backend.submit_score_batch(
                        [job for _qid, _spec, job in batch]
                    )
                    in_flight.extend(batch)
            while pending or in_flight:
                while pending and len(in_flight) < window:
                    qid, spec, job = pending.popleft()
                    if job is None:
                        answers[qid] = self.app.systemone_answer(spec, None)
                        continue
                    self.app.backend.submit(job)
                    in_flight.append((qid, spec, job))
                if not in_flight:
                    break
                qid, spec, job = in_flight.popleft()
                active_job = job
                result = self._await_done(job)
                active_job = None
                input_tokens += result.prompt_tokens
                forward_ms = max(forward_ms, result.start_to_first_token_ms)
                answers[qid] = self.app.systemone_answer(
                    spec, list(result.option_logits)
                )
        except BaseException:
            for _qid, _spec, job in in_flight:
                self.app.backend.cancel(job)
            if active_job is not None:
                self.app.backend.cancel(active_job)
            raise
        self._json(
            200,
            {
                "model": self.app.response_model,
                "answers": answers,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                # A batch's forward is the slowest question's prefill; total
                # is handler wall across prepare and every question.
                "forward_seconds": forward_ms / 1000.0,
                "total_seconds": time.monotonic() - started,
                **self.app.systemone_metadata(),
            },
        )

    def _systemone_error(self, error):
        if self._response_started:
            return
        self._log_api_error(
            APIError(422, error.details[0]["msg"], "unprocessable_entity")
        )
        try:
            self._json(422, {"detail": error.details})
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def _next_event(self, job, on_idle=None, *, wait=True):
        while True:
            if self._client_disconnected():
                self.app.backend.cancel(job)
                raise ConnectionResetError
            remaining = job.deadline - time.monotonic()
            if remaining <= 0:
                self.app.backend.cancel(job)
                raise APIError(504, "request timed out", "request_timeout")
            try:
                if wait:
                    event = job.events.get(
                        timeout=min(remaining, CLIENT_DISCONNECT_POLL)
                    )
                else:
                    event = job.events.get(block=False)
            except queue.Empty:
                if not wait:
                    return None
                event = None
            # A queued failure takes precedence over a keepalive: until headers
            # are sent, the caller can still return its HTTP error status.
            if event is not None and event[0] == "error":
                raise event[1]
            if time.monotonic() >= job.deadline:
                continue
            # Native token activity can be buffered by the tool projector.
            # Measure silence on the HTTP stream across calls, not time spent
            # waiting for an empty native-event queue.
            if (
                on_idle is not None
                and time.monotonic() - self._last_sse_write >= SSE_KEEPALIVE_SECONDS
            ):
                on_idle()
            if event is not None:
                return event

    def _client_disconnected(self):
        # A poll object holds no descriptor: running out of descriptors
        # must not read as a disconnect. One poller per calling thread —
        # poll() allocates under the hood, so it is made once, not per
        # event — because the sibling lanes of an n > 1 completion gather
        # on parallel threads, and concurrent poll() on one poller raises.
        # Losing a race to create the storage costs one spare poller, never
        # a shared one: threading.local isolates every thread's slot.
        local = getattr(self, "_disconnect_local", None)
        if local is None:
            local = self._disconnect_local = threading.local()
        poller = getattr(local, "poller", None)
        if poller is None:
            poller = local.poller = select.poll()
            poller.register(self.connection, select.POLLIN)
        try:
            # The body is already consumed and every response closes the
            # connection. Drain unexpected trailing bytes so they cannot hide EOF.
            return bool(poller.poll(0)) and not self.connection.recv(
                65536, socket.MSG_DONTWAIT
            )
        except BlockingIOError:
            return False
        except ConnectionError:
            return True

    def _finalize_content(self, content, job, incomplete, projector):
        """The content and calls of the output, and the events the stream
        still owes. An answer without calls is validated against the response
        format unless it was cut. `content` is read only without tools: with
        tools, the projector holds the content."""
        if job.tool_policy is None:
            if not incomplete:
                validate_response_content(content, job.response_validator)
            return content, [], []
        content, tool_calls, events = projector.finish(incomplete)
        if not incomplete and not tool_calls:
            validate_response_content(content, job.response_validator)
        return content, tool_calls, events

    def _collect(
        self,
        job,
        *,
        on_start=None,
        on_text=None,
        on_tool_delta=None,
        on_idle=None,
        on_progress=None,
        on_audio=None,
    ):
        """Gather a generation until it is done. The callbacks receive the
        start, each piece of output, the idle waits and prompt progress:
        streams send them, and complete Messages and Responses gather the
        output into blocks.

        The reply guards (reply_guards) watch the committed tokens and the
        calls the projector closes: a token loop, a call repeated within
        the turn or too many calls stop the decode early, and a first call
        identical to the previous turn's is decoded again with a steering
        prefix and a banned-tool grammar, up to STEER_ATTEMPTS times."""
        callbacks = {
            "on_start": on_start,
            "on_text": on_text,
            "on_tool_delta": on_tool_delta,
            "on_idle": on_idle,
            "on_progress": on_progress,
            "on_audio": on_audio,
        }
        # An n > 1 request's siblings share their cancellation: one lane's
        # loop must not stop the others, so a cohort decodes unguarded.
        guard = None if getattr(job, "cohort", None) else reply_guards.ReplyGuard(job)
        while True:
            collected, stopped = self._collect_once(job, guard, callbacks)
            if guard is None:
                return collected
            job = self._guard_outcome(job, collected, stopped, guard, on_text)
            if job is None:
                return collected

    def _collect_once(self, job, guard, callbacks):
        """One decode of a turn: _collect's gathering loop for a single
        job, which the guards may stop early (the job is cancelled and its
        terminal is drained). Returns (the collected output, why the guard
        stopped it or None)."""
        on_start = callbacks["on_start"]
        on_text = callbacks["on_text"]
        on_tool_delta = callbacks["on_tool_delta"]
        on_idle = callbacks["on_idle"]
        on_progress = callbacks["on_progress"]
        on_audio = callbacks["on_audio"]
        policy = job.tool_policy
        dialect = getattr(policy, "dialect", None)
        splitter = ReasoningSplitter(
            job.thinking,
            job.may_call_tools,
            None if dialect is None else dialect.call_open + dialect.name_prefix,
            think_open=getattr(job, "think_open", "<think>"),
            think_end=getattr(job, "think_end", "</think>"),
        )
        # Output with tools is parsed as it arrives whether it streams or not.
        projector = (
            StreamingToolCallProjector(
                policy, job.public_id, job.response_validator is not None
            )
            if policy is not None
            else None
        )
        reasoning, content, result = [], [], None
        pcm = []
        stopped = None

        def flush_hold(upto):
            """Vet the closed calls before `upto` against the previous
            turn's, releasing a held call's buffered deltas once it is
            clean. False where one repeats the previous turn's call: its
            held deltas never reach the client."""
            while guard.vetted < upto and guard.vetted < len(projector.closed_calls):
                index = guard.vetted
                call = projector.closed_calls[index]
                guard.vetted += 1
                deltas = []
                if guard.hold == index:
                    deltas, guard.hold, guard.buffered = guard.buffered, None, []
                if reply_guards.call_key(call) in guard.prev:
                    guard.repeat_at = index
                    return False
                for delta in deltas:
                    on_tool_delta(delta)
            return True

        def tool_delta(delta):
            index = delta["index"]
            if guard is None:
                on_tool_delta(delta)
                return
            if guard.hold == index:
                guard.buffered.append(delta)
                return
            # A delta past the vetted calls means the call before it
            # closed: vet it before this call's deltas pass. A vet that
            # found a repeat drops the delta — the turn is ending.
            if index > guard.vetted and not flush_hold(index):
                return
            if index == guard.vetted and (
                delta.get("function", {}).get("name") in guard.prev_names
            ):
                # This call names a tool the previous turn called: it could
                # be a repeat, so it is held until it closes and compares.
                guard.hold = index
                guard.buffered.append(delta)
                return
            on_tool_delta(delta)

        def publish(events):
            if on_text is None:
                return
            for kind, value in events:
                if kind == "tool":
                    if on_tool_delta is not None:
                        tool_delta(value)
                else:
                    on_text(kind, value)

        def append(field, text):
            if field == "content" and projector is not None:
                publish(projector.put(text))
            else:
                (reasoning if field == "reasoning_content" else content).append(text)
                publish([(field, text)])

        if guard is not None:
            guard.begin_attempt()
            if guard.prefix:
                # The steering text the prompt was continued with: the
                # client and the reply see it as the model wrote it.
                field = "reasoning_content" if guard.prefix_reasoning else "content"
                append(field, guard.prefix)
                guard.prefix = None

        def consume(kind, value):
            nonlocal result, stopped
            if kind == "start" and (
                on_start is not None and (guard is None or guard.attempts == 0)
            ):
                on_start()
            elif kind == "text":
                for field, text in splitter.put(value):
                    if guard is not None and field == "content":
                        guard.text += text
                    append(field, text)
                if guard is not None and stopped is None:
                    stopped = self._guard_check(job, guard, projector, flush_hold)
                    if stopped is not None:
                        self.app.backend.cancel(job)
            elif kind == "progress" and on_progress is not None:
                on_progress(value)
            elif kind == "audio":
                pcm.append(value)
                if on_audio is not None:
                    on_audio(value)
            elif kind == "done":
                result = value

        while result is None:
            event = self._next_event(job, on_idle)
            with self._sse_batch():
                # Only the backlog present as this iteration starts joins its
                # write; arrivals while it is processed start the next one.
                qsize = getattr(job.events, "qsize", None)
                ready = qsize() if qsize is not None else 0
                while event is not None and result is None:
                    consume(*event)
                    if result is None:
                        if ready <= 0:
                            break
                        ready -= 1
                        event = self._next_event(job, on_idle, wait=False)
        for field, text in splitter.finish():
            if guard is not None and field == "content":
                guard.text += text
            append(field, text)
        cut_in_call = (
            projector is not None
            and projector.in_call
            and result.stop_sequence is not None
        )
        content_text, tool_calls, events = self._finalize_content(
            "".join(content), job, result.reason == "length" or cut_in_call, projector
        )
        if projector is not None and projector.rejections:
            self.app.rejected_calls.add(projector.rejections)
        publish(events)
        if guard is not None and stopped is None:
            stopped = self._guard_check(job, guard, projector, flush_hold)
        if (
            stopped is None
            and guard is not None
            and (repeat := reply_guards.first_repeat(tool_calls, guard.prev))
            is not None
        ):
            # As in the reference, the calls the reply ends with are
            # compared again: finish() may have closed one the loop did
            # not vet (a call the output ended inside, whose held deltas
            # never went out).
            guard.repeat_at = repeat
            stopped = "repeat"
        if (
            stopped is None
            and guard is not None
            and guard.hold is not None
            and guard.hold < len(tool_calls)
            and on_text is not None
            and on_tool_delta is not None
        ):
            # A call still open when the output ended was vetted clean
            # above (a repeat would have set repeat_at); the deltas it was
            # held for go out now.
            for delta in guard.buffered:
                on_tool_delta(delta)
            guard.hold, guard.buffered = None, []
        return (
            Collected(
                "".join(reasoning),
                content_text,
                tool_calls,
                result,
                splitter.reasoning,
                None if projector is None else projector.call_id,
                b"".join(pcm),
            ),
            stopped,
        )

    def _job_output_tokens(self, job):
        """The ids the job generated so far, as the backend's streamer
        records them; None where no state is registered for it (a test's
        job, or a detached one — the text-based checks still run)."""
        app = getattr(getattr(self, "server", None), "app", None)
        active = getattr(getattr(app, "backend", None), "active", None)
        state = active.get(getattr(job, "request_id", None)) if active else None
        return getattr(getattr(state, "streamer", None), "token_ids", None)

    def _guard_check(self, job, guard, projector, flush_hold):
        """The reason this decode should stop now, or None. Runs with every
        piece of output: the calls the projector has closed are vetted
        against the previous turn's first, then the loop guards read the
        tokens and text."""
        closed = () if projector is None else projector.closed_calls
        if not flush_hold(len(closed)):
            return "repeat"
        # The line-loop scan sees the text at most every 512 new
        # characters; it is O(the reply), not per event.
        text = None
        if len(guard.text) - guard.line_scan_at >= 512:
            guard.line_scan_at = len(guard.text)
            text = guard.text
        return reply_guards.detect(
            self._job_output_tokens(job),
            text,
            closed_calls=closed,
            # A reply that has opened a call reads as inside one for the
            # loop thresholds (a call's arguments repeat lines on purpose,
            # as the reference's in_call does once the opener appears).
            in_call=projector is not None
            and (
                projector.call_index > 0
                or projector.call_id is not None
                or projector.state not in ("content", "output", "json")
            ),
            tools=getattr(job, "may_call_tools", False),
            state=guard,
            key_cache=getattr(guard, "call_key_cache", None),
        )

    @staticmethod
    def _guard_end(collected, reason):
        """A guard-stopped turn reports the finish its cut means, not the
        cancellation that delivered it (a client reads "cancelled" as its
        own abort); finish_reason maps calls to "tool_calls" itself."""
        collected.result.reason = reason
        return None

    def _guard_outcome(self, job, collected, stopped, guard, on_text):
        """Apply the reason a guarded decode stopped: trim the calls the
        reply keeps and end the turn, or steer and resubmit. Returns the
        retried job, or None when `collected` is the reply."""
        calls = collected.tool_calls
        if stopped == "duplicate_call":
            # The reply keeps the calls up to the first one it repeated;
            # a repeated call's deltas went out, so the client sees what
            # the reply kept, not more.
            collected.tool_calls = reply_guards.dedupe(calls)
            return self._guard_end(collected, "stop")
        if stopped == "max_calls":
            collected.tool_calls = calls[: reply_guards.MAX_CALLS]
            return self._guard_end(collected, "stop")
        if stopped == "loop":
            # A reply cut by the loop guard without tools is cut short:
            # "length" says so; with tools the calls it made still count
            # as its end.
            reason = "stop" if getattr(job, "may_call_tools", False) else "length"
            return self._guard_end(collected, reason)
        if stopped == "loop_in_call":
            # The call the loop was inside is dropped, as the cut one's.
            collected.tool_calls = [
                call for call in calls if call["id"] != collected.cut_call
            ]
            return self._guard_end(collected, "length")
        if stopped != "repeat":
            return None
        repeat = guard.repeat_at
        policy = job.tool_policy
        if repeat is None or policy is None:
            return None
        if repeat > 0 or policy.required:
            # Calls already sent cannot be steered away from: the reply
            # keeps them, up to the first repeat — which a required choice
            # keeps too, as asked.
            collected.tool_calls = calls[:repeat] if repeat > 0 else calls
            return self._guard_end(collected, "stop")
        retry = (
            self._steer(job, collected, guard)
            if guard.attempts < reply_guards.STEER_ATTEMPTS
            else None
        )
        if retry is not None:
            guard.attempts += 1
            return retry
        # Still repeating after the steering attempts, or no other tool to
        # call: end the turn with a message instead of looping.
        stop = reply_guards.stop_text(calls[repeat:])
        if on_text is not None:
            on_text("content", "\n\n" + stop)
        collected.content = collected.content + "\n\n" + stop
        collected.tool_calls = []
        return self._guard_end(collected, "stop")

    def _steer(self, job, collected, guard):
        """The job that decodes this turn again after its first call
        repeated the previous turn's: the same prompt continued by the
        steering text, a grammar that calls at once and never a banned
        tool, and at most STEERED_MAX_TOKENS of output. Submits it and
        returns it; None where steering cannot apply and the turn ends
        with the stop text instead."""
        app = self.app
        if not hasattr(app, "ids") or getattr(app, "backend", None) is None:
            return None
        calls = collected.tool_calls
        if guard.attempts > 0:
            # The steered reply repeated too: this decode may not name the
            # tools whose call repeats, for this reply only (the next turn
            # offers them all again).
            guard.banned |= {
                call["function"]["name"]
                for call in calls
                if reply_guards.call_key(call) in guard.prev
            }
        policy = job.tool_policy
        remaining = [name for name in policy.schemas if name not in guard.banned]
        output_format = guard.attempts == 0 and (
            guard.schema is not None or guard.regex is not None
        )
        if not output_format and not remaining:
            return None
        prefix = "" if output_format else reply_guards.steer_text(calls, guard.prev)
        try:
            prefix_ids = (
                app._tokenize(prefix, add_special_tokens=False)["input_ids"]
                if prefix
                else []
            )
        except Exception:
            # Without the text the ban alone still steers: the call it
            # made is refused by the grammar, so it must call another.
            prefix, prefix_ids = "", []
        try:
            if output_format:
                # With a response format, the answer once a call's result
                # is in is the output itself (steering text would not be
                # the format's): the retry decodes the format instead.
                constraint = app._compile_constraint(
                    False, None, False, guard.schema, guard.regex, job.deadline
                )
            else:
                # A call right after the steering text (given room for
                # text, a small model writes a plan and no call, which a
                # client takes as the end of its task), to none of the
                # banned tools, without the think block a reply may open.
                steered = replace(
                    policy,
                    schemas={name: policy.schemas[name] for name in remaining},
                    strict=policy.strict - guard.banned,
                    required=True,
                )
                constraint = app._compile_constraint(
                    True, steered, False, None, None, job.deadline
                )
        except Exception:
            # The seam where a banned-tool grammar is optional: the
            # steering prefix alone still tells the model its call
            # repeated, and the turn cannot fail for a constraint.
            constraint = None
        try:
            retry = replace(
                job,
                request_id=next(app.ids),
                public_id=secrets.token_hex(16),
                prompt_tokens=[*job.prompt_tokens, *prefix_ids],
                max_new_tokens=min(job.max_new_tokens, reply_guards.STEERED_MAX_TOKENS),
                events=queue.Queue(),
                cancelled=threading.Event(),
                cache=CacheInfo(),
                constraint=constraint,
                # The steered grammar admits no think block, so the retry's
                # output is read as content and calls from the start.
                thinking=False,
                cohort=[],
            )
        except Exception:
            return None
        retry.prev_calls = guard.prev
        retry.reply_schema = guard.schema
        retry.reply_regex = guard.regex
        app.backend.submit(retry)
        guard.prefix = prefix
        # Inside the think block the prompt opened, the steering text is
        # reasoning; elsewhere it is content.
        guard.prefix_reasoning = bool(job.thinking)
        return retry

    def _message(self, job, collected):
        message = {
            "role": "assistant",
            "content": collected.content or None,
            "refusal": None,
        }
        if collected.reasoning:
            message["reasoning_content"] = collected.reasoning
        if collected.tool_calls:
            message["tool_calls"] = collected.tool_calls
        if collected.audio_pcm:
            import base64

            # The assembled speech as one base64 WAV (24 kHz mono s16le),
            # beside the content like OpenAI's audio-capable chat shape.
            message["audio"] = {
                "data": base64.b64encode(
                    audio.wav_s16le(audio.pcm_f32_to_s16le(collected.audio_pcm))
                ).decode(),
                "format": "wav",
                "sample_rate": audio.SPEECH_RATE,
            }
        return message

    def _complete(self, job):
        collected = self._collect(job)
        self._json(
            200,
            completion_response(
                self.app.response_model,
                job,
                collected.result,
                self._message(job, collected),
                bool(collected.tool_calls),
            ),
        )

    def _complete_n(self, job):
        """n > 1: one choice per sibling lane, submitted together so they
        decode packed. The prompt is billed once — later lanes' prefix reads
        are cache hits, not new tokens. Siblings gather on one thread each:
        every lane drains its own event queue as it fills instead of its
        events piling up behind the sibling the serial pass was on. The
        first failure cancels the cohort — backend.cancel covers every lane —
        the way the error escaping the serial pass did."""
        collected = [None] * len(job.cohort)
        failures = {}

        def collect(index, sibling):
            try:
                collected[index] = self._collect(sibling)
            except BaseException as error:
                failures[index] = error
                self.app.backend.cancel(sibling)

        threads = [
            threading.Thread(target=collect, args=(index, sibling), daemon=True)
            for index, sibling in enumerate(job.cohort)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if failures:
            # The lowest index that failed is the error the serial pass
            # would have raised first.
            raise failures[min(failures)]
        results = collected
        choices = []
        completions = 0
        for index, (sibling, collected) in enumerate(zip(job.cohort, results)):
            choices.append(
                {
                    "index": index,
                    "message": self._message(sibling, collected),
                    "logprobs": None,
                    "finish_reason": finish_reason(
                        collected.result, bool(collected.tool_calls)
                    ),
                }
            )
            completions += collected.result.completion_tokens
        result = results[0].result
        prompt_tokens = result.prompt_tokens
        self._json(
            200,
            {
                "id": f"chatcmpl-{job.public_id}",
                "object": "chat.completion",
                "created": job.created_at,
                "model": self.app.response_model,
                "choices": choices,
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completions,
                    "total_tokens": prompt_tokens + completions,
                    "prompt_tokens_details": {
                        "cached_tokens": result.cache.matched_tokens
                    },
                    "draft_tokens_details": {
                        "drafted_tokens": result.drafted_tokens,
                        "accepted_draft_tokens": result.accepted_draft_tokens,
                        "draft_acceptance_rate": (
                            result.accepted_draft_tokens / result.drafted_tokens
                            if result.drafted_tokens
                            else None
                        ),
                    },
                },
                "timings": timings_dict(result),
                "metadata": job.response_metadata or {},
            },
        )

    def _text_completion(self, job):
        collected = self._collect(job)
        self._json(
            200,
            text_completion_response(
                self.app.response_model, job, collected.result, collected.content
            ),
        )

    def _anthropic_complete(self, job):
        sequencer = BlockSequencer()
        collected = self._collect(
            job,
            on_text=sequencer.text,
            on_tool_delta=sequencer.tool,
        )
        result = collected.result
        blocks = sequencer.finish(result.reason == "length", collected.reasoning_open)
        if collected.cut_call is not None:
            # A complete message leaves out the call the token limit cut.
            blocks = [block for block in blocks if block.call_id != collected.cut_call]
        signature = (
            self.app.thinking_codec.encode(collected.reasoning)
            if collected.reasoning and job.thinking_display == "omitted"
            else ""
        )
        self._json(
            200,
            anthropic_response(
                self.app.response_model,
                job,
                blocks,
                result,
                collected.tool_calls,
                signature,
            ),
        )

    def _anthropic_stream(self, job):
        omitted = job.thinking_display == "omitted"

        def send(event, payload):
            self._event_sse(event, {"type": event, **payload})

        def start():
            # Cache accounting is known at native admission. Keep the socket
            # alive while queued, but do not publish guessed input usage.
            self._start_event_stream()
            send(
                "message_start",
                {
                    "message": {
                        "id": f"msg_{job.public_id}",
                        "type": "message",
                        "role": "assistant",
                        "model": self.app.response_model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": anthropic_usage(len(job.prompt_tokens), 0, job.cache),
                    }
                },
            )

        def keepalive():
            self._start_event_stream()
            send("ping", {})

        def open_block(index, block):
            if block.kind == "reasoning":
                content_block = {"type": "thinking", "thinking": "", "signature": ""}
            elif block.kind == "text":
                content_block = {"type": "text", "text": ""}
            else:
                content_block = {
                    "type": "tool_use",
                    "id": block.call_id,
                    "name": block.name,
                    "input": {},
                }
            send(
                "content_block_start", {"index": index, "content_block": content_block}
            )
            if block.kind == "reasoning" and omitted:
                send(
                    "content_block_delta",
                    {
                        "index": index,
                        "delta": {"type": "thinking_delta", "thinking": ""},
                    },
                )

        def block_delta(index, block, text):
            if block.kind == "reasoning":
                if omitted:
                    return
                delta = {"type": "thinking_delta", "thinking": text}
            elif block.kind == "text":
                delta = {"type": "text_delta", "text": text}
            else:
                delta = {"type": "input_json_delta", "partial_json": text}
            send("content_block_delta", {"index": index, "delta": delta})

        def close_block(index, block):
            if block.kind == "reasoning" and omitted:
                signature = self.app.thinking_codec.encode(block.text)
                send(
                    "content_block_delta",
                    {
                        "index": index,
                        "delta": {"type": "signature_delta", "signature": signature},
                    },
                )
            send("content_block_stop", {"index": index})

        sequencer = BlockSequencer(open_block, block_delta, close_block)

        def run():
            collected = self._collect(
                job,
                on_start=start,
                on_text=sequencer.text,
                on_tool_delta=sequencer.tool,
                on_idle=keepalive,
                on_progress=lambda progress: send(
                    "ping", {"prompt_progress": progress}
                ),
            )
            result = collected.result
            with self._sse_batch():
                sequencer.finish(result.reason == "length", collected.reasoning_open)
                send(
                    "message_delta",
                    {
                        "delta": {
                            "stop_reason": anthropic_stop(
                                result,
                                collected.tool_calls,
                                job.output_clamped_to_context,
                            ),
                            "stop_sequence": result.stop_sequence,
                        },
                        "usage": {"output_tokens": result.completion_tokens},
                    },
                )
                send("message_stop", {})

        def send_error(error):
            send(
                "error",
                {
                    "error": {
                        "type": error.protocol_type(True),
                        "message": error.message,
                    }
                },
            )

        self._guarded_stream(job, run, send_error)

    def _responses_complete(self, job):
        sequencer = BlockSequencer()
        collected = self._collect(
            job,
            on_text=sequencer.text,
            on_tool_delta=sequencer.tool,
        )
        result = collected.result
        incomplete = result.reason == "length"
        output = responses_output(
            job, sequencer.finish(incomplete, collected.reasoning_open)
        )
        response = responses_response(
            self.app.response_model,
            job,
            "incomplete" if incomplete else "completed",
            output,
            result=result,
        )
        self.app.persist_response(job, response, output)
        self._json(
            200,
            response,
        )

    def _start_event_stream(self):
        if self._response_started:
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self._response_started = True

    @contextmanager
    def _sse_batch(self):
        batch = getattr(self, "_sse_batch_frames", None)
        if batch is not None:
            yield
            return
        batch = self._sse_batch_frames = []
        try:
            yield
        finally:
            self._sse_batch_frames = None
            if batch:
                self.wfile.write(b"".join(batch))
                self.wfile.flush()
                self._last_sse_write = time.monotonic()

    def _write_sse(self, frame):
        batch = getattr(self, "_sse_batch_frames", None)
        if batch is not None:
            batch.append(frame)
        else:
            self.wfile.write(frame)
            self.wfile.flush()
        self._last_sse_write = time.monotonic()

    def _sse(self, payload):
        data = (
            payload.encode("utf-8")
            if isinstance(payload, str)
            else json_codec.encode(payload)
        )
        self._write_sse(b"data: " + data + b"\n\n")

    def _event_sse(self, event, payload):
        data = json_codec.encode(payload)
        self._write_sse(f"event: {event}\ndata: ".encode() + data + b"\n\n")

    def _sse_keepalive(self):
        # An empty line is traffic, so socket read timeouts and proxies do
        # not take a long prefill or resource wait for a dead connection, and
        # SSE readers skip it: an event ends with one, so a second dispatches
        # nothing. It was a ": keepalive" comment, which benchmark clients
        # that JSON-parse every non-empty line (InferenceX, vLLM's
        # benchmark_serving) failed on. Streams send it only where no data
        # event fits: the chat and text completion streams until the request
        # starts, the Responses stream once output has begun.
        self._start_event_stream()
        self._write_sse(b"\n")

    def _sse_error(self, error):
        with self._sse_batch():
            self._sse(
                {
                    "error": {
                        "message": error.message,
                        "type": error.protocol_type(),
                        "param": None,
                        "code": error.code,
                    }
                }
            )
            self._sse("[DONE]")

    def _guarded_stream(self, job, run, send_error):
        try:
            run()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.app.backend.cancel(job)
        except APIError as error:
            self.app.backend.cancel(job)
            if not self._response_started:
                raise
            if error.status >= 500:
                self._log_api_error(error)
            try:
                send_error(error)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
        except Exception as error:
            self.app.backend.cancel(job)
            if not self._response_started:
                raise
            log_unexpected(error)
            try:
                send_error(
                    APIError(500, "internal server error", "internal_server_error")
                )
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass

    def _responses_stream(self, job):
        output, sequence = [], 0

        def send(event, **payload):
            nonlocal sequence
            self._event_sse(
                event, {"type": event, "sequence_number": sequence, **payload}
            )
            sequence += 1

        def begin():
            if self._response_started:
                return
            self._start_event_stream()
            send(
                "response.created",
                response=responses_response(
                    self.app.response_model, job, "in_progress", []
                ),
            )
            send(
                "response.in_progress",
                response=responses_response(
                    self.app.response_model, job, "in_progress", []
                ),
            )

        def open_item(index, block):
            item = responses_item(job, block, index)
            send("response.output_item.added", output_index=index, item=item)
            if block.kind == "reasoning":
                send(
                    "response.reasoning_summary_part.added",
                    item_id=item["id"],
                    output_index=index,
                    summary_index=0,
                    part={"type": "summary_text", "text": ""},
                )
            elif block.kind == "text":
                send(
                    "response.content_part.added",
                    item_id=item["id"],
                    output_index=index,
                    content_index=0,
                    part={"type": "output_text", "text": "", "annotations": []},
                )

        def item_delta(index, block, text):
            if block.kind == "tool":
                event, extra = "response.function_call_arguments.delta", {}
            elif block.kind == "reasoning":
                event, extra = (
                    "response.reasoning_summary_text.delta",
                    {"summary_index": 0},
                )
            else:
                event, extra = (
                    "response.output_text.delta",
                    {"content_index": 0, "logprobs": []},
                )
            send(
                event,
                item_id=responses_item_id(job, block.kind, index),
                output_index=index,
                delta=text,
                **extra,
            )

        def close_item(index, block):
            item = responses_item(job, block, index)
            if block.kind == "tool":
                send(
                    "response.function_call_arguments.done",
                    item_id=item["id"],
                    output_index=index,
                    name=item["name"],
                    arguments=item["arguments"],
                )
            elif block.kind == "reasoning":
                part = {"type": "summary_text", "text": block.text}
                send(
                    "response.reasoning_summary_text.done",
                    item_id=item["id"],
                    output_index=index,
                    summary_index=0,
                    text=block.text,
                )
                payload = {
                    "item_id": item["id"],
                    "output_index": index,
                    "summary_index": 0,
                    "part": part,
                }
                if block.status == "incomplete":
                    payload["status"] = "incomplete"
                send("response.reasoning_summary_part.done", **payload)
            else:
                part = item["content"][0]
                send(
                    "response.output_text.done",
                    item_id=item["id"],
                    output_index=index,
                    content_index=0,
                    text=part["text"],
                    logprobs=[],
                )
                send(
                    "response.content_part.done",
                    item_id=item["id"],
                    output_index=index,
                    content_index=0,
                    part=part,
                )
            send("response.output_item.done", output_index=index, item=item)
            output.append(item)

        sequencer = BlockSequencer(open_item, item_delta, close_item)

        def keepalive():
            begin()
            if not sequencer.blocks:
                send(
                    "response.in_progress",
                    response=responses_response(
                        self.app.response_model, job, "in_progress", []
                    ),
                )
            else:
                # The data event that adds nothing, response.in_progress,
                # carries a snapshot of the response, which would replace the
                # output streamed so far. An empty line keeps the stream alive
                # instead, though clients that time out on missing data events
                # ignore it.
                self._sse_keepalive()

        def run():
            collected = self._collect(
                job,
                on_start=begin,
                on_text=sequencer.text,
                on_tool_delta=sequencer.tool,
                on_idle=keepalive,
                on_progress=lambda progress: send(
                    "response.in_progress",
                    response=responses_response(
                        self.app.response_model, job, "in_progress", []
                    ),
                    prompt_progress=progress,
                ),
            )
            result = collected.result
            incomplete = result.reason == "length"
            with self._sse_batch():
                sequencer.finish(incomplete, collected.reasoning_open)
            status = "incomplete" if incomplete else "completed"
            response = responses_response(
                self.app.response_model, job, status, output, result=result
            )
            self.app.persist_response(job, response, output)
            send(
                f"response.{status}",
                response=response,
            )

        def send_error(error):
            send(
                "response.failed",
                response=responses_response(
                    self.app.response_model,
                    job,
                    "failed",
                    output,
                    error={
                        "type": error.protocol_type(),
                        "code": error.code,
                        "message": error.message,
                    },
                ),
            )

        self._guarded_stream(job, run, send_error)

    def _openai_stream(self, job, stream_options, *, chat):
        """A Chat or text completion stream; text completions have no tools."""
        chunk = partial(
            stream_chunk if chat else text_completion_chunk,
            self.app.response_model,
            job.public_id,
            job.created_at,
        )
        empty = {} if chat else ""
        started = False

        def payload(field, text):
            return {field: text} if chat else text

        def start():
            nonlocal started
            started = True
            self._start_event_stream()
            if chat:
                self._sse(chunk({"role": "assistant", "content": ""}))

        def keepalive():
            # After the start, a chunk that adds nothing: tool arguments of
            # arrays and objects are buffered until complete, which can take
            # minutes, and clients that time out on missing data events
            # ignore SSE comments.
            if started:
                self._sse(chunk(empty))
            else:
                self._sse_keepalive()

        def audio_delta(pcm):
            # One codec frame's PCM, base64 16-bit LE at 24 kHz mono, as a
            # delta field on the ordinary completion chunk — the shape
            # OpenAI-realtime-style clients recognize under delta.audio.
            import base64

            self._sse(
                chunk(
                    {
                        "audio": {
                            "data": base64.b64encode(
                                audio.pcm_f32_to_s16le(pcm)
                            ).decode(),
                            "format": "pcm_s16le",
                            "sample_rate": audio.SPEECH_RATE,
                        }
                    }
                )
            )

        def run():
            collected = self._collect(
                job,
                on_start=start,
                on_text=lambda field, text: self._sse(chunk(payload(field, text))),
                on_tool_delta=lambda delta: self._sse(chunk({"tool_calls": [delta]})),
                on_idle=keepalive,
                on_progress=lambda progress: self._sse(
                    chunk(empty) | {"prompt_progress": progress}
                ),
                on_audio=audio_delta,
            )
            result = collected.result
            with self._sse_batch():
                self._sse(
                    chunk(
                        empty,
                        finish_reason(result, collected.tool_calls),
                        timings=timings_dict(result),
                    )
                )
                if stream_options.get("include_usage"):
                    self._sse(
                        chunk(
                            empty, usage=usage_dict(result, job), metrics=result.metrics
                        )
                    )
                self._sse("[DONE]")

        self._guarded_stream(job, run, self._sse_error)


class HttpAdmission:
    """Nonwaiting capacity gate, in request counts or input bytes."""

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError("HTTP admission capacity must be a positive integer")
        self.capacity = capacity
        self.active = 0
        # Input finalizers can run during a stats snapshot on this thread.
        self.lock = threading.RLock()

    def acquire(self, amount=1):
        with self.lock:
            if self.active + amount > self.capacity:
                return False
            self.active += amount
            return True

    def release(self, amount=1):
        with self.lock:
            if amount > self.active:
                raise RuntimeError("HTTP admission slot released without acquisition")
            self.active -= amount

    def stats(self):
        with self.lock:
            return {"active": self.active, "capacity": self.capacity}


def _refuse_connection(connection):
    """Send CONNECTION_OVERLOADED_RESPONSE without waiting: the server has
    read no request from the connection and written it no response, so the
    response fits in its send buffer."""
    try:
        connection.send(CONNECTION_OVERLOADED_RESPONSE, socket.MSG_DONTWAIT)
    except OSError:
        pass


def _has_input(connection):
    """Whether `connection` holds input its thread has yet to read, such as
    a request that arrived before its thread ran."""
    # A poll object holds no descriptor.
    poller = select.poll()
    poller.register(connection, select.POLLIN)
    return bool(poller.poll(0))


class LingeringCloser:
    """Closes connections answered without reading their requests.

    Closing a connection with request bytes unread resets it, and the reset
    can destroy the answer before the client reads it. Each connection given
    here is half-closed instead; one thread reads and drops what its client
    still sends, and closes it once the client has closed or `linger`
    seconds after its answer. At most `capacity` wait at once; any beyond
    them are closed at once.
    """

    # How soon the thread first reads a connection that arrives while it
    # waits on others.
    TICK = 0.05

    def __init__(self, capacity, linger):
        self.capacity = capacity
        self.linger = linger
        self.changed = threading.Condition()
        self.arrivals = []
        self.held = 0
        self.stopped = False
        self.thread = threading.Thread(
            target=self._run, name="lingering close", daemon=True
        )
        self.thread.start()

    def close(self, connection):
        try:
            connection.shutdown(socket.SHUT_WR)
            connection.setblocking(False)
        except OSError:
            connection.close()
            return
        with self.changed:
            if self.stopped or self.held >= self.capacity:
                connection.close()
                return
            self.held += 1
            self.arrivals.append((connection, time.monotonic() + self.linger))
            self.changed.notify()

    def stop(self):
        """Close every waiting connection and end the thread."""
        with self.changed:
            self.stopped = True
            self.changed.notify()
        self.thread.join()

    def _run(self):
        # A poll object holds no descriptor.
        poller = select.poll()
        waiting = {}
        while True:
            with self.changed:
                while not (waiting or self.arrivals or self.stopped):
                    self.changed.wait()
                arrivals, self.arrivals = self.arrivals, []
                stopped = self.stopped
            for connection, deadline in arrivals:
                poller.register(connection, select.POLLIN)
                waiting[connection.fileno()] = connection, deadline
            if not stopped:
                for descriptor, _ in poller.poll(self.TICK * 1000):
                    connection, _ = waiting[descriptor]
                    try:
                        if connection.recv(65536):
                            continue
                    except BlockingIOError:
                        continue
                    except OSError:
                        pass
                    waiting[descriptor] = connection, 0.0
            now = time.monotonic()
            done = [
                descriptor
                for descriptor, (_, deadline) in waiting.items()
                if stopped or deadline <= now
            ]
            for descriptor in done:
                poller.unregister(descriptor)
                waiting.pop(descriptor)[0].close()
            with self.changed:
                self.held -= len(done)
            if stopped:
                return


class ConnectionSlots:
    """The connections the server gives a thread, at most `capacity`.

    One that waits for its request with nothing yet to read, or drains an
    upload refused unread, gives its slot to a new connection when no slot
    is free, the longest waiting first, so stalled connections, however
    many and from however many addresses, cannot keep others out. One whose
    request has arrived keeps its slot, although its thread may not have
    run yet: when every slot has a request, arrived or in progress, the new
    connection is refused. One that gives way still awaiting its request
    gets the 503 of a connection refused at the accept, as its request may
    be on its way. One draining a refused upload already has its response.
    """

    # What a connection with a slot is doing.
    AWAITING_REQUEST = "awaiting request"
    SERVING = "serving"
    DRAINING = "draining"

    def __init__(self, capacity):
        self.capacity = capacity
        # Each connection with a slot, mapped to what it is doing; those that
        # wait on their client in the order they began to.
        self.holders = {}
        self.lock = threading.Lock()
        self.idle = threading.Event()
        self.idle.set()

    def admit(self, connection):
        """Give `connection` a slot, awaiting its request; False when every
        slot has a request, arrived or in progress."""
        with self.lock:
            if len(self.holders) >= self.capacity:
                waiting = next(
                    (
                        held
                        for held, state in self.holders.items()
                        if state == self.DRAINING
                        or (state == self.AWAITING_REQUEST and not _has_input(held))
                    ),
                    None,
                )
                if waiting is None:
                    return False
                if self.holders[waiting] == self.AWAITING_REQUEST:
                    _refuse_connection(waiting)
                self._close(waiting)
            self.holders[connection] = self.AWAITING_REQUEST
            self.idle.clear()
            return True

    def expire(self, connection):
        """Close `connection`, and free its slot, if it still awaits its
        request."""
        with self.lock:
            if self.holders.get(connection) == self.AWAITING_REQUEST:
                self._close(connection)

    def _close(self, connection):
        # Under the lock, which a connection's release takes before the
        # connection is closed, so the descriptor is still its own. Its
        # thread sees the end of input; it has lost its slot, so a request
        # whose headers the shutdown cut short is not served.
        del self.holders[connection]
        try:
            connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def serving(self, connection):
        """Mark the request on `connection` in progress; False once the
        connection has lost its slot."""
        with self.lock:
            if connection not in self.holders:
                return False
            self.holders[connection] = self.SERVING
            return True

    def draining(self, connection):
        """`connection`, answered, drains an upload refused unread: it waits
        on its client again, last in line."""
        with self.lock:
            if self.holders.pop(connection, None) is not None:
                self.holders[connection] = self.DRAINING

    def release(self, connection):
        """Give back the slot of `connection`, if it still has one, before
        the connection is closed."""
        with self.lock:
            self.holders.pop(connection, None)
            if not self.holders:
                self.idle.set()

    def stats(self):
        with self.lock:
            return {"active": len(self.holders), "capacity": self.capacity}


class ConnectionWorkers:
    """The fixed set of threads serving admitted connections.

    Accepting a connection enqueues it rather than creating a thread, so a
    burst costs queue entries while the pool stays at `workers` threads. The
    pool is sized to the connection capacity: every connection holding a
    slot has a worker to take it, and one still awaiting its request frees
    its slot — and so the pool — as ConnectionSlots.admit evicts it.
    """

    def __init__(self, workers, serve):
        self.jobs = queue.Queue()
        # The lock keeps a submit from landing behind the stop sentinels.
        self.lock = threading.Lock()
        self.stopped = False
        self.threads = [
            threading.Thread(
                target=self._run,
                args=(serve,),
                name=f"connection worker {index}",
                daemon=True,
            )
            for index in range(workers)
        ]
        for thread in self.threads:
            thread.start()

    def submit(self, request, client_address):
        """Queue `request` for a worker; False once the pool has stopped."""
        with self.lock:
            if self.stopped:
                return False
            self.jobs.put((request, client_address))
            return True

    def _run(self, serve):
        while (job := self.jobs.get()) is not None:
            serve(*job)

    def stop(self):
        """End the workers once their queued connections are served."""
        with self.lock:
            self.stopped = True
            for _ in self.threads:
                self.jobs.put(None)


class RequestBodyReservation:
    """Account input bytes until preparation and any retained input are released."""

    def __init__(self, admission, size):
        if not admission.acquire(size):
            raise APIError(
                503,
                "request body capacity is exhausted; retry shortly",
                "frontend_overloaded",
            )
        self.admission = admission
        self.size = size

    def release(self):
        self.admission.release(self.size)
        self.size = 0

    def grow(self, size):
        if not self.admission.acquire(size):
            raise APIError(
                503,
                "retained input capacity is exhausted; retry shortly",
                "frontend_overloaded",
            )
        self.size += size

    def retain_for(self, job):
        # Generation retains schemas and, for Responses, conversation history.
        # Text/image prompts have otherwise become tokens and prepared pixels.
        policy = job.tool_policy
        retained = (
            job.response_history_items,
            job.response_format,
            job.response_tools,
            policy.schemas if policy else None,
            policy.namespaces if policy else None,
            job.stop_sequences,
        )
        retained = [value for value in retained if value]
        size = json_codec.encoded_size(retained) if retained else 0
        if size > self.size:
            self.grow(size - self.size)
        else:
            self.admission.release(self.size - size)
        self.size = size
        if size:
            weakref.finalize(job, self.release)


class RefusedOriginLog:
    """Prints each origin the server refuses, once. Its browser hides the 403
    from the page, which sees a network error, so the operator learns here
    which --allowed-origin would admit it. Any client can send any origin, so
    past LIMIT origins no more are printed, and the flag value is quoted for a
    shell."""

    LIMIT = 32

    def __init__(self):
        self.lock = threading.Lock()
        # The origins printed, and the first one past LIMIT.
        self.origins = set()

    def report(self, origin):
        # Printing under the lock keeps the closing line last.
        with self.lock:
            if origin in self.origins or len(self.origins) > self.LIMIT:
                return
            self.origins.add(origin)
            if len(self.origins) > self.LIMIT:
                print_status("Refused · further Origins are not logged", error=True)
                return
            # Visible ASCII, as parse_origin admits, but of any length.
            shown = origin[:256]
            print_status(
                f"Refused · Origin {shown} · {dim('restart with')} "
                f"{accent(f'--allowed-origin {shlex.quote(shown)}')} "
                f"{dim('to accept it')}",
                error=True,
            )


class FrontendServer(ThreadingHTTPServer):
    allow_reuse_address = True
    # Connections the kernel holds until the accept loop takes them. A burst
    # beyond this queue is reset by the kernel, unseen by the server, so ask
    # for as many as uvicorn does; the kernel caps it (128 on macOS).
    # Queued connections take no thread or descriptor.
    request_queue_size = 2048
    # Keep control/catalog capacity separate from generation capacity.
    # Neither gate allocates workers in advance.
    control_connection_capacity = 64
    # Connections refused at the accept that wait at once, on one thread,
    # for their clients to close.
    refused_connection_capacity = 64

    def __init__(
        self,
        address,
        app,
        bind_and_activate=True,
        request_capacity=serve_options.DEFAULT_QUEUE_SIZE,
        allowed_hosts=(),
        api_key=None,
        webui=True,
        max_request_bytes=serve_options.DEFAULT_MAX_REQUEST_BYTES,
        allowed_origins=(),
    ):
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes <= 0
        ):
            raise ValueError("max_request_bytes must be a positive integer")
        self.max_request_bytes = max_request_bytes
        self.request_bodies = HttpAdmission(
            max(DEFAULT_REQUEST_BODY_BUDGET, 2 * max_request_bytes)
        )
        self.api_key = api_key
        self.webui = webui
        path = unix_socket.path(address[0])
        if path is not None:
            self.address_family = socket.AF_UNIX
            address = path
        # A UNIX socket's hold on its path, from its bind until it closes.
        self._claim = None
        self._claim_lock = threading.Lock()
        self.allowed_hosts = {
            host.lower().rstrip(".")
            for host in (
                *allowed_hosts,
                *socket_hosts(address),
                "localhost",
                "127.0.0.1",
                "::1",
            )
            if host not in ("0.0.0.0", "::")
        }
        # As serve_options.parse_allowed_origin returns them.
        self.allowed_origins = frozenset(allowed_origins)
        self.refused_origins = RefusedOriginLog()
        self.instance_id = secrets.token_hex(12)
        self.started_at = time.time()
        self.requests = HttpAdmission(request_capacity)
        self.token_counts = HttpAdmission(request_capacity)
        self.connections = ConnectionSlots(
            request_capacity + self.control_connection_capacity
        )
        self.refused = LingeringCloser(
            self.refused_connection_capacity, REFUSED_LINGER_SECONDS
        )
        # The pool covers every slot: an admitted connection never waits on
        # a worker held by another.
        self.workers = ConnectionWorkers(
            self.connections.capacity, self.process_request_thread
        )
        start_thermal_monitor()
        # Latency accounting for control requests when no model is loaded;
        # while one is, they land on the app's own metrics as before.
        self.latencies = LatencyMetrics()
        # A ModelHost owns the served stack once set; before that, the
        # constructor's app stands in (the test harness passes one directly).
        self.host = None
        super().__init__(address, FrontendHandler, bind_and_activate)
        self._app = app

    @property
    def app(self):
        host = self.host
        return host.app if host is not None else self._app

    def status(self):
        app = self.app
        status = (
            app.status()
            if app is not None
            else {
                "latency": self.latencies.snapshot(),
            }
        )
        if self.host is not None:
            status["model_state"] = self.host.state
            if self.host.error:
                status["model_error"] = self.host.error
            if self.host.tuning_requires_reload():
                status["model_requires_reload"] = True
            residents_status = getattr(self.host, "residents_status", None)
            if residents_status is not None:
                status["residents"] = residents_status()
            pool_status = getattr(self.host, "pool_status", None)
            if pool_status is not None:
                status["pool"] = pool_status()
        status["instance"] = {
            "id": self.instance_id,
            "pid": os.getpid(),
            "model": app.model if app is not None else None,
            "assembly_dir": (
                str(self.host.assembly_dir)
                if self.host is not None and self.host.assembly_dir is not None
                else None
            ),
            "host": self.listen_address,
            "port": self.server_port,
            "started_at": self.started_at,
            "thermal_state": thermal_state(),
        }
        weights = status.get("weights")
        weight_layout = (weights or {}).get("layout") or getattr(
            self.host, "weight_layout", None
        )
        if weight_layout is not None:
            status["weight_layout"] = weight_layout
        status["http"] = {
            "requests": self.requests.stats(),
            "request_body_bytes": self.request_bodies.stats(),
            "max_request_bytes": self.max_request_bytes,
            "token_counts": self.token_counts.stats(),
            "connections": self.connections.stats(),
        }
        return status

    @property
    def listen_address(self):
        """Where it listens, as --host names it: the address it bound, or a
        UNIX socket's unix:PATH."""
        if self.address_family == socket.AF_UNIX:
            return unix_socket.PREFIX + self.server_address
        return self.server_address[0]

    def server_bind(self):
        if self.address_family != socket.AF_UNIX:
            return super().server_bind()
        self._claim = unix_socket.Claim(self.server_address)
        self._claim.bind(self.socket)
        # A UNIX socket has no port, which /status reports as none.
        self.server_port = None

    def process_request(self, request, client_address):
        if not self.connections.admit(request):
            # Do not create a thread or block the accept loop to reject an
            # excess socket.
            _refuse_connection(request)
            self.refused.close(request)
            return
        # A fixed worker serves the connection; the accept loop spawns no
        # thread for it.
        if not self.workers.submit(request, client_address):
            self.connections.release(request)
            request.close()

    def shutdown_request(self, request):
        self.connections.release(request)
        super().shutdown_request(request)

    def stop_accepting(self):
        """Close the listener now, leaving admitted connections to finish."""
        with self._claim_lock:
            claim = self._claim
            self._claim = None
        # socket.close is idempotent; server_close may follow a graceful stop.
        self.socket.close()
        if claim is not None:
            claim.close()

    def server_close(self):
        self.stop_accepting()
        super().server_close()
        self.refused.stop()
        self.connections.idle.wait(min(2.0, HTTP_IO_TIMEOUT))
        self.workers.stop()

    def handle_error(self, request, client_address):
        error = sys.exc_info()[1]
        if isinstance(error, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _parse_model_id(value):
    repo_id, separator, variant = value.partition(":")
    if repo_id.count("/") != 1:
        raise argparse.ArgumentTypeError(
            "use a full Hugging Face repository ID: owner/repo[:variant]"
        )
    try:
        validate_repo_id(repo_id)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    if separator and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", variant):
        raise argparse.ArgumentTypeError(
            "model variant must be a short name such as UD-Q4_K_M"
        )
    return value


def _parse_shutdown_timeout(value):
    try:
        seconds = float(value)
    except ValueError:
        seconds = -1.0
    if not 0 <= seconds < float("inf"):
        raise argparse.ArgumentTypeError(
            "must be a non-negative shutdown grace period in seconds"
        )
    return seconds


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "assembly_dir",
        metavar="MODEL_DIRECTORY",
        nargs="?",
        help="installed model directory holding target/ and draft/; omit to "
        "start unloaded and load a model over the API",
    )
    parser.add_argument("--tokenizer")
    parser.add_argument("--model", type=_parse_model_id, metavar="OWNER/REPO")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--shutdown-timeout",
        type=_parse_shutdown_timeout,
        default=0.0,
        metavar="SECONDS",
        help="grace period for started requests after the first stop signal; "
        "0 aborts them immediately (default: 0)",
    )
    parser.add_argument("--binary", default=str(ROOT / "build" / "richengine"))
    serve_options.add_serve_arguments(parser)
    args = parser.parse_args(argv)
    serve_options.check_serve_arguments(parser, args)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be in [0, 65535]")
    if args.model is None:
        if args.assembly_dir is not None:
            parser.error("MODEL_DIRECTORY requires --model")
    else:
        if args.assembly_dir is None:
            parser.error("--model requires MODEL_DIRECTORY")
        if args.tokenizer is None:
            parser.error("--model requires --tokenizer")
    return args


def _interrupt(_signum, _frame):
    raise KeyboardInterrupt


def _more_files():
    """Open files for more connections than launchd's default of 256 (each
    client a socket; agents hold several): past it, new clients were reset.
    The limit is raised only, never lowered."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = 10240 if hard == resource.RLIM_INFINITY else min(10240, hard)
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, ValueError, OSError):
        pass


def main():
    args = parse_args()
    _more_files()
    server = None
    host = None
    interrupted = False
    serving = False
    # A server started in the background from a non-interactive shell inherits
    # SIGINT as ignored and Python then leaves it alone; install both stop
    # signals explicitly so scripts and supervisors can interrupt it.
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)

    # A second stop signal during shutdown is the forced path: SIGKILL live
    # engines, then leave without waiting for the rest of cleanup. The closure
    # reads host late, while the resident is assigned below.
    def _kill_engines():
        for resident in getattr(host, "hosts", [host]):
            runtime = getattr(resident, "runtime", None)
            if runtime is not None:
                runtime.kill()

    def _force_exit(signum, _frame):
        _kill_engines()
        os._exit(128 + signum)

    try:
        # The launcher blocks both across its exec: one sent while this module
        # imported arrives here and ends the startup cleanly.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGINT, signal.SIGTERM))
        # Bind before loading the tokenizer or model so duplicates fail early.
        # Activate only after the runtime is ready, keeping a partially started
        # service from receiving requests.
        server = FrontendServer(
            (args.host, args.port),
            None,
            bind_and_activate=False,
            request_capacity=args.queue_size,
            allowed_hosts=args.allowed_host,
            api_key=args.api_key,
            webui=not args.no_webui,
            max_request_bytes=args.max_request_size,
            allowed_origins=args.allowed_origin,
        )
        server.server_bind()
        if ANY_ORIGIN in args.allowed_origin and args.api_key is None:
            print_status(
                f"Warning · {accent('--allowed-origin')} '*' without "
                f"{accent('--api-key')} lets every web page open in a "
                "browser that reaches this server use it",
                error=True,
            )
        host = HostPool(
            args,
            max(
                getattr(args, "max_residents", None) or 0,
                1 + len(getattr(args, "extra_model", None) or ()),
            ),
            default_host=ModelHost(args),
        )
        server.host = host
        host.load_initial()
        server.server_activate()
        address = (
            server.listen_address
            if server.address_family == socket.AF_UNIX
            else f"http://{args.host}:{server.server_port}"
        )
        app = host.app
        if app is None:
            print_status(
                f"Ready · {accent(address)} · "
                + dim("no model — load one over /v1/models/load")
            )
        else:
            context = (
                f"{app.max_context // 1024}K"
                if app.max_context % 1024 == 0
                else f"{app.max_context:,}"
            )
            mode = "" if app.vision else " · language only"
            print_status(
                f"Ready · {accent(args.model)} · {dim(f'context {context}{mode}')}"
                f" · {accent(address)}"
            )
        if sys.stdout.isatty():
            print_status(
                f"Next · {dim(f'open {address} or connect an agent:')} "
                + accent("richengine opencode / claude / codex / hermes / pi")
            )
        serving = True
        server.serve_forever()
    except (
        engine_runtime.EngineRuntimeError,
        ThinkingKeyError,
        ChatTemplateError,
    ) as error:
        print_status(f"Error · {error}", error=True)
        raise SystemExit(1) from None
    except OSError as error:
        print_status(f"Error · unable to start HTTP server: {error}", error=True)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        interrupted = True
        # Close the reentry window before cleanup proper: another stop signal
        # from here on is forced, not a second graceful interrupt.
        signal.signal(signal.SIGTERM, _force_exit)
        signal.signal(signal.SIGINT, _force_exit)
    finally:
        # main owns this process. The first stop signal has already unwound
        # serving; a second one during the drain or engine cleanup is the
        # forced path and leaves at once, after SIGKILLing live engines.
        signal.signal(signal.SIGTERM, _force_exit)
        signal.signal(signal.SIGINT, _force_exit)
        try:
            if server is not None and serving:
                server.stop_accepting()
            if host is not None:
                try:
                    timeout = getattr(args, "shutdown_timeout", 0.0)
                    if interrupted and serving and timeout > 0:
                        print_status(f"Stopping · {dim('draining active requests')}")
                        host.drain(timeout)
                finally:
                    if host.backend is not None:
                        print_status(f"Stopping · {dim('releasing engine resources')}")
                    host.close()
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if server is not None:
                server.server_close()


if __name__ == "__main__":
    main()
