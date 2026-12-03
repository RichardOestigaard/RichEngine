"""Native request submission, cancellation, recovery and completion ownership."""

import collections
import copy
import functools
import os
import queue
import threading
import time
from array import array
from dataclasses import dataclass, field

from tokenizers.decoders import DecodeStream

from . import json_codec
from . import protocol as wire
from . import runtime as engine_runtime
from .constraints import DeferredConstraint, DfaConstraint, TokenConstraint
from .diagnostics import log_unexpected, print_status
from .errors import APIError, ConstraintError
from .latency import RequestLatency
from .metrics import metrics_dict
from .output import hold_partial
from .tool_schema import (
    CALL_OPEN,
    THINK_END_TOKEN_ID,
    TOOL_CALL_OPEN_TOKEN_ID,
    ToolPolicy,
)

# A failure counts toward a crash loop unless its engine served this long.
CRASH_LOOP_WINDOW_SECONDS = 60.0
# Consecutive such failures, failed relaunches included, that stop relaunching.
CRASH_LOOP_LIMIT = 3
# The n-th consecutive relaunch waits RESTART_BACKOFF_SECONDS * 2**(n-2); the
# first waits 0.
RESTART_BACKOFF_SECONDS = 5.0


# Control requests use a short live probe and explicitly label stale snapshots.
STATUS_REFRESH_TIMEOUT_SECONDS = 0.05
STATUS_BACKGROUND_TIMEOUT_SECONDS = 30.0

# Engine outcomes whose message the engine words from its own limits and
# counts, never from a request: the client gets it as it is, and the console
# prints it beside the code.
_ENGINE_RESOURCE_CODES = frozenset(
    {"capacity_exhausted", "kv_disk_quota", "kv_write_budget", "resource_timeout"}
)

# RICHENGINE_TRACE_TOKENS=/path.jsonl records every completed request's prompt
# and output token ids (plus sampling and linkage fields) for offline replay —
# the n-gram/spec-decoding corpus analysis in dev/benchmarks/ngram_replay.py.
# Off without the variable.
TRACE_TOKENS_PATH = os.environ.get("RICHENGINE_TRACE_TOKENS")
_trace_tokens_lock = threading.Lock()

# RICHENGINE_NGRAM_HINT=1 marks requests likely to reuse earlier traffic —
# a session continuation (Responses API previous_response_id or a new
# prompt extending a recent one) or a prompt whose closing tokens already
# occur in a recent output — with the wire flag the cross-request n-gram
# corpus consults (RICHENGINE_NGRAM_CORPUS=2). Off without the variable;
# the rings it reads stay populated either way since trace consumers may
# want them.
NGRAM_HINT = os.environ.get("RICHENGINE_NGRAM_HINT", "1") != "0"
# How many recent requests the hint checks, how far into the prompt tail
# the corpus probe looks, and the most output bytes that ring may hold.
_NGRAM_HINT_RING = 64
_NGRAM_SUFFIX_PROBE = 16
_NGRAM_HINT_OUTPUT_BYTES = 256 * 1024


def _pack_tokens(tokens):
    """Token ids as the little-endian uint32 stream the hint probes search;
    b"" where they cannot pack — a hint miss, never an error."""
    try:
        return array("I", tokens).tobytes()
    except (OverflowError, TypeError, ValueError):
        return b""


def _pack_prompt_tokens(prefix_tokens, prompt_tokens):
    """Combined packed prompt bytes, falling back to independently packed
    streams when either token sequence cannot pack."""
    if not prefix_tokens:
        return _pack_tokens(prompt_tokens)
    if not prompt_tokens:
        return _pack_tokens(prefix_tokens)
    try:
        # array()'s sequence fast path beats extending token lists item by
        # item; extending an already packed array stays in C.
        packed = array("I", prefix_tokens)
        packed.extend(array("I", prompt_tokens))
        return packed.tobytes()
    except (OverflowError, TypeError, ValueError):
        return _pack_tokens(prefix_tokens) + _pack_tokens(prompt_tokens)


def _job_prompt_bytes(job):
    """The job's immutable packed prompt snapshot, packed at most once."""
    packed = job.ngram_prompt_bytes
    if packed is None:
        packed = _pack_prompt_tokens(job.prefix_tokens, job.prompt_tokens)
        job.ngram_prompt_bytes = packed
    return packed


def trace_tokens(job, streamer, result, error):
    if TRACE_TOKENS_PATH is None:
        return
    output = list(streamer.token_ids)
    if not output and result is None:
        return
    record = {
        "v": 1,
        "id": job.public_id or str(job.request_id),
        "created_at": job.created_at,
        "outcome": result.reason if result else error.code,
        "prompt": list(job.prefix_tokens) + list(job.prompt_tokens),
        "output": output,
        "temperature": getattr(job.sampling, "temperature", None),
        "shared_prefix_tokens": job.shared_prefix_tokens,
        "branch_boundary_tokens": job.branch_boundary_tokens,
        "generation_prompt_tokens": job.generation_prompt_tokens,
        "previous_id": job.response_previous_id,
        "tools_signature": job.tools_signature,
    }
    try:
        line = json_codec.dumps(record)
        with _trace_tokens_lock:
            with open(TRACE_TOKENS_PATH, "a") as stream:
                stream.write(line + "\n")
    except Exception as logging_error:
        log_unexpected(logging_error)


def remaining_request_time(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise APIError(504, "request timed out", "request_timeout")
    # Callers wait this long, and waits reject a timeout above TIMEOUT_MAX;
    # a request without a deadline has infinite time left.
    return min(remaining, threading.TIMEOUT_MAX)


@dataclass(frozen=True)
class CacheInfo:
    status: str = "unknown"
    matched_tokens: int = 0
    lane: int = -1


@dataclass
class NativeResult:
    reason: str
    prompt_tokens: int
    completion_tokens: int
    start_to_first_token_ms: float
    first_token_to_done_ms: float
    request_wall_ms: float
    prefill_tokens: int = 0
    cache: CacheInfo = field(default_factory=CacheInfo)
    stop_sequence: str | None = None
    first_token_batch_tokens: int = 0
    # The request's speculative counts from the done event: draft proposals
    # verified, and the share of them accepted into the output.
    drafted_tokens: int = 0
    accepted_draft_tokens: int = 0
    # The last prompt-progress report's elapsed time inside the
    # start→first-token window; 0 when none arrived.
    prompt_progress_ms: float = 0.0
    # Canvas-burst emission changes how request_latency derives throughput.
    diffusion: bool = False
    # Raw option logits for score-only jobs, in requested token order.
    option_logits: tuple = ()

    @functools.cached_property
    def metrics(self):
        """The per-request metrics every response and log record reports."""
        return metrics_dict(self)


@dataclass
class Job:
    request_id: int
    prompt_tokens: list
    max_new_tokens: int
    seed: int
    sampling: wire.SamplingParameters
    deadline: float
    priority: wire.RequestPriority = wire.RequestPriority.NORMAL
    stop_sequences: tuple[str, ...] = ()
    thinking: bool = False
    thinking_display: str = "summarized"
    # The think block's spellings for the output splitter; the defaults are
    # the standard tags.
    think_open: str = "<think>"
    think_end: str = "</think>"
    reasoning_tokens: int = 0
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    tool_policy: ToolPolicy | None = None
    response_validator: object | None = None
    response_format: dict | None = None
    constraint: TokenConstraint | None = None
    cache: CacheInfo = field(default_factory=CacheInfo)
    # Image placeholder spans with their grids and digests, plus the
    # concatenated resized pixels the engine encodes during prefill.
    image_spans: tuple = ()
    image_pixels: bytes | wire.ByteSegments = b""
    image_owner: object | None = None
    # Audio placeholder spans with their mel frame counts and digests, plus
    # the concatenated float32 [128, T] mels the engine encodes during prefill.
    audio_spans: tuple = ()
    audio_mel: bytes = b""
    audio_owner: object | None = None
    public_id: str = ""
    created_at: int = field(default_factory=lambda: int(time.time()))
    response_store: bool = False
    # (count, short hash) of the normalized tool list, so the console shows
    # when a client's tool block changes between turns and breaks its prefix.
    tools_signature: tuple | None = None
    response_previous_id: str | None = None
    response_history_items: list | None = None
    # Request fields the response object echoes back to the client.
    response_metadata: dict | None = None
    response_tools: list | None = None
    response_tool_choice: object = "auto"
    response_instructions: object = None
    response_reasoning: dict | None = None
    response_max_output_tokens: object = None
    response_top_logprobs: object = None
    return_progress: bool = False
    # Option token ids for score-only jobs; empty means ordinary generation.
    score_tokens: tuple = ()
    # Trailing prompt tokens of the chat template's generation prompt; zero
    # when unknown.
    generation_prompt_tokens: int = 0
    flags: wire.RequestFlag = wire.RequestFlag(0)
    # Leading prompt tokens that later requests are expected to share (the
    # system prompt and tools); zero when unknown.
    shared_prefix_tokens: int = 0
    # Leading prompt tokens before the final user/branch point sibling
    # continuations share; zero when unknown.
    branch_boundary_tokens: int = 0
    # A shared prompt prefix held outside prompt_tokens so score batches
    # reference it instead of copying it per job; the prompt on the wire is
    # prefix_tokens + prompt_tokens.
    prefix_tokens: tuple = ()
    # Cached packed prompt bytes for the n-gram hint and completion ring.
    # The bytes object is immutable even though the token list is not.
    ngram_prompt_bytes: bytes | None = field(
        default=None, init=False, repr=False, compare=False
    )
    # Experimental sparse-prefill original positions for prompt_tokens;
    # empty for exact dense prefill.
    sparse_positions: tuple = ()
    # Original client prompt length before sparse reduction; zero when dense.
    specprefill_original_prompt_tokens: int = 0
    # The request asked for more output than the context leaves, and
    # max_new_tokens was lowered to what it leaves.
    output_clamped_to_context: bool = False
    # The digest of a judgment's rendered prompt, which its response reports.
    prompt_sha256: str | None = None
    latency: RequestLatency | None = None
    # The PromptTokenizer remembering emitted reply ids for later prompts;
    # None where the request cannot record one.
    reply_memory: object | None = None
    # OpenAI `n`: how many completions the request asked for; the frontend
    # expands n > 1 into one sibling job per lane (expand()).
    n_samples: int = 1
    # All jobs of one n > 1 request, primary included, so cancellation stops
    # the whole batch. Empty for ordinary single-completion requests.
    cohort: list = field(default_factory=list)

    @property
    def may_call_tools(self):
        """Whether the output may call a tool: tools are offered under a
        choice other than none."""
        return self.tool_policy is not None and bool(self.tool_policy.schemas)

    @property
    def prompt_total(self):
        """The whole prompt's length: the shared prefix plus the job's own
        tokens."""
        return self.specprefill_original_prompt_tokens or (
            len(self.prefix_tokens) + len(self.prompt_tokens)
        )


class CallbackStreamer:
    def __init__(
        self,
        tokenizer,
        callback,
        stop_sequences=(),
        on_stop=None,
        think_end_id=None,
        visible_token_ids=(),
        tool_call_open_id=None,
        call_open=None,
    ):
        self.tokenizer = tokenizer
        self.think_end_id = THINK_END_TOKEN_ID if think_end_id is None else think_end_id
        # Special tokens whose text the output parser needs, such as a tool
        # dialect's call markup, decoded despite skip_special_tokens.
        self.visible_token_ids = frozenset(visible_token_ids)
        self.tool_call_open_id = (
            TOOL_CALL_OPEN_TOKEN_ID if tool_call_open_id is None else tool_call_open_id
        )
        # The dialect's call opening, as the reasoning count's text check
        # spells it.
        self.call_open = CALL_OPEN if call_open is None else call_open
        self.callback = callback
        self.stop_sequences = tuple(stop_sequences)
        self.on_stop = on_stop
        self.backend = tokenizer.backend_tokenizer
        self.decode_stream = DecodeStream(skip_special_tokens=True)
        self.token_ids = []
        self.emitted = []
        self.pending_text = ""
        self.stop_sequence = None

    def _send(self, text):
        if text:
            self.callback(text)
            self.emitted.append(text)

    def _emit(self, text):
        if not text or self.stop_sequence is not None:
            return
        if not self.stop_sequences:
            self._send(text)
            return
        self.pending_text += text
        matches = [
            (self.pending_text.find(stop), stop)
            for stop in self.stop_sequences
            if stop in self.pending_text
        ]
        if matches:
            offset, self.stop_sequence = min(matches, key=lambda match: match[0])
            self._send(self.pending_text[:offset])
            self.pending_text = ""
            if self.on_stop is not None:
                self.on_stop()
            return

        retained = max(
            len(hold_partial(self.pending_text, stop)[1])
            for stop in self.stop_sequences
        )
        ready = self.pending_text[:-retained] if retained else self.pending_text
        self.pending_text = self.pending_text[-retained:] if retained else ""
        self._send(ready)

    def put_tokens(self, token_ids):
        if self.stop_sequence is not None:
            return
        for token_id in token_ids:
            token_id = int(token_id)
            self.token_ids.append(token_id)
            if self.decode_stream is None:
                continue
            try:
                text = self.decode_stream.step(self.backend, token_id)
            except Exception as error:
                # tokenizers raises a plain Exception with this message when an
                # incremental decode cannot continue; fall back to decoding the
                # whole sequence at the end.
                if not str(error).startswith("Invalid prefix encountered"):
                    raise
                self.decode_stream = None
                continue
            if not text and token_id in self.visible_token_ids:
                text = self.tokenizer.decode([token_id], skip_special_tokens=False)
            if text:
                self._emit(text)
                if self.stop_sequence is not None:
                    break

    def _decode(self, token_ids):
        """`token_ids` as text, keeping the special tokens the output parser
        needs while other specials stay skipped."""
        keep = self.visible_token_ids
        if not keep:
            return self.tokenizer.decode(
                token_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
        parts, run = [], []
        for token_id in token_ids:
            if token_id in keep:
                if run:
                    parts.append(self.tokenizer.decode(run, skip_special_tokens=True))
                    run = []
                parts.append(
                    self.tokenizer.decode([token_id], skip_special_tokens=False)
                )
            else:
                run.append(token_id)
        if run:
            parts.append(self.tokenizer.decode(run, skip_special_tokens=True))
        return "".join(parts)

    def _decode_all(self):
        """The whole output as text, keeping the special tokens the output
        parser needs while other specials stay skipped."""
        return self._decode(self.token_ids)

    def end(self):
        if self.stop_sequence is not None:
            return
        decoded = self._decode_all()
        handled = "".join(self.emitted) + self.pending_text
        if not decoded.startswith(handled):
            raise RuntimeError("incremental tokenizer output diverged")
        # Bytes of a multi-byte character the output ends inside decode to
        # U+FFFD; DecodeStream held them back for the rest. Drop the trailing
        # U+FFFD, as vLLM's detokenizer does; one that text follows stays.
        self._emit(decoded[len(handled) :].rstrip("\ufffd"))
        if self.stop_sequence is None:
            self._send(self.pending_text)
            self.pending_text = ""

    def count_reasoning_tokens(self, enabled, tool_calls=False):
        """The tokens before the reasoning's end, as ReasoningSplitter reads
        the text: its close, or where a call may follow, a call's opening."""
        if not enabled:
            return 0
        for index, token in enumerate(self.token_ids):
            if token == self.think_end_id or (
                tool_calls
                and self.tool_call_open_id is not None
                and token == self.tool_call_open_id
                and self._opens_call(index)
            ):
                return index
        return len(self.token_ids)

    def _opens_call(self, index):
        """Whether the text from the call-open token at `index` on begins
        the dialect's call opening, decoded from as few tokens as decide it."""
        text = ""
        for end in range(index + 1, len(self.token_ids) + 1):
            text = self.tokenizer.decode(self.token_ids[index:end])
            if len(text) >= len(self.call_open) or not self.call_open.startswith(text):
                break
        return text.startswith(self.call_open)


@dataclass
class _JobState:
    job: Job
    streamer: CallbackStreamer
    call: object | None = None
    terminal_enqueued: bool = False
    detached: bool = False
    shutdown_requested: bool = False
    # The engine's StartEvent: the request has left admission and is running.
    started: bool = False
    first_token_batch_tokens: int = 0
    # Last PromptProgressEvent's elapsed time within the start→first-token
    # window: where prompt processing ended and generation began.
    prompt_progress_ms: float = 0.0

    def detach(self):
        self.detached = True
        self.call = None
        self.streamer.on_stop = None


class NativeBackend:
    """Write admitted requests directly to native inference.

    A CPU finalizer runs tokenizer flushes and request logging off the reader
    thread.
    """

    _FINISH_NAMES = {
        wire.FinishReason.STOP: "stop",
        wire.FinishReason.LENGTH: "length",
        wire.FinishReason.CANCELLED: "cancelled",
    }

    def __init__(
        self,
        runtime,
        tokenizer,
        request_logger,
        think_end_id=None,
        visible_token_ids=(),
        tool_call_open_id=None,
        diffusion=False,
    ):
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.think_end_id = think_end_id
        self.diffusion = diffusion
        self.visible_token_ids = frozenset(visible_token_ids)
        self.tool_call_open_id = tool_call_open_id
        self.request_logger = request_logger
        self.active = {}
        # Admission is closed while draining; closed means the forced path has
        # run. close() must still cancel a drain in progress, so the two are
        # not one flag.
        self.closing = False
        self.draining = False
        self.closed = False
        self.active_empty = threading.Event()
        self.active_empty.set()
        self.lock = threading.RLock()
        self.status_snapshot = None
        self.status_snapshot_at = None
        # Since when the engine loop has left status probes unanswered.
        self.status_unanswered_since = None
        # Recovery state, under self.lock: the one background worker, when a
        # relaunch is owed (monotonic), whether a status refresh is owed,
        # consecutive failures without a full window of service, and why
        # relaunching stopped for good.
        self.recovery = None
        self.restart_due = None
        self.refresh_due = False
        self.failures = 0
        self.fatal_error = None
        # The runtime generation the vocabulary frame was last sent to; the
        # engine's DFA masks need it once per engine process.
        self._vocab_generation = 0
        # Set by close() to cut a relaunch's backoff short.
        self.wakeup = threading.Event()
        # Why the engine cannot serve: its failure, the last failed restart or
        # why restarts stopped.
        self.engine_error = None
        self.terminals = queue.Queue()
        # Recent completed requests' packed prompts and outputs — the n-gram
        # corpus hint's evidence. Both rings are count-bounded; outputs are
        # byte-bounded too because their scans cost their length.
        self.recent_prompts = collections.deque(maxlen=_NGRAM_HINT_RING)
        self.recent_outputs = collections.deque(maxlen=_NGRAM_HINT_RING)
        self.recent_output_bytes = 0
        self.finalizer = threading.Thread(
            target=self._finalize_loop,
            name="richengine-http-finalizer",
            daemon=True,
        )
        self.finalizer.start()
        runtime.on_engine_failure = self._engine_failed

    def _engine_failed(self, error, served_seconds):
        """The runtime's failure listener: an engine that reached Ready failed
        after serving for `served_seconds`."""
        self._failed("Engine failed", error, served_seconds)

    def _failed(self, event, error, served_seconds):
        # Clients get the reason with every refusal until a status succeeds.
        with self.lock:
            if self.closing or self.fatal_error is not None:
                return
            self.engine_error = str(error)
            if self.status_snapshot is not None:
                # A failed engine's readiness is no longer evidence.
                self.status_snapshot["ready"] = False
            if (unchangeable := self.runtime.fatal_error) is not None:
                # Changed limits would recur at every relaunch; the error says
                # how to recover.
                self._stop_restarting_locked(str(unchangeable))
            elif (delay := self._restart_delay_locked(served_seconds)) is None:
                # The runtime writes an engine's crash trace before it reports
                # that engine's failure, to the listener or from wait_ready.
                trace = self.runtime.last_crash_trace
                self._stop_restarting_locked(
                    f"the inference engine failed {self.failures} times in a row, "
                    f"each within {CRASH_LOOP_WINDOW_SECONDS:.0f} s of starting "
                    f"({error}); RichEngine stopped restarting it. "
                    + (
                        f"Crash trace: {trace}. "
                        if trace
                        else "Set RICHENGINE_CRASH_TRACE=1 to record a crash trace. "
                    )
                    + "Restart the RichEngine server after fixing the cause."
                )
            else:
                self.restart_due = time.monotonic() + delay
            stopped = self.fatal_error
            self._ensure_recovery_locked()
        print_status(f"{event} · {error}", error=True)
        if stopped is not None:
            print_status(f"Engine stopped · {stopped}", error=True)

    def _restart_delay_locked(self, served_seconds):
        """Seconds until the relaunch a failure owes; None once a crash loop
        stops relaunching."""
        if served_seconds >= CRASH_LOOP_WINDOW_SECONDS:
            self.failures = 0
        self.failures += 1
        if self.failures >= CRASH_LOOP_LIMIT:
            return None
        if self.failures == 1:
            return 0.0
        return RESTART_BACKOFF_SECONDS * 2 ** (self.failures - 2)

    def _stop_restarting_locked(self, message):
        """Stop relaunching for good; there is no way back but a server
        restart."""
        self.restart_due = None
        self.fatal_error = message
        self.engine_error = message

    def _ensure_recovery_locked(self):
        """Start the recovery worker when work is owed and none runs.

        Whoever finds work owed calls this, so a worker that failed to start
        is started by the next probe or request."""
        if (
            self.closing
            or self.fatal_error is not None
            or (self.restart_due is None and not self.refresh_due)
            or (self.recovery is not None and self.recovery.is_alive())
        ):
            return
        self.recovery = threading.Thread(
            target=self._recover,
            name="richengine-engine-recovery",
            daemon=True,
        )
        try:
            self.recovery.start()
        except BaseException:
            self.recovery = None
            raise

    def _recover(self):
        """Run owed relaunches, then owed status refreshes, until none is
        owed."""
        while True:
            with self.lock:
                if self.closing or self.fatal_error is not None:
                    self.recovery = None
                    return
                due = self.restart_due
                refresh = due is None and self.refresh_due
                if refresh:
                    self.refresh_due = False
                elif due is None:
                    self.recovery = None
                    return
            if due is not None:
                if not self.wakeup.wait(max(0.0, due - time.monotonic())):
                    self._relaunch(due)
                continue
            try:
                restarts = self.runtime.restart_count
                event = self.runtime.status(
                    timeout=STATUS_BACKGROUND_TIMEOUT_SECONDS, fail_unanswered=True
                )
                self._cache_status(self._decode_status_event(event), restarts)
            except Exception as error:
                # The snapshot stays. A refresh left unanswered has failed its
                # engine, whose relaunch is now owed; after any other failure
                # no status request is left waiting.
                if not isinstance(error, TimeoutError):
                    with self.lock:
                        self.status_unanswered_since = None

    def _relaunch(self, due):
        try:
            # It returns once the engine is Ready. The failure listener counts
            # a failure after Ready, even one before wait_ready returns.
            self.runtime.wait_ready()
        except Exception as error:
            self._failed("Engine restart failed", error, 0.0)
            return
        with self.lock:
            # A failure after Ready may already owe the next relaunch.
            if self.restart_due == due:
                self.restart_due = None
            self.refresh_due = True

    def refusal(self):
        """The error a request not yet admitted gets now; None while the
        engine serves."""
        with self.lock:
            if self.closing:
                return APIError(503, "server is shutting down", "server_shutdown")
            if self.fatal_error is not None:
                return APIError(500, self.fatal_error, "engine_failed")
            self._ensure_recovery_locked()
            if self.runtime.ready:
                return None
            failure = self.engine_error
        return APIError(
            503,
            "engine is recovering; retry shortly"
            + (f" (last failure: {failure})" if failure else ""),
            "engine_recovering",
        )

    def is_ready(self):
        # A draining server may finish admitted work, but it must not invite
        # new work. The engine's own ready folds in memory pressure and Metal.
        if self.is_closing():
            return False
        return self.status()["ready"] is True

    @staticmethod
    def _decode_status_event(event):
        snapshot = json_codec.loads_compact(event.json)
        if (
            not isinstance(snapshot, dict)
            or snapshot.get("schema_version") != wire.STATUS_SCHEMA_VERSION
        ):
            raise ValueError("native status does not match the current schema")
        return snapshot

    def _cache_status(self, snapshot, restarts):
        """Cache `snapshot` unless the engine that answered it has failed or
        been replaced since `restarts` was read; return whether it was cached."""
        with self.lock:
            # An answer from an engine that has failed since is no evidence,
            # even once a relaunched one serves. Ready is read first, so an
            # unchanged count means the engine found Ready is the one that
            # answered.
            if (
                self.closing
                or not self.runtime.ready
                or self.runtime.restart_count != restarts
            ):
                return False
            self.status_snapshot = copy.deepcopy(snapshot)
            self.status_snapshot_at = time.monotonic()
            self.status_unanswered_since = None
            restarted = self.engine_error is not None
            self.engine_error = None
        if restarted:
            print_status("Engine restarted")
        return True

    def status(self, timeout=STATUS_REFRESH_TIMEOUT_SECONDS):
        stale_error = None
        stale_age_ms = None
        with self.lock:
            # The worker refreshes status unless a relaunch is owed. A probe
            # would wait behind its request in a busy loop.
            refresh_pending = (
                self.recovery is not None
                and self.restart_due is None
                and self.status_snapshot is not None
            )
        try:
            if refresh_pending:
                raise TimeoutError("native status refresh is pending")
            restarts = self.runtime.restart_count
            event = self.runtime.status(timeout=timeout)
            snapshot = self._decode_status_event(event)
        except Exception as error:
            stale_error = error
            busy = isinstance(error, TimeoutError)
            now = time.monotonic()
            with self.lock:
                snapshot = copy.deepcopy(self.status_snapshot)
                captured_at = self.status_snapshot_at
                transport_ready = not self.closing and self.runtime.ready
                # A probe skipped behind the refresh sent nothing to answer.
                if busy and not refresh_pending:
                    if self.status_unanswered_since is None:
                        self.status_unanswered_since = now
                    # The refresh waits as long as a busy loop may take, and
                    # fails the engine of a loop that never answers.
                    if transport_ready:
                        self.refresh_due = True
                unanswered = self.status_unanswered_since
                self._ensure_recovery_locked()
            if snapshot is None or captured_at is None:
                snapshot = {
                    "schema_version": wire.STATUS_SCHEMA_VERSION,
                    "ready": False,
                }
            else:
                stale_age_ms = max(0.0, (now - captured_at) * 1000.0)
                # A busy loop keeps its last readiness until it has left a
                # status request unanswered as long as a refresh waits for one;
                # any other failure is not evidence of readiness.
                snapshot["ready"] = (
                    busy
                    and snapshot.get("ready") is True
                    and (
                        unanswered is None
                        or now - unanswered < STATUS_BACKGROUND_TIMEOUT_SECONDS
                    )
                )
        else:
            if not self._cache_status(snapshot, restarts):
                snapshot["ready"] = False
        with self.lock:
            transport_ready = not self.closing and self.runtime.ready
            engine_error = self.engine_error
            stopped = self.fatal_error is not None
        snapshot["transport"] = {
            "ready": transport_ready,
            "recovering": not self.closing and not stopped and not transport_ready,
            "stopped": stopped,
            "pending": self.runtime.pending_count,
            "pending_limit": self.runtime.pending_limit,
            "restarts": self.runtime.restart_count,
            "last_crash_trace": self.runtime.last_crash_trace,
            "status_stale": stale_error is not None,
            "status_age_ms": (
                0.0 if stale_error is None or stale_age_ms is None else stale_age_ms
            ),
        }
        if stale_error is not None:
            snapshot["transport"]["error"] = engine_error or str(stale_error)
        snapshot["masks"] = self.runtime.mask_stats()
        # Host-side forced-span pushes join the engine's forced counters.
        snapshot.setdefault("forced", {}).update(self.runtime.forced_stats())
        if not transport_ready:
            snapshot["ready"] = False
        return snapshot

    @staticmethod
    def _mask_provider(job):
        if job.constraint is None:
            return None

        def provide(event):
            # runtime sends the simulated context sequence, not merely draft
            # proposals: [] for the initial mask, then [pending anchor,
            # draft...] for verification. TokenConstraint returns the mask
            # before the first simulated token and after each token.
            return job.constraint.masks(event.simulation_tokens)

        return provide

    def _generation_request(self, job):
        constraint = (
            wire.ConstraintMode.TOKEN_MASK
            if job.constraint is not None
            else wire.ConstraintMode.NONE
        )
        frame = wire.RequestFrame(
            request_id=0,
            priority=job.priority,
            absolute_deadline_unix_micros=0,
            remaining_deadline_micros=0,
            logical_max_output_tokens=job.max_new_tokens,
            prompt_tokens=tuple(job.prompt_tokens),
            prefix_tokens=job.prefix_tokens,
            sampling=job.sampling,
            seed=job.seed,
            constraint=constraint,
            image_spans=job.image_spans,
            image_pixels=job.image_pixels,
            audio_spans=job.audio_spans,
            audio_mel=job.audio_mel,
            return_progress=job.return_progress,
            score_tokens=job.score_tokens,
            generation_prompt_tokens=job.generation_prompt_tokens,
            flags=job.flags,
            shared_prefix_tokens=job.shared_prefix_tokens,
            branch_boundary_tokens=job.branch_boundary_tokens,
            sparse_positions=job.sparse_positions,
        )
        return engine_runtime.GenerationRequest(
            frame, job.deadline, self._mask_provider(job), job.image_owner
        )

    def _register(self, job):
        """The job's streamer, event state and callbacks, registered under
        `self.active`; (state, request, on_event, on_complete) or None when
        the backend is closing."""
        state = None

        def stop_matched():
            call = None
            with self.lock:
                call = state.call
            if call is not None:
                call.cancel()

        def emit(text):
            job.events.put(("text", text))

        # The call-open token is the request dialect's where it differs from
        # the contract's.
        call_open = None
        call_open_id = self.tool_call_open_id
        dialect = getattr(job.tool_policy, "dialect", None)
        if dialect is not None and dialect.structural:
            ids = self.tokenizer.encode(dialect.structural[0], add_special_tokens=False)
            if len(ids) == 1:
                call_open_id = ids[0]
                call_open = dialect.call_open + dialect.name_prefix
        streamer = CallbackStreamer(
            self.tokenizer,
            emit,
            job.stop_sequences,
            stop_matched,
            think_end_id=self.think_end_id,
            visible_token_ids=self.visible_token_ids,
            tool_call_open_id=call_open_id,
            call_open=call_open,
        )
        state = _JobState(job, streamer)
        request = self._generation_request(job)
        # The engine copies the pixels at admission; only the frame written
        # below needs them, and the job lives until the response ends.
        job.image_pixels = b""
        job.audio_mel = b""

        def on_event(call, event):
            with self.lock:
                if state.detached:
                    return
                if state.call is None:
                    state.call = call
                cancel = job.cancelled.is_set() or state.shutdown_requested
            # A raise here is the call's callback error, which cancels it.
            self._on_event(state, event)
            if cancel:
                call.cancel()

        def on_complete(call):
            with self.lock:
                if state.detached or state.terminal_enqueued:
                    return
                if state.call is None:
                    state.call = call
                state.terminal_enqueued = True
                self.terminals.put((state, call))

        with self.lock:
            if self.closing:
                state.detach()
                job.events.put(
                    (
                        "error",
                        APIError(
                            503,
                            "server is shutting down",
                            "server_shutdown",
                        ),
                    )
                )
                return None
            self.active_empty.clear()
            self.active[job.request_id] = state
        return state, request, on_event, on_complete

    def _remember_output(self, packed):
        if len(packed) > _NGRAM_HINT_OUTPUT_BYTES:
            return
        if len(self.recent_outputs) == self.recent_outputs.maxlen:
            self.recent_output_bytes -= len(self.recent_outputs[0])
        self.recent_outputs.append(packed)
        self.recent_output_bytes += len(packed)
        while self.recent_output_bytes > _NGRAM_HINT_OUTPUT_BYTES:
            self.recent_output_bytes -= len(self.recent_outputs.popleft())

    def _ngram_hint(self, job):
        """Whether the request looks like it will reuse earlier traffic:
        a named session predecessor, a prompt extending a recent prompt
        (multi-turn history), or a prompt tail already in a recent output
        (the emitted form is a likely continuation). Cheap admission-time
        evidence only; the runtime's own gate decides whether proposals
        land."""
        if job.response_previous_id:
            return True
        # Structured output (grammar mask or callable tools) emits in a
        # fixed emission format — the corpus's strongest reuse case.
        if job.constraint is not None or job.may_call_tools:
            return True
        prompt = _job_prompt_bytes(job)
        if not prompt:
            return False
        for earlier in self.recent_prompts:
            if earlier and prompt.startswith(earlier):
                return True
        tail = prompt[-_NGRAM_SUFFIX_PROBE * 4 :]
        if len(tail) == _NGRAM_SUFFIX_PROBE * 4:
            # A 64-byte hit is token-level evidence enough for a hint;
            # speculation it arms self-corrects, so no alignment check.
            for emitted in self.recent_outputs:
                if emitted.find(tail) >= 0:
                    return True
        return False

    def submit(self, job):
        if NGRAM_HINT and self._ngram_hint(job):
            job.flags |= wire.RequestFlag.NGRAM_CORPUS_HINT
        registered = self._register(job)
        if registered is None:
            return
        state, request, on_event, on_complete = registered
        try:
            call = self.runtime.submit(
                request, on_event=on_event, on_complete=on_complete
            )
            # A deferred constraint joins its compile here — after submit,
            # so the request's prefill overlaps it. Stream order still
            # places the DFA frame before the engine's first mask need.
            if isinstance(job.constraint, DeferredConstraint):
                job.constraint = job.constraint.resolve()
            if isinstance(job.constraint, DfaConstraint):
                self._send_constraint_dfa(call, job.constraint)
            if job.constraint is not None and self._pushes_forced(
                job.constraint
            ):
                forced = job.constraint.forced_tokens()
                if forced:
                    call.send_forced_tokens(forced)
            with self.lock:
                if not state.detached:
                    state.call = call
                cancel = (
                    state.detached
                    or state.shutdown_requested
                    or job.cancelled.is_set()
                )
            if cancel:
                call.cancel()
        except Exception as error:
            with self.lock:
                deliver = not state.detached and not state.terminal_enqueued
                if deliver:
                    self._detach_locked(state)
            if deliver:
                refusal = None
                if isinstance(
                    error,
                    (engine_runtime.EngineUnhealthy, engine_runtime.RuntimeClosed),
                ):
                    # Not admitted: refused as a request arriving now would be.
                    refusal = self.refusal()
                job.events.put(("error", refusal or self._api_error(error)))

    def submit_score_batch(self, jobs):
        """One wire frame for score-only jobs sharing a prompt prefix; jobs
        that do not share it, or a runtime without batch support, fall back
        to per-request submission."""
        shared = jobs[0].shared_prefix_tokens if jobs else 0
        prefix = jobs[0].prefix_tokens if jobs else ()
        batchable = shared > 0 and all(
            job.score_tokens
            and job.shared_prefix_tokens == shared
            and job.prefix_tokens == prefix
            for job in jobs
        )
        submit_batch = getattr(self.runtime, "submit_batch", None)
        if len(jobs) < 2 or not batchable or submit_batch is None:
            for job in jobs:
                self.submit(job)
            return
        registered = []
        for job in jobs:
            entry = self._register(job)
            if entry is not None:
                registered.append((job, *entry))
        if not registered:
            return
        try:
            calls = submit_batch(
                [entry[2] for entry in registered],
                [entry[3] for entry in registered],
                [entry[4] for entry in registered],
            )
            with self.lock:
                for (_, state, _request, _ev, _done), call in zip(
                    registered, calls
                ):
                    if not state.detached:
                        state.call = call
            for (job, state, _request, _ev, _done), call in zip(
                registered, calls
            ):
                if (
                    state.detached
                    or state.shutdown_requested
                    or job.cancelled.is_set()
                ):
                    call.cancel()
        except Exception as error:
            for job, state, _request, _ev, _done in registered:
                with self.lock:
                    deliver = (
                        not state.detached and not state.terminal_enqueued
                    )
                    if deliver:
                        self._detach_locked(state)
                if deliver:
                    refusal = None
                    if isinstance(
                        error,
                        (
                            engine_runtime.EngineUnhealthy,
                            engine_runtime.RuntimeClosed,
                        ),
                    ):
                        refusal = self.refusal()
                    job.events.put(
                        ("error", refusal or self._api_error(error))
                    )

    @staticmethod
    def _pushes_forced(constraint):
        """Whether the host pushes this constraint's forced-token spans. A
        GPU-DFA mode derives a DfaConstraint's span on-device, where a host
        push would only race it; every other constraint needs the push."""
        return (
            not isinstance(constraint, DfaConstraint)
            or getattr(constraint, "dfa_mode", "off") == "off"
        )

    def _send_constraint_dfa(self, call, constraint):
        """Ship the vocabulary (once per engine generation) then the request's
        constraint DFA. Stream order is what makes the pair safe: both write
        through the call's client before the engine can mask the request."""
        with self.lock:
            vocab_due = self._vocab_generation != call.generation
            if vocab_due:
                self._vocab_generation = call.generation
        client = call._client
        if vocab_due:
            client._write_bytes(
                wire.serialize_message(
                    wire.VocabularyFrame(
                        constraint.vocab_tokens,
                        tuple(sorted(constraint.special_tokens)),
                    )
                ),
                call.generation,
                call=call,
            )
        # The wire's eos set is the grammar's — the contract's eos ids, not
        # the engine's own stop tokens; past the frame's limit the host-mask
        # path serves the request instead.
        if len(constraint.eos_tokens) > 8:
            print_status(
                f"Constraint · grammar eos ids {len(constraint.eos_tokens)} "
                "over frame limit; host-mask path serves"
            )
            return
        compiled = constraint.dfa
        # The frame's accepting bitset is the set of EOS-admitting states:
        # the DFA's accepting states plus its free-text states, where the
        # grammar also lets the model stop mid-token-stream.
        eos_states = bytes(
            acc | ok for acc, ok in zip(compiled.accepting, compiled.eos_ok)
        )
        marker = b"".join(m.to_bytes(32, "little") for m in compiled.marker)
        client._write_bytes(
            wire.serialize_message(
                wire.ConstraintDfaFrame(
                    call.request_id,
                    compiled.n_states,
                    compiled.table,
                    eos_states,
                    tuple(constraint.eos_tokens),
                    marker,
                    tuple(compiled.byte_costs()),
                )
            ),
            call.generation,
            call=call,
        )

    def _detach_locked(self, state):
        state.detach()
        if self.active.get(state.job.request_id) is state:
            del self.active[state.job.request_id]
        if not self.active:
            self.active_empty.set()

    def _on_event(self, state, event):
        job = state.job
        if isinstance(event, wire.StartEvent):
            cache = CacheInfo(
                "hit" if event.matched_prompt_tokens else "miss",
                event.matched_prompt_tokens,
                event.lane,
            )
            with self.lock:
                state.started = True
                job.cache = cache
            job.events.put(("start", None))
        elif isinstance(event, wire.PromptProgressEvent):
            state.prompt_progress_ms = event.elapsed_micros / 1000.0
            job.events.put(
                (
                    "progress",
                    {
                        "total": job.prompt_total,
                        "cache": job.cache.matched_tokens,
                        "processed": event.processed_tokens,
                        "time_ms": event.elapsed_micros / 1000.0,
                    },
                )
            )
        elif isinstance(event, wire.TokensEvent):
            if job.latency is not None and event.tokens:
                job.latency.tokens()
            if event.sequence_offset == 0:
                state.first_token_batch_tokens = len(event.tokens)
            if job.constraint is not None:
                if self._pushes_forced(job.constraint):
                    forced = job.constraint.commit(event.tokens)
                    if forced and state.call is not None:
                        state.call.send_forced_tokens(forced)
                else:
                    # A GPU-DFA mode derives the span on-device: the commit
                    # still advances the constraint, but the forced-token
                    # answer it would compute is discarded — skip it.
                    job.constraint.commit(event.tokens, forced=False)
            state.streamer.put_tokens(event.tokens)
        elif isinstance(event, wire.AudioPcmEvent):
            # One decoded codec frame's PCM (fp32 LE, 24 kHz); the
            # collector streams or assembles it.
            job.events.put(("audio", event.pcm))

    def _remember_reply(self, job, streamer):
        """Hand the job's reply memory the ids this turn emitted for the
        content a client resends as the assistant message: the span after the
        think block and before any tool call, decoded as the streamer emits
        it. A later prompt resending that text splices the same ids back."""
        ids = getattr(streamer, "token_ids", ())
        if not ids:
            return
        start = 0
        if job.thinking:
            try:
                start = ids.index(streamer.think_end_id) + 1
            except ValueError:
                # The reply never left its think block; no content follows.
                return
        end = len(ids)
        call_open_id = streamer.tool_call_open_id
        if call_open_id is not None:
            for index in range(start, end):
                if ids[index] == call_open_id and streamer._opens_call(index):
                    end = index
                    break
        if start >= end:
            return
        text = streamer._decode(ids[start:end])
        if text:
            job.reply_memory.record_reply(text, ids[start:end])

    def cancel(self, job):
        # An n > 1 request's siblings share the cancelled event and the
        # cohort list: cancelling any lane stops them all.
        cohort = job.cohort or [job]
        calls = []
        with self.lock:
            for sibling in cohort:
                sibling.cancelled.set()
                state = self.active.get(sibling.request_id)
                if state is not None and state.call is not None:
                    calls.append(state.call)
        for call in calls:
            call.cancel()

    def _finalize_loop(self):
        while True:
            item = self.terminals.get()
            if item is None:
                return
            state, call = item
            self._finalize(state, call)
            # Do not keep the finished request alive while waiting for the
            # next terminal: its image batch returns the request budget only
            # once nothing references it.
            del item, state, call

    def _finalize(self, state, call):
        job = state.job
        error = None
        result = None
        try:
            done = call.result(0)
            if call.callback_error is not None:
                raise self._api_error(call.callback_error)
            if (
                job.constraint is not None
                and done.reason != wire.FinishReason.CANCELLED
            ):
                # The grammar checks what was generated after the last mask. A
                # cancelled request needs no check, and its last mask may
                # still be computing.
                job.constraint.finish()
            state.streamer.end()
            job.reasoning_tokens = state.streamer.count_reasoning_tokens(
                job.thinking, job.may_call_tools
            )
            stop_sequence = state.streamer.stop_sequence
            result = NativeResult(
                reason=(
                    "stop"
                    if stop_sequence is not None
                    else self._FINISH_NAMES[done.reason]
                ),
                prompt_tokens=(
                    job.specprefill_original_prompt_tokens or done.prompt_tokens
                ),
                completion_tokens=(
                    len(state.streamer.token_ids)
                    if stop_sequence is not None
                    else done.completion_tokens
                ),
                option_logits=done.option_logits,
                start_to_first_token_ms=done.prefill_micros / 1000.0,
                first_token_to_done_ms=done.decode_micros / 1000.0,
                request_wall_ms=done.wall_micros / 1000.0,
                prefill_tokens=max(0, done.prompt_tokens - job.cache.matched_tokens),
                cache=job.cache,
                stop_sequence=stop_sequence,
                first_token_batch_tokens=state.first_token_batch_tokens,
                drafted_tokens=done.drafted_tokens,
                accepted_draft_tokens=done.accepted_draft_tokens,
                prompt_progress_ms=state.prompt_progress_ms,
                diffusion=self.diffusion,
            )
            if job.latency is not None:
                latency = result.metrics["request_latency"]
                queued = latency.get("queue_to_start_ms")
                if queued is not None:
                    job.latency.metrics.observe("native_queue", queued / 1000.0)
            if job.reply_memory is not None and result.reason != "cancelled":
                try:
                    self._remember_reply(job, state.streamer)
                except Exception as unexpected:
                    log_unexpected(unexpected)
        except engine_runtime.EngineUnhealthy:
            # An admitted request ends with EngineUnhealthy only when the
            # engine running it fails. The listener has already decided
            # whether that engine restarts; the console names the failure.
            with self.lock:
                fatal_error = self.fatal_error
            if fatal_error is not None:
                error = APIError(500, fatal_error, "engine_failed")
            else:
                error = APIError(
                    503,
                    "the inference engine stopped unexpectedly and is restarting; "
                    "retry the request",
                    "runtime_unavailable",
                )
        except Exception as unexpected:
            error = self._api_error(unexpected)
        finally:
            with self.lock:
                shutdown_requested = state.shutdown_requested
                self._detach_locked(state)
        if shutdown_requested:
            # Once close() has claimed an active HTTP request, its public
            # terminal is deterministic even if the native cancellation and
            # RuntimeClosed delivery race each other. A completion delivered
            # before close() acquires the state lock remains a normal result.
            result = None
            error = APIError(503, "server is shutting down", "server_shutdown")
        trace_tokens(job, state.streamer, result, error)
        self.recent_prompts.append(_job_prompt_bytes(job))
        output_ids = getattr(state.streamer, "token_ids", ())
        if len(output_ids) <= _NGRAM_HINT_OUTPUT_BYTES // 4:
            self._remember_output(_pack_tokens(output_ids))
        self._record(job, result=result, error=error)
        job.events.put(("error", error) if error else ("done", result))

    @staticmethod
    def _api_error(error):
        if isinstance(error, APIError):
            return APIError(error.status, error.message, error.code)
        if isinstance(error, ConstraintError):
            return APIError(400, str(error), "constraint_error")
        if isinstance(error, engine_runtime.RequestFailed):
            code = error.code.decode("ascii", "replace")
            message = error.message_bytes.decode("utf-8", "replace")
            if code == "deadline_exceeded":
                return APIError(504, message, "request_timeout")
            if code == "capacity_exhausted":
                # A request that does not fit even alone fails the same way
                # on a retry; the engine's message names what it lacked. The
                # engine ends an allocation failure's message_bytes naming
                # the limits that would fit it, as Engine.cpp's
                # capacityExhausted appends "--max-memory"/"--max-context";
                # a refusal that is not an allocation, as an SSD cache that
                # takes no writes, names its own. An engine whose bare
                # "could not allocate" names no limits gets the advice here.
                if not message.startswith("could not allocate"):
                    return APIError(400, message, code)
                if "--max-memory" in message:
                    return APIError(400, message, code)
                return APIError(
                    400,
                    "the request does not fit in the memory this server may use, even "
                    "after every cached prefix was evicted; restart the server with a "
                    f"larger --max-memory or a smaller --max-context ({message})",
                    code,
                )
            # The SSD cache cannot hold even the prompt's KV of a request that
            # does not fit in memory; the message names its quota.
            if code == "kv_disk_quota":
                return APIError(400, message, code)
            request_codes = {
                "integer_overflow",
                "invalid_constraint",
                "invalid_count",
                "invalid_deadline",
                "invalid_enum_value",
                "invalid_request",
                "invalid_request_id",
                "invalid_sampling",
                "limit_exceeded",
            }
            status = 503 if error.retryable else 400 if code in request_codes else 500
            return APIError(status, message, code)
        if isinstance(error, engine_runtime.MaskComputationFailed):
            if error.retryable:
                return APIError(503, str(error), "runtime_busy")
            return APIError(400, str(error), "constraint_error")
        if isinstance(error, engine_runtime.PendingLimitExceeded):
            # The native pending limit is --queue-size, the HTTP request
            # gate's capacity, so only a race with the gate reaches it, as
            # when a cancelled request still holds its native slot: an
            # overload like the gate's own, retried the same way.
            return APIError(503, "request queue is full", "frontend_overloaded")
        if isinstance(
            error, (engine_runtime.EngineUnhealthy, engine_runtime.RuntimeClosed)
        ):
            return APIError(503, str(error), "runtime_unavailable")
        if isinstance(error, engine_runtime.ProtocolFatal):
            return APIError(500, str(error), "protocol_error")
        if isinstance(error, TimeoutError):
            return APIError(504, "request timed out", "request_timeout")
        return APIError(500, str(error), "runtime_error")

    def _record(self, job, result=None, error=None):
        record = {
            "outcome": result.reason if result else "error",
            "prompt_tokens": job.prompt_total,
        }
        if result:
            record["completion_tokens"] = result.completion_tokens
            record["metrics"] = result.metrics
        if job.tools_signature:
            record["tools"] = {
                "count": job.tools_signature[0],
                "signature": job.tools_signature[1],
            }
        if error:
            record["error_code"] = error.code
            if error.code in _ENGINE_RESOURCE_CODES:
                record["engine_reason"] = error.message
        try:
            self.request_logger(record)
        except Exception as logging_error:
            log_unexpected(logging_error)

    def is_closing(self):
        """Whether admission has closed, during a drain and after close."""
        with self.lock:
            return self.closing

    def begin_drain(self):
        """Close admission without cancelling requests the engine started.

        Requests still waiting for native admission end as server_shutdown at
        once. Requests already started keep streaming until their ordinary
        terminal; close() remains the forced path and cancels them."""
        waiting = []
        calls = []
        with self.lock:
            if self.closed or self.draining:
                return
            self.closing = True
            self.draining = True
            for state in list(self.active.values()):
                # RuntimeCall records StartEvent just before invoking the
                # backend callback; either observation means the engine has
                # admitted the request and started it.
                call_started = state.call is not None and (
                    getattr(state.call, "_start", None) is not None
                )
                if state.started or call_started or state.terminal_enqueued:
                    continue
                state.shutdown_requested = True
                if state.call is not None:
                    calls.append(state.call)
                self._detach_locked(state)
                waiting.append(state)
        self.wakeup.set()
        for call in calls:
            call.cancel()
        for state in waiting:
            error = APIError(503, "server is shutting down", "server_shutdown")
            self._record(state.job, error=error)
            state.job.events.put(("error", error))

    def wait_drained(self, timeout):
        """Wait up to timeout seconds for every active request to finish."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self.lock:
                if not self.active:
                    return True
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return False
            self.active_empty.wait(remaining)

    def drain(self, timeout):
        """Drain started requests for up to timeout, then force close()."""
        if timeout is not None and not 0 <= timeout < float("inf"):
            raise ValueError(
                "shutdown drain timeout must be a finite non-negative number"
            )
        self.begin_drain()
        self.wait_drained(timeout)
        self.close()

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.closing = True
            calls = []
            for state in self.active.values():
                state.shutdown_requested = True
                calls.append(state.call)
        self.wakeup.set()
        for call in calls:
            if call is not None:
                call.cancel()
        try:
            # Also fails a relaunch in progress.
            self.runtime.close()
        finally:
            with self.lock:
                recovery = self.recovery
            if recovery is not None and recovery is not threading.current_thread():
                recovery.join(timeout=1.0)
            with self.lock:
                stranded = []
                for state in list(self.active.values()):
                    if state.terminal_enqueued:
                        continue
                    self._detach_locked(state)
                    stranded.append(state)
            for state in stranded:
                error = APIError(503, "server is shutting down", "server_shutdown")
                self._record(state.job, error=error)
                state.job.events.put(("error", error))
            self.terminals.put(None)
            self.finalizer.join()
