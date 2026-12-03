import base64
import concurrent.futures
import hashlib
import http.client
import io
import json
import math
import os
import random
import signal
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from openai import OpenAI
from tokenizers import Tokenizer, decoders, models

from dev.tests.engine import native_peer
from dev.tests.engine.test_documents import pdf_bytes
from dev.tests.tool_output import argument_grammar, project, tool_policy
from install import families, gguf, launcher
from install import paths as install_paths
from server import (
    api_shapes,
    decisions,
    diagnostics,
    documents,
    images,
    judgments,
    serve_options,
    serving,
    tool_schema,
    webfetch,
    websearch,
)
from server import backend as backend_api
from server import constraints as generation_constraints
from server import disk as server_disk
from server import errors as api_errors
from server import frontend as request_frontend
from server import model_host as hosting
from server import output as model_output
from server import protocol as native_wire
from server import server as api
from server.api_shapes import _namespace_alias, normalize_responses_input
from server.chat_templates import ChatTemplateError, ChatTemplates
from server.metrics import metrics_dict
from server.origins import ANY_ORIGIN, parse_allowed_origin
from server.output import MAX_JSON_NESTING
from server.thinking import ThinkingCodec
from server.tool_schema import _grammar_compatible_schema

# The deadline of a request prepared directly, which never expires.
FOREVER = math.inf


def _byte_alphabet():
    byte_values = [
        *range(ord("!"), ord("~") + 1),
        *range(0xA1, 0xAD),
        *range(0xAE, 0x100),
    ]
    codepoints = list(byte_values)
    offset = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + offset)
            offset += 1
    return dict(zip(byte_values, map(chr, codepoints), strict=True))


def _byte_backend(fragments):
    alphabet = _byte_alphabet()
    vocabulary = {}
    for token_id in range(max(fragments) + 1):
        value = fragments.get(token_id, f"<unused_{token_id}>")
        token = "".join(alphabet[byte] for byte in value.encode())
        vocabulary[token] = token_id
    vocabulary["[UNK]"] = len(vocabulary)
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.decoder = decoders.ByteLevel()
    return backend


class FakeTokenizer:
    def __init__(self):
        self.fragments = {
            1: "because ",
            2: "</thi",
            3: "nk>answer\n",
            4: "plain answer\n",
            5: (
                "<tool_call>\n<function=weather>\n<parameter=city>\n"
                "Paris\n</parameter>\n</function>\n</tool_call>\n"
            ),
            7: "<tool_call><function=time></function></tool_call>",
            8: (
                "<tool_call><function=weather><parameter=city>"
                "3</parameter></function></tool_call>"
            ),
            9: (
                "<tool_call><function=weather></function></tool_call>"
                "<tool_call><function=time></function></tool_call>"
            ),
            10: '{"x":3}',
            11: (
                "<tool_call>\n<function=multi_agent_v1__spawn_agent>\n"
                "<parameter=message>\ninspect\n</parameter>\n"
                "</function>\n</tool_call>\n"
            ),
            12: '{"x":',
            13: ("<tool_call>\n<function=weather>\n<parameter=city>\nPar"),
            14: "first ",
            15: "second\n",
            16: ("<tool_call>\n<function=time>\n</function>\n</tool_call>\n"),
            17: "\n<tool_",
            18: (
                "call>\n<function=weather>\n<parameter=city>\n"
                "Paris\n</parameter>\n</function>\n</tool_call>\n"
            ),
            19: "<tool_ca",
            20: " \nalpha \t",
            21: "<tool_",
            22: (
                "call>\n<function=weather>\n<parameter=city>\n"
                "Paris\n</parameter>\n</function>\n</tool_call>"
            ),
            23: "\n beta \t\n",
            24: ("answer <<tool_call>\n<function=weather>\n<parameter=city>\nPar"),
            25: "nk>",
            26: "</think>",
            27: "answer\n",
            28: (
                "<tool_call>\n<function=weather>\n<parameter=city>\n"
                "3\n</parameter>\n</function>\n</tool_call>\n"
            ),
        }
        self.backend_tokenizer = _byte_backend(self.fragments)
        self.templates = []

    # Requests render as their generation prompt alone, a fixed prefix; the
    # source only has to be a template ChatTemplates can probe at startup.
    chat_template = (
        "{%- for message in messages %}"
        "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
    )

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        rendered = ""
        if kwargs.get("add_generation_prompt"):
            rendered = "<|im_start|>assistant\n<think>\n"
            if not kwargs.get("enable_thinking", True):
                rendered += "\n</think>\n\n"
        return rendered if kwargs.get("tokenize") is False else [101, 102]

    def __call__(self, text, **kwargs):
        return {"input_ids": [101, 102]}

    def decode(self, token_ids, **kwargs):
        return "".join(self.fragments[token] for token in token_ids)

    def convert_tokens_to_ids(self, token):
        return 26 if token == "</think>" else None

    def get_vocab(self):
        return self.backend_tokenizer.get_vocab()


class EndFailTokenizer(FakeTokenizer):
    def __init__(self):
        super().__init__()
        self.fragments[6] = "tail"
        self.backend_tokenizer = _byte_backend(self.fragments)
        self.tail_decodes = 0

    def decode(self, token_ids, **kwargs):
        if token_ids == [6]:
            self.tail_decodes += 1
            if self.tail_decodes == 1:
                raise RuntimeError("decode failed during end")
        return super().decode(token_ids, **kwargs)


class RenderFailTokenizer(FakeTokenizer):
    def apply_chat_template(self, messages, **kwargs):
        if any(
            isinstance(message.get("content"), str) and "\ud800" in message["content"]
            for message in messages
        ):
            raise TypeError("invalid surrogate")
        return super().apply_chat_template(messages, **kwargs)


class TemplateTokenizer(FakeTokenizer):
    """Render real HF/Jinja templates while keeping the test runtime's tokens."""

    def __init__(self, template):
        super().__init__()
        from transformers import PreTrainedTokenizerFast

        self.renderer = PreTrainedTokenizerFast(tokenizer_object=self.backend_tokenizer)
        self.renderer.chat_template = template

    @property
    def chat_template(self):
        return self.renderer.chat_template

    def apply_chat_template(self, messages, **kwargs):
        self.templates.append((messages, kwargs))
        return self.renderer.apply_chat_template(messages, **kwargs)


class ByteTemplateTokenizer(TemplateTokenizer):
    """Renders real templates and encodes each byte as one token, so tests
    can count exact prompt-prefix boundaries in a long render."""

    def __call__(self, text, **_kwargs):
        return {"input_ids": list(text.encode("utf-8"))}


class BlockingTokenizer(FakeTokenizer):
    """Holds each render until released, once armed after its chat template
    was probed."""

    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()
        self.release = threading.Event()
        self.entered = threading.Event()
        self.active = 0
        self.maximum_active = 0
        self.calls = 0
        self.armed = False

    def apply_chat_template(self, messages, **kwargs):
        if not self.armed:
            return super().apply_chat_template(messages, **kwargs)
        with self.lock:
            self.calls += 1
            self.active += 1
            self.maximum_active = max(self.maximum_active, self.active)
            if self.calls >= 2:
                self.entered.set()
        self.release.wait(2)
        try:
            return super().apply_chat_template(messages, **kwargs)
        finally:
            with self.lock:
                self.active -= 1


class PassthroughStreamer:
    def __init__(self, tokenizer, callback, *args, **_kwargs):
        self.tokenizer = tokenizer
        self.callback = callback
        self.stop_sequence = None

    def put_tokens(self, token_ids):
        text = self.tokenizer.decode(token_ids)
        if text:
            self.callback(text)

    def end(self):
        pass

    @staticmethod
    def count_reasoning_tokens(_enabled, _tool_calls=False):
        return 0


class SeededRandomChunkStreamer(PassthroughStreamer):
    def __init__(self, tokenizer, callback, *args, **kwargs):
        super().__init__(tokenizer, callback)
        self.random = random.Random(20260821)

    def put_tokens(self, token_ids):
        text = self.tokenizer.decode(token_ids)
        while text:
            length = self.random.randint(1, 4)
            self.callback(text[:length])
            text = text[length:]


class ByteLevelTestTokenizer:
    def __init__(self, raw_tokens):
        alphabet = _byte_alphabet()
        vocabulary = {"[UNK]": 0, "<eos>": 1}
        self.token_ids = []
        for raw in raw_tokens:
            token = "".join(alphabet[value] for value in raw)
            token_id = vocabulary.setdefault(token, len(vocabulary))
            self.token_ids.append(token_id)
        self.backend_tokenizer = Tokenizer(
            models.WordLevel(vocabulary, unk_token="[UNK]")
        )
        self.backend_tokenizer.add_special_tokens(["<eos>"])
        self.backend_tokenizer.decoder = decoders.ByteLevel()
        self.eos_token_id = vocabulary["<eos>"]

    def decode(self, token_ids, skip_special_tokens=True, **_kwargs):
        return self.backend_tokenizer.decode(
            token_ids, skip_special_tokens=skip_special_tokens
        )


class Plan:
    def __init__(
        self,
        batches=(),
        reason="stop",
        block=False,
        error=None,
        exception=None,
        delay=0,
        before_start=False,
        after_terminal=False,
        matched_tokens=1,
        logits=None,
    ):
        self.batches = list(batches)
        self.reason = reason
        self.error = error
        self.exception = exception
        self.delay = delay
        self.matched_tokens = matched_tokens
        self.logits = logits
        self.started = threading.Event()
        self.release = threading.Event()
        if not block:
            self.release.set()
        self.cancelled = threading.Event()
        self.start_release = threading.Event()
        self.terminal = threading.Event()
        self.terminal_release = threading.Event()
        if not before_start:
            self.start_release.set()
        if not after_terminal:
            self.terminal_release.set()


class FakeCall:
    def __init__(self, runtime, plan, request_id, request, on_event, on_complete):
        self.runtime = runtime
        self.plan = plan
        self.request_id = request_id
        self.request = request
        self.on_event = on_event
        self.on_complete = on_complete
        self.callback_error = None
        self.cancel_requested = False
        self._result = None
        self._error = None
        self._done = False
        self._lock = threading.Lock()

    @property
    def done(self):
        with self._lock:
            return self._done

    def emit(self, event):
        try:
            self.on_event(self, event)
        except Exception as error:
            if self.callback_error is None:
                self.callback_error = error
            self.cancel()

    def complete(self, *, result=None, error=None):
        with self._lock:
            if self._done:
                return False
            self._result = result
            self._error = error
            self._done = True
        self.on_complete(self)
        return True

    def result(self, _timeout=None):
        with self._lock:
            if not self._done:
                raise TimeoutError("fake current runtime call is not complete")
            if self._error is not None:
                raise self._error
            return self._result

    def cancel(self):
        with self._lock:
            if self._done or self.cancel_requested:
                return False
            self.cancel_requested = True
        self.runtime.cancel_count += 1
        self.plan.cancelled.set()
        self.plan.start_release.set()
        self.plan.release.set()
        self.plan.terminal_release.set()
        return True


class FakeRuntime:
    def __init__(self, *plans):
        self.plans = list(plans)
        self.requests = []
        self.calls = []
        self.cancel_count = 0
        self.closed = False
        self.ready = True
        self.pending_limit = 32
        self.restart_count = 0
        self.last_crash_trace = None
        self.status_event = native_peer.status_event()
        self.threads = []
        self.corpus_docs = []

    def corpus_append(self, tokens, session=0):
        self.corpus_docs.append(tuple(tokens))

    @property
    def pending_count(self):
        return sum(not call.done for call in self.calls)

    def mask_stats(self):
        return {
            "calls": 0,
            "queue_ms_total": 0.0,
            "eval_ms_total": 0.0,
            "eval_ms_max": 0.0,
        }

    def forced_stats(self):
        return {"spans_pushed": 0, "tokens_pushed": 0}

    def status(self, timeout=5.0):
        if timeout <= 0:
            raise ValueError("status timeout must be positive")
        return self.status_event

    def submit(self, request, *, on_event, on_complete):
        if self.pending_count >= self.pending_limit:
            raise api.engine_runtime.PendingLimitExceeded(
                "fake current runtime runtime is full"
            )
        plan = self.plans.pop(0) if self.plans else Plan([[4]])
        call = FakeCall(
            self,
            plan,
            len(self.calls) + 1,
            request,
            on_event,
            on_complete,
        )
        self.calls.append(call)
        self.requests.append(request)
        thread = threading.Thread(target=self._run, args=(call,), daemon=True)
        self.threads.append(thread)
        thread.start()
        return call

    def submit_batch(self, requests, on_events, on_completes):
        """The score-batch contract: serialize one shared-prefix frame, then
        admit each request through the ordinary submit path."""
        frame = native_wire.ScoreBatchFrame(
            priority=requests[0].frame.priority,
            absolute_deadline_unix_micros=1,
            remaining_deadline_micros=1,
            prefix_tokens=requests[0].frame.prefix_tokens,
            items=tuple(
                native_wire.ScoreBatchItem(
                    request_id=len(self.calls) + index + 1,
                    suffix_tokens=request.frame.prompt_tokens,
                    score_tokens=tuple(request.frame.score_tokens),
                )
                for index, request in enumerate(requests)
            ),
        )
        native_wire.serialize_message(frame)
        return [
            self.submit(request, on_event=on_event, on_complete=on_complete)
            for request, on_event, on_complete in zip(
                requests, on_events, on_completes
            )
        ]

    def _run(self, call):
        plan = call.plan
        request = call.request
        plan.start_release.wait(2)
        if call.done:
            return
        call.emit(native_wire.StartEvent(call.request_id, 0, plan.matched_tokens))
        plan.started.set()
        plan.release.wait(2)
        if plan.exception:
            call.complete(error=plan.exception)
            return
        if plan.error:
            call.complete(error=api_errors.ConstraintError(plan.error))
            return
        completion = 0
        if not plan.cancelled.is_set():
            offset = 0
            for batch in plan.batches:
                if plan.cancelled.is_set():
                    break
                tokens = tuple(batch)
                call.emit(native_wire.TokensEvent(call.request_id, offset, tokens))
                offset += len(tokens)
                completion += len(tokens)
                plan.cancelled.wait(plan.delay)
        reason = (
            native_wire.FinishReason.CANCELLED
            if plan.cancelled.is_set()
            else {
                "stop": native_wire.FinishReason.STOP,
                "length": native_wire.FinishReason.LENGTH,
            }[plan.reason]
        )
        plan.terminal.set()
        plan.terminal_release.wait(2)
        if reason == native_wire.FinishReason.CANCELLED:
            completion = 0
        done = native_wire.DoneEvent(
            call.request_id,
            reason,
            len(request.frame.prefix_tokens) + len(request.frame.prompt_tokens),
            completion,
            1_000,
            2_000,
            3_000,
            0,
            0,
            tuple(plan.logits) if plan.logits is not None else (),
        )
        call.complete(result=done)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.ready = False
        for call in self.calls:
            call.cancel()
        for thread in self.threads:
            thread.join(2)


class FakeConstraintFactory:
    def __init__(self):
        self.grammars = []

    def create(self, grammar, *, timeout=None, prefixes=None):
        self.grammars.append(grammar)
        return SimpleNamespace(commit=lambda _tokens: None, finish=lambda: None)

    def stats(self):
        return {}


class PassThroughConstraintFactory:
    """Leaves generation unconstrained, for tests that do not check grammars."""

    def create(self, grammar, *, timeout=None, prefixes=None):
        return None

    def stats(self):
        return {}


def main_args(**overrides):
    """Parsed command-line arguments for main() tests."""
    return SimpleNamespace(
        **{
            "assembly_dir": "model",
            "tokenizer": "tokenizer",
            "model": "test-model",
            "served_model_name": [],
            "announce_served_name": False,
            "default_reasoning_effort": None,
            "max_context": None,
            "max_memory": None,
            "idle_release": None,
            "max_cache_disk": 0,
            "persistent_cache": False,
            "cache_dir": None,
            "decode_share": None,
            "disable_ane": False,
            "recalibrate_ane": False,
            "moe_union": None,
            "canvas_profile": "paper",
            "shared_prefix_state": True,
            "branch_checkpoint_state": False,
            "max_image_pixels": images.MAX_PIXELS,
            "request_timeout": None,
            "queue_size": 1,
            "host": "127.0.0.1",
            "allowed_host": [],
            "allowed_origin": [],
            "api_key": None,
            "allow_idle_sleep": False,
            "no_webui": False,
            "max_request_size": serve_options.DEFAULT_MAX_REQUEST_BYTES,
            "port": 0,
            "binary": "richengine",
            "kv_format": "int4",
            "weight_layout": "auto",
            "models_dir": None,
            "unload_idle": None,
            **overrides,
        }
    )


def make_frontend(
    tokenizer, *args, constraint_factory=None, thinking_codec=None, **options
):
    """A frontend over the tokenizer, with its chat templates probed as
    startup probes them. Unless a test passes its own, generation is
    unconstrained and thinking is signed with a fresh key."""
    if constraint_factory is None:
        constraint_factory = PassThroughConstraintFactory()
    if thinking_codec is None:
        thinking_codec = ThinkingCodec()
    return request_frontend.Frontend(
        tokenizer,
        *args,
        constraint_factory=constraint_factory,
        chat_templates=ChatTemplates(tokenizer),
        thinking_codec=thinking_codec,
        **options,
    )


def no_signed_thinking(signature):
    """The thinking resolver for converted requests that carry no signature."""
    raise AssertionError(f"unexpected thinking signature {signature!r}")


class Harness:
    def __init__(
        self,
        runtime,
        tokenizer=None,
        queue_size=4,
        timeout=2,
        max_context=128,
        model="test-model",
        request_logger=lambda _record: None,
        constraint_factory=None,
        io_timeout=None,
        thinking_codec=None,
        api_key=None,
        webui=True,
        max_request_bytes=serve_options.DEFAULT_MAX_REQUEST_BYTES,
        host="127.0.0.1",
        allowed_hosts=(),
        allowed_origins=(),
        vision=True,
        **frontend_options,
    ):
        self.tokenizer = tokenizer or FakeTokenizer()
        runtime.pending_limit = queue_size
        self.backend = backend_api.NativeBackend(
            runtime, self.tokenizer, request_logger=request_logger
        )
        self.app = make_frontend(
            self.tokenizer,
            self.backend,
            model,
            max_context,
            timeout,
            2,
            constraint_factory=constraint_factory,
            thinking_codec=thinking_codec,
            vision=vision,
            **frontend_options,
        )
        # The chat templates are probed once, before the frontend is built;
        # keep only request renders in a recording tokenizer.
        if isinstance(getattr(self.tokenizer, "templates", None), list):
            self.tokenizer.templates.clear()
        self.server = api.FrontendServer(
            (host, 0),
            self.app,
            request_capacity=queue_size,
            api_key=api_key,
            webui=webui,
            max_request_bytes=max_request_bytes,
            allowed_hosts=allowed_hosts,
            allowed_origins=map(parse_allowed_origin, allowed_origins),
        )
        # The server reads HTTP_IO_TIMEOUT per connection. A harness given its
        # own holds it until close(); patching only once setup has succeeded
        # never leaves it patched.
        self._io_timeout = None
        if io_timeout is not None:
            self._io_timeout = mock.patch.object(api, "HTTP_IO_TIMEOUT", io_timeout)
            self._io_timeout.start()
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        if headers is None:
            headers = {"Content-Type": "application/json"} if body is not None else {}
        data = json.dumps(body) if body is not None else None
        connection.request(method, path, data, headers)
        response = connection.getresponse()
        payload = response.read()
        connection.close()
        return response.status, response.getheader("Content-Type"), payload

    def raw_post(self, payload, length):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        connection.putrequest("POST", "/v1/chat/completions")
        connection.putheader("Content-Type", "application/json")
        connection.putheader("Content-Length", str(length))
        connection.endheaders(payload)
        response = connection.getresponse()
        body = response.read()
        connection.close()
        return response.status, body

    def open_stream(self, path, body):
        connection = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        connection.request(
            "POST",
            path,
            json.dumps(body),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        return connection, response

    def close(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()
        self.backend.close()
        if self._io_timeout is not None:
            self._io_timeout.stop()


class ServerTest(unittest.TestCase):
    def setUp(self):
        self.harnesses = []

    def tearDown(self):
        for harness in reversed(self.harnesses):
            harness.close()

    def harness(self, runtime, **kwargs):
        harness = Harness(runtime, **kwargs)
        self.harnesses.append(harness)
        return harness

    def test_expected_client_disconnect_does_not_print_server_traceback(self):
        harness = self.harness(FakeRuntime())
        with mock.patch.object(api.ThreadingHTTPServer, "handle_error") as parent:
            with mock.patch.object(
                api.sys,
                "exc_info",
                return_value=(ConnectionResetError, ConnectionResetError(), None),
            ):
                harness.server.handle_error(None, ("127.0.0.1", 1))
            parent.assert_not_called()

            unexpected = RuntimeError("unexpected")
            with mock.patch.object(
                api.sys,
                "exc_info",
                return_value=(RuntimeError, unexpected, None),
            ):
                harness.server.handle_error(None, ("127.0.0.1", 1))
            parent.assert_called_once()

    def test_constraint_factory_caches_pristine_matchers_with_lru(self):
        testcase = self

        class Matcher:
            builds = []

            @staticmethod
            def validate_grammar(grammar, tokenizer):
                testcase.assertEqual(tokenizer, "guidance-tokenizer")
                return "invalid" if grammar == "bad" else None

            def __init__(self, tokenizer, grammar, log_level=0):
                testcase.assertEqual((tokenizer, log_level), ("guidance-tokenizer", 0))
                self.grammar = grammar
                self.builds.append(grammar)

            def is_error(self):
                return False

            def deep_copy(self):
                return SimpleNamespace(grammar=self.grammar, copy=True)

        self.enterContext(
            mock.patch.object(generation_constraints.ConstraintFactory, "CACHE_SIZE", 2)
        )
        with (
            mock.patch(
                "server.constraints.guidance_tokenizer",
                return_value="guidance-tokenizer",
            ),
            mock.patch("server.constraints.LLMatcher", Matcher),
            mock.patch("server.constraints.LLExecutor", return_value="executor"),
            mock.patch(
                "server.constraints.TokenConstraint",
                side_effect=lambda *args, **_kwargs: (args[0], args[1]),
            ),
        ):
            factory = generation_constraints.ConstraintFactory(
                object(), generation_constraints.TokenizerContract(0, (), "", 0)
            )
            first = factory.create("one")
            second = factory.create("one")
            factory.create("two")
            factory.create("three")
            factory.create("one")
            with self.assertRaisesRegex(api.APIError, "invalid"):
                factory.create("bad")

        self.assertIsNot(first[0], second[0])
        self.assertEqual(Matcher.builds, ["one", "two", "three", "one"])
        self.assertEqual(
            factory.stats(),
            {
                "entries": 2,
                "capacity": 2,
                "source_bytes": 8,
                "source_budget_bytes": factory.CACHE_SOURCE_BYTES,
                "hits": 1,
                "misses": 4,
            },
        )

    def test_constraint_factory_shares_concurrent_cold_grammar_build(self):
        class Matcher:
            builds = 0

            @staticmethod
            def validate_grammar(_grammar, _tokenizer):
                return None

            def __init__(self, _tokenizer, grammar, log_level=0):
                self.grammar = grammar
                type(self).builds += 1

            def is_error(self):
                return False

            def deep_copy(self):
                return SimpleNamespace(grammar=self.grammar)

        with (
            mock.patch("server.constraints.guidance_tokenizer", return_value=object()),
            mock.patch("server.constraints.LLMatcher", Matcher),
            mock.patch("server.constraints.LLExecutor", return_value=object()),
            mock.patch(
                "server.constraints.TokenConstraint",
                side_effect=lambda matcher, *_args, **_kwargs: matcher,
            ),
        ):
            factory = generation_constraints.ConstraintFactory(
                object(), generation_constraints.TokenizerContract(0, (), "", 0)
            )
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
                results = list(executor.map(factory.create, ["shared"] * 4))

        self.assertTrue(all(result.grammar == "shared" for result in results))
        self.assertEqual(Matcher.builds, 1)
        self.assertEqual(factory.stats()["hits"], 3)

    def test_constraint_factory_checks_prefixes_when_it_compiles(self):
        class Matcher:
            @staticmethod
            def validate_grammar(_grammar, _tokenizer):
                return None

            def __init__(self, _tokenizer, grammar, log_level=0):
                self.grammar = grammar

            def is_error(self):
                return False

            def deep_copy(self):
                return self

            def consume_tokens(self, tokens):
                return tokens != [9]

        compiled = []

        def prefixes(*extra):
            compiled.append(extra)
            return [([1], "fine"), *extra]

        with (
            mock.patch("server.constraints.guidance_tokenizer", return_value=object()),
            mock.patch("server.constraints.LLMatcher", Matcher),
            mock.patch("server.constraints.LLExecutor", return_value=object()),
            mock.patch(
                "server.constraints.TokenConstraint",
                side_effect=lambda matcher, *_args, **_kwargs: matcher,
            ),
        ):
            factory = generation_constraints.ConstraintFactory(
                object(), generation_constraints.TokenizerContract(0, (), "", 0)
            )
            for _ in range(2):
                with self.assertRaisesRegex(api.APIError, "^too wide$") as caught:
                    factory.create("wide", prefixes=lambda: prefixes(([9], "too wide")))
                self.assertEqual(caught.exception.status, 400)
            factory.create("narrow", prefixes=prefixes)
            factory.create("narrow", prefixes=prefixes)

        # A failing grammar is not cached; a cached one is not checked again.
        self.assertEqual(compiled, [(([9], "too wide"),)] * 2 + [()])
        self.assertEqual(list(factory.cache), ["narrow"])

    @staticmethod
    def openai_client(harness):
        host, port = harness.server.server_address
        return OpenAI(
            api_key="test",
            base_url=f"http://{host}:{port}/v1",
            max_retries=0,
            timeout=3,
        )

    @staticmethod
    def body(**extra):
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0,
        }
        body.update(extra)
        return body

    @staticmethod
    def responses_body(**extra):
        body = {
            "model": "test-model",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "hello"}],
                }
            ],
            "temperature": 0,
        }
        body.update(extra)
        return body

    @staticmethod
    def anthropic_body(**extra):
        body = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
            "temperature": 0,
        }
        body.update(extra)
        return body

    @staticmethod
    def next_sse_data(response):
        data = []
        while True:
            raw = response.readline()
            if not raw:
                return None
            line = raw.decode().rstrip("\r\n")
            if not line:
                if data:
                    return "\n".join(data)
                continue
            if line.startswith("data:"):
                data.append(line[5:].lstrip())

    @staticmethod
    def response_events(payload):
        events = []
        for block in payload.decode().strip().split("\n\n"):
            lines = block.splitlines()
            event = next(line[7:] for line in lines if line.startswith("event: "))
            data = json.loads(
                next(line[6:] for line in lines if line.startswith("data: "))
            )
            if data["type"] != event:
                raise AssertionError(f"SSE event mismatch: {event} != {data['type']}")
            events.append(data)
        return events

    def _post_in_thread(self, harness, body=None):
        if body is None:
            body = self.body()
        result = []

        def run():
            try:
                result.append(
                    harness.request("POST", "/v1/chat/completions", body)
                )
            except BaseException as error:
                result.append(error)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, result

    @staticmethod
    def _join_thread(thread, result):
        thread.join(2)
        if thread.is_alive():
            raise AssertionError("request thread did not finish")
        if isinstance(result[0], BaseException):
            raise result[0]
        return result[0]

    def test_drain_lets_started_request_finish_and_rejects_new(self):
        plan = Plan([[4], [5]], block=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(runtime)
        thread, result = self._post_in_thread(harness)
        self.assertTrue(plan.started.wait(1))

        drain_thread = threading.Thread(
            target=harness.backend.drain, args=(2,), daemon=True
        )
        drain_thread.start()
        deadline = time.monotonic() + 1
        while not harness.backend.is_closing() and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(harness.backend.is_closing())
        self.assertEqual(harness.request("GET", "/ready")[0], 503)
        status, _content_type, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload)["error"]["code"], "server_shutdown")
        self.assertFalse(runtime.calls[0].cancel_requested)

        plan.release.set()
        status, _content_type, _payload = self._join_thread(thread, result)
        self.assertEqual(status, 200)
        drain_thread.join(2)
        self.assertFalse(drain_thread.is_alive())
        self.assertTrue(runtime.closed)

    def test_drain_lets_started_stream_finish(self):
        plan = Plan([[4], [5]], block=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(runtime)
        thread, result = self._post_in_thread(harness, self.body(stream=True))
        self.assertTrue(plan.started.wait(1))

        drain_thread = threading.Thread(
            target=harness.backend.drain, args=(2,), daemon=True
        )
        drain_thread.start()
        plan.release.set()
        status, content_type, payload = self._join_thread(thread, result)
        self.assertEqual((status, content_type), (200, "text/event-stream"))
        events = [
            line[6:]
            for line in payload.decode().splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        self.assertNotIn("server_shutdown", payload.decode())
        drain_thread.join(2)
        self.assertFalse(drain_thread.is_alive())

    def test_drain_fails_request_waiting_for_native_admission(self):
        plan = Plan([[4]], before_start=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(runtime)
        thread, result = self._post_in_thread(harness)
        deadline = time.monotonic() + 1
        while not runtime.calls and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertTrue(runtime.calls)

        harness.backend.begin_drain()
        status, _content_type, payload = self._join_thread(thread, result)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload)["error"]["code"], "server_shutdown")
        self.assertTrue(runtime.calls[0].cancel_requested)

    def test_drain_timeout_forces_started_request(self):
        plan = Plan([[4], [5]], block=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(runtime)
        thread, result = self._post_in_thread(harness)
        self.assertTrue(plan.started.wait(1))

        harness.backend.drain(0.02)
        status, _content_type, payload = self._join_thread(thread, result)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload)["error"]["code"], "server_shutdown")
        self.assertTrue(runtime.calls[0].cancel_requested)
        self.assertTrue(runtime.closed)

    def test_close_still_cancels_started_request_immediately(self):
        plan = Plan([[4], [5]], block=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(runtime)
        thread, result = self._post_in_thread(harness)
        self.assertTrue(plan.started.wait(1))

        harness.backend.close()
        status, _content_type, payload = self._join_thread(thread, result)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload)["error"]["code"], "server_shutdown")
        self.assertTrue(runtime.calls[0].cancel_requested)

    def test_preparation_waiter_fails_promptly_when_shutdown_starts(self):
        closing = threading.Event()
        backend = SimpleNamespace(is_closing=closing.is_set)
        app = make_frontend(
            FakeTokenizer(), backend, "test-model", 128, 10, 1, vision=True
        )
        self.assertTrue(app.preparation_slots.acquire(timeout=1))
        errors = []

        def wait_for_preparation():
            try:
                with app._preparation(FOREVER):
                    pass
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=wait_for_preparation, daemon=True)
        thread.start()
        deadline = time.monotonic() + 1
        while not app.preparation_waiting and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(app.preparation_waiting, 1)

        closing.set()
        thread.join(1)
        app.preparation_slots.release()
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(errors[0], api.APIError)
        self.assertEqual(errors[0].code, "server_shutdown")
        self.assertEqual(app.preparation_waiting, 0)

    def test_callback_streamer_emits_no_space_text_before_end(self):
        for raw_tokens in (
            [b"abcdefghijklmnop", b"qrst", b"uv", b"wx"],
            [b'{"', b"abcdefgh", b"ij", b'":', b"1234", b"567890", b"}"],
        ):
            tokenizer = ByteLevelTestTokenizer(raw_tokens)
            chunks = []
            streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
            for token_id in tokenizer.token_ids:
                streamer.put_tokens([token_id])
            expected = tokenizer.decode(tokenizer.token_ids)
            self.assertGreater(len(chunks), 1)
            self.assertEqual("".join(chunks), expected)
            before_end = list(chunks)
            streamer.end()
            self.assertEqual(chunks, before_end)

    def test_reasoning_tokens_end_where_the_splitter_ends_reasoning(self):
        # A call-open token ends the reasoning where a call may follow and its
        # text opens one; a </think> ends it always.
        think_end = tool_schema.THINK_END_TOKEN_ID
        call = tool_schema.TOOL_CALL_OPEN_TOKEN_ID
        texts = {
            1: "a",
            2: " b",
            3: "\n<function=",
            call: "<tool_call>",
            think_end: "</think>",
        }
        tokenizer = SimpleNamespace(
            backend_tokenizer=None,
            decode=lambda ids: "".join(texts[token] for token in ids),
        )
        for token_ids, tool_calls, expected in (
            ([1, 2, think_end, 1], False, 2),
            ([1, call, 3, think_end], False, 3),
            ([1, call, 3, think_end], True, 1),
            ([1, call, 2, think_end], True, 3),
            ([1, 2], True, 2),
        ):
            with self.subTest(token_ids=token_ids, tool_calls=tool_calls):
                streamer = backend_api.CallbackStreamer(tokenizer, lambda *_: None)
                streamer.token_ids = token_ids
                self.assertEqual(
                    streamer.count_reasoning_tokens(True, tool_calls), expected
                )
                self.assertEqual(streamer.count_reasoning_tokens(False, True), 0)

    def test_callback_streamer_matches_one_shot_for_random_token_batches(self):
        family = "👨‍👩‍👧‍👦".encode()
        cases = (
            [bytes([value]) for value in family],
            [
                b"e",
                b"\xcc",
                b"\x81",
                b" + ",
                *[bytes([value]) for value in "中文".encode()],
            ],
            [b"prefix", b" ", b"suffix"],
            [b"\xf0", b"\x9f"],
        )
        for case_index, raw_tokens in enumerate(cases):
            tokenizer = ByteLevelTestTokenizer(raw_tokens)
            token_ids = list(tokenizer.token_ids)
            token_ids.insert(max(1, len(token_ids) // 2), tokenizer.eos_token_id)
            # The one-shot decode, less a character the output ends inside.
            expected = tokenizer.decode(token_ids).rstrip("\ufffd")
            for seed in range(50):
                randomizer = random.Random(seed)
                chunks = []
                streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
                offset = 0
                while offset < len(token_ids):
                    size = randomizer.randint(1, min(7, len(token_ids) - offset))
                    streamer.put_tokens(token_ids[offset : offset + size])
                    offset += size
                streamer.end()
                self.assertEqual("".join(chunks), expected, (raw_tokens, seed))
                if case_index == 0:
                    self.assertNotIn("�", "".join(chunks))

        tokenizer = ByteLevelTestTokenizer([bytes([value]) for value in range(256)])
        for seed in range(100):
            randomizer = random.Random(seed)
            token_ids = [
                tokenizer.token_ids[randomizer.randrange(256)]
                for _ in range(randomizer.randint(1, 128))
            ]
            for _ in range(randomizer.randrange(4)):
                token_ids.insert(
                    randomizer.randrange(len(token_ids) + 1), tokenizer.eos_token_id
                )
            chunks = []
            streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
            offset = 0
            while offset < len(token_ids):
                size = randomizer.randint(1, min(11, len(token_ids) - offset))
                streamer.put_tokens(token_ids[offset : offset + size])
                offset += size
            streamer.end()
            self.assertEqual(
                "".join(chunks), tokenizer.decode(token_ids).rstrip("\ufffd"), seed
            )

    def test_callback_streamer_drops_a_character_the_output_ends_inside(self):
        # "é" is b"\xc3\xa9". Output that ends after its first byte decodes it
        # to U+FFFD, which is dropped; one that text follows stays.
        tokenizer = ByteLevelTestTokenizer([b"caf", b"\xc3", b" noir"])
        caf, lead, noir = tokenizer.token_ids
        for incremental in (True, False):
            for token_ids, expected in (
                ([caf, lead], "caf"),
                ([caf, lead, noir, lead], "caf\ufffd noir"),
            ):
                chunks = []
                streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
                if not incremental:
                    # As an invalid DecodeStream prefix leaves it: the end
                    # decodes the whole output.
                    streamer.decode_stream = None
                streamer.put_tokens(token_ids)
                streamer.end()
                self.assertEqual("".join(chunks), expected)

    def test_callback_streamer_reconciles_an_invalid_decoder_prefix(self):
        tokenizer = ByteLevelTestTokenizer([b'{"', b"value", b'":', b"123", b"}"])
        chunks = []
        streamer = backend_api.CallbackStreamer(tokenizer, chunks.append)
        streamer.decode_stream = SimpleNamespace(
            step=mock.Mock(side_effect=ValueError("Invalid prefix encountered"))
        )
        streamer.put_tokens(tokenizer.token_ids)
        self.assertEqual(chunks, [])
        streamer.end()
        self.assertEqual("".join(chunks), tokenizer.decode(tokenizer.token_ids))

    def test_callback_streamer_stops_across_token_boundaries(self):
        tokenizer = ByteLevelTestTokenizer([b"alpha <ST", b"OP>hidden", b" trailing"])
        chunks = []
        stopped = []
        streamer = backend_api.CallbackStreamer(
            tokenizer,
            chunks.append,
            ("<STOP>", "unused"),
            lambda: stopped.append(True),
        )
        streamer.put_tokens(tokenizer.token_ids)
        streamer.end()
        self.assertEqual("".join(chunks), "alpha ")
        self.assertEqual(stopped, [True])
        self.assertEqual(streamer.stop_sequence, "<STOP>")

    def test_models_and_nonstream_reasoning(self):
        runtime = FakeRuntime(Plan([[1], [2], [3]]))
        harness = self.harness(runtime)
        status, content_type, payload = harness.request("GET", "/classic")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/html; charset=utf-8")
        self.assertIn(b"/v1/chat/completions", payload)
        for effort in (b"xhigh", b"medium", b"low", b"none"):
            self.assertIn(b'value="' + effort + b'"', payload)
        for label in (b"XHigh", b"Medium", b"Low", b"Off"):
            self.assertIn(b">" + label + b"</option>", payload)
        for label in (b"RichEngine", b"New chat", b"Recents"):
            self.assertIn(label, payload)
        self.assertIn(b"reasoning_effort", payload)
        self.assertIn(b"include_usage", payload)
        self.assertIn(b"tokens_per_second", payload)
        self.assertIn(b"allowedEfforts.has(savedEffort)", payload)
        self.assertIn(b"function storageGet", payload)
        self.assertIn(b"function storageSet", payload)
        self.assertIn(b"JSON.parse(storageGet(storeKey))", payload)
        self.assertIn(
            b"Chat still works if browser storage is full or disabled", payload
        )
        self.assertIn(b"function cleanMessage", payload)
        self.assertIn(b"if (input.value === '') input.value = text", payload)
        self.assertIn(b'id="image-input"', payload)
        self.assertIn(b'accept="image/*"', payload)
        self.assertIn(b"reader.readAsDataURL(file)", payload)
        self.assertIn(b"type: 'image_url'", payload)
        self.assertIn(b"input.addEventListener('paste'", payload)
        self.assertIn(b"className = 'waiting'", payload)
        self.assertIn(b"Generating response", payload)
        self.assertIn(b"@keyframes spin", payload)

        status, _, payload = harness.request("GET", "/health")
        self.assertEqual((status, json.loads(payload)), (200, {"status": "ok"}))
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual((status, json.loads(payload)), (200, {"status": "ready"}))
        status, _, payload = harness.request("GET", "/status")
        snapshot = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(snapshot["schema_version"], native_wire.STATUS_SCHEMA_VERSION)
        self.assertIs(snapshot["ready"], True)
        self.assertEqual(snapshot["memory_pressure"], "normal")
        self.assertNotIn("weight_layout", snapshot)
        self.assertIs(snapshot["metal"]["healthy"], True)
        self.assertEqual(
            snapshot["transport"],
            {
                "ready": True,
                "recovering": False,
                "stopped": False,
                "pending": 0,
                "pending_limit": 4,
                "restarts": 0,
                "last_crash_trace": None,
                "status_stale": False,
                "status_age_ms": 0.0,
            },
        )

        runtime.status_event = native_peer.status_event(
            2,
            requests={"submitted": 7, "completed": 5},
            admission={
                "waiting_memory": 2,
                "waiting_concurrency": 1,
                "held_behind_refusal": 4,
                "restoring": 1,
                "suspended": 1,
                "oldest_wait_ms": 1250.0,
            },
            scheduler={
                "queued": 1,
                "waiting_resources": 3,
                "waiting_prefix": 2,
                "prefilling": 2,
                "decoding": 1,
                "waiting_mask": 0,
                "prefill_batches": 10,
                "prefill_rows": 2048,
                "decode_batches": 7,
                "decode_batches_by_width": {
                    "b1": 1,
                    "b2": 2,
                    "b3": 3,
                    "b4": 1,
                },
            },
            kv={
                "pages_allocated": 8,
                "pages_active": 4,
                "pages_cache": 4,
                "pages_free": 2,
                "allocated_bytes": 8192,
                "extent_allocate_max_ms": 2.5,
                "extent_release_max_ms": 0.75,
                "extent_compact_max_ms": 1.5,
            },
            state={
                "entries": 2,
                "pinned": 1,
                "in_use": 1,
                "in_use_evictions": 3,
                "bytes": 4096,
                "active_lanes": 2,
                "publications": 3,
                "evictions": 1,
            },
            cache={
                "hits": 7,
                "cold_misses": 4,
                "reused_tokens": 1024,
                "lazy_junctions": 2,
                "priority_suspensions": 3,
            },
            draft_context={
                "target_prefill_rows": 10000,
                "prompt_end_rows": 2048,
                "materialization_rows": 31,
                "avoided_rows": 7921,
                "restore_skipped": 1,
                "resets": 2,
            },
            constraint_masks={
                "overlap_batches": 5,
                "overlap_requests": 8,
                "last_target_forward_gpu_ms": 72.5,
                "total_target_forward_gpu_ms": 250.0,
                "last_residual_wait_ms": 1.5,
                "total_residual_wait_ms": 12.0,
            },
            memory_actual={
                "current_bytes": 700,
                "peak_bytes": 800,
            },
            memory_governor={"limit_bytes": 1000, "headroom_bytes": 200},
            metrics={
                "ttft_ms": {"p50": 10.0, "p95": 12.5, "samples": 5},
                "prefill_input_tokens": 2048,
                "prefill_wall_ms": 500.0,
                "prefill_tokens_per_second": 4096.0,
                "decode_output_tokens": 32,
                "decode_wall_ms": 64.0,
                "decode_cycle_ms": 80.0,
                "decode_tokens_per_second": 500.0,
                "draft_acceptance_rate": 0.875,
                "capacity_failures": 1,
                "metal_failures": 2,
            },
        )
        status, content_type, payload = harness.request("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/plain; version=0.0.4; charset=utf-8")
        metrics = payload.decode().splitlines()
        self.assertIn("richengine_ready 1", metrics)
        self.assertIn('richengine_memory_pressure{state="normal"} 1', metrics)
        self.assertIn('richengine_weight_layout_info{layout="block"} 0', metrics)
        self.assertIn('richengine_weight_layout_info{layout="affine"} 0', metrics)
        self.assertIn("richengine_requests_submitted_total 7", metrics)
        self.assertIn("richengine_scheduler_waiting_resources 3", metrics)
        self.assertIn("richengine_scheduler_waiting_prefix 2", metrics)
        self.assertIn("richengine_admission_waiting_memory 2", metrics)
        self.assertIn("richengine_admission_waiting_concurrency 1", metrics)
        self.assertIn("richengine_admission_held_behind_refusal 4", metrics)
        self.assertIn("richengine_admission_restoring 1", metrics)
        self.assertIn("richengine_admission_suspended 1", metrics)
        self.assertIn("richengine_admission_oldest_wait_milliseconds 1250.0", metrics)
        self.assertIn("richengine_scheduler_prefill_rows_total 2048", metrics)
        self.assertIn("richengine_scheduler_decode_b3_total 3", metrics)
        self.assertIn("richengine_kv_pages_allocated 8", metrics)
        self.assertIn("richengine_kv_free_allocated_pages 2", metrics)
        self.assertFalse(
            [line for line in metrics if "richengine_kv_pages_free" in line]
        )
        self.assertIn("richengine_kv_allocated_bytes 8192", metrics)
        self.assertIn("richengine_kv_extent_allocate_max_milliseconds 2.5", metrics)
        self.assertIn("richengine_kv_extent_release_max_milliseconds 0.75", metrics)
        self.assertIn("richengine_kv_extent_compact_max_milliseconds 1.5", metrics)
        self.assertFalse([line for line in metrics if "_max_ms " in line])
        self.assertIn("richengine_state_entries 2", metrics)
        self.assertIn("richengine_state_in_use 1", metrics)
        self.assertIn("richengine_state_in_use_evictions_total 3", metrics)
        self.assertIn("richengine_state_active_lanes 2", metrics)
        self.assertIn("richengine_cache_hits_total 7", metrics)
        self.assertIn("richengine_cache_cold_misses_total 4", metrics)
        self.assertIn("richengine_cache_reused_tokens_total 1024", metrics)
        self.assertIn("richengine_cache_lazy_junctions_total 2", metrics)
        self.assertIn("richengine_cache_priority_suspensions_total 3", metrics)
        self.assertIn("richengine_target_prefill_rows_total 10000", metrics)
        self.assertIn("richengine_draft_context_prompt_end_rows_total 2048", metrics)
        self.assertIn("richengine_draft_context_avoided_rows_total 7921", metrics)
        self.assertIn("richengine_draft_state_restore_skipped_total 1", metrics)
        self.assertIn("richengine_constraint_mask_overlap_batches_total 5", metrics)
        self.assertIn("richengine_constraint_mask_overlap_requests_total 8", metrics)
        self.assertIn(
            "richengine_constraint_mask_target_forward_gpu_milliseconds 72.5", metrics
        )
        self.assertIn(
            "richengine_constraint_mask_residual_wait_milliseconds 1.5", metrics
        )
        self.assertIn("richengine_prefill_input_tokens_total 2048", metrics)
        self.assertIn("richengine_prefill_tokens_per_second 4096.0", metrics)
        self.assertIn("richengine_decode_output_tokens_total 32", metrics)
        self.assertIn("richengine_decode_wall_milliseconds_total 64.0", metrics)
        self.assertIn("richengine_decode_cycle_milliseconds_total 80.0", metrics)
        self.assertIn("richengine_decode_tokens_per_second 500.0", metrics)
        self.assertIn("richengine_capacity_failures_total 1", metrics)
        self.assertIn("richengine_metal_failures_total 2", metrics)
        self.assertIn("richengine_response_store_entries 0", metrics)
        self.assertIn("richengine_memory_headroom_bytes 200", metrics)
        self.assertIn("richengine_ttft_p95_milliseconds 12.5", metrics)
        self.assertIn("richengine_draft_acceptance_ratio 0.875", metrics)

        status, _, payload = harness.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        model = json.loads(payload)["data"][0]
        self.assertEqual(model["id"], "test-model")
        self.assertEqual(model["owned_by"], "richengine")

        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(seed=7)
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        message = response["choices"][0]["message"]
        self.assertEqual(message["reasoning_content"], "because ")
        self.assertEqual(message["content"], "answer\n")
        self.assertEqual(
            response["usage"],
            {
                "prompt_tokens": 2,
                "completion_tokens": 3,
                "total_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 1},
                "completion_tokens_details": {"reasoning_tokens": 3},
                "draft_tokens_details": {
                    "drafted_tokens": 0,
                    "accepted_draft_tokens": 0,
                    "draft_acceptance_rate": None,
                },
            },
        )
        self.assertEqual(response["metrics"]["prefill"], {"tokens": 1})
        self.assertEqual(
            response["metrics"]["decode"],
            {"tokens": 2, "drafted_tokens": 0, "accepted_draft_tokens": 0},
        )
        self.assertEqual(
            response["metrics"]["request_latency"],
            {
                "start_to_first_token_ms": 1.0,
                "first_token_to_done_ms": 2.0,
                "wall_ms": 3.0,
                "ttft_ms": 1.0,
                "queue_to_start_ms": 0.0,
                "stream_tokens_per_second": 1000.0,
            },
        )
        self.assertNotIn("tokens_per_second", response["metrics"])
        self.assertNotIn("speculative", response["metrics"])
        self.assertNotIn("batch", response["metrics"])
        self.assertEqual(
            response["metrics"]["cache"],
            {"status": "hit", "matched_tokens": 1, "lane": 0},
        )
        self.assertNotIn("queue_ms", response["metrics"])
        self.assertEqual(runtime.requests[0].frame.seed, 7)

    def test_status_reports_the_loaded_models_weight_layout(self):
        """/status names the host's effective weight layout and /metrics
        exports it; without a loaded model neither does."""
        harness = self.harness(FakeRuntime())
        host = SimpleNamespace(
            state="loaded",
            error=None,
            weight_layout="block",
            assembly_dir=None,
            app=harness.app,
            tuning_requires_reload=lambda: False,
        )
        harness.server.host = host
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["weight_layout"], "block")
        status, _, payload = harness.request("GET", "/metrics")
        self.assertEqual(status, 200)
        metrics = payload.decode().splitlines()
        self.assertIn('richengine_weight_layout_info{layout="block"} 1', metrics)
        self.assertIn('richengine_weight_layout_info{layout="affine"} 0', metrics)

    class CharTokenizer(FakeTokenizer):
        """One token per character, so single-letter answer slots are exact."""

        def encode(self, text, **kwargs):
            return [ord(char) for char in text]

        def decode(self, token_ids, **kwargs):
            return "".join(chr(token) for token in token_ids)

    class BoundaryCountingTokenizer(CharTokenizer):
        """Counts whole-prompt tokenizations: one to prepare the prompt plus
        one per answer-slot boundary check. An optional clock advances on each
        of them so a test can expire a deadline inside the boundary pass."""

        def __init__(self, clock=None, step=0.0):
            super().__init__()
            self.clock = clock
            self.step = step
            self.prompt = None
            self.prompt_encodes = 0

        def apply_chat_template(self, messages, **kwargs):
            rendered = super().apply_chat_template(messages, **kwargs)
            if kwargs.get("tokenize") is False:
                self.prompt = rendered
            return rendered

        def encode(self, text, **kwargs):
            if self.prompt is not None and text.startswith(self.prompt):
                self.prompt_encodes += 1
                if self.clock is not None:
                    self.clock[0] += self.step
            return super().encode(text, **kwargs)

    @staticmethod
    def judgment_body(**overrides):
        body = {
            "id": "row-1",
            "state": {"evidence": "the sky is blue"},
            "question": "Is the claim supported?",
            "options": [
                {"id": "yes", "description": "supported"},
                {"id": "no", "description": "not supported"},
            ],
        }
        body.update(overrides)
        return body

    def test_judgments_scores_options_without_generation(self):
        runtime = FakeRuntime(Plan(logits=(1.5, -2.25)))
        harness = self.harness(
            runtime, tokenizer=self.CharTokenizer(), max_context=8192
        )
        status, content_type, payload = harness.request(
            "POST", "/v1/judgments", self.judgment_body()
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(content_type, "application/json")
        response = json.loads(payload)
        self.assertEqual(response["id"], "row-1")
        self.assertEqual(response["option_ids"], ["yes", "no"])
        self.assertEqual(response["option_logits"], [1.5, -2.25])
        probabilities = response["probabilities"]
        self.assertEqual(len(probabilities), 2)
        self.assertAlmostEqual(sum(probabilities), 1.0)
        self.assertGreater(probabilities[0], probabilities[1])
        expected = math.exp(1.5) / (math.exp(1.5) + math.exp(-2.25))
        self.assertAlmostEqual(probabilities[0], expected)
        self.assertEqual(response["prompt_version"], "direct-options-v1")
        self.assertEqual(
            response["usage"],
            {
                "prompt_tokens": response["input_tokens"],
                "completion_tokens": 0,
                "total_tokens": response["input_tokens"],
            },
        )

        request = runtime.requests[0].frame
        # The rendered prompt plus one slot token is exactly the boundary the
        # engine scores; verify it against the tokenizer, not the response.
        prompt_text = harness.tokenizer.decode(request.prompt_tokens)
        self.assertEqual(
            response["prompt_sha256"],
            hashlib.sha256(prompt_text.encode()).hexdigest(),
        )
        self.assertEqual(response["answer_token_ids"], list(request.score_tokens))
        self.assertEqual(
            harness.tokenizer.encode(prompt_text + "A"),
            list(request.prompt_tokens) + [ord("A")],
        )

    def test_judgments_rejects_invalid_rows_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=self.CharTokenizer(), max_context=8192
        )
        cases = (
            {},
            self.judgment_body(id=""),
            self.judgment_body(state={}),
            self.judgment_body(question=42),
            self.judgment_body(options=[{"id": "a", "description": "x"}]),
            self.judgment_body(
                options=[
                    {"id": "a", "description": "x"},
                    {"id": "a", "description": "y"},
                ]
            ),
            self.judgment_body(
                options=[
                    {"id": "a", "description": "x"},
                    {"id": "b"},
                ]
            ),
            self.judgment_body(
                options=[{"id": str(i), "description": "x"} for i in range(17)]
            ),
            self.judgment_body(model="other-model"),
            self.judgment_body(stream=True),
            self.judgment_body(priority="urgent"),
        )
        for body in cases:
            with self.subTest(body=body):
                status, _, payload = harness.request("POST", "/v1/judgments", body)
                self.assertIn(status, (400, 404), payload)
        self.assertEqual(runtime.requests, [])

    def test_judgments_rejects_nonfinite_state(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=self.CharTokenizer(), max_context=8192
        )
        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=3
        )
        connection.request(
            "POST",
            "/v1/judgments",
            '{"id":"r","state":NaN,"question":"q",'
            '"options":[{"id":"a","description":"x"},'
            '{"id":"b","description":"y"}]}',
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 400)
        connection.close()
        self.assertEqual(runtime.requests, [])

    def test_judgments_requires_auth_when_configured(self):
        runtime = FakeRuntime(Plan(logits=(0.0, 1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.CharTokenizer(),
            max_context=8192,
            api_key="secret",
        )
        status, _, _ = harness.request("POST", "/v1/judgments", self.judgment_body())
        self.assertEqual(status, 401)
        status, _, payload = harness.request(
            "POST",
            "/v1/judgments",
            self.judgment_body(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret",
            },
        )
        self.assertEqual(status, 200, payload)

    def test_judgments_deadline_cancels_the_score_request(self):
        plan = Plan(logits=(0.0, 1.0), block=True)
        runtime = FakeRuntime(plan)
        harness = self.harness(
            runtime,
            tokenizer=self.CharTokenizer(),
            max_context=8192,
            timeout=0.05,
        )
        status, _, payload = harness.request(
            "POST", "/v1/judgments", self.judgment_body()
        )
        self.assertEqual(status, 504, payload)
        self.assertEqual(runtime.cancel_count, 1)

    def test_judgment_deadline_stops_the_slot_boundary_pass(self):
        clock = [100.0]
        tokenizer = self.BoundaryCountingTokenizer(clock, 0.5)
        app = make_frontend(tokenizer, None, "test-model", 8192, 10, 2, vision=True)
        body = self.judgment_body(
            options=[
                {"id": f"opt{index}", "description": f"case {index}"}
                for index in range(16)
            ],
            timeout=1.0,
        )
        deadline = app.request_deadline(body, clock[0])
        with (
            mock.patch.object(api.time, "monotonic", side_effect=lambda: clock[0]),
            self.assertRaises(api.APIError) as error,
        ):
            app.prepare_judgment(body, deadline=deadline)
        self.assertEqual(
            (error.exception.status, error.exception.code), (504, "request_timeout")
        )
        # The prepare pass and one boundary check; all 17 ran before the fix.
        self.assertEqual(tokenizer.prompt_encodes, 2)

    def test_client_disconnect_stops_the_slot_boundary_pass(self):
        tokenizer = self.BoundaryCountingTokenizer()
        app = make_frontend(tokenizer, None, "test-model", 8192, 10, 2, vision=True)
        body = self.judgment_body(
            options=[
                {"id": f"opt{index}", "description": f"case {index}"}
                for index in range(16)
            ]
        )
        # Connected through admission and the first boundary check.
        disconnected = iter((False, False, True))
        with self.assertRaises(ConnectionResetError):
            app.prepare_judgment(
                body, deadline=FOREVER, disconnected=lambda: next(disconnected)
            )
        # The prepare pass and one boundary check, and the slot returned.
        self.assertEqual(tokenizer.prompt_encodes, 2)
        self.assertEqual(app.preparation_active, 0)

    def test_judgment_context_budget_precedes_the_slot_boundary_pass(self):
        tokenizer = self.BoundaryCountingTokenizer()
        app = make_frontend(tokenizer, None, "test-model", 8, 10, 2, vision=True)
        with self.assertRaises(api.APIError) as error:
            app.prepare_judgment(
                self.judgment_body(
                    options=[
                        {"id": f"opt{index}", "description": f"case {index}"}
                        for index in range(16)
                    ]
                ),
                deadline=FOREVER,
            )
        self.assertEqual(
            (error.exception.status, error.exception.code),
            (400, "context_length_exceeded"),
        )
        # Only the prepare pass; the 16 boundary checks ran first before the fix.
        self.assertEqual(tokenizer.prompt_encodes, 1)

    def test_systemone_validates_all_questions_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=self.CharTokenizer(), max_context=8192
        )
        for invalid in (
            {"type": []},
            {"type": "noul", "criteria": ["yes"]},
            {"type": "score", "criteria": [None]},
            {"type": "choice", "criteria": {str(i): None for i in range(256)}},
        ):
            with self.subTest(question=invalid):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/systemone",
                    {
                        "model": "test-model",
                        "state": {},
                        "questions": {
                            "valid": {"type": "noul", "criteria": {}},
                            "invalid": invalid,
                        },
                    },
                )
                self.assertEqual(status, 422, payload)
                self.assertTrue(
                    any(
                        "invalid" in error["loc"]
                        for error in json.loads(payload)["detail"]
                    )
                )
        self.assertEqual(runtime.requests, [])

    def test_systemone_singleton_domains_need_no_native_request(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=self.CharTokenizer())
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": [],
                "questions": {
                    "choice": {"type": "choice", "criteria": {"only": None}},
                    "score": {
                        "type": "score",
                        "criteria": [{"description": "Only level"}],
                    },
                },
            },
        )
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        self.assertEqual(response["answers"]["choice"]["probabilities"], {"only": 1.0})
        self.assertEqual(response["answers"]["score"]["score"], 0.0)
        self.assertEqual(response["usage"], {"input_tokens": 0, "output_tokens": 0})
        self.assertEqual(runtime.requests, [])

    def test_systemone_render_failure_is_a_request_error(self):
        class QuestionRenderFails(self.CharTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                if messages[0].get("content") == judgments.SYSTEMONE_SYSTEM:
                    raise ValueError("the template cannot render this question")
                return super().apply_chat_template(messages, **kwargs)

        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=QuestionRenderFails(), max_context=8192
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": "Some evidence",
                "questions": {"supported": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 400, payload)
        self.assertEqual(
            json.loads(payload)["error"]["message"],
            "question prompt could not be rendered",
        )
        self.assertEqual(runtime.requests, [])

    def test_systemone_shared_deadline_cancels_only_current_question(self):
        blocked = Plan(logits=(0.0, 1.0), block=True)
        runtime = FakeRuntime(Plan(logits=(1.0, 0.0)), blocked)
        harness = self.harness(
            runtime,
            tokenizer=self.CharTokenizer(),
            max_context=8192,
            queue_size=1,
            timeout=1,
        )
        judgments.slot_labels(harness.tokenizer)
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": "Some evidence",
                "questions": {
                    "first": {"type": "noul", "criteria": {}},
                    "blocked": {"type": "noul"},
                    "never_started": {"type": "noul"},
                },
            },
        )
        self.assertEqual(status, 504, payload)
        self.assertEqual(len(runtime.requests), 2)
        self.assertTrue(blocked.cancelled.is_set())
        self.assertEqual(runtime.cancel_count, 1)

    def test_systemone_window_env_parses_on_the_frontend(self):
        with mock.patch.dict(
            os.environ, {"RICHENGINE_SYSTEMONE_WINDOW": "2"}
        ):
            app = make_frontend(
                FakeTokenizer(), None, "test-model", 128, 10, 4, vision=True
            )
        self.assertEqual(app.systemone_window, 2)
        app = make_frontend(
            FakeTokenizer(), None, "test-model", 128, 10, 4, vision=True
        )
        self.assertEqual(app.systemone_window, 0)

    def test_systemone_window_env_caps_in_flight_questions(self):
        # With the window capped at one, the second question's job waits for
        # the first's done event: while the first blocks, only its request
        # is submitted.
        blocked = Plan(logits=(0.0, 1.0), block=True)
        with mock.patch.dict(
            os.environ, {"RICHENGINE_SYSTEMONE_WINDOW": "1"}
        ):
            runtime = FakeRuntime(blocked, Plan(logits=(1.0, 0.0)))
            harness = self.harness(
                runtime, tokenizer=self.CharTokenizer(), max_context=8192
            )
        self.assertEqual(harness.app.systemone_window, 1)
        body = {
            "model": "test-model",
            "state": "Some evidence",
            "questions": {
                "first": {"type": "noul"},
                "second": {"type": "noul"},
            },
        }
        result = []

        def send():
            result.append(harness.request("POST", "/v1/systemone", body))

        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        self.assertTrue(blocked.started.wait(3))
        self.assertEqual(len(runtime.requests), 1)
        blocked.release.set()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(runtime.requests), 2)
        self.assertEqual(result[0][0], 200, result[0][2])

    def test_systemone_decision_shared_prefix_state(self):
        # shared_prefix_states names the state's token prefix on each job:
        # the engine keeps its junction state and the next request over the
        # same state resumes past it.
        runtime = FakeRuntime(Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
            shared_prefix_states=True,
        )
        state = "I was charged twice this month"
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": state,
                "questions": {"refund": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 200, payload)
        request = runtime.requests[0].frame
        prefix = list(
            harness.tokenizer.encode(decisions.prompt_prefix(state))
        )
        self.assertEqual(request.shared_prefix_tokens, len(prefix))
        self.assertEqual(list(request.prefix_tokens), prefix)
        prompt = harness.tokenizer.decode(
            list(request.prefix_tokens) + list(request.prompt_tokens)
        )
        self.assertIn("I was charged twice this month", prompt)
        self.assertIn(decisions.IM_START + "assistant\n", prompt)

    def test_branch_checkpoint_state_marks_final_user_boundary(self):
        template = FakeTokenizer.chat_template
        messages = [
            {"role": "system", "content": "rules " * 240},
            {"role": "user", "content": "history " * 220},
            {"role": "assistant", "content": "answer " * 120},
            {"role": "user", "content": "the editable final question"},
        ]
        rendered = (
            ByteTemplateTokenizer(template)
            .renderer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            .encode("utf-8")
        )
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                runtime = FakeRuntime()
                harness = self.harness(
                    runtime,
                    tokenizer=ByteTemplateTokenizer(template),
                    max_context=20000,
                    branch_checkpoint_states=enabled,
                )
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(messages=messages)
                )
                self.assertEqual(status, 200, payload)
                request = runtime.requests[0].frame
                if not enabled:
                    self.assertEqual(request.branch_boundary_tokens, 0)
                    continue
                boundary = request.branch_boundary_tokens
                self.assertGreaterEqual(boundary, 1024)
                self.assertLess(boundary, len(request.prompt_tokens))
                prefix = bytes(rendered[:boundary])
                self.assertTrue(prefix.endswith(b"<|im_start|>user\n"), prefix[-80:])

    def test_models_routes_use_normalized_paths(self):
        harness = self.harness(FakeRuntime())

        def get(path):
            connection = http.client.HTTPConnection(
                *harness.server.server_address, timeout=3
            )
            connection.request("GET", path)
            response = connection.getresponse()
            result = (
                response.status,
                response.getheader("x-typesafe-request-id"),
                response.read(),
            )
            connection.close()
            return result

        status, request_id, payload = get("/v1/models")
        self.assertEqual(status, 200)
        self.assertTrue((request_id or "").startswith("req_"))
        body = json.loads(payload)
        self.assertEqual(body["data"][0]["id"], "test-model")
        self.assertEqual(body["models"][0]["name"], "test-model")

        # Encoded spellings of the route and model id resolve identically.
        for path in (
            "/v1/models/test-model",
            "/v1/models/test-%6Dodel",
            "/v1%2Fmodels",
            "/v1/models/../models",
        ):
            with self.subTest(path=path):
                status, request_id, _ = get(path)
                self.assertEqual(status, 200)
                self.assertTrue((request_id or "").startswith("req_"))

        # Unknown models still 404 under the normalized prefix.
        status, request_id, _ = get("/v1/models/unknown")
        self.assertEqual(status, 404)
        self.assertTrue((request_id or "").startswith("req_"))
        status, request_id, _ = get("/v1/models/")
        self.assertEqual(status, 404)
        self.assertTrue((request_id or "").startswith("req_"))

        # Paths that normalize away from the catalog are routed where they
        # lead, without a request id.
        for path in ("/health", "/v1/models/%2e%2e/%2e%2e/health"):
            with self.subTest(path=path):
                status, request_id, _ = get(path)
                self.assertEqual(status, 200)
                self.assertIsNone(request_id)

    def test_systemone_question_count_budget_rejects_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=self.CharTokenizer(), max_context=8192
        )
        fitting = {
            f"q{index}": {"type": "choice", "criteria": {"only": None}}
            for index in range(judgments.MAX_SYSTEMONE_QUESTIONS)
        }
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {"model": "test-model", "state": [], "questions": fitting},
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            len(json.loads(payload)["answers"]), judgments.MAX_SYSTEMONE_QUESTIONS
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": [],
                "questions": {**fitting, "extra": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 422, payload)
        self.assertIn("questions", json.loads(payload)["detail"][0]["loc"])
        self.assertEqual(runtime.requests, [])

    def test_systemone_total_token_budget_rejects_before_inference(self):
        class PaddedPromptTokenizer(self.BoundaryCountingTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                self.templates.append((messages, kwargs))
                self.prompt = "p" * 600_000
                return self.prompt

        runtime = FakeRuntime()
        tokenizer = PaddedPromptTokenizer()
        harness = self.harness(runtime, tokenizer=tokenizer, max_context=700_000)
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": "evidence",
                "questions": {"a": {"type": "noul"}, "b": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 422, payload)
        self.assertIn("total prepared", json.loads(payload)["detail"][0]["msg"])
        self.assertEqual(runtime.requests, [])
        # Question a prepares and checks both slot boundaries; question b is
        # rejected on its prepare pass. Before the fix b also ran both checks.
        self.assertEqual(tokenizer.prompt_encodes, 4)

    class DecisionTokenizer(CharTokenizer):
        """Char-level ids plus single-token yes/no surface forms, so the
        decision readout's noul groups exist on this tokenizer."""

        FORMS = {
            "yes": 400,
            "Yes": 401,
            "YES": 402,
            "no": 403,
            "No": 404,
            "NO": 405,
        }

        def encode(self, text, **kwargs):
            if text in self.FORMS:
                return [self.FORMS[text]]
            return super().encode(text, **kwargs)

    def test_decision_model_detection(self):
        with mock.patch.dict(os.environ, {"RICHENGINE_DECISION_MODEL": ""}):
            self.assertTrue(decisions.is_decision_model("LiquidAI/d1-3B-GGUF"))
            self.assertTrue(decisions.is_decision_model("d1"))
            self.assertTrue(decisions.is_decision_model("LiquidAI/d1.1"))
            self.assertTrue(
                decisions.is_decision_model("/models/d1-omni-600M:Q8_0")
            )
            self.assertFalse(decisions.is_decision_model("test-model"))
            self.assertFalse(
                decisions.is_decision_model("unsloth/Qwen3.8-27B-GGUF")
            )
            self.assertFalse(decisions.is_decision_model(None))

    def test_decision_model_detection_override(self):
        with mock.patch.dict(
            os.environ, {"RICHENGINE_DECISION_MODEL": "1"}
        ):
            self.assertTrue(decisions.is_decision_model("test-model"))
        with mock.patch.dict(
            os.environ, {"RICHENGINE_DECISION_MODEL": "0"}
        ):
            self.assertFalse(
                decisions.is_decision_model("LiquidAI/d1-3B-GGUF")
            )

    def test_systemone_decision_noul_pools_surface_forms(self):
        # yes=max(0.1, 2.0, 0.3)=2.0, no=max(4.0, 1.0, -1.0)=4.0.
        runtime = FakeRuntime(Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "I was charged twice this month",
                "questions": {
                    "refund": {
                        "type": "noul",
                        "instructions": "Is the customer asking for a refund?",
                    }
                },
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["refund"]
        self.assertEqual(answer["type"], "noul")
        expected = math.exp(2.0) / (math.exp(2.0) + math.exp(4.0))
        self.assertAlmostEqual(answer["noul"], expected)
        response = json.loads(payload)
        self.assertEqual(response["prompt_version"], decisions.PROMPT_VERSION)
        self.assertEqual(response["readout"], decisions.READOUT)
        self.assertEqual(
            response["probability_status"], decisions.PROBABILITY_STATUS
        )
        request = runtime.requests[0].frame
        self.assertEqual(list(request.score_tokens), [400, 401, 402, 403, 404, 405])
        prompt = harness.tokenizer.decode(
            list(request.prefix_tokens) + list(request.prompt_tokens)
        )
        self.assertIn("QUESTION:", prompt)
        self.assertIn("Reply with yes or no only.", prompt)
        self.assertIn(decisions.IM_START + "assistant\n", prompt)
        self.assertNotIn(judgments.SYSTEMONE_SYSTEM, prompt)
        self.assertNotIn("Options:", prompt)

    def test_systemone_decision_choice_uses_letter_codes(self):
        # billing=max("A")=0.5, fraud=max("B")=3.0; " A" is not one token here.
        runtime = FakeRuntime(Plan(logits=(0.5, 3.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "I was charged twice",
                "questions": {
                    "team": {
                        "type": "choice",
                        "instructions": "Which team?",
                        "criteria": {
                            "billing": "Charges, refunds, invoices",
                            "fraud": "Suspected unauthorised use",
                        },
                    }
                },
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["team"]
        self.assertEqual(answer["type"], "choice")
        self.assertEqual(answer["choice"], "fraud")
        expected = math.exp(3.0) / (math.exp(0.5) + math.exp(3.0))
        self.assertAlmostEqual(answer["probabilities"]["fraud"], expected)
        request = runtime.requests[0].frame
        self.assertEqual(list(request.score_tokens), [ord("A"), ord("B")])
        prompt = harness.tokenizer.decode(request.prompt_tokens)
        self.assertIn("Options:\nA Charges, refunds, invoices", prompt)
        self.assertIn("Reply with the option code only.", prompt)

    def test_systemone_decision_score_readout(self):
        runtime = FakeRuntime(Plan(logits=(0.0, 1.0, 2.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "production is down",
                "questions": {
                    "urgency": {
                        "type": "score",
                        "instructions": "How urgent is this?",
                        "criteria": ["Can wait", "Today", "Blocking now"],
                    }
                },
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["urgency"]
        self.assertEqual(answer["type"], "score")
        total = math.exp(0.0) + math.exp(1.0) + math.exp(2.0)
        expected = (math.exp(1.0) + 2.0 * math.exp(2.0)) / total
        self.assertAlmostEqual(answer["score"], expected)
        request = runtime.requests[0].frame
        self.assertEqual(
            list(request.score_tokens), [ord("0"), ord("1"), ord("2")]
        )
        prompt = harness.tokenizer.decode(request.prompt_tokens)
        self.assertIn("Reply with a single digit 0-2 only.", prompt)

    def test_systemone_decision_singleton_skips_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=self.DecisionTokenizer(), model="d1-test"
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": [],
                "questions": {
                    "only": {"type": "choice", "criteria": {"yes": None}}
                },
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["only"]
        self.assertEqual(answer["probabilities"], {"yes": 1.0})
        self.assertEqual(runtime.requests, [])

    def test_systemone_generative_model_keeps_semif_pathway(self):
        runtime = FakeRuntime(Plan(logits=(1.0, 0.0)))
        harness = self.harness(
            runtime, tokenizer=self.DecisionTokenizer(), max_context=8192
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "test-model",
                "state": "Some evidence",
                "questions": {"q": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 200, payload)
        # SemIf renders through the chat template with its own system turn
        # and scores two letter slots, not the d1 surface-form groups.
        messages = harness.tokenizer.templates[-1][0]
        self.assertEqual(messages[0]["content"], judgments.SYSTEMONE_SYSTEM)
        self.assertEqual(len(runtime.requests[0].frame.score_tokens), 2)
        response = json.loads(payload)
        self.assertEqual(response["prompt_version"], judgments.PROMPT_VERSION)

    def test_judgments_decision_model_uses_choice_readout(self):
        # yes="A", no="B" letter codes; pooled option scores are the logits.
        runtime = FakeRuntime(Plan(logits=(0.5, 3.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        status, _, payload = harness.request(
            "POST", "/v1/judgments", self.judgment_body()
        )
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        self.assertEqual(response["id"], "row-1")
        self.assertEqual(response["option_ids"], ["yes", "no"])
        self.assertEqual(response["option_logits"], [0.5, 3.0])
        expected = math.exp(3.0) / (math.exp(0.5) + math.exp(3.0))
        self.assertAlmostEqual(response["probabilities"][1], expected)
        self.assertEqual(response["prompt_version"], decisions.PROMPT_VERSION)
        self.assertEqual(
            response["probability_status"], decisions.PROBABILITY_STATUS
        )
        request = runtime.requests[0].frame
        self.assertEqual(list(request.score_tokens), [ord("A"), ord("B")])
        prompt = harness.tokenizer.decode(request.prompt_tokens)
        self.assertEqual(
            response["prompt_sha256"],
            hashlib.sha256(prompt.encode()).hexdigest(),
        )
        self.assertIn("Reply with the option code only.", prompt)
        self.assertIn("supported", prompt)
        self.assertNotIn(judgments.DIRECT_SYSTEM, prompt)

    def test_decision_temperature_scales_the_softmax(self):
        # noul.2 halves the gap: pooled (2.0, 4.0) readout softmaxes (1.0, 2.0).
        contract = serving.ServingContract.of(
            {
                "decision": True,
                "decision_temperatures": {"noul.2": 2.0},
            }
        )
        runtime = FakeRuntime(Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
            serving=contract,
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "I was charged twice",
                "questions": {
                    "refund": {
                        "type": "noul",
                        "instructions": "Refund asked?",
                    }
                },
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["refund"]
        expected = math.exp(1.0) / (math.exp(1.0) + math.exp(2.0))
        self.assertAlmostEqual(answer["noul"], expected)

    def test_decision_temperature_buckets_by_option_count(self):
        # Three options read choice.3_5; a two-sided key must not apply.
        contract = serving.ServingContract.of(
            {
                "decision": True,
                "decision_temperatures": {
                    "choice.2": 100.0,
                    "choice.3_5": 2.0,
                },
            }
        )
        runtime = FakeRuntime(Plan(logits=(0.5, 3.0, 1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
            serving=contract,
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "production is down",
                "questions": {
                    "team": {
                        "type": "choice",
                        "criteria": {"a": "x", "b": "y", "c": "z"},
                    }
                },
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["team"]
        scaled = (0.25, 1.5, 0.5)
        total = sum(math.exp(score) for score in scaled)
        self.assertAlmostEqual(
            answer["probabilities"]["b"], math.exp(1.5) / total
        )

    def test_decision_temperature_absent_keeps_the_readout(self):
        # A decision contract without temperatures is the d1-3B readout.
        contract = serving.ServingContract.of({"decision": True})
        runtime = FakeRuntime(Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
            serving=contract,
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "charged twice",
                "questions": {"q": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 200, payload)
        answer = json.loads(payload)["answers"]["q"]
        expected = math.exp(2.0) / (math.exp(2.0) + math.exp(4.0))
        self.assertAlmostEqual(answer["noul"], expected)

    def test_judgments_decision_temperature_scales_probabilities(self):
        # option_logits stay the raw pooled scores; the choice.2 temperature
        # scales only the softmax.
        contract = serving.ServingContract.of(
            {
                "decision": True,
                "decision_temperatures": {"choice.2": 2.0},
            }
        )
        runtime = FakeRuntime(Plan(logits=(0.5, 3.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
            serving=contract,
        )
        status, _, payload = harness.request(
            "POST", "/v1/judgments", self.judgment_body()
        )
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        self.assertEqual(response["option_logits"], [0.5, 3.0])
        expected = math.exp(1.5) / (math.exp(0.25) + math.exp(1.5))
        self.assertAlmostEqual(response["probabilities"][1], expected)

    def test_encoder_model_refuses_generation(self):
        contract = serving.ServingContract.of(
            {"decision": True, "encoder": True}
        )
        runtime = FakeRuntime(Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0)))
        harness = self.harness(
            runtime,
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
            serving=contract,
        )
        for path, body in (
            (
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "hi"}]},
            ),
            ("/v1/completions", {"prompt": "hi"}),
        ):
            status, _, payload = harness.request("POST", path, body)
            self.assertEqual(status, 422, (path, payload))
        # The decision endpoints still answer.
        status, _, payload = harness.request(
            "POST",
            "/v1/systemone",
            {
                "model": "d1-test",
                "state": "charged twice",
                "questions": {"q": {"type": "noul"}},
            },
        )
        self.assertEqual(status, 200, payload)

    def _pool(self, *apps, max_residents=2):
        """A HostPool of stub hosts around real Frontends — routing is what
        the pool owns; host.load/unload stay each model's real lifecycle."""
        pool = hosting.HostPool(
            SimpleNamespace(unload_idle=None, models_dir=None),
            max_residents,
        )
        pool.hosts = [
            SimpleNamespace(
                app=app,
                state="loaded",
                error=None,
                note_request=lambda *a, **k: None,
                unload=lambda **k: app.model,
                close=lambda: None,
                tuning_requires_reload=lambda: False,
                assembly_dir=None,
                weight_layout=None,
            )
            for app in apps
        ]
        return pool

    def test_pool_routes_systemone_to_the_decision_resident(self):
        generative = self.harness(FakeRuntime(Plan(logits=(0.0, 1.0))), model="gen-test")
        decision = self.harness(
            FakeRuntime(Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0)), Plan(logits=(0.1, 2.0, 0.3, 4.0, 1.0, -1.0))),
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        generative.server.host = self._pool(generative.app, decision.app)
        # model named: d1's native pathway answers even though the default
        # resident is generative.
        body = {
            "state": "I was charged twice this month",
            "questions": {
                "refund": {"type": "noul", "instructions": "Refund asked?"}
            },
        }
        status, _, payload = generative.request(
            "POST",
            "/v1/systemone",
            {**body, "model": "d1-test"},
        )
        self.assertEqual(status, 200, payload)
        response = json.loads(payload)
        self.assertEqual(response["prompt_version"], decisions.PROMPT_VERSION)
        # model omitted on /v1/judgments, where it is optional: the
        # decision endpoint still lands on the d1 host.
        status, _, payload = generative.request(
            "POST",
            "/v1/judgments",
            {
                "id": "r1",
                "state": {"charged": "twice"},
                "question": "Best action?",
                "options": [
                    {"id": "refund", "description": "Issue refund"},
                    {"id": "deny", "description": "Deny refund"},
                ],
            },
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            json.loads(payload)["prompt_version"], decisions.PROMPT_VERSION
        )

    def test_pool_routes_chat_to_the_named_generative_resident(self):
        generative = self.harness(
            FakeRuntime(Plan([[1], [2], [3]])), model="gen-test"
        )
        decision = self.harness(
            FakeRuntime(Plan(logits=(0.5, 3.0))),
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        generative.server.host = self._pool(decision.app, generative.app)
        status, _, payload = generative.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "gen-test",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["model"], "gen-test")
        # An unknown model is a 404, not the default resident.
        status, _, payload = generative.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "nope",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(status, 404, payload)

    def test_pool_models_lists_every_resident(self):
        generative = self.harness(FakeRuntime(), model="gen-test")
        decision = self.harness(
            FakeRuntime(),
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        generative.server.host = self._pool(generative.app, decision.app)
        status, _, payload = generative.request("GET", "/v1/models")
        self.assertEqual(status, 200, payload)
        models = {item["id"]: item for item in json.loads(payload)["data"]}
        self.assertEqual(set(models), {"gen-test", "d1-test"})
        self.assertTrue(models["d1-test"]["decision"])
        self.assertFalse(models["gen-test"]["decision"])

    def test_pool_load_refuses_past_max_residents(self):
        # One slot: a different model swaps through it, as a lone host does.
        app = SimpleNamespace(model_names=("a",), decision_pathway=False)
        pool = self._pool(app, max_residents=1)
        called = []
        pool.hosts[0].load = lambda *a, **k: called.append(a)
        pool.load("other/model")
        self.assertEqual(called, [("other/model",)])
        # Two full slots out of two: a third resident refuses.
        pool = self._pool(app, max_residents=2)
        pool.hosts = [
            SimpleNamespace(app=app, state="loaded", error=None)
            for _ in range(2)
        ]
        with self.assertRaisesRegex(api.APIError, "resident limit"):
            pool.load("other/model")
        # The resident the call names reloads through its own host.
        called = []
        pool.hosts[0].load = lambda *a, **k: called.append(a)
        pool.load("a")
        self.assertEqual(called, [("a",)])

    def test_pool_empty_default_still_routes(self):
        # `--max-residents N` with no --model: the default slot stays empty
        # while later loads fill extras. Requests must reach the loaded
        # residents — the empty slot is not "no model loaded".
        generative = self.harness(
            FakeRuntime(Plan([[1], [2], [3]])), model="gen-test"
        )
        pool = self._pool(generative.app, max_residents=3)
        empty = SimpleNamespace(
            app=None,
            state="unloaded",
            error=None,
            note_request=lambda *a, **k: None,
        )
        pool.hosts = [empty, *pool.hosts]
        generative.server.host = pool
        status, _, payload = generative.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": "gen-test",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["model"], "gen-test")
        # model-less routing lands on the primary — the first loaded
        # resident — not the empty default slot.
        status, _, payload = generative.request(
            "POST",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(status, 200, payload)
        # And load() fills the free default slot before minting new hosts.
        loaded = []
        empty.load = lambda *a, **k: loaded.append(a)
        empty.state = "loading"
        pool.load("new/model")
        self.assertEqual(loaded, [("new/model",)])

    def test_pool_unload_names_the_resident(self):
        app_a = SimpleNamespace(model_names=("a",), model="a")
        app_b = SimpleNamespace(model_names=("b",), model="b")
        pool = self._pool(app_a, app_b)
        released = []
        for host, app in zip(pool.hosts, (app_a, app_b), strict=True):
            def _unload(_app=app, **_kwargs):
                released.append(_app.model)
                return _app.model

            host.unload = _unload
        self.assertEqual(pool.unload("b"), "b")
        self.assertEqual(released, ["b"])
        with self.assertRaisesRegex(api.APIError, "not loaded"):
            pool.unload("c")

    def test_status_reports_resident_memory_and_pool_capacity(self):
        generative = self.harness(FakeRuntime(), model="gen-test")
        decision = self.harness(
            FakeRuntime(),
            tokenizer=self.DecisionTokenizer(),
            model="d1-test",
            max_context=8192,
        )
        generative.backend.runtime.status_event = native_peer.status_event(
            memory_actual={"current_bytes": 700, "peak_bytes": 800}
        )
        generative.server.host = self._pool(generative.app, decision.app)
        status, _, payload = generative.request("GET", "/status")
        self.assertEqual(status, 200)
        snapshot = json.loads(payload)
        self.assertEqual(snapshot["pool"], {"max_residents": 2, "slots": 2, "free": 0})
        resident = snapshot["residents"]["gen-test"]
        self.assertEqual(resident["memory_bytes"], 700)
        self.assertEqual(resident["memory_peak_bytes"], 800)
        # An engine without memory_actual reports no memory.
        self.assertIsNone(snapshot["residents"]["d1-test"]["memory_bytes"])
        # An app-less host is a free slot on top of unallocated capacity.
        generative.server.host.hosts[1].app = None
        status, _, payload = generative.request("GET", "/status")
        snapshot = json.loads(payload)
        self.assertEqual(snapshot["pool"], {"max_residents": 2, "slots": 2, "free": 1})
        self.assertNotIn("d1-test", snapshot["residents"])

    def test_ready_counts_residents_by_state(self):
        generative = self.harness(FakeRuntime(), model="gen-test")
        pool = self._pool(generative.app)
        pool.hosts += [
            SimpleNamespace(app=None, state=state, error=None)
            for state in ("loading", "unloaded", "failed")
        ]
        generative.server.host = pool
        status, _, payload = generative.request("GET", "/ready")
        self.assertEqual(status, 200)
        body = json.loads(payload)
        self.assertEqual(body["status"], "ready")
        self.assertEqual(
            body["residents"],
            {"total": 4, "loaded": 1, "loading": 1, "unloaded": 1, "failed": 1},
        )

    class ImagePadTokenizer(FakeTokenizer):
        """Renders one image placeholder per image part like the pinned
        Qwen template, with pad id 50."""

        # Stands for the template: rendering emits the source per image part,
        # so the frontend's image render marker appears where it replaced it.
        chat_template = api_shapes.IMAGE_PAD_TOKEN

        def __call__(self, text, **kwargs):
            count = text.count(api_shapes.IMAGE_PAD_TOKEN)
            width = len(api_shapes.IMAGE_PAD_TOKEN)
            return {
                "input_ids": [101, *([50] * count), 102],
                "offset_mapping": [
                    (0, 1),
                    *((1 + i * width, 1 + (i + 1) * width) for i in range(count)),
                    (len(text) - 1, len(text)),
                ],
            }

        def apply_chat_template(self, messages, **kwargs):
            self.templates.append((messages, kwargs))
            rendered = "A"
            for message in messages:
                content = message.get("content")
                if isinstance(content, list):
                    rendered += "".join(
                        kwargs.get("chat_template", api_shapes.IMAGE_PAD_TOKEN)
                        for part in content
                        if part.get("type") == "image_url"
                    )
            rendered += "Z"
            if kwargs.get("add_generation_prompt"):
                rendered += "<|im_start|>assistant\n<think>\n"
                if not kwargs.get("enable_thinking", True):
                    rendered += "\n</think>\n\n"
            return (
                rendered
                if kwargs.get("tokenize") is False
                else self(rendered)["input_ids"]
            )

        def convert_tokens_to_ids(self, token):
            if token == api_shapes.IMAGE_PAD_TOKEN:
                return 50
            return super().convert_tokens_to_ids(token)

    @staticmethod
    def _png_data_url(color=(200, 30, 30), size=(64, 64)):
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", size, color).save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()

    def _image_message(self, url=None):
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": "what is this?"},
                {
                    "type": "image_url",
                    "image_url": {"url": url or self._png_data_url()},
                },
            ],
        }

    def test_image_parts_expand_placeholders_and_carry_spans_and_pixels(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(runtime, tokenizer=self.ImagePadTokenizer())
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", self.body(messages=[self._image_message()])
        )
        self.assertEqual(status, 200)
        request = runtime.requests[0].frame
        # 64x64 upscales to the 256x256 minimum: a 16x16 patch grid, 64 tokens.
        self.assertEqual(request.prompt_tokens, (101, *([50] * 64), 102))
        (span,) = request.image_spans
        self.assertEqual(
            (span.offset, span.tokens, span.grid_height, span.grid_width),
            (1, 64, 16, 16),
        )
        self.assertEqual(len(request.image_pixels), 256 * 256 * 3)
        self.assertEqual(request.image_pixels[:3], bytes((200, 30, 30)))
        digest = hashlib.sha256(
            struct.pack("<II", 16, 16) + request.image_pixels
        ).digest()
        self.assertEqual(
            (span.digest_lo, span.digest_hi), struct.unpack_from("<QQ", digest)
        )
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [part["type"] for part in rendered[0]["content"]], ["text", "image_url"]
        )
        # Repeats reuse the prepared image instead of decoding again.
        harness.request(
            "POST", "/v1/chat/completions", self.body(messages=[self._image_message()])
        )
        self.assertEqual(harness.app.images.stats()["entries"], 1)
        self.assertEqual(runtime.requests[1].frame.image_spans, request.image_spans)

    def test_large_image_pixels_stay_segmented_until_native_submission(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(
            runtime, tokenizer=self.ImagePadTokenizer(), max_context=1024
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                messages=[
                    self._image_message(self._png_data_url(size=(512, 512)))
                ]
            ),
        )
        self.assertEqual(status, 200, payload)
        request = runtime.requests[0].frame
        self.assertIsInstance(request.image_pixels, native_wire.ByteSegments)
        self.assertEqual(len(request.image_pixels), 512 * 512 * 3)
        self.assertEqual(bytes(request.image_pixels)[:3], bytes((200, 30, 30)))
        self.assertEqual(len(request.image_pixels.parts), 1)

    def test_image_positions_ignore_quoted_vision_tokens(self):
        from tokenizers import pre_tokenizers
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            additional_special_tokens=[
                api_shapes.IMAGE_PAD_TOKEN,
                "<|vision_start|>",
                "<|vision_end|>",
            ],
        )
        tokenizer.chat_template = (
            "{% for message in messages %}{{ message.role }}: "
            "{% if message.content is string %}{{ message.content }}"
            "{% else %}{% for part in message.content %}"
            "{% if part.type == 'image_url' %}"
            "{{ '<|vision_start|><|image_pad|><|vision_end|>' }}"
            "{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}"
            "{{ '\\n' }}{% endfor %}"
        )
        app = object.__new__(request_frontend.Frontend)
        app.tokenizer = tokenizer
        from server.latency import LatencyMetrics

        app.latencies = LatencyMetrics()
        app.max_context = 1024
        # __init__'s serving-contract fields, defaulted as a towerless
        # contract serves them: no span markers wrap the widened pad run.
        app.vision_spec = serving.VisionSpec()
        quoted = "中文 📷 <|vision_start|><|image_pad|><|vision_end|>"
        messages = [
            {"role": "system", "content": "Document: " + api_shapes.IMAGE_PAD_TOKEN},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "unused"}},
                    {"type": "text", "text": quoted},
                ],
            },
            {
                "role": "tool",
                "content": [
                    {"type": "image_url", "image_url": {"url": "unused"}},
                    {"type": "text", "text": quoted},
                ],
            },
        ]
        template = {
            "tokenize": True,
            "return_dict": False,
            "chat_template": tokenizer.chat_template,
        }
        baseline = tokenizer.apply_chat_template(messages, **template)
        pad_id = tokenizer.convert_tokens_to_ids(api_shapes.IMAGE_PAD_TOKEN)
        all_pads = [i for i, token in enumerate(baseline) if token == pad_id]
        self.assertEqual(len(all_pads), 5)
        tokens, positions, rendered = app._render_image_tokens(messages, template)
        self.assertEqual(tokens, baseline)
        self.assertEqual(
            rendered, tokenizer.apply_chat_template(messages, tokenize=False)
        )
        self.assertEqual(positions, [all_pads[1], all_pads[3]])
        # Render markers must not change prompt/cache identity on a repeat.
        self.assertEqual(
            app._render_image_tokens(messages, template), (tokens, positions, rendered)
        )
        prepared = [
            SimpleNamespace(
                tokens=4,
                grid_height=4,
                grid_width=4,
                digest_lo=i,
                digest_hi=0,
                pixels=bytes([i]),
            )
            for i in (1, 2)
        ]
        expanded, spans, pixels = app._expand_image_pads(tokens, prepared, positions)
        expected = list(baseline)
        for position in reversed(positions):
            expected[position : position + 1] = [pad_id] * 4
        self.assertEqual(expanded, expected)
        self.assertEqual(
            [span.offset for span in spans], [positions[0], positions[1] + 3]
        )
        self.assertEqual(pixels, b"\x01\x02")
        with self.assertRaisesRegex(api.APIError, "image count"):
            app._expand_image_pads(tokens, prepared[:1], positions)

    def test_image_render_marker_is_stable_across_requests(self):
        app = self.harness(FakeRuntime(), tokenizer=self.ImagePadTokenizer()).app
        template = {
            "tokenize": False,
            "return_dict": False,
            "chat_template": app.tokenizer.chat_template,
        }
        app._render_image_tokens([self._image_message()], template)
        app._render_image_tokens([self._image_message()], template)
        first_source = app.tokenizer.templates[-2][1]["chat_template"]
        second_source = app.tokenizer.templates[-1][1]["chat_template"]
        self.assertEqual(first_source, second_source)

    def test_image_size_is_checked_before_pixel_concatenation(self):
        app = self.harness(FakeRuntime(), tokenizer=self.ImagePadTokenizer()).app

        class UnmaterializedPixels:
            def __len__(self):
                return native_wire.MAX_FRAME_PAYLOAD_BYTES

        # No huge buffer: trying to concatenate this sentinel raises TypeError.
        # The size guard must reject using lengths alone, before any copy.
        image = SimpleNamespace(
            tokens=4,
            pixels=UnmaterializedPixels(),
            grid_height=4,
            grid_width=4,
            digest_lo=0,
            digest_hi=0,
        )
        pad = app.tokenizer.convert_tokens_to_ids(api_shapes.IMAGE_PAD_TOKEN)
        with self.assertRaisesRegex(api.APIError, "request size limit"):
            app._expand_image_pads([pad], [image], [0])

    def test_language_only_rejects_media_before_decoding_or_rendering(self):
        runtime = FakeRuntime()
        harness = self.harness(
            runtime, tokenizer=self.ImagePadTokenizer(), max_context=65536, vision=False
        )
        image = self._png_data_url()
        pdf = base64.b64encode(pdf_bytes()).decode()
        pdf_url = "data:application/pdf;base64," + pdf
        chat = {
            "image_url": {"type": "image_url", "image_url": {"url": image}},
            "file": {
                "type": "file",
                "file": {"filename": "a.pdf", "file_data": pdf_url},
            },
        }
        responses = {
            "input_image": {"type": "input_image", "image_url": image},
            "input_file": {
                "type": "input_file",
                "filename": "a.pdf",
                "file_data": pdf_url,
            },
        }
        anthropic = {
            "image": {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": image.partition(",")[2],
                },
            },
            "document": {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": pdf,
                },
            },
        }
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "look", "arguments": "{}"},
        }
        modality = {
            "image_url": "image",
            "input_image": "image",
            "image": "image",
            "file": "PDF",
            "input_file": "PDF",
            "document": "PDF",
        }
        # Every API, with each part in a user turn and in a tool result.
        cases = []
        for kind, part in chat.items():
            tool_result = [
                {"role": "user", "content": "look"},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "call_1", "content": [part]},
            ]
            for path in ("/v1/chat/completions", "/apply-template"):
                for messages in ([{"role": "user", "content": [part]}], tool_result):
                    cases.append((path, kind, self.body(messages=messages)))
        for kind, part in responses.items():
            tool_result = [
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "look",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "call_1", "output": [part]},
            ]
            for items in ([{"role": "user", "content": [part]}], tool_result):
                cases.append(("/v1/responses", kind, self.responses_body(input=items)))
            # Stored history is normalized with the new input, like any item.
            history_id = f"resp_{kind}"
            harness.app.response_store.put(
                {"id": history_id}, [{"role": "user", "content": [part]}]
            )
            cases.append(
                (
                    "/v1/responses",
                    kind,
                    self.responses_body(input="again", previous_response_id=history_id),
                )
            )
        for kind, block in anthropic.items():
            tool_result = [
                {"role": "user", "content": "look"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "look",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [block],
                        }
                    ],
                },
            ]
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                for messages in ([{"role": "user", "content": [block]}], tool_result):
                    cases.append((path, kind, self.anthropic_body(messages=messages)))
        with (
            mock.patch.object(
                images,
                "decode_data_url",
                wraps=images.decode_data_url,
            ) as decode,
            mock.patch.object(
                documents, "pdf_content", wraps=documents.pdf_content
            ) as render,
        ):
            for path, kind, body in cases:
                with self.subTest(path=path, kind=kind):
                    status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 400, payload)
                    self.assertEqual(
                        json.loads(payload)["error"]["message"],
                        f"{modality[kind]} input is not supported: "
                        "this model is serving without vision "
                        "(started with --language-only)",
                    )
            decode.assert_not_called()
            render.assert_not_called()
        self.assertEqual(runtime.requests, [])
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        self._wait_for_http_active(harness.server.request_bodies, 0)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 200, payload)

    def test_conversions_leave_media_to_message_normalization(self):
        from dev.tests.engine.test_documents import document_block, render_pdf

        image = self._png_data_url()
        document = document_block(title="Report", context="Fixture")
        anthropic = api_shapes.anthropic_to_chat_prompt
        responses = api_shapes.responses_to_chat_body
        with (
            mock.patch.object(images, "decode_data_url", side_effect=AssertionError),
            mock.patch.object(documents, "_render", side_effect=AssertionError),
        ):
            converted = {
                "responses": responses(
                    {},
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "input_image", "image_url": image},
                                {"type": "input_file", "file_data": image},
                            ],
                        }
                    ],
                )[0]["messages"],
                "anthropic": anthropic(
                    {
                        "model": "m",
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": image.partition(",")[2],
                                        },
                                    },
                                    document,
                                ],
                            }
                        ],
                    },
                    thinking_resolver=no_signed_thinking,
                )["messages"],
            }
        for shape, messages in converted.items():
            with self.subTest(shape=shape):
                kinds = [part["type"] for part in messages[0]["content"]]
                self.assertEqual(kinds[0], "image_url")
                self.assertEqual(kinds[-1], "file")
                with self.assertRaisesRegex(api.APIError, "^image input"):
                    api_shapes.normalize_messages(
                        messages, vision=False, deadline=FOREVER
                    )
                with self.assertRaisesRegex(api.APIError, "^PDF input"):
                    api_shapes.normalize_messages(
                        [{"role": "user", "content": messages[0]["content"][1:]}],
                        vision=False,
                        deadline=FOREVER,
                    )
        # Normalization renders the document's PDF after its title and context.
        self.assertEqual(
            api_shapes.normalize_messages(
                converted["anthropic"], vision=True, deadline=FOREVER
            )[0]["content"][1:],
            [
                {"type": "text", "text": "Report\n"},
                {"type": "text", "text": "Fixture\n"},
                *render_pdf(),
            ],
        )

    def test_vision_capability_is_advertised_by_status_and_models(self):
        for vision, modalities in ((True, ["text", "image", "pdf"]), (False, ["text"])):
            with self.subTest(vision=vision):
                harness = self.harness(
                    FakeRuntime(), vision=vision, served_model_names=("local",)
                )
                status, _, payload = harness.request("GET", "/status")
                self.assertEqual(status, 200)
                snapshot = json.loads(payload)
                self.assertIs(snapshot["vision"], vision)
                self.assertEqual(snapshot["input_modalities"], modalities)
                status, _, payload = harness.request("GET", "/v1/models")
                self.assertEqual(status, 200)
                models = json.loads(payload)["data"]
                self.assertEqual(
                    [model["id"] for model in models], ["test-model", "local"]
                )
                for model in models:
                    self.assertIs(model["vision"], vision)
                    self.assertEqual(model["input_modalities"], modalities)
                    status, _, detail = harness.request(
                        "GET", f"/v1/models/{model['id']}"
                    )
                    self.assertEqual((status, json.loads(detail)), (200, model))

    def test_image_count_is_checked_before_decoding(self):
        app = self.harness(FakeRuntime(), tokenizer=self.ImagePadTokenizer()).app
        part = self._image_message()["content"][1]
        limit = native_wire.MAX_IMAGE_SPANS
        messages = [
            {"role": "user", "content": [part] * limit},
            {"role": "tool", "content": [part]},
        ]
        with mock.patch.object(images, "decode_data_url") as decode:
            with self.assertRaisesRegex(api.APIError, f"at most {limit} images"):
                app._prepare_images(messages, FOREVER, check_context=False)
            decode.assert_not_called()
        self.assertEqual(app.images.stats()["request_bytes"], 0)
        prepared = app._prepare_images(messages[:1], FOREVER, check_context=False)
        self.assertEqual(len(prepared), limit)
        del prepared
        self.assertEqual(app.images.stats()["request_bytes"], 0)

    def test_image_context_is_checked_before_expanding_placeholders(self):
        app = self.harness(FakeRuntime(), tokenizer=self.ImagePadTokenizer()).app
        image = SimpleNamespace(
            tokens=app.max_context,
            pixels=b"",
            grid_height=16,
            grid_width=32,
            digest_lo=0,
            digest_hi=0,
        )
        pad = app.tokenizer.convert_tokens_to_ids(api_shapes.IMAGE_PAD_TOKEN)
        with self.assertRaisesRegex(api.APIError, "context window"):
            app._expand_image_pads([pad], [image], [0])

    def test_image_preparation_stops_at_aggregate_budget(self):
        app = self.harness(FakeRuntime()).app
        image = SimpleNamespace(tokens=1, pixels=b"x" * 512)
        messages = [
            {
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64,AA=="},
                    }
                ]
                * 3
            }
        ]
        with (
            mock.patch.object(native_wire, "MAX_FRAME_PAYLOAD_BYTES", 1024),
            mock.patch.object(app.images, "prepare", return_value=image) as prepare,
            self.assertRaisesRegex(api.APIError, "request size limit"),
        ):
            app._prepare_images(messages, FOREVER)
        self.assertEqual(prepare.call_count, 2)

    def test_image_preparation_stops_once_the_request_expires(self):
        app = self.harness(FakeRuntime()).app
        image = SimpleNamespace(tokens=1, pixels=b"x")
        part = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        clock = [100.0]

        def prepare(*_args):
            # Each image takes a second.
            clock[0] += 1.0
            return image

        with (
            mock.patch.object(
                backend_api, "time", SimpleNamespace(monotonic=lambda: clock[0])
            ),
            mock.patch.object(app.images, "prepare", side_effect=prepare) as prepared,
            self.assertRaises(api.APIError) as caught,
        ):
            app._prepare_images([{"content": [part] * 3}], 100.5)
        self.assertEqual(caught.exception.status, 504)
        self.assertEqual(prepared.call_count, 1)
        self.assertEqual(app.images.stats()["request_bytes"], 0)

    def test_image_request_budget_survives_native_owner_and_recovers(self):
        app = self.harness(
            FakeRuntime(), tokenizer=self.ImagePadTokenizer(), max_context=1024
        ).app
        self.enterContext(
            mock.patch.object(images.ImageCache, "REQUEST_BUDGET_BYTES", 256 * 256 * 3)
        )
        app.images = images.ImageCache()
        job = app.prepare(self.body(messages=[self._image_message()]), deadline=FOREVER)
        native_request = app.backend._generation_request(job)
        self.assertIs(native_request.image_owner, job.image_owner)
        del job
        with self.assertRaisesRegex(api.APIError, "image memory budget") as failure:
            app.prepare(self.body(messages=[self._image_message()]), deadline=FOREVER)
        self.assertEqual(failure.exception.status, 503)
        del native_request
        self.assertEqual(app.images.stats()["request_bytes"], 0)
        job = app.prepare(self.body(messages=[self._image_message()]), deadline=FOREVER)
        self.assertGreater(app.images.stats()["request_bytes"], 0)
        del job
        self.assertEqual(app.images.stats()["request_bytes"], 0)

    def test_anthropic_and_responses_images_reach_the_same_pipeline(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=self.ImagePadTokenizer())
        url = self._png_data_url((30, 30, 200))
        media_type, _, data = url.partition(";base64,")
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            self.anthropic_body(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "before"},
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type.removeprefix("data:"),
                                    "data": data,
                                },
                            },
                            {"type": "text", "text": "after"},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [part["type"] for part in rendered[0]["content"]],
            ["text", "image_url", "text"],
        )
        self.assertEqual(len(runtime.requests[0].frame.image_spans), 1)

        status, _, _ = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                input=[
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "look"},
                            {"type": "input_image", "image_url": url},
                        ],
                    }
                ]
            ),
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(runtime.requests[1].frame.image_spans), 1)
        self.assertEqual(
            runtime.requests[1].frame.image_spans, runtime.requests[0].frame.image_spans
        )

    def test_tool_results_carry_images_like_user_content(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=self.ImagePadTokenizer())
        url = self._png_data_url((30, 200, 30))
        media_type, _, data = url.partition(";base64,")
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            self.anthropic_body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "screenshot",
                                "input": {},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [
                                    {"type": "text", "text": "captured"},
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": media_type.removeprefix(
                                                "data:"
                                            ),
                                            "data": data,
                                        },
                                    },
                                ],
                            }
                        ],
                    },
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-1]["role"], "tool")
        self.assertEqual(
            [part["type"] for part in rendered[-1]["content"]], ["text", "image_url"]
        )
        request = runtime.requests[0].frame
        self.assertEqual(request.prompt_tokens, (101, *([50] * 64), 102))
        (span,) = request.image_spans
        self.assertEqual((span.offset, span.tokens), (1, 64))

        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                messages=[
                    {"role": "user", "content": "screenshot it"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "screenshot", "arguments": "{}"},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "captured"},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    },
                ]
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[-1]["role"], "tool")
        self.assertEqual(
            [part["type"] for part in rendered[-1]["content"]], ["text", "image_url"]
        )
        self.assertEqual(runtime.requests[1].frame.image_spans, request.image_spans)

        # Responses tool outputs use the same image pixels and span geometry,
        # including when the tool result is replayed from stored history.
        for stream in (False, True):
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                self.responses_body(
                    stream=stream,
                    reasoning={"effort": "none"},
                    input=[
                        {"role": "user", "content": "screenshot it"},
                        {
                            "type": "function_call",
                            "call_id": "call_1",
                            "name": "screenshot",
                            "arguments": "{}",
                        },
                        {
                            "type": "function_call_output",
                            "call_id": "call_1",
                            "output": [
                                {"type": "input_text", "text": "captured"},
                                {"type": "input_image", "image_url": url},
                            ],
                        },
                    ],
                ),
            )
            self.assertEqual(status, 200, payload)
            response = (
                self.response_events(payload)[-1]["response"]
                if stream
                else json.loads(payload)
            )
            rendered, _ = harness.tokenizer.templates[-1]
            self.assertEqual(rendered[-1]["role"], "tool")
            self.assertEqual(rendered[-1]["tool_call_id"], "call_1")
            self.assertEqual(
                [part["type"] for part in rendered[-1]["content"]],
                ["text", "image_url"],
            )
            self.assertEqual(
                runtime.requests[-1].frame.image_spans, request.image_spans
            )
            self.assertEqual(
                runtime.requests[-1].frame.image_pixels, request.image_pixels
            )
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                self.responses_body(
                    previous_response_id=response["id"], input="look again"
                ),
            )
            self.assertEqual(status, 200, payload)
            self.assertEqual(
                runtime.requests[-1].frame.image_spans, request.image_spans
            )

    def test_responses_tool_images_reject_invalid_content_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=self.ImagePadTokenizer())
        for content in (
            {"type": "input_image", "image_url": "https://example.com/image.png"},
            {"type": "input_image", "image_url": "data:image/png;base64,@@@"},
            {"type": "input_file", "file_id": "not-supported"},
        ):
            with self.subTest(content=content):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/responses",
                    self.responses_body(
                        input=[
                            {
                                "type": "function_call_output",
                                "call_id": "call_1",
                                "output": [content],
                            }
                        ]
                    ),
                )
                self.assertEqual(status, 400, payload)
        self.assertEqual(runtime.requests, [])

    def test_image_inputs_are_validated_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, tokenizer=self.ImagePadTokenizer())
        cases = (
            (
                [self._image_message("https://example.com/x.png")],
                "only data: image URLs",
            ),
            ([self._image_message("data:image/png;base64,@@@")], "not valid base64"),
            (
                [{"role": "user", "content": [{"type": "video", "video": "x"}]}],
                "video input is not supported",
            ),
            (
                [{"role": "user", "content": [{"type": "image_url", "image_url": 5}]}],
                "invalid image content part",
            ),
            (
                [
                    {
                        "role": "system",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ],
                "only text message content",
            ),
        )
        for messages, message in cases:
            with self.subTest(message=message):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(messages=messages)
                )
                self.assertEqual(status, 400)
                self.assertIn(message, json.loads(payload)["error"]["message"])
        self.assertEqual(runtime.requests, [])

        # A template that drops the placeholder cannot carry the image.
        plain = self.harness(runtime)
        status, _, payload = plain.request(
            "POST", "/v1/chat/completions", self.body(messages=[self._image_message()])
        )
        self.assertEqual(status, 400)
        self.assertIn(
            "does not define the image pad", json.loads(payload)["error"]["message"]
        )

    def test_anthropic_messages_nonstream_stream_and_errors(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime)
        status, content_type, payload = harness.request(
            "POST", "/v1/messages", self.anthropic_body()
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(content_type, "application/json")
        message = json.loads(payload)
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(
            message["content"], [{"type": "text", "text": "plain answer\n"}]
        )
        self.assertEqual(message["stop_reason"], "end_turn")
        self.assertEqual(
            message["usage"],
            {"input_tokens": 1, "cache_read_input_tokens": 1, "output_tokens": 1},
        )

        # Standard Anthropic query parameters do not change endpoint routing.
        status, _, payload = harness.request(
            "POST", "/v1/messages?beta=true", self.anthropic_body()
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["type"], "message")

        status, content_type, payload = harness.request(
            "POST", "/v1/messages", self.anthropic_body(stream=True)
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(content_type, "text/event-stream")
        events = self.response_events(payload)
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-2]["type"], "message_delta")
        self.assertEqual(events[-2]["delta"]["stop_reason"], "end_turn")
        self.assertEqual(events[-1], {"type": "message_stop"})
        text = "".join(
            event["delta"]["text"]
            for event in events
            if event["type"] == "content_block_delta"
            and event["delta"]["type"] == "text_delta"
        )
        self.assertEqual(text, "plain answer\n")

        body = self.anthropic_body()
        del body["max_tokens"]
        status, _, payload = harness.request("POST", "/v1/messages", body)
        self.assertEqual(status, 400)
        error = json.loads(payload)
        self.assertEqual(error["type"], "error")
        self.assertEqual(error["error"]["type"], "invalid_request_error")

    def test_anthropic_count_tokens_matches_generation_without_admission(self):
        class InputTokenizer(FakeTokenizer):
            def apply_chat_template(
                self, messages, add_generation_prompt=False, **kwargs
            ):
                prompt = super().apply_chat_template(
                    messages, add_generation_prompt=add_generation_prompt, **kwargs
                )
                return json.dumps([messages, kwargs], sort_keys=True) + prompt

            def __call__(self, text, **kwargs):
                return {"input_ids": list(text.encode())}

        runtime = FakeRuntime()
        factory = FakeConstraintFactory()
        harness = self.harness(
            runtime,
            tokenizer=InputTokenizer(),
            constraint_factory=factory,
            max_context=32768,
        )
        tools = [
            {
                "name": "read_file",
                "input_schema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ]
        history = [
            {"role": "user", "content": "read it"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "Inspect the file."},
                    {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "read_file",
                        "input": {"path": "hello.py"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "hello"},
                    {"type": "text", "text": "Summarize."},
                ],
            },
        ]
        cases = [
            {},
            {
                "system": [{"type": "text", "text": "Be concise."}],
                "thinking": {"type": "enabled", "budget_tokens": 1024},
            },
            {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}},
            {
                "tools": tools,
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "integer"}},
                            "required": ["answer"],
                        },
                    }
                },
            },
            *(
                {"messages": history, "tools": tools, "tool_choice": choice}
                for choice in (
                    {"type": "none"},
                    {"type": "auto"},
                    {"type": "any"},
                    {"type": "tool", "name": "read_file"},
                )
            ),
        ]
        counts = []
        for index, extra in enumerate(cases):
            with self.subTest(extra=extra):
                body = self.anthropic_body(**extra)
                del body["max_tokens"]
                with (
                    mock.patch.object(
                        request_frontend, "Job", side_effect=AssertionError("Job")
                    ),
                    mock.patch.object(
                        factory, "create", side_effect=AssertionError("grammar")
                    ),
                ):
                    for suffix in ("", "?beta=true"):
                        status, _, payload = harness.request(
                            "POST", "/v1/messages/count_tokens" + suffix, body
                        )
                        self.assertEqual(status, 200, payload)
                        counted = json.loads(payload)
                        self.assertEqual(set(counted), {"input_tokens"})
                chat, _ = api.anthropic_to_chat_body(
                    {**body, "max_tokens": 8}, thinking_resolver=no_signed_thinking
                )
                job = harness.app.prepare(chat, deadline=FOREVER)
                self.assertEqual(counted["input_tokens"], len(job.prompt_tokens))
                self.assertEqual(job.request_id, index + 1)
                counts.append(counted["input_tokens"])
        self.assertGreater(len(set(counts)), 2)
        self.assertEqual(runtime.requests, [])
        self._wait_for_http_active(harness.server.requests, 0)

    def test_anthropic_count_tokens_can_measure_over_context_images(self):
        harness = self.harness(
            FakeRuntime(), tokenizer=self.ImagePadTokenizer(), max_context=16
        )
        data = self._png_data_url().partition(";base64,")[2]
        image = {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": data,
            },
        }
        body = self.anthropic_body(
            messages=[{"role": "user", "content": [image, image]}]
        )
        del body["max_tokens"]
        with mock.patch.object(
            harness.app, "_expand_image_pads", side_effect=AssertionError("expansion")
        ):
            status, _, payload = harness.request(
                "POST", "/v1/messages/count_tokens", body
            )
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload), {"input_tokens": 130})
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        chat, _ = api.anthropic_to_chat_body(
            {**body, "max_tokens": 1}, thinking_resolver=no_signed_thinking
        )
        with self.assertRaisesRegex(api.APIError, "context window"):
            harness.app.prepare(chat, deadline=FOREVER)
        harness.app.max_context = 256
        job = harness.app.prepare(chat, deadline=FOREVER)
        self.assertEqual(len(job.prompt_tokens), 130)
        del job
        self.assertEqual(harness.app.images.stats()["request_bytes"], 0)
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_anthropic_count_tokens_validates_input_and_releases_capacity(self):
        harness = self.harness(FakeRuntime())
        valid = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
        }
        for body, expected in (
            ([], 400),
            ({}, 400),
            ({"messages": valid["messages"]}, 400),
            ({"model": "test-model"}, 400),
            ({**valid, "messages": []}, 400),
            ({**valid, "model": "other-model"}, 404),
            ({**valid, "tools": "bad"}, 400),
            ({**valid, "thinking": {"type": "bad"}}, 400),
            (
                {
                    **valid,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "invalid",
                                    },
                                }
                            ],
                        }
                    ],
                },
                400,
            ),
        ):
            with self.subTest(body=body):
                status, _, payload = harness.request(
                    "POST", "/v1/messages/count_tokens?beta=true", body
                )
                self.assertEqual(status, expected, payload)
                self.assertEqual(json.loads(payload)["type"], "error")
                self._wait_for_http_active(harness.server.requests, 0)
                self.assertEqual(harness.app.preparation_active, 0)
        with mock.patch.object(
            FakeTokenizer, "__call__", return_value={"input_ids": list(range(256))}
        ):
            status, _, payload = harness.request(
                "POST", "/v1/messages/count_tokens", valid
            )
        self.assertEqual((status, json.loads(payload)), (200, {"input_tokens": 256}))
        for _ in range(harness.app.preparation_capacity):
            harness.app.preparation_slots.acquire()
        try:
            status, _, payload = harness.request(
                "POST", "/v1/messages/count_tokens", {**valid, "timeout": 0.02}
            )
            self.assertEqual(status, 504, payload)
        finally:
            for _ in range(harness.app.preparation_capacity):
                harness.app.preparation_slots.release()
        self._wait_for_http_active(harness.server.requests, 0)
        self.assertEqual(harness.app.preparation_waiting, 0)
        self.assertEqual(harness.backend.runtime.requests, [])

    def test_anthropic_tool_history_and_choice_use_one_chat_pipeline(self):
        translated, _ = api.anthropic_to_chat_body(
            self.anthropic_body(
                system=[{"type": "text", "text": "be exact"}],
                messages=[
                    {"role": "user", "content": "read it"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_1",
                                "name": "read_file",
                                "input": {"path": "a.py"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_1",
                                "content": [{"type": "text", "text": "contents"}],
                            },
                            {"type": "text", "text": "summarize"},
                        ],
                    },
                ],
                tools=[
                    {
                        "name": "read_file",
                        "description": "Read a local file",
                        "input_schema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    }
                ],
                tool_choice={
                    "type": "tool",
                    "name": "read_file",
                    "disable_parallel_tool_use": True,
                },
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(
            translated["messages"][0], {"role": "system", "content": "be exact"}
        )
        self.assertEqual(translated["messages"][2]["tool_calls"][0]["id"], "toolu_1")
        self.assertEqual(translated["messages"][3]["role"], "tool")
        self.assertEqual(translated["messages"][4]["content"], "summarize")
        self.assertEqual(
            translated["tool_choice"],
            {"type": "function", "function": {"name": "read_file"}},
        )
        self.assertFalse(translated["parallel_tool_calls"])

    def test_anthropic_adaptive_thinking_maps_reasoning_effort(self):
        translated, _ = api.anthropic_to_chat_body(
            self.anthropic_body(
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(translated["reasoning_effort"], "high")
        translated, _ = api.anthropic_to_chat_body(
            self.anthropic_body(
                thinking={"type": "adaptive"},
                output_config={"effort": "low"},
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(translated["reasoning_effort"], "low")

    def test_anthropic_adaptive_effort_rejects_non_strings_before_admission(self):
        runtime = FakeRuntime(Plan(batches=[(3,)]))
        harness = self.harness(runtime)
        for effort in ([], {}, None, True, 1):
            with self.subTest(effort=effort):
                status, _, raw = harness.request(
                    "POST",
                    "/v1/messages",
                    self.anthropic_body(
                        thinking={"type": "adaptive"},
                        output_config={"effort": effort},
                    ),
                )
                self.assertEqual(status, 400)
                self.assertEqual(
                    json.loads(raw)["error"]["type"], "invalid_request_error"
                )
        self.assertEqual(runtime.requests, [])
        status, _, _ = harness.request(
            "POST",
            "/v1/messages",
            self.anthropic_body(
                thinking={"type": "adaptive"}, output_config={"effort": "low"}
            ),
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(runtime.requests), 1)

    def test_anthropic_strips_nonsemantic_billing_system_block(self):
        def translated(metadata):
            chat, _ = api.anthropic_to_chat_body(
                self.anthropic_body(
                    system=[
                        {
                            "type": "text",
                            "text": f"x-anthropic-billing-header: {metadata}",
                        },
                        {
                            "type": "text",
                            "text": "stable agent system",
                            "cache_control": {"type": "ephemeral"},
                        },
                        {"type": "text", "text": "dynamic status"},
                    ]
                ),
                thinking_resolver=no_signed_thinking,
            )
            return chat

        first = translated("one")
        self.assertEqual(first, translated("two"))
        self.assertEqual(
            first["messages"][0],
            {"role": "system", "content": "stable agent systemdynamic status"},
        )

    def test_anthropic_preserves_inline_system_messages(self):
        translated, _ = api.anthropic_to_chat_body(
            self.anthropic_body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "system", "content": "dynamic system update"},
                    {"role": "assistant", "content": "acknowledged"},
                    {"role": "user", "content": "continue"},
                ]
            ),
            thinking_resolver=no_signed_thinking,
        )
        self.assertEqual(
            translated["messages"],
            [
                {"role": "user", "content": "hello"},
                {"role": "system", "content": "dynamic system update"},
                {"role": "assistant", "content": "acknowledged"},
                {"role": "user", "content": "continue"},
            ],
        )

        body = self.anthropic_body(messages=[{"content": "missing role"}])
        with self.assertRaisesRegex(
            api.APIError, "require user/assistant/system roles"
        ):
            api.anthropic_to_chat_body(body, thinking_resolver=no_signed_thinking)

    def test_health_stays_live_when_native_is_not_ready(self):
        runtime = FakeRuntime()
        runtime.closed = True
        runtime.ready = False
        harness = self.harness(runtime)
        status, _, payload = harness.request("GET", "/health")
        self.assertEqual((status, json.loads(payload)), (200, {"status": "ok"}))
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual(
            (status, json.loads(payload)), (503, {"status": "unavailable"})
        )
        status, _, payload = harness.request("GET", "/status")
        self.assertFalse(json.loads(payload)["ready"])

    def test_status_identifies_the_http_instance_independently_of_readiness(self):
        first = self.harness(FakeRuntime())
        second = self.harness(FakeRuntime())
        before = first.server.status()["instance"]
        first.backend.runtime.ready = False
        status, _, payload = first.request("GET", "/status")
        snapshot = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertFalse(snapshot["ready"])
        self.assertEqual(snapshot["instance"], before)
        self.assertNotEqual(before["id"], second.server.status()["instance"]["id"])
        self.assertEqual(before["pid"], os.getpid())
        self.assertEqual(before["model"], "test-model")
        self.assertEqual((before["host"], before["port"]), first.server.server_address)
        self.assertGreater(before["started_at"], 0)
        self.assertLessEqual(before["started_at"], time.time())

    def test_http_error_logs_method_and_path_without_query_or_body(self):
        harness = self.harness(FakeRuntime())
        for method in ("GET", "POST", "DELETE"):
            with (
                self.subTest(method=method),
                mock.patch.object(api, "print_status") as output,
            ):
                status, _, _ = harness.request(
                    method, "/missing?token=private-query", {"private-body": "secret"}
                )
                self.assertEqual(status, 404)
                output.assert_called_once_with(
                    f"Error · not_found · {method} /missing", error=True
                )
        with mock.patch.object(api, "print_status") as output:
            status, _, _ = harness.request("POST", "/v1/messages?beta=true", {})
            self.assertEqual(status, 400)
            output.assert_called_once_with(
                "Error · invalid_request_error · POST /v1/messages", error=True
            )

    def test_streaming_sse_and_usage(self):
        harness = self.harness(FakeRuntime(Plan([[1], [2], [3]], reason="length")))
        status, content_type, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(stream=True, stream_options={"include_usage": True}),
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        events = [
            line[6:]
            for line in payload.decode().splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        self.assertEqual(deltas[0], {"role": "assistant", "content": ""})
        self.assertIn({"reasoning_content": "because "}, deltas)
        self.assertIn({"content": "answer\n"}, deltas)
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 3)
        self.assertAlmostEqual(
            chunks[-1]["metrics"]["request_latency"]["stream_tokens_per_second"],
            1000.0,
        )

    def test_stop_sequence_cancels_native_without_emitting_the_marker(self):
        runtime = FakeRuntime(Plan([[14], [15], [4]], reason="length", delay=0.01))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(stop="second", reasoning_effort="none"),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(response["choices"][0]["message"]["content"], "first ")
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(response["usage"]["completion_tokens"], 2)
        self.assertEqual(runtime.cancel_count, 1)

    def test_anthropic_cache_usage_and_matched_stop_sequence(self):
        for stream in (False, True):
            for matched_tokens in (0, 1):
                with self.subTest(stream=stream, matched_tokens=matched_tokens):
                    runtime = FakeRuntime(
                        Plan(
                            [[14], [15], [4]], delay=0.01, matched_tokens=matched_tokens
                        )
                    )
                    harness = self.harness(runtime)
                    status, _, payload = harness.request(
                        "POST",
                        "/v1/messages",
                        self.anthropic_body(
                            stream=stream, stop_sequences=["unused", "second"]
                        ),
                    )
                    self.assertEqual(status, 200, payload)
                    if stream:
                        events = self.response_events(payload)
                        usage = {
                            **events[0]["message"]["usage"],
                            **events[-2]["usage"],
                        }
                        finish = events[-2]["delta"]
                        content = "".join(
                            event["delta"]["text"]
                            for event in events
                            if event["type"] == "content_block_delta"
                        )
                    else:
                        finish = json.loads(payload)
                        usage = finish["usage"]
                        content = finish["content"][0]["text"]
                    self.assertEqual(
                        usage,
                        {
                            "input_tokens": 2 - matched_tokens,
                            "cache_read_input_tokens": matched_tokens,
                            "output_tokens": 2,
                        },
                    )
                    self.assertEqual(finish["stop_reason"], "stop_sequence")
                    self.assertEqual(finish["stop_sequence"], "second")
                    self.assertEqual(content, "first ")
                    self.assertEqual(runtime.cancel_count, 1)

    def test_usage_counts_only_tokens_before_the_thinking_delimiter(self):
        harness = self.harness(FakeRuntime(Plan([[1], [26], [27]])))
        with (
            # The fake vocabulary's </think> is token 26.
            mock.patch.object(backend_api, "THINK_END_TOKEN_ID", 26),
            self.openai_client(harness) as client,
        ):
            response = client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                temperature=0,
            )
        self.assertEqual(response.choices[0].message.content, "answer\n")
        self.assertEqual(
            response.usage.completion_tokens_details.reasoning_tokens,
            1,
        )
        self.assertEqual(response.usage.prompt_tokens_details.cached_tokens, 1)

    def test_usage_counts_reasoning_tokens_before_a_call_from_the_reasoning(self):
        # Where a call may follow, its tag ends the reasoning, and a later
        # </think> is dropped from the text.
        harness = self.harness(FakeRuntime(Plan([[1], [5], [26], [27]])))
        with (
            # The fake vocabulary's </think> is token 26, and token 5 is a
            # call, which begins with <tool_call>.
            mock.patch.object(backend_api, "THINK_END_TOKEN_ID", 26),
            mock.patch.object(backend_api, "TOOL_CALL_OPEN_TOKEN_ID", 5),
            self.openai_client(harness) as client,
        ):
            response = client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                tools=[{"type": "function", "function": {"name": "weather"}}],
                temperature=0,
            )
        message = response.choices[0].message
        self.assertEqual(message.reasoning_content, "because ")
        self.assertEqual(
            [
                (call.function.name, call.function.arguments)
                for call in message.tool_calls
            ],
            [("weather", '{"city":"Paris"}')],
        )
        self.assertEqual(message.content, "\nanswer\n")
        self.assertEqual(response.usage.completion_tokens_details.reasoning_tokens, 1)

    def test_stream_options_null_uses_defaults(self):
        harness = self.harness(FakeRuntime(Plan([[3]])))
        status, content_type, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                stream=True,
                stream_options=None,
                reasoning_effort="none",
            ),
        )
        self.assertEqual((status, content_type), (200, "text/event-stream"))
        events = [
            line[6:]
            for line in payload.decode().splitlines()
            if line.startswith("data: ")
        ]
        self.assertEqual(events[-1], "[DONE]")
        chunks = [json.loads(event) for event in events[:-1]]
        self.assertEqual(
            chunks[0]["choices"][0]["delta"],
            {"role": "assistant", "content": ""},
        )
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_tool_capable_chat_streams_text_before_done_without_repeating(self):
        plan = Plan([[14], [15]], delay=0.01, after_terminal=True)
        harness = self.harness(FakeRuntime(plan))
        tools = [{"type": "function", "function": {"name": "weather"}}]
        started = time.monotonic()
        connection, response = harness.open_stream(
            "/v1/chat/completions",
            self.body(
                stream=True,
                tools=tools,
                reasoning_effort="none",
            ),
        )
        parts = []
        try:
            self.assertEqual(response.status, 200)
            while not parts:
                data = self.next_sse_data(response)
                self.assertIsNotNone(data)
                self.assertNotEqual(data, "[DONE]")
                chunk = json.loads(data)
                if chunk["choices"]:
                    text = chunk["choices"][0]["delta"].get("content")
                    if text:
                        parts.append(text)
            self.assertLess(time.monotonic() - started, 0.5)
            self.assertTrue(plan.terminal.wait(1))
            self.assertFalse(plan.terminal_release.is_set())
            plan.terminal_release.set()
            while True:
                data = self.next_sse_data(response)
                self.assertIsNotNone(data)
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk["choices"]:
                    text = chunk["choices"][0]["delta"].get("content")
                    if text:
                        parts.append(text)
        finally:
            plan.terminal_release.set()
            response.close()
            connection.close()
        self.assertEqual(parts, ["first ", "second\n"])

    def test_tool_capable_responses_streams_text_before_done_without_repeating(self):
        plan = Plan([[14], [15]], delay=0.01, after_terminal=True)
        harness = self.harness(FakeRuntime(plan))
        tools = [{"type": "function", "name": "weather"}]
        started = time.monotonic()
        connection, response = harness.open_stream(
            "/v1/responses",
            self.responses_body(
                stream=True,
                tools=tools,
                reasoning={"effort": "none"},
            ),
        )
        parts, completed = [], None
        try:
            self.assertEqual(response.status, 200)
            while not parts:
                data = self.next_sse_data(response)
                self.assertIsNotNone(data)
                event = json.loads(data)
                if event["type"] == "response.output_text.delta":
                    parts.append(event["delta"])
            self.assertLess(time.monotonic() - started, 0.5)
            self.assertTrue(plan.terminal.wait(1))
            self.assertFalse(plan.terminal_release.is_set())
            plan.terminal_release.set()
            while completed is None:
                data = self.next_sse_data(response)
                self.assertIsNotNone(data)
                event = json.loads(data)
                if event["type"] == "response.output_text.delta":
                    parts.append(event["delta"])
                if event["type"] == "response.completed":
                    completed = event["response"]
        finally:
            plan.terminal_release.set()
            response.close()
            connection.close()
        self.assertEqual(parts, ["first ", "second\n"])
        message = next(
            item for item in completed["output"] if item["type"] == "message"
        )
        self.assertEqual(message["content"][0]["text"], "first second\n")

    def test_tps_omits_prefill_token_and_invalid_timings(self):
        result = backend_api.NativeResult(
            "stop", 1, 1, 1.0, 2.0, 3.0, 1, first_token_batch_tokens=1
        )
        metrics = metrics_dict(result)
        self.assertNotIn("stream_tokens_per_second", metrics["request_latency"])
        self.assertEqual(metrics["prefill"]["tokens"], 1)
        result.completion_tokens = 3
        for interval in (0.0, math.inf, 5e-324):
            result.first_token_to_done_ms = interval
            self.assertNotIn(
                "stream_tokens_per_second", metrics_dict(result)["request_latency"]
            )

    def test_stream_rate_excludes_the_whole_first_speculative_batch(self):
        for batches, remaining in (([[14, 15]], 0), ([[14, 15], [14, 15, 4]], 3)):
            with self.subTest(batches=batches):
                harness = self.harness(FakeRuntime(Plan(batches)))
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
                )
                self.assertEqual(status, 200)
                metrics = json.loads(payload)["metrics"]
                self.assertEqual(metrics["decode"]["tokens"], remaining)
                latency = metrics["request_latency"]
                if remaining:
                    self.assertEqual(latency["stream_tokens_per_second"], 1500.0)
                else:
                    self.assertNotIn("stream_tokens_per_second", latency)

    def test_request_record_contains_metrics_but_console_omits_prompt_and_id(self):
        records = []
        harness = self.harness(FakeRuntime(), request_logger=records.append)
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["outcome"], "stop")
        self.assertNotIn("queue_ms", record)
        self.assertNotIn("queue_ms", record["metrics"])
        self.assertNotIn("hello", json.dumps(record))

        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            diagnostics.print_request(record)
        line = output.getvalue()
        self.assertRegex(line, r"^\d{2}:\d{2}:\d{2} Done · input [^\n]*\n$")
        self.assertNotIn("request_id", line)
        self.assertNotIn("hello", line)

    def test_a_failing_request_logger_is_reported_without_failing_the_request(self):
        logged = []
        harness = self.harness(
            FakeRuntime(),
            request_logger=lambda _record: 1 / 0,
        )
        with mock.patch.object(
            backend_api, "log_unexpected", side_effect=logged.append
        ):
            status, _, _ = harness.request(
                "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
            )
        self.assertEqual(status, 200)
        self.assertEqual(len(logged), 1)
        self.assertIsInstance(logged[0], ZeroDivisionError)

    def test_latency_histograms_cover_http_preparation_and_token_batches(self):
        harness = self.harness(FakeRuntime(Plan([[4, 4], [4]], delay=0.01)))
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200, payload)
        # The response may arrive just before the handler records its final timer.
        until = time.monotonic() + 1
        while time.monotonic() < until:
            snapshot = harness.app.latencies.snapshot()
            if snapshot["http_request"]["count"]:
                break
            time.sleep(0.001)
        for stage in (
            "http_request",
            "upload",
            "preparation_queue",
            "preparation",
            "template",
            "tokenization",
            "images",
            "http_ttft",
            "output_interval",
        ):
            with self.subTest(stage=stage):
                self.assertEqual(snapshot[stage]["count"], 1)
                self.assertGreater(snapshot[stage]["sum"], 0)
        self.assertGreater(
            snapshot["http_request"]["sum"], snapshot["http_ttft"]["sum"]
        )
        status, _, payload = harness.request("GET", "/metrics")
        self.assertEqual(status, 200, payload)
        self.assertIn(b"richengine_http_ttft_seconds_count 1", payload)
        self.assertIn(b"richengine_output_interval_seconds_count 1", payload)

    def test_console_request_summary(self):
        record = {
            "request_id": 123,
            "outcome": "stop",
            "prompt_tokens": 10240,
            "completion_tokens": 320,
            "metrics": {
                "cache": {"matched_tokens": 8192},
                "request_latency": {
                    "ttft_ms": 800,
                    "stream_tokens_per_second": 85,
                },
            },
        }
        with (
            mock.patch.object(api.time, "strftime", return_value="14:32:08"),
            mock.patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            diagnostics.print_request(record)
        self.assertEqual(
            output.getvalue(),
            "14:32:08 Done · input 10,240 · cached 8,192 · output 320"
            " · TTFT 0.8s · 85.0 tok/s\n",
        )

    def test_console_shows_the_tool_block_signature(self):
        record = {
            "outcome": "stop",
            "prompt_tokens": 33_799,
            "completion_tokens": 12,
            "tools": {"count": 27, "signature": "1a2b3c4d"},
            "metrics": {"cache": {"matched_tokens": 6_656}},
        }
        with (
            mock.patch.object(api.time, "strftime", return_value="14:32:08"),
            mock.patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            diagnostics.print_request(record)
        self.assertEqual(
            output.getvalue(),
            "14:32:08 Done · input 33,799 · cached 6,656 · output 12"
            " · tools 27·1a2b3c4d\n",
        )

    def test_console_cancellation_without_tokens_or_latency(self):
        with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
            diagnostics.print_request({"outcome": "cancelled", "prompt_tokens": 32})
        line = output.getvalue()
        self.assertIn("Cancelled · input 32 · cached 0 · output 0", line)
        self.assertNotIn("TTFT", line)
        self.assertNotIn("tok/s", line)

    def test_console_error_omits_private_details(self):
        with (
            mock.patch("sys.stdout", new_callable=io.StringIO) as output,
            mock.patch("sys.stderr", new_callable=io.StringIO) as errors,
        ):
            diagnostics.print_request(
                {
                    "outcome": "error",
                    "error_code": "context_length_exceeded",
                    "error_message": "private prompt\n用户输入",
                    "request_id": 123,
                }
            )
        self.assertRegex(
            errors.getvalue(), r"^\d{2}:\d{2}:\d{2} Error · context_length_exceeded\n$"
        )
        self.assertEqual(output.getvalue(), "")

    def test_console_error_names_the_engines_resource_reason(self):
        reason = (
            "requests past 147449 tokens keep their KV on the SSD cache, "
            "which takes no writes"
        )
        with mock.patch("sys.stderr", new_callable=io.StringIO) as errors:
            diagnostics.print_request(
                {
                    "outcome": "error",
                    "error_code": "capacity_exhausted",
                    "engine_reason": reason,
                    "error_message": "private prompt",
                }
            )
        self.assertRegex(
            errors.getvalue(),
            r"^\d{2}:\d{2}:\d{2} Error · capacity_exhausted · " + reason + "\n$",
        )

    def test_concurrent_console_lines_stay_whole(self):
        # Status lines on stdout and errors on stderr, both on one unbuffered
        # file, as `python -u server.py > log 2>&1` or launchd writes them.
        with tempfile.TemporaryFile() as log:
            streams = [
                io.TextIOWrapper(
                    io.FileIO(os.dup(log.fileno()), "w"), write_through=True
                )
                for _ in range(2)
            ]
            self.addCleanup(lambda: [stream.close() for stream in streams])

            def write(worker):
                for line in range(300):
                    diagnostics.print_status(
                        f"worker {worker} line {line}", error=worker % 2 == 1
                    )

            workers = [
                threading.Thread(target=write, args=(worker,)) for worker in range(8)
            ]
            with (
                mock.patch("sys.stdout", streams[0]),
                mock.patch("sys.stderr", streams[1]),
            ):
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join()
            log.seek(0)
            lines = log.read().decode().splitlines()
        self.assertEqual(len(lines), 8 * 300)
        for line in lines:
            self.assertRegex(line, r"^\d{2}:\d{2}:\d{2} worker \d line \d+$")

    def test_server_requires_explicit_model_and_paths(self):
        model = "community/custom-richengine"
        package = api.ROOT / "install/models" / model
        required = [
            str(package),
            "--tokenizer",
            str(package / "tokenizer"),
            "--model",
            model,
        ]
        for arguments in (
            # A bare serve now starts unloaded; a model directory without
            # --model, and a malformed model, still fail.
            required[:-2],
            [*required[:-1], "qwen3.8-27b"],
            [*required[:-1], "Qwen3.8-27B"],
            [*required[:-1], "https://huggingface.co/community/model"],
            [*required[:-1], "community/../model"],
        ):
            with (
                self.subTest(arguments=arguments),
                mock.patch("sys.stderr"),
                self.assertRaises(SystemExit),
            ):
                api.parse_args(arguments)
        empty = api.parse_args([])
        self.assertIsNone(empty.model)
        self.assertIsNone(empty.assembly_dir)
        args = api.parse_args(required)
        self.assertEqual(Path(args.assembly_dir), package)
        self.assertEqual(Path(args.tokenizer), package / "tokenizer")
        self.assertIsNone(args.max_context)
        self.assertIsNone(args.max_memory)
        self.assertEqual(args.max_cache_disk, 0)
        disk_args = api.parse_args([*required, "--max-cache-disk", "5G"])
        self.assertEqual(disk_args.max_cache_disk, 5 * 1024**3)
        self.assertIn(str(5 * 1024**3), hosting._native_command(disk_args))
        # A persistent cache names its directory; the server picks the default.
        persistent_args = api.parse_args(
            [*required, "--max-cache-disk", "5G", "--persistent-cache"]
        )
        self.assertEqual(
            hosting._native_command(persistent_args)[-5:-2],
            [str(5 * 1024**3), "--cache-dir", str(serve_options.DEFAULT_CACHE_DIR)],
        )
        directory_args = api.parse_args(
            [*required, "--max-cache-disk", "5G", "--persistent-cache"]
            + ["--cache-dir", "/srv/cache"]
        )
        self.assertEqual(
            hosting._native_command(directory_args)[-4:-2], ["--cache-dir", "/srv/cache"]
        )
        self.assertEqual(args.kv_format, "int8")
        self.assertEqual(
            hosting._native_command(args)[-2:], ["--kv-format", "int8"]
        )
        bf16_args = api.parse_args([*required, "--kv-format", "bf16"])
        self.assertEqual(
            hosting._native_command(bf16_args)[-2:], ["--kv-format", "bf16"]
        )
        fp8_args = api.parse_args([*required, "--kv-format", "fp8e4m3"])
        self.assertEqual(
            hosting._native_command(fp8_args)[-2:], ["--kv-format", "fp8e4m3"]
        )
        disk_bf16_args = api.parse_args(
            [*required, "--max-cache-disk", "5G", "--kv-format", "bf16"]
        )
        self.assertEqual(
            hosting._native_command(disk_bf16_args)[-3:],
            [str(5 * 1024**3), "--kv-format", "bf16"],
        )
        # The engine keeps its own default unless told one.
        self.assertIsNone(args.idle_release)
        self.assertNotIn("--idle-release", hosting._native_command(args))
        for value, text in (("30m", "1800.0"), ("off", "off")):
            release_args = api.parse_args([*required, "--idle-release", value])
            self.assertEqual(
                hosting._native_command(release_args)[-2:], ["--idle-release", text]
            )
        self.assertIsNone(args.decode_share)
        self.assertNotIn("--decode-share", hosting._native_command(args))
        share_args = api.parse_args(
            [*required, "--max-cache-disk", "5G", "--decode-share", "0"]
        )
        self.assertEqual(
            hosting._native_command(share_args)[-5:],
            [str(5 * 1024**3), "--kv-format", "int8", "--decode-share", "0.0"],
        )
        # The engine's per-image patch limit follows the pixel cap: the most
        # patches a resized image can have, a whole number of merge units.
        self.assertNotIn("--max-image-patches", hosting._native_command(args))
        for pixels, patches in (("1048576", "4096"), ("1000000", "3904")):
            pixel_args = api.parse_args([*required, "--max-image-pixels", pixels])
            self.assertEqual(
                hosting._native_command(pixel_args)[-2:],
                ["--max-image-patches", patches],
            )
        self.assertNotIn("--idle-sleep", hosting._native_command(args))
        sleep_args = api.parse_args([*required, "--allow-idle-sleep"])
        self.assertEqual(
            hosting._native_command(sleep_args)[-2:], ["--idle-sleep", "allow"]
        )
        # 'auto' keeps the engine's own default; only a chosen layout is
        # forwarded.
        self.assertEqual(args.weight_layout, "auto")
        self.assertNotIn("--weight-layout", hosting._native_command(args))
        for layout in ("block", "affine"):
            layout_args = api.parse_args(
                [*required, "--weight-layout", layout]
            )
            self.assertEqual(
                hosting._native_command(layout_args)[-2:],
                ["--weight-layout", layout],
            )
        self.assertIsNone(args.request_timeout)
        self.assertEqual(args.model, model)
        self.assertEqual(Path(args.binary).name, "richengine")
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        # No server option bounds the output of a request that names no
        # limit: it may use what the two-token prompt leaves of the window.
        app = make_frontend(tokenizer, backend, "test-model", 40000, 1, 2, vision=True)
        self.assertEqual(
            app.prepare(self.body(), deadline=FOREVER).max_new_tokens, 39998
        )
        with mock.patch("sys.stderr"):
            for value in ("-1", "65536"):
                with self.assertRaises(SystemExit):
                    api.parse_args([*required, "--port", value])

    def test_shutdown_timeout_argument_defaults_to_abort_and_validates_sign(self):
        model = "community/custom-richengine"
        package = api.ROOT / "install/models" / model
        required = [
            str(package),
            "--tokenizer",
            str(package / "tokenizer"),
            "--model",
            model,
        ]
        self.assertEqual(api.parse_args(required).shutdown_timeout, 0.0)
        args = api.parse_args([*required, "--shutdown-timeout", "2.5"])
        self.assertEqual(args.shutdown_timeout, 2.5)
        with mock.patch("sys.stderr"):
            for value in ("-1", "nan", "inf", "x"):
                with self.assertRaises(SystemExit):
                    api.parse_args([*required, "--shutdown-timeout", value])

    def test_width8_engine_selects_complete_sibling_and_falls_back(self):
        model = "community/custom-richengine"
        package = api.ROOT / "install/models" / model
        required = [
            str(package),
            "--tokenizer",
            str(package / "tokenizer"),
            "--model",
            model,
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for build in ("build", "build-w8"):
                (root / build).mkdir()
                for name in (
                    "richengine",
                    "richengine.metallib",
                    "richengine8.metallib",
                ):
                    (root / build / name).write_bytes(b"fixture")
            binary = root / "build/richengine"
            width8_args = api.parse_args(
                [*required, "--binary", str(binary), "--engine", "width8"]
            )
            self.assertEqual(
                hosting._native_command(width8_args)[0],
                str(root / "build-w8/richengine"),
            )
            # Width four remains exact, and an incomplete width8 sibling is
            # never a serving failure: it falls back to the production binary.
            width4_args = api.parse_args([*required, "--binary", str(binary)])
            self.assertEqual(hosting._native_command(width4_args)[0], str(binary))
            (root / "build-w8/richengine8.metallib").unlink()
            self.assertEqual(hosting._native_command(width8_args)[0], str(binary))

    def test_width8_engine_packaged_layout_selects_nested_sibling(self):
        with tempfile.TemporaryDirectory() as temporary:
            engine = Path(temporary) / "engine"
            wide = engine / "w8"
            wide.mkdir(parents=True)
            for directory in (engine, wide):
                for name in (
                    "richengine",
                    "richengine.metallib",
                    "richengine8.metallib",
                ):
                    (directory / name).write_bytes(b"fixture")
            selected = hosting._engine_binary(
                str(engine / "richengine"), Path("/missing"), "width8"
            )
            self.assertEqual(selected, str(wide / "richengine"))

    def test_public_ids_are_stable_and_unique_across_app_instances(self):
        tokenizer = FakeTokenizer()
        first_backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        second_backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(first_backend.close)
        self.addCleanup(second_backend.close)
        with mock.patch.object(
            api.secrets, "token_hex", side_effect=("boot_a", "boot_b")
        ):
            first = make_frontend(
                tokenizer, first_backend, "test-model", 128, 1, 2, vision=True
            )
            second = make_frontend(
                tokenizer, second_backend, "test-model", 128, 1, 2, vision=True
            )
        first_job = first.prepare(self.body(seed=1), deadline=FOREVER)
        second_job = second.prepare(self.body(seed=1), deadline=FOREVER)
        self.assertEqual((first_job.request_id, second_job.request_id), (1, 1))
        self.assertNotEqual(first_job.public_id, second_job.public_id)
        result = backend_api.NativeResult("stop", 2, 1, 1, 1, 1)
        first_id = api.completion_response(
            "test-model",
            first_job,
            result,
            {"role": "assistant", "content": "x"},
            False,
        )["id"]
        second_id = api.completion_response(
            "test-model",
            second_job,
            result,
            {"role": "assistant", "content": "x"},
            False,
        )["id"]
        self.assertNotEqual(first_id, second_id)
        self.assertEqual(
            api.stream_chunk("test-model", first_job.public_id, 1, {})["id"], first_id
        )
        first_job.created_at = 123
        with mock.patch.object(api.time, "time", return_value=999):
            response = api.responses_response(
                "test-model", first_job, "in_progress", []
            )
        self.assertEqual(response["created_at"], 123)

    def test_sigterm_uses_the_normal_main_cleanup_path(self):
        args = main_args()
        runtime = mock.Mock()
        backend = mock.Mock()
        host = mock.Mock(runtime=runtime, backend=backend)
        host.app = mock.Mock(model="test-model", max_context=131072, vision=False)
        server = mock.Mock(server_port=8000)
        handlers = {}
        order = []
        closing_handlers = []

        def install(signum, handler):
            if handler is api._interrupt:
                handlers[signum] = handler
                return signal.SIG_DFL
            handlers[signum] = handler
            self.assertIn(signum, (signal.SIGTERM, signal.SIGINT))

        host.close.side_effect = lambda: closing_handlers.append(dict(handlers))

        def serve():
            self.assertEqual(set(handlers), {signal.SIGTERM, signal.SIGINT})
            handlers[signal.SIGTERM](signal.SIGTERM, None)

        def bind(*_, **__):
            return server

        server.server_bind.side_effect = lambda: order.append("bind")
        host.load_initial.side_effect = lambda: order.append("load")
        server.serve_forever.side_effect = serve
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            mock.patch.object(api, "ModelHost", return_value=host),
            mock.patch.object(api, "FrontendServer", side_effect=bind),
            mock.patch.object(api.signal, "signal", side_effect=install),
            mock.patch("sys.stdout", new_callable=io.StringIO),
        ):
            api.main()
        self.assertEqual(
            handlers, {signal.SIGTERM: signal.SIG_IGN, signal.SIGINT: signal.SIG_IGN}
        )
        # While the engine exits gracefully, a second stop signal kills it and
        # exits without waiting for the rest of cleanup.
        (closing,) = closing_handlers
        self.assertIs(closing[signal.SIGTERM], closing[signal.SIGINT])
        runtime.kill.assert_not_called()
        with mock.patch.object(api.os, "_exit") as exit_now:
            closing[signal.SIGINT](signal.SIGINT, None)
        runtime.kill.assert_called_once_with()
        exit_now.assert_called_once_with(128 + signal.SIGINT)
        host.load_initial.assert_called_once_with()
        host.close.assert_called_once_with()
        server.serve_forever.assert_called_once()
        server.server_close.assert_called_once()
        server.server_bind.assert_called_once_with()
        server.server_activate.assert_called_once_with()
        self.assertEqual(order, ["bind", "load"])

    def test_host_build_wires_runtime_backend_and_frontend(self):
        args = main_args()
        runtime = mock.Mock()
        runtime.readiness = native_wire.ReadyEvent(
            max_concurrent_requests=4, max_context_tokens=262144, vision=False
        )
        backend = mock.Mock()
        tokenizer = object()
        with (
            mock.patch.object(hosting, "load_thinking_key", return_value=None),
            # model_host imports AutoTokenizer lazily, while the engine loads.
            mock.patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=tokenizer
            ),
            mock.patch.object(hosting, "validate_tokenizer") as validate,
            mock.patch.object(hosting, "ChatTemplates"),
            mock.patch.object(
                hosting.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ) as runtime_type,
            mock.patch.object(
                hosting, "NativeBackend", return_value=backend
            ) as backend_type,
            mock.patch.object(hosting, "ConstraintFactory", return_value=object()),
            mock.patch.object(
                hosting, "Frontend", return_value=mock.Mock()
            ) as app_type,
            mock.patch.object(hosting, "print_status"),
        ):
            host = hosting.ModelHost(args)
            host.load_initial()
        runtime_type.assert_called_once_with(
            [
                "richengine",
                "serve-native",
                "model",
                "auto",
                "auto",
            ],
            startup_timeout=hosting.NATIVE_START_TIMEOUT,
            pending_limit=1,
            eager_start=False,
            env=mock.ANY,
        )
        self.assertEqual(
            runtime_type.call_args.kwargs["env"]["RICHENGINE_PACKED_CACHE_ROOT"],
            str(install_paths.packed_cache_root()),
        )
        backend_type.assert_called_once_with(
            runtime,
            tokenizer,
            request_logger=diagnostics.print_request,
            think_end_id=validate.return_value.think_end_id,
            visible_token_ids=mock.ANY,
            tool_call_open_id=validate.return_value.tool_call_open_id,
            diffusion=False,
        )
        self.assertEqual(app_type.call_args.args[3], 262144)
        # No --request-timeout, no deadline.
        self.assertEqual(app_type.call_args.args[4], math.inf)
        self.assertEqual(app_type.call_args.args[5], 4)
        runtime.wait_ready.assert_called_once_with()
        self.assertIs(host.app, app_type.return_value)

    def test_host_build_marks_diffusion_models(self):
        args = main_args()
        runtime = mock.Mock()
        runtime.readiness = native_wire.ReadyEvent(
            max_concurrent_requests=4, max_context_tokens=262144, vision=False
        )
        backend = mock.Mock()
        with (
            mock.patch.object(hosting, "load_thinking_key", return_value=None),
            mock.patch(
                "transformers.AutoTokenizer.from_pretrained", return_value=object()
            ),
            mock.patch.object(hosting, "validate_tokenizer"),
            mock.patch.object(hosting, "ChatTemplates"),
            mock.patch.object(
                hosting.engine_runtime, "MultiplexedRuntime", return_value=runtime
            ),
            mock.patch.object(
                hosting, "NativeBackend", return_value=backend
            ) as backend_type,
            mock.patch.object(hosting, "ConstraintFactory", return_value=object()),
            mock.patch.object(hosting, "Frontend", return_value=mock.Mock()),
            mock.patch.object(hosting, "print_status"),
            tempfile.TemporaryDirectory() as root,
        ):
            # A packed diffusion manifest marks the target for the backend's
            # burst-aware throughput reporting.
            Path(root, "manifest.json").write_text('{"diffusion": {}}')
            Path(root, "tokenizer").mkdir()
            args.assembly_dir = root
            args.tokenizer = str(Path(root, "tokenizer"))
            host = hosting.ModelHost(args)
            host.load_initial()
        self.assertTrue(backend_type.call_args.kwargs["diffusion"])
        self.assertEqual(host.state, "loaded")

    def test_host_takes_vision_from_the_ready_event(self):
        for vision in (True, False):
            with self.subTest(vision=vision):
                runtime = mock.Mock()
                runtime.readiness = native_wire.ReadyEvent(4, 131072, vision)
                with (
                    mock.patch.object(hosting, "load_thinking_key", return_value=None),
                    mock.patch(
                        "transformers.AutoTokenizer.from_pretrained",
                        return_value=object(),
                    ),
                    mock.patch.object(hosting, "validate_tokenizer"),
                    mock.patch.object(hosting, "ChatTemplates") as templates_type,
                    mock.patch.object(
                        hosting.engine_runtime,
                        "MultiplexedRuntime",
                        return_value=runtime,
                    ),
                    mock.patch.object(hosting, "NativeBackend"),
                    mock.patch.object(hosting, "ConstraintFactory"),
                    mock.patch.object(hosting, "Frontend") as app_type,
                    mock.patch.object(hosting, "print_status") as status,
                ):
                    hosting.ModelHost(main_args()).load_initial()
                self.assertIs(app_type.call_args.kwargs["vision"], vision)
                self.assertIs(
                    app_type.call_args.kwargs["chat_templates"],
                    templates_type.return_value,
                )
                describe = templates_type.return_value.describe
                describe.assert_called_once_with()
                self.assertIn(
                    mock.call(f"Chat template · {describe.return_value}"),
                    status.call_args_list,
                )
                self.assertIn(
                    mock.call("Loading · test-model"),
                    status.call_args_list,
                )

    def test_main_wires_allowed_origins_and_warns_without_a_key(self):
        warning = mock.call(
            "Warning · --allowed-origin '*' without --api-key lets every web "
            "page open in a browser that reaches this server use it",
            error=True,
        )
        host = mock.Mock()
        host.app = mock.Mock(model="test-model", max_context=131072, vision=False)
        for origins, key, warned in (
            ([("tauri", "localhost", None)], None, False),
            ([ANY_ORIGIN], None, True),
            ([ANY_ORIGIN], "key", False),
        ):
            with self.subTest(origins=origins, key=key):
                with (
                    mock.patch.object(
                        api,
                        "parse_args",
                        return_value=main_args(allowed_origin=origins, api_key=key),
                    ),
                    mock.patch.object(api, "ModelHost", return_value=host),
                    mock.patch.object(
                        api,
                        "FrontendServer",
                        return_value=mock.Mock(server_port=8000),
                    ) as server_type,
                    mock.patch.object(api.signal, "signal"),
                    mock.patch.object(api, "print_status") as status,
                ):
                    api.main()
                self.assertEqual(
                    server_type.call_args.kwargs["allowed_origins"], origins
                )
                self.assertIs(warning in status.call_args_list, warned)

    def test_main_cleans_up_when_native_startup_fails_after_reserved_bind(self):
        args = main_args(max_context=128, max_memory=32 * 1024**3)
        host = mock.Mock(backend=None, runtime=None)
        host.load_initial.side_effect = api.engine_runtime.EngineUnhealthy("late")
        server = mock.Mock()
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            mock.patch.object(api, "ModelHost", return_value=host),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        server.server_bind.assert_called_once_with()
        server.server_activate.assert_not_called()
        server.server_close.assert_called_once_with()
        host.close.assert_called_once_with()
        self.assertIn("Error · late", stderr.getvalue())

    def test_main_drains_before_close_after_interrupt_with_timeout(self):
        args = main_args(shutdown_timeout=2.5)
        host = mock.Mock()
        host.app = mock.Mock(model="test-model", max_context=131072, vision=False)
        server = mock.Mock(server_port=8000)
        server.serve_forever.side_effect = KeyboardInterrupt
        events = []
        server.stop_accepting.side_effect = lambda: events.append("stop_accepting")
        host.drain.side_effect = lambda timeout: events.append(("drain", timeout))
        host.close.side_effect = lambda: events.append("close")
        server.server_close.side_effect = lambda: events.append("server_close")
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            mock.patch.object(api, "ModelHost", return_value=host),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api.signal, "signal"),
            mock.patch.object(api, "print_status"),
        ):
            api.main()
        host.drain.assert_called_once_with(2.5)
        host.close.assert_called_once_with()
        self.assertEqual(
            events,
            ["stop_accepting", ("drain", 2.5), "close", "server_close"],
        )

    def test_build_rejects_an_unservable_chat_template_and_closes_native(self):
        with (
            mock.patch.object(hosting, "load_thinking_key", return_value=None),
            mock.patch(
                "transformers.AutoTokenizer.from_pretrained",
                return_value=SimpleNamespace(chat_template=None),
            ),
            mock.patch.object(hosting, "validate_tokenizer"),
            mock.patch.object(hosting.engine_runtime, "MultiplexedRuntime") as runtime,
            self.assertRaises(ChatTemplateError),
        ):
            hosting.ModelHost(main_args()).load_initial()
        # The engine starts beneath the tokenizer's load, so the template's
        # failure tears it down: nothing serves.
        runtime.return_value.start.assert_called_once_with()
        runtime.return_value.close.assert_called_once_with()

    def test_main_rejects_port_conflict_before_loading_or_starting_native(self):
        args = main_args(port=8000)
        server = mock.Mock()
        server.server_bind.side_effect = OSError(48, "Address already in use")
        with (
            mock.patch.object(api, "parse_args", return_value=args),
            mock.patch.object(api, "FrontendServer", return_value=server),
            mock.patch.object(api, "ModelHost") as host_type,
            mock.patch.object(api.signal, "signal"),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stderr,
            self.assertRaisesRegex(SystemExit, "1"),
        ):
            api.main()
        host_type.assert_not_called()
        server.server_activate.assert_not_called()
        server.server_close.assert_called_once_with()
        self.assertIn("Address already in use", stderr.getvalue())

    def loaded_host(self, harness):
        """A real ModelHost publishing the harness's app, with no engine."""
        with mock.patch.object(hosting, "load_thinking_key", return_value=None):
            host = hosting.ModelHost(main_args())
        host.app = harness.app
        host.backend = harness.backend
        host.state = "loaded"
        harness.server.host = host
        return host

    def test_unload_frees_the_served_model(self):
        harness = self.harness(FakeRuntime())
        host = self.loaded_host(harness)
        with mock.patch.object(hosting, "print_status"):
            status, _, payload = harness.request("POST", "/v1/models/unload", {})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["model"], "test-model")
        self.assertIsNone(host.app)
        self.assertEqual(host.state, "unloaded")
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload)["status"], "unloaded")
        status, _, payload = harness.request("GET", "/v1/models")
        self.assertEqual(json.loads(payload)["data"], [])
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(payload)["error"]["code"], "model_not_loaded")

    def test_tuning_requires_reload_flags_unapplied_winners(self):
        # The engine keeps the env it spawned with: a tune finishing while
        # the model stayed loaded changes tuning.json but not the running
        # process — the flag marks the gap until the next load.
        from install import autotune

        harness = self.harness(FakeRuntime())
        with tempfile.TemporaryDirectory() as td:
            binary = Path(td) / "richengine"
            binary.write_bytes(b"engine")
            with mock.patch.object(hosting, "load_thinking_key", return_value=None):
                host = hosting.ModelHost(main_args(binary=str(binary)))
            host.app = harness.app
            host.backend = harness.backend
            host.state = "loaded"
            host.tuned_env = {}
            directory = Path(td) / "model"
            directory.mkdir()
            host.assembly_dir = directory
            harness.server.host = host
            self.assertFalse(host.tuning_requires_reload())
            chip, _, _ = autotune.detect_chip()
            autotune.tuning_path(directory).write_text(
                json.dumps(
                    {
                        chip: {
                            "schema": autotune.TUNING_SCHEMA,
                            "engine": autotune.engine_fingerprint(binary),
                            "env": {"RICHENGINE_MTL4": "1"},
                        }
                    }
                )
            )
            self.assertTrue(host.tuning_requires_reload())
            status, _, payload = harness.request("GET", "/status")
            self.assertTrue(json.loads(payload)["model_requires_reload"])
            # The env the engine spawned with matching the record means
            # nothing is pending — and an unloaded host never flags.
            host.tuned_env = {"RICHENGINE_MTL4": "1"}
            self.assertFalse(host.tuning_requires_reload())
            host.tuned_env = {}
            host.state = "unloaded"
            self.assertFalse(host.tuning_requires_reload())

    def test_unload_refuses_while_requests_run_unless_forced(self):
        harness = self.harness(FakeRuntime())
        host = self.loaded_host(harness)
        busy = mock.MagicMock()
        busy.active = {"job": object()}
        host.backend = busy
        status, _, payload = harness.request("POST", "/v1/models/unload", {})
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(payload)["error"]["code"], "engine_busy")
        busy.close.assert_not_called()
        status, _, payload = harness.request(
            "POST", "/v1/models/unload", {"force": True}
        )
        self.assertEqual(status, 200)
        busy.close.assert_called_once_with()
        self.assertIsNone(host.app)

    def test_load_swaps_to_an_installed_model(self):
        harness = self.harness(FakeRuntime())
        host = self.loaded_host(harness)
        new_backend = mock.MagicMock()
        new_app = mock.Mock(
            model="owner/repo",
            max_context=131072,
            vision=True,
            input_modalities=["text", "image", "pdf"],
        )
        with (
            mock.patch.object(host, "_hold", return_value=(Path("/tmp/repo"), None)),
            mock.patch.object(
                host,
                "_build",
                return_value=(mock.Mock(), new_backend, new_app, 131072, True),
            ),
            mock.patch.object(hosting, "print_status"),
        ):
            status, _, payload = harness.request(
                "POST", "/v1/models/load", {"model": "owner/repo"}
            )
        self.assertEqual(status, 200)
        loaded = json.loads(payload)
        self.assertEqual(loaded["status"], "loaded")
        self.assertEqual(loaded["model"], "owner/repo")
        self.assertIs(host.app, new_app)
        self.assertEqual(host.state, "loaded")
        # The previous model's engine was freed before the new one started.
        self.assertIs(host.backend, new_backend)

    def test_available_passes_thin_status_through(self):
        harness = self.harness(FakeRuntime())
        self.loaded_host(harness)
        with (
            mock.patch.object(
                launcher,
                "_installed_details",
                return_value=[{"model": "owner/repo", "thin": True}],
            ),
            mock.patch.object(launcher, "_suggested_models", return_value=[]),
        ):
            status, _, payload = harness.request("GET", "/v1/models/available")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(payload)["data"][0]["thin"])

    def test_load_threads_thin_and_exact_selection_to_the_host(self):
        harness = self.harness(FakeRuntime())
        host = self.loaded_host(harness)
        new_app = mock.Mock(
            model="owner/repo",
            max_context=131072,
            vision=False,
            input_modalities=["text"],
            latencies=harness.app.latencies,
            request_timeout=FOREVER,
        )
        with (
            mock.patch.object(host, "_hold", return_value=(Path("/tmp/repo"), None)) as hold,
            mock.patch.object(
                host,
                "_build",
                return_value=(mock.Mock(), mock.MagicMock(), new_app, 131072, False),
            ),
            mock.patch.object(hosting, "print_status"),
        ):
            status, _, payload = harness.request(
                "POST",
                "/v1/models/load",
                {
                    "model": "owner/repo",
                    "thin": True,
                    "selection": ".selections/" + "a" * 64,
                },
            )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["status"], "loaded")
        self.assertTrue(hold.call_args.kwargs["thin"])
        self.assertEqual(hold.call_args.kwargs["selection"], ".selections/" + "a" * 64)
        for field, value in (("thin", "yes"), ("selection", 1)):
            with self.subTest(field=field):
                status, _, _ = harness.request(
                    "POST", "/v1/models/load", {"model": "owner/repo", field: value}
                )
                self.assertEqual(status, 400)

    def test_hold_resolves_exact_selections_and_thin_option_links(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            assembly = root / ".resolved/assembly"
            assembly.mkdir(parents=True)
            (assembly / "model.json").write_text("{}")
            default_link = root / "owner/repo"
            default_link.parent.mkdir(parents=True)
            default_link.symlink_to(assembly, target_is_directory=True)
            thin_link = launcher.model_artifacts.Selection.of(
                root, "owner/repo", thin=True
            ).link
            thin_link.parent.mkdir(parents=True)
            thin_link.symlink_to(assembly, target_is_directory=True)
            with mock.patch.object(hosting, "load_thinking_key", return_value=None):
                host = hosting.ModelHost(main_args(models_dir=str(root)))
            selection_name = str(thin_link.relative_to(root))
            held, record = host._hold("owner/repo", selection=selection_name)
            if record is not None:
                record.close()
            self.assertEqual(held, assembly)
            held, record = host._hold("owner/repo", thin=True)
            if record is not None:
                record.close()
            self.assertEqual(held, assembly)
            for escape in ("../owner/repo", "/tmp/outside"):
                with self.subTest(escape=escape), self.assertRaises(api_errors.APIError) as error:
                    host._hold("owner/repo", selection=escape)
                self.assertEqual(error.exception.status, 400)

    def test_load_refuses_a_model_that_is_not_installed(self):
        harness = self.harness(FakeRuntime())
        with tempfile.TemporaryDirectory() as models:
            with mock.patch.object(hosting, "load_thinking_key", return_value=None):
                host = hosting.ModelHost(main_args(models_dir=models))
            host.app = harness.app
            host.backend = harness.backend
            host.state = "loaded"
            harness.server.host = host
            status, _, payload = harness.request(
                "POST", "/v1/models/load", {"model": "owner/repo"}
            )
        self.assertEqual(status, 404)
        self.assertIn("not installed", json.loads(payload)["error"]["message"])
        # The served model keeps serving; nothing was swapped.
        self.assertIs(host.app, harness.app)

    def test_load_rejects_a_malformed_model_id(self):
        harness = self.harness(FakeRuntime())
        self.loaded_host(harness)
        status, _, payload = harness.request(
            "POST", "/v1/models/load", {"model": "not-a-repo"}
        )
        self.assertEqual(status, 400)

    def test_tools_history_choice_and_output(self):
        runtime = FakeRuntime(Plan([[5]]))
        harness = self.harness(runtime)
        messages = [
            {"role": "developer", "content": "Be concise."},
            {"role": "user", "content": "weather"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":"Rome"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "old", "content": "sunny"},
            {"role": "user", "content": "again"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": {"type": "object"},
                },
            },
            {"type": "function", "function": {"name": "time", "parameters": {}}},
        ]
        choice = {"type": "function", "function": {"name": "weather"}}
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                messages=messages,
                tools=tools,
                tool_choice=choice,
                reasoning_effort="none",
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(response["choices"][0]["finish_reason"], "tool_calls")
        call = response["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(
            call["function"], {"name": "weather", "arguments": '{"city":"Paris"}'}
        )
        rendered_messages, kwargs = harness.tokenizer.templates[-1]
        self.assertEqual(
            rendered_messages[0], {"role": "system", "content": "Be concise."}
        )
        self.assertEqual(
            [tool["function"]["name"] for tool in kwargs["tools"]], ["weather", "time"]
        )
        self.assertEqual(
            rendered_messages[2]["tool_calls"][0]["function"]["arguments"],
            {"city": "Rome"},
        )
        self.assertFalse(kwargs["enable_thinking"])

    def test_streaming_tool_call_has_index(self):
        harness = self.harness(FakeRuntime(Plan([[5]])))
        tools = [{"type": "function", "function": {"name": "weather"}}]
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                stream=True,
                tools=tools,
                reasoning_effort="none",
            ),
        )
        self.assertEqual(status, 200)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        tool_deltas = [
            call
            for chunk in chunks
            for call in chunk["choices"][0]["delta"].get("tool_calls", [])
        ]
        header = tool_deltas[0]
        self.assertEqual(header["index"], 0)
        self.assertTrue(header["id"].startswith("call_"))
        self.assertEqual(header["type"], "function")
        self.assertEqual(header["function"], {"name": "weather"})
        self.assertEqual(
            "".join(
                delta["function"].get("arguments", "") for delta in tool_deltas[1:]
            ),
            '{"city":"Paris"}',
        )

    def test_unicode_output_stays_utf8_on_the_wire(self):
        tokenizer = FakeTokenizer()
        tokenizer.fragments[40] = (
            "Hello 你好世界 こんにちは世界 안녕하세요 세계 Café 🌍\n"
        )
        tokenizer.fragments[41] = (
            "<tool_call>\n<function=echo>\n<parameter=text>\n"
            "你好世界\n</parameter>\n</function>\n</tool_call>\n"
        )
        tokenizer.backend_tokenizer = _byte_backend(tokenizer.fragments)
        runtime = FakeRuntime(
            Plan([[40]]), Plan([[40]]), Plan([[40]]), Plan([[41]]), Plan([[41]])
        )
        harness = self.harness(runtime, tokenizer=tokenizer)
        text = tokenizer.fragments[40]
        wire_text = json.dumps(text, ensure_ascii=False)[1:-1].encode()
        tools = [{"type": "function", "function": {"name": "echo"}}]

        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertIn(wire_text, payload)
        self.assertNotIn(b"\\u4f60", payload)
        self.assertNotIn(b"\\ud83c", payload)
        self.assertEqual(json.loads(payload)["choices"][0]["message"]["content"], text)

        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(stream=True, reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        self.assertIn("🌍".encode(), payload)
        self.assertNotIn(b"\\ud83c", payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        streamed = "".join(
            chunk["choices"][0]["delta"].get("content", "") for chunk in chunks
        )
        self.assertEqual(streamed, text)

        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(stream=True, reasoning={"effort": "none"}),
        )
        self.assertEqual(status, 200)
        self.assertIn("🌍".encode(), payload)
        self.assertNotIn(b"\\ud83c", payload)
        events = self.response_events(payload)
        streamed = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        self.assertEqual(streamed, text)

        for stream in (False, True):
            with self.subTest(stream=stream):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    self.body(tools=tools, stream=stream, reasoning_effort="none"),
                )
                self.assertEqual(status, 200)
                self.assertIn("你好世界".encode(), payload)
                self.assertNotIn(b"\\u4f60", payload)
                if stream:
                    chunks = [
                        json.loads(line[6:])
                        for line in payload.decode().splitlines()
                        if line.startswith("data: {")
                    ]
                    arguments = "".join(
                        delta["function"].get("arguments", "")
                        for chunk in chunks
                        for delta in chunk["choices"][0]["delta"].get("tool_calls", [])
                    )
                else:
                    message = json.loads(payload)["choices"][0]["message"]
                    arguments = message["tool_calls"][0]["function"]["arguments"]
                self.assertEqual(arguments, '{"text":"你好世界"}')

    def test_streaming_tool_call_arrives_before_native_done(self):
        plan = Plan([[13]], reason="length", after_terminal=True)
        harness = self.harness(FakeRuntime(plan))
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            connection, response = harness.open_stream(
                "/v1/chat/completions",
                self.body(
                    stream=True,
                    tools=[
                        {
                            "type": "function",
                            "function": {
                                "name": "weather",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"city": {"type": "string"}},
                                    "required": ["city"],
                                    "additionalProperties": False,
                                },
                            },
                        }
                    ],
                    reasoning_effort="none",
                ),
            )
            try:
                role = json.loads(self.next_sse_data(response))
                self.assertEqual(role["choices"][0]["delta"]["role"], "assistant")
                header = json.loads(self.next_sse_data(response))
                call = header["choices"][0]["delta"]["tool_calls"][0]
                self.assertEqual(call["function"]["name"], "weather")
                arguments = ""
                while "Par" not in arguments:
                    chunk = json.loads(self.next_sse_data(response))
                    delta = chunk["choices"][0]["delta"]["tool_calls"][0]
                    arguments += delta["function"].get("arguments", "")
                self.assertEqual(arguments, '{"city":"Par')
                self.assertTrue(plan.terminal.wait(1))
                self.assertFalse(plan.terminal_release.is_set())
            finally:
                plan.terminal_release.set()
                response.read()
                connection.close()

    def test_stream_sends_keepalive_while_native_is_idle(self):
        plan = Plan([[4]], block=True)
        harness = self.harness(FakeRuntime(plan))
        with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.02):
            connection, response = harness.open_stream(
                "/v1/chat/completions",
                self.body(stream=True, reasoning_effort="none"),
            )
            try:
                role = json.loads(self.next_sse_data(response))
                self.assertEqual(role["choices"][0]["delta"]["role"], "assistant")
                heartbeat = json.loads(self.next_sse_data(response))
                self.assertEqual(heartbeat["choices"][0]["delta"], {})
                self.assertIsNone(heartbeat["choices"][0]["finish_reason"])
            finally:
                plan.release.set()
                response.read()
                connection.close()

    def test_stream_keepalive_is_a_blank_line_until_the_role_chunk(self):
        plan = Plan([[4]], before_start=True)
        harness = self.harness(FakeRuntime(plan))
        with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.02):
            connection, response = harness.open_stream(
                "/v1/chat/completions",
                self.body(stream=True, reasoning_effort="none"),
            )
            try:
                self.assertEqual(response.readline(), b"\n")
                self.assertFalse(plan.started.is_set())
                plan.start_release.set()
                role = json.loads(self.next_sse_data(response))
                self.assertEqual(role["choices"][0]["delta"]["role"], "assistant")
            finally:
                plan.start_release.set()
                response.read()
                connection.close()

    def test_chat_and_text_streams_share_keepalive_and_usage_chunks(self):
        usage = {"stream": True, "stream_options": {"include_usage": True}}
        for path, body, field, empty in (
            (
                "/v1/chat/completions",
                self.body(reasoning_effort="none", **usage),
                "delta",
                {},
            ),
            (
                "/v1/completions",
                {"model": "test-model", "prompt": "hello", **usage},
                "text",
                "",
            ),
        ):
            with self.subTest(path=path):
                plan = Plan([[4]], before_start=True, block=True)
                harness = self.harness(FakeRuntime(plan))
                with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.02):
                    connection, response = harness.open_stream(path, body)
                    try:
                        # An empty line until the request starts, then a chunk
                        # that adds nothing.
                        self.assertEqual(response.readline(), b"\n")
                        plan.start_release.set()
                        chunk = json.loads(self.next_sse_data(response))
                        if path == "/v1/chat/completions":
                            self.assertEqual(
                                chunk["choices"][0]["delta"],
                                {"role": "assistant", "content": ""},
                            )
                            chunk = json.loads(self.next_sse_data(response))
                        self.assertEqual(chunk["choices"][0][field], empty)
                        self.assertIsNone(chunk["choices"][0]["finish_reason"])
                    finally:
                        plan.release.set()
                        payload = response.read()
                        connection.close()
                chunks = [
                    json.loads(line[6:])
                    for line in payload.decode().splitlines()
                    if line.startswith("data: {")
                ]
                finish, final = chunks[-2:]
                self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
                self.assertIn("timings", finish)
                self.assertEqual(final["choices"], [])
                self.assertEqual(final["usage"]["completion_tokens"], 1)
                self.assertIn("metrics", final)
                self.assertTrue(payload.endswith(b"data: [DONE]\n\n"))

    def test_responses_stream_heartbeats_before_native_start(self):
        plan = Plan([[4]], before_start=True)
        harness = self.harness(FakeRuntime(plan))

        def next_event(response):
            payload = json.loads(self.next_sse_data(response))
            return payload["type"], payload

        with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.02):
            connection, response = harness.open_stream(
                "/v1/responses",
                self.responses_body(stream=True, reasoning={"effort": "none"}),
            )
            try:
                created, _ = next_event(response)
                initial, _ = next_event(response)
                heartbeat, payload = next_event(response)
                self.assertEqual(created, "response.created")
                self.assertEqual(initial, "response.in_progress")
                self.assertEqual(heartbeat, "response.in_progress")
                self.assertEqual(payload["response"]["status"], "in_progress")
                self.assertFalse(plan.started.is_set())
            finally:
                plan.start_release.set()
                response.read()
                connection.close()

    def test_responses_stream_heartbeats_after_start_until_first_output(self):
        handler = object.__new__(api.FrontendHandler)
        handler.wfile = io.BytesIO()
        handler._last_sse_write = 0.0
        handler._response_started = False
        handler._client_disconnected = lambda: False
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()
        app = SimpleNamespace(
            response_model="test-model",
            backend=SimpleNamespace(cancel=mock.Mock()),
            persist_response=mock.Mock(),
        )
        handler.server = SimpleNamespace(app=app)
        job = backend_api.Job(
            request_id=1,
            prompt_tokens=[101, 102],
            max_new_tokens=16,
            seed=0,
            sampling=native_wire.SamplingParameters(),
            deadline=100,
            public_id="prefill-heartbeat",
        )
        clock = [0.0]
        events = iter(
            [
                ("start", None),
                None,
                None,
                ("text", "answer"),
                None,
                None,
                ("done", backend_api.NativeResult("stop", 2, 1, 1, 1, 1)),
            ]
        )

        def next_event(**_kwargs):
            event = next(events)
            if event is None:
                clock[0] += api.SSE_KEEPALIVE_SECONDS + 0.1
                raise api.queue.Empty
            return event

        job.events = SimpleNamespace(get=next_event)
        heartbeat = mock.Mock(wraps=handler._sse_keepalive)
        handler._sse_keepalive = heartbeat
        with mock.patch.object(api.time, "monotonic", side_effect=lambda: clock[0]):
            handler._responses_stream(job)

        raw = handler.wfile.getvalue()
        stream = io.BytesIO(raw)
        parsed = []
        while data := self.next_sse_data(stream):
            parsed.append(json.loads(data))
        kinds = [event["type"] for event in parsed]
        first_output = kinds.index("response.output_item.added")
        self.assertEqual(
            kinds[:first_output],
            ["response.created", *(["response.in_progress"] * 3)],
        )
        for event in parsed[:first_output]:
            self.assertEqual(event["response"]["id"], "resp_prefill-heartbeat")
            self.assertEqual(event["response"]["status"], "in_progress")
            self.assertEqual(event["response"]["output"], [])
        self.assertNotIn("response.in_progress", kinds[first_output:])
        self.assertEqual(
            [event["sequence_number"] for event in parsed], list(range(len(parsed)))
        )
        before_output, _, after_output = raw.partition(
            b"event: response.output_item.added\n"
        )
        self.assertNotIn(b"\n\n\n", before_output)
        self.assertEqual(heartbeat.call_count, 2)
        self.assertEqual(kinds[-1], "response.completed")
        response = parsed[-1]["response"]
        self.assertEqual(response["id"], "resp_prefill-heartbeat")
        self.assertEqual(response["output"][0]["content"][0]["text"], "answer")
        app.backend.cancel.assert_not_called()
        app.persist_response.assert_called_once()

    def test_buffered_tool_generation_keeps_stream_alive(self):
        schema = {
            "type": "object",
            "properties": {"questions": {"type": "array", "items": {"type": "string"}}},
            "required": ["questions"],
        }
        _, policy = tool_schema.normalize_tools(
            [{"type": "function", "function": {"name": "ask", "parameters": schema}}],
            "required",
            False,
        )
        handler = object.__new__(api.FrontendHandler)
        handler.wfile = io.BytesIO()
        handler._last_sse_write = 0.0
        handler._response_started = True
        handler._client_disconnected = lambda: False
        clock = [0.0]
        snapshots = []
        fragments = [
            '<tool_call>\n<function=ask>\n<parameter=questions>\n["',
            *("a" for _ in range(24)),
            '"]\n</parameter>\n</function>\n</tool_call>',
        ]
        events = iter(
            [
                *(("text", fragment) for fragment in fragments),
                ("done", backend_api.NativeResult("stop", 1, 26, 1, 1, 1)),
            ]
        )

        def next_event(**_kwargs):
            snapshots.append(handler.wfile.getvalue())
            clock[0] += 0.5
            return next(events)

        job = SimpleNamespace(
            public_id="request",
            thinking=False,
            tool_policy=policy,
            may_call_tools=True,
            response_validator=None,
            deadline=100,
            events=SimpleNamespace(get=next_event),
        )
        heartbeat = mock.Mock(wraps=handler._sse_keepalive)
        with mock.patch.object(api.time, "monotonic", side_effect=lambda: clock[0]):
            calls = handler._collect(
                job,
                on_text=lambda field, text: handler._sse({field: text}),
                on_tool_delta=handler._sse,
                on_idle=heartbeat,
            ).tool_calls
        # All native events were immediately available, but the JSON array
        # remained buffered across several heartbeat periods.
        self.assertGreaterEqual(heartbeat.call_count, 3)
        self.assertNotIn(b"questions", snapshots[-3])
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"questions": ["a" * 24]}
        )

    def test_visible_stream_output_resets_keepalive_clock(self):
        handler = object.__new__(api.FrontendHandler)
        handler.wfile = io.BytesIO()
        handler._last_sse_write = 0.0
        handler._client_disconnected = lambda: False
        clock = [0.0]
        job = SimpleNamespace(
            deadline=100, events=SimpleNamespace(get=lambda **_: ("text", "x"))
        )
        heartbeat = mock.Mock(wraps=handler._sse_keepalive)
        with mock.patch.object(api.time, "monotonic", side_effect=lambda: clock[0]):
            for index in range(12):
                clock[0] += 0.5
                handler._next_event(job, heartbeat)
                if index % 2:
                    handler._event_sse("event", {"text": "x"})
                else:
                    handler._sse({"text": "x"})
        heartbeat.assert_not_called()

    def test_anthropic_stream_pings_during_prefill_and_decode_waits(self):
        plan = Plan([[4]], before_start=True, block=True)
        harness = self.harness(FakeRuntime(plan))
        with mock.patch.object(api, "SSE_KEEPALIVE_SECONDS", 0.02):
            connection, response = harness.open_stream(
                "/v1/messages",
                self.anthropic_body(stream=True),
            )
            try:
                self.assertEqual(
                    json.loads(self.next_sse_data(response)), {"type": "ping"}
                )
                self.assertFalse(plan.started.is_set())
                plan.start_release.set()
                self.assertTrue(plan.started.wait(1))
                start = json.loads(self.next_sse_data(response))
                while start["type"] == "ping":
                    start = json.loads(self.next_sse_data(response))
                self.assertEqual(start["type"], "message_start")
                self.assertEqual(
                    start["message"]["usage"],
                    {
                        "input_tokens": 1,
                        "cache_read_input_tokens": 1,
                        "output_tokens": 0,
                    },
                )
                for _ in range(2):
                    self.assertEqual(
                        json.loads(self.next_sse_data(response)), {"type": "ping"}
                    )
                self.assertFalse(plan.release.is_set())
            finally:
                plan.start_release.set()
                plan.release.set()
                response.read()
                connection.close()

    def test_responses_tool_arguments_arrive_before_native_done(self):
        plan = Plan([[13]], reason="length", after_terminal=True)
        harness = self.harness(FakeRuntime(plan))
        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        }
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            connection, response = harness.open_stream(
                "/v1/responses",
                self.responses_body(
                    stream=True,
                    tools=[tool],
                    reasoning={"effort": "none"},
                ),
            )
            arguments = ""
            try:
                while "Par" not in arguments:
                    event = json.loads(self.next_sse_data(response))
                    if event["type"] == "response.function_call_arguments.delta":
                        arguments += event["delta"]
                self.assertEqual(arguments, '{"city":"Par')
                self.assertTrue(plan.terminal.wait(1))
                self.assertFalse(plan.terminal_release.is_set())
            finally:
                plan.terminal_release.set()
                response.read()
                connection.close()

    def test_anthropic_tool_arguments_arrive_before_native_done(self):
        plan = Plan([[13]], reason="length", after_terminal=True)
        harness = self.harness(FakeRuntime(plan))
        tool = {
            "name": "weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
                "additionalProperties": False,
            },
        }
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            connection, response = harness.open_stream(
                "/v1/messages",
                self.anthropic_body(stream=True, tools=[tool]),
            )
            arguments = ""
            try:
                while "Par" not in arguments:
                    event = json.loads(self.next_sse_data(response))
                    if (
                        event["type"] == "content_block_delta"
                        and event["delta"]["type"] == "input_json_delta"
                    ):
                        arguments += event["delta"]["partial_json"]
                self.assertEqual(arguments, '{"city":"Par')
                self.assertTrue(plan.terminal.wait(1))
                self.assertFalse(plan.terminal_release.is_set())
            finally:
                plan.terminal_release.set()
                response.read()
                connection.close()

    def test_openai_sdk_tool_streams_match_nonstream_canonical_arguments(self):
        value = "x" * (model_output.TOOL_ARGUMENT_DELTA_CHARS * 2 + 137)
        tokenizer = FakeTokenizer()
        tokenizer.fragments[25] = (
            "<tool_call>\n<function=echo>\n"
            f"<parameter=text>\n{value}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        tokenizer.backend_tokenizer = _byte_backend(tokenizer.fragments)
        harness = self.harness(
            FakeRuntime(*(Plan([[25]]) for _ in range(4))), tokenizer=tokenizer
        )
        schema = {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        }
        chat_tools = [
            {
                "type": "function",
                "function": {"name": "echo", "parameters": schema},
            }
        ]
        responses_tools = [{"type": "function", "name": "echo", "parameters": schema}]
        host, port = harness.server.server_address
        with OpenAI(
            base_url=f"http://{host}:{port}/v1",
            api_key="test",
            timeout=5,
            max_retries=0,
        ) as client:
            chat = client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                tools=chat_tools,
                extra_body={"reasoning_effort": "none"},
            )
            canonical_chat = chat.choices[0].message.tool_calls[0]
            chat_deltas = []
            finish_reasons = []
            for chunk in client.chat.completions.create(
                model="test-model",
                messages=[{"role": "user", "content": "hello"}],
                tools=chat_tools,
                stream=True,
                extra_body={"reasoning_effort": "none"},
            ):
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish_reasons.append(choice.finish_reason)
                chat_deltas.extend(choice.delta.tool_calls or [])

            header = chat_deltas[0]
            argument_deltas = [
                delta.function.arguments
                for delta in chat_deltas[1:]
                if delta.function and delta.function.arguments is not None
            ]
            self.assertEqual((header.index, header.type), (0, "function"))
            self.assertTrue(header.id.startswith("call_"))
            self.assertEqual(header.function.name, "echo")
            self.assertIsNone(header.function.arguments)
            self.assertGreater(len(argument_deltas), 1)
            self.assertLessEqual(
                max(map(len, argument_deltas)), model_output.TOOL_ARGUMENT_DELTA_CHARS
            )
            self.assertEqual(
                "".join(argument_deltas), canonical_chat.function.arguments
            )
            self.assertEqual(finish_reasons[-1], "tool_calls")

            response = client.responses.create(
                model="test-model",
                input="hello",
                tools=responses_tools,
                reasoning={"effort": "none"},
            )
            canonical_response = next(
                item for item in response.output if item.type == "function_call"
            )
            response_events = list(
                client.responses.create(
                    model="test-model",
                    input="hello",
                    tools=responses_tools,
                    reasoning={"effort": "none"},
                    stream=True,
                )
            )

        added = next(
            event.item
            for event in response_events
            if event.type == "response.output_item.added"
            and event.item.type == "function_call"
        )
        response_deltas = [
            event.delta
            for event in response_events
            if event.type == "response.function_call_arguments.delta"
        ]
        arguments_done = next(
            event
            for event in response_events
            if event.type == "response.function_call_arguments.done"
        )
        item_done = next(
            event.item
            for event in response_events
            if event.type == "response.output_item.done"
            and event.item.type == "function_call"
        )
        self.assertEqual((added.name, added.arguments), ("echo", ""))
        self.assertEqual(added.id, item_done.id)
        self.assertGreater(len(response_deltas), 1)
        self.assertLessEqual(
            max(map(len, response_deltas)), model_output.TOOL_ARGUMENT_DELTA_CHARS
        )
        self.assertEqual("".join(response_deltas), canonical_response.arguments)
        self.assertEqual(arguments_done.item_id, item_done.id)
        self.assertEqual(arguments_done.name, item_done.name)
        self.assertEqual(arguments_done.arguments, canonical_response.arguments)
        self.assertEqual(item_done.arguments, canonical_response.arguments)
        self.assertEqual(response_events[-1].type, "response.completed")

    def test_split_tool_marker_omits_template_whitespace_and_parses_call(self):
        batches = [[17], [18]]
        harness = self.harness(FakeRuntime(Plan(batches), Plan(batches)))
        tools = [{"type": "function", "function": {"name": "weather"}}]
        body = self.body(tools=tools, reasoning_effort="none")
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/chat/completions", dict(body, stream=True)
            )
        self.assertEqual((status, stream_status), (200, 200))
        content = json.loads(payload)["choices"][0]["message"]["content"]
        chunks = [
            json.loads(line[6:])
            for line in stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        streamed = "".join(delta.get("content", "") for delta in deltas)
        self.assertIsNone(content)
        self.assertEqual(streamed, "")
        calls = next(delta["tool_calls"] for delta in deltas if "tool_calls" in delta)
        self.assertEqual(calls[0]["function"]["name"], "weather")
        self.assertNotIn("<tool_call>", stream_payload.decode())

    def test_chat_tool_stream_preserves_mixed_whitespace_exactly(self):
        batches = [[20], [21], [22], [23]]
        harness = self.harness(FakeRuntime(Plan(batches), Plan(batches)))
        tools = [{"type": "function", "function": {"name": "weather"}}]
        body = self.body(tools=tools, reasoning_effort="none")
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            stream_body = dict(body, stream=True)
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/chat/completions", stream_body
            )
        self.assertEqual((status, stream_status), (200, 200))
        message = json.loads(payload)["choices"][0]["message"]
        chunks = [
            json.loads(line[6:])
            for line in stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        streamed = "".join(delta.get("content", "") for delta in deltas)
        expected = " \nalpha \t\n beta \t\n"
        self.assertEqual(message["content"], expected)
        self.assertEqual(streamed, message["content"])
        self.assertEqual(
            [
                call["function"]["name"]
                for delta in deltas
                for call in delta.get("tool_calls", [])
                if "name" in call["function"]
            ],
            ["weather"],
        )
        self.assertNotIn("<tool_call>", stream_payload.decode())

    def test_responses_tool_stream_preserves_mixed_whitespace_exactly(self):
        batches = [[20], [21], [22], [23]]
        harness = self.harness(FakeRuntime(Plan(batches), Plan(batches)))
        tools = [{"type": "function", "name": "weather"}]
        body = self.responses_body(
            tools=tools,
            reasoning={"effort": "none"},
        )
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request("POST", "/v1/responses", body)
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/responses", dict(body, stream=True)
            )
        self.assertEqual((status, stream_status), (200, 200))
        events = self.response_events(stream_payload)
        streamed = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        expected = " \nalpha \t\n beta \t\n"
        self.assertEqual(streamed, expected)
        for output in (json.loads(payload)["output"], events[-1]["response"]["output"]):
            self.assertEqual(
                [item["type"] for item in output],
                ["message", "function_call", "message"],
            )
            self.assertEqual(
                "".join(
                    item["content"][0]["text"]
                    for item in output
                    if item["type"] == "message"
                ),
                expected,
            )
        self.assertNotIn("<tool_call>", stream_payload.decode())

    def test_streaming_multiple_tools_never_exposes_xml(self):
        harness = self.harness(FakeRuntime(Plan([[5], [16]])))
        tools = [
            {"type": "function", "function": {"name": "weather"}},
            {"type": "function", "function": {"name": "time"}},
        ]
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                stream=True,
                tools=tools,
                reasoning_effort="none",
            ),
        )
        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        deltas = [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]
        self.assertEqual("".join(delta.get("content", "") for delta in deltas), "")
        calls = [
            call
            for delta in deltas
            for call in delta.get("tool_calls", [])
            if "name" in call["function"]
        ]
        self.assertEqual(
            [call["function"]["name"] for call in calls], ["weather", "time"]
        )
        self.assertNotIn("<tool_call>", payload.decode())

    def test_streaming_tool_tags_out_of_the_template_layout_stay_text(self):
        # Calls read as the chat template lays them out; tags written without
        # its newlines are text, which streams as written.
        harness = self.harness(FakeRuntime(Plan([[14], [8]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                stream=True,
                tools=[self.rich_weather_tool()],
                reasoning_effort="none",
            ),
        )
        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        deltas = [
            chunk["choices"][0]["delta"] for chunk in chunks if chunk.get("choices")
        ]
        self.assertEqual(
            "".join(delta.get("content") or "" for delta in deltas),
            "first " + FakeTokenizer().fragments[8],
        )
        self.assertFalse(any(delta.get("tool_calls") for delta in deltas))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "stop")

    def test_prose_beside_a_call_can_name_tool_tags(self):
        # Only <tool_call> opens a call, as in the grammars' text: other tags in
        # prose, <function= among them, stay text.
        tokenizer = FakeTokenizer()
        tokenizer.fragments[40] = "Fix the </parameter> and <function= handling.\n"
        tokenizer.backend_tokenizer = _byte_backend(tokenizer.fragments)
        tools = [{"type": "function", "function": {"name": "weather"}}]
        prose = tokenizer.fragments[40]
        for stream in (False, True):
            with self.subTest(stream=stream):
                harness = self.harness(
                    FakeRuntime(Plan([[40], [5]])), tokenizer=tokenizer
                )
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    self.body(tools=tools, stream=stream, reasoning_effort="none"),
                )
                self.assertEqual(status, 200, payload)
                if stream:
                    chunks = [
                        json.loads(line[6:])
                        for line in payload.decode().splitlines()
                        if line.startswith("data: {")
                    ]
                    self.assertFalse(any("error" in chunk for chunk in chunks))
                    deltas = [chunk["choices"][0]["delta"] for chunk in chunks]
                    content = "".join(delta.get("content") or "" for delta in deltas)
                    names = [
                        call["function"]["name"]
                        for delta in deltas
                        for call in delta.get("tool_calls", [])
                        if "name" in call["function"]
                    ]
                    reason = chunks[-1]["choices"][0]["finish_reason"]
                else:
                    choice = json.loads(payload)["choices"][0]
                    content = choice["message"]["content"]
                    names = [
                        call["function"]["name"]
                        for call in choice["message"]["tool_calls"]
                    ]
                    reason = choice["finish_reason"]
                self.assertEqual(
                    (content, names, reason), (prose, ["weather"], "tool_calls")
                )

    def test_incomplete_tool_prefix_preserves_whitespace_without_xml(self):
        plans = [Plan([[20], [19]], reason="length") for _ in range(4)]
        harness = self.harness(FakeRuntime(*plans))
        chat_tools = [{"type": "function", "function": {"name": "weather"}}]
        responses_tools = [{"type": "function", "name": "weather"}]
        chat_body = self.body(tools=chat_tools, reasoning_effort="none")
        responses_body = self.responses_body(
            tools=responses_tools, reasoning={"effort": "none"}
        )
        with mock.patch.object(backend_api, "CallbackStreamer", PassthroughStreamer):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", chat_body
            )
            stream_status, _, stream_payload = harness.request(
                "POST", "/v1/chat/completions", dict(chat_body, stream=True)
            )
            responses_status, _, responses_payload = harness.request(
                "POST", "/v1/responses", responses_body
            )
            responses_stream_status, _, responses_stream_payload = harness.request(
                "POST", "/v1/responses", dict(responses_body, stream=True)
            )
        self.assertEqual(
            (status, stream_status, responses_status, responses_stream_status),
            (200, 200, 200, 200),
        )
        expected = " \nalpha \t"
        chat_message = json.loads(payload)["choices"][0]["message"]
        chunks = [
            json.loads(line[6:])
            for line in stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        chat_streamed = "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in chunks
            if chunk["choices"]
        )
        self.assertEqual(chat_message["content"], expected)
        self.assertEqual(chat_streamed, expected)
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")

        response = json.loads(responses_payload)
        response_message = next(
            item for item in response["output"] if item["type"] == "message"
        )
        events = self.response_events(responses_stream_payload)
        responses_streamed = "".join(
            event["delta"]
            for event in events
            if event["type"] == "response.output_text.delta"
        )
        completed_message = next(
            item
            for item in events[-1]["response"]["output"]
            if item["type"] == "message"
        )
        self.assertEqual(response_message["content"][0]["text"], expected)
        self.assertEqual(completed_message["content"][0]["text"], expected)
        self.assertEqual(responses_streamed, expected)
        for wire in (stream_payload, responses_stream_payload):
            self.assertNotIn(b"<tool_ca", wire)

    def test_incomplete_full_tool_marker_preserves_literal_prefix_exactly(self):
        plans = [Plan([[24]], reason="length") for _ in range(4)]
        harness = self.harness(FakeRuntime(*plans))
        chat_body = self.body(
            tools=[{"type": "function", "function": {"name": "weather"}}],
            reasoning_effort="none",
        )
        responses_body = self.responses_body(
            tools=[{"type": "function", "name": "weather"}],
            reasoning={"effort": "none"},
        )
        with mock.patch.object(
            backend_api, "CallbackStreamer", SeededRandomChunkStreamer
        ):
            chat_status, _, chat_payload = harness.request(
                "POST", "/v1/chat/completions", chat_body
            )
            chat_stream_status, _, chat_stream_payload = harness.request(
                "POST", "/v1/chat/completions", dict(chat_body, stream=True)
            )
            responses_status, _, responses_payload = harness.request(
                "POST", "/v1/responses", responses_body
            )
            responses_stream_status, _, responses_stream_payload = harness.request(
                "POST", "/v1/responses", dict(responses_body, stream=True)
            )
        self.assertEqual(
            (
                chat_status,
                chat_stream_status,
                responses_status,
                responses_stream_status,
            ),
            (200, 200, 200, 200),
        )

        expected = "answer <"
        chat_message = json.loads(chat_payload)["choices"][0]["message"]
        chat_chunks = [
            json.loads(line[6:])
            for line in chat_stream_payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        chat_streamed = "".join(
            chunk["choices"][0]["delta"].get("content", "")
            for chunk in chat_chunks
            if chunk["choices"]
        )
        self.assertEqual(chat_message["content"], expected)
        self.assertEqual(chat_message["tool_calls"][0]["function"]["arguments"], "{")
        self.assertEqual(chat_streamed, expected)
        self.assertEqual(chat_chunks[-1]["choices"][0]["finish_reason"], "length")

        response = json.loads(responses_payload)
        self.assertEqual(response["status"], "incomplete")
        self.assertEqual(
            [item["type"] for item in response["output"]],
            ["message", "function_call"],
        )
        nonstream_text = response["output"][0]["content"][0]["text"]
        response_events = self.response_events(responses_stream_payload)
        streamed_text = "".join(
            event["delta"]
            for event in response_events
            if event["type"] == "response.output_text.delta"
        )
        completed = response_events[-1]["response"]
        self.assertEqual(completed["status"], "incomplete")
        self.assertEqual(
            [item["type"] for item in completed["output"]],
            ["message", "function_call"],
        )
        self.assertEqual(completed["output"][1]["status"], "incomplete")
        completed_text = completed["output"][0]["content"][0]["text"]
        self.assertEqual(nonstream_text, expected)
        self.assertEqual(streamed_text, expected)
        self.assertEqual(completed_text, expected)
        for wire in (chat_stream_payload, responses_stream_payload):
            self.assertNotIn(b"<tool_call>", wire)

    def test_tool_arguments_always_serialize_as_strict_json(self):
        nested = "[" * 10000 + "0" + "]" * 10000
        huge_integer = "9" * 5000
        text = (
            "<tool_call>\n<function=f>\n"
            "<parameter=constant>\nNaN\n</parameter>\n"
            "<parameter=overflow>\n1e10000\n</parameter>\n"
            f"<parameter=integer>\n{huge_integer}\n</parameter>\n"
            f"<parameter=nested>\n{nested}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls, _ = project(text, tool_policy({"f": {}}))
        arguments = json.loads(calls[0]["function"]["arguments"])
        self.assertEqual(
            arguments,
            {
                "constant": "NaN",
                "overflow": "1e10000",
                "integer": huge_integer,
                "nested": nested,
            },
        )

    def test_json_values_have_an_explicit_nesting_limit(self):
        allowed = "[" * MAX_JSON_NESTING + "0" + "]" * MAX_JSON_NESTING
        deep_array = "[" * (MAX_JSON_NESTING + 1) + "0" + "]" * (MAX_JSON_NESTING + 1)
        deep_object = (
            '{"value":' * (MAX_JSON_NESTING + 1) + "0" + "}" * (MAX_JSON_NESTING + 1)
        )
        escaped = r"brackets in a string: \"[{]}\"" * (MAX_JSON_NESTING + 1)
        convert = model_output.convert_value
        self.assertIsInstance(convert(allowed, {"array"}), list)
        # Too deep to write back, the value keeps its text.
        self.assertEqual(convert(deep_array, {"array"}), deep_array)
        self.assertEqual(convert(deep_object, {"object"}), deep_object)
        # Text that reads as none of the types is the JSON value it spells.
        self.assertEqual(convert(json.dumps(escaped), {"integer"}), escaped)

    def test_tool_parser_preserves_schema_typed_strings(self):
        schema = {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "count": {"type": "integer"},
            },
            "required": ["text", "count"],
        }
        text = (
            "<tool_call>\n<function=echo>\n"
            "<parameter=text>\n123\n</parameter>\n"
            "<parameter=count>\n3\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls, _ = project(text, tool_policy({"echo": schema}))
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"text": "123", "count": 3},
        )

    def test_strict_string_constraints_leave_the_value_raw(self):
        # A strict tool writes a string as raw text, which its grammar does
        # not pattern or bound; nothing checks the call after.
        for value_schema in (
            {"type": "string", "minLength": 4, "maxLength": 16, "pattern": "^[A-Z]+$"},
            {
                "type": "string",
                "description": "Recipient",
                "allOf": [
                    {"pattern": r"^[^\n\r]*$"},
                    {"pattern": r"^[\s\S]{0,300}$"},
                ],
            },
        ):
            with self.subTest(schema=value_schema):
                schema = {
                    "type": "object",
                    "properties": {"text": value_schema},
                    "required": ["text"],
                }
                self.assertIn("/(?s:.*)/", argument_grammar(schema))
                text = (
                    "<tool_call>\n<function=echo>\n<parameter=text>\nx\ny\n"
                    "</parameter>\n</function>\n</tool_call>"
                )
                _, calls, _ = project(text, tool_policy({"echo": schema}))
                self.assertEqual(
                    json.loads(calls[0]["function"]["arguments"]), {"text": "x\ny"}
                )

    def test_tool_grammar_leaves_out_property_name_assertions(self):
        schema = {
            "type": "object",
            "properties": {
                "answers": {
                    "type": "object",
                    "propertyNames": {"pattern": "^[a-z]+$"},
                    "additionalProperties": {"type": "string"},
                }
            },
        }
        grammar = argument_grammar(schema)
        self.assertNotIn("propertyNames", grammar)
        self.assertFalse(generation_constraints.LLMatcher.validate_grammar(grammar))

    def test_tool_grammar_leaves_out_nested_lookaround_patterns(self):
        pattern = (
            r"^(?!\.\.?(?:/|$))[A-Za-z0-9_\-.~:@+]{1,200}"
            r"(?:/(?!\.\.?(?:/|$))[A-Za-z0-9_\-.~:@+]{1,200}){0,14}$"
        )
        schema = {
            "type": "object",
            "properties": {
                "writes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"path": {"$ref": "#/$defs/path"}},
                        "required": ["path"],
                    },
                }
            },
            "$defs": {"path": {"type": "string", "pattern": pattern}},
            "required": ["writes"],
        }
        original = json.dumps(schema)
        grammar = argument_grammar(schema)
        self.assertFalse(generation_constraints.LLMatcher.validate_grammar(grammar))
        self.assertNotIn("?!", grammar)
        self.assertEqual(json.dumps(schema), original)
        policy = tool_policy({"write": schema})
        for path in ("website/index.html", "../secret"):
            with self.subTest(path=path):
                _, calls, _ = project(
                    "<tool_call>\n<function=write>\n<parameter=writes>\n"
                    + json.dumps([{"path": path}])
                    + "\n</parameter>\n</function>\n</tool_call>",
                    policy,
                )
                self.assertEqual(
                    json.loads(calls[0]["function"]["arguments"]),
                    {"writes": [{"path": path}]},
                )

    def test_tool_grammar_preserves_keyword_named_properties_and_literals(self):
        literal = {"pattern": "(?=literal)", "propertyNames": "literal"}
        references = [{"$ref": "#/x"}, {"$ref": "https://example.com/x.json"}]
        schema = {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "propertyNames": {"const": literal},
                "nested": {"enum": [literal]},
                "constant": {"const": references[0]},
                "choice": {"enum": references},
                "defaulted": {"type": "object", "default": references[1]},
                "shown": {"type": "object", "examples": references},
                "linked": {"type": "array", "items": {"$ref": "#/$defs/x"}},
            },
            "$defs": {"x": {"type": "integer"}},
            "required": ["pattern", "propertyNames", "nested", "constant", "choice"],
        }
        projected = _grammar_compatible_schema(schema)
        self.assertEqual(
            projected.pop("x-guidance"),
            {"lenient": True, "whitespace_pattern": tool_schema.WHITESPACE},
        )
        self.assertEqual(projected, schema)
        grammar = argument_grammar(schema)
        self.assertFalse(generation_constraints.LLMatcher.validate_grammar(grammar))
        # Literal values are written as their JSON text, annotations kept as
        # data, and references rebased only where they are schemas.
        for value in (literal, *references):
            text = json.dumps(value, separators=(",", ":"))
            self.assertIn(json.dumps(text), grammar)
        self.assertIn('"default":{"$ref":"https://example.com/x.json"}', grammar)
        self.assertIn('"items":{"$ref":"#/$defs/__richengine_root/$defs/x"}', grammar)
        self.assertNotIn("__richengine_root/x", grammar)

    def test_tool_parser_resolves_root_and_chained_string_refs(self):
        schema = {
            "type": "object",
            "properties": {
                "base": {"type": "string"},
                "direct": {"$ref": "#/properties/base"},
                "chained": {"$ref": "#/$defs/alias"},
            },
            "$defs": {
                "alias": {"$ref": "#/$defs/text"},
                "text": {"type": "string"},
            },
        }
        text = (
            "<tool_call>\n<function=echo>\n"
            "<parameter=direct>\n123\n</parameter>\n"
            "<parameter=chained>\n456\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls, _ = project(text, tool_policy({"echo": schema}))
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"direct": "123", "chained": "456"},
        )
        grammar = argument_grammar(schema)
        self.assertIn('[suffix="\\n</parameter>\\n"]', grammar)
        self.assertEqual(grammar.count("/(?s:.*)/"), 3)
        self.assertNotIn(r'[^"\s]', grammar)
        self.assertNotIn("RAW_MIDDLE", grammar)

    def test_tool_parser_preserves_raw_string_edge_whitespace(self):
        schema = {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }
        text = (
            "<tool_call>\n<function=echo>\n"
            '<parameter=text>\n "line"\n\n</parameter>\n'
            "</function>\n</tool_call>"
        )
        _, calls, _ = project(text, tool_policy({"echo": schema}))
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"text": ' "line"\n'},
        )

    def test_tool_grammar_excludes_text_spellings_of_control_tokens(self):
        schema = {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        }
        policy = tool_schema.ToolPolicy(
            schemas={"bash": schema},
            required=False,
            parallel=False,
            strict=frozenset(),
            constrained=True,
        )
        grammar = json.loads(tool_schema.tool_grammar(policy, True))
        main = grammar["grammars"][0]["lark_grammar"]
        self.assertIn(
            r"TEXT: /(?s:.*)/ & ~/(?s:.*)(<tool_call>|<\/think>)(?s:.*)/",
            main,
        )

    def test_tool_parser_handles_mixed_parameter_types(self):
        schema = {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "count": {"type": "integer"},
                "flags": {"type": "array", "items": {"type": "boolean"}},
                "maybe": {"type": ["number", "null"]},
            },
            "required": ["text", "count", "flags", "maybe"],
            "additionalProperties": False,
        }
        raw = (
            "visible prefix "
            "<tool_call>\n<function=echo>\n"
            "<parameter=text>\n 3 \n</parameter>\n"
            "<parameter=count>\n3\n</parameter>\n"
            "<parameter=flags>\n[true,false]\n</parameter>\n"
            "<parameter=maybe>\nnull\n</parameter>\n"
            "</function>\n</tool_call> visible suffix"
        )
        content, calls, _ = project(raw, tool_policy({"echo": schema}), "fuzz")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"text": " 3 ", "count": 3, "flags": [True, False], "maybe": None},
        )
        self.assertEqual(content, "visible prefix  visible suffix")

    def test_tool_parser_preserves_enum_edge_whitespace(self):
        schema = {
            "type": "object",
            "properties": {"text": {"type": "string", "enum": [" edge "]}},
        }
        text = (
            "<tool_call>\n<function=echo>\n"
            "<parameter=text>\n edge \n</parameter>\n"
            "</function>\n</tool_call>"
        )
        _, calls, _ = project(text, tool_policy({"echo": schema}))
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]), {"text": " edge "}
        )
        # An enumerated value may hold the tags, but not the close the grammar
        # writes after a value.
        for value, framing in (
            ("a</parameter>b", False),
            ("x<parameter=y", False),
            ("f</function>g", False),
            ("bad\n</parameter>\nvalue", True),
        ):
            schema = {
                "type": "object",
                "properties": {"text": {"type": "string", "enum": [value]}},
            }
            with self.subTest(value=value):
                if not framing:
                    self.assertIn(json.dumps(value), argument_grammar(schema))
                    continue
                with self.assertRaisesRegex(api.APIError, "XML framing"):
                    argument_grammar(schema)

    def test_tool_parser_keeps_nested_closing_tags_inside_raw_value(self):
        text = (
            "<tool_call>\n<function=echo>\n<parameter=x>\nhello"
            "</function>\n</tool_call>world\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        content, calls, _ = project(text, tool_policy({"echo": {}}))
        self.assertEqual(content, "")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"x": "hello</function>\n</tool_call>world"},
        )

    def test_tool_choice_shapes_the_grammar_policy_not_the_prompt(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = make_frontend(tokenizer, backend, "test-model", 128, 1, 2, vision=True)
        tools = [
            {"type": "function", "function": {"name": "f"}},
            {"type": "function", "function": {"name": "g"}},
        ]
        named = {"type": "function", "function": {"name": "g"}}
        both = "(call_0 | call_1)"
        cases = (
            ({}, False, True, None),
            ({"tool_choice": "none"}, False, True, "TEXT"),
            ({"tool_choice": "required"}, True, True, f"{both} (TEXT {both})* TEXT"),
            ({"tool_choice": named}, True, False, "(call_0) WS"),
            ({"parallel_tool_calls": False}, False, False, f"TEXT ({both} WS)?"),
        )
        for extra, required, parallel, start in cases:
            with self.subTest(**extra):
                job = app.prepare(self.body(tools=tools, **extra), deadline=FOREVER)
                rendered, kwargs = tokenizer.templates[-1]
                self.assertEqual(rendered, [{"role": "user", "content": "hello"}])
                self.assertEqual(kwargs["tools"], tools)
                policy = job.tool_policy
                self.assertEqual(
                    (policy.required, policy.parallel), (required, parallel)
                )
                if start is None:
                    # An auto choice of tools none of which is strict leaves
                    # the output free.
                    self.assertFalse(policy.constrained)
                    continue
                main = json.loads(tool_schema.tool_grammar(policy, True))["grammars"][0]
                self.assertIn(f"start: think {start}\n", main["lark_grammar"])
                self.assertEqual(
                    [
                        name
                        for name in "fg"
                        if f"<function={name}>" in main["lark_grammar"]
                    ],
                    list(policy.schemas),
                )

    def test_stop_is_refused_only_while_a_tool_can_be_called(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = make_frontend(tokenizer, backend, "test-model", 128, 1, 2, vision=True)
        tools = [{"type": "function", "function": {"name": "f"}}]
        job = app.prepare(
            self.body(tools=tools, tool_choice="none", stop=["x"]), deadline=FOREVER
        )
        self.assertEqual(job.tool_policy.schemas, {})
        for choice in ("auto", "required"):
            with (
                self.subTest(tool_choice=choice),
                self.assertRaisesRegex(api.APIError, "stop cannot be combined"),
            ):
                app.prepare(
                    self.body(tools=tools, tool_choice=choice, stop=["x"]),
                    deadline=FOREVER,
                )

    def test_tool_names_accept_long_mcp_names_up_to_128_characters(self):
        runtime = FakeRuntime(Plan([[4]]))
        harness = self.harness(runtime)
        name = (
            "mcp__github_enterprise_server__list_pull_request_review_comments_for_repos"
        )
        self.assertEqual(len(name), 74)
        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                tools=[{"type": "function", "function": {"name": name}}],
                reasoning_effort="none",
            ),
        )
        self.assertEqual(status, 200)
        _, kwargs = harness.tokenizer.templates[-1]
        self.assertEqual(kwargs["tools"][0]["function"]["name"], name)
        cases = (
            (
                {"type": "function", "function": {"name": "mcp__" + "a" * 124}},
                "tool name must match [A-Za-z0-9_-]{1,128}",
            ),
            ({"type": "web_search"}, "only function tools are supported"),
        )
        for tool, message in cases:
            with self.subTest(message=message):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(tools=[tool])
                )
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(payload)["error"]["message"], message)
        self.assertEqual(len(runtime.requests), 1)

    @staticmethod
    def rich_weather_tool():
        return {
            "type": "function",
            "function": {
                "name": "weather",
                "parameters": {
                    "$defs": {
                        "city": {
                            "anyOf": [
                                {"type": "string", "enum": ["Paris", "Rome"]},
                                {"type": "null"},
                            ]
                        }
                    },
                    "type": "object",
                    "properties": {"city": {"$ref": "#/$defs/city"}},
                    "required": ["city"],
                    "additionalProperties": False,
                },
            },
        }

    def test_pydantic_style_schema_reads_values_through_references(self):
        # The parameter's types come through its local reference, and a value
        # outside its enum still comes back.
        tool = self.rich_weather_tool()
        harness = self.harness(FakeRuntime(Plan([[28]]), Plan([[5]])))
        for city in ("3", "Paris"):
            status, _, payload = harness.request(
                "POST",
                "/v1/chat/completions",
                self.body(tools=[tool], reasoning_effort="none"),
            )
            self.assertEqual(status, 200, payload)
            call = json.loads(payload)["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(json.loads(call["function"]["arguments"]), {"city": city})

    def test_required_named_and_parallel_tool_policies(self):
        # Generation enforces the choice; what the model wrote is read back as
        # it is.
        tools = [
            {"type": "function", "function": {"name": "weather"}},
            {"type": "function", "function": {"name": "time"}},
        ]
        named = {"type": "function", "function": {"name": "weather"}}
        cases = (
            ([4], {"tool_choice": "required"}, []),
            # A named choice declares only its tool: a call of any other is
            # not a call, whatever the model wrote, but its text.
            ([16], {"tool_choice": named}, []),
            ([5, 16], {"parallel_tool_calls": False}, ["weather", "time"]),
        )
        for batch, extra, names in cases:
            with self.subTest(**extra):
                factory = FakeConstraintFactory()
                harness = self.harness(
                    FakeRuntime(Plan([batch])), constraint_factory=factory
                )
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    self.body(tools=tools, reasoning_effort="none", **extra),
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(len(factory.grammars), 1)
                message = json.loads(payload)["choices"][0]["message"]
                self.assertEqual(
                    [
                        call["function"]["name"]
                        for call in message.get("tool_calls", [])
                    ],
                    names,
                )

    def test_cyclic_tool_alternatives_compile_without_recursing(self):
        runtime = FakeRuntime()
        factory = FakeConstraintFactory()
        harness = self.harness(runtime, constraint_factory=factory)
        for keyword in ("anyOf", "oneOf"):
            schema = {
                "$defs": {
                    "node": {keyword: [{"$ref": "#/$defs/node"}, {"type": "string"}]}
                },
                "properties": {"value": {"$ref": "#/$defs/node"}},
            }
            function = {"name": "test", "parameters": schema, "strict": True}
            with self.subTest(keyword=keyword):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/chat/completions",
                    self.body(
                        tools=[{"type": "function", "function": function}],
                        tool_choice="required",
                        reasoning_effort="none",
                    ),
                )
                self.assertEqual(status, 200, payload)
                # A value that may be a string is raw text.
                self.assertIn("/(?s:.*)/", factory.grammars[-1])
        self.assertEqual(len(runtime.requests), 2)

    def test_remote_tool_schema_ref_is_rejected_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        remote = {"$ref": "https://example.com/city.json"}
        tool = self.rich_weather_tool()
        tool["function"]["parameters"]["$defs"]["city"] = remote
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "city",
                "schema": {"type": "object", "properties": {"city": remote}},
            },
        }
        for parameter, value in (
            ("tools", [tool]),
            ("response_format", response_format),
        ):
            with self.subTest(parameter=parameter):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(**{parameter: value})
                )
                self.assertEqual(status, 400)
                self.assertIn(
                    "schema reference is not allowed: https://example.com/city.json",
                    json.loads(payload)["error"]["message"],
                )
        self.assertEqual(runtime.requests, [])

    def test_parallel_calls_stream_as_the_model_writes_them(self):
        # No call is checked against its tool's schema: a value its types
        # cannot read keeps its text.
        tokenizer = FakeTokenizer()
        tokenizer.fragments[25] = (
            "<tool_call>\n<function=weather>\n"
            "<parameter=city>\nParis\n</parameter>\n"
            "</function>\n</tool_call>"
            "<tool_call>\n<function=echo>\n"
            "<parameter=count>\ninvalid\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        tokenizer.backend_tokenizer = _byte_backend(tokenizer.fragments)
        schemas = {
            "weather": {
                "type": "object",
                "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                "required": ["city"],
            },
            "echo": {
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
        }
        expected = [("weather", {"city": "Paris"}), ("echo", {"count": "invalid"})]
        harness = self.harness(
            FakeRuntime(Plan([[25]]), Plan([[25]])), tokenizer=tokenizer
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(
                stream=True,
                tools=[
                    {"type": "function", "function": {"name": name, "parameters": s}}
                    for name, s in schemas.items()
                ],
                reasoning_effort="none",
            ),
        )
        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: {")
        ]
        calls = {}
        for chunk in chunks:
            for choice in chunk.get("choices", []):
                for call in choice["delta"].get("tool_calls", []):
                    entry = calls.setdefault(call["index"], ["", ""])
                    entry[0] += call["function"].get("name", "")
                    entry[1] += call["function"].get("arguments", "")
        self.assertEqual(
            [(name, json.loads(arguments)) for name, arguments in calls.values()],
            expected,
        )
        self.assertNotIn("<tool_call>", payload.decode())
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                tools=[
                    {"type": "function", "name": name, "parameters": s}
                    for name, s in schemas.items()
                ],
                reasoning={"effort": "none"},
            ),
        )
        self.assertEqual(status, 200, payload)
        events = self.response_events(payload)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(
            [
                (item["name"], json.loads(item["arguments"]))
                for item in events[-1]["response"]["output"]
            ],
            expected,
        )

    def test_qwen_reasoning_efforts(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = make_frontend(tokenizer, backend, "test-model", 128, 1, 2, vision=True)
        for effort in ("xhigh", "medium", "low"):
            app.prepare(self.body(reasoning_effort=effort), deadline=FOREVER)
            template = tokenizer.templates[-1][1]
            self.assertTrue(template["enable_thinking"])
            self.assertEqual(template["reasoning_effort"], effort)
        app.prepare(self.body(reasoning_effort="none"), deadline=FOREVER)
        template = tokenizer.templates[-1][1]
        self.assertFalse(template["enable_thinking"])
        self.assertEqual(template["reasoning_effort"], "none")

    @staticmethod
    def reasoning_template(*, default=True, efforts=None):
        validation = ""
        if efforts is not None:
            validation = (
                "{% if reasoning_effort is defined and reasoning_effort not in "
                + repr(efforts)
                + " %}{{ raise_exception('unsupported effort') }}{% endif %}"
            )
        return (
            validation + "{% for message in messages %}"
            "{{ '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
            "{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}"
            "{% if enable_thinking | default("
            + ("true" if default else "false")
            + ") %}{{ '<think>\\n' }}"
            "{% else %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif %}{% endif %}"
        )

    def test_native_thinking_default_controls_parser_and_grammar(self):
        schema = {"type": "object", "properties": {"x": {"const": 3}}}
        for default in (False, True):
            for tools in (False, True):
                with self.subTest(default=default, tools=tools):
                    tokenizer = TemplateTokenizer(
                        self.reasoning_template(default=default)
                    )
                    factory = FakeConstraintFactory()
                    batches = [[1], [26], [10]] if default else [[10]]
                    harness = self.harness(
                        FakeRuntime(Plan(batches), Plan(batches)),
                        tokenizer=tokenizer,
                        constraint_factory=factory,
                    )
                    body = self.body(
                        response_format={
                            "type": "json_schema",
                            "json_schema": {"schema": schema},
                        }
                    )
                    if tools:
                        body["tools"] = [self.rich_weather_tool()]
                    for stream in (False, True):
                        status, _, payload = harness.request(
                            "POST", "/v1/chat/completions", {**body, "stream": stream}
                        )
                        self.assertEqual(status, 200, payload)
                        self.assertEqual("think:" in factory.grammars[-1], default)
                        if stream:
                            self.assertEqual(b'"reasoning_content"' in payload, default)
                            self.assertIn(b"[DONE]", payload)
                        else:
                            message = json.loads(payload)["choices"][0]["message"]
                            self.assertEqual(message["content"], '{"x":3}')
                            self.assertEqual("reasoning_content" in message, default)
                    for _, kwargs in tokenizer.templates:
                        self.assertNotIn("enable_thinking", kwargs)
                        self.assertNotIn("reasoning_effort", kwargs)

    def test_dictionary_template_uses_the_selected_generation_prefix(self):
        tokenizer = TemplateTokenizer(
            {
                "default": self.reasoning_template(default=False),
                "tool_use": self.reasoning_template(default=True),
            }
        )
        factory = FakeConstraintFactory()
        app = make_frontend(
            tokenizer,
            None,
            "test-model",
            128,
            1,
            2,
            constraint_factory=factory,
            vision=True,
        )
        for tools, expected in (([], False), ([self.rich_weather_tool()], True)):
            body = self.body(tools=tools, tool_choice="required" if tools else "auto")
            body["messages"].insert(
                0,
                {
                    "role": "system",
                    "content": "A historical <think> must not open thinking.",
                },
            )
            job = app.prepare(body, deadline=FOREVER)
            self.assertEqual(job.thinking, expected)
            self.assertEqual(
                app.count_tokens(body, deadline=FOREVER), len(job.prompt_tokens)
            )
        self.assertIn("think:", factory.grammars[-1])

    def test_responses_omitted_or_null_effort_preserves_native_thinking_off(self):
        tokenizer = TemplateTokenizer(self.reasoning_template(default=False))
        harness = self.harness(
            FakeRuntime(Plan([[27]]), Plan([[27]]), Plan([[27]])), tokenizer=tokenizer
        )
        for extra in ({}, {"reasoning": None}, {"reasoning": {"effort": None}}):
            with self.subTest(extra=extra):
                status, _, payload = harness.request(
                    "POST", "/v1/responses", self.responses_body(**extra)
                )
                self.assertEqual(status, 200, payload)
                response = json.loads(payload)
                self.assertEqual(response["status"], "completed")
                self.assertEqual(
                    [item["type"] for item in response["output"]], ["message"]
                )
                self.assertEqual(
                    response["output"][0]["content"][0]["text"], "answer\n"
                )
                kwargs = tokenizer.templates[-1][1]
                self.assertNotIn("enable_thinking", kwargs)
                self.assertNotIn("reasoning_effort", kwargs)

    def test_reasoning_aliases_only_retry_when_the_template_rejects_native_values(self):
        for accepted, aliases in (
            (("minimal", "low", "medium", "high", "xhigh", "max"), {}),
            (
                ("low", "medium", "xhigh"),
                {"high": "xhigh", "max": "xhigh", "minimal": "low"},
            ),
        ):
            tokenizer = TemplateTokenizer(self.reasoning_template(efforts=accepted))
            app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
            for effort in ("minimal", "low", "medium", "high", "xhigh", "max"):
                with self.subTest(accepted=accepted, effort=effort):
                    tokenizer.templates.clear()
                    job = app.prepare(
                        self.body(reasoning_effort=effort), deadline=FOREVER
                    )
                    self.assertTrue(job.thinking)
                    self.assertEqual(
                        [
                            kwargs["reasoning_effort"]
                            for _, kwargs in tokenizer.templates
                        ],
                        [effort, aliases[effort]] if effort in aliases else [effort],
                    )

    def test_reasoning_template_errors_do_not_silently_drop_effort(self):
        tokenizer = TemplateTokenizer(self.reasoning_template(efforts=("medium",)))
        app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
        tokenizer.templates.clear()
        with self.assertRaises(api.APIError):
            app.prepare(self.body(reasoning_effort="high"), deadline=FOREVER)
        self.assertEqual(
            [kwargs["reasoning_effort"] for _, kwargs in tokenizer.templates],
            ["high", "xhigh"],
        )
        with mock.patch.object(
            tokenizer, "apply_chat_template", side_effect=ValueError("bad content")
        ) as render:
            with self.assertRaises(api.APIError) as caught:
                app.prepare(self.body(reasoning_effort="high"), deadline=FOREVER)
            render.assert_called_once()
            self.assertIsInstance(caught.exception.__cause__, ValueError)

    def test_reasoning_effort_accepts_only_standard_protocol_values(self):
        tokenizer = FakeTokenizer()
        app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
        tokenizer.templates.clear()
        for effort in ("", "on", "off", "ultra", True, 1, [], {}):
            with (
                self.subTest(effort=effort),
                self.assertRaisesRegex(api.APIError, "invalid reasoning_effort"),
            ):
                app.prepare(self.body(reasoning_effort=effort), deadline=FOREVER)
        self.assertEqual(tokenizer.templates, [])
        job = app.prepare(self.body(reasoning_effort=None), deadline=FOREVER)
        self.assertTrue(job.thinking)
        self.assertNotIn("enable_thinking", tokenizer.templates[-1][1])

    def test_explicit_thinking_mode_must_be_honored(self):
        for prefix, effort, honored in (
            ("<think>\\n", "none", False),
            ("<think>\\n\\n</think>\\n\\n", "low", True),
        ):
            tokenizer = TemplateTokenizer(
                "{% if add_generation_prompt %}"
                "{{ '<|im_start|>assistant\\n" + prefix + "' }}{% endif %}"
            )
            app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
            with self.subTest(effort=effort):
                if honored:
                    # A closed think block answers "low" already: the empty
                    # block is the minimal reasoning that effort asks for.
                    app.prepare(self.body(reasoning_effort=effort), deadline=FOREVER)
                else:
                    with self.assertRaisesRegex(
                        api.APIError, "requested thinking mode"
                    ):
                        app.prepare(
                            self.body(reasoning_effort=effort), deadline=FOREVER
                        )

    def test_generation_prompt_decides_thinking_and_its_token_count(self):
        history = "<|im_start|>assistant\n<think>old</think>answer<|im_end|>\n"
        for suffix, thinking in (
            ("", False),
            ("<think>\n", True),
            ("<think>\n\n</think>\n\n", False),
        ):
            text = "<|im_start|>assistant\n" + suffix
            # Tokens that end otherwise, or are the generation prompt alone,
            # are not counted.
            for tokens, count in (
                ([1, 2, 7, 8, 9], 3),
                ([1, 2, 7, 8, 8], 0),
                ([7, 8, 9], 0),
            ):
                with self.subTest(suffix=suffix, tokens=tokens):
                    self.assertEqual(
                        request_frontend._generation_prompt(
                            (text, (7, 8, 9)), history + text, tokens
                        ),
                        (thinking, count),
                    )
        # A prompt must end with the generation prompt the probe found.
        assistant = ("<|im_start|>assistant\n", (7, 8))
        for probed, rendered in (
            (assistant, ""),
            (assistant, "<|im_start|>assistant\n<think>old<|im_end|>\n"),
            (("", ()), history),
        ):
            with self.subTest(rendered=rendered), self.assertRaises(api.APIError):
                request_frontend._generation_prompt(probed, rendered, [1, 2, 7, 8])

    def test_anthropic_thinking_off_is_not_reenabled_by_effort(self):
        tokenizer = TemplateTokenizer(self.reasoning_template())
        app = make_frontend(tokenizer, None, "test-model", 128, 1, 2, vision=True)
        for thinking in (None, {"type": "disabled"}):
            body = self.anthropic_body(output_config={"effort": "high"})
            if thinking is not None:
                body["thinking"] = thinking
            chat, _ = api.anthropic_to_chat_body(
                body, thinking_resolver=no_signed_thinking
            )
            job = app.prepare(chat, deadline=FOREVER)
            self.assertFalse(job.thinking)
            self.assertEqual(
                app.count_tokens(
                    api.anthropic_to_chat_prompt(
                        body, thinking_resolver=no_signed_thinking
                    ),
                    deadline=FOREVER,
                ),
                len(job.prompt_tokens),
            )
            self.assertFalse(tokenizer.templates[-1][1]["enable_thinking"])

    def test_anthropic_effort_is_validated_even_when_thinking_is_off(self):
        for thinking in (
            None,
            {"type": "disabled"},
            {"type": "enabled"},
            {"type": "adaptive"},
        ):
            for effort in ("invalid", "none", "ultra", {}, None):
                body = self.anthropic_body(output_config={"effort": effort})
                if thinking is not None:
                    body["thinking"] = thinking
                with (
                    self.subTest(thinking=thinking, effort=effort),
                    self.assertRaisesRegex(api.APIError, "output_config.effort"),
                ):
                    api.anthropic_to_chat_prompt(
                        body, thinking_resolver=no_signed_thinking
                    )

    def test_structured_output_validation_and_constraint(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        }
        factory = FakeConstraintFactory()
        harness = self.harness(FakeRuntime(Plan([[10]])), constraint_factory=factory)
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(reasoning_effort="none", response_format=response_format),
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"], '{"x":3}'
        )
        self.assertIn("%json", factory.grammars[0])

        invalid = self.harness(FakeRuntime(Plan([[4]])))
        status, _, payload = invalid.request(
            "POST",
            "/v1/chat/completions",
            self.body(reasoning_effort="none", response_format=response_format),
        )
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(payload)["error"]["code"], "invalid_model_output")

    def test_tools_and_response_format_allow_calls_or_a_valid_final_answer(self):
        factory = FakeConstraintFactory()
        harness = self.harness(
            FakeRuntime(Plan([[10]]), Plan([[5]]), Plan([[4]])),
            constraint_factory=factory,
        )
        body = self.body(
            tools=[self.rich_weather_tool()],
            reasoning_effort="none",
            response_format={"type": "json_object"},
        )
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"], '{"x":3}'
        )
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        call = json.loads(payload)["choices"][0]["message"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris"})
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 500, payload)
        self.assertEqual(json.loads(payload)["error"]["code"], "invalid_model_output")
        grammar = json.loads(factory.grammars[0])["grammars"][0]["lark_grammar"]
        self.assertIn("| answer)", grammar)
        self.assertIn("%json", grammar)

    def test_structured_output_preserves_prompt_messages(self):
        harness = self.harness(FakeRuntime())
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "integer"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        for system in ([], [{"role": "system", "content": "Original instructions."}]):
            with self.subTest(system=system):
                body = self.body(
                    messages=[*system, {"role": "user", "content": "Calculate 6 * 7."}],
                    tools=[self.rich_weather_tool()],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {"schema": schema},
                    },
                )
                original = json.dumps(body, sort_keys=True)
                prompt = harness.app._prepare_prompt(body, None, deadline=FOREVER)
                self.assertEqual(json.dumps(body, sort_keys=True), original)
                self.assertEqual(prompt.messages, body["messages"])
                self.assertEqual(prompt.response_schema, schema)
                self.assertIsNotNone(prompt.response_validator)

    def test_structured_output_keeps_required_tool_choice(self):
        # A forced call leaves the response format out of the grammar.
        factory = FakeConstraintFactory()
        harness = self.harness(FakeRuntime(Plan([[5]])), constraint_factory=factory)
        body = self.body(
            tools=[self.rich_weather_tool()],
            tool_choice="required",
            reasoning_effort="none",
            response_format={"type": "json_object"},
        )
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        self.assertEqual(status, 200, payload)
        main = json.loads(factory.grammars[-1])["grammars"][0]["lark_grammar"]
        self.assertNotIn("answer", main)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["tool_calls"][0]["function"][
                "name"
            ],
            "weather",
        )

    def test_structured_stream_keeps_tool_markers_inside_json_strings(self):
        _, policy = tool_schema.normalize_tools(
            [self.rich_weather_tool()], "auto", True
        )
        payload = ' \n{"text":"<tool_call>\\n<function=weather> and </think>"}'
        for width in (1, 2, 7, len(payload)):
            with self.subTest(width=width):
                projector = model_output.StreamingToolCallProjector(
                    policy, "test", structured=True
                )
                events = []
                for start in range(0, len(payload), width):
                    events.extend(projector.put(payload[start : start + width]))
                content, _, owed = projector.finish(False)
                self.assertEqual(content, payload)
                self.assertTrue(all(kind == "content" for kind, _ in events + owed))
                self.assertEqual("".join(value for _, value in events + owed), payload)

    def test_structured_tool_response_streams_and_recovers_from_length(self):
        harness = self.harness(FakeRuntime(Plan([[5]]), Plan([[13]], reason="length")))
        body = self.body(
            tools=[self.rich_weather_tool()],
            reasoning_effort="none",
            response_format={"type": "json_object"},
            stream=True,
        )
        for incomplete in (False, True):
            status, _, payload = harness.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 200, payload)
            self.assertNotIn(b"invalid_model_output", payload)
            chunks = [
                json.loads(line[6:])
                for line in payload.decode().splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            self.assertEqual(
                chunks[-1]["choices"][0]["finish_reason"],
                "length" if incomplete else "tool_calls",
            )

    def test_responses_tools_and_schema_work_in_stream_and_nonstream(self):
        harness = self.harness(FakeRuntime(Plan([[10]]), Plan([[10]]), Plan([[5]])))
        tool = self.rich_weather_tool()["function"]
        body = self.responses_body(
            tools=[{"type": "function", **tool}],
            reasoning={"effort": "none"},
            text={
                "format": {
                    "type": "json_schema",
                    "name": "answer",
                    "schema": {
                        "type": "object",
                        "properties": {"x": {"const": 3}},
                        "required": ["x"],
                        "additionalProperties": False,
                    },
                }
            },
        )
        status, _, payload = harness.request("POST", "/v1/responses", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            json.loads(payload)["output"][-1]["content"][0]["text"], '{"x":3}'
        )
        status, _, payload = harness.request(
            "POST", "/v1/responses", {**body, "stream": True}
        )
        self.assertEqual(status, 200, payload)
        self.assertIn(b"response.completed", payload)
        self.assertNotIn(b"invalid_model_output", payload)
        status, _, payload = harness.request("POST", "/v1/responses", body)
        self.assertEqual(status, 200, payload)
        self.assertEqual(json.loads(payload)["output"][-1]["type"], "function_call")

    def test_reasoning_effort_is_preserved_until_the_template_renders(self):
        harness = self.harness(FakeRuntime())
        prompt = harness.app._prepare_prompt(
            self.body(reasoning_effort="minimal"), None, deadline=FOREVER
        )
        self.assertEqual(prompt.reasoning_effort, "minimal")
        job = harness.app.prepare(
            self.body(reasoning_effort="minimal"), deadline=FOREVER
        )
        self.assertTrue(job.thinking)

    def test_chat_length_safely_finishes_partial_structured_and_tool_output(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "answer", "schema": schema},
        }
        runtime = FakeRuntime(
            Plan([[12]], reason="length"),
            Plan([[13]], reason="length"),
            Plan([[13]], reason="length"),
        )
        harness = self.harness(runtime, constraint_factory=FakeConstraintFactory())
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(reasoning_effort="none", response_format=response_format),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertEqual(response["choices"][0]["message"]["content"], '{"x":')

        tool = self.rich_weather_tool()
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(tools=[tool], reasoning_effort="none"),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["choices"][0]["finish_reason"], "length")
        self.assertNotIn("<tool_call>", payload.decode())

        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(tools=[tool], reasoning_effort="none", stream=True),
        )
        self.assertEqual(status, 200, payload)
        chunks = [
            json.loads(line[6:])
            for line in payload.decode().splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "length")
        self.assertNotIn("<tool_call>", payload.decode())

    def test_tool_constraint_requires_object_parameters(self):
        # Where a strict tool's grammar frames its arguments; any tool's name
        # must fit the template either way.
        factory = FakeConstraintFactory()
        harness = self.harness(FakeRuntime(), constraint_factory=factory)
        cases = (
            ({"parameters": {"type": "string"}}, "top-level JSON object"),
            (
                {"parameters": {"type": "object", "$ref": "#/$defs/missing"}},
                "unresolved tool parameter reference",
            ),
            (
                {
                    "parameters": {
                        "type": "object",
                        "properties": {" leading": {"type": "string"}},
                    }
                },
                "invalid tool parameter name",
            ),
            (
                {
                    "parameters": {
                        "type": "object",
                        "properties": {"n" * 257: {"type": "string"}},
                    }
                },
                "invalid tool parameter name",
            ),
        )
        for function, message in cases:
            for strict in (False, True):
                tool = {
                    "type": "function",
                    "function": {"name": "bad", **function, "strict": strict},
                }
                with self.subTest(message=message, strict=strict):
                    status, _, payload = harness.request(
                        "POST", "/v1/chat/completions", self.body(tools=[tool])
                    )
                    if not strict:
                        self.assertEqual(status, 200, payload)
                        continue
                    self.assertEqual(status, 400)
                    self.assertIn(message, json.loads(payload)["error"]["message"])
        tool = {"type": "function", "function": {"name": "bad>name", "parameters": {}}}
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(tools=[tool])
        )
        self.assertEqual(status, 400)
        self.assertIn("tool name must match", json.loads(payload)["error"]["message"])
        self.assertEqual(factory.grammars, [])

    def test_tool_constraint_accepts_nullable_non_strings(self):
        for keyword, value_type in (("anyOf", "integer"), ("oneOf", "object")):
            schema = {
                "type": "object",
                "properties": {
                    "value": {keyword: [{"type": value_type}, {"type": "null"}]}
                },
            }
            grammar = argument_grammar(schema)
            self.assertIn("%json", grammar)
            self.assertNotIn("RAW_START", grammar)

    def test_validation(self):
        harness = self.harness(FakeRuntime())
        invalid = [
            self.body(stop=""),
            self.body(stop=3),
            self.body(stop=["x"] * 5),
            self.body(stop=["x", ""]),
            self.body(reasoning_effort="bad"),
            self.body(seed=2**64),
            self.body(n=True),
            self.body(n=1.0),
            self.body(logprobs=0),
            self.body(temperature=float("nan")),
            self.body(stream="true"),
            self.body(messages=[{"role": "system", "content": "instructions"}]),
            self.body(messages=[{"role": "assistant", "content": "answer"}]),
            self.body(messages=[{"role": "user", "content": [{"type": "image_url"}]}]),
            self.body(
                messages=[{"role": "user", "content": [{"type": "text", "text": 3}]}]
            ),
            self.body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": None, "tool_calls": 3},
                ]
            ),
            self.body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "tool", "content": "result", "tool_call_id": {}},
                ]
            ),
            self.body(tools=[{"type": "function", "function": "bad"}]),
            self.body(tools=[{"type": "function", "function": {"name": ""}}]),
            self.body(
                tools=[
                    {"type": "function", "function": {"name": "same"}},
                    {"type": "function", "function": {"name": "same"}},
                ]
            ),
            self.body(
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "f", "parameters": []},
                    }
                ]
            ),
            self.body(parallel_tool_calls=1),
            self.body(
                tools=[{"type": "function", "function": {"name": "weather"}}],
                tool_choice={"type": "function", "function": {"name": []}},
            ),
            self.body(
                messages=[
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "tool_calls": [{"function": "bad"}]},
                ]
            ),
        ]
        for body in invalid:
            status, _, _ = harness.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 400)
        for stop in (None, [], "x", ["x", "y"]):
            body = self.body()
            if stop is not None:
                body["stop"] = stop
            status, _, _ = harness.request("POST", "/v1/chat/completions", body)
            self.assertEqual(status, 200)

    def test_sampling_fields_reach_the_engine_and_are_validated_per_field(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        # Qwen's recommended non-thinking sampling, whose min_p of 0 drops
        # nothing, penalties beyond it, and min_p up to its limit.
        accepted = (
            (
                {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "presence_penalty": 1.5,
                    "repetition_penalty": 1.0,
                },
                {"min_p": 0.0},
            ),
            ({"repetition_penalty": 1.1}, {"min_p": None}),
            ({"repetition_penalty": 2.5, "frequency_penalty": -2}, {}),
            (
                {"presence_penalty": 2, "frequency_penalty": 2, "top_k": 32},
                {"repetition_penalty": None},
            ),
            ({"repetition_penalty": 1e-40, "frequency_penalty": 0.25}, {}),
            ({"temperature": 0.7, "min_p": 0.25}, {}),
            ({"min_p": 1}, {}),
        )
        for fields, neutral in accepted:
            with self.subTest(fields=fields):
                runtime.requests.clear()
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(**fields, **neutral)
                )
                self.assertEqual(status, 200, payload)
                sampling = runtime.requests[0].frame.sampling
                for name, value in fields.items():
                    self.assertEqual(getattr(sampling, name), value)
        # A nonzero temperature below 0.01 samples at 0.01; zero stays
        # greedy.
        for temperature, sampled in (
            (1e-46, 0.01),
            (1e-40, 0.01),
            (2.0**-126, 0.01),
            (0.005, 0.01),
            (0.01, 0.01),
            (0.0, 0.0),
        ):
            with self.subTest(temperature=temperature):
                runtime.requests.clear()
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(temperature=temperature)
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(
                    runtime.requests[0].frame.sampling.temperature, sampled
                )
        refused = (
            ({"temperature": 2.5}, "temperature must be a number in [0, 2]"),
            ({"temperature": -0.5}, "temperature must be a number in [0, 2]"),
            ({"temperature": 1e300}, "temperature must be a number in [0, 2]"),
            ({"top_p": 0}, "top_p must be a number in (0, 1]"),
            ({"top_p": 1e-46}, "top_p must be a number in (0, 1]"),
            ({"min_p": 1.5}, "min_p must be a number in [0, 1]"),
            ({"min_p": -0.1}, "min_p must be a number in [0, 1]"),
            ({"min_p": "0.1"}, "min_p must be a number in [0, 1]"),
            ({"min_p": True}, "min_p must be a number in [0, 1]"),
            ({"presence_penalty": 2.5}, "presence_penalty must be a number in [-2, 2]"),
            (
                {"presence_penalty": False},
                "presence_penalty must be a number in [-2, 2]",
            ),
            (
                {"frequency_penalty": -3},
                "frequency_penalty must be a number in [-2, 2]",
            ),
            ({"frequency_penalty": "1"}, "frequency_penalty must be a number"),
            ({"repetition_penalty": 0}, "repetition_penalty must be a positive number"),
            (
                {"repetition_penalty": -1},
                "repetition_penalty must be a positive number",
            ),
            ({"repetition_penalty": 1e-46}, "repetition_penalty must be a positive"),
            ({"repetition_penalty": 1e39}, "repetition_penalty must be a positive"),
            (
                {"repetition_penalty": True},
                "repetition_penalty must be a positive number",
            ),
            ({"logit_bias": {"1": 2}}, "logit_bias is not supported"),
        )
        for fields, message in refused:
            with self.subTest(fields=fields):
                runtime.requests.clear()
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(**fields)
                )
                self.assertEqual(status, 400, payload)
                self.assertIn(message, json.loads(payload)["error"]["message"])
                self.assertEqual(runtime.requests, [])
        # Messages has temperature, top_p and top_k, validated as Chat's;
        # no penalty or min_p, which keep their defaults.
        for top_k, sent in ((20, 20), (0, 0), (-1, 0)):
            with self.subTest(api="messages", top_k=top_k):
                runtime.requests.clear()
                status, _, payload = harness.request(
                    "POST",
                    "/v1/messages",
                    self.anthropic_body(temperature=0.7, top_p=0.8, top_k=top_k),
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(
                    runtime.requests[0].frame.sampling,
                    native_wire.SamplingParameters(
                        temperature=0.7, top_p=0.8, top_k=sent
                    ),
                )
        runtime.requests.clear()
        status, _, payload = harness.request(
            "POST", "/v1/messages", self.anthropic_body(top_p=0)
        )
        self.assertEqual(status, 400, payload)
        self.assertIn(
            "top_p must be a number in (0, 1]",
            json.loads(payload)["error"]["message"],
        )
        self.assertEqual(runtime.requests, [])

    def test_top_k_takes_any_positive_integer_and_0_or_minus_1_disables_it(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        # 0 and -1 keep every token, which the frame says with 0; a top_k
        # past the vocabulary keeps every token too, however large.
        for top_k, sent in (
            (1, 1),
            (33, 33),
            (1000, 1000),
            (0, 0),
            (-1, 0),
            (2**40, 0xFFFFFFFF),
        ):
            with self.subTest(top_k=top_k):
                runtime.requests.clear()
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(top_k=top_k)
                )
                self.assertEqual(status, 200, payload)
                self.assertEqual(runtime.requests[0].frame.sampling.top_k, sent)
        for top_k in (-2, 2.5, True, "20"):
            with self.subTest(top_k=top_k):
                runtime.requests.clear()
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(top_k=top_k)
                )
                self.assertEqual(status, 400, payload)
                self.assertEqual(
                    json.loads(payload)["error"]["message"],
                    "top_k must be 0 or -1 (disabled) or a positive integer",
                )
                self.assertEqual(runtime.requests, [])

    def test_sampling_field_lists_follow_the_wire_dataclass(self):
        self.assertEqual(
            set(request_frontend.SAMPLING_NUMBERS) | {"top_k"},
            set(native_wire.SAMPLING_FIELDS),
        )
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(**dict.fromkeys(native_wire.SAMPLING_FIELDS)),
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(
            runtime.requests[0].frame.sampling,
            native_wire.SamplingParameters(
                temperature=1.0,
                top_p=0.95,
                top_k=request_frontend.TOP_K_DEFAULT,
            ),
        )

    def test_responses_forward_the_sampling_fields_chat_validates(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        # A value apart from its default for every sampling option the frame
        # carries.
        fields = {
            "temperature": 0.5,
            "top_p": 0.5,
            "top_k": 5,
            "presence_penalty": 1.5,
            "frequency_penalty": 0.5,
            "repetition_penalty": 1.05,
            "min_p": 0.25,
        }
        self.assertEqual(tuple(fields), native_wire.SAMPLING_FIELDS)
        status, _, payload = harness.request(
            "POST", "/v1/responses", self.responses_body(store=False, **fields)
        )
        self.assertEqual(status, 200, payload)
        sampling = runtime.requests[0].frame.sampling
        for name, value in fields.items():
            self.assertEqual(getattr(sampling, name), value)
        status, _, payload = harness.request(
            "POST", "/v1/responses", self.responses_body(logit_bias={"1": 2})
        )
        self.assertEqual(status, 400, payload)
        self.assertEqual(
            json.loads(payload)["error"]["message"], "logit_bias is not supported"
        )
        self.assertEqual(len(runtime.requests), 1)

    def test_frontend_limits_generation_and_token_count_preparation_to_two(self):
        tokenizer = BlockingTokenizer()
        app = make_frontend(
            tokenizer,
            SimpleNamespace(status=lambda: {}),
            "test-model",
            32768,
            2.0,
            2,
            vision=True,
        )
        tokenizer.armed = True
        results = []
        errors = []

        def prepare(index):
            try:
                operation = app.count_tokens if index == 1 else app.prepare
                results.append(operation(self.body(), deadline=FOREVER))
            except Exception as error:
                errors.append(error)

        threads = [
            threading.Thread(target=prepare, args=(index,)) for index in range(3)
        ]
        for thread in threads:
            thread.start()
        self.assertTrue(tokenizer.entered.wait(1))
        time.sleep(0.05)
        self.assertEqual(tokenizer.calls, 2)
        self.assertEqual(
            app.status()["frontend"],
            {
                "preparation_capacity": 2,
                "active": 2,
                "waiting": 1,
            },
        )
        tokenizer.release.set()
        for thread in threads:
            thread.join(2)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 3)
        self.assertEqual(tokenizer.maximum_active, 2)

    def test_frontend_rejects_invalid_preparation_capacity(self):
        with self.assertRaisesRegex(ValueError, "preparation capacity"):
            make_frontend(
                FakeTokenizer(),
                SimpleNamespace(status=lambda: {}),
                "test-model",
                128,
                1,
                0,
                vision=True,
            )

    def test_context_window_rejects_output_budget_without_truncating(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, max_context=10)
        # Each error names the field its client sent and gives the counts.
        cases = (
            (
                "/v1/chat/completions",
                self.body(max_completion_tokens=9),
                "max_completion_tokens",
            ),
            ("/v1/chat/completions", self.body(max_tokens=9), "max_tokens"),
            (
                "/v1/responses",
                self.responses_body(max_output_tokens=9),
                "max_output_tokens",
            ),
        )
        for path, body, field in cases:
            with self.subTest(path=path, body=body):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 400, payload)
                self.assertRegex(
                    json.loads(payload)["error"]["message"],
                    rf"^prompt and {field} exceed the context window: "
                    r"[1-9]\d* \+ 9 > 10 tokens$",
                )
                error = json.loads(payload)["error"]
                self.assertEqual(error["type"], "invalid_request_error")
                if path != "/v1/messages":
                    self.assertEqual(error["code"], "context_length_exceeded")
        self.assertEqual(runtime.requests, [])

    def test_output_budget_errors_name_the_field_the_client_sent(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for path, body, field in (
            ("/v1/chat/completions", self.body(max_tokens=0), "max_tokens"),
            (
                "/v1/chat/completions",
                self.body(max_completion_tokens=0, max_tokens=5),
                "max_completion_tokens",
            ),
            (
                "/v1/responses",
                self.responses_body(max_output_tokens=0),
                "max_output_tokens",
            ),
        ):
            with self.subTest(path=path, field=field):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 400, payload)
                self.assertEqual(
                    json.loads(payload)["error"]["message"],
                    f"{field} must be a positive integer",
                )
        self.assertEqual(runtime.requests, [])

    def test_anthropic_output_budget_is_clamped_to_the_remaining_window(self):
        # Claude Code sends max_tokens 32K on every turn and does not compact
        # for it; the request must proceed with what the window allows.
        runtime = FakeRuntime()
        harness = self.harness(runtime, max_context=10)
        status, _, payload = harness.request(
            "POST", "/v1/messages", self.anthropic_body(max_tokens=9)
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(runtime.requests), 1)
        request = runtime.requests[0].frame
        self.assertEqual(
            len(request.prompt_tokens) + request.logical_max_output_tokens, 10
        )
        self.assertGreaterEqual(request.logical_max_output_tokens, 1)

    def test_anthropic_reports_the_context_window_when_it_ends_the_response(self):
        # The prompt is 2 tokens of a 10-token window: max_tokens 9 is
        # lowered to 8, 8 fits exactly and 7 leaves room.
        cases = [
            (max_tokens, stream, expected)
            for max_tokens, expected in (
                (9, "model_context_window_exceeded"),
                (8, "max_tokens"),
                (7, "max_tokens"),
            )
            for stream in (False, True)
        ]
        harness = self.harness(
            FakeRuntime(*(Plan([[4]], reason="length") for _ in cases)),
            max_context=10,
        )
        for max_tokens, stream, expected in cases:
            with self.subTest(max_tokens=max_tokens, stream=stream):
                status, _, payload = harness.request(
                    "POST",
                    "/v1/messages",
                    self.anthropic_body(max_tokens=max_tokens, stream=stream),
                )
                self.assertEqual(status, 200, payload)
                if stream:
                    events = self.response_events(payload)
                    self.assertEqual(events[-2]["type"], "message_delta")
                    stop_reason = events[-2]["delta"]["stop_reason"]
                else:
                    stop_reason = json.loads(payload)["stop_reason"]
                self.assertEqual(stop_reason, expected)

    def test_default_output_budget_uses_remaining_context(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, max_context=10)
        for path, body in (
            ("/v1/chat/completions", self.body()),
            ("/v1/responses", self.responses_body()),
        ):
            with self.subTest(path=path):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 200, payload)
                self.assertEqual(
                    runtime.requests[-1].frame.logical_max_output_tokens, 8
                )
                self.assertEqual(runtime.requests[-1].frame.prompt_tokens, (101, 102))

        # The window, not a server default, bounds a request that names no
        # limit; one that names a limit inside the window gets it as is.
        harness.app.max_context = 262144
        for path, body, expected in (
            ("/v1/chat/completions", self.body(), 262142),
            ("/v1/responses", self.responses_body(), 262142),
            ("/v1/chat/completions", self.body(max_tokens=131072), 131072),
        ):
            with self.subTest(path=path, body=body):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 200, payload)
                self.assertEqual(
                    runtime.requests[-1].frame.logical_max_output_tokens, expected
                )

        harness.app.max_context = 100000
        for length, expected in ((90000, 10000), (99999, 1)):
            with mock.patch.object(
                FakeTokenizer, "__call__", return_value={"input_ids": [101] * length}
            ):
                job = harness.app.prepare(self.body(), deadline=FOREVER)
            self.assertEqual(job.max_new_tokens, expected)
            self.assertEqual(len(job.prompt_tokens), length)
        with mock.patch.object(
            FakeTokenizer, "__call__", return_value={"input_ids": [101] * 100000}
        ):
            with self.assertRaisesRegex(api.APIError, "prompt exceeds") as caught:
                harness.app.prepare(self.body(), deadline=FOREVER)
            self.assertEqual(caught.exception.code, "context_length_exceeded")

    def test_preparation_consumes_original_deadline_and_releases_slots(self):
        app = make_frontend(
            FakeTokenizer(), None, "test-model", 128, 10, 1, vision=True
        )
        for elapsed in (0.25, 5):
            clock = [100.0]

            def tokenize(*_args, **_kwargs):
                clock[0] += elapsed
                return "<|im_start|>assistant\n<think>\n"

            with (
                self.subTest(elapsed=elapsed),
                mock.patch.object(api.time, "monotonic", side_effect=lambda: clock[0]),
                mock.patch.object(
                    app.tokenizer, "apply_chat_template", side_effect=tokenize
                ),
            ):
                body = self.body(timeout=1)
                deadline = app.request_deadline(body, clock[0])
                if elapsed < 1:
                    job = app.prepare(body, deadline=deadline)
                    self.assertEqual(job.deadline, 101.0)
                else:
                    with self.assertRaises(api.APIError) as error:
                        app.prepare(body, deadline=deadline)
                    self.assertEqual(
                        (error.exception.status, error.exception.code),
                        (504, "request_timeout"),
                    )
                self.assertEqual(
                    (app.preparation_active, app.preparation_waiting), (0, 0)
                )
                self.assertTrue(app.preparation_slots.acquire(blocking=False))
                app.preparation_slots.release()

    def test_preparation_queue_respects_request_timeout(self):
        app = make_frontend(
            FakeTokenizer(), None, "test-model", 128, 10, 1, vision=True
        )
        app.tokenizer.templates.clear()
        app.preparation_slots.acquire()
        try:
            body = self.body(timeout=0.02)
            with self.assertRaises(api.APIError) as error:
                app.prepare(body, deadline=app.request_deadline(body, time.monotonic()))
            self.assertEqual(
                (error.exception.status, error.exception.code), (504, "request_timeout")
            )
            self.assertEqual(app.tokenizer.templates, [])
            self.assertEqual((app.preparation_active, app.preparation_waiting), (0, 0))
        finally:
            app.preparation_slots.release()

    def test_expired_preparation_skips_later_stages(self):
        app = make_frontend(
            FakeTokenizer(), None, "test-model", 128, 10, 1, vision=True
        )
        for stage in ("grammar", "images"):
            clock = [100.0]

            def expire(*_args, **_kwargs):
                clock[0] += 5
                return []

            factory = mock.Mock()
            # The factory's deferred compile would join later; the expiry
            # check this tests wants the compile inside prepare. The DFA
            # fast path is declined so create() runs and expires the clock.
            factory.defer = lambda build: build()
            factory.create_dfa.return_value = None
            app.constraint_factory = factory
            with (
                self.subTest(stage=stage),
                mock.patch.object(api.time, "monotonic", side_effect=lambda: clock[0]),
                mock.patch.object(app, "_prepare_images", return_value=[]) as images,
                mock.patch.object(
                    app.tokenizer,
                    "apply_chat_template",
                    return_value="<|im_start|>assistant\n<think>\n",
                ) as tokenize,
            ):
                if stage == "grammar":
                    factory.create.side_effect = expire
                else:
                    images.side_effect = expire
                body = self.body(timeout=1, response_format={"type": "json_object"})
                with self.assertRaises(api.APIError) as error:
                    app.prepare(body, deadline=app.request_deadline(body, clock[0]))
                self.assertEqual(error.exception.status, 504)
                if stage == "grammar":
                    images.assert_called_once()
                    tokenize.assert_called_once()
                else:
                    tokenize.assert_not_called()
                    factory.create.assert_not_called()
                self.assertEqual(app.preparation_active, 0)

    def test_http_body_time_is_included_before_native_admission(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        original = api.FrontendHandler._read_json_body

        def read_body(handler, deadline):
            body = original(handler, deadline)
            time.sleep(0.05)
            return body

        for path, body in (
            ("/v1/chat/completions", self.body(timeout=0.01)),
            ("/v1/responses", self.responses_body(timeout=0.01)),
            ("/v1/messages", self.anthropic_body(timeout=0.01)),
            ("/v1/messages/count_tokens", self.anthropic_body(timeout=0.01)),
        ):
            with (
                self.subTest(path=path),
                mock.patch.object(api.FrontendHandler, "_read_json_body", read_body),
            ):
                status, _, payload = harness.request("POST", path, body)
                self.assertEqual(status, 504, payload)
                self.assertEqual(
                    json.loads(payload)["error"]["type"],
                    "timeout_error"
                    if path.startswith("/v1/messages")
                    else "server_error",
                )
        self.assertEqual(runtime.requests, [])
        self.assertEqual(harness.tokenizer.templates, [])

    def test_request_body_validation(self):
        harness = self.harness(FakeRuntime())
        for length in (0, -1):
            status, _ = harness.raw_post(b"", length)
            self.assertEqual(status, 400)
        status, _ = harness.raw_post(b"", serve_options.DEFAULT_MAX_REQUEST_BYTES + 1)
        self.assertEqual(status, 413)
        status, _ = harness.raw_post(b"\xff", 1)
        self.assertEqual(status, 400)
        deeply_nested = ("[" * 10000 + "0" + "]" * 10000).encode()
        status, _ = harness.raw_post(deeply_nested, len(deeply_nested))
        self.assertEqual(status, 400)

    def test_huge_numbers_and_nonstandard_json_are_rejected(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        huge = 10**400
        for field in (
            "temperature",
            "top_p",
            "presence_penalty",
            "frequency_penalty",
            "min_p",
            "timeout",
        ):
            with self.subTest(field=field):
                status, _, payload = harness.request(
                    "POST", "/v1/chat/completions", self.body(**{field: huge})
                )
                self.assertEqual(status, 400, payload)
                self.assertIn("error", json.loads(payload))

        nonstandard = json.dumps(self.body()).replace(
            '"temperature": 0', '"temperature": NaN'
        )
        status, payload = harness.raw_post(
            nonstandard.encode(), len(nonstandard.encode())
        )
        self.assertEqual(status, 400, payload)

        history = [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"x":NaN}'},
                    }
                ],
            },
            {"role": "user", "content": "continue"},
        ]
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(messages=history)
        )
        self.assertEqual(status, 400, payload)
        self.assertEqual(runtime.requests, [])

    def test_http_media_type_encoding_and_transfer_are_strict(self):
        harness = self.harness(FakeRuntime())
        for headers, expected in (
            ({}, 415),
            ({"Content-Type": "text/plain"}, 415),
            ({"Content-Type": "application/json", "Content-Encoding": "gzip"}, 415),
            ({"Content-Type": "application/json", "Transfer-Encoding": "chunked"}, 400),
        ):
            with self.subTest(headers=headers):
                status, _, _ = harness.request(
                    "POST", "/v1/chat/completions", self.body(), headers
                )
                self.assertEqual(status, expected)

        status, _, _ = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(reasoning_effort="none"),
            {"Content-Type": "application/vnd.richengine+json; charset=utf-8"},
        )
        self.assertEqual(status, 200)

    def test_http_body_is_exact_and_io_has_a_deadline(self):
        harness = self.harness(FakeRuntime(), io_timeout=0.1, timeout=0.3)
        payload = json.dumps(self.body()).encode()

        digits = str(len(payload))
        for invalid_length in (f"+{digits}", f"{digits[0]}_{digits[1:]}"):
            with self.subTest(content_length=invalid_length):
                connection = socket.create_connection(
                    harness.server.server_address, timeout=2
                )
                connection.sendall(
                    b"POST /v1/chat/completions HTTP/1.1\r\n"
                    b"Host: localhost\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {invalid_length}\r\n\r\n".encode()
                    + payload
                )
                self.assertIn(b" 400 ", connection.recv(4096))
                connection.close()

        connection = socket.create_connection(harness.server.server_address, timeout=2)
        connection.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(payload) + 1}\r\n\r\n".encode()
            + payload
        )
        connection.shutdown(socket.SHUT_WR)
        self.assertIn(b" 400 ", connection.recv(4096))
        connection.close()

        connection = socket.create_connection(harness.server.server_address, timeout=2)
        connection.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\nContent-Type: application/json\r\n"
            b"Content-Length: 100\r\n\r\n{"
        )
        self.assertIn(b" 408 ", connection.recv(4096))
        connection.close()

        connection = socket.create_connection(harness.server.server_address, timeout=2)
        connection.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: localhost\r\nContent-Type: application/json\r\n"
            + f"Content-Length: {len(payload)}\r\n\r\n".encode()
        )

        def drip():
            for byte in payload:
                try:
                    connection.sendall(bytes((byte,)))
                except OSError:
                    return
                time.sleep(0.02)

        sender = threading.Thread(target=drip)
        sender.start()
        started = time.monotonic()
        self.assertIn(b" 408 ", connection.recv(4096))
        self.assertLess(time.monotonic() - started, 0.5)
        connection.close()
        sender.join(1)

        connection = socket.create_connection(harness.server.server_address, timeout=2)
        connection.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost:")
        started = time.monotonic()
        self.assertEqual(connection.recv(4096), b"")
        self.assertLess(time.monotonic() - started, 1)
        connection.close()

    def test_control_plane_survives_a_full_client_connection_burst(self):
        harness = self.harness(FakeRuntime())

        def status():
            code, _, payload = harness.request("GET", "/status")
            return code, json.loads(payload)

        with concurrent.futures.ThreadPoolExecutor(max_workers=64) as executor:
            results = list(executor.map(lambda _: status(), range(64)))
        self.assertTrue(all(code == 200 for code, _ in results))
        self.assertTrue(all(payload["ready"] for _, payload in results))
        self.assertGreaterEqual(api.FrontendServer.request_queue_size, 64)

    def _wait_for_http_active(self, admission, expected):
        deadline = time.monotonic() + 1
        while admission.stats()["active"] != expected and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(admission.stats()["active"], expected)

    def test_ingress_rejects_before_reading_body_and_keeps_control_reachable(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime, queue_size=1)
        upload = socket.create_connection(harness.server.server_address, timeout=2)
        self.addCleanup(upload.close)
        upload.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n"
        )
        self._wait_for_http_active(harness.server.requests, 1)
        for path in (
            "/v1/chat/completions",
            "/v1/responses",
            "/v1/messages",
        ):
            with self.subTest(path=path):
                connection = http.client.HTTPConnection(
                    *harness.server.server_address, timeout=1
                )
                self.addCleanup(connection.close)
                connection.putrequest("POST", path)
                connection.putheader("Content-Type", "application/json")
                connection.putheader(
                    "Content-Length", str(serve_options.DEFAULT_MAX_REQUEST_BYTES)
                )
                connection.endheaders()  # Do not send any body to an overloaded server.
                response = connection.getresponse()
                self.assertEqual(response.status, 503)
                self.assertEqual(response.getheader("Connection"), "close")
                self.assertEqual(
                    json.loads(response.read())["error"]["type"],
                    (
                        "overloaded_error"
                        if path == "/v1/messages"
                        else "service_unavailable"
                    ),
                )
                connection.close()
        self.assertEqual(runtime.requests, [])
        self.assertEqual(harness.tokenizer.templates, [])
        self.assertEqual(harness.request("GET", "/health")[0], 200)
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["http"]["requests"], {"active": 1, "capacity": 1}
        )
        upload.close()
        self._wait_for_http_active(harness.server.requests, 0)
        self.assertEqual(
            harness.request("POST", "/v1/chat/completions", self.body())[0], 200
        )

    def test_ingress_slot_covers_stream_and_releases_on_disconnect(self):
        blocking = Plan([[4]], block=True)
        runtime = FakeRuntime(blocking)
        harness = self.harness(runtime, queue_size=1)
        connection, response = harness.open_stream(
            "/v1/chat/completions", self.body(stream=True)
        )
        self.assertTrue(blocking.started.wait(1))
        self.assertEqual(response.status, 200)
        self.assertEqual(
            harness.request("POST", "/v1/chat/completions", self.body())[0], 503
        )
        self.assertEqual(harness.request("GET", "/health")[0], 200)
        response.close()
        connection.close()
        self._wait_for_http_active(harness.server.requests, 0)
        self.assertTrue(blocking.cancelled.is_set())
        self.assertEqual(
            harness.request("POST", "/v1/chat/completions", self.body())[0], 200
        )

    def test_ingress_releases_slot_after_parse_preparation_and_native_errors(self):
        harness = self.harness(FakeRuntime(), queue_size=1)
        self.assertEqual(harness.raw_post(b"{", 1)[0], 400)
        self._wait_for_http_active(harness.server.requests, 0)
        with mock.patch.object(
            harness.app, "prepare", side_effect=RuntimeError("test")
        ):
            with mock.patch.object(api, "log_unexpected"):
                self.assertEqual(
                    harness.request("POST", "/v1/chat/completions", self.body())[0], 500
                )
        self._wait_for_http_active(harness.server.requests, 0)
        with mock.patch.object(
            harness.backend.runtime,
            "submit",
            side_effect=api.engine_runtime.PendingLimitExceeded("full"),
        ):
            self.assertEqual(
                harness.request("POST", "/v1/chat/completions", self.body())[0], 503
            )
        self._wait_for_http_active(harness.server.requests, 0)
        self.assertEqual(
            harness.request("POST", "/v1/chat/completions", self.body())[0], 200
        )

    def _assert_refused(self, connection):
        # A connection given no slot, or losing its slot before its request is
        # read, is answered as the accept answers an excess one, then closed.
        response = http.client.HTTPResponse(connection)
        response.begin()
        self.assertEqual(response.status, 503)
        self.assertEqual(response.getheader("Retry-After"), "1")
        error = json.loads(response.read())["error"]
        self.assertEqual(error["type"], "service_unavailable")
        self.assertEqual(error["code"], "frontend_overloaded")
        self.assertEqual(connection.recv(1), b"")

    def _assert_open(self, connection):
        connection.settimeout(0.2)
        with self.assertRaises(TimeoutError):
            connection.recv(1)

    def _upload_in_progress(self, address):
        upload = socket.create_connection(address, timeout=2)
        self.addCleanup(upload.close)
        upload.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{"
        )
        return upload

    def _stalled(self, address):
        stalled = socket.create_connection(address, timeout=2)
        self.addCleanup(stalled.close)
        stalled.sendall(b"GET /health HTTP/1.1\r\nHost:")
        return stalled

    def _wait_until_read(self, server):
        # Until the thread of every connection with a slot has read what its
        # client sent.
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            with server.connections.lock:
                held = list(server.connections.holders)
            if not any(api._has_input(connection) for connection in held):
                return
            time.sleep(0.005)
        self.fail("a connection's input stayed unread")

    def test_stalled_connections_give_their_slots_to_new_ones(self):
        with mock.patch.object(api.FrontendServer, "control_connection_capacity", 2):
            harness = self.harness(FakeRuntime(), queue_size=1)
        address = harness.server.server_address
        upload = self._upload_in_progress(address)
        self._wait_for_http_active(harness.server.requests, 1)
        waiting = [self._stalled(address), self._stalled(address)]
        self._wait_for_http_active(harness.server.connections, 3)
        self._wait_until_read(harness.server)
        # Every slot is taken; the longest waiting stalled one gives way, never
        # the older connection with a request in progress.
        for _ in range(3):
            self.assertEqual(harness.request("GET", "/health")[0], 200)
            self._assert_refused(waiting.pop(0))
            # The answered connection keeps its slot until its thread sees its
            # client close; a stalled one arriving before then would take the
            # slot of the longest waiting one.
            self._wait_for_http_active(harness.server.connections, 2)
            waiting.append(self._stalled(address))
            self._wait_for_http_active(harness.server.connections, 3)
            self._wait_until_read(harness.server)
            self._assert_open(waiting[0])
        self._assert_open(upload)
        self.assertEqual(harness.server.requests.stats()["active"], 1)
        # Before the server closes, so it has no connection to wait for.
        for connection in (upload, *waiting):
            connection.close()

    def test_complete_requests_beyond_capacity_are_answered(self):
        with mock.patch.object(api.FrontendServer, "control_connection_capacity", 0):
            harness = self.harness(FakeRuntime(), queue_size=2)
        address = harness.server.server_address
        # Each connection's thread waits, as one not yet scheduled does, until
        # every client has sent its whole request.
        sent = threading.Event()
        setup = api.FrontendHandler.setup

        def scheduled_late(handler):
            sent.wait(2)
            setup(handler)

        clients = []
        with mock.patch.object(api.FrontendHandler, "setup", scheduled_late):
            for _ in range(8):
                client = socket.create_connection(address, timeout=2)
                self.addCleanup(client.close)
                client.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
                clients.append(client)
            # The first two keep their slots, their requests having arrived;
            # the six after them are refused at the accept, and answered
            # although their requests arrived first.
            for client in clients[2:]:
                self._assert_refused(client)
            sent.set()
            for client in clients[:2]:
                response = http.client.HTTPResponse(client)
                response.begin()
                self.assertEqual(response.status, 200)
                response.read()
        for client in clients:
            client.close()

    def test_a_connection_draining_a_refused_upload_gives_its_slot_away(self):
        with mock.patch.object(api.FrontendServer, "control_connection_capacity", 1):
            harness = self.harness(FakeRuntime(), queue_size=1)
        address = harness.server.server_address
        upload = self._upload_in_progress(address)
        self._wait_for_http_active(harness.server.requests, 1)
        refused = socket.create_connection(address, timeout=2)
        self.addCleanup(refused.close)
        refused.sendall(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n"
        )
        response = http.client.HTTPResponse(refused)
        response.begin()
        self.assertEqual(response.status, 503)
        response.read()
        # The server half-closes once it waits for the upload to drain.
        self.assertEqual(refused.recv(1), b"")
        self.assertEqual(harness.server.connections.stats()["active"], 2)
        self.assertEqual(harness.request("GET", "/health")[0], 200)
        self._wait_for_http_active(harness.server.connections, 1)
        upload.close()

    def test_requests_in_progress_fill_every_connection_slot(self):
        with mock.patch.object(api.FrontendServer, "control_connection_capacity", 0):
            harness = self.harness(FakeRuntime(), queue_size=3)
        address = harness.server.server_address
        uploads = [self._upload_in_progress(address) for _ in range(3)]
        self._wait_for_http_active(harness.server.requests, 3)
        excess = socket.create_connection(address, timeout=1)
        self.addCleanup(excess.close)
        response = http.client.HTTPResponse(excess)
        response.begin()
        self.assertEqual(response.status, 503)
        error = json.loads(response.read())["error"]
        self.assertEqual(error["type"], "service_unavailable")
        self.assertEqual(error["code"], "frontend_overloaded")
        self.assertEqual(response.getheader("Retry-After"), "1")
        self.assertEqual(harness.server.connections.stats()["active"], 3)
        for upload in uploads:
            self._assert_open(upload)
        uploads[0].close()
        self._wait_for_http_active(harness.server.connections, 2)
        self.assertEqual(harness.request("GET", "/health")[0], 200)
        for upload in uploads:
            upload.close()

    @mock.patch.object(api, "_has_input", return_value=False)
    def test_connection_slots_close_the_longest_waiting_connection(self, _):
        slots = api.ConnectionSlots(2)
        first, second, third, fourth = (mock.Mock() for _ in range(4))
        self.assertTrue(slots.admit(first))
        self.assertTrue(slots.admit(second))
        self.assertTrue(slots.serving(first))
        self.assertTrue(slots.admit(third))
        # Still awaiting its request, it is answered before it is closed.
        second.send.assert_called_once_with(
            api.CONNECTION_OVERLOADED_RESPONSE, socket.MSG_DONTWAIT
        )
        second.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        # A connection that lost its slot is not served.
        self.assertFalse(slots.serving(second))
        self.assertTrue(slots.serving(third))
        self.assertFalse(slots.admit(fourth))
        # One draining an upload, which has its response, is last in line
        # and closed without another.
        slots.draining(first)
        slots.expire(third)
        third.shutdown.assert_not_called()
        self.assertTrue(slots.admit(fourth))
        first.send.assert_not_called()
        first.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        # The header timeout closes a connection awaiting its request.
        slots.expire(fourth)
        fourth.send.assert_not_called()
        fourth.shutdown.assert_called_once_with(socket.SHUT_RDWR)
        self.assertEqual(slots.stats(), {"active": 1, "capacity": 2})
        for connection in (first, second, third, fourth):
            slots.release(connection)
        self.assertTrue(slots.idle.is_set())
        self.assertEqual(slots.stats(), {"active": 0, "capacity": 2})

    def _socket_pairs(self, count):
        pairs = [socket.socketpair() for _ in range(count)]
        for pair in pairs:
            for end in pair:
                self.addCleanup(end.close)
        return pairs

    def test_a_connection_whose_request_arrived_keeps_its_slot(self):
        slots = api.ConnectionSlots(2)
        pairs = self._socket_pairs(4)
        (arrived, arrived_client), (idle, idle_client) = pairs[:2]
        (new, new_client), (excess, _) = pairs[2:]
        arrived_client.sendall(b"GET /health HTTP/1.1\r\n\r\n")
        self.assertTrue(slots.admit(arrived))
        self.assertTrue(slots.admit(idle))
        # The idle connection gives way, although it waited less long.
        self.assertTrue(slots.admit(new))
        self.assertFalse(slots.serving(idle))
        self.assertEqual(idle_client.recv(65536), api.CONNECTION_OVERLOADED_RESPONSE)
        self.assertEqual(idle_client.recv(1), b"")
        # When every slot has a request, the new connection is refused.
        new_client.sendall(b"GET /health HTTP/1.1\r\n\r\n")
        self.assertFalse(slots.admit(excess))
        self.assertTrue(slots.serving(arrived))
        self.assertTrue(slots.serving(new))

    def test_refused_connections_linger_until_their_clients_close(self):
        closer = api.LingeringCloser(2, 0.5)
        self.addCleanup(closer.stop)
        (answered, answered_client), (silent, silent_client), (excess, _) = (
            self._socket_pairs(3)
        )
        answered.sendall(b"answer")
        closer.close(answered)
        closer.close(silent)
        # Beyond its capacity, the closer closes at once.
        closer.close(excess)
        self.assertEqual(excess.fileno(), -1)
        # Its client reads the answer to its end, and what it sends after
        # it is read and dropped until it closes.
        answered_client.sendall(b"x" * 100_000)
        self.assertEqual(answered_client.recv(64), b"answer")
        self.assertEqual(answered_client.recv(1), b"")
        answered_client.close()
        deadline = time.monotonic() + 0.4
        while answered.fileno() != -1 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(answered.fileno(), -1)
        # A connection whose client never closes is closed after the linger.
        self.assertNotEqual(silent.fileno(), -1)
        self.assertEqual(silent_client.recv(1), b"")
        deadline = time.monotonic() + 1
        while silent.fileno() != -1 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertEqual(silent.fileno(), -1)
        closer.stop()
        stopped, _ = self._socket_pairs(1)[0]
        closer.close(stopped)
        self.assertEqual(stopped.fileno(), -1)

    def test_a_burst_waits_in_the_kernel_queue_instead_of_being_reset(self):
        # Nothing accepts while the connections arrive, as when the accept
        # loop falls behind a burst: the kernel holds them all, where a short
        # queue had it reset those beyond it before the server saw them.
        server = api.FrontendServer(("127.0.0.1", 0), None)
        self.addCleanup(server.server_close)
        for _ in range(100):
            client = socket.create_connection(server.server_address, timeout=2)
            self.addCleanup(client.close)
            client.sendall(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")

    def test_thread_start_failure_returns_connection_slot(self):
        server = api.FrontendServer(("127.0.0.1", 0), None)
        self.addCleanup(server.server_close)
        client = socket.create_connection(server.server_address, timeout=2)
        self.addCleanup(client.close)
        with (
            mock.patch.object(
                api.ConnectionWorkers,
                "submit",
                side_effect=RuntimeError("test"),
            ),
            mock.patch.object(api.ThreadingHTTPServer, "handle_error") as handle_error,
        ):
            server.handle_request()
        handle_error.assert_called_once()
        self.assertEqual(server.connections.stats()["active"], 0)
        self.assertEqual(client.recv(1), b"")

    def test_http_admission_capacity_is_exact_and_validated(self):
        for invalid in (0, -1, True, 1.5):
            with self.assertRaisesRegex(ValueError, "HTTP admission capacity"):
                api.HttpAdmission(invalid)
        admission = api.HttpAdmission(1)
        self.assertTrue(admission.acquire())
        self.assertFalse(admission.acquire())
        admission.release()
        self.assertEqual(admission.stats(), {"active": 0, "capacity": 1})
        with self.assertRaisesRegex(RuntimeError, "without acquisition"):
            admission.release()

    def test_sse_write_timeout_cancels_the_submitted_job(self):
        blocking = Plan([[4]], block=True)
        runtime = FakeRuntime(blocking)
        harness = self.harness(runtime)
        with mock.patch.object(api.FrontendHandler, "_sse", side_effect=TimeoutError):
            status, _, _ = harness.request(
                "POST",
                "/v1/chat/completions",
                self.body(stream=True, reasoning_effort="none"),
            )
        self.assertEqual(status, 200)
        deadline = time.monotonic() + 1
        while runtime.cancel_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(runtime.cancel_count, 1)

    def test_template_render_error_is_structured_and_server_recovers(self):
        harness = self.harness(FakeRuntime(), tokenizer=RenderFailTokenizer())
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(messages=[{"role": "user", "content": "\ud800"}]),
        )
        self.assertEqual(status, 400)
        self.assertEqual(
            json.loads(payload)["error"]["message"], "messages could not be rendered"
        )
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)

    def test_very_large_timeout_does_not_overflow_wait(self):
        blocking = Plan([[4]], block=True)
        harness = self.harness(FakeRuntime(blocking))
        release = threading.Timer(0.03, blocking.release.set)
        release.start()
        self.addCleanup(release.cancel)
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", self.body(timeout=1e308)
        )
        self.assertEqual(status, 200)

    def test_official_sampling_defaults_and_random_seed(self):
        tokenizer = FakeTokenizer()
        backend = backend_api.NativeBackend(
            FakeRuntime(), tokenizer, lambda _record: None
        )
        self.addCleanup(backend.close)
        app = make_frontend(tokenizer, backend, "test-model", 128, 1, 2, vision=True)
        body = self.body()
        body.pop("temperature")
        with mock.patch("server.frontend.secrets.randbits", return_value=123):
            job = app.prepare(body, deadline=FOREVER)
        self.assertEqual(
            (job.sampling, job.seed),
            (native_wire.SamplingParameters(1.0, 0.95, 20), 123),
        )

    def test_pending_limit_returns_retryable_http_overload(self):
        blocking = Plan([[4]], block=True)
        runtime = FakeRuntime(blocking)
        harness = self.harness(runtime, queue_size=1)
        head = harness.app.prepare(self.body(timeout=2), deadline=FOREVER)
        harness.backend.submit(head)
        self.assertTrue(blocking.started.wait(1))

        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=3
        )
        self.addCleanup(connection.close)
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(self.body()),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 503)
        self.assertEqual(response.getheader("Retry-After"), "1")
        self.assertEqual(
            json.loads(response.read())["error"]["code"], "frontend_overloaded"
        )
        self.assertEqual(len(runtime.requests), 1)
        blocking.release.set()

    def test_priority_validation_and_responses_forwarding(self):
        harness = self.harness(FakeRuntime())
        for value in ("urgent", 0, None, []):
            with self.assertRaisesRegex(api.APIError, "priority"):
                harness.app.prepare(self.body(priority=value), deadline=FOREVER)
        job = harness.app.prepare_responses(
            self.responses_body(priority="foreground"), deadline=FOREVER
        )
        self.assertEqual(job.priority, native_wire.RequestPriority.FOREGROUND)

    def test_active_timeout_signals_and_next_request_runs(self):
        blocking = Plan([[4]], block=True)
        runtime = FakeRuntime(blocking, Plan([[4]]))
        harness = self.harness(runtime)
        status, _, _ = harness.request(
            "POST", "/v1/chat/completions", self.body(timeout=0.03)
        )
        self.assertEqual(status, 504)
        self.assertEqual(runtime.cancel_count, 1)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"],
            "plain answer\n",
        )

    def test_http_stream_graceful_disconnect_cancels_and_next_request_runs(self):
        streaming = Plan([[4]] * 100, delay=0.02)
        runtime = FakeRuntime(streaming, Plan([[4]]))
        harness = self.harness(runtime, timeout=10)
        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=2
        )
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(self.body(stream=True, reasoning_effort="none")),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        response.readline()
        response.close()
        connection.close()
        deadline = time.monotonic() + 2
        while runtime.cancel_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(runtime.cancel_count, 1)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"],
            "plain answer\n",
        )

    def test_http_nonstream_disconnect_cancels_and_next_request_runs(self):
        blocking = Plan([[4]], block=True)
        runtime = FakeRuntime(blocking, Plan([[4]]))
        harness = self.harness(runtime, timeout=10)
        connection = http.client.HTTPConnection(*harness.server.server_address)
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(self.body(reasoning_effort="none")),
            {"Content-Type": "application/json"},
        )
        self.assertTrue(blocking.started.wait(1))
        connection.close()
        deadline = time.monotonic() + 2
        while runtime.cancel_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(runtime.cancel_count, 1)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(reasoning_effort="none")
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"],
            "plain answer\n",
        )

    def test_stream_disconnect_before_headers_cancels(self):
        waiting = Plan([[4]], block=True, before_start=True)
        runtime = FakeRuntime(waiting)
        harness = self.harness(runtime, timeout=10)
        connection = http.client.HTTPConnection(
            *harness.server.server_address, timeout=2
        )
        connection.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(self.body(stream=True, reasoning_effort="none")),
            {"Content-Type": "application/json"},
        )
        deadline = time.monotonic() + 1
        while not runtime.calls and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(runtime.calls), 1)
        connection.sock.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
        )
        connection.close()
        waiting.start_release.set()
        deadline = time.monotonic() + 2
        while runtime.cancel_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(runtime.cancel_count, 1)

    def test_client_disconnect_polls_concurrently_across_lane_threads(self):
        # The sibling lanes of an n > 1 completion gather on parallel threads
        # sharing one handler. Concurrent poll() on one poller raises
        # RuntimeError, so each thread must hold a poller of its own.
        handler = object.__new__(api.FrontendHandler)
        handler.connection, peer = socket.socketpair()
        self.addCleanup(handler.connection.close)
        self.addCleanup(peer.close)
        lanes = 4
        barrier = threading.Barrier(lanes)
        errors = []

        def poll_lane():
            try:
                barrier.wait(5)
                for _ in range(200):
                    handler._client_disconnected()
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=poll_lane) for _ in range(lanes)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        self.assertEqual(errors, [])
        self.assertFalse(handler._client_disconnected())
        peer.close()
        self.assertTrue(handler._client_disconnected())

    def test_runtime_error_does_not_poison_next_request(self):
        runtime = FakeRuntime(Plan(error="broken"), Plan([[4]]))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 400)
        self.assertEqual(json.loads(payload)["error"]["code"], "constraint_error")
        status, _, _ = harness.request("POST", "/v1/chat/completions", self.body())
        self.assertEqual(status, 200)

    def test_capacity_failure_is_a_bad_request_naming_the_limits(self):
        # The engine ends an allocation failure's message naming the limits
        # that would fit it; the answer carries it as it is.
        native = (
            "could not allocate KV target: engine memory budget exceeded "
            "(additional_pages=12, free_pages=0); the request does not fit in the "
            "memory this server may use, even after every cached prefix was "
            "evicted: restart the server with a larger --max-memory or a smaller "
            "--max-context"
        )
        records = []
        capacity = [
            Plan(
                exception=api.engine_runtime.RequestFailed(
                    1, b"capacity_exhausted", native.encode(), retryable=False
                )
            )
            for _ in range(2)
        ]
        harness = self.harness(
            FakeRuntime(*capacity, Plan([[4]])), request_logger=records.append
        )
        # Retrying fails the same way, so no response invites a retry.
        for path, body in (
            ("/v1/chat/completions", self.body()),
            ("/v1/messages", self.anthropic_body()),
        ):
            connection = http.client.HTTPConnection(
                *harness.server.server_address, timeout=3
            )
            self.addCleanup(connection.close)
            connection.request(
                "POST", path, json.dumps(body), {"Content-Type": "application/json"}
            )
            response = connection.getresponse()
            error = json.loads(response.read())["error"]
            self.assertEqual(response.status, 400)
            self.assertIsNone(response.getheader("Retry-After"))
            self.assertEqual(error["type"], "invalid_request_error")
            self.assertEqual(error["message"], native)
            if path == "/v1/chat/completions":
                self.assertEqual(error["code"], "capacity_exhausted")
        status, _, _ = harness.request("POST", "/v1/chat/completions", self.body())
        self.assertEqual(status, 200)
        # The console line names the engine's reason.
        failed = [record for record in records if record["outcome"] == "error"]
        self.assertEqual([record["engine_reason"] for record in failed], [native] * 2)

    def test_capacity_failure_of_a_closed_ssd_cache_does_not_blame_memory(self):
        # A capacity_exhausted failure that is not an allocation, as an SSD
        # cache that takes no writes, does not tell the client to raise
        # --max-memory; the engine's message speaks for itself.
        native = (
            "requests past 147449 tokens keep their KV on the SSD cache, "
            "which takes no writes"
        )
        records = []
        runtime = FakeRuntime(
            Plan(
                exception=api.engine_runtime.RequestFailed(
                    1, b"capacity_exhausted", native.encode(), retryable=False
                )
            ),
            Plan([[4]]),
        )
        harness = self.harness(runtime, request_logger=records.append)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        error = json.loads(payload)["error"]
        self.assertEqual(status, 400)
        self.assertEqual(error["code"], "capacity_exhausted")
        self.assertEqual(error["message"], native)
        self.assertNotIn("--max-memory", error["message"])
        failed = [record for record in records if record["outcome"] == "error"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["engine_reason"], native)

    def test_capacity_failure_without_engine_limits_keeps_the_advice(self):
        # An engine whose bare "could not allocate" names no limits gets the
        # --max-memory/--max-context advice added here, as before.
        native = (
            "could not allocate KV target: engine memory budget exceeded "
            "(additional_pages=12, free_pages=0)"
        )
        runtime = FakeRuntime(
            Plan(
                exception=api.engine_runtime.RequestFailed(
                    1, b"capacity_exhausted", native.encode(), retryable=False
                )
            )
        )
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        error = json.loads(payload)["error"]
        self.assertEqual(status, 400)
        self.assertEqual(error["code"], "capacity_exhausted")
        for text in ("--max-memory", "--max-context", native):
            self.assertIn(text, error["message"])

    def test_disk_quota_failure_is_a_bad_request_naming_the_ssd_cache(self):
        native = (
            "this request's KV needs needed_bytes=1703936 of the SSD cache, which may "
            "hold active_limit_bytes=425984 of active KV now (--max-cache-disk and the "
            "volume's free space)"
        )
        runtime = FakeRuntime(
            Plan(
                exception=api.engine_runtime.RequestFailed(
                    1, b"kv_disk_quota", native.encode(), retryable=False
                )
            ),
            Plan([[4]]),
        )
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        error = json.loads(payload)["error"]
        # Retrying fails the same way, and memory is not what it lacks.
        self.assertEqual(status, 400)
        self.assertEqual(error["code"], "kv_disk_quota")
        self.assertEqual(error["message"], native)
        status, _, _ = harness.request("POST", "/v1/chat/completions", self.body())
        self.assertEqual(status, 200)

    def test_critical_memory_pressure_marks_server_unready(self):
        class PressuredRuntime(FakeRuntime):
            def __init__(self):
                super().__init__()
                # The engine is not ready under critical pressure.
                self.status_event = native_peer.status_event(
                    ready=False, memory_pressure="critical"
                )

        harness = self.harness(PressuredRuntime())
        status, _, payload = harness.request("GET", "/ready")
        self.assertEqual(
            (status, json.loads(payload)), (503, {"status": "unavailable"})
        )
        status, _, payload = harness.request("GET", "/status")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(payload)["ready"])

    def test_unexpected_runtime_error_does_not_kill_backend(self):
        runtime = FakeRuntime(
            Plan(exception=RuntimeError("boom")),
            Plan([[4]]),
        )
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(payload)["error"]["code"], "runtime_error")
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"],
            "plain answer\n",
        )

    def test_unexpected_handler_error_cancels_and_is_structured(self):
        harness = self.harness(FakeRuntime(Plan([[4]], block=True)))
        stderr = io.StringIO()
        with (
            mock.patch.object(
                harness.backend, "cancel", wraps=harness.backend.cancel
            ) as cancel,
            mock.patch.object(
                api.FrontendHandler, "_complete", side_effect=RuntimeError("boom")
            ),
            mock.patch.object(api.sys, "stderr", stderr),
        ):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", self.body()
            )
        self.assertEqual(status, 500, payload)
        self.assertEqual(json.loads(payload)["error"]["code"], "internal_server_error")
        cancel.assert_called_once()
        # Where the server last had the error, and not its message.
        self.assertRegex(
            stderr.getvalue(),
            r"^\d{2}:\d{2}:\d{2} Error · internal_server_error · RuntimeError · "
            r"server/server\.py:\d+\n$",
        )
        self.assertNotIn("boom", stderr.getvalue())

    def test_value_errors_past_the_body_are_internal_errors(self):
        # Only a body the server cannot read is invalid JSON. A ValueError or
        # RecursionError raised while a request is prepared or answered is
        # the server's own: logged, answered with 500, and the job it
        # submitted is cancelled.
        systemone = {
            "model": "test-model",
            "state": "evidence",
            "questions": {"supported": {"type": "noul"}},
        }
        for error in (ValueError("late"), RecursionError()):
            for path, body, target, name in (
                ("/v1/chat/completions", self.body(), "app", "prepare"),
                ("/v1/systemone", systemone, "app", "prepare_systemone"),
                ("/v1/chat/completions", self.body(), "handler", "_complete"),
            ):
                with self.subTest(error=type(error).__name__, path=path, name=name):
                    harness = self.harness(FakeRuntime(Plan([[4]], block=True)))
                    owner = harness.app if target == "app" else api.FrontendHandler
                    with (
                        mock.patch.object(owner, name, side_effect=error),
                        mock.patch.object(
                            harness.backend, "cancel", wraps=harness.backend.cancel
                        ) as cancel,
                        mock.patch.object(api, "log_unexpected") as logged,
                    ):
                        status, _, payload = harness.request("POST", path, body)
                    self.assertEqual(status, 500, payload)
                    self.assertEqual(
                        json.loads(payload)["error"]["code"], "internal_server_error"
                    )
                    logged.assert_called_once_with(error)
                    if target == "handler":
                        cancel.assert_called_once()
                    else:
                        cancel.assert_not_called()

    def test_unexpected_responses_stream_error_is_failed_and_cancels(self):
        # The first output item fails to render while the model still writes.
        plan = Plan([[14], [15]], delay=1)
        harness = self.harness(FakeRuntime(plan))
        stderr = io.StringIO()
        with (
            mock.patch.object(
                harness.backend, "cancel", wraps=harness.backend.cancel
            ) as cancel,
            mock.patch.object(api, "responses_item", side_effect=RuntimeError("boom")),
            mock.patch.object(api.sys, "stderr", stderr),
        ):
            status, _, payload = harness.request(
                "POST",
                "/v1/responses",
                self.responses_body(stream=True, reasoning={"effort": "none"}),
            )
        self.assertEqual(status, 200)
        events = self.response_events(payload)
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertEqual(
            events[-1]["response"]["error"]["code"], "internal_server_error"
        )
        cancel.assert_called_once()
        self.assertTrue(plan.cancelled.is_set())
        self.assertRegex(
            stderr.getvalue(),
            r"^\d{2}:\d{2}:\d{2} Error · internal_server_error · RuntimeError · "
            r"server/server\.py:\d+\n$",
        )

    def test_streamer_end_error_does_not_kill_backend(self):
        runtime = FakeRuntime(Plan([[6]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=EndFailTokenizer())
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        self.assertEqual(status, 500)
        self.assertEqual(json.loads(payload)["error"]["code"], "runtime_error")
        status, _, payload = harness.request(
            "POST",
            "/v1/chat/completions",
            self.body(reasoning_effort="none"),
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload)["choices"][0]["message"]["content"],
            "plain answer\n",
        )

    def test_responses_nonstream_contract_and_reasoning(self):
        runtime = FakeRuntime(Plan([[1], [2], [3]]))
        harness = self.harness(runtime)
        body = self.responses_body(
            instructions="Be concise.",
            tool_choice="auto",
            parallel_tool_calls=True,
            reasoning={"effort": "medium", "summary": "auto", "context": "auto"},
            store=False,
            stream=False,
            stream_options={"reasoning_summary_delivery": "sequential_cutoff"},
            include=["reasoning.encrypted_content"],
            service_tier="auto",
            prompt_cache_key="turn-1",
            text={"verbosity": "low"},
            client_metadata={"origin": "test-client"},
            unknown_option={"future": True},
            max_output_tokens=8,
            seed=7,
        )
        status, content_type, payload = harness.request("POST", "/v1/responses", body)
        self.assertEqual((status, content_type), (200, "application/json"))
        response = json.loads(payload)
        self.assertTrue(response["id"].startswith("resp_"))
        self.assertEqual(
            (response["object"], response["status"]), ("response", "completed")
        )
        self.assertTrue(response["end_turn"])
        self.assertEqual(
            [item["type"] for item in response["output"]],
            ["reasoning", "message"],
        )
        self.assertEqual(response["output"][0]["summary"][0]["text"], "because ")
        self.assertEqual(response["output"][0]["content"][0]["text"], "because ")
        self.assertEqual(response["output"][1]["content"][0]["text"], "answer\n")
        self.assertEqual(
            response["usage"],
            {
                "input_tokens": 2,
                "input_tokens_details": {
                    "cached_tokens": 1,
                    "cache_write_tokens": 1,
                },
                "output_tokens": 3,
                "output_tokens_details": {"reasoning_tokens": 3},
                "total_tokens": 5,
            },
        )
        rendered, kwargs = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[0], {"role": "system", "content": "Be concise."})
        self.assertEqual(rendered[1]["content"], "hello")
        self.assertEqual(kwargs["reasoning_effort"], "medium")
        self.assertEqual(
            (
                runtime.requests[0].frame.logical_max_output_tokens,
                runtime.requests[0].frame.seed,
            ),
            (8, 7),
        )

    def test_responses_stream_emits_protocol_events_and_usage(self):
        harness = self.harness(FakeRuntime(Plan([[1], [4]], reason="length")))
        status, content_type, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                reasoning={"effort": "none"},
                store=False,
            ),
        )
        self.assertEqual((status, content_type), (200, "text/event-stream"))
        self.assertNotIn(b"[DONE]", payload)
        events = self.response_events(payload)
        kinds = [event["type"] for event in events]
        self.assertEqual(
            kinds,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.incomplete",
            ],
        )
        self.assertEqual(
            [
                event["delta"]
                for event in events
                if event["type"] == "response.output_text.delta"
            ],
            ["because ", "plain answer\n"],
        )
        incomplete = events[-1]["response"]
        self.assertEqual(incomplete["status"], "incomplete")
        self.assertEqual(
            incomplete["incomplete_details"], {"reason": "max_output_tokens"}
        )
        self.assertFalse(incomplete["end_turn"])
        self.assertEqual(incomplete["usage"]["output_tokens"], 2)
        message = next(
            item for item in incomplete["output"] if item["type"] == "message"
        )
        self.assertEqual(message["status"], "incomplete")
        self.assertEqual(events[0]["response"]["id"], incomplete["id"])
        added = next(
            event["item"]
            for event in events
            if event["type"] == "response.output_item.added"
        )
        done = next(
            event["item"]
            for event in events
            if event["type"] == "response.output_item.done"
        )
        self.assertEqual(added["id"], done["id"])
        self.assertEqual(added["content"], [])
        text_done = next(
            event for event in events if event["type"] == "response.output_text.done"
        )
        part_done = next(
            event for event in events if event["type"] == "response.content_part.done"
        )
        self.assertEqual(text_done["text"], "because plain answer\n")
        self.assertEqual(text_done["logprobs"], [])
        self.assertEqual(part_done["part"], done["content"][0])
        self.assertEqual(
            {
                (event.get("item_id"), event.get("output_index"))
                for event in events
                if "item_id" in event
            },
            {(done["id"], 0)},
        )
        self.assertEqual(
            [event["sequence_number"] for event in events], list(range(len(events)))
        )

    def test_responses_nonstream_length_is_incomplete_even_for_partial_json(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
        }
        harness = self.harness(
            FakeRuntime(Plan([[12]], reason="length")),
            constraint_factory=FakeConstraintFactory(),
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                reasoning={"effort": "none"},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "answer",
                        "schema": schema,
                        "strict": True,
                    }
                },
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["status"], "incomplete")
        self.assertEqual(
            response["incomplete_details"], {"reason": "max_output_tokens"}
        )
        self.assertFalse(response["end_turn"])
        self.assertEqual(response["output"][0]["status"], "incomplete")
        self.assertEqual(response["output"][0]["content"][0]["text"], '{"x":')

    def test_responses_length_marks_a_streamed_tool_call_incomplete(self):
        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        harness = self.harness(
            FakeRuntime(Plan([[5]], reason="length"), Plan([[5]], reason="length"))
        )
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                tools=[tool],
                reasoning={"effort": "none"},
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["status"], "incomplete")
        self.assertEqual(
            [item["type"] for item in response["output"]], ["function_call"]
        )
        self.assertEqual(response["output"][0]["status"], "incomplete")
        self.assertNotIn("<tool_call>", payload.decode())

        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                tools=[tool],
                reasoning={"effort": "none"},
            ),
        )
        events = self.response_events(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertNotIn("<tool_call>", payload.decode())
        calls = [
            event["item"]
            for event in events
            if event.get("item", {}).get("type") == "function_call"
        ]
        self.assertTrue(calls)
        self.assertEqual(calls[-1]["status"], "incomplete")
        self.assertEqual(
            [item["type"] for item in events[-1]["response"]["output"]],
            ["function_call"],
        )

    def test_responses_streams_reasoning_summary_before_answer(self):
        harness = self.harness(FakeRuntime(Plan([[1], [2], [3]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                reasoning={"effort": "xhigh", "summary": "auto"},
            ),
        )
        self.assertEqual(status, 200)
        events = self.response_events(payload)
        kinds = [event["type"] for event in events]
        self.assertEqual(
            kinds,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ],
        )
        summary_delta = next(
            event
            for event in events
            if event["type"] == "response.reasoning_summary_text.delta"
        )
        self.assertEqual(summary_delta["delta"], "because ")
        self.assertLess(
            kinds.index("response.reasoning_summary_text.delta"),
            kinds.index("response.output_text.delta"),
        )
        self.assertNotIn("response.reasoning_text.delta", kinds)
        self.assertNotIn("response.reasoning_text.done", kinds)
        summary_done = events[5]
        self.assertEqual(summary_done["text"], "because ")
        self.assertEqual(
            events[6]["part"], {"type": "summary_text", "text": "because "}
        )
        reasoning_id = events[2]["item"]["id"]
        message_id = events[8]["item"]["id"]
        self.assertEqual(
            [(event["output_index"], event.get("item_id")) for event in events[2:8]],
            [
                (0, None),
                (0, reasoning_id),
                (0, reasoning_id),
                (0, reasoning_id),
                (0, reasoning_id),
                (0, None),
            ],
        )
        self.assertEqual(
            [(event["output_index"], event.get("item_id")) for event in events[8:14]],
            [
                (1, None),
                (1, message_id),
                (1, message_id),
                (1, message_id),
                (1, message_id),
                (1, None),
            ],
        )
        completed = events[-1]["response"]
        self.assertEqual(
            [item["type"] for item in completed["output"]],
            ["reasoning", "message"],
        )
        self.assertEqual(completed["output"][0]["summary"][0]["text"], "because ")
        self.assertEqual(completed["output"][1]["content"][0]["text"], "answer\n")
        self.assertEqual(
            [event["sequence_number"] for event in events], list(range(len(events)))
        )
        self.assertEqual(
            {events[0]["response"]["id"], events[1]["response"]["id"], completed["id"]},
            {completed["id"]},
        )

    def test_responses_reasoning_length_marks_item_and_part_incomplete(self):
        harness = self.harness(FakeRuntime(Plan([[1]], reason="length")))
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                reasoning={"effort": "xhigh", "summary": "auto"},
            ),
        )
        self.assertEqual(status, 200, payload)
        events = self.response_events(payload)
        part_done = next(
            event
            for event in events
            if event["type"] == "response.reasoning_summary_part.done"
        )
        item_done = next(
            event
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "reasoning"
        )
        terminal = events[-1]
        self.assertEqual(part_done["status"], "incomplete")
        self.assertEqual(item_done["item"]["status"], "incomplete")
        self.assertEqual(terminal["type"], "response.incomplete")
        self.assertEqual(terminal["response"]["output"][0]["status"], "incomplete")

    def test_responses_reasoning_status_tracks_the_truncated_phase(self):
        answer_harness = self.harness(
            FakeRuntime(
                Plan([[1], [2], [3]], reason="length"),
                Plan([[1], [2], [3]], reason="length"),
            )
        )
        for stream in (False, True):
            status, _, payload = answer_harness.request(
                "POST",
                "/v1/responses",
                self.responses_body(
                    stream=stream,
                    reasoning={"effort": "xhigh", "summary": "auto"},
                ),
            )
            self.assertEqual(status, 200, payload)
            response = (
                self.response_events(payload)[-1]["response"]
                if stream
                else json.loads(payload)
            )
            self.assertEqual(response["status"], "incomplete")
            self.assertEqual(
                [(item["type"], item["status"]) for item in response["output"]],
                [("reasoning", "completed"), ("message", "incomplete")],
            )

        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        tool_harness = self.harness(
            FakeRuntime(
                Plan([[1], [2], [25], [13]], reason="length"),
                Plan([[1], [2], [25], [13]], reason="length"),
            )
        )
        for stream in (False, True):
            status, _, payload = tool_harness.request(
                "POST",
                "/v1/responses",
                self.responses_body(
                    stream=stream,
                    tools=[tool],
                    reasoning={"effort": "xhigh", "summary": "auto"},
                ),
            )
            self.assertEqual(status, 200, payload)
            response = (
                self.response_events(payload)[-1]["response"]
                if stream
                else json.loads(payload)
            )
            expected_items = [
                ("reasoning", "completed"),
                ("function_call", "incomplete"),
            ]
            self.assertEqual(
                [(item["type"], item["status"]) for item in response["output"]],
                expected_items,
            )
            self.assertNotIn("<tool_call>", payload.decode())

    def test_openai_sdk_parses_responses_reasoning_lifecycle(self):
        harness = self.harness(FakeRuntime(Plan([[1], [2], [3]])))
        with self.openai_client(harness) as client:
            events = list(
                client.responses.create(
                    model="test-model",
                    input="hello",
                    temperature=0,
                    stream=True,
                    store=False,
                    reasoning={"effort": "medium", "summary": "auto"},
                )
            )
        self.assertEqual(
            [type(event).__name__ for event in events],
            [
                "ResponseCreatedEvent",
                "ResponseInProgressEvent",
                "ResponseOutputItemAddedEvent",
                "ResponseReasoningSummaryPartAddedEvent",
                "ResponseReasoningSummaryTextDeltaEvent",
                "ResponseReasoningSummaryTextDoneEvent",
                "ResponseReasoningSummaryPartDoneEvent",
                "ResponseOutputItemDoneEvent",
                "ResponseOutputItemAddedEvent",
                "ResponseContentPartAddedEvent",
                "ResponseTextDeltaEvent",
                "ResponseTextDoneEvent",
                "ResponseContentPartDoneEvent",
                "ResponseOutputItemDoneEvent",
                "ResponseCompletedEvent",
            ],
        )
        self.assertEqual(
            [event.sequence_number for event in events], list(range(len(events)))
        )
        self.assertEqual(events[5].text, "because ")
        self.assertEqual(events[11].text, "answer\n")
        self.assertIsNone(events[6].status)
        self.assertEqual(events[7].item.status, "completed")
        self.assertEqual(events[-1].response.status, "completed")
        self.assertEqual(
            events[-1].response.usage.output_tokens_details.reasoning_tokens, 3
        )
        self.assertEqual(
            events[-1].response.usage.input_tokens_details.cached_tokens, 1
        )
        self.assertEqual(
            events[0].response.id,
            events[1].response.id,
        )
        self.assertEqual(events[1].response.id, events[-1].response.id)

        incomplete_harness = self.harness(FakeRuntime(Plan([[4]], reason="length")))
        with self.openai_client(incomplete_harness) as client:
            incomplete = list(
                client.responses.create(
                    model="test-model",
                    input="hello",
                    temperature=0,
                    stream=True,
                    store=False,
                    reasoning={"effort": "none"},
                )
            )[-1]
        self.assertEqual(type(incomplete).__name__, "ResponseIncompleteEvent")
        self.assertEqual(incomplete.response.status, "incomplete")
        self.assertEqual(
            incomplete.response.incomplete_details.reason, "max_output_tokens"
        )

        reasoning_harness = self.harness(FakeRuntime(Plan([[1]], reason="length")))
        with self.openai_client(reasoning_harness) as client:
            reasoning_events = list(
                client.responses.create(
                    model="test-model",
                    input="hello",
                    temperature=0,
                    stream=True,
                    store=False,
                    reasoning={"effort": "xhigh", "summary": "auto"},
                )
            )
        part_done = next(
            event
            for event in reasoning_events
            if event.type == "response.reasoning_summary_part.done"
        )
        item_done = next(
            event
            for event in reasoning_events
            if event.type == "response.output_item.done"
            and event.item.type == "reasoning"
        )
        self.assertEqual(part_done.status, "incomplete")
        self.assertEqual(item_done.item.status, "incomplete")
        self.assertEqual(reasoning_events[-1].response.status, "incomplete")

        phase_harness = self.harness(
            FakeRuntime(Plan([[1], [2], [3]], reason="length"))
        )
        with self.openai_client(phase_harness) as client:
            phase_events = list(
                client.responses.create(
                    model="test-model",
                    input="hello",
                    temperature=0,
                    stream=True,
                    store=False,
                    reasoning={"effort": "xhigh", "summary": "auto"},
                )
            )
        self.assertEqual(
            [(item.type, item.status) for item in phase_events[-1].response.output],
            [("reasoning", "completed"), ("message", "incomplete")],
        )

    def test_openai_sdk_parses_function_call_arguments_done(self):
        harness = self.harness(FakeRuntime(Plan([[5]])))
        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        }
        with self.openai_client(harness) as client:
            events = list(
                client.responses.create(
                    model="test-model",
                    input="weather",
                    temperature=0,
                    stream=True,
                    store=False,
                    reasoning={"effort": "none"},
                    tools=[tool],
                )
            )
        event_types = [event.type for event in events]
        self.assertEqual(event_types[:2], ["response.created", "response.in_progress"])
        self.assertEqual(event_types[-1], "response.completed")
        self.assertLess(
            event_types.index("response.function_call_arguments.delta"),
            event_types.index("response.function_call_arguments.done"),
        )
        arguments_done = next(
            event
            for event in events
            if event.type == "response.function_call_arguments.done"
        )
        call_done = next(
            event.item
            for event in events
            if event.type == "response.output_item.done"
            and event.item.type == "function_call"
        )
        self.assertEqual(
            type(arguments_done).__name__, "ResponseFunctionCallArgumentsDoneEvent"
        )
        self.assertEqual(
            (
                arguments_done.item_id,
                arguments_done.output_index,
                arguments_done.name,
                arguments_done.arguments,
            ),
            (call_done.id, 0, "weather", '{"city":"Paris"}'),
        )
        self.assertEqual(events[-1].response.status, "completed")

        # A value outside the tool's schema reads back as the model wrote it.
        outside_harness = self.harness(FakeRuntime(Plan([[28]])))
        with self.openai_client(outside_harness) as client:
            outside = list(
                client.responses.create(
                    model="test-model",
                    input="weather",
                    temperature=0,
                    stream=True,
                    store=False,
                    reasoning={"effort": "none"},
                    tools=[tool],
                )
            )[-1]
        self.assertEqual(type(outside).__name__, "ResponseCompletedEvent")
        self.assertEqual(outside.response.output[0].arguments, '{"city":"3"}')

    def test_responses_tool_history_named_choice_and_output(self):
        runtime = FakeRuntime(Plan([[5]]))
        harness = self.harness(runtime)
        history = [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "weather"}],
                "phase": "final_answer",
            },
            {
                "type": "reasoning",
                "id": "rs_old",
                "summary": [{"type": "summary_text", "text": "Use weather."}],
                "encrypted_content": None,
            },
            {
                "type": "function_call",
                "id": "fc_old",
                "call_id": "call_old",
                "name": "weather",
                "arguments": '{"city":"Rome"}',
                "status": "completed",
            },
            {
                "type": "function_call_output",
                "call_id": "call_old",
                "output": [{"type": "input_text", "text": "sunny"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "again"}],
            },
        ]
        tools = [
            {
                "type": "function",
                "name": "weather",
                "description": "Get weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
                "strict": True,
            },
            {"type": "function", "name": "time", "parameters": {}},
        ]
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                input=history,
                tools=tools,
                tool_choice={"type": "function", "name": "weather"},
                parallel_tool_calls=False,
                reasoning={"effort": "none"},
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertFalse(response["end_turn"])
        self.assertFalse(response["parallel_tool_calls"])
        call = response["output"][-1]
        self.assertEqual(call["type"], "function_call")
        self.assertTrue(call["id"].startswith("fc_"))
        self.assertTrue(call["call_id"].startswith("call_"))
        self.assertEqual(
            (call["name"], call["arguments"]),
            ("weather", '{"city":"Paris"}'),
        )
        rendered, kwargs = harness.tokenizer.templates[-1]
        self.assertEqual(rendered[0], {"role": "user", "content": "weather"})
        self.assertEqual(
            [tool["function"]["name"] for tool in kwargs["tools"]], ["weather", "time"]
        )
        self.assertEqual(rendered[1]["reasoning_content"], "Use weather.")
        self.assertEqual(rendered[2]["tool_call_id"], "call_old")
        self.assertEqual(rendered[2]["content"], "sunny")
        self.assertEqual(kwargs["tools"][0]["function"]["name"], "weather")
        self.assertTrue(kwargs["tools"][0]["function"]["strict"])

    def test_responses_accepts_shorthand_messages_and_retained_history(self):
        harness = self.harness(FakeRuntime())
        with self.openai_client(harness) as client:
            first = client.responses.create(
                model="test-model",
                input=[{"role": "user", "content": "hello"}],
                reasoning={"effort": "none"},
            )
            second = client.responses.create(
                model="test-model",
                previous_response_id=first.id,
                input=[
                    {
                        "role": "user",
                        "content": [{"type": "input_text", "text": "again"}],
                    }
                ],
                reasoning={"effort": "none"},
            )
        self.assertEqual((first.status, second.status), ("completed", "completed"))
        messages, _ = harness.tokenizer.templates[-1]
        self.assertEqual(
            [(item["role"], item["content"]) for item in messages],
            [("user", "hello"), ("assistant", "plain answer\n"), ("user", "again")],
        )

    def test_responses_rejects_hosted_tools_without_native_work(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        for tool in (
            {"type": "web_search"},
            {"type": "web_search", "external_web_access": False},
            {"type": "web_search", "external_web_access": True},
            {"type": "web_search_preview"},
            {"type": "file_search"},
        ):
            for stream in (False, True):
                with self.subTest(tool=tool, stream=stream):
                    status, _, payload = harness.request(
                        "POST",
                        "/v1/responses",
                        self.responses_body(tools=[tool], stream=stream),
                    )
                    self.assertEqual(status, 400, payload)
                    self.assertEqual(
                        json.loads(payload)["error"]["code"], "invalid_request_error"
                    )
        self.assertEqual(runtime.requests, [])
        self.assertEqual(harness.tokenizer.templates, [])

    def test_responses_supports_namespaces(self):
        tools = [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Run a command",
                "parameters": {
                    "type": "object",
                    "properties": {"cmd": {"type": "string"}},
                    "required": ["cmd"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "namespace",
                "name": "multi_agent_v1",
                "tools": [
                    {
                        "type": "function",
                        "name": "spawn_agent",
                        "parameters": {
                            "type": "object",
                            "properties": {"message": {"type": "string"}},
                            "required": ["message"],
                        },
                    }
                ],
            },
        ]
        runtime = FakeRuntime(Plan([[1]]))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                tools=tools,
                tool_choice="auto",
                reasoning={"effort": "none"},
            ),
        )
        self.assertEqual(status, 200, payload)
        _, template = harness.tokenizer.templates[-1]
        self.assertEqual(
            [tool["function"]["name"] for tool in template["tools"]],
            ["exec_command", "multi_agent_v1__spawn_agent"],
        )

        before = len(runtime.requests)
        named = dict(self.responses_body())
        named["tools"] = tools
        named["tool_choice"] = {"type": "web_search"}
        status, _, payload = harness.request("POST", "/v1/responses", named)
        self.assertEqual(status, 400, payload)

        namespace_runtime = FakeRuntime(Plan([[11]]), Plan([[4]]))
        namespace_harness = self.harness(namespace_runtime)
        namespace_body = self.responses_body(
            stream=True,
            tools=tools,
            tool_choice="auto",
            reasoning={"effort": "none"},
        )
        status, _, payload = namespace_harness.request(
            "POST", "/v1/responses", namespace_body
        )
        self.assertEqual(status, 200, payload)
        events = self.response_events(payload)
        call = next(
            event["item"]
            for event in events
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "function_call"
        )
        self.assertEqual(
            (call["namespace"], call["name"], call["arguments"]),
            ("multi_agent_v1", "spawn_agent", '{"message":"inspect"}'),
        )
        followup = dict(namespace_body)
        followup["stream"] = False
        followup["input"] = [
            *namespace_body["input"],
            call,
            {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": "done",
            },
        ]
        status, _, payload = namespace_harness.request(
            "POST", "/v1/responses", followup
        )
        self.assertEqual(status, 200, payload)
        rendered, _ = namespace_harness.tokenizer.templates[-1]
        self.assertEqual(
            rendered[-2]["tool_calls"][0]["function"]["name"],
            "multi_agent_v1__spawn_agent",
        )
        self.assertEqual(rendered[-1]["content"], "done")
        self.assertEqual(len(runtime.requests), before)

        bad = dict(self.responses_body())
        bad["tools"] = [{"type": "computer_use_preview"}]
        status, _, payload = harness.request("POST", "/v1/responses", bad)
        self.assertEqual(status, 400, payload)

    def test_responses_shortens_long_namespace_aliases_without_collisions(self):
        namespace = "n" * 64
        first_name = "same_prefix_" + "a" * 51
        second_name = "same_prefix_" + "a" * 50 + "b"
        tools = [
            {
                "type": "namespace",
                "name": namespace,
                "tools": [
                    {"type": "function", "name": first_name, "parameters": {}},
                    {"type": "function", "name": second_name, "parameters": {}},
                ],
            }
        ]
        body = self.responses_body(
            tools=tools,
            tool_choice={
                "type": "function",
                "namespace": namespace,
                "name": first_name,
            },
        )
        translated, namespaces = api_shapes.responses_to_chat_body(body, body["input"])
        aliases = [tool["function"]["name"] for tool in translated["tools"]]
        self.assertEqual([len(alias) for alias in aliases], [64, 64])
        self.assertNotEqual(aliases[0], aliases[1])
        self.assertEqual(
            translated["tool_choice"],
            {"type": "function", "function": {"name": aliases[0]}},
        )
        self.assertEqual(namespaces[aliases[0]], (namespace, first_name))
        self.assertEqual(_namespace_alias(namespace, first_name), aliases[0])

    def test_responses_streaming_tool_calls(self):
        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                "required": ["city"],
            },
        }
        harness = self.harness(FakeRuntime(Plan([[5]]), Plan([[28]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                tools=[tool],
                reasoning={"effort": "none"},
            ),
        )
        self.assertEqual(status, 200)
        events = self.response_events(payload)
        kinds = [event["type"] for event in events]
        self.assertEqual(kinds[:2], ["response.created", "response.in_progress"])
        self.assertEqual(kinds[-1], "response.completed")
        added_index, added_output_index, added = next(
            (index, event["output_index"], event["item"])
            for index, event in enumerate(events)
            if event["type"] == "response.output_item.added"
            and event["item"]["type"] == "function_call"
        )
        delta_indexes = [
            index
            for index, event in enumerate(events)
            if event["type"] == "response.function_call_arguments.delta"
        ]
        arguments_done_index, arguments_done = next(
            (index, event)
            for index, event in enumerate(events)
            if event["type"] == "response.function_call_arguments.done"
        )
        item_done_index, done = next(
            (index, event["item"])
            for index, event in enumerate(events)
            if event["type"] == "response.output_item.done"
            and event["item"]["type"] == "function_call"
        )
        self.assertEqual(added["arguments"], "")
        self.assertEqual(
            (done["name"], done["arguments"]),
            ("weather", '{"city":"Paris"}'),
        )
        self.assertEqual(
            "".join(events[index]["delta"] for index in delta_indexes),
            done["arguments"],
        )
        self.assertEqual(
            (
                arguments_done["item_id"],
                arguments_done["output_index"],
                arguments_done["name"],
                arguments_done["arguments"],
            ),
            (
                done["id"],
                added_output_index,
                done["name"],
                done["arguments"],
            ),
        )
        self.assertEqual(added["id"], done["id"])
        self.assertTrue(added_index < delta_indexes[0] < arguments_done_index)
        self.assertLess(arguments_done_index, item_done_index)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertNotIn("<tool_call>", payload.decode())
        self.assertEqual(
            [item["type"] for item in events[-1]["response"]["output"]],
            ["function_call"],
        )
        self.assertEqual(
            [event["sequence_number"] for event in events], list(range(len(events)))
        )

        # A value outside the tool's enum comes back as written.
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                tools=[tool],
                reasoning={"effort": "none"},
            ),
        )
        self.assertEqual(status, 200)
        events = self.response_events(payload)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual(
            [item["arguments"] for item in events[-1]["response"]["output"]],
            ['{"city":"3"}'],
        )
        self.assertNotIn("<tool_call>", payload.decode())

    def test_responses_output_items_carry_distinct_ids(self):
        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "enum": ["Paris"]}},
                "required": ["city"],
            },
        }
        # Text, a tool call, then more text.
        harness = self.harness(FakeRuntime(Plan([[4, 5, 4]]), Plan([[1, 2, 3, 5]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                stream=True,
                tools=[tool],
                reasoning={"effort": "none"},
            ),
        )
        self.assertEqual(status, 200)
        events = self.response_events(payload)
        response = events[-1]["response"]
        public_id = response["id"].removeprefix("resp_")
        ids = [item["id"] for item in response["output"]]
        self.assertEqual(
            ids, [f"msg_{public_id}_0", f"fc_{public_id}_1", f"msg_{public_id}_2"]
        )
        ids_by_index = {}
        for event in events:
            if "output_index" in event:
                item_id = event["item"]["id"] if "item" in event else event["item_id"]
                ids_by_index.setdefault(event["output_index"], set()).add(item_id)
        self.assertEqual(
            ids_by_index, {index: {item_id} for index, item_id in enumerate(ids)}
        )
        status, _, stored = harness.request("GET", f"/v1/responses/{response['id']}")
        self.assertEqual(status, 200)
        self.assertEqual([item["id"] for item in json.loads(stored)["output"]], ids)

        status, _, payload = harness.request(
            "POST", "/v1/responses", self.responses_body(tools=[tool])
        )
        self.assertEqual(status, 200)
        response = json.loads(payload)
        public_id = response["id"].removeprefix("resp_")
        self.assertEqual(
            [item["id"] for item in response["output"]],
            [f"rs_{public_id}_0", f"msg_{public_id}_1", f"fc_{public_id}_2"],
        )

    def test_responses_structured_text_uses_decode_constraint(self):
        schema = {
            "type": "object",
            "properties": {"x": {"type": "integer"}},
            "required": ["x"],
            "additionalProperties": False,
        }
        factory = FakeConstraintFactory()
        harness = self.harness(FakeRuntime(Plan([[10]])), constraint_factory=factory)
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                reasoning={"effort": "none"},
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "answer",
                        "schema": schema,
                        "strict": True,
                    }
                },
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(response["output"][0]["content"][0]["text"], '{"x":3}')
        self.assertEqual(response["text"]["format"]["schema"], schema)
        self.assertIn("%json", factory.grammars[0])

    def test_responses_rejects_unsupported_features_before_inference(self):
        runtime = FakeRuntime()
        harness = self.harness(runtime)
        cases = (
            ({"store": "yes"}, "store must be a boolean"),
            ({"previous_response_id": ""}, "previous_response_id"),
            ({"conversation": "conv_old"}, "conversation"),
            ({"background": True}, "background"),
            (
                {"text": {"format": {"type": "json_schema"}}},
                "response_format.json_schema.schema is required",
            ),
            ({"tools": [{"type": "custom", "name": "shell"}]}, "only function"),
            (
                {
                    "input": [
                        {
                            "type": "message",
                            "role": "user",
                            "content": [{"type": "input_image", "image_url": "x"}],
                        }
                    ]
                },
                "only data: image URLs",
            ),
        )
        for extra, message in cases:
            with self.subTest(extra=extra):
                status, _, payload = harness.request(
                    "POST", "/v1/responses", self.responses_body(**extra)
                )
                self.assertEqual(status, 400)
                self.assertIn(message, json.loads(payload)["error"]["message"])
        self.assertEqual(runtime.requests, [])

    def test_responses_store_retrieve_delete_and_store_false(self):
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime)
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(previous_response_id="resp_missing"),
        )
        missing_parent = {
            "message": "previous response not found",
            "type": "invalid_request_error",
            "param": None,
            "code": "previous_response_not_found",
        }
        self.assertEqual((status, json.loads(payload)["error"]), (404, missing_parent))
        self.assertEqual(runtime.requests, [])

        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(reasoning={"effort": "none"}),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertIs(response["store"], True)
        response_id = response["id"]

        status, _, payload = harness.request(
            "GET", f"/v1/responses/{response_id}?include=reasoning.encrypted_content"
        )
        self.assertEqual((status, json.loads(payload)), (200, response))
        status, _, payload = harness.request("GET", "/status")
        store_status = json.loads(payload)["response_store"]
        self.assertEqual(store_status["entries"], 1)
        self.assertLessEqual(store_status["bytes"], store_status["budget_bytes"])

        status, _, payload = harness.request("DELETE", f"/v1/responses/{response_id}")
        self.assertEqual(
            (status, json.loads(payload)),
            (200, {"id": response_id, "object": "response", "deleted": True}),
        )
        status, _, payload = harness.request("GET", f"/v1/responses/{response_id}")
        self.assertEqual(
            (status, json.loads(payload)["error"]["code"]), (404, "not_found_error")
        )
        status, _, payload = harness.request("DELETE", f"/v1/responses/{response_id}")
        self.assertEqual(
            (status, json.loads(payload)["error"]["code"]), (404, "not_found_error")
        )
        submitted = len(runtime.requests)
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(previous_response_id=response_id),
        )
        self.assertEqual((status, json.loads(payload)["error"]), (404, missing_parent))
        self.assertEqual(len(runtime.requests), submitted)

        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(store=False, reasoning={"effort": "none"}),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertIs(response["store"], False)
        status, _, _ = harness.request("GET", f"/v1/responses/{response['id']}")
        self.assertEqual(status, 404)

    def test_response_store_is_strictly_byte_bounded_lru(self):
        self.enterContext(
            mock.patch.object(request_frontend.ResponseStore, "BUDGET_BYTES", 2048)
        )
        store = request_frontend.ResponseStore()
        for index in range(10):
            response = {
                "id": f"resp_{index}",
                "object": "response",
                "output": [{"type": "message", "text": "x" * 128}],
            }
            self.assertTrue(store.put(response, [{"text": "y" * 128}]))
        stats = store.stats()
        self.assertLessEqual(stats["bytes"], stats["budget_bytes"])
        self.assertGreater(stats["evictions"], 0)
        self.assertIsNone(store.get("resp_0"))
        self.assertIsNotNone(store.get("resp_9"))
        with mock.patch.object(request_frontend.ResponseStore, "BUDGET_BYTES", 64):
            self.assertFalse(
                request_frontend.ResponseStore().put(
                    {"id": "resp_large", "text": "x" * 128}, []
                )
            )

    def test_response_store_concurrent_churn_remains_bounded(self):
        self.enterContext(
            mock.patch.object(request_frontend.ResponseStore, "BUDGET_BYTES", 8192)
        )
        store = request_frontend.ResponseStore()
        errors = []

        def churn(shard):
            try:
                for index in range(100):
                    response_id = f"resp_{shard}_{index}"
                    self.assertTrue(
                        store.put(
                            {"id": response_id, "text": "x" * 128},
                            [{"shard": shard, "index": index}],
                        )
                    )
                    store.get(response_id)
                    if index % 3 == 0:
                        store.delete(response_id)
            except Exception as error:
                errors.append(error)

        threads = [threading.Thread(target=churn, args=(shard,)) for shard in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(5)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])
        stats = store.stats()
        self.assertLessEqual(stats["bytes"], stats["budget_bytes"])
        self.assertGreater(stats["evictions"], 0)

    def test_previous_response_replays_history_but_not_old_instructions(self):
        tokenizer = FakeTokenizer()
        runtime = FakeRuntime(Plan([[4]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=tokenizer)
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                instructions="old instruction",
                reasoning={"effort": "none"},
            ),
        )
        first = json.loads(payload)
        self.assertEqual(status, 200)

        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                input="follow up",
                instructions="new instruction",
                previous_response_id=first["id"],
                store=False,
                reasoning={"effort": "none"},
            ),
        )
        second = json.loads(payload)
        self.assertEqual(status, 200)
        self.assertEqual(second["previous_response_id"], first["id"])
        rendered, _ = tokenizer.templates[-1]
        self.assertEqual(
            rendered,
            [
                {"role": "system", "content": "new instruction"},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "plain answer\n"},
                {"role": "user", "content": "follow up"},
            ],
        )

    def test_responses_system_items_keep_their_input_position(self):
        messages = normalize_responses_input(
            "Be concise.",
            [
                {"type": "message", "role": "user", "content": "hello"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "hi"}],
                },
                {
                    "type": "message",
                    "role": "developer",
                    "content": "Answer in French.",
                },
                {"type": "message", "role": "user", "content": "again"},
            ],
        )
        self.assertEqual(
            messages,
            [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "system", "content": "Answer in French."},
                {"role": "user", "content": "again"},
            ],
        )

    def test_streaming_response_is_stored_only_at_terminal_event(self):
        harness = self.harness(FakeRuntime(Plan([[4]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(stream=True, reasoning={"effort": "none"}),
        )
        self.assertEqual(status, 200)
        events = self.response_events(payload)
        terminal = events[-1]["response"]
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertIs(terminal["store"], True)
        status, _, payload = harness.request("GET", f"/v1/responses/{terminal['id']}")
        self.assertEqual((status, json.loads(payload)), (200, terminal))

    def test_previous_response_preserves_function_call_and_output(self):
        tokenizer = FakeTokenizer()
        runtime = FakeRuntime(Plan([[5]]), Plan([[4]]))
        harness = self.harness(runtime, tokenizer=tokenizer)
        tools = [
            {
                "type": "function",
                "name": "weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            }
        ]
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                tools=tools,
                reasoning={"effort": "none"},
            ),
        )
        first = json.loads(payload)
        self.assertEqual(status, 200)
        call = next(item for item in first["output"] if item["type"] == "function_call")
        status, _, _ = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                previous_response_id=first["id"],
                tools=tools,
                input=[
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": "sunny",
                    }
                ],
                store=False,
                reasoning={"effort": "none"},
            ),
        )
        self.assertEqual(status, 200)
        rendered, _ = tokenizer.templates[-1]
        self.assertEqual(rendered[-2]["role"], "assistant")
        self.assertEqual(
            rendered[-2]["tool_calls"][0]["function"],
            {"name": "weather", "arguments": {"city": "Paris"}},
        )
        self.assertEqual(
            rendered[-1],
            {"role": "tool", "tool_call_id": call["call_id"], "content": "sunny"},
        )

    def test_pool_response_lookup_spans_residents(self):
        primary = self.harness(FakeRuntime(Plan([[4]])), model="gen-a")
        secondary = self.harness(FakeRuntime(Plan([[4]])), model="gen-b")
        primary.server.host = self._pool(primary.app, secondary.app)
        status, _, payload = primary.request(
            "POST",
            "/v1/responses",
            self.responses_body(model="gen-b", reasoning={"effort": "none"}),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        # The record lives on resident B's store; GET and DELETE find it
        # through the pool, and no model name is needed to resolve it.
        status, _, stored = primary.request(
            "GET", f"/v1/responses/{response['id']}"
        )
        self.assertEqual((status, json.loads(stored)), (200, response))
        status, _, payload = primary.request(
            "DELETE", f"/v1/responses/{response['id']}"
        )
        self.assertEqual(status, 200)
        self.assertEqual(
            json.loads(payload),
            {"id": response["id"], "object": "response", "deleted": True},
        )
        status, _, _ = primary.request("GET", f"/v1/responses/{response['id']}")
        self.assertEqual(status, 404)

    def test_pool_previous_response_id_spans_residents(self):
        primary = self.harness(FakeRuntime(Plan([[4]])), model="gen-a")
        secondary = self.harness(FakeRuntime(Plan([[4]])), model="gen-b")
        primary.server.host = self._pool(primary.app, secondary.app)
        status, _, payload = primary.request(
            "POST",
            "/v1/responses",
            self.responses_body(model="gen-b", reasoning={"effort": "none"}),
        )
        first = json.loads(payload)
        self.assertEqual(status, 200, payload)
        # The follow-up names no model: it lands on the default resident but
        # still resumes B's conversation through the pool-wide lookup.
        status, _, payload = primary.request(
            "POST",
            "/v1/responses",
            {
                "input": "again",
                "previous_response_id": first["id"],
                "reasoning": {"effort": "none"},
            },
        )
        second = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(second["previous_response_id"], first["id"])
        rendered, _ = primary.tokenizer.templates[-1]
        self.assertEqual(
            [(message["role"], message["content"]) for message in rendered],
            [
                ("user", "hello"),
                ("assistant", "plain answer\n"),
                ("user", "again"),
            ],
        )

    def test_pool_models_retrieve_uses_the_union(self):
        primary = self.harness(FakeRuntime(), model="gen-a")
        secondary = self.harness(FakeRuntime(), model="gen-b")
        primary.server.host = self._pool(primary.app, secondary.app)
        status, _, payload = primary.request("GET", "/v1/models/gen-b")
        model = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual((model["id"], model["object"]), ("gen-b", "model"))
        self.assertIn("created", model)
        self.assertIn("owned_by", model)
        status, _, payload = primary.request("GET", "/v1/models/missing")
        self.assertEqual(status, 404)
        error = json.loads(payload)["error"]
        self.assertEqual(
            (error["type"], error["param"], error["code"]),
            ("invalid_request_error", None, "model_not_found"),
        )

    def test_error_envelope_carries_openai_types_and_param(self):
        harness = self.harness(FakeRuntime(), api_key="secret")
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body()
        )
        error = json.loads(payload)["error"]
        self.assertEqual(status, 401)
        self.assertEqual(
            (error["type"], error["param"], error["code"]),
            ("authentication_error", None, "authentication_error"),
        )

        harness = self.harness(FakeRuntime(Plan([[4]]), Plan([[4]])))
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(n=2)
        )
        # n > 1 expands into one choice per sibling lane.
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(json.loads(payload)["choices"]), 2)
        status, _, payload = harness.request(
            "POST", "/v1/chat/completions", self.body(logprobs=True)
        )
        self.assertEqual(status, 400)
        self.assertIn("logprobs", json.loads(payload)["error"]["message"])
        status, _, payload = harness.request(
            "POST", "/v1/embeddings", {"model": "test-model", "input": "x"}
        )
        error = json.loads(payload)["error"]
        self.assertEqual(status, 404)
        self.assertEqual(error["code"], "model_not_found")

        with mock.patch.object(
            harness.backend,
            "refusal",
            return_value=api_errors.APIError(503, "full", "frontend_overloaded"),
        ):
            status, _, payload = harness.request(
                "POST", "/v1/chat/completions", self.body()
            )
        self.assertEqual(status, 503)
        self.assertEqual(
            json.loads(payload)["error"]["type"], "service_unavailable"
        )

    def test_metadata_echoes_in_chat_and_responses(self):
        harness = self.harness(FakeRuntime(Plan([[4]]), Plan([[4]])))
        body = self.body(metadata={"turn": "one"}, reasoning_effort="none")
        status, _, payload = harness.request("POST", "/v1/chat/completions", body)
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["metadata"], {"turn": "one"})
        self.assertIsNone(response["choices"][0]["logprobs"])
        self.assertIsNone(response["choices"][0]["message"]["refusal"])

        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                metadata={"turn": "two"}, reasoning={"effort": "none"}
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["metadata"], {"turn": "two"})
        status, _, stored = harness.request(
            "GET", f"/v1/responses/{response['id']}"
        )
        self.assertEqual(json.loads(stored)["metadata"], {"turn": "two"})

        for bad in ("yes", {"k": 1}, {str(i): "v" for i in range(17)}):
            status, _, _ = harness.request(
                "POST",
                "/v1/responses",
                self.responses_body(metadata=bad),
            )
            self.assertEqual(status, 400, bad)

    def test_responses_echoes_request_fields(self):
        tool = {
            "type": "function",
            "name": "weather",
            "parameters": {"type": "object", "properties": {}},
        }
        harness = self.harness(FakeRuntime(Plan([[4]])))
        status, _, payload = harness.request(
            "POST",
            "/v1/responses",
            self.responses_body(
                instructions="Be concise.",
                tools=[tool],
                tool_choice="auto",
                reasoning={"effort": "none"},
                max_output_tokens=8,
            ),
        )
        response = json.loads(payload)
        self.assertEqual(status, 200, payload)
        self.assertEqual(response["tools"], [tool])
        self.assertEqual(response["tool_choice"], "auto")
        self.assertEqual(response["truncation"], "disabled")
        self.assertEqual(response["instructions"], "Be concise.")
        self.assertEqual(response["reasoning"], {"effort": "none"})
        self.assertEqual(response["max_output_tokens"], 8)
        self.assertIsNone(response["top_logprobs"])
        self.assertEqual(
            (response["temperature"], response["top_p"]), (0, 0.95)
        )


class MessageNormalizationTest(unittest.TestCase):
    def test_unfinished_tool_call_arguments_stay_history_text(self):
        # A tool call cut short by the client's output limit comes back as
        # history. The model must see the text it produced; rejecting the
        # request would leave the agent unable to continue at all.
        truncated = '{"command": "cat <<EOF > archive/batch4.jsonl\\n{\\"id\\": 1'
        messages = api_shapes.normalize_messages(
            [
                {"role": "user", "content": "save it"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "shell", "arguments": truncated},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "interrupted"},
                {"role": "user", "content": "continue"},
            ],
            vision=True,
            deadline=FOREVER,
        )
        call = messages[1]["tool_calls"][0]["function"]
        self.assertEqual(call["name"], "shell")
        self.assertEqual(call["arguments"], truncated)
        # Some providers send a call without arguments as "".
        for arguments, expected in (('{"a": 1}', {"a": 1}), ("", {}), (" \n", {})):
            with self.subTest(arguments=arguments):
                complete = api_shapes.normalize_messages(
                    [
                        {"role": "user", "content": "x"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "shell",
                                        "arguments": arguments,
                                    },
                                }
                            ],
                        },
                    ],
                    vision=True,
                    deadline=FOREVER,
                )
                self.assertEqual(
                    complete[1]["tool_calls"][0]["function"]["arguments"], expected
                )
        for malformed in ('{"x": 1,}', '{"x": NaN}', "not json", '"abc"', "[1]", "5"):
            with self.subTest(arguments=malformed), self.assertRaises(api.APIError):
                api_shapes.normalize_messages(
                    [
                        {"role": "user", "content": "x"},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "shell",
                                        "arguments": malformed,
                                    },
                                }
                            ],
                        },
                    ],
                    vision=True,
                    deadline=FOREVER,
                )
        with self.assertRaises(api.APIError):
            api_shapes.normalize_messages(
                [
                    {"role": "user", "content": "x"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "type": "function",
                                "function": {"name": "shell", "arguments": ["list"]},
                            }
                        ],
                    },
                ],
                vision=True,
                deadline=FOREVER,
            )

    def test_volatile_system_fields_move_to_the_message_end(self):
        content = (
            "You are an agent.\n"
            "Working directory: /repo\n"
            "Rules: be brief.\n"
            "<env>\nos: darwin\n</env>\n"
            "More rules."
        )
        messages = [
            {"role": "system", "content": content},
            {"role": "user", "content": "hi"},
        ]
        moved = request_frontend.move_volatile_system_fields(messages)
        self.assertIs(moved[1], messages[1])
        self.assertEqual(
            moved[0]["content"],
            "You are an agent.\n"
            "Rules: be brief.\n"
            "More rules.\n"
            "Working directory: /repo\n"
            "<env>\nos: darwin\n</env>",
        )

    def test_prompt_normalization_is_conservative_and_toggleable(self):
        stable = "You are an agent.\nRules: be brief."
        for messages in (
            [{"role": "system", "content": stable}, {"role": "user", "content": "x"}],
            [{"role": "user", "content": "x"}],
            [
                {
                    "role": "system",
                    "content": "Code:\n```python\ndate: today\n```\nDone.",
                },
                {"role": "user", "content": "x"},
            ],
        ):
            with self.subTest(messages=messages):
                self.assertIs(
                    request_frontend.move_volatile_system_fields(messages), messages
                )
        volatile = [
            {"role": "system", "content": "Working directory: /repo\nBe brief."},
            {"role": "user", "content": "x"},
        ]
        with mock.patch.dict(
            os.environ, {"RICHENGINE_NO_PROMPT_NORMALIZE": "1"}
        ):
            self.assertIs(
                request_frontend.move_volatile_system_fields(volatile), volatile
            )


class WebFetchEndpointTest(unittest.TestCase):
    """POST /v1/tools/fetch serves the chat page's web_fetch tool; it runs
    beside generation like the disk and model control endpoints."""

    def setUp(self):
        self.harness = Harness(FakeRuntime())
        self.addCleanup(self.harness.close)

    def test_fetch_returns_the_result(self):
        harness = self.harness
        result = {"url": "https://example.com/", "status": 200, "text": "hi"}
        with mock.patch.object(webfetch, "fetch", return_value=result) as fetch:
            status, _, payload = harness.request(
                "POST", "/v1/tools/fetch", {"url": "https://example.com/"}
            )
        fetch.assert_called_once_with("https://example.com/")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), result)

    def test_fetch_rejects_a_missing_url(self):
        status, _, payload = self.harness.request("POST", "/v1/tools/fetch", {})
        self.assertEqual(status, 400)
        self.assertIn("url", json.loads(payload)["error"]["message"])

    def test_fetch_refuses_local_addresses(self):
        status, _, payload = self.harness.request(
            "POST", "/v1/tools/fetch", {"url": "http://127.0.0.1:9/internal"}
        )
        self.assertEqual(status, 422)
        self.assertEqual(json.loads(payload)["error"]["code"], "unsupported")


class CorpusEndpointTest(unittest.TestCase):
    """POST /v1/corpus pushes token streams into the engine's
    cross-request n-gram corpus — workspace files and, with
    emit_variants, their diff-prefixed and JSON-escaped copies."""

    def setUp(self):
        self.runtime = FakeRuntime()
        self.harness = Harness(self.runtime)
        self.addCleanup(self.harness.close)

    def test_corpus_pushes_the_tokenized_text(self):
        status, _, payload = self.harness.request(
            "POST", "/v1/corpus", {"text": "def f(): pass\n"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(self.runtime.corpus_docs), 1)
        self.assertEqual(json.loads(payload)["pushed"], [2])

    def test_corpus_emit_variants_pushes_three_documents(self):
        status, _, payload = self.harness.request(
            "POST", "/v1/corpus", {"text": "line\n", "emit_variants": True}
        )
        self.assertEqual(status, 200)
        self.assertEqual(len(self.runtime.corpus_docs), 3)
        self.assertEqual(json.loads(payload)["pushed"], [2, 2, 2])

    def test_corpus_rejects_a_missing_text(self):
        status, _, payload = self.harness.request("POST", "/v1/corpus", {})
        self.assertEqual(status, 400)
        self.assertIn("text", json.loads(payload)["error"]["message"])
        self.assertEqual(self.runtime.corpus_docs, [])


class WebSearchEndpointTest(unittest.TestCase):
    """POST /v1/tools/search backs the chat page's web_search tool."""

    def setUp(self):
        self.harness = Harness(FakeRuntime())
        self.addCleanup(self.harness.close)

    def test_search_returns_the_result(self):
        result = {
            "provider": "bing",
            "results": [{"title": "T", "url": "u", "snippet": "s"}],
        }
        with mock.patch.object(websearch, "search", return_value=result) as search:
            status, _, payload = self.harness.request(
                "POST",
                "/v1/tools/search",
                {"query": "apple silicon", "provider": "bing"},
            )
        search.assert_called_once_with(
            "apple silicon", provider="bing", api_key="", instance="", count=8
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), result)

    def test_search_rejects_a_missing_query(self):
        status, _, payload = self.harness.request("POST", "/v1/tools/search", {})
        self.assertEqual(status, 400)
        self.assertIn("query", json.loads(payload)["error"]["message"])

    def test_search_rejects_an_unknown_provider(self):
        status, _, _payload = self.harness.request(
            "POST", "/v1/tools/search", {"query": "q", "provider": "altavista"}
        )
        self.assertEqual(status, 400)


class DiskGcEndpointTest(unittest.TestCase):
    """POST /v1/disk/gc: the plan scan is read-only; apply deletes behind
    the confirmation guard, like wipe and dedupe."""

    def setUp(self):
        self.harness = Harness(FakeRuntime())
        self.addCleanup(self.harness.close)

    def test_plan_returns_the_plan_shape(self):
        plan = {
            "cache_dir": "/cache",
            "repos": 3,
            "live_revisions": 2,
            "preserved": 5,
            "dead_repos": ["owner/dead"],
            "dead_revisions": ["a" * 40],
            "incomplete": ["/cache/x.incomplete"],
            "shared_blobs": {"/cache/blobs/ab": 100},
            "owned_blobs": {"/models/.blobs/cd": 200},
            "packed_cache": {"/packed/entry": 300},
        }
        with mock.patch.object(
            server_disk, "gc_plan", return_value=plan
        ) as gc_plan:
            status, _, payload = self.harness.request(
                "POST", "/v1/disk/gc", {"apply": False}
            )
        gc_plan.assert_called_once()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload), plan)

    def test_plan_is_the_default_without_apply(self):
        with mock.patch.object(
            server_disk, "gc_plan", return_value={}
        ) as gc_plan:
            status, _, _payload = self.harness.request("POST", "/v1/disk/gc", {})
        gc_plan.assert_called_once()
        self.assertEqual(status, 200)

    def test_apply_requires_confirmation(self):
        with mock.patch.object(server_disk, "gc_apply") as gc_apply:
            for body in ({"apply": True}, {"apply": True, "confirm": False}):
                with self.subTest(body=body):
                    status, _, payload = self.harness.request(
                        "POST", "/v1/disk/gc", body
                    )
                    self.assertEqual(status, 400)
                    self.assertEqual(
                        json.loads(payload)["error"]["code"],
                        "confirmation_required",
                    )
        gc_apply.assert_not_called()

    def test_apply_collects_and_reports_freed_bytes(self):
        result = {"freed": 600, "detail": {"owned_blobs": 600}}
        with mock.patch.object(
            server_disk, "gc_apply", return_value=result
        ) as gc_apply:
            status, _, payload = self.harness.request(
                "POST", "/v1/disk/gc", {"apply": True, "confirm": True}
            )
        gc_apply.assert_called_once()
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["freed"], 600)

    def test_apply_refuses_while_an_install_runs(self):
        installer = mock.Mock()
        installer.status.return_value = {"running": True}
        self.harness.server.installer = installer
        with mock.patch.object(server_disk, "gc_apply") as gc_apply:
            status, _, payload = self.harness.request(
                "POST", "/v1/disk/gc", {"apply": True, "confirm": True}
            )
        self.assertEqual(status, 409)
        self.assertEqual(json.loads(payload)["error"]["code"], "engine_busy")
        gc_apply.assert_not_called()

    def test_apply_must_be_a_boolean(self):
        status, _, payload = self.harness.request(
            "POST", "/v1/disk/gc", {"apply": "yes"}
        )
        self.assertEqual(status, 400)
        self.assertIn("apply", json.loads(payload)["error"]["message"])


class DiskGcTest(unittest.TestCase):
    """disk.gc_plan/gc_apply against a synthetic store: orphaned owned
    blobs and packed-cache entries are planned, then freed."""

    def fixture(self, temporary):
        # owned_blob_plan resolves the .blobs root before listing it, so
        # fixture paths must spell the canonical /private prefix too.
        temporary = os.path.realpath(temporary)
        root = Path(temporary) / "models"
        (root / ".blobs").mkdir(parents=True)
        orphan = root / ".blobs" / ("ab" * 20)
        orphan.write_bytes(b"x" * 100)
        packed = Path(temporary) / "packed"
        entry = packed / "entry"
        entry.mkdir(parents=True)
        (entry / "weights").write_bytes(b"y" * 50)
        cache = Path(temporary) / "hf-cache"
        cache.mkdir()
        return root, orphan, packed, entry, cache

    def patched_cache(self, packed, cache):
        from install import gc as hub_gc

        return (
            mock.patch.dict(
                os.environ, {"RICHENGINE_PACKED_CACHE_ROOT": str(packed)}
            ),
            mock.patch.object(hub_gc, "hf_cache_dir", return_value=cache),
        )

    def test_plan_reports_orphaned_blobs_and_packed_entries(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, orphan, packed, entry, cache = self.fixture(temporary)
            env_patch, cache_patch = self.patched_cache(packed, cache)
            with env_patch, cache_patch:
                plan = server_disk.gc_plan(root)
            self.assertEqual(plan["owned_blobs"], {str(orphan): 100})
            self.assertEqual(plan["packed_cache"], {str(entry): 50})
            self.assertEqual(plan["dead_repos"], [])
            self.assertEqual(plan["dead_revisions"], [])
            self.assertEqual(plan["incomplete"], [])

    def test_apply_deletes_the_plan_and_reports_freed_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, orphan, packed, entry, cache = self.fixture(temporary)
            env_patch, cache_patch = self.patched_cache(packed, cache)
            with env_patch, cache_patch:
                result = server_disk.gc_apply(root)
            self.assertEqual(result["freed"], 150)
            self.assertFalse(orphan.exists())
            self.assertFalse(entry.exists())


class DiagnosticsTests(unittest.TestCase):
    def test_log_unexpected_names_the_error_and_server_line_not_the_message(self):
        def boom():
            raise RuntimeError("prompt content must not appear")

        try:
            boom()
        except RuntimeError:
            error = sys.exc_info()[1]
        with mock.patch("sys.stderr", new_callable=io.StringIO) as stream:
            diagnostics.log_unexpected(error)
        line = stream.getvalue()
        self.assertIn("internal_server_error", line)
        self.assertIn("RuntimeError", line)
        self.assertNotIn("prompt content must not appear", line)

        # The innermost frame inside the server package locates the error.
        filename = str(Path(diagnostics.__file__).with_name("errors.py").resolve())
        frame = SimpleNamespace(f_code=SimpleNamespace(co_filename=filename))
        with (
            mock.patch.object(
                diagnostics.traceback, "walk_tb", return_value=[(frame, 42)]
            ),
            mock.patch("sys.stderr", new_callable=io.StringIO) as stream,
        ):
            diagnostics.log_unexpected(error)
        self.assertIn("server/errors.py:42", stream.getvalue())


class D1OmniTests(unittest.TestCase):
    """d1-omni's Phase 1 surface: its GGUF header derives a config the
    family signature resolves, and its serving block parses."""

    KV_HEADS = [0, 0, 8, 0, 0, 8, 0, 0, 8, 0, 8, 0, 8, 0, 8, 0, 16, 16]
    FFN_WIDTHS = [4608] * 16 + [4096, 4096]

    @staticmethod
    def _metadata(values):
        metadata = object.__new__(gguf.Metadata)
        metadata.values = values
        return metadata

    @classmethod
    def _omni_values(cls):
        """The fields LiquidAI/d1-omni-600M-GGUF's header states."""
        return {
            "general.architecture": "lfm2",
            "general.name": "d1-omni-600M",
            "lfm2.embedding_length": 1024,
            "lfm2.block_count": 18,
            "lfm2.context_length": 128000,
            "lfm2.attention.head_count": 16,
            "lfm2.attention.head_count_kv": list(cls.KV_HEADS),
            "lfm2.feed_forward_length": list(cls.FFN_WIDTHS),
            "lfm2.rope.freq_base": 1000000.0,
            "lfm2.shortconv.l_cache": 3,
            "lfm2.decision.type": "lfm2-d1-omni",
            "lfm2.decision.block_count": 2,
            "tokenizer.ggml.tokens": [f"[token{i}]" for i in range(65536)],
            "tokenizer.ggml.bos_token_id": 1,
            "tokenizer.ggml.eos_token_id": 7,
            "tokenizer.ggml.padding_token_id": 0,
        }

    def test_omni_header_derives_per_layer_geometry(self):
        text = gguf.model_config(self._metadata(self._omni_values()))[
            "text_config"
        ]
        # Differing per-layer KV head counts no longer fail: the flat
        # count states the mode, the layer list the actual geometry.
        self.assertEqual(text["num_key_value_heads"], 8)
        self.assertEqual(text["layer_kv_heads"], self.KV_HEADS)
        self.assertEqual(text["intermediate_size"], 4608)
        self.assertEqual(text["layer_intermediate_sizes"], self.FFN_WIDTHS)
        self.assertEqual(text["decision_type"], "lfm2-d1-omni")
        self.assertIs(text["encoder"], True)
        self.assertEqual(
            text["layer_types"],
            ["conv" if count == 0 else "full_attention" for count in self.KV_HEADS],
        )
        # A uniform per-layer count stays flat, as it always did.
        values = self._omni_values()
        values["lfm2.attention.head_count_kv"] = [8] * 18
        values["lfm2.feed_forward_length"] = 4608
        text = gguf.model_config(self._metadata(values))["text_config"]
        self.assertEqual(text["num_key_value_heads"], 8)
        self.assertNotIn("layer_kv_heads", text)
        self.assertNotIn("layer_intermediate_sizes", text)
        # Malformed lists still fail.
        for bad in ([], [0] * 18, [8, "8"] + [8] * 16):
            values["lfm2.attention.head_count_kv"] = bad
            with self.subTest(kv=bad):
                with self.assertRaises(gguf.ModelError):
                    gguf.model_config(self._metadata(values))

    def test_omni_config_identifies_the_family(self):
        config = gguf.model_config(self._metadata(self._omni_values()))
        family = families.family_for(
            config, name="LiquidAI/d1-omni-600M-GGUF"
        )
        self.assertEqual(family.name, "d1-omni")

    def test_serving_contract_parses_encoder_fields(self):
        contract = serving.ServingContract.of(
            {
                "decision": True,
                "encoder": True,
                "decision_temperatures": {
                    "noul": 1.0,
                    "noul.2": 1.6663223505020142,
                },
            }
        )
        self.assertIs(contract.decision, True)
        self.assertIs(contract.encoder, True)
        self.assertEqual(
            contract.decision_temperatures,
            {"noul": 1.0, "noul.2": 1.6663223505020142},
        )
        # A serving block without the new fields keeps the defaults.
        defaults = serving.ServingContract.of({})
        self.assertIs(defaults.decision, False)
        self.assertIs(defaults.encoder, False)
        self.assertEqual(defaults.decision_temperatures, {})
        # The family's own block round-trips through the contract.
        family = families.named("d1-omni")
        contract = serving.ServingContract.of(
            family.serving, family=family.name
        )
        self.assertIs(contract.decision, True)
        self.assertIs(contract.encoder, True)
        self.assertEqual(
            contract.decision_temperatures["choice.11"], 1.372515082359314
        )
        # The frontend exposes both, defaulting to off without a contract.
        self.assertFalse(request_frontend.Frontend.encoder)
        self.assertEqual(request_frontend.Frontend.decision_temperatures, {})

    def test_omni_tensor_set_names_the_decision_blocks(self):
        # The two decision blocks carry the fused biased set — not the
        # causal attention split — and the model adds token types and the
        # cls pooling head.
        tensors = gguf.loaded_tensors(self._metadata(self._omni_values()))
        for block in (16, 17):
            for name in (
                "attn_norm.bias",
                "attn_qkv.weight",
                "attn_qkv.bias",
                "attn_output.weight",
                "attn_output.bias",
                "ffn_norm.bias",
                "ffn_up.weight",
                "ffn_up.bias",
                "ffn_down.weight",
                "ffn_down.bias",
            ):
                self.assertIn(f"blk.{block}.{name}", tensors, name)
            self.assertNotIn(f"blk.{block}.attn_q.weight", tensors)
            self.assertNotIn(f"blk.{block}.ffn_gate.weight", tensors)
        self.assertIn("blk.14.attn_q.weight", tensors)
        for name in (
            "token_types.weight",
            "cls.weight",
            "cls.norm.weight",
            "cls.output.weight",
        ):
            self.assertIn(name, tensors)
        # The encoder type without a block count fails, as does a count
        # past the layer count.
        values = self._omni_values()
        del values["lfm2.decision.block_count"]
        with self.assertRaises(gguf.ModelError):
            gguf.loaded_tensors(self._metadata(values))
        values = self._omni_values()
        values["lfm2.decision.block_count"] = 19
        with self.assertRaises(gguf.ModelError):
            gguf.loaded_tensors(self._metadata(values))


if __name__ == "__main__":
    unittest.main()
