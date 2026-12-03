import io
import time
import types
import unittest
from types import SimpleNamespace
from unittest import mock

from server import backend as backend_api
from server import protocol as native_wire
from server import server as api
from server.errors import APIError


class CountingWriter(io.BytesIO):
    def __init__(self):
        super().__init__()
        self.writes = []
        self.flushes = 0

    def write(self, data):
        self.writes.append(bytes(data))
        return super().write(data)

    def flush(self):
        self.flushes += 1
        return super().flush()


def legacy_write_sse(handler, frame):
    handler.wfile.write(frame)
    handler.wfile.flush()
    handler._last_sse_write = time.monotonic()


def make_result():
    return backend_api.NativeResult("stop", 2, 2, 1.0, 2.0, 3.0)


def make_handler():
    handler = object.__new__(api.FrontendHandler)
    handler.wfile = CountingWriter()
    handler._last_sse_write = time.monotonic()
    handler._response_started = False
    handler._client_disconnected = lambda: False
    handler.send_response = mock.Mock()
    handler.send_header = mock.Mock()
    handler.end_headers = mock.Mock()
    app = SimpleNamespace(
        response_model="test-model",
        backend=SimpleNamespace(cancel=mock.Mock()),
    )
    handler.server = SimpleNamespace(app=app)
    return handler


def make_job(events):
    job = backend_api.Job(
        request_id=1,
        prompt_tokens=[101, 102],
        max_new_tokens=16,
        seed=0,
        sampling=native_wire.SamplingParameters(),
        deadline=time.monotonic() + 30,
        public_id="sse-batch",
        created_at=123,
    )
    for event in events:
        job.events.put(event)
    return job


def run_stream(events, *, legacy=False):
    handler = make_handler()
    if legacy:
        handler._write_sse = types.MethodType(legacy_write_sse, handler)
    handler._openai_stream(make_job(events), {"include_usage": True}, chat=True)
    return handler


class SseBatchingTest(unittest.TestCase):
    def test_contiguous_events_batch_without_changing_bytes(self):
        events = [
            ("start", None),
            ("text", "alpha"),
            ("text", "beta"),
            ("done", make_result()),
        ]

        legacy = run_stream(events, legacy=True)
        batched = run_stream(events)

        self.assertEqual(6, legacy.wfile.flushes)
        self.assertEqual(6, len(legacy.wfile.writes))
        self.assertEqual(2, batched.wfile.flushes)
        self.assertEqual(2, len(batched.wfile.writes))
        self.assertEqual(legacy.wfile.getvalue(), batched.wfile.getvalue())
        self.assertEqual(
            b"".join(batched.wfile.writes), batched.wfile.getvalue()
        )
        first = batched.wfile.writes[0]
        self.assertLess(first.index(b"alpha"), first.index(b"beta"))
        self.assertNotIn(b"[DONE]", first)
        self.assertTrue(batched.wfile.writes[-1].endswith(b"data: [DONE]\n\n"))

    def test_events_arriving_during_processing_start_the_next_batch(self):
        def run(legacy=False):
            handler = make_handler()
            if legacy:
                handler._write_sse = types.MethodType(legacy_write_sse, handler)
            job = make_job([("text", "alpha"), ("text", "beta")])

            def write_text(field, text):
                if text == "alpha":
                    job.events.put(("text", "late"))
                elif text == "beta":
                    job.events.put(("done", make_result()))
                handler._sse({field: text})

            handler._collect(job, on_text=write_text)
            return handler

        legacy = run(legacy=True)
        batched = run()

        self.assertEqual(legacy.wfile.getvalue(), batched.wfile.getvalue())
        self.assertEqual(2, len(batched.wfile.writes))
        first, second = batched.wfile.writes
        self.assertLess(first.index(b"alpha"), first.index(b"beta"))
        self.assertNotIn(b"late", first)
        self.assertIn(b"late", second)

    def test_events_not_yet_queued_are_not_held(self):
        class ScriptedEvents:
            def __init__(self, writer):
                self.writer = writer
                self.stage = 0

            def qsize(self):
                return 0

            def get(self, **_kwargs):
                if self.stage == 0:
                    self.stage = 1
                    return ("start", None)
                if self.stage == 1:
                    if self.writer.flushes != 1:
                        raise AssertionError("start batch was not flushed before waiting")
                    self.stage = 2
                    return ("text", "alpha")
                if self.stage == 2:
                    if self.writer.flushes != 2:
                        raise AssertionError("token batch was not flushed before waiting")
                    self.stage = 3
                    return ("done", make_result())
                raise AssertionError("event read after done")

        handler = make_handler()
        job = make_job(())
        job.events = ScriptedEvents(handler.wfile)
        handler._openai_stream(job, {"include_usage": True}, chat=True)

        self.assertEqual(3, job.events.stage)
        self.assertEqual(3, handler.wfile.flushes)
        self.assertEqual(3, len(handler.wfile.writes))

    def test_midstream_error_flushes_prior_frames_before_error(self):
        error = APIError(400, "stream failed", "stream_failed")
        events = [("start", None), ("text", "alpha"), ("error", error)]

        legacy = run_stream(events, legacy=True)
        batched = run_stream(events)

        self.assertEqual(legacy.wfile.getvalue(), batched.wfile.getvalue())
        self.assertEqual(2, len(batched.wfile.writes))
        first, second = batched.wfile.writes
        self.assertIn(b"alpha", first)
        self.assertNotIn(b"stream failed", first)
        self.assertLess(second.index(b"stream failed"), second.index(b"[DONE]"))
        batched.app.backend.cancel.assert_called_once()


if __name__ == "__main__":
    unittest.main()
