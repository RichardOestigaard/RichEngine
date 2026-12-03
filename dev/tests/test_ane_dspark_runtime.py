#!/usr/bin/env python3
"""Opt-in real-model rollout tests for the ANE DSpark draft path.

These tests need a converted artifact and the LFM2.5 model checkout. They are
skipped by default because each arm starts a real server. Set:
  RICHENGINE_TEST_ANE_DSPARK_ARTIFACT=/path/to/model.aimodel
  RICHENGINE_TEST_LFM25_PACKAGE=/path/to/resolved/model
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace

from dev.tests.smoke_real import RealServer, request

ROOT = Path(__file__).resolve().parents[2]
MODEL = "LiquidAI/LFM2.5-2.6B-GGUF:Q4_K_M"
PROMPT = "Write one short factual sentence about apples."


def message_text(document: dict) -> str:
    message = document["choices"][0]["message"]
    return (message.get("reasoning_content") or "") + (message.get("content") or "")


class AneDSparkRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        artifact = os.environ.get("RICHENGINE_TEST_ANE_DSPARK_ARTIFACT")
        package = os.environ.get("RICHENGINE_TEST_LFM25_PACKAGE")
        if not artifact or not package:
            raise unittest.SkipTest("ANE DSpark rollout artifact or model package is unset")
        cls.artifact = artifact
        cls.package = Path(package)
        cls.arguments = SimpleNamespace(
            package=cls.package,
            binary=ROOT / "build/richengine",
            model=MODEL,
            max_context=4096,
            max_memory="12G",
            max_cache_disk=None,
            max_image_pixels=None,
            kv_format="int8",
        )

    def server(self, extra: dict[str, str]) -> RealServer:
        environment = {
            "RICHENGINE_COREAI_SHIM": str(ROOT / "build/librichengine_coreai.dylib"),
            "RICHENGINE_ANE_DEBUG": "1",
            **extra,
        }
        server = RealServer(self.arguments, environment)
        server.wait_ready(240)
        return server

    def chat(self, server: RealServer, **extra) -> dict:
        status, document = request(
            server.port,
            "POST",
            "/v1/chat/completions",
            {
                "model": MODEL,
                "messages": [{"role": "user", "content": PROMPT}],
                "temperature": 0,
                "max_completion_tokens": 64,
                **extra,
            },
        )
        self.assertEqual(status, 200, document)
        return document

    def test_greedy_output_matches_gpu_when_ane_is_active(self):
        control = self.server({})
        try:
            expected = self.chat(control)
        finally:
            control.close()
        ane = self.server({"RICHENGINE_ANE_DSPARK": self.artifact})
        try:
            actual = self.chat(ane)
            log = ane.tail()
        finally:
            ane.close()
        self.assertIn("ane-dspark lanes=1 use=1", log)
        self.assertEqual(message_text(actual), message_text(expected))

    def test_sampled_and_constrained_requests_fall_back(self):
        ane = self.server({"RICHENGINE_ANE_DSPARK": self.artifact})
        try:
            sampled = self.chat(ane, temperature=0.8, top_p=0.95)
            self.assertEqual(sampled["choices"][0]["finish_reason"], "length")
            constrained = self.chat(
                ane,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "schema": {
                            "type": "object",
                            "properties": {"answer": {"type": "string"}},
                            "required": ["answer"],
                            "additionalProperties": False,
                        },
                    },
                },
            )
            self.assertEqual(constrained["choices"][0]["finish_reason"], "length")
            log = ane.tail()
        finally:
            ane.close()
        self.assertIn("reason=sampled", log)
        self.assertIn("reason=constrained", log)


if __name__ == "__main__":
    unittest.main()
