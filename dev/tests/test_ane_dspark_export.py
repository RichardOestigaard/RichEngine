import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

from dev.ane.artifact_metadata import (
    DSparkGeometry,
    metadata_document,
    read_sidecar,
    validate_metadata,
    write_sidecar,
)
from dev.ane.dspark_checkpoint import inspect_checkpoint
from dev.ane.dspark_validate import validate
from dev.ane.tensor_stats import compare_rows, cosine


def small_config():
    return {
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "vocab_size": 32,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000000.0,
        "rope_is_neox_style": False,
        "dflash_config": {
            "block_size": 3,
            "target_layer_ids": [0, 1],
            "markov_rank": 4,
        },
    }


def small_tensors(config):
    hidden = config["hidden_size"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    attention_size = config["num_attention_heads"] * config["head_dim"]
    intermediate = config["intermediate_size"]
    vocab = config["vocab_size"]
    rank = config["dflash_config"]["markov_rank"]
    tensors = {
        "fc.weight": np.zeros((hidden, 2 * hidden), dtype=np.float32),
        "hidden_norm.weight": np.zeros((hidden,), dtype=np.float32),
        "norm.weight": np.zeros((hidden,), dtype=np.float32),
        "markov_head.markov_w1.weight": np.zeros((vocab, rank), dtype=np.float32),
        "markov_head.markov_w2.weight": np.zeros((vocab, rank), dtype=np.float32),
        "confidence_head.proj.weight": np.zeros((1, hidden + rank), dtype=np.float32),
        "confidence_head.proj.bias": np.zeros((1,), dtype=np.float32),
    }
    for layer in range(config["num_hidden_layers"]):
        prefix = f"layers.{layer}"
        attention = prefix + ".self_attn"
        tensors.update(
            {
                prefix + ".input_layernorm.weight": np.zeros((hidden,), dtype=np.float32),
                attention + ".q_proj.weight": np.zeros((attention_size, hidden), dtype=np.float32),
                attention + ".k_proj.weight": np.zeros((kv, hidden), dtype=np.float32),
                attention + ".v_proj.weight": np.zeros((kv, hidden), dtype=np.float32),
                attention + ".q_norm.weight": np.zeros((4,), dtype=np.float32),
                attention + ".k_norm.weight": np.zeros((4,), dtype=np.float32),
                attention + ".o_proj.weight": np.zeros((hidden, attention_size), dtype=np.float32),
                prefix + ".post_attention_layernorm.weight": np.zeros((hidden,), dtype=np.float32),
                prefix + ".mlp.gate_proj.weight": np.zeros((intermediate, hidden), dtype=np.float32),
                prefix + ".mlp.up_proj.weight": np.zeros((intermediate, hidden), dtype=np.float32),
                prefix + ".mlp.down_proj.weight": np.zeros((hidden, intermediate), dtype=np.float32),
            }
        )
    return tensors


class AneDSparkExportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_metadata_roundtrip(self):
        geometry = DSparkGeometry(
            lanes=1,
            query_rows=16,
            hidden_size=2048,
            layers=5,
            kv_heads=8,
            query_heads=32,
            head_dimension=64,
            sliding_window=2048,
            ring_modulus=4096,
            proposal_limit=9,
        )
        artifact = self.root / "draft.aimodel"
        artifact.write_bytes(b"artifact")
        document = metadata_document(
            geometry, family="lfm2-dspark", backend="coreai", source="test"
        )
        write_sidecar(artifact, document)
        self.assertEqual(read_sidecar(artifact), document)
        self.assertEqual(validate_metadata(document, geometry), [])
        changed = DSparkGeometry(**{**geometry.to_dict(), "lanes": 2})
        self.assertIn("geometry.lanes 1 != 2", validate_metadata(document, changed))

    def test_tensor_comparison(self):
        expected = np.arange(12, dtype=np.float32).reshape(3, 4)
        result = compare_rows(expected.copy(), expected)
        self.assertTrue(result["pass"])
        self.assertAlmostEqual(result["cosine_min"], 1.0)
        self.assertAlmostEqual(cosine(expected[0], expected[0]), 1.0)
        actual = expected.copy()
        actual[0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "NaN or Inf"):
            compare_rows(actual, expected)

    def test_validate_trims_padding_rows(self):
        expected = np.ones((1, 16, 4), dtype=np.float32)
        actual = np.ones((1, 16, 4), dtype=np.float32)
        result = validate(actual, expected, useful_rows=9)
        self.assertEqual(result["shape"], [1, 9, 4])
        self.assertTrue(result["pass"])

    def test_checkpoint_inspection_accepts_expected_shapes(self):
        config = small_config()
        (self.root / "config.json").write_text(json.dumps(config))
        save_file(small_tensors(config), str(self.root / "model.safetensors"))
        inspection = inspect_checkpoint(self.root)
        self.assertTrue(inspection.valid)
        self.assertEqual(inspection.config.layers, 2)
        self.assertEqual(inspection.config.target_hidden_size, 16)
        self.assertTrue(inspection.config.rope_interleaved)

    def test_checkpoint_inspection_reports_missing_and_mismatch(self):
        config = small_config()
        (self.root / "config.json").write_text(json.dumps(config))
        tensors = small_tensors(config)
        tensors.pop("norm.weight")
        tensors["fc.weight"] = np.zeros((8, 8), dtype=np.float32)
        save_file(tensors, str(self.root / "model.safetensors"))
        inspection = inspect_checkpoint(self.root)
        self.assertFalse(inspection.valid)
        self.assertIn("norm.weight", inspection.missing)
        self.assertIn("fc.weight", inspection.mismatched)


if __name__ == "__main__":
    unittest.main()
