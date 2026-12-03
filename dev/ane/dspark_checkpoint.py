"""Checkpoint discovery and shape validation for DSpark draft repositories."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from safetensors import safe_open


@dataclass(frozen=True)
class DSparkConfig:
    layers: int
    hidden_size: int
    vocabulary_size: int
    intermediate_size: int
    query_heads: int
    kv_heads: int
    head_dimension: int
    block_size: int
    target_hidden_size: int
    markov_rank: int
    rms_epsilon: float
    rope_theta: float
    rope_interleaved: bool
    confidence_head: bool
    attention_sinks: bool

    @property
    def attention_size(self) -> int:
        return self.query_heads * self.head_dimension

    @property
    def qkv_size(self) -> int:
        return (self.query_heads + 2 * self.kv_heads) * self.head_dimension

    @classmethod
    def from_dict(cls, document: dict) -> "DSparkConfig":
        nested = document.get("dflash_config") or {}
        merged = {**document, **nested}
        target_ids = merged.get("target_layer_ids") or []
        target_hidden = len(target_ids) * int(document["hidden_size"])
        return cls(
            layers=int(document["num_hidden_layers"]),
            hidden_size=int(document["hidden_size"]),
            vocabulary_size=int(document["vocab_size"]),
            intermediate_size=int(document["intermediate_size"]),
            query_heads=int(document["num_attention_heads"]),
            kv_heads=int(document["num_key_value_heads"]),
            head_dimension=int(document["head_dim"]),
            block_size=int(merged.get("block_size", document.get("block_size", 0))),
            target_hidden_size=target_hidden,
            markov_rank=int(merged["markov_rank"]),
            rms_epsilon=float(document.get("rms_norm_eps", 1e-5)),
            rope_theta=float(document.get("rope_theta", 10_000_000.0)),
            rope_interleaved=document.get("rope_is_neox_style") is False,
            confidence_head=merged.get("enable_confidence_head", True) is not False,
            attention_sinks=merged.get("attention_sink_bias", False) is True,
        )


@dataclass(frozen=True)
class CheckpointInspection:
    config: DSparkConfig
    shards: tuple[Path, ...]
    shapes: dict[str, tuple[int, ...]]
    missing: tuple[str, ...]
    mismatched: dict[str, tuple[tuple[int, ...], tuple[int, ...]]]

    @property
    def valid(self) -> bool:
        return not self.missing and not self.mismatched


def load_config(root: Path) -> DSparkConfig:
    path = root / "config.json"
    try:
        document = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise ValueError(f"missing DSpark config: {path}") from error
    try:
        return DSparkConfig.from_dict(document)
    except KeyError as error:
        raise ValueError(f"DSpark config lacks required field {error}") from error


def discover_shards(root: Path) -> tuple[Path, ...]:
    index = root / "model.safetensors.index.json"
    if index.exists():
        document = json.loads(index.read_text())
        names = sorted(set((document.get("weight_map") or {}).values()))
        shards = tuple(root / name for name in names)
    else:
        single = root / "model.safetensors"
        shards = (single,) if single.exists() else tuple(sorted(root.glob("*.safetensors")))
    if not shards:
        raise ValueError(f"no safetensors shards found in {root}")
    missing = [str(path) for path in shards if not path.exists()]
    if missing:
        raise ValueError(f"missing safetensors shards: {missing}")
    return shards


def read_shapes(shards: tuple[Path, ...]) -> dict[str, tuple[int, ...]]:
    shapes = {}
    for shard in shards:
        with safe_open(str(shard), framework="numpy") as handle:
            for key in handle.keys():
                shapes[key] = tuple(int(dim) for dim in handle.get_slice(key).get_shape())
    return shapes


def expected_shapes(config: DSparkConfig) -> dict[str, tuple[int, ...]]:
    hidden = config.hidden_size
    kv = config.kv_heads * config.head_dimension
    shapes = {
        "fc.weight": (hidden, config.target_hidden_size),
        "hidden_norm.weight": (hidden,),
        "norm.weight": (hidden,),
        "markov_head.markov_w1.weight": (config.vocabulary_size, config.markov_rank),
        "markov_head.markov_w2.weight": (config.vocabulary_size, config.markov_rank),
    }
    if config.confidence_head:
        shapes["confidence_head.proj.weight"] = (1, hidden + config.markov_rank)
        shapes["confidence_head.proj.bias"] = (1,)
    for layer in range(config.layers):
        prefix = f"layers.{layer}"
        attention = prefix + ".self_attn"
        shapes.update(
            {
                prefix + ".input_layernorm.weight": (hidden,),
                attention + ".q_proj.weight": (config.attention_size, hidden),
                attention + ".k_proj.weight": (kv, hidden),
                attention + ".v_proj.weight": (kv, hidden),
                attention + ".q_norm.weight": (config.head_dimension,),
                attention + ".k_norm.weight": (config.head_dimension,),
                attention + ".o_proj.weight": (hidden, config.attention_size),
                prefix + ".post_attention_layernorm.weight": (hidden,),
                prefix + ".mlp.gate_proj.weight": (config.intermediate_size, hidden),
                prefix + ".mlp.up_proj.weight": (config.intermediate_size, hidden),
                prefix + ".mlp.down_proj.weight": (hidden, config.intermediate_size),
            }
        )
        if config.attention_sinks:
            shapes[attention + ".attention_sink_bias"] = (config.query_heads,)
    return shapes


def inspect_checkpoint(root: Path) -> CheckpointInspection:
    config = load_config(root)
    shards = discover_shards(root)
    shapes = read_shapes(shards)
    expected = expected_shapes(config)
    missing = tuple(sorted(name for name in expected if name not in shapes))
    mismatched = {
        name: (shapes[name], wanted)
        for name, wanted in expected.items()
        if name in shapes and shapes[name] != wanted
    }
    return CheckpointInspection(config, shards, shapes, missing, mismatched)


def require_valid(inspection: CheckpointInspection) -> None:
    if inspection.valid:
        return
    parts = []
    if inspection.missing:
        parts.append("missing tensors: " + ", ".join(inspection.missing[:12]))
    if inspection.mismatched:
        examples = ", ".join(
            f"{name} {actual} != {wanted}"
            for name, (actual, wanted) in list(inspection.mismatched.items())[:8]
        )
        parts.append("shape mismatches: " + examples)
    raise ValueError("invalid DSpark checkpoint (" + "; ".join(parts) + ")")
