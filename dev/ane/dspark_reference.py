"""PyTorch reference implementation of the DSpark transformer backbone.

The module boundary intentionally starts after draft embedding and ends after
final normalization. RichEngine keeps the vocabulary head, Markov selector and
verification on the GPU.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .dspark_checkpoint import DSparkConfig


def require_torch():
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "DSpark export requires torch in a temporary conversion environment; "
            "do not add torch to RichEngine's runtime dependencies"
        ) from error
    return torch


def load_torch_state(shards: tuple[Path, ...]):
    torch = require_torch()
    from safetensors.torch import load_file

    state = {}
    for shard in shards:
        state.update(load_file(str(shard), device="cpu"))
    return {key: value.to(torch.float16) for key, value in state.items()}


def _round_away(values):
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _bf16_rounded(values):
    bits = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    return (rounded.astype(np.uint32) << 16).view(np.float32)


def affine_quantized(weight):
    """Runtime affine-Q4 weight, quantized codes and group parameters.

    The stored affine form is ``minval + code * scale`` with unsigned
    four-bit codes and 64-column groups. ``dense`` is the fp16-rounded form
    used by the uncompressed exporter.
    """
    torch = require_torch()
    values = weight.detach().cpu().float().numpy()
    rows, width = values.shape
    if rows % 256 or width % 64:
        raise ValueError(f"affine projection shape {(rows, width)} is not tile-aligned")
    groups = values.reshape(rows, width // 64, 64)
    minimum = groups.min(axis=-1)
    maximum = np.maximum(groups.max(axis=-1), 0.0)
    minimum_edge = np.abs(minimum) > np.abs(maximum)
    step = np.maximum((maximum - minimum) / 15.0, 1e-7)
    step = np.where(minimum_edge, step, -step).astype(np.float32)
    edge = np.where(minimum_edge, minimum, maximum)
    q0 = _round_away(edge / step)
    nonzero = q0 != 0.0
    step = np.where(nonzero, edge / np.where(nonzero, q0, 1.0), step).astype(np.float32)
    offset = np.where(nonzero, edge, 0.0).astype(np.float32)
    step = _bf16_rounded(step)
    offset = _bf16_rounded(offset)
    codes = np.clip(
        _round_away((groups - offset[..., None]) / step[..., None]), 0.0, 15.0
    )
    dense = weight.new_tensor((offset[..., None] + codes * step[..., None]).reshape(rows, width))
    return {
        "dense": dense,
        "codes": torch.from_numpy(codes.reshape(rows, width).astype(np.uint8)),
        "scale": torch.from_numpy(step.astype(np.float32)).to(torch.float16),
        "minval": torch.from_numpy(offset.astype(np.float32)).to(torch.float16),
        "lut": torch.from_numpy(
            (offset[..., None] + np.arange(16, dtype=np.float32) * step[..., None])
            .astype(np.float16)
        ).reshape(rows, width // 64, 1, 16, 1),
    }


def affine_dequantized(weight):
    """Runtime affine-Q4 weights round-tripped to fp16."""
    return affine_quantized(weight)["dense"]


def mxfp4_quantized(weight):
    """Quantize runtime affine-Q4 values as block-scaled MXFP4."""
    torch = require_torch()
    dense = affine_dequantized(weight).detach().cpu().float().numpy()
    rows, width = dense.shape
    if width % 32:
        raise ValueError(f"MXFP4 projection shape {(rows, width)} is not aligned")
    blocks = dense.reshape(rows, width // 32, 32)
    maximum = np.max(np.abs(blocks), axis=-1)
    exponent = np.floor(np.log2(np.maximum(maximum, 1e-30))).astype(np.int32) - 2
    scale = np.exp2(exponent.astype(np.float32))
    normalized = blocks / scale[..., None]
    levels = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
    magnitude = np.abs(normalized)
    indices = np.argmin(np.abs(magnitude[..., None] - levels), axis=-1).astype(np.uint8)
    codes = np.where(normalized < 0.0, indices + 8, indices).astype(np.uint8)
    pairs = codes.reshape(rows, width // 2, 2)
    packed = pairs[..., 0] | (pairs[..., 1] << 4)
    return {
        "packed": torch.from_numpy(packed.astype(np.uint8)),
        "scale": torch.from_numpy(scale.astype(np.float32)).to(torch.float8_e8m0fnu),
        "dense": torch.empty(0),
    }


def quantize_runtime_projections(config: DSparkConfig, state: dict) -> dict:
    quantized = dict(state)
    for layer in range(config.layers):
        prefix = f"layers.{layer}"
        attention = prefix + ".self_attn"
        for name in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight"):
            key = attention + "." + name
            quantized[key] = affine_dequantized(state[key])
        for name in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            key = prefix + ".mlp." + name
            quantized[key] = affine_dequantized(state[key])
    return quantized


def build_backbone(
    config: DSparkConfig,
    state: dict,
    *,
    runtime_quantize: bool = False,
    compressed_q4: bool = False,
    palettized_q4: bool = False,
    fp4: bool = False,
    pretranspose: bool = False,
    composite_sdpa: bool = False,
    composite_rms: bool = False,
    split_projections: bool = False,
):
    torch = require_torch()
    rms_module_type = None
    if composite_rms:
        try:
            from coreai_torch.composite_ops import RMSNormImpl
        except ImportError as error:
            raise RuntimeError("composite RMSNorm export requires coreai-torch") from error
        rms_module_type = RMSNormImpl
    if runtime_quantize and not (compressed_q4 or palettized_q4 or fp4):
        state = quantize_runtime_projections(config, state)
    if config.attention_sinks:
        raise ValueError("the first ANE DSpark exporter does not support attention sinks")

    def rms_norm(x, weight, epsilon):
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + epsilon).to(x.dtype) * weight

    def composite_norm():
        return rms_module_type(eps=config.rms_epsilon)

    def rope_interleaved(x, cos, sin):
        first = x[..., 0::2]
        second = x[..., 1::2]
        cos_rows = cos.unsqueeze(2)
        sin_rows = sin.unsqueeze(2)
        rotated_first = first * cos_rows - second * sin_rows
        rotated_second = first * sin_rows + second * cos_rows
        return torch.stack((rotated_first, rotated_second), dim=-1).flatten(-2)

    def rope_half_split(x, cos, sin):
        half = x.shape[-1] // 2
        first = x[..., :half]
        second = x[..., half:]
        cos_rows = cos.unsqueeze(2)
        sin_rows = sin.unsqueeze(2)
        rotated_first = first * cos_rows - second * sin_rows
        rotated_second = first * sin_rows + second * cos_rows
        return torch.cat((rotated_first, rotated_second), dim=-1)

    rope = rope_interleaved if config.rope_interleaved else rope_half_split

    def expand_kv(x, query_groups):
        # [B,KV,...,] -> [B,QH,...,], with adjacent query-head groups.
        shape = x.shape
        expanded = x.unsqueeze(2).expand(
            shape[0], shape[1], query_groups, *shape[2:]
        )
        return expanded.reshape(shape[0], shape[1] * query_groups, *shape[2:])

    def dequantize_affine(codes, scale, minval):
        return torch.ops.coreai.constexpr_blockwise_shift_scale(
            codes,
            scale,
            zero_point=None,
            minval=minval,
            input_dtype=torch.uint4,
            output_dtype=None,
        )

    def depalettize_affine(codes, lut):
        rows, width = codes.shape[0], codes.shape[1] * codes.shape[2]
        dense = torch.ops.coreai.lut_to_dense(codes, lut, 0)
        return dense.reshape(rows, width)

    def dequantize_fp4(packed, scale):
        return torch.ops.coreai.constexpr_blockwise_shift_scale(
            packed,
            scale,
            zero_point=None,
            minval=None,
            input_dtype=None,
            output_dtype=torch.float16,
        )

    def projection_matmul(x, weight):
        return torch.matmul(x, weight if pretranspose else weight.t())

    def projection_weight(layer, name):
        if fp4:
            return dequantize_fp4(
                getattr(layer, name + "_packed"), getattr(layer, name + "_scale")
            )
        if palettized_q4:
            return depalettize_affine(
                getattr(layer, name + "_indices"), getattr(layer, name + "_lut")
            )
        if compressed_q4:
            return dequantize_affine(
                getattr(layer, name + "_indices"),
                getattr(layer, name + "_scale"),
                getattr(layer, name + "_minval"),
            )
        return getattr(layer, name)

    class Layer(torch.nn.Module):
        def __init__(self, index: int):
            super().__init__()
            prefix = f"layers.{index}"
            attention = prefix + ".self_attn"
            self.register_buffer("input_norm", state[prefix + ".input_layernorm.weight"])
            self.register_buffer("query_norm", state[attention + ".q_norm.weight"])
            self.register_buffer("key_norm", state[attention + ".k_norm.weight"])
            if composite_rms:
                self.input_rms = composite_norm()
                self.query_rms = composite_norm()
                self.key_rms = composite_norm()
            if fp4:
                projections = {
                    name: mxfp4_quantized(state[key])
                    for name, key in (
                        ("q", attention + ".q_proj.weight"),
                        ("k", attention + ".k_proj.weight"),
                        ("v", attention + ".v_proj.weight"),
                        ("output", attention + ".o_proj.weight"),
                        ("gate", prefix + ".mlp.gate_proj.weight"),
                        ("up", prefix + ".mlp.up_proj.weight"),
                        ("down", prefix + ".mlp.down_proj.weight"),
                    )
                }
                for projection in ("output", "gate", "up", "down"):
                    parts = projections[projection]
                    self.register_buffer(projection + "_packed", parts["packed"])
                    self.register_buffer(projection + "_scale", parts["scale"])
                self.register_buffer(
                    "qkv_packed",
                    torch.cat(
                        tuple(projections[name]["packed"] for name in ("q", "k", "v")),
                        dim=0,
                    ),
                )
                self.register_buffer(
                    "qkv_scale",
                    torch.cat(
                        tuple(projections[name]["scale"] for name in ("q", "k", "v")),
                        dim=0,
                    ),
                )
            elif compressed_q4 or palettized_q4:
                projections = {
                    name: affine_quantized(state[key])
                    for name, key in (
                        ("q", attention + ".q_proj.weight"),
                        ("k", attention + ".k_proj.weight"),
                        ("v", attention + ".v_proj.weight"),
                        ("output", attention + ".o_proj.weight"),
                        ("gate", prefix + ".mlp.gate_proj.weight"),
                        ("up", prefix + ".mlp.up_proj.weight"),
                        ("down", prefix + ".mlp.down_proj.weight"),
                    )
                }
                def projection_codes(parts):
                    codes = parts["codes"]
                    if palettized_q4:
                        return codes.reshape(codes.shape[0], codes.shape[1] // 64, 64)
                    return codes

                for projection in ("output", "gate", "up", "down"):
                    parts = projections[projection]
                    self.register_buffer(projection + "_indices", projection_codes(parts))
                    if palettized_q4:
                        self.register_buffer(projection + "_lut", parts["lut"])
                    else:
                        self.register_buffer(projection + "_scale", parts["scale"])
                        self.register_buffer(projection + "_minval", parts["minval"])
                self.register_buffer(
                    "qkv_indices",
                    torch.cat(
                        tuple(projection_codes(projections[name]) for name in ("q", "k", "v")),
                        dim=0,
                    ),
                )
                if palettized_q4:
                    self.register_buffer(
                        "qkv_lut",
                        torch.cat(
                            tuple(projections[name]["lut"] for name in ("q", "k", "v")),
                            dim=0,
                        ),
                    )
                else:
                    self.register_buffer(
                        "qkv_scale",
                        torch.cat(
                            tuple(projections[name]["scale"] for name in ("q", "k", "v")),
                            dim=0,
                        ),
                    )
                    self.register_buffer(
                        "qkv_minval",
                        torch.cat(
                            tuple(projections[name]["minval"] for name in ("q", "k", "v")),
                            dim=0,
                        ),
                    )
            else:
                q = state[attention + ".q_proj.weight"]
                k = state[attention + ".k_proj.weight"]
                v = state[attention + ".v_proj.weight"]
                def stored_projection(weight):
                    return weight.t().contiguous() if pretranspose else weight

                if split_projections:
                    for name, key in (
                        ("q", attention + ".q_proj.weight"),
                        ("k", attention + ".k_proj.weight"),
                        ("v", attention + ".v_proj.weight"),
                        ("gate", prefix + ".mlp.gate_proj.weight"),
                        ("up", prefix + ".mlp.up_proj.weight"),
                    ):
                        self.register_buffer(name, stored_projection(state[key]))
                else:
                    self.register_buffer(
                        "qkv", stored_projection(torch.cat((q, k, v), dim=0))
                    )
                    gate_up = torch.cat(
                        (
                            state[prefix + ".mlp.gate_proj.weight"],
                            state[prefix + ".mlp.up_proj.weight"],
                        ),
                        dim=0,
                    )
                    self.register_buffer("gate_up", stored_projection(gate_up))
                self.register_buffer(
                    "output", stored_projection(state[attention + ".o_proj.weight"])
                )
                self.register_buffer(
                    "down", stored_projection(state[prefix + ".mlp.down_proj.weight"])
                )
            self.register_buffer(
                "post_attention_norm", state[prefix + ".post_attention_layernorm.weight"]
            )
            if composite_rms:
                self.post_attention_rms = composite_norm()

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                Layer(index) for index in range(config.layers)
            )
            self.register_buffer("final_norm", state["norm.weight"])
            if composite_rms:
                self.final_rms = composite_norm()

        def forward(
            self,
            embedded,
            rope_cos,
            rope_sin,
            context_mask,
            block_mask,
            context_keys,
            context_values,
        ):
            # embedded: [lanes, query_rows, hidden]
            # context_keys: [layers, lanes, kv_heads, ring_slots, head_dim]
            # context_values: [layers, lanes, kv_heads, head_dim, ring_slots]
            x = embedded
            lanes, rows, _ = x.shape
            query_groups = config.query_heads // config.kv_heads
            head_dim = config.head_dimension
            scale = 1.0 / math.sqrt(head_dim)
            context_bias = context_mask.unsqueeze(1).unsqueeze(1).unsqueeze(1)
            block_bias = block_mask.unsqueeze(2)

            for layer_index, layer in enumerate(self.layers):
                normalized = layer.input_rms(x, layer.input_norm) if composite_rms else rms_norm(x, layer.input_norm, config.rms_epsilon)
                if split_projections:
                    query = projection_matmul(
                        normalized, projection_weight(layer, "q")
                    ).reshape(lanes, rows, config.query_heads, head_dim)
                    key = projection_matmul(
                        normalized, projection_weight(layer, "k")
                    ).reshape(lanes, rows, config.kv_heads, head_dim)
                    value = projection_matmul(
                        normalized, projection_weight(layer, "v")
                    ).reshape(lanes, rows, config.kv_heads, head_dim)
                else:
                    qkv_weight = projection_weight(layer, "qkv")
                    qkv = projection_matmul(normalized, qkv_weight)
                    query_end = config.attention_size
                    key_end = query_end + config.kv_heads * head_dim
                    query = qkv[..., :query_end].reshape(
                        lanes, rows, config.query_heads, head_dim
                    )
                    key = qkv[..., query_end:key_end].reshape(
                        lanes, rows, config.kv_heads, head_dim
                    )
                    value = qkv[..., key_end:].reshape(
                        lanes, rows, config.kv_heads, head_dim
                    )

                query = layer.query_rms(query, layer.query_norm) if composite_rms else rms_norm(query, layer.query_norm, config.rms_epsilon)
                key = layer.key_rms(key, layer.key_norm) if composite_rms else rms_norm(key, layer.key_norm, config.rms_epsilon)
                query = rope(query, rope_cos, rope_sin).transpose(1, 2)
                key = rope(key, rope_cos, rope_sin).transpose(1, 2)
                value = value.transpose(1, 2)

                ring_key = context_keys[layer_index]
                ring_value = context_values[layer_index]
                if composite_sdpa:
                    ring_value = ring_value.transpose(-1, -2)
                    all_keys = torch.cat((ring_key, key), dim=-2)
                    all_values = torch.cat((ring_value, value), dim=-2)
                    context_width = ring_key.shape[-2]
                    context_bias_sdpa = context_mask.unsqueeze(1).unsqueeze(1).expand(
                        lanes, 1, rows, context_width
                    )
                    attention_mask = torch.cat((context_bias_sdpa, block_mask), dim=-1)
                    attention = torch.nn.functional.scaled_dot_product_attention(
                        query,
                        all_keys,
                        all_values,
                        attn_mask=attention_mask,
                        scale=scale,
                        enable_gqa=True,
                    )
                    attention = attention.transpose(1, 2).reshape(
                        lanes, rows, config.attention_size
                    )
                else:
                    query = query.reshape(
                        lanes, config.kv_heads, query_groups * rows, head_dim
                    )
                    context_scores = torch.matmul(
                        query, ring_key.transpose(-1, -2)
                    ) * scale
                    block_scores = torch.matmul(query, key.transpose(-1, -2)) * scale
                    context_width = ring_key.shape[-2]
                    context_scores = context_scores.reshape(
                        lanes, config.kv_heads, query_groups, rows, context_width
                    )
                    block_scores = block_scores.reshape(
                        lanes, config.kv_heads, query_groups, rows, rows
                    )
                    scores = torch.cat(
                        (context_scores + context_bias, block_scores + block_bias), dim=-1
                    )
                    probabilities = torch.softmax(scores.float(), dim=-1).to(x.dtype)
                    context_probabilities = probabilities[..., :context_width].reshape(
                        lanes, config.kv_heads, query_groups * rows, context_width
                    )
                    block_probabilities = probabilities[..., context_width:].reshape(
                        lanes, config.kv_heads, query_groups * rows, rows
                    )
                    context_attention = torch.matmul(
                        context_probabilities, ring_value.transpose(-1, -2)
                    )
                    block_attention = torch.matmul(block_probabilities, value)
                    attention = context_attention + block_attention
                    attention = attention.reshape(
                        lanes, config.kv_heads, query_groups, rows, head_dim
                    )
                    attention = attention.permute(0, 3, 1, 2, 4).reshape(
                        lanes, rows, config.attention_size
                    )
                output_weight = projection_weight(layer, "output")
                x = x + projection_matmul(attention, output_weight)

                normalized = (
                    layer.post_attention_rms(x, layer.post_attention_norm)
                    if composite_rms
                    else rms_norm(x, layer.post_attention_norm, config.rms_epsilon)
                )
                down_weight = projection_weight(layer, "down")
                if compressed_q4 or palettized_q4 or fp4 or split_projections:
                    gate = projection_matmul(
                        normalized, projection_weight(layer, "gate")
                    )
                    up = projection_matmul(normalized, projection_weight(layer, "up"))
                else:
                    gate_up = projection_matmul(normalized, layer.gate_up)
                    split = config.intermediate_size
                    gate = gate_up[..., :split]
                    up = gate_up[..., split:]
                intermediate = torch.nn.functional.silu(gate) * up
                x = x + projection_matmul(intermediate, down_weight)

            return self.final_rms(x, self.final_norm) if composite_rms else rms_norm(x, self.final_norm, config.rms_epsilon)

    return Backbone()


def example_inputs(config: DSparkConfig, geometry):
    torch = require_torch()
    lanes = geometry.lanes
    rows = geometry.query_rows
    ring = geometry.ring_modulus
    half = config.head_dimension // 2
    dtype = torch.float16
    return (
        torch.zeros(lanes, rows, config.hidden_size, dtype=dtype),
        torch.zeros(lanes, rows, half, dtype=dtype),
        torch.zeros(lanes, rows, half, dtype=dtype),
        torch.zeros(lanes, ring, dtype=dtype),
        torch.zeros(lanes, 1, rows, rows, dtype=dtype),
        torch.zeros(
            config.layers,
            lanes,
            config.kv_heads,
            ring,
            config.head_dimension,
            dtype=dtype,
        ),
        torch.zeros(
            config.layers,
            lanes,
            config.kv_heads,
            config.head_dimension,
            ring,
            dtype=dtype,
        ),
    )


INPUT_NAMES = (
    "embedded",
    "rope_cos",
    "rope_sin",
    "context_mask",
    "block_mask",
    "context_keys",
    "context_values",
)
OUTPUT_NAMES = ("final_hidden",)
