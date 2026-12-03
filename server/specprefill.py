"""Experimental SpecPrefill scoring and selection (arxiv.org/abs/2502.02789).

Algorithmic port informed by oMLX's Apache-2.0 implementation.

A small draft model attends over the prompt during a few lookahead decode
steps; the attention mass each prompt token receives is its importance, and
only the highest-importance chunks are worth a full target-model prefill.
This module holds the three pieces that do not depend on the rest of the
serving stack:

  select_chunks()      — pure chunk ranking over per-token importance scores
  plan_scoring()       — pure admission: whether a prompt is long enough to
                         be worth scoring once its system prefix is excluded
  MlxSpecPrefillScorer — optional MLX-backed draft scorer, lazily imported

Nothing in this module loads MLX at import time; the pure helpers only need
the standard library. The scorer fails closed: architectures it cannot
extract post-RoPE queries for raise SpecPrefillUnsupported rather than
scoring silently wrong.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

# Smoothing kernel for the importance signal; wide enough to keep a chunk
# from ranking on one hot token. Zero disables pooling at scoring time.
POOL_KERNEL = 13

# Lookahead decode steps whose queries vote on prompt-token importance.
LOOKAHEAD_STEPS = 8


class SpecPrefillUnsupported(RuntimeError):
    """The draft model or tokenizer cannot support attention-lookahead scoring."""


# ---------------------------------------------------------------------------
# Chunk selection (pure)
# ---------------------------------------------------------------------------


def select_chunks(
    importance: Sequence[float],
    keep_pct: float = 0.2,
    chunk_size: int = 32,
    tail_tokens: int = 512,
) -> list[int]:
    """Sorted token indices of the top-`keep_pct` chunks by mean importance.

    Selection is chunked rather than per-token because a sparse prefill pays
    for contiguous ranges, not scattered positions. The last
    ceil(`tail_tokens` / `chunk_size`) chunks are always kept: chat prompts
    end in structural markers whose attention mass is low yet whose absence
    leaves the model mid-structure. The tail chunks draw from the same keep
    budget first, so on large inputs the count is unchanged and only the
    composition shifts; on small inputs the tail floor wins over `keep_pct`.
    """
    n_tokens = len(importance)
    if keep_pct >= 1.0:
        return list(range(n_tokens))

    n_chunks = math.ceil(n_tokens / chunk_size)
    keep_n = max(1, math.ceil(n_chunks * keep_pct))
    n_tail_chunks = (
        min(n_chunks, math.ceil(tail_tokens / chunk_size)) if tail_tokens > 0 else 0
    )
    ranked_end = n_chunks - n_tail_chunks

    chunk_scores = []
    for chunk in range(ranked_end):
        start = chunk * chunk_size
        end = min(start + chunk_size, n_tokens)
        chunk_scores.append(sum(importance[start:end]) / (end - start))

    budget = max(0, keep_n - n_tail_chunks)
    ranked = sorted(range(ranked_end), key=lambda i: chunk_scores[i], reverse=True)
    kept = sorted(ranked[:budget] + list(range(ranked_end, n_chunks)))

    indices: list[int] = []
    for chunk in kept:
        start = chunk * chunk_size
        indices.extend(range(start, min(start + chunk_size, n_tokens)))
    return indices


# ---------------------------------------------------------------------------
# Admission (pure)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoringPlan:
    """The scoring inputs a request admitted to speculative prefill."""

    tokens_to_score: Sequence[int]
    effective_system: int
    keep_pct: float
    n_to_score: int


def plan_scoring(
    *,
    remaining_tokens: Sequence[int],
    threshold: int,
    keep_pct: float,
    system_prompt_end: int = 0,
    cached_tokens: int = 0,
) -> ScoringPlan | None:
    """Whether `remaining_tokens` qualifies for draft scoring, and with what.

    Two gates, both strict inequalities against `threshold`: the whole
    remaining prompt must be long enough to be worth a draft pass, and the
    prompt without its uncached system prefix must still be long enough —
    the system prefix is always kept verbatim, so tokens inside it never
    compete in the chunk ranking and scoring them is wasted work. Returns
    None when either gate rejects.
    """
    if len(remaining_tokens) <= threshold:
        return None

    effective_system = max(0, system_prompt_end - cached_tokens)
    if effective_system > 0:
        tokens_to_score = remaining_tokens[effective_system:]
    else:
        tokens_to_score = remaining_tokens
    if len(tokens_to_score) <= threshold:
        return None

    return ScoringPlan(
        tokens_to_score=tokens_to_score,
        effective_system=effective_system,
        keep_pct=keep_pct,
        n_to_score=len(tokens_to_score),
    )


# ---------------------------------------------------------------------------
# Tokenizer compatibility
# ---------------------------------------------------------------------------


def validate_tokenizer_compat(draft_tokenizer, target_tokenizer) -> None:
    """Raise SpecPrefillUnsupported unless both tokenizers agree on the ids.

    Scoring ranks token positions of the target-tokenized prompt, so a draft
    model with a different vocabulary would rank tokens the target never
    sees. The probe compares vocabularies where both tokenizers expose one,
    falling back to vocab size alone.
    """
    draft_vocab = getattr(draft_tokenizer, "vocab_size", None)
    target_vocab = getattr(target_tokenizer, "vocab_size", None)
    if draft_vocab is not None and target_vocab is not None:
        if draft_vocab != target_vocab:
            raise SpecPrefillUnsupported(
                f"draft vocab size {draft_vocab} != target vocab size {target_vocab}"
            )

    def _vocab(tokenizer):
        getter = getattr(tokenizer, "get_vocab", None)
        return getter() if callable(getter) else None

    draft_map = _vocab(draft_tokenizer)
    target_map = _vocab(target_tokenizer)
    if draft_map is not None and target_map is not None and draft_map != target_map:
        raise SpecPrefillUnsupported("draft and target vocabularies differ")


# ---------------------------------------------------------------------------
# MLX-backed draft scoring
# ---------------------------------------------------------------------------


def _head_count(attn) -> int | None:
    for name in ("num_attention_heads", "n_heads", "num_heads"):
        count = getattr(attn, name, None)
        if count is not None:
            return count
    return None


def _linear_out_features(linear) -> int | None:
    if linear is None:
        return None
    for name in ("out_features", "output_dims"):
        dims = getattr(linear, name, None)
        if dims is not None:
            return dims
    weight = getattr(linear, "weight", None)
    shape = getattr(weight, "shape", None)
    if shape:
        return shape[0]
    return None


def _rope_queries(attn, queries, cache):
    if cache is not None:
        return attn.rope(queries, offset=cache.offset)
    return attn.rope(queries)


def _extract_llama_queries(attn, x, cache=None):
    """Post-RoPE queries for a plain q_proj transformer attention."""
    batch, length, _ = x.shape
    queries = attn.q_proj(x)
    queries = queries.reshape(batch, length, _head_count(attn), -1)
    queries = queries.transpose(0, 2, 1, 3)
    return _rope_queries(attn, queries, cache)


def _extract_qnorm_queries(attn, x, cache=None):
    """Post-RoPE queries for Qwen attention with a per-head q_norm, no gate."""
    batch, length, _ = x.shape
    queries = attn.q_proj(x).reshape(batch, length, _head_count(attn), -1)
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    return _rope_queries(attn, queries, cache)


def _split_gate(mx, q_out, batch, length, n_heads):
    parts = mx.split(q_out.reshape(batch, length, n_heads, -1), 2, axis=-1)
    return parts[0]


def _extract_gated_qnorm_queries(attn, x, cache=None):
    """Post-RoPE queries for gated Qwen attention: q_proj emits query+gate."""
    import mlx.core as mx

    batch, length, _ = x.shape
    q_out = attn.q_proj(x)
    queries = _split_gate(mx, q_out, batch, length, _head_count(attn))
    queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
    return _rope_queries(attn, queries, cache)


def _detect_query_extractor(attn):
    """The extractor matching this attention module's query path.

    Detection reads projection widths rather than class names so quantized
    and re-named checkpoints land in the same branch. Anything without a
    rope module, or whose widths match none of the supported layouts, fails
    closed.
    """
    n_heads = _head_count(attn)
    head_dim = getattr(attn, "head_dim", None)
    q_out = _linear_out_features(getattr(attn, "q_proj", None))
    q_norm = getattr(attn, "q_norm", None)
    has_rope = hasattr(attn, "rope")

    if None in (n_heads, q_out):
        raise SpecPrefillUnsupported(
            f"cannot read query widths from {type(attn).__name__}"
        )

    if has_rope and q_norm is not None and head_dim is not None and q_out == 2 * n_heads * head_dim:
        return _extract_gated_qnorm_queries
    if has_rope and q_norm is not None:
        weight = getattr(q_norm, "weight", None)
        shape = getattr(weight, "shape", None)
        if shape and q_out == n_heads * shape[0]:
            return _extract_qnorm_queries
    if has_rope and q_norm is None:
        return _extract_llama_queries
    raise SpecPrefillUnsupported(
        f"unsupported attention layout on {type(attn).__name__}: "
        f"rope={has_rope}, q_norm={q_norm is not None}, q_out={q_out}"
    )


class _QueryCapture:
    """Attention wrapper recording post-RoPE queries during lookahead."""

    def __init__(self, original, extractor, sink):
        self._original = original
        self._extractor = extractor
        self._sink = sink

    def __call__(self, x, mask=None, cache=None, **kwargs):
        self._sink.append(self._extractor(self._original, x, cache))
        return self._original(x, mask=mask, cache=cache, **kwargs)

    def __getattr__(self, name):
        return getattr(self._original, name)


def _inner_model(model):
    """The submodule that owns `.layers`, unwrapping lm/vlm shells."""
    if hasattr(model, "layers"):
        return model
    for path in (("model",), ("language_model", "model")):
        node = model
        for step in path:
            node = getattr(node, step, None)
            if node is None:
                break
        if node is not None and hasattr(node, "layers"):
            return node
    raise SpecPrefillUnsupported(
        f"cannot locate transformer layers on {type(model).__name__}"
    )


def _attention_layers(model):
    return [
        (index, layer) for index, layer in enumerate(model.layers) if hasattr(layer, "self_attn")
    ]


def _avg_pool(mx, x, kernel):
    if not kernel or kernel <= 1:
        return x
    pad = kernel // 2
    padded = mx.pad(x, [(0, 0)] * (x.ndim - 1) + [(pad, pad)])
    zeros = mx.zeros(x.shape[:-1] + (1,), dtype=x.dtype)
    prefix = mx.concatenate([zeros, mx.cumsum(padded, axis=-1)], axis=-1)
    return (prefix[..., kernel:] - prefix[..., :-kernel]) / kernel


def _compute_importance(mx, query_buffer, attn_caches, n_prompt, n_kv_heads, pool_kernel):
    """Aggregate lookahead attention into per-token importance.

    softmax(Q @ K^T / sqrt(d)) per head, layer and lookahead step; smooth
    along the prompt axis; take the max across all layers and heads, then
    the mean across lookahead steps.
    """
    per_layer = []
    for captures, cache in zip(query_buffer, attn_caches):
        if not captures:
            continue
        keys = cache.keys[..., :n_prompt, :]
        if keys.shape[-2] < n_prompt:
            continue
        max_size = getattr(cache, "max_size", None)
        if max_size is not None and n_prompt + len(captures) > max_size:
            continue
        n_heads = captures[0].shape[1]
        group = n_heads // keys.shape[1]
        if group > 1:
            keys = mx.repeat(keys, group, axis=1)
        scale = keys.shape[-1] ** -0.5
        queries = mx.concatenate(captures, axis=2)
        scores = (queries @ keys.transpose(0, 1, 3, 2)) * scale
        weights = mx.softmax(scores.astype(mx.float32), axis=-1)
        per_layer.append(weights.squeeze(0))

    if not per_layer:
        raise SpecPrefillUnsupported(
            "no attention scores captured; the draft model's layers do not "
            "expose a full-length KV cache"
        )

    combined = mx.concatenate(per_layer, axis=0)
    combined = _avg_pool(mx, combined, pool_kernel)
    return mx.mean(mx.max(combined, axis=0), axis=0)


class MlxSpecPrefillScorer:
    """Draft-model token scorer using the SpecPrefill attention lookahead.

    Lazily imports mlx/mlx_lm on construction and loads the draft model from
    a local path or hub repo. The scorer owns the draft cache per call and
    discards it: unlike a shared-draft serving integration, nothing here
    needs the lookahead tokens trimmed back out. Raises
    SpecPrefillUnsupported — never a silent wrong answer — for model layouts
    outside llama-style q_proj+RoPE and the Qwen q_norm/gated variants.
    """

    def __init__(
        self,
        draft_model: str,
        *,
        target_tokenizer=None,
        n_lookahead: int = LOOKAHEAD_STEPS,
        pool_kernel: int = POOL_KERNEL,
        prefill_step: int = 2048,
        temp: float = 0.6,
        top_p: float = 0.95,
    ):
        try:
            import mlx.core  # noqa: F401
        except ImportError as exc:
            raise SpecPrefillUnsupported(
                "mlx is not installed; MlxSpecPrefillScorer is unavailable"
            ) from exc
        try:
            from mlx_lm import load
        except ImportError as exc:
            raise SpecPrefillUnsupported(
                "mlx_lm is not installed; MlxSpecPrefillScorer is unavailable"
            ) from exc

        self._model, self._tokenizer = load(draft_model)
        if target_tokenizer is not None:
            validate_tokenizer_compat(self._tokenizer, target_tokenizer)

        inner = _inner_model(self._model)
        layers = _attention_layers(inner)
        if not layers:
            raise SpecPrefillUnsupported(
                f"{draft_model}: no self_attn layers found"
            )
        self._inner = inner
        self._attn_layers = layers
        first_attn = layers[0][1].self_attn
        self._extractor = _detect_query_extractor(first_attn)
        n_kv = getattr(
            first_attn, "num_key_value_heads", getattr(first_attn, "n_kv_heads", None)
        )
        if n_kv is None:
            raise SpecPrefillUnsupported(
                f"{draft_model}: cannot read KV head count"
            )
        from mlx_lm.models.cache import make_prompt_cache

        if len(make_prompt_cache(self._model)) != len(inner.layers):
            raise SpecPrefillUnsupported(
                f"{draft_model}: layer/cache layout is not one-to-one"
            )
        self._n_kv_heads = n_kv
        self._n_lookahead = n_lookahead
        self._pool_kernel = pool_kernel
        self._prefill_step = prefill_step
        self._temp = temp
        self._top_p = top_p

    @property
    def tokenizer(self):
        return self._tokenizer

    def score(self, tokens: Sequence[int]) -> list[float]:
        """Per-token importance for `tokens`, as plain Python floats."""
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_lm.sample_utils import make_sampler

        tokens = list(tokens)
        n_prompt = len(tokens)
        if n_prompt == 0:
            return []

        cache = make_prompt_cache(self._model)
        ids = mx.array(tokens)
        processed = 0
        while n_prompt - processed > 1:
            step = min(self._prefill_step, n_prompt - processed - 1)
            logits = self._model(ids[processed : processed + step][None], cache=cache)
            processed += step
        logits = self._model(ids[processed:][None], cache=cache)

        query_buffer = [[] for _ in self._attn_layers]
        originals = []
        for buf_index, (layer_index, layer) in enumerate(self._attn_layers):
            originals.append((layer_index, layer.self_attn))
            layer.self_attn = _QueryCapture(
                layer.self_attn, self._extractor, query_buffer[buf_index]
            )
        try:
            sampler = make_sampler(temp=self._temp, top_p=self._top_p)
            y = sampler(logits[:, -1, :])
            mx.eval(y)
            for _ in range(self._n_lookahead):
                logits = self._model(y.reshape(1, -1), cache=cache)
                y = sampler(logits[:, -1, :])
                mx.eval(y)
            mx.eval(query_buffer)
        finally:
            for layer_index, original in originals:
                self._inner.layers[layer_index].self_attn = original

        attn_caches = [cache[layer_index] for layer_index, _ in self._attn_layers]
        importance = _compute_importance(
            mx,
            query_buffer,
            attn_caches,
            n_prompt,
            self._n_kv_heads,
            self._pool_kernel,
        )
        mx.eval(importance)
        scores = importance.tolist()
        del logits, query_buffer, attn_caches, cache
        mx.clear_cache()
        return [float(value) for value in scores]
