#!/usr/bin/env python3
"""Train and evaluate MLX routing probes from routeprobe-v1 captures."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from routing_probe_data import RouteProbeCorpus

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

M_VALUES = (9, 11, 13, 18, 27)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def route_features(ids: np.ndarray, weights: np.ndarray, experts: int, top_k: int) -> np.ndarray:
    out = np.zeros((len(ids), experts), dtype=np.float32)
    rows = np.arange(len(ids))
    for k in range(top_k):
        expert = ids[:, k]
        valid = expert < experts
        out[rows[valid], expert[valid]] += weights[valid, k]
    return out


def multihot_labels(ids: np.ndarray, experts: int, top_k: int) -> np.ndarray:
    out = np.zeros((len(ids), experts), dtype=np.float32)
    rows = np.arange(len(ids))
    for k in range(top_k):
        expert = ids[:, k]
        valid = expert < experts
        out[rows[valid], expert[valid]] = 1.0
    return out


def top_indices(logits: np.ndarray, count: int) -> np.ndarray:
    count = min(count, logits.shape[1])
    part = np.argpartition(-logits, count - 1, axis=1)[:, :count]
    part_scores = np.take_along_axis(logits, part, axis=1)
    order = np.argsort(-part_scores, axis=1)
    return np.take_along_axis(part, order, axis=1).astype(np.uint32)


def fill_replay_predictions(source_ids: np.ndarray, frequency_order: np.ndarray,
                            count: int, top_k: int) -> np.ndarray:
    rows = len(source_ids)
    out = np.zeros((rows, count), dtype=np.uint32)
    for i in range(rows):
        chosen: List[int] = []
        seen = set()
        for expert in source_ids[i, :top_k]:
            expert = int(expert)
            if expert not in seen:
                chosen.append(expert)
                seen.add(expert)
                if len(chosen) == count:
                    break
        for expert in frequency_order:
            if len(chosen) == count:
                break
            expert = int(expert)
            if expert not in seen:
                chosen.append(expert)
                seen.add(expert)
        out[i, :len(chosen)] = chosen
    return out


def evaluate_predictions(pred: np.ndarray, target_ids: np.ndarray,
                         target_weights: np.ndarray, missing: np.ndarray,
                         keys: np.ndarray, experts: int, top_k: int) -> dict:
    rows = len(target_ids)
    true = target_ids[:, :top_k]
    true_weights = target_weights[:, :top_k]
    valid = true < experts
    true_weights = np.where(valid, true_weights, 0.0)
    weight_sum = np.maximum(true_weights.sum(axis=1), 1e-8)

    result: Dict[str, object] = {"rows": int(rows), "per_M": {}}
    top1_correct = float((pred[:, 0] == true[:, 0]).sum()) if rows else 0.0
    result["top1_accuracy"] = top1_correct / max(rows, 1)

    for m in M_VALUES:
        width = min(m, pred.shape[1])
        p = pred[:, :width]
        overlap = (p[:, :, None] == true[:, None, :]).any(axis=1) & valid
        found = overlap.sum(axis=1)
        recall = found / float(top_k)
        precision = found / float(width)
        mass = (overlap * true_weights).sum(axis=1) / weight_sum
        true_missing = np.take_along_axis(missing, np.clip(true, 0, missing.shape[1] - 1), axis=1) & valid
        missing_found = overlap & true_missing
        missing_total = true_missing.sum(axis=1)
        missing_recall_rows = np.divide(missing_found.sum(axis=1), missing_total,
                                        out=np.zeros(rows, dtype=np.float32), where=missing_total > 0)
        result["per_M"][str(m)] = {
            "recall_at_m": float(recall.mean()) if rows else 0.0,
            "precision_at_m": float(precision.mean()) if rows else 0.0,
            "routed_mass_coverage": float(mass.mean()) if rows else 0.0,
            "demand_miss_recall": float(missing_recall_rows[missing_total > 0].mean()) if np.any(missing_total > 0) else 0.0,
        }
        if m == 9:
            result["recall_at_9"] = float(recall.mean()) if rows else 0.0
            result["exact_set_match_at_9"] = float((found == top_k).mean()) if rows else 0.0
            result["routed_mass_coverage_at_9"] = float(mass.mean()) if rows else 0.0

    union_stats: Dict[int, Dict[str, object]] = {}
    for m in M_VALUES:
        union_stats[m] = {"rows": 0, "recall": 0.0, "precision": 0.0, "waste": 0.0,
                          "true_size": 0.0, "pred_size": 0.0, "count": 0}
    # Accumulate complete step unions. Keys carry step in the high bits.
    for m in M_VALUES:
        width = min(m, pred.shape[1])
        grouped: Dict[int, Tuple[set, set]] = {}
        for i, key in enumerate(keys):
            step = int(np.uint64(key) >> np.uint64(16))
            true_set, pred_set = grouped.setdefault(step, (set(), set()))
            true_set.update(int(x) for x in true[i][valid[i]])
            pred_set.update(int(x) for x in pred[i, :width])
        stats = union_stats[m]
        for true_set, pred_set in grouped.values():
            if not true_set:
                continue
            hit = len(true_set & pred_set)
            stats["recall"] += hit / len(true_set)
            stats["precision"] += hit / max(len(pred_set), 1)
            stats["waste"] += max(len(pred_set) - hit, 0) / max(hit, 1)
            stats["true_size"] += len(true_set)
            stats["pred_size"] += len(pred_set)
            stats["count"] += 1
    union_out = {}
    for m, stats in union_stats.items():
        count = max(int(stats["count"]), 1)
        union_out[str(m)] = {
            "union_recall": float(stats["recall"] / count),
            "union_precision": float(stats["precision"] / count),
            "waste_ratio": float(stats["waste"] / count),
            "true_union_size": float(stats["true_size"] / count),
            "predicted_union_size": float(stats["pred_size"] / count),
            "verify_steps": int(stats["count"]),
        }
    result["union"] = union_out
    return result


class LinearProbe(nn.Module):
    def __init__(self, hidden: int, experts: int):
        super().__init__()
        self.proj = nn.Linear(hidden, experts)

    def __call__(self, x):
        return self.proj(x)


class MlpProbe(nn.Module):
    def __init__(self, inputs: int, experts: int, width: int = 256):
        super().__init__()
        self.fc1 = nn.Linear(inputs, width)
        self.fc2 = nn.Linear(width, experts)

    def __call__(self, x):
        return self.fc2(nn.relu(self.fc1(x)))


def model_logits(kind: str, model, hidden_raw, mean, std, routes, skip):
    x = (hidden_raw - mean) / std
    if kind == "linear":
        return model(x)
    if kind == "residual":
        return skip + model(x)
    if kind == "mlp":
        return skip + model(mx.concatenate([x, routes], axis=1))
    raise ValueError(kind)


def make_model(kind: str, hidden: int, experts: int):
    if kind in ("linear", "residual"):
        return LinearProbe(hidden, experts)
    if kind == "mlp":
        return MlpProbe(hidden + experts, experts, 256)
    raise ValueError(kind)


def bce_loss(logits, targets, positive_weight: float):
    zero = mx.array(0.0, dtype=logits.dtype)
    bce = mx.maximum(logits, zero) - logits * targets + mx.log1p(mx.exp(-mx.abs(logits)))
    weights = 1.0 + (positive_weight - 1.0) * targets
    return (bce * weights).mean()


def load_pairs(corpus: RouteProbeCorpus, ordinal: int, horizon: int,
               max_train: int, max_eval: int, seed: int,
               router_w: np.ndarray, router_b: np.ndarray) -> dict:
    source_idx, target_idx = corpus.pair_indices(ordinal, horizon)
    if not len(source_idx):
        raise ValueError(f"no aligned pairs for ordinal {ordinal}")
    source = corpus.ordinals[ordinal]
    target = corpus.ordinals[ordinal + horizon]
    requests = source.requests[source_idx]
    split = corpus.split_for_requests(requests)
    # Startup warmups use request IDs near UINT64_MAX. They exercise synthetic
    # tokens and are not serving-distribution training data.
    serving_request = requests < (np.uint64(1) << np.uint64(63))
    rng = np.random.default_rng(seed + ordinal * 977)

    def choose(mask: np.ndarray, limit: int) -> Tuple[np.ndarray, np.ndarray]:
        positions = np.flatnonzero(mask & serving_request)
        if len(positions) > limit:
            positions = np.sort(rng.choice(positions, size=limit, replace=False))
        return source_idx[positions], target_idx[positions]

    chosen = {
        "train": choose(split == 0, max_train),
        "val": choose(split == 1, max_eval),
        "test": choose(split == 2, max_eval),
    }
    out = {}
    experts = target.experts
    top_k = corpus.top_k
    temporal_previous = corpus.temporal_previous_indices(ordinal + horizon)
    for name, (src_ids, dst_ids) in chosen.items():
        if not len(src_ids):
            out[name] = None
            continue
        hidden_parts = []
        source_id_parts = []
        source_weight_parts = []
        target_id_parts = []
        target_weight_parts = []
        missing_parts = []
        temporal_id_parts = []
        temporal_valid_parts = []
        key_parts = []
        # Sorted ordinal indices make shard reads mostly sequential.
        order = np.argsort(src_ids, kind="stable")
        src_ids = src_ids[order]
        dst_ids = dst_ids[order]
        for begin in range(0, len(src_ids), 4096):
            end = min(begin + 4096, len(src_ids))
            sb = corpus.batch(ordinal, src_ids[begin:end])
            tb = corpus.batch(ordinal + horizon, dst_ids[begin:end])
            hidden_parts.append(sb.hidden)
            source_id_parts.append(sb.ids[:, :top_k].copy())
            source_weight_parts.append(sb.weights[:, :top_k].copy())
            target_id_parts.append(tb.ids[:, :top_k].copy())
            target_weight_parts.append(tb.weights[:, :top_k].copy())
            missing_parts.append(tb.missing.copy())
            previous_positions = temporal_previous[dst_ids[begin:end]]
            temporal_valid_parts.append((previous_positions >= 0).copy())
            temporal_rows = np.zeros((end - begin, top_k), dtype=np.uint32)
            valid_local = np.flatnonzero(previous_positions >= 0)
            if len(valid_local):
                pb = corpus.batch(ordinal + horizon,
                                  previous_positions[valid_local].astype(np.uint32))
                temporal_rows[valid_local] = pb.ids[:, :top_k]
            temporal_id_parts.append(temporal_rows)
            key_parts.append(source.keys[src_ids[begin:end]])
        hidden = np.concatenate(hidden_parts)
        source_ids_arr = np.concatenate(source_id_parts)
        source_weights_arr = np.concatenate(source_weight_parts)
        target_ids_arr = np.concatenate(target_id_parts)
        target_weights_arr = np.concatenate(target_weight_parts)
        missing_arr = np.concatenate(missing_parts)
        temporal_ids_arr = np.concatenate(temporal_id_parts)
        temporal_valid_arr = np.concatenate(temporal_valid_parts)
        keys = np.concatenate(key_parts)
        out[name] = {
            "hidden": hidden,
            "source_ids": source_ids_arr,
            "source_weights": source_weights_arr,
            "source_routes": route_features(source_ids_arr, source_weights_arr, experts, top_k),
            "skip": skip_logits_batched(hidden, router_w, router_b),
            "target_ids": target_ids_arr,
            "target_weights": target_weights_arr,
            "target_labels": multihot_labels(target_ids_arr, experts, top_k),
            "missing": missing_arr,
            "temporal_ids": temporal_ids_arr,
            "temporal_valid": temporal_valid_arr,
            "keys": keys,
        }
    out["experts"] = experts
    out["pair_count"] = int(len(source_idx))
    return out


def skip_logits(hidden: np.ndarray, router_w: np.ndarray, router_b: np.ndarray) -> np.ndarray:
    raw = hidden @ router_w.T
    return sigmoid(raw) + router_b[None, :]


def skip_logits_batched(hidden: np.ndarray, router_w: np.ndarray, router_b: np.ndarray,
                        batch: int = 2048) -> np.ndarray:
    out = np.empty((len(hidden), router_w.shape[0]), dtype=np.float32)
    for begin in range(0, len(hidden), batch):
        end = min(begin + batch, len(hidden))
        out[begin:end] = skip_logits(hidden[begin:end], router_w, router_b)
    return out


def batched_model_logits(kind: str, model, mean, std, arrays: dict,
                         router_w: np.ndarray, router_b: np.ndarray,
                         batch: int = 1024) -> np.ndarray:
    pieces = []
    mean_mx = mx.array(mean)
    std_mx = mx.array(std)
    for begin in range(0, len(arrays["hidden"]), batch):
        end = min(begin + batch, len(arrays["hidden"]))
        raw = mx.array(arrays["hidden"][begin:end])
        routes = mx.array(arrays["source_routes"][begin:end])
        skip = mx.array(arrays["skip"][begin:end])
        logits = model_logits(kind, model, raw, mean_mx, std_mx, routes, skip)
        pieces.append(np.array(logits, dtype=np.float32))
    return np.concatenate(pieces) if pieces else np.empty((0, router_w.shape[0]), dtype=np.float32)


def benchmark_probe_inference(kind: str, model, experts: int, hidden_width: int,
                              router_w: np.ndarray, router_b: np.ndarray,
                              iterations: int = 100) -> dict:
    rows = 8
    raw = mx.random.normal((rows, hidden_width))
    routes = mx.zeros((rows, experts))
    mean = mx.zeros((hidden_width,))
    std = mx.ones((hidden_width,))
    router = mx.array(router_w)
    bias = mx.array(router_b)

    def forward():
        # Residual probes need the target-router skip scores as well as the
        # learned correction. Measure the whole scoring path, not only the
        # correction layer.
        if kind in ("residual", "mlp"):
            skip = mx.sigmoid(raw @ router.T) + bias[None, :]
        else:
            skip = mx.zeros((rows, experts))
        return model_logits(kind, model, raw, mean, std, routes, skip)

    for _ in range(10):
        mx.eval(forward())
    started = time.perf_counter()
    for _ in range(iterations):
        logits = forward()
        mx.eval(logits)
    elapsed = time.perf_counter() - started
    return {"batch_rows": rows, "iterations": iterations,
            "milliseconds_per_batch": elapsed / iterations * 1000.0,
            "microseconds_per_row_layer": elapsed / iterations * 1e6 / rows}


def train_one(kind: str, data: dict, experts: int, hidden_width: int,
              router_w: np.ndarray, router_b: np.ndarray, args) -> Tuple[object, dict]:
    train = data["train"]
    val = data["val"]
    if train is None or len(train["hidden"]) < 32:
        raise ValueError("not enough training rows")
    mean = train["hidden"].mean(axis=0).astype(np.float32)
    std = (train["hidden"].std(axis=0) + 1e-3).astype(np.float32)
    model = make_model(kind, hidden_width, experts)
    mx.eval(model.parameters())
    schedule = optim.cosine_decay(args.lr, max(args.steps, 1), args.final_lr)
    optimizer = optim.AdamW(learning_rate=schedule, weight_decay=args.weight_decay)
    mean_mx = mx.array(mean)
    std_mx = mx.array(std)
    train_raw_gpu = mx.array(train["hidden"])
    train_routes_gpu = mx.array(train["source_routes"])
    train_skip_gpu = mx.array(train["skip"])
    train_target_gpu = mx.array(train["target_labels"])
    mx.eval(train_raw_gpu, train_routes_gpu, train_skip_gpu, train_target_gpu)

    def loss_fn(model, raw, routes, skip, target):
        logits = model_logits(kind, model, raw, mean_mx, std_mx, routes, skip)
        return bce_loss(logits, target, args.positive_weight)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train["hidden"]))
    cursor = 0
    best_metric = -1.0
    best_step = 0
    best_path = Path(args.output) / "weights" / "_best.safetensors"
    best_path.parent.mkdir(parents=True, exist_ok=True)
    losses = []
    started = time.time()

    def validation_score() -> float:
        if val is None:
            return 0.0
        subset = {k: (v[:min(1536, len(v))] if hasattr(v, "__len__") and not isinstance(v, dict) else v)
                  for k, v in val.items()}
        logits = batched_model_logits(kind, model, mean, std, subset, router_w, router_b)
        pred = top_indices(logits, max(M_VALUES))
        metrics = evaluate_predictions(pred, subset["target_ids"], subset["target_weights"],
                                       subset["missing"], subset["keys"], experts, args.top_k)
        # Economic proxy: recall is valuable only insofar as precision avoids
        # spending the idle read budget on false-positive bytes.
        union = metrics["union"]["13"]
        return union["union_recall"] * union["union_precision"]

    for step in range(1, args.steps + 1):
        if cursor + args.batch > len(order):
            order = rng.permutation(len(train["hidden"]))
            cursor = 0
        rows = order[cursor:cursor + args.batch]
        cursor += args.batch
        rows_mx = mx.array(rows.astype(np.int32))
        raw = train_raw_gpu[rows_mx]
        routes = train_routes_gpu[rows_mx]
        skip = train_skip_gpu[rows_mx]
        target = train_target_gpu[rows_mx]
        loss, grads = loss_and_grad(model, raw, routes, skip, target)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        losses.append(float(loss))
        if step % args.validation_interval == 0 or step == args.steps:
            score = validation_score()
            if score >= best_metric:
                best_metric = score
                best_step = step
                model.save_weights(str(best_path))
            if step - best_step >= args.patience:
                break

    if best_path.exists():
        model.load_weights(str(best_path))
    stats = {
        "best_step": int(best_step),
        "best_validation_union_recall_m13": float(best_metric),
        "final_loss": float(losses[-1]) if losses else 0.0,
        "mean_loss_last_50": float(np.mean(losses[-50:])) if losses else 0.0,
        "training_seconds": time.time() - started,
        "hidden_mean_norm": float(np.linalg.norm(mean)),
        "inference": benchmark_probe_inference(kind, model, experts, hidden_width, router_w, router_b),
    }
    return (model, {"mean": mean, "std": std}, stats)


def evaluate_model_predictions(pred: np.ndarray, arrays: dict, experts: int, top_k: int) -> dict:
    return evaluate_predictions(pred, arrays["target_ids"], arrays["target_weights"],
                                arrays["missing"], arrays["keys"], experts, top_k)


def frequency_order_from(arrays: dict, experts: int, top_k: int) -> np.ndarray:
    flat = arrays["target_ids"].reshape(-1)
    flat = flat[flat < experts]
    counts = np.bincount(flat, minlength=experts).astype(np.float64)
    return np.argsort(-counts).astype(np.uint32)


def validate_corpus(corpus: RouteProbeCorpus) -> dict:
    summary = corpus.summary()
    checks = {"finite_hidden": True, "finite_scores": True, "ids_in_range": True,
              "nonzero_rows": {}, "unique_requests": {}, "zero_request_rows": {},
              "partial_tail_bytes": sum(corpus.partial_tail_bytes),
              "score_id_matches": {}}
    alignment = {}
    duplicate_keys = {}
    for ordinal, data in sorted(corpus.ordinals.items()):
        if not data.count:
            continue
        indices = np.arange(min(32, data.count), dtype=np.uint32)
        batch = corpus.batch(ordinal, indices)
        checks["finite_hidden"] &= bool(np.isfinite(batch.hidden).all())
        checks["finite_scores"] &= bool(np.isfinite(batch.scores[:, :data.experts]).all())
        checks["ids_in_range"] &= bool((batch.ids[:, :corpus.top_k] < data.experts).all())
        checks["nonzero_rows"][str(ordinal)] = int((np.abs(batch.hidden).sum(axis=1) > 0).sum())
        duplicate_keys[str(ordinal)] = int(len(data.keys) - len(np.unique(data.keys)))
        checks["unique_requests"][str(ordinal)] = int(len(np.unique(data.requests)))
        checks["zero_request_rows"][str(ordinal)] = int((data.requests == 0).sum())
        checks.setdefault("warmup_rows", {})[str(ordinal)] = int((data.requests >= (np.uint64(1) << np.uint64(63))).sum())
        if corpus.router_bias is not None and corpus.manifest.get("score_mode") == "full":
            experts = data.experts
            bias = np.asarray(corpus.router_bias[ordinal, :experts])
            score_rows = batch.scores[:, :experts]
            selection_scores = sigmoid(score_rows) + bias[None, :]
            # Metal's select takes the lowest expert id among exact key ties.
            # A stable descending sort preserves that ascending-index order;
            # unordered argsort can pick the higher id (ordinal 30 exposes this).
            predicted = np.argsort(-selection_scores, axis=1, kind="stable")[:, :corpus.top_k]
            actual = batch.ids[:, :corpus.top_k]
            matches = []
            for row in range(len(predicted)):
                matches.append(set(int(x) for x in predicted[row]) ==
                               set(int(x) for x in actual[row]))
            checks["score_id_matches"][str(ordinal)] = float(np.mean(matches))
        if ordinal + 1 in corpus.ordinals:
            src, dst = corpus.pair_indices(ordinal, 1)
            alignment[str(ordinal)] = {
                "pairs": int(len(src)),
                "source_rows": int(data.count),
                "pair_fraction": float(len(src) / max(data.count, 1)),
            }
    checks["duplicate_keys"] = duplicate_keys
    checks["next_moe_alignment"] = alignment
    checks["alignment_complete"] = bool(alignment) and all(
        row["pair_fraction"] > 0.999 for row in alignment.values())
    checks["score_id_alignment"] = (not checks["score_id_matches"]) or all(
        value >= 0.95 for value in checks["score_id_matches"].values())
    checks["request_ids_present"] = bool(checks["unique_requests"]) and all(
        count > 1 for count in checks["unique_requests"].values()) and all(
        count == 0 for count in checks["zero_request_rows"].values())
    summary["checks"] = checks
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus")
    parser.add_argument("--output", required=True)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--ordinals", default="all", help="all or comma-separated source ordinals")
    parser.add_argument("--models", default="frequency,replay,temporal-replay,skip,linear,residual,mlp")
    parser.add_argument("--max-train-pairs", type=int, default=25000)
    parser.add_argument("--max-eval-pairs", type=int, default=8192)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--final-lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--positive-weight", type=float, default=6.0)
    parser.add_argument("--validation-interval", type=int, default=250)
    parser.add_argument("--patience", type=int, default=500)
    parser.add_argument("--seed", type=int, default=913)
    parser.add_argument("--top-k", type=int, default=9)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    corpus = RouteProbeCorpus(args.corpus)
    validation = validate_corpus(corpus)
    (output / "capture-validation.json").write_text(json.dumps(validation, indent=2))
    print(json.dumps({"capture_records": validation["records"], "ordinals": len(validation["ordinals"]),
                      "checks": validation["checks"]}, indent=2))
    if args.validate_only:
        return 0

    requested = [x.strip() for x in args.models.split(",") if x.strip()]
    if args.ordinals == "all":
        ordinals = [o for o in sorted(corpus.ordinals) if o + args.horizon in corpus.ordinals]
    else:
        ordinals = [int(x) for x in args.ordinals.split(",") if x.strip()]
    result = {
        "corpus": str(Path(args.corpus).resolve()),
        "horizon": args.horizon,
        "training": vars(args),
        "capture_validation": validation,
        "ordinals": {},
    }

    for ordinal in ordinals:
        started = time.time()
        try:
            # Expert counts are ordinal metadata, so router shapes are known before loading rows.
            probe_ordinal = ordinal + args.horizon
            probe_experts = corpus.ordinals[probe_ordinal].experts
            router_w, router_b = corpus.router_for(probe_ordinal, probe_experts)
            data = load_pairs(corpus, ordinal, args.horizon, args.max_train_pairs,
                              args.max_eval_pairs, args.seed, router_w, router_b)
        except Exception as exc:
            result["ordinals"][str(ordinal)] = {"error": str(exc)}
            continue
        experts = int(data["experts"])
        ordinal_result = {
            "experts": experts,
            "pairs": data["pair_count"],
            "split_rows": {name: (0 if data[name] is None else len(data[name]["hidden"]))
                           for name in ("train", "val", "test")},
            "models": {},
        }
        train = data["train"]
        frequency = frequency_order_from(train, experts, args.top_k) if train else np.arange(experts, dtype=np.uint32)

        learned_cache: Dict[str, Tuple[object, dict, dict]] = {}
        for model_name in requested:
            try:
                if model_name == "frequency":
                    for split in ("val", "test"):
                        if data[split] is None: continue
                        rows = len(data[split]["hidden"])
                        pred = np.tile(frequency[:max(M_VALUES)], (rows, 1)).astype(np.uint32)
                        ordinal_result["models"].setdefault(model_name, {})[split] = evaluate_model_predictions(
                            pred, data[split], experts, args.top_k)
                elif model_name == "replay":
                    for split in ("val", "test"):
                        if data[split] is None: continue
                        pred = fill_replay_predictions(data[split]["source_ids"], frequency,
                                                       max(M_VALUES), args.top_k)
                        ordinal_result["models"].setdefault(model_name, {})[split] = evaluate_model_predictions(
                            pred, data[split], experts, args.top_k)
                elif model_name == "temporal-replay":
                    for split in ("val", "test"):
                        if data[split] is None: continue
                        replay_source = data[split]["temporal_ids"].copy()
                        invalid = ~data[split]["temporal_valid"]
                        if np.any(invalid):
                            replay_source[invalid] = np.tile(frequency[:args.top_k], (int(invalid.sum()), 1))
                        pred = fill_replay_predictions(replay_source, frequency,
                                                       max(M_VALUES), args.top_k)
                        ordinal_result["models"].setdefault(model_name, {})[split] = evaluate_model_predictions(
                            pred, data[split], experts, args.top_k)
                elif model_name == "skip":
                    for split in ("val", "test"):
                        if data[split] is None: continue
                        logits = data[split]["skip"]
                        pred = top_indices(logits, max(M_VALUES))
                        ordinal_result["models"].setdefault(model_name, {})[split] = evaluate_model_predictions(
                            pred, data[split], experts, args.top_k)
                elif model_name in ("linear", "residual", "mlp"):
                    model, norm, stats = train_one(model_name, data, experts, corpus.hidden_width,
                                                   router_w, router_b, args)
                    learned_cache[model_name] = (model, norm, stats)
                    weight_path = output / "weights" / f"ordinal-{ordinal:02d}-{model_name}.safetensors"
                    weight_path.parent.mkdir(parents=True, exist_ok=True)
                    model.save_weights(str(weight_path))
                    norm_path = output / "weights" / f"ordinal-{ordinal:02d}-{model_name}-norm.npz"
                    np.savez(norm_path, mean=norm["mean"], std=norm["std"],
                             experts=np.asarray([experts], dtype=np.uint32),
                             hidden_width=np.asarray([corpus.hidden_width], dtype=np.uint32),
                             horizon=np.asarray([args.horizon], dtype=np.uint32),
                             kind=np.asarray(model_name))
                    entry = ordinal_result["models"].setdefault(model_name, {})
                    entry["training"] = stats
                    entry["weights"] = str(weight_path)
                    entry["normalization"] = str(norm_path)
                    for split in ("val", "test"):
                        if data[split] is None: continue
                        logits = batched_model_logits(model_name, model, norm["mean"], norm["std"],
                                                      data[split], router_w, router_b)
                        pred = top_indices(logits, max(M_VALUES))
                        entry[split] = evaluate_model_predictions(pred, data[split], experts, args.top_k)
                else:
                    raise ValueError(f"unknown model {model_name}")
            except Exception as exc:
                ordinal_result["models"][model_name] = {"error": str(exc)}
        ordinal_result["seconds"] = time.time() - started
        result["ordinals"][str(ordinal)] = ordinal_result
        print(f"ordinal {ordinal}: done in {ordinal_result['seconds']:.1f}s", flush=True)
        # Release per-layer host arrays before training the next probe.
        del data, learned_cache
        try:
            mx.clear_cache()
        except Exception:
            pass

    # Macro aggregates over ordinals, weighted by evaluated rows.
    aggregates: Dict[str, dict] = {}
    for ordinal_result in result["ordinals"].values():
        if "models" not in ordinal_result: continue
        for model_name, model_result in ordinal_result["models"].items():
            if "test" not in model_result or "rows" not in model_result["test"]: continue
            test = model_result["test"]
            rows = test["rows"]
            agg = aggregates.setdefault(model_name, {"rows": 0, "ordinals": 0, "per_M": {},
                                                     "recall9": 0.0, "mass9": 0.0, "union13": 0.0})
            agg["rows"] += rows
            agg["ordinals"] += 1
            agg["recall9"] += rows * test.get("recall_at_9", 0.0)
            agg["mass9"] += rows * test.get("routed_mass_coverage_at_9", 0.0)
            agg["union13"] += rows * test["union"]["13"]["union_recall"]
            for m in M_VALUES:
                ma = agg["per_M"].setdefault(str(m), {"recall": 0.0, "precision": 0.0,
                                                       "mass": 0.0, "miss_recall": 0.0,
                                                       "union_recall": 0.0, "union_precision": 0.0,
                                                       "waste_ratio": 0.0, "true_union_size": 0.0,
                                                       "predicted_union_size": 0.0})
                pm = test["per_M"][str(m)]
                um = test["union"][str(m)]
                ma["recall"] += rows * pm["recall_at_m"]
                ma["precision"] += rows * pm["precision_at_m"]
                ma["mass"] += rows * pm["routed_mass_coverage"]
                ma["miss_recall"] += rows * pm["demand_miss_recall"]
                ma["union_recall"] += rows * um["union_recall"]
                ma["union_precision"] += rows * um["union_precision"]
                ma["waste_ratio"] += rows * um["waste_ratio"]
                ma["true_union_size"] += rows * um.get("true_union_size", 0.0)
                ma["predicted_union_size"] += rows * um.get("predicted_union_size", 0.0)
    for agg in aggregates.values():
        denom = max(agg["rows"], 1)
        agg["recall9"] /= denom
        agg["mass9"] /= denom
        agg["union13"] /= denom
        for ma in agg["per_M"].values():
            for key in ma:
                ma[key] /= denom
    result["test_aggregate"] = aggregates
    (output / "probe-results.json").write_text(json.dumps(result, indent=2))
    print(f"wrote {output / 'probe-results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
