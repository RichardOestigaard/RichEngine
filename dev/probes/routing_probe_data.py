"""Streaming reader for RichEngine routeprobe-v1 routing captures."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

SHARD_HEADER_BYTES = 128
SAMPLE_HEADER_BYTES = 128
MAX_EXPERTS = 512
MAX_TOP_K = 16


def _u16(raw: np.ndarray, offset: int) -> np.ndarray:
    return raw[:, offset:offset + 2].copy().view("<u2").reshape(-1)


def _u32(raw: np.ndarray, offset: int) -> np.ndarray:
    return raw[:, offset:offset + 4].copy().view("<u4").reshape(-1)


def _u64(raw: np.ndarray, offset: int) -> np.ndarray:
    return raw[:, offset:offset + 8].copy().view("<u8").reshape(-1)


def bf16_bits_to_fp32(bits: np.ndarray) -> np.ndarray:
    """Convert little-endian bf16 bit patterns to fp32 with bit shifting."""
    widened = bits.astype("<u4", copy=False) << np.uint32(16)
    return widened.view("<f4")


@dataclass
class OrdinalData:
    ordinal: int
    refs: np.ndarray          # [N,2] uint32: shard index, record index
    keys: np.ndarray          # [N] uint64: step/lane/row identity
    requests: np.ndarray      # [N] uint64
    positions: np.ndarray     # [N] uint64
    layers: np.ndarray        # [N] uint16
    experts: int
    count: int


@dataclass
class Batch:
    hidden: np.ndarray        # fp32 [B,hidden]
    scores: np.ndarray        # fp32 [B,max_experts]
    ids: np.ndarray           # u32 [B,max_top_k]
    weights: np.ndarray       # fp32 [B,max_top_k]
    missing: np.ndarray       # bool [B,max_experts]
    executed: np.ndarray      # bool [B,max_experts]


class RouteProbeCorpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"missing capture manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        self.hidden_width = int(self.manifest["hidden_width"])
        self.record_bytes = int(self.manifest["record_bytes"])
        self.max_experts = int(self.manifest.get("max_experts", MAX_EXPERTS))
        self.max_top_k = int(self.manifest.get("max_top_k", MAX_TOP_K))
        self.top_k = int(self.manifest.get("top_k", 9))
        self.scores_offset = SAMPLE_HEADER_BYTES + self.hidden_width * 2
        self.ids_offset = self.scores_offset + self.max_experts * 4
        self.weights_offset = self.ids_offset + self.max_top_k * 4
        self.missing_offset = self.weights_offset + self.max_top_k * 4
        self.executed_offset = self.missing_offset + 64
        if self.executed_offset + 64 > self.record_bytes:
            raise ValueError("manifest record layout is inconsistent")

        self.shard_paths = self._shard_paths()
        if not self.shard_paths:
            raise FileNotFoundError(f"no samples-*.bin shards in {self.root}")
        self._maps: List[np.memmap] = []
        self._records: List[np.ndarray] = []
        self.shard_counts: List[int] = []
        self.partial_tail_bytes: List[int] = []
        self._open_shards()
        self.ordinals: Dict[int, OrdinalData] = {}
        self._index_records()

        self.router_weights = None
        self.router_bias = None
        rw = self.root / "router-weights.bin"
        rb = self.root / "router-bias.bin"
        moe_layers = int(self.manifest.get("moe_layers", 0))
        if rw.exists() and moe_layers:
            shape = (moe_layers, self.max_experts, self.hidden_width)
            self.router_weights = np.memmap(rw, dtype="<f4", mode="r", shape=shape)
        if rb.exists() and moe_layers:
            self.router_bias = np.memmap(rb, dtype="<f4", mode="r",
                                         shape=(moe_layers, self.max_experts))

    def _shard_paths(self) -> List[Path]:
        def number(path: Path) -> int:
            match = re.fullmatch(r"samples-(\d+)\.bin", path.name)
            return int(match.group(1)) if match else 1 << 60
        return sorted(self.root.glob("samples-*.bin"), key=number)

    def _open_shards(self) -> None:
        for path in self.shard_paths:
            mm = np.memmap(path, dtype=np.uint8, mode="r")
            if mm.size < SHARD_HEADER_BYTES or bytes(mm[:8]) != b"RPROBE01":
                raise ValueError(f"bad routeprobe shard header: {path}")
            header = np.asarray(mm[:SHARD_HEADER_BYTES]).copy()
            version = int(header[8:12].view("<u4")[0])
            header_bytes = int(header[12:16].view("<u4")[0])
            record_bytes = int(header[16:20].view("<u4")[0])
            if version != 1 or header_bytes != SHARD_HEADER_BYTES:
                raise ValueError(f"unsupported routeprobe shard header: {path}")
            if record_bytes != self.record_bytes:
                raise ValueError(f"shard/manifest record size mismatch: {path}")
            payload = int(mm.size) - header_bytes
            count = payload // record_bytes
            tail = payload - count * record_bytes
            body = mm[header_bytes:header_bytes + count * record_bytes]
            self._maps.append(mm)
            self._records.append(body.reshape(count, record_bytes))
            self.shard_counts.append(count)
            self.partial_tail_bytes.append(tail)

    @staticmethod
    def make_keys(steps: np.ndarray, lanes: np.ndarray, rows: np.ndarray) -> np.ndarray:
        return ((steps.astype(np.uint64) << np.uint64(16)) |
                (lanes.astype(np.uint64) << np.uint64(8)) |
                rows.astype(np.uint64))

    def _index_records(self) -> None:
        buckets: Dict[int, Dict[str, List[np.ndarray]]] = {}
        for shard_index, records in enumerate(self._records):
            if not len(records):
                continue
            steps = _u64(records, 8)
            lanes = _u16(records, 36).astype(np.uint64)
            rows = _u16(records, 38).astype(np.uint64)
            layers = _u16(records, 40)
            ordinals = _u16(records, 42)
            requests = _u64(records, 16)
            positions = _u64(records, 24)
            keys = self.make_keys(steps, lanes, rows)
            for ordinal in np.unique(ordinals):
                selected = np.flatnonzero(ordinals == ordinal).astype(np.uint32)
                if not len(selected):
                    continue
                bucket = buckets.setdefault(int(ordinal), {
                    "refs": [], "keys": [], "requests": [], "positions": [], "layers": []
                })
                refs = np.empty((len(selected), 2), dtype=np.uint32)
                refs[:, 0] = shard_index
                refs[:, 1] = selected
                bucket["refs"].append(refs)
                bucket["keys"].append(keys[selected])
                bucket["requests"].append(requests[selected])
                bucket["positions"].append(positions[selected])
                bucket["layers"].append(layers[selected])

        layer_map = {int(x["ordinal"]): x for x in self.manifest.get("layer_map", [])}
        for ordinal, bucket in sorted(buckets.items()):
            refs = np.concatenate(bucket["refs"])
            keys = np.concatenate(bucket["keys"])
            requests = np.concatenate(bucket["requests"])
            positions = np.concatenate(bucket["positions"])
            layers = np.concatenate(bucket["layers"])
            order = np.argsort(keys, kind="stable")
            refs = refs[order]
            keys = keys[order]
            requests = requests[order]
            positions = positions[order]
            layers = layers[order]
            experts = int(layer_map.get(ordinal, {}).get("experts", self.max_experts))
            self.ordinals[ordinal] = OrdinalData(
                ordinal=ordinal, refs=refs, keys=keys, requests=requests,
                positions=positions, layers=layers, experts=experts,
                count=len(keys))

    @property
    def total_records(self) -> int:
        return sum(self.shard_counts)

    def pair_indices(self, source_ordinal: int, horizon: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Return source/target ordinal-row indices aligned by verify-step,lane,row."""
        target_ordinal = source_ordinal + horizon
        if source_ordinal not in self.ordinals or target_ordinal not in self.ordinals:
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint32)
        source = self.ordinals[source_ordinal]
        target = self.ordinals[target_ordinal]
        target_pos = {int(key): i for i, key in enumerate(target.keys)}
        src_matches: List[int] = []
        dst_matches: List[int] = []
        for i, key in enumerate(source.keys):
            j = target_pos.get(int(key))
            if j is not None:
                src_matches.append(i)
                dst_matches.append(j)
        return (np.asarray(src_matches, dtype=np.uint32),
                np.asarray(dst_matches, dtype=np.uint32))

    @staticmethod
    def split_for_requests(requests: Sequence[int] | np.ndarray) -> np.ndarray:
        """Deterministic 85/10/5 session split; returns 0 train,1 val,2 test."""
        result = np.empty(len(requests), dtype=np.uint8)
        for i, request in enumerate(np.asarray(requests, dtype=np.uint64)):
            # splitmix64 finalizer; using only the low bits of a multiplicative
            # hash would correlate strongly with sequential engine request IDs.
            value = (int(request) + 0x9E3779B97F4A7C15) & ((1 << 64) - 1)
            value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & ((1 << 64) - 1)
            value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & ((1 << 64) - 1)
            value ^= value >> 31
            bucket = value % 100
            result[i] = 0 if bucket < 85 else (1 if bucket < 95 else 2)
        return result

    def temporal_previous_indices(self, ordinal: int) -> np.ndarray:
        """Previous target-layer sample for the same request,lane,row in time order."""
        data = self.ordinals[ordinal]
        out = np.full(data.count, -1, dtype=np.int32)
        last: Dict[Tuple[int, int, int], int] = {}
        for i, key in enumerate(data.keys):
            value = int(key)
            row = value & 0xff
            lane = (value >> 8) & 0xff
            group = (int(data.requests[i]), lane, row)
            if group in last:
                out[i] = last[group]
            last[group] = i
        return out

    def read_records(self, ordinal: int, indices: np.ndarray) -> np.ndarray:
        data = self.ordinals[ordinal]
        indices = np.asarray(indices, dtype=np.uint32)
        out = np.empty((len(indices), self.record_bytes), dtype=np.uint8)
        for shard in np.unique(data.refs[indices, 0]):
            mask = data.refs[indices, 0] == shard
            local_positions = np.flatnonzero(mask)
            record_rows = data.refs[indices[local_positions], 1]
            out[local_positions] = self._records[int(shard)][record_rows]
        return out

    def decode_batch(self, records: np.ndarray) -> Batch:
        count = len(records)
        hidden_bits = records[:, SAMPLE_HEADER_BYTES:SAMPLE_HEADER_BYTES + self.hidden_width * 2].copy().view("<u2")
        hidden_bits = hidden_bits.reshape(count, self.hidden_width)
        hidden = bf16_bits_to_fp32(hidden_bits)

        score_raw = records[:, self.scores_offset:self.scores_offset + self.max_experts * 4].copy()
        scores = score_raw.view("<f4").reshape(count, self.max_experts)
        ids_raw = records[:, self.ids_offset:self.ids_offset + self.max_top_k * 4].copy()
        ids = ids_raw.view("<u4").reshape(count, self.max_top_k)
        weight_raw = records[:, self.weights_offset:self.weights_offset + self.max_top_k * 4].copy()
        weights = weight_raw.view("<f4").reshape(count, self.max_top_k)
        missing_bits = records[:, self.missing_offset:self.missing_offset + 64]
        executed_bits = records[:, self.executed_offset:self.executed_offset + 64]
        missing = np.unpackbits(missing_bits, axis=1, bitorder="little").astype(bool)
        executed = np.unpackbits(executed_bits, axis=1, bitorder="little").astype(bool)
        return Batch(hidden=hidden, scores=scores, ids=ids, weights=weights,
                     missing=missing, executed=executed)

    def batch(self, ordinal: int, indices: np.ndarray) -> Batch:
        return self.decode_batch(self.read_records(ordinal, indices))

    def router_for(self, target_ordinal: int, experts: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.router_weights is None or self.router_bias is None:
            raise ValueError("capture lacks router weight exports")
        return (np.asarray(self.router_weights[target_ordinal, :experts, :]),
                np.asarray(self.router_bias[target_ordinal, :experts]))

    def summary(self) -> dict:
        return {
            "root": str(self.root),
            "records": self.total_records,
            "shards": len(self.shard_paths),
            "partial_tail_bytes": sum(self.partial_tail_bytes),
            "ordinals": {str(k): v.count for k, v in sorted(self.ordinals.items())},
            "manifest": {
                "hidden_width": self.hidden_width,
                "record_bytes": self.record_bytes,
                "moe_layers": self.manifest.get("moe_layers"),
                "top_k": self.top_k,
                "score_mode": self.manifest.get("score_mode"),
            },
        }
