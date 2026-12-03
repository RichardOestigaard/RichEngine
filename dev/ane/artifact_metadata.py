"""Versioned metadata sidecars for ANE draft-backbone artifacts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

ARTIFACT_VERSION = 1
SIDECAR_SUFFIX = ".anedspark.json"


@dataclass(frozen=True)
class DSparkGeometry:
    lanes: int
    query_rows: int
    hidden_size: int
    layers: int
    kv_heads: int
    query_heads: int
    head_dimension: int
    sliding_window: int
    ring_modulus: int
    proposal_limit: int
    rope_interleaved: bool = True

    def validate(self) -> None:
        positive = {
            "lanes": self.lanes,
            "query_rows": self.query_rows,
            "hidden_size": self.hidden_size,
            "layers": self.layers,
            "kv_heads": self.kv_heads,
            "query_heads": self.query_heads,
            "head_dimension": self.head_dimension,
            "sliding_window": self.sliding_window,
            "ring_modulus": self.ring_modulus,
            "proposal_limit": self.proposal_limit,
        }
        bad = [name for name, value in positive.items() if value <= 0]
        if bad:
            raise ValueError(f"geometry fields must be positive: {', '.join(bad)}")
        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads must be a multiple of kv_heads")
        if self.ring_modulus < self.sliding_window:
            raise ValueError("ring_modulus must cover sliding_window")
        if self.proposal_limit > self.query_rows:
            raise ValueError("proposal_limit cannot exceed query_rows")

    @classmethod
    def from_dict(cls, document: dict) -> "DSparkGeometry":
        geometry = cls(**document)
        geometry.validate()
        return geometry

    def to_dict(self) -> dict:
        return asdict(self)


def sidecar_path(artifact: Path) -> Path:
    return artifact.with_name(artifact.name + SIDECAR_SUFFIX)


def metadata_document(
    geometry: DSparkGeometry,
    *,
    family: str,
    backend: str,
    source: str,
) -> dict:
    geometry.validate()
    return {
        "artifact_version": ARTIFACT_VERSION,
        "family": family,
        "backend": backend,
        "source": source,
        "dtype": "float16",
        "key_layout": "layer-lane-head-slot-dim",
        "value_layout": "layer-lane-head-dim-slot",
        "geometry": geometry.to_dict(),
    }


def write_sidecar(artifact: Path, document: dict) -> Path:
    path = sidecar_path(artifact)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    return path


def read_sidecar(artifact: Path) -> dict:
    path = sidecar_path(artifact)
    try:
        document = json.loads(path.read_text())
    except FileNotFoundError as error:
        raise ValueError(f"missing ANE DSpark metadata sidecar: {path}") from error
    if not isinstance(document, dict):
        raise ValueError(f"invalid ANE DSpark metadata sidecar: {path}")
    return document


def validate_metadata(document: dict, expected: DSparkGeometry) -> list[str]:
    """Return human-readable contract mismatches; empty means compatible."""
    errors = []
    if document.get("artifact_version") != ARTIFACT_VERSION:
        errors.append(
            f"artifact_version {document.get('artifact_version')!r} != {ARTIFACT_VERSION}"
        )
    if document.get("dtype") != "float16":
        errors.append(f"dtype {document.get('dtype')!r} != 'float16'")
    if document.get("key_layout") != "layer-lane-head-slot-dim":
        errors.append(f"unsupported key_layout {document.get('key_layout')!r}")
    if document.get("value_layout") != "layer-lane-head-dim-slot":
        errors.append(f"unsupported value_layout {document.get('value_layout')!r}")
    try:
        actual = DSparkGeometry.from_dict(document.get("geometry") or {})
    except (TypeError, ValueError) as error:
        errors.append(f"invalid geometry: {error}")
    else:
        wanted = expected.to_dict()
        for key, expected_value in wanted.items():
            actual_value = actual.to_dict().get(key)
            if actual_value != expected_value:
                errors.append(f"geometry.{key} {actual_value!r} != {expected_value!r}")
    return errors
