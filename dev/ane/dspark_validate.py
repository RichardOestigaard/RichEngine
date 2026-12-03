#!/usr/bin/env python3
"""Validate ANE DSpark outputs against runtime or reference tensors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .tensor_stats import compare_rows


def load_tensor(path: Path, key: str | None) -> np.ndarray:
    if path.suffix == ".npy":
        return np.load(path)
    archive = np.load(path)
    if key:
        if key not in archive:
            raise ValueError(f"{path} lacks tensor key {key!r}; has {sorted(archive.files)}")
        return archive[key]
    if len(archive.files) != 1:
        raise ValueError(f"{path} needs --reference-key/--actual-key; has {archive.files}")
    return archive[archive.files[0]]


def validate(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    cosine_threshold: float = 0.999,
    useful_rows: int | None = None,
) -> dict:
    if useful_rows is not None:
        actual = actual[:, :useful_rows]
        expected = expected[:, :useful_rows]
    return compare_rows(actual, expected, cosine_threshold=cosine_threshold)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--actual-key")
    parser.add_argument("--reference-key")
    parser.add_argument("--useful-rows", type=int)
    parser.add_argument("--cosine-threshold", type=float, default=0.999)
    args = parser.parse_args(argv)

    result = validate(
        load_tensor(args.actual, args.actual_key),
        load_tensor(args.reference, args.reference_key),
        cosine_threshold=args.cosine_threshold,
        useful_rows=args.useful_rows,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
