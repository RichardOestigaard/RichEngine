"""Small numerical comparison helpers shared by ANE artifact validators."""

from __future__ import annotations

import math

import numpy as np


def finite(array: np.ndarray) -> bool:
    return bool(np.isfinite(array).all())


def cosine(actual: np.ndarray, expected: np.ndarray) -> float:
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    b = np.asarray(expected, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denominator)


def max_abs_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64))))


def compare_rows(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    cosine_threshold: float = 0.999,
) -> dict:
    """Compare equally shaped row-major tensors, one cosine value per leading row."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        raise ValueError(f"shape mismatch: {actual.shape} != {expected.shape}")
    if not finite(actual):
        raise ValueError("actual tensor contains NaN or Inf")
    if not finite(expected):
        raise ValueError("expected tensor contains NaN or Inf")
    rows = actual.reshape(actual.shape[0], -1) if actual.ndim else actual.reshape(1, 1)
    expected_rows = expected.reshape(expected.shape[0], -1) if expected.ndim else expected.reshape(1, 1)
    cosines = [cosine(row, expected_rows[index]) for index, row in enumerate(rows)]
    minimum = min(cosines) if cosines else 1.0
    return {
        "shape": list(actual.shape),
        "rows": len(cosines),
        "cosine_min": minimum,
        "cosine_mean": math.fsum(cosines) / len(cosines) if cosines else 1.0,
        "max_abs_error": max_abs_error(actual, expected),
        "pass": minimum >= cosine_threshold,
        "cosine_threshold": cosine_threshold,
    }
