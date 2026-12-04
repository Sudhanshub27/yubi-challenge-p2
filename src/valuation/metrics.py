"""Proper scoring rules and calibration diagnostics for interval forecasts."""
from __future__ import annotations

import numpy as np


def coverage(y, lo, hi) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lo, hi) -> float:
    return float(np.mean(np.asarray(hi) - np.asarray(lo)))


def interval_score(y, lo, hi, alpha: float) -> float:
    """Winkler/interval score (lower is better): width + (2/alpha) * miss distance."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return float(np.mean((hi - lo) + (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))))


def pinball(y, pred, q: float) -> float:
    d = np.asarray(y) - np.asarray(pred)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def mae(y, pred) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def coverage_by_group(y, lo, hi, groups: np.ndarray, edges: list[float]) -> list[float]:
    idx = np.digitize(groups, edges)
    return [coverage(y[idx == b], lo[idx == b], hi[idx == b]) if np.any(idx == b) else float("nan")
            for b in range(len(edges) + 1)]


def summarize(y, lo, hi, med, alpha: float) -> dict:
    return {"coverage": coverage(y, lo, hi), "nominal": 1 - alpha, "mean_width_bps": mean_width(lo, hi),
            "interval_score": interval_score(y, lo, hi, alpha), "mae_bps": mae(y, med), "n": int(len(y))}
