"""Latency / throughput benchmark for the valuation path (features -> interval -> prices)."""
from __future__ import annotations

import time

import numpy as np

from .engine import Valuer
from .features import build_features
from .synthetic import generate_universe


def run_benchmark(seed: int = 7, n_single: int = 300, n_batch: int = 3000) -> dict:
    u = generate_universe(8000, seed)
    X, y = build_features(u.records, u.schedules, u.curve), u.true_spread_bps
    obs = np.flatnonzero(u.observed)
    h = len(obs) // 2
    v = Valuer(u.curve, u.settle, 0.10, seed).fit(X[obs[:h]], y[obs[:h]], X[obs[h:]], y[obs[h:]])
    recs = u.records[:n_batch]

    lat = []
    for r in recs[:n_single]:
        t = time.perf_counter()
        v.value([r])
        lat.append((time.perf_counter() - t) * 1e3)
    t = time.perf_counter()
    v.value(recs)
    batch = time.perf_counter() - t
    lat = np.array(lat)
    return {"single_bond_latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                                       "p99": float(np.percentile(lat, 99))},
            "batch_size": len(recs), "batch_throughput_bonds_per_sec": len(recs) / batch,
            "n_single_samples": n_single}
