"""Multi-seed statistics: mean +/- std per metric and paired differences between methods.

Per-seed reports are cached as JSON, so an interrupted run resumes where it stopped.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .evaluate import run_evaluation

PAIRS = [  # (label, scenario.method_a, scenario.method_b) -> metric difference a - b
    ("B coverage: weighted - plain CQR", "B_illiquid_shift.weighted_cqr", "B_illiquid_shift.plain_cqr"),
    ("B coverage: plain CQR - raw QR", "B_illiquid_shift.plain_cqr", "B_illiquid_shift.raw_quantile_regression"),
    ("B coverage: plain CQR - Gaussian", "B_illiquid_shift.plain_cqr", "B_illiquid_shift.gaussian_baseline"),
    ("A coverage: plain CQR - raw QR", "A_iid.plain_cqr", "A_iid.raw_quantile_regression"),
]
GAP_PAIRS = [("B worst-tercile gap: mondrian - plain", "B_illiquid_shift.mondrian_cqr", "B_illiquid_shift.plain_cqr"),
             ("B worst-tercile gap: weighted - plain", "B_illiquid_shift.weighted_cqr", "B_illiquid_shift.plain_cqr")]
ROWS = ["A_iid.plain_cqr", "A_iid.raw_quantile_regression", "A_iid.gaussian_baseline", "A_iid.comps_baseline",
        "B_illiquid_shift.raw_quantile_regression", "B_illiquid_shift.plain_cqr", "B_illiquid_shift.weighted_cqr",
        "B_illiquid_shift.mondrian_cqr", "B_illiquid_shift.mondrian_weighted_cqr",
        "B_illiquid_shift.gaussian_baseline", "B_illiquid_shift.comps_baseline",
        "E_misspecified_generator.raw_quantile_regression", "E_misspecified_generator.plain_cqr",
        "E_misspecified_generator.weighted_cqr", "E_misspecified_generator.gaussian_baseline",
        "E_misspecified_generator.comps_baseline"]


def flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flatten(v, f"{prefix}{k}."))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(flatten(v, f"{prefix}{i}."))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix[:-1]] = float(d)
    return out


def _ms(a):
    a = np.asarray(a, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def _paired(flat, ka, kb, metric):
    d = np.array([f[f"{ka}.{metric}"] - f[f"{kb}.{metric}"] for f in flat])
    m, s = _ms(d)
    t = m / (s / math.sqrt(len(d))) if s > 0 else float("inf")
    return {"mean_diff": m, "std": s, "t_stat": t, "seeds_a_greater": int((d > 0).sum()), "n": len(d)}


def run_multiseed(seeds, n: int = 8000, alpha: float = 0.10, cache_dir: str = "results/seeds",
                  stress_n: int = 4000, force: bool = False) -> dict:
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    reports = []
    for s in seeds:
        f = cache / f"seed_{s}_n{n}_a{alpha}.json"
        if f.exists() and not force:
            reports.append(json.loads(f.read_text()))
        else:
            r = run_evaluation(n, s, alpha, out_dir=None, stress_n=stress_n)
            f.write_text(json.dumps(r))
            reports.append(r)
    flat = [flatten(r) for r in reports]
    keys = sorted(flat[0])
    agg = {k: dict(zip(("mean", "std"), _ms([f[k] for f in flat]))) for k in keys}
    nominal = 1 - alpha
    within = {m: float(np.mean([abs(f[f"{m}.coverage"] - nominal) <= 0.02 for f in flat])) for m in ROWS}
    summary = {"n_seeds": len(seeds), "seeds": list(seeds), "n_bonds": n, "alpha": alpha, "aggregate": agg,
               "fraction_seeds_within_0.02_of_nominal": within,
               "paired_coverage": {lab: _paired(flat, a, b, "coverage") for lab, a, b in PAIRS},
               "paired_worst_tercile_gap": {lab: _paired(flat, a, b, "worst_tercile_gap") for lab, a, b in GAP_PAIRS}}
    return summary


def to_markdown(s: dict) -> str:
    a = s["aggregate"]
    L = [f"# Multi-seed results ({s['n_seeds']} seeds, {s['n_bonds']} bonds, nominal {1 - s['alpha']:.2f})", "",
         "| Method | Coverage | Width (bps) | Interval score | Worst tercile gap | Seeds within 0.02 |", "|---|---|---|---|---|---|"]
    for m in ROWS:
        g = lambda f: f"{a[f'{m}.{f}']['mean']:.3f} ± {a[f'{m}.{f}']['std']:.3f}"
        L.append(f"| {m} | {g('coverage')} | {a[f'{m}.mean_width_bps']['mean']:.1f} ± {a[f'{m}.mean_width_bps']['std']:.1f}"
                 f" | {a[f'{m}.interval_score']['mean']:.1f} | {g('worst_tercile_gap')} | {s['fraction_seeds_within_0.02_of_nominal'][m]:.0%} |")
    L += ["", "## Paired differences (same seed)", "", "| Comparison | Mean diff | Std | t | n |", "|---|---|---|---|---|"]
    for lab, p in {**s["paired_coverage"], **s["paired_worst_tercile_gap"]}.items():
        L.append(f"| {lab} | {p['mean_diff']:+.4f} | {p['std']:.4f} | {p['t_stat']:.1f} | {p['n']} |")
    L += ["", "## Regime shifts (live recalibration with 300 fresh labels)", ""]
    for sc in ("C_regime_stress", "D_hard_world", "E_misspecified_generator"):
        b, af = a[f"{sc}.coverage_before_recalibration"], a[f"{sc}.coverage_after_recalibration"]
        L.append(f"* {sc}: coverage {b['mean']:.3f} ± {b['std']:.3f} -> {af['mean']:.3f} ± {af['std']:.3f}")
    return "\n".join(L) + "\n"
