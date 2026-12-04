"""Evaluation scenarios.

A  i.i.d. held-out labelled bonds            D  hard world (sector shocks + outliers, concept shift)
B  illiquid bonds (covariate shift)          C  regime stress (+100bps curve, x1.25 spreads)
Every interval method is an ablation row: raw QR -> +conformal -> +weighting -> +Mondrian.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from .conformal import ConformalCQR, DensityRatio, MondrianCQR, effective_sample_size
from .engine import Valuer
from .features import LIQ_COL, build_features
from .metrics import coverage, coverage_by_group, mae, summarize
from .synthetic import generate_universe, generate_universe_factor

LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)


def _comps_baseline(X_tr, y_tr, X_cal, y_cal, X_te, alpha):
    """Comparable-bond baseline: median spread by (rating, maturity bucket) +/- global residual quantile."""
    key = lambda X: list(zip(X[:, 0].astype(int), np.digitize(X[:, 2], [3, 6])))
    table: dict = {}
    for k, v in zip(key(X_tr), y_tr):
        table.setdefault(k, []).append(v)
    med_tab = {k: float(np.median(v)) for k, v in table.items()}
    fb = float(np.median(y_tr))
    pred = lambda X: np.array([med_tab.get(k, fb) for k in key(X)])
    q = float(np.quantile(np.abs(y_cal - pred(X_cal)), 1 - alpha))
    p = pred(X_te)
    return p - q, p, p + q


def _gaussian_baseline(med_cal, y_cal, X_cal, med_t, X_t, alpha):
    """Parametric baseline: median +/- z * sigma(rating), sigma from calibration residuals."""
    z, res, r_cal = norm.ppf(1 - alpha / 2), y_cal - med_cal, X_cal[:, 0]
    g = res.std(ddof=1)
    sig = {r: (res[r_cal == r].std(ddof=1) if (r_cal == r).sum() >= 20 else g) for r in np.unique(r_cal)}
    s = np.array([sig.get(r, g) for r in X_t[:, 0]])
    return med_t - z * s, med_t, med_t + z * s


def _variants(bank, tr, X, y, cal, target, alpha, ratio, include_shift: bool, w_cal_override=None,
              X_target_override=None):
    X_cal, y_cal = X[cal], y[cal]
    X_t = X[target] if X_target_override is None else X_target_override
    lo_c, med_c, hi_c = bank.interval(X_cal, alpha)
    lo_t, med_t, hi_t = bank.interval(X_t, alpha)
    g_c, g_t = X_cal[:, LIQ_COL], X_t[:, LIQ_COL]
    edges = list(np.quantile(g_c, [.25, .5, .75]))
    w_c = w_cal_override if w_cal_override is not None else (ratio(X_cal) if ratio is not None else None)
    w_t = ratio(X_t) if ratio is not None else None

    def cqr(mondrian: bool, weighted: bool):
        c = MondrianCQR(alpha, edges) if mondrian else ConformalCQR(alpha)
        c.calibrate(y_cal, lo_c, hi_c, w_c if weighted else None, groups=g_c)
        l, h = c.widen(lo_t, hi_t, w_t if weighted else None, groups=g_t)
        return np.maximum(l, 0.0), med_t, h, c.last_capped

    out = {"raw_quantile_regression": (lo_t, med_t, hi_t),
           "plain_cqr": cqr(False, False)[:3],
           "mondrian_cqr": cqr(True, False)[:3],
           "gaussian_baseline": _gaussian_baseline(med_c, y_cal, X_cal, med_t, X_t, alpha),
           "comps_baseline": _comps_baseline(X[tr], y[tr], X_cal, y_cal, X_t, alpha)}
    capped = 0
    if include_shift:
        l, m, h, capped = cqr(False, True)
        out["weighted_cqr"] = (l, m, h)
        out["mondrian_weighted_cqr"] = cqr(True, True)[:3]
    return out, capped


def _summ(y, lo, hi, med, alpha, liq):
    d = summarize(y, lo, hi, med, alpha)
    edges = list(np.quantile(liq, [1 / 3, 2 / 3]))
    terc = coverage_by_group(y, lo, hi, liq, edges)
    d["coverage_by_illiquidity_tercile"] = terc
    d["worst_tercile_gap"] = float(np.nanmax(np.abs(np.array(terc) - (1 - alpha))))
    return d


def _regime_test(plain: Valuer, regime: str, seed: int, alpha: float, n: int, n_fresh: int = 300) -> dict:
    us = generate_universe(n, seed, regime=regime)
    Xs, ys = build_features(us.records, us.schedules, us.curve), us.true_spread_bps
    v = Valuer(us.curve, us.settle, alpha, plain.seed, mondrian=plain.mondrian)
    v.bank, v.conformal = plain.bank, copy.deepcopy(plain.conformal)
    obs = np.flatnonzero(us.observed)
    fresh = obs[:n_fresh]
    rest = np.setdiff1d(np.arange(len(ys)), fresh)
    lo, med, hi, _ = v.predict_spreads(Xs[rest])
    before = coverage(ys[rest], lo, hi)
    v.recalibrate(Xs[fresh], ys[fresh])
    lo2, med2, hi2, _ = v.predict_spreads(Xs[rest])
    return {"coverage_before_recalibration": before, "coverage_after_recalibration": coverage(ys[rest], lo2, hi2),
            "mae_bps": mae(ys[rest], med2), "n_fresh_labels": int(len(fresh))}


def run_evaluation(n: int = 12000, seed: int = 7, alpha: float = 0.10, out_dir: str | None = "results",
                   stress_n: int = 6000) -> dict:
    t0 = time.perf_counter()
    u = generate_universe(n, seed)
    X = build_features(u.records, u.schedules, u.curve)
    y = u.true_spread_bps
    rng = np.random.default_rng(seed + 1)

    obs, unobs = np.flatnonzero(u.observed), np.flatnonzero(~u.observed)
    perm = rng.permutation(obs)
    n_tr, n_cal = int(0.55 * len(obs)), int(0.25 * len(obs))
    tr, cal, te = perm[:n_tr], perm[n_tr:n_tr + n_cal], perm[n_tr + n_cal:]

    plain = Valuer(u.curve, u.settle, alpha, seed).fit(X[tr], y[tr], X[cal], y[cal])
    bank = plain.bank
    ratio = DensityRatio()
    w_cal_oof = ratio.fit_oof(X[np.r_[tr, cal]], X[unobs], seed=seed)[len(tr):]

    report: dict = {"config": {"n": n, "seed": seed, "alpha": alpha, "n_train": len(tr), "n_cal": len(cal),
                               "n_test_iid": len(te), "n_unlabelled_target": len(unobs)}}

    # ---- A: i.i.d. ---------------------------------------------------------------------
    var_a, _ = _variants(bank, tr, X, y, cal, te, alpha, None, include_shift=False)
    report["A_iid"] = {k: _summ(y[te], *(v[0], v[2], v[1]), alpha, X[te, LIQ_COL]) for k, v in var_a.items()}
    lo, med, hi, _ = plain.predict_spreads(X[te])
    pr = plain.spreads_to_prices([u.schedules[i] for i in te], lo, med, hi)
    true_px = np.array([plain.spreads_to_prices([u.schedules[i]], [y[i]], [y[i]], [y[i]])[0, 1] for i in te])
    report["A_iid"]["price_mae_pts"] = float(np.mean(np.abs(pr[:, 1] - true_px)))
    report["A_iid"]["price_mean_width_pts"] = float(np.mean(pr[:, 2] - pr[:, 0]))
    report["A_iid"]["price_space_coverage"] = coverage(true_px, pr[:, 0], pr[:, 2])

    # ---- B: illiquid covariate shift -----------------------------------------------------
    var_b, capped = _variants(bank, tr, X, y, cal, unobs, alpha, ratio, include_shift=True, w_cal_override=w_cal_oof)
    report["B_illiquid_shift"] = {k: _summ(y[unobs], v[0], v[2], v[1], alpha, X[unobs, LIQ_COL])
                                  for k, v in var_b.items()}
    report["B_illiquid_shift"]["frac_in_support"] = float(bank.in_support(X[unobs]).mean())
    report["B_illiquid_shift"]["weight_capped_points"] = int(capped)
    ess = effective_sample_size(w_cal_oof)
    report["B_illiquid_shift"]["weight_ess"] = ess
    report["B_illiquid_shift"]["weight_ess_ratio"] = ess / len(w_cal_oof)

    # ---- calibration curve ----------------------------------------------------------------
    curve = []
    for lvl in LEVELS:
        a = round(1 - lvl, 6)
        row = {"nominal": lvl}
        for tag, idx, rt, wc in (("iid", te, None, None), ("illiquid", unobs, ratio, w_cal_oof)):
            v, _ = _variants(bank, tr, X, y, cal, idx, a, rt, include_shift=rt is not None, w_cal_override=wc)
            row[f"{tag}_raw"] = coverage(y[idx], v["raw_quantile_regression"][0], v["raw_quantile_regression"][2])
            row[f"{tag}_cqr"] = coverage(y[idx], v["plain_cqr"][0], v["plain_cqr"][2])
            if rt is not None:
                row["illiquid_weighted_cqr"] = coverage(y[idx], v["weighted_cqr"][0], v["weighted_cqr"][2])
        curve.append(row)
    report["calibration_curve"] = curve

    # ---- C / D: regime shifts + live recalibration -----------------------------------------
    report["C_regime_stress"] = {"shock": "curve +100bps, spreads x1.25",
                                 **_regime_test(plain, "stress", seed + 1000, alpha, stress_n)}
    report["D_hard_world"] = {"shock": "sector shocks N(0,25bps) + 3% outliers",
                              **_regime_test(plain, "hard", seed + 2000, alpha, stress_n)}

    # ---- E: misspecified factor generator + live recalibration -----------------------------
    uf = generate_universe_factor(stress_n, seed + 3000)
    Xf, yf = build_features(uf.records, uf.schedules, uf.curve), uf.true_spread_bps
    obs_f = np.flatnonzero(uf.observed)
    fresh_f = obs_f[:min(300, len(obs_f))]
    rest_f = np.setdiff1d(np.arange(len(yf)), fresh_f)
    ratio_e = DensityRatio()
    w_cal_e = ratio_e.fit_oof(X[np.r_[tr, cal]], Xf[rest_f], seed=seed)[len(tr):]
    var_e, _ = _variants(bank, tr, X, y, cal, None, alpha, ratio_e, include_shift=True,
                         w_cal_override=w_cal_e, X_target_override=Xf[rest_f])
    v_e = Valuer(uf.curve, uf.settle, alpha, plain.seed, mondrian=plain.mondrian)
    v_e.bank, v_e.conformal = plain.bank, copy.deepcopy(plain.conformal)
    before_e = coverage(yf[rest_f], *v_e.predict_spreads(Xf[rest_f])[::2])
    v_e.recalibrate(Xf[fresh_f], yf[fresh_f])
    lo_e2, med_e2, hi_e2, _ = v_e.predict_spreads(Xf[rest_f])
    report["E_misspecified_generator"] = {
        "shock": "factor-driven DGP + rare jumps (misspecified)",
        **{k: _summ(yf[rest_f], v[0], v[2], v[1], alpha, Xf[rest_f, LIQ_COL]) for k, v in var_e.items()},
        "coverage_before_recalibration": before_e,
        "coverage_after_recalibration": coverage(yf[rest_f], lo_e2, hi_e2),
        "mae_bps": mae(yf[rest_f], med_e2),
        "n_fresh_labels": int(len(fresh_f)),
    }

    report["runtime_sec"] = time.perf_counter() - t0
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "report.json").write_text(json.dumps(report, indent=2))
        cols = ("nominal", "iid_raw", "iid_cqr", "illiquid_raw", "illiquid_cqr", "illiquid_weighted_cqr")
        rows = [",".join(cols)] + [",".join(f"{r[k]:.4f}" for k in cols) for r in curve]
        (d / "calibration_curve.csv").write_text("\n".join(rows) + "\n")
    return report
