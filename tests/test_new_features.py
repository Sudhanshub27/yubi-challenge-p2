import csv
import json

import numpy as np
import pytest

from valuation.conformal import ConformalCQR, MondrianCQR
from valuation.io import load_bonds, write_sample
from valuation.synthetic import SETTLE, generate_universe


def test_mondrian_equals_plain_with_single_bucket():
    rng = np.random.default_rng(0)
    y, lo, hi = rng.normal(size=300), np.full(300, -1.0), np.full(300, 1.0)
    g = rng.uniform(size=300)
    m = MondrianCQR(0.1, edges=[]).calibrate(y, lo, hi, groups=g)
    p = ConformalCQR(0.1).calibrate(y, lo, hi)
    a = m.widen(np.array([-1.0, -1.0]), np.array([1.0, 1.0]), groups=np.array([0.2, 0.9]))
    b = p.widen(np.array([-1.0, -1.0]), np.array([1.0, 1.0]))
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_mondrian_gives_per_bucket_coverage_under_heteroskedasticity():
    rng = np.random.default_rng(1)
    n = 6000
    g = rng.uniform(size=n)
    y = rng.normal(size=n) * (0.3 + 3.0 * g)              # noise grows with g, model ignores it
    lo, hi = np.full(n, -1.0), np.full(n, 1.0)
    cal, te = slice(0, 3000), slice(3000, n)
    edges = [0.25, 0.5, 0.75]
    cov = {}
    for name, c in (("plain", ConformalCQR(0.1)), ("mondrian", MondrianCQR(0.1, edges))):
        c.calibrate(y[cal], lo[cal], hi[cal], groups=g[cal])
        l, h = c.widen(lo[te], hi[te], groups=g[te])
        b = np.digitize(g[te], edges)
        cov[name] = [np.mean((y[te][b == k] >= l[b == k]) & (y[te][b == k] <= h[b == k])) for k in range(4)]
    assert max(abs(np.array(cov["mondrian"]) - 0.9)) < 0.04
    assert max(abs(np.array(cov["plain"]) - 0.9)) > 0.04   # plain conformal is only marginal


def test_mondrian_small_bucket_falls_back_to_pooled():
    rng = np.random.default_rng(2)
    y, lo, hi = rng.normal(size=200), np.full(200, -1.0), np.full(200, 1.0)
    g = np.r_[np.zeros(195), np.ones(5)]                  # bucket 1 has only 5 points
    m = MondrianCQR(0.1, edges=[0.5], min_bucket=50).calibrate(y, lo, hi, groups=g)
    q = m.correction(groups=np.array([1.0]))
    p = ConformalCQR(0.1).calibrate(y, lo, hi).correction()
    assert q[0] == p[0]


def test_hard_regime_generates_and_differs_from_base():
    a, b = generate_universe(800, 4), generate_universe(800, 4, regime="hard")
    assert not np.allclose(a.true_spread_bps, b.true_spread_bps) and np.isfinite(b.true_spread_bps).all()


def test_sample_csv_roundtrip_and_validation(tmp_path):
    f = tmp_path / "b.csv"
    write_sample(str(f), n=300, n_labelled=60)
    recs, labels, ids = load_bonds(str(f), SETTLE)
    assert len(recs) == 300 and int((~np.isnan(labels)).sum()) == 60 and len(set(ids)) == 300
    rows = list(csv.DictReader(open(f)))
    rows[0]["coupon"] = "8.5"                              # percent instead of decimal
    rows[1]["rating"] = "XYZ"
    rows[2]["maturity"] = "2020-01-01"
    with open(tmp_path / "bad.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)
    with pytest.raises(ValueError) as e:
        load_bonds(str(tmp_path / "bad.csv"), SETTLE)
    msg = str(e.value)
    assert "line 2" in msg and "line 3" in msg and "line 4" in msg


def test_missing_columns_rejected(tmp_path):
    f = tmp_path / "m.csv"
    f.write_text("maturity,coupon\n2030-01-01,0.08\n")
    with pytest.raises(ValueError, match="missing required columns"):
        load_bonds(str(f), SETTLE)


def test_value_csv_end_to_end(tmp_path):
    from valuation.service import value_csv
    f = tmp_path / "b.csv"
    write_sample(str(f), n=500, n_labelled=300)
    info = value_csv(str(f), str(tmp_path / "out.csv"))
    assert info["model_source"] == "csv_labels" and info["n_bonds"] == 500
    rows = list(csv.DictReader(open(tmp_path / "out.csv")))
    assert len(rows) == 500
    for r in rows:
        assert float(r["price_lo"]) <= float(r["price_pt"]) <= float(r["price_hi"])


def test_value_csv_without_labels_uses_fallback(tmp_path):
    from valuation.service import value_csv
    f = tmp_path / "b.csv"
    write_sample(str(f), n=60, n_labelled=0)
    assert value_csv(str(f), str(tmp_path / "o.csv"))["model_source"] == "synthetic_fallback"


def test_multiseed_aggregation_and_cache(tmp_path):
    from valuation.multiseed import flatten, run_multiseed, to_markdown
    s = run_multiseed([1, 2], n=1800, cache_dir=str(tmp_path), stress_n=1200)
    assert s["n_seeds"] == 2 and "A_iid.plain_cqr.coverage" in s["aggregate"]
    assert s["aggregate"]["A_iid.plain_cqr.coverage"]["std"] >= 0
    assert len(list(tmp_path.glob("*.json"))) == 2
    s2 = run_multiseed([1, 2], n=1800, cache_dir=str(tmp_path), stress_n=1200)   # served from cache
    assert s2["aggregate"] == s["aggregate"]
    assert "Paired differences" in to_markdown(s)
    assert flatten({"a": {"b": [1, {"c": 2}]}}) == {"a.b.0": 1.0, "a.b.1.c": 2.0}


def test_engine_mondrian_option_keeps_invariants(fitted):
    u, X, y, v = fitted
    obs = np.flatnonzero(u.observed)
    h = int(len(obs) * 0.6)
    from valuation.engine import Valuer
    m = Valuer(u.curve, u.settle, 0.1, 11, mondrian=True).fit(X[obs[:h]], y[obs[:h]], X[obs[h:]], y[obs[h:]])
    for o in m.value(u.records[:200]):
        assert o.price_lo <= o.price_pt <= o.price_hi


def test_mondrian_discrete_sector_coverage_under_sector_heteroskedasticity():
    rng = np.random.default_rng(10)
    n = 6000
    sectors = rng.integers(0, 6, size=n)
    scales = np.array([0.4, 0.8, 1.2, 2.0, 3.0, 4.5])
    y = rng.normal(size=n) * scales[sectors]
    lo, hi = np.full(n, -1.0), np.full(n, 1.0)
    cal, te = slice(0, 3000), slice(3000, n)

    plain = ConformalCQR(0.1).calibrate(y[cal], lo[cal], hi[cal])
    pl, ph = plain.widen(lo[te], hi[te])
    plain_cov = [np.mean((y[te][sectors[te] == s] >= pl[sectors[te] == s])
                         & (y[te][sectors[te] == s] <= ph[sectors[te] == s])) for s in range(6)]

    mond = MondrianCQR(0.1, edges=None).calibrate(y[cal], lo[cal], hi[cal], groups=sectors[cal])
    ml, mh = mond.widen(lo[te], hi[te], groups=sectors[te])
    mond_cov = [np.mean((y[te][sectors[te] == s] >= ml[sectors[te] == s])
                        & (y[te][sectors[te] == s] <= mh[sectors[te] == s])) for s in range(6)]

    assert max(abs(np.array(mond_cov) - 0.9)) < 0.05
    assert max(abs(np.array(plain_cov) - 0.9)) > 0.08


def test_mondrian_discrete_small_sector_falls_back_to_pooled():
    rng = np.random.default_rng(12)
    y, lo, hi = rng.normal(size=200), np.full(200, -1.0), np.full(200, 1.0)
    groups = np.r_[np.zeros(192, dtype=int), np.full(8, 5, dtype=int)]
    m = MondrianCQR(0.1, edges=None, min_bucket=50).calibrate(y, lo, hi, groups=groups)
    q = m.correction(groups=np.array([5]))
    p = ConformalCQR(0.1).calibrate(y, lo, hi).correction()
    assert q[0] == p[0]


def test_valuer_mondrian_by_sector_guarantees_and_validation(fitted):
    from valuation.engine import Valuer
    from valuation.metrics import coverage
    u, X, y, _ = fitted
    obs = np.flatnonzero(u.observed)
    h = int(len(obs) * 0.6)
    m = Valuer(u.curve, u.settle, 0.10, 11, mondrian=True, mondrian_by="sector").fit(
        X[obs[:h]], y[obs[:h]], X[obs[h:]], y[obs[h:]]
    )
    vals = m.value(u.records[:200])
    assert all(o.price_lo <= o.price_pt <= o.price_hi for o in vals)

    unobs = np.flatnonzero(~u.observed)
    lo, _, hi, _ = m.predict_spreads(X[unobs])
    sec = X[unobs, 1].astype(int)
    for s in range(6):
        mask = sec == s
        if mask.sum() >= 100:
            assert coverage(y[unobs][mask], lo[mask], hi[mask]) >= 0.83

    with pytest.raises(ValueError, match="mondrian_by"):
        Valuer(u.curve, u.settle, 0.10, 11, mondrian=True, mondrian_by="invalid")


def test_html_report_created_and_contains_scenarios(tmp_path):
    from valuation.evaluate import run_evaluation
    from valuation.report_html import render_html_report

    run_evaluation(n=600, seed=7, alpha=0.10, out_dir=str(tmp_path), stress_n=400)
    out = render_html_report(tmp_path / "report.json", tmp_path / "calibration_curve.csv", tmp_path / "report.html")
    assert out.exists()
    html_text = out.read_text(encoding="utf-8")
    for name in ("A_iid", "B_illiquid_shift", "C_regime_stress", "D_hard_world"):
        assert name in html_text
    assert "<svg" in html_text
    assert "Weight ESS" in html_text
    assert "http://" not in html_text and "https://" not in html_text


def test_load_bonds_rejects_nan_inf_duplicate_id_bad_secured_and_truncated_rows(tmp_path):
    hdr = "id,maturity,coupon,freq,basis,rating,sector,issue_size_cr,secured,days_since_trade,trades_30d,spread_bps\n"
    cases = [
        ("nan_size", hdr + "B1,2030-01-01,0.08,2,30E/360,AAA,Banking,nan,1,10,5,50\n"),
        ("inf_days", hdr + "B1,2030-01-01,0.08,2,30E/360,AAA,Banking,500,1,inf,5,50\n"),
        ("nan_spread", hdr + "B1,2030-01-01,0.08,2,30E/360,AAA,Banking,500,1,10,5,nan\n"),
        ("inf_spread", hdr + "B1,2030-01-01,0.08,2,30E/360,AAA,Banking,500,1,10,5,inf\n"),
        ("dup_id", hdr + "B1,2030-01-01,0.08,2,30E/360,AAA,Banking,500,1,10,5,50\n"
                       + "B1,2031-01-01,0.08,2,30E/360,AA,Banking,500,1,10,5,80\n"),
        ("bad_secured", hdr + "B1,2030-01-01,0.08,2,30E/360,AAA,Banking,500,2,10,5,50\n"),
        ("truncated", hdr + "B1,2030-01-01,0.08\n"),
    ]
    for name, body in cases:
        p = tmp_path / f"{name}.csv"
        p.write_text(body)
        with pytest.raises(ValueError, match="line "):
            load_bonds(str(p), SETTLE)


def test_shift_aware_recalibrate_and_stream_update(fitted):
    from valuation.engine import Valuer
    from valuation.features import build_features
    from valuation.metrics import coverage
    _, _, _, v = fitted
    us = generate_universe(3000, seed=88, regime="stress")
    Xs, ys = build_features(us.records, us.schedules, us.curve), us.true_spread_bps
    obs, unobs = np.flatnonzero(us.observed), np.flatnonzero(~us.observed)
    v2 = Valuer(us.curve, us.settle, 0.10, 0)
    v2.bank, v2.conformal = v.bank, v.conformal

    v2.recalibrate(Xs[obs[:300]], ys[obs[:300]], X_unlabelled=Xs[unobs])
    assert v2.ratio is not None

    for start in range(300, 600, 100):
        v2.stream_update(Xs[obs[start:start + 100]], ys[obs[start:start + 100]], max_window=300)
    lo, _, hi, _ = v2.predict_spreads(Xs[unobs])
    assert coverage(ys[unobs], lo, hi) >= 0.86


def test_cli_value_custom_settle_curve_and_recency_split(tmp_path):
    import subprocess
    import sys
    f = tmp_path / "b.csv"
    write_sample(str(f), n=500, n_labelled=250)
    out_dir = tmp_path / "out"
    res = subprocess.run(
        [sys.executable, "-m", "valuation", "value", "--input", str(f), "--out", str(out_dir),
         "--settle", "2026-12-01", "--curve-beta0", "0.08", "--recency-split"],
        capture_output=True, text=True, check=True, env={"PYTHONPATH": "src"},
    )
    meta = json.loads(res.stdout)
    assert meta["model_source"] == "csv_labels"
    assert (out_dir / "valuations.csv").exists()


def test_generate_universe_factor_finite_deterministic_and_independent():
    from valuation.daycount import DayCount
    from valuation.synthetic import generate_universe_factor

    a = generate_universe_factor(300, seed=5)
    b = generate_universe_factor(300, seed=5)
    c = generate_universe_factor(300, seed=6)
    base = generate_universe(300, seed=5)

    assert np.isfinite(a.true_spread_bps).all() and np.all(a.true_spread_bps >= 5.0)
    assert np.array_equal(a.true_spread_bps, b.true_spread_bps)
    assert np.array_equal(a.observed, b.observed)
    assert not np.allclose(a.true_spread_bps, c.true_spread_bps)
    assert not np.allclose(a.true_spread_bps, base.true_spread_bps)
    assert all(isinstance(r.bond.basis, DayCount) for r in a.records)


def test_scenario_e_misspecified_generator_keys():
    from valuation.evaluate import run_evaluation

    rep = run_evaluation(n=1200, seed=7, alpha=0.10, out_dir=None, stress_n=800)
    assert "E_misspecified_generator" in rep
    e = rep["E_misspecified_generator"]
    for m in ("raw_quantile_regression", "plain_cqr", "weighted_cqr", "gaussian_baseline", "comps_baseline"):
        assert m in e
        assert {"coverage", "mean_width_bps", "interval_score"} <= set(e[m])
        assert np.isfinite([e[m]["coverage"], e[m]["mean_width_bps"], e[m]["interval_score"]]).all()
    assert 0.0 <= e["coverage_before_recalibration"] <= 1.0
    assert 0.0 <= e["coverage_after_recalibration"] <= 1.0
    assert e["n_fresh_labels"] > 0
