**Submission Header:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Sudhanshu Batra
**Institution & Roll Identifier:** VIT Vellore | 23BBS0133
**GitHub Repository Link:** https://github.com/Sudhanshub27/yubi-challenge-p2
**Target Commit Hash:** ccb8f5e65180c6e1af22a2be793de97316390e16

## 1. Problem Definition
Bonds that rarely trade lack reliable market prices. We infer fair clean prices from recently traded comparables with a finite-sample confidence interval.

## 2. Solution Approach with usecase
1. Analyst supplies term-sheet and liquidity fields (days since trade, trades, size, rating, sector) via CSV/API.
2. Engine predicts credit spread and a calibrated interval.
3. Spreads convert to yields and clean prices (`price_lo | price_pt | price_hi`, 90%), with extrapolation flag.
4. Fresh trades recalibrate intervals live without retraining.

Trade-offs: predicting spread keeps pricing maths exact and target stationary; conformal calibration uses a held-out split for distribution-free finite-sample coverage.

## 3. User Interface Design
CLI/CSV (`value`, `run`, `multiseed`), `--html` generating `results/report.html` (SVG calibration curve, ablation table, ESS, C/D bars), and zero-dependency `ui` web workbench (live bond pricer, liquidity sweep, CSV upload, stress simulator).

## 4. System Architecture & Technical Approach
**Formulation.** s(x) = y(x) - g(T), g = Nelson-Siegel zero curve. P(y) = sum CF_k (1+y/f)^-(w+k) - accrued, strictly decreasing in y.
**Models.** 13 `HistGradientBoostingRegressor` quantile models (pinball loss, monotone rating constraint, interpolated arbitrary `alpha`), crossing removed by sorting; native categorical sector support.
**Calibration.** Conformalized quantile regression: score E = max(lo - y, y - hi); pre-sorted lookup; out-of-fold logistic density-ratio w(x) (clipped [0.01, 50], ESS tracked) for weighted CQR; optional Mondrian (liquidity or sector) and streaming window updates.
**Pricing.** Brent price-to-yield, vectorised batch discounting, cached EOM-aware schedules (30E/360, ACT/365F, ACT/ACT).

## 5. Invariants, Concurrency & Edge Conditions
Tested invariants: 0 <= spread_lo <= spread_pt <= spread_hi; price_lo <= price_pt <= price_hi; no quantile crossing or negative-q CQR inversion; monotone spread vs rating; price strictly decreasing in yield; par bond = 100; zero-coupon closed form; price-yield round trip < 1e-10; price coverage == spread coverage; seed determinism; uniform-weight == split conformal; liquidity/sector Mondrian per-bucket coverage; real `DayCount` enums.
Edge cases: coupon-date settlement, matured bonds, 3-day maturity, zero-coupon, negative yields, extreme size/coupon/40-year out-of-support flags, CSV `NaN`/`Inf`/duplicate-ID/truncated-row rejection, HTML/UI endpoints, regime shock. Inference is read-only, so concurrent calls are safe.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12, one CPU core, 20 seeds, 8,000 synthetic bonds each (heavy-tailed, liquidity-dependent noise), target 90%. Mean ± std:

| Method | A i.i.d. cov. | B illiquid cov. | B width (bps) | B worst-tercile gap |
|---|---|---|---|---|
| Raw quantile reg. | 0.819 ± 0.012 | 0.810 ± 0.014 | 69 | 0.112 |
| Gaussian by rating | 0.908 ± 0.012 | 0.860 ± 0.010 | 74 | 0.083 |
| Comps baseline | 0.898 ± 0.011 | 0.843 ± 0.013 | 117 | 0.118 |
| Plain CQR | 0.900 ± 0.014 | 0.887 ± 0.010 | 82 | 0.034 |
| Weighted CQR | n/a | 0.911 ± 0.024 | 89 | 0.032 |
| Mondrian CQR | n/a | 0.893 ± 0.013 | 83 | 0.030 |
| E factor DGP (plain / wtd) | n/a | 0.561 / 0.624 | 94 / 105 | 0.395 / 0.343 |

Paired tests: weighted - plain B +0.024 (t = 4.4); plain CQR - raw QR +0.077 (t = 29.6); Mondrian gap diff t = -1.0 (n=20). Shocks (300 fresh labels): C 0.847->0.897; D 0.814->0.896; E 0.561->0.906 (E IS: raw 393.4, plain 341.7, wtd 293.3, Gauss 550.1, comps 875.8). Price (seed 7): MAE 0.695 pts, width 3.152 pts. Dev machine (Intel i5-13420H, 12 vCPUs): latency p50 5.56 ms, batch 35,108 bonds/s.

## 7. Trade-Off Analysis & Scalability Limits
OOF weighting removes illiquid under-coverage but raises seed-to-seed variance (std 0.024 vs 0.010) and widens intervals ~8%; clipping trades strict guarantees for variance. Scenario E shows covariate-shift weighting cannot fix misspecified $P(Y\mid X)$ factor/jump regimes (`0.624`), requiring live recalibration (`0.906`). Pre-sorted lookup, cached schedules, and vectorised pricing lift batch throughput to 35k bonds/s; 10x scale bottlenecks are 13 sequential GBM fits and single-row sklearn dispatch (remediation: parallel fits, `Valuer.save`/`load`).

## 8. AI Assistance Audit Log
Tools: Claude (scaffold, tests), Google Antigravity (Docker verification, sector-Mondrian CQR, HTML report, adversarial review).
Flaw 1: AI-written test claimed price 1e6 is unsolvable; near y/f = -1 prices diverge, so a root exists. Fix: test price 0.
Flaw 2: `rng.choice(list(DayCount))` returned numpy strings, breaking `basis is DayCount.X` checks. Fix: sample indices, coerce in `Bond.__post_init__`, add regression test.
Flaw 3: `ConformalCQR.widen` inverted intervals (`lo > hi`) when `q < 0`, and `io.py` accepted `NaN`/`Inf` and duplicate IDs. Fix: midpoint-clamped `_apply_correction`, `Valuer.predict_spreads` ordering, and finiteness/ID checks in `load_bonds`.
