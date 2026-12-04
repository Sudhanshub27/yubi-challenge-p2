# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Sudhanshu Batra
**Institution & Roll Identifier:** VIT Vellore | 23BBS0133
**GitHub Repository Link:** https://github.com/Sudhanshub27/yubi-challenge-p2
**Target Commit Hash:** <TODO: SHA frozen before Sunday 5:00 PM IST>

## 1. Problem Definition
Bonds that rarely trade lack reliable market prices. We infer fair clean prices from recently traded comparables with a finite-sample confidence interval.

## 2. Solution Approach with usecase
1. Analyst supplies term-sheet and liquidity fields (days since trade, trades, size, rating, sector) via CSV/API.
2. Engine predicts credit spread and a calibrated interval.
3. Spreads convert to yields and clean prices (`price_lo | price_pt | price_hi`, 90%), with extrapolation flag.
4. Fresh trades recalibrate intervals live without retraining.

Trade-offs: predicting spread keeps pricing maths exact and target stationary; conformal calibration uses a held-out split for distribution-free finite-sample coverage.

## 3. User Interface Design
CLI/CSV (`value`, `run`, `multiseed`) and `--html` generating self-contained `results/report.html` (inline SVG calibration curve, ablation table, C/D bars).

## 4. System Architecture & Technical Approach
**Formulation.** s(x) = y(x) - g(T), g = Nelson-Siegel zero curve. P(y) = sum CF_k (1+y/f)^-(w+k) - accrued, strictly decreasing in y.
**Models.** 13 `HistGradientBoostingRegressor` quantile models (pinball loss), crossing removed by sorting; native categorical sector support.
**Calibration.** Conformalized quantile regression: score E = max(lo - y, y - hi); correction = ceil((n+1)(1-a))-th smallest score. Labels exist only for recently traded bonds, so illiquid targets are covariate-shifted: a logistic density-ratio w(x) feeds weighted conformal prediction (Tibshirani 2019), weights clipped to [0.01, 50]. Optional Mondrian (per-liquidity-quartile) calibration.
**Pricing.** Brent price-to-yield, vectorised discounting, 30E/360, ACT/365F, ACT/ACT, EOM-aware backward schedules.

## 5. Invariants, Concurrency & Edge Conditions
Tested invariants: price_lo <= price_pt <= price_hi; spreads >= 0; no quantile crossing; price strictly decreasing in yield; par bond on coupon date = 100; zero-coupon closed form; price-yield round trip < 1e-10; price-space coverage == spread-space coverage; seed determinism; uniform-weight conformal == standard split conformal; Mondrian per-bucket coverage; every bond basis is a real enum member.
Edge cases: settlement on coupon date, matured bonds, 3-day maturity, zero-coupon, negative yields, 40-year bond flagged out-of-support, malformed CSV rows (line-numbered errors), regime shock. Inference is read-only, so concurrent calls are safe.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12, one CPU core, 20 seeds, 8,000 synthetic bonds each (heavy-tailed, liquidity-dependent noise), target 90%. Mean ± std:

| Method | A i.i.d. cov. | B illiquid cov. | B width (bps) | B worst-tercile gap |
|---|---|---|---|---|
| Raw quantile reg. | 0.815 ± 0.013 | 0.807 ± 0.011 | 69 | 0.116 |
| Gaussian by rating | 0.909 ± 0.010 | 0.861 ± 0.009 | 74 | 0.082 |
| Comps baseline | 0.898 ± 0.011 | 0.843 ± 0.013 | 117 | 0.118 |
| Plain CQR | 0.901 ± 0.013 | 0.886 ± 0.010 | 83 | 0.034 |
| Weighted CQR | n/a | 0.907 ± 0.026 | 89 | 0.032 |
| Mondrian CQR | n/a | 0.889 ± 0.012 | 84 | 0.031 |

Paired tests: weighted - plain coverage on illiquid bonds +0.020 (t = 3.1, n = 20); plain CQR - raw QR +0.080 (t = 31.5). Mondrian's gap reduction is not significant (t = -0.7). Regime shocks (300 fresh labels): +100 bps curve shock 0.846 -> 0.898; sector shocks plus outliers 0.815 -> 0.897. Price space (seed 7): MAE 0.701 pts, width 3.181 pts. Latency per bond p50 5.48 ms; batch 15,428 bonds/s.

## 7. Trade-Off Analysis & Scalability Limits
Weighting removes illiquid under-coverage but doubles seed-to-seed variance (std 0.026 vs 0.010) and widens intervals about 7%; clipping trades guarantee strictness for variance. Mondrian costs little but added nothing significant here. At 10x scale, 13 sequential GBM fits and per-bond Python schedule building dominate; remediation: parallel fits, cached schedules, vectorised pricing, batch serving. Main limitation: synthetic data; real coverage depends on real exchangeability.

## 8. AI Assistance Audit Log
Tools: Claude (scaffold, tests), Google Antigravity (Docker verification, sector-Mondrian CQR, HTML report, adversarial review).
Flaw 1: AI-written test claimed price 1e6 is unsolvable; near y/f = -1 prices diverge, so a root exists. Fix: test price 0.
Flaw 2: `rng.choice(list(DayCount))` returned numpy strings, breaking `basis is DayCount.X` checks. Fix: sample indices, coerce in `Bond.__post_init__`, add regression test.
Flaw 3: `ConformalCQR.widen` inverted intervals (`lo > hi`) when `q < 0`, and `io.py` accepted `NaN`/`Inf` and duplicate IDs. Fix: midpoint-clamped `_apply_correction`, `Valuer.predict_spreads` ordering, and finiteness/ID checks in `load_bonds`.
