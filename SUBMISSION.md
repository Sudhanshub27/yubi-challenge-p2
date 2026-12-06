**Submission Header:** Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate Name:** Sudhanshu Batra
- **Institution & Roll Identifier:** VIT Vellore | 23BBS0133
- **GitHub Repository Link:** https://github.com/Sudhanshub27/yubi-challenge-p2
- **Target Commit Hash:** e6834568db6e1251956005cd6301790d8129a371

## 1. Problem Definition
Illiquid bonds trade rarely and lack reliable quotes. We infer fair clean prices from comparable recently traded bonds with a finite-sample confidence interval.

## 2. Solution Approach with usecase
1. **Input:** Term-sheet and liquidity fields (`days_since_trade`, `trades_30d`, `issue_size_cr`, `rating`, `sector`) via CSV, CLI, or UI.
2. **Spread + Uncertainty:** Engine predicts credit spread and a calibrated spread interval.
3. **Pricing:** Spreads map to yields and clean prices (`price_lo | price_pt | price_hi`, 90%), with `in_support` flag.
4. **Live Adaptation:** Fresh trades recalibrate intervals (`recalibrate` / `stream_update`) without retraining.

**Trade-off:** Predicting spread keeps pricing maths exact and target stationary; split conformal reserves a calibration set for distribution-free coverage.

## 3. User Interface Design
- **CLI / CSV:** `run`, `value`, `multiseed`, `make-sample` (`--settle`, `--alpha`, `--curve-*`, `--recency-split`, `--mondrian-by`).
- **Report & UI:** `--html` renders self-contained `results/report.html` (SVG calibration curve, ablation table, ESS, C/D bars); `ui` serves a zero-dependency web workbench (live pricer, liquidity sweep, CSV upload, stress simulator).

## 4. System Architecture & Technical Approach
- **Formulation:** `s(x) = y(x) - g(T)` (`g` = Nelson-Siegel curve); `P(y) = sum CF_k (1+y/f)^-(w+k) - accrued`, strictly decreasing in `y`.
- **Models (`models.py`):** 13 `HistGradientBoostingRegressor` quantile models (pinball loss, monotone `rating`, interpolated arbitrary `alpha`, categorical `sector`), sorted to prevent crossing.
- **Calibration (`conformal.py`):** Split CQR (`E = max(lo-y, y-hi)`), pre-sorted lookup, OOF logistic density ratio `w(x)` in `[0.01, 50]` (ESS tracked), liquidity/sector Mondrian, sliding-window updates.
- **Pricing (`pricing.py`, `cashflows.py`, `daycount.py`):** Brent price-to-yield, vectorised batch discounting, cached EOM-aware schedules (`30E/360`, `ACT/365F`, `ACT/ACT`).

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants (75 tests):** `0<=spread_lo<=spread_pt<=spread_hi`; `price_lo<=price_pt<=price_hi`; no quantile crossing or CQR inversion; monotone spread vs `rating`; price decreasing in yield; par=100; zero-coupon closed form; round trip `<1e-10`; price/spread coverage parity; determinism; uniform==split conformal; Mondrian coverage; real `DayCount` enums.
- **Edge Cases & Concurrency:** Coupon-date settlement, matured/3-day/zero-coupon bonds, negative yields, out-of-support flags, CSV `NaN`/`Inf`/duplicate-ID/truncated-row rejection, HTML/UI endpoints, shocks. Inference is read-only and thread-safe.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.12, 20 seeds, 8,000 synthetic bonds each (heavy-tailed, liquidity-dependent noise), nominal 90%. Mean ± std:

| Method | A i.i.d. cov. | B / E shift cov. | B / E width (bps) | Worst-tercile gap |
|---|---|---|---|---|
| Raw quantile reg. | 0.819 ± 0.012 | 0.810 ± 0.014 | 69 | 0.112 |
| Gaussian by rating | 0.908 ± 0.012 | 0.860 ± 0.010 | 74 | 0.083 |
| Comps baseline | 0.898 ± 0.011 | 0.843 ± 0.013 | 117 | 0.118 |
| Plain CQR | 0.900 ± 0.014 | 0.887 ± 0.010 | 82 | 0.034 |
| Weighted CQR | n/a | 0.911 ± 0.024 | 89 | 0.032 |
| Mondrian CQR | n/a | 0.893 ± 0.013 | 83 | 0.030 |
| E factor DGP (plain / wtd) | n/a | 0.561 / 0.624 | 94 / 105 | 0.395 / 0.343 |

- **Paired Tests (n=20):** Weighted − plain B `+0.024` (t=4.4); plain CQR − raw QR `+0.077` (t=29.6); Mondrian gap t=-1.0.
- **Shocks (300 labels):** C `0.847->0.897`; D `0.814->0.896`; E `0.561->0.906` (E IS: raw `393.4`, plain `341.7`, wtd `293.3`, Gauss `550.1`, comps `875.8`).
- **Price & Latency (seed 7):** MAE `0.695` pts, width `3.152` pts. Dev machine (Intel i5-13420H, 12 vCPUs): p50 `5.56` ms, batch `35,108` bonds/s.

## 7. Trade-Off Analysis & Scalability Limits
- **Statistical:** OOF weighting fixes illiquid under-coverage but raises variance (std `0.024` vs `0.010`) and widens intervals ~8%; clipping trades strictness for variance. Scenario E shows weighting cannot fix misspecified `P(Y|X)` factor/jump regimes (`0.624`), requiring live recalibration (`0.906`).
- **10x Scale:** Pre-sorted lookup, cached schedules, and vectorised pricing reach `35k` bonds/s; bottlenecks are 13 sequential GBM fits and single-row dispatch (remediation: parallel fits, `Valuer.save`/`load`).

## 8. AI Assistance Audit Log
- **Tools:** Claude (scaffold, base tests), Google Antigravity (Docker proof, sector-Mondrian, HTML/UI, adversarial review, Scenario E).
- **Flaw 1:** AI test asserted price `1e6` is unsolvable; near `y/f=-1` prices diverge, so a root exists. Fix: test price `0`.
- **Flaw 2:** `rng.choice(list(DayCount))` returned numpy strings, breaking `basis is DayCount.X`. Fix: sample indices, coerce in `Bond.__post_init__`, add test.
- **Flaw 3:** `ConformalCQR.widen` inverted intervals (`lo>hi`) when `q<0`, and `io.py` accepted `NaN`/`Inf` and duplicate IDs. Fix: midpoint-clamped `_apply_correction`, `predict_spreads` ordering, finiteness/ID checks.
