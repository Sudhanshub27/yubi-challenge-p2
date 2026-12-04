# Multi-seed results (20 seeds, 8000 bonds, nominal 0.90)

| Method | Coverage | Width (bps) | Interval score | Worst tercile gap | Seeds within 0.02 |
|---|---|---|---|---|---|
| A_iid.plain_cqr | 0.901 ± 0.013 | 78.7 ± 2.4 | 100.2 | 0.027 ± 0.011 | 90% |
| A_iid.raw_quantile_regression | 0.815 ± 0.013 | 65.0 ± 1.6 | 105.5 | 0.104 ± 0.013 | 0% |
| A_iid.gaussian_baseline | 0.909 ± 0.010 | 74.0 ± 2.9 | 103.3 | 0.046 ± 0.014 | 80% |
| A_iid.comps_baseline | 0.898 ± 0.011 | 117.0 ± 3.0 | 156.6 | 0.038 ± 0.015 | 90% |
| B_illiquid_shift.raw_quantile_regression | 0.807 ± 0.011 | 69.1 ± 2.1 | 119.1 | 0.116 ± 0.017 | 0% |
| B_illiquid_shift.plain_cqr | 0.886 ± 0.010 | 82.8 ± 2.5 | 112.3 | 0.034 ± 0.015 | 65% |
| B_illiquid_shift.weighted_cqr | 0.907 ± 0.026 | 88.7 ± 8.0 | 112.9 | 0.032 ± 0.016 | 55% |
| B_illiquid_shift.mondrian_cqr | 0.889 ± 0.012 | 83.6 ± 2.6 | 112.4 | 0.031 ± 0.016 | 80% |
| B_illiquid_shift.mondrian_weighted_cqr | 0.908 ± 0.026 | 89.5 ± 8.2 | 113.4 | 0.035 ± 0.018 | 55% |
| B_illiquid_shift.gaussian_baseline | 0.861 ± 0.009 | 73.7 ± 2.6 | 119.0 | 0.082 ± 0.015 | 0% |
| B_illiquid_shift.comps_baseline | 0.843 ± 0.013 | 117.0 ± 3.0 | 193.1 | 0.118 ± 0.017 | 0% |

## Paired differences (same seed)

| Comparison | Mean diff | Std | t | n |
|---|---|---|---|---|
| B coverage: weighted - plain CQR | +0.0204 | 0.0294 | 3.1 | 20 |
| B coverage: plain CQR - raw QR | +0.0795 | 0.0113 | 31.5 | 20 |
| B coverage: plain CQR - Gaussian | +0.0256 | 0.0105 | 10.9 | 20 |
| A coverage: plain CQR - raw QR | +0.0868 | 0.0131 | 29.5 | 20 |
| B worst-tercile gap: mondrian - plain | -0.0025 | 0.0161 | -0.7 | 20 |
| B worst-tercile gap: weighted - plain | -0.0021 | 0.0155 | -0.6 | 20 |

## Regime shifts (live recalibration with 300 fresh labels)

* C_regime_stress: coverage 0.846 ± 0.026 -> 0.898 ± 0.012
* D_hard_world: coverage 0.815 ± 0.046 -> 0.897 ± 0.017
