# Multi-seed results (20 seeds, 8000 bonds, nominal 0.90)

| Method | Coverage | Width (bps) | Interval score | Worst tercile gap | Seeds within 0.02 |
|---|---|---|---|---|---|
| A_iid.plain_cqr | 0.900 ± 0.014 | 77.6 ± 2.3 | 99.1 | 0.026 ± 0.010 | 90% |
| A_iid.raw_quantile_regression | 0.819 ± 0.012 | 64.3 ± 1.8 | 104.2 | 0.102 ± 0.011 | 0% |
| A_iid.gaussian_baseline | 0.908 ± 0.012 | 74.0 ± 2.8 | 103.5 | 0.046 ± 0.014 | 90% |
| A_iid.comps_baseline | 0.898 ± 0.011 | 117.0 ± 3.0 | 156.6 | 0.038 ± 0.015 | 90% |
| B_illiquid_shift.raw_quantile_regression | 0.810 ± 0.014 | 68.7 ± 2.2 | 118.1 | 0.112 ± 0.023 | 0% |
| B_illiquid_shift.plain_cqr | 0.887 ± 0.010 | 82.0 ± 2.6 | 111.6 | 0.034 ± 0.016 | 70% |
| B_illiquid_shift.weighted_cqr | 0.911 ± 0.024 | 88.6 ± 7.0 | 112.1 | 0.032 ± 0.014 | 45% |
| B_illiquid_shift.mondrian_cqr | 0.893 ± 0.013 | 83.4 ± 2.8 | 111.6 | 0.030 ± 0.018 | 85% |
| B_illiquid_shift.mondrian_weighted_cqr | 0.913 ± 0.025 | 89.7 ± 7.4 | 112.7 | 0.034 ± 0.017 | 45% |
| B_illiquid_shift.gaussian_baseline | 0.860 ± 0.010 | 73.7 ± 2.6 | 119.3 | 0.083 ± 0.015 | 0% |
| B_illiquid_shift.comps_baseline | 0.843 ± 0.013 | 117.0 ± 3.0 | 193.1 | 0.118 ± 0.017 | 0% |
| E_misspecified_generator.raw_quantile_regression | 0.472 ± 0.213 | 80.8 ± 7.7 | 393.4 | 0.485 ± 0.229 | 0% |
| E_misspecified_generator.plain_cqr | 0.561 ± 0.225 | 94.2 ± 7.9 | 341.7 | 0.395 ± 0.250 | 0% |
| E_misspecified_generator.weighted_cqr | 0.624 ± 0.173 | 104.8 ± 23.4 | 293.3 | 0.343 ± 0.210 | 0% |
| E_misspecified_generator.gaussian_baseline | 0.441 ± 0.224 | 73.7 ± 2.4 | 550.1 | 0.494 ± 0.225 | 0% |
| E_misspecified_generator.comps_baseline | 0.496 ± 0.190 | 117.0 ± 3.0 | 875.8 | 0.458 ± 0.200 | 0% |

## Paired differences (same seed)

| Comparison | Mean diff | Std | t | n |
|---|---|---|---|---|
| B coverage: weighted - plain CQR | +0.0241 | 0.0247 | 4.4 | 20 |
| B coverage: plain CQR - raw QR | +0.0772 | 0.0117 | 29.6 | 20 |
| B coverage: plain CQR - Gaussian | +0.0276 | 0.0121 | 10.2 | 20 |
| A coverage: plain CQR - raw QR | +0.0817 | 0.0164 | 22.4 | 20 |
| B worst-tercile gap: mondrian - plain | -0.0043 | 0.0194 | -1.0 | 20 |
| B worst-tercile gap: weighted - plain | -0.0022 | 0.0170 | -0.6 | 20 |

## Regime shifts (live recalibration with 300 fresh labels)

* C_regime_stress: coverage 0.847 ± 0.025 -> 0.897 ± 0.015
* D_hard_world: coverage 0.814 ± 0.046 -> 0.896 ± 0.016
* E_misspecified_generator: coverage 0.561 ± 0.225 -> 0.906 ± 0.022
