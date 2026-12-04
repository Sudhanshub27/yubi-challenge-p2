"""CLI.  python -m valuation [run|value|multiseed|make-sample] ...   (default: run)"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

from .benchmark import run_benchmark
from .curve import NelsonSiegel
from .engine import Valuer
from .evaluate import run_evaluation
from .features import build_features
from .synthetic import RATINGS, SECTORS, SETTLE, generate_universe


def _fmt(d: dict) -> str:
    return (f"cov={d['coverage']:.3f} width={d['mean_width_bps']:.1f}bps IS={d['interval_score']:.1f} "
            f"MAE={d['mae_bps']:.1f}bps gap={d['worst_tercile_gap']:.3f}")


def cmd_run(a) -> None:
    rep = run_evaluation(a.n, a.seed, a.alpha, a.out)
    rep["benchmark"] = run_benchmark(a.seed)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "report.json").write_text(json.dumps(rep, indent=2))
    html_note = ""
    if getattr(a, "html", False):
        from .report_html import render_html_report
        html_path = render_html_report(
            Path(a.out) / "report.json",
            Path(a.out) / "calibration_curve.csv",
            Path(a.out) / "report.html",
        )
        html_note = f" | HTML: {html_path}"
    for title, sc in (("A. i.i.d. held-out (recently traded)", "A_iid"),
                      ("B. illiquid bonds (no recent trade; covariate shift)", "B_illiquid_shift")):
        print(f"\n== {title}  [nominal {1 - a.alpha:.2f}] ==")
        for k, v in rep[sc].items():
            if isinstance(v, dict):
                print(f"  {k:24s}{_fmt(v)}")
    A = rep["A_iid"]
    print(f"  price MAE {A['price_mae_pts']:.3f} pts | price width {A['price_mean_width_pts']:.3f} pts"
          f" | price-space coverage {A['price_space_coverage']:.3f}")
    for sc in ("C_regime_stress", "D_hard_world", "E_misspecified_generator"):
        c = rep[sc]
        print(f"\n== {sc[0]}. {c['shock']} ==\n  coverage {c['coverage_before_recalibration']:.3f} -> "
              f"{c['coverage_after_recalibration']:.3f} after {c['n_fresh_labels']} fresh labels")
    print("\n== Calibration curve (nominal | iid CQR | illiquid plain | illiquid weighted) ==")
    for r in rep["calibration_curve"]:
        print(f"  {r['nominal']:.2f} | {r['iid_cqr']:.3f} | {r['illiquid_cqr']:.3f} | {r['illiquid_weighted_cqr']:.3f}")
    lat, b = rep["benchmark"]["single_bond_latency_ms"], rep["benchmark"]
    print(f"\n== Benchmark ==\n  single-bond latency p50/p95/p99 = {lat['p50']:.2f}/{lat['p95']:.2f}/{lat['p99']:.2f} ms"
          f" | batch throughput {b['batch_throughput_bonds_per_sec']:.0f} bonds/s")

    u = generate_universe(300, a.seed + 99)
    X, y = build_features(u.records, u.schedules, u.curve), u.true_spread_bps
    o = np.flatnonzero(u.observed)
    h = len(o) // 2
    v = Valuer(u.curve, u.settle, a.alpha, a.seed).fit(X[o[:h]], y[o[:h]], X[o[h:]], y[o[h:]])
    print("\n== Sample valuations (clean price per 100) ==")
    for i in np.flatnonzero(~u.observed)[:3]:
        r, val = u.records[i], v.value([u.records[i]])[0]
        print(f"  {RATINGS[r.rating-1]:4s} {SECTORS[r.sector]:13s} mat={r.bond.maturity} cpn={r.bond.coupon:.3%} "
              f"idle={r.days_since_trade:5.0f}d -> {val.price_lo:7.2f} | {val.price_pt:7.2f} | {val.price_hi:7.2f}")
    print(f"\nEvaluation {rep['runtime_sec']:.1f}s. Outputs in ./{a.out}/{html_note}  (more: `value`, `multiseed`, `ui`)")


def cmd_value(a) -> None:
    from dataclasses import replace
    from .service import value_csv
    curve = NelsonSiegel()
    overrides = {k: getattr(a, f"curve_{k}") for k in ("beta0", "beta1", "beta2", "tau")
                 if getattr(a, f"curve_{k}") is not None}
    if overrides:
        curve = replace(curve, **overrides)
    info = value_csv(a.input, f"{a.out}/valuations.csv", settle=a.settle, alpha=a.alpha, seed=a.seed,
                     curve_shift_bps=a.curve_shift_bps, mondrian=a.mondrian, mondrian_by=a.mondrian_by,
                     curve=curve, split_by_recency=a.recency_split)
    print(json.dumps(info, indent=2))


def cmd_multiseed(a) -> None:
    from .multiseed import run_multiseed, to_markdown
    s = run_multiseed(range(a.first_seed, a.first_seed + a.seeds), a.n, a.alpha, f"{a.out}/seeds")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "multiseed.json").write_text(json.dumps(s, indent=2))
    md = to_markdown(s)
    (Path(a.out) / "multiseed.md").write_text(md)
    print(md)


def cmd_sample(a) -> None:
    from .io import write_sample
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    write_sample(a.output)
    print(f"wrote {a.output}")


def cmd_ui(a) -> None:
    from .ui import serve_ui
    serve_ui(host=a.host, port=a.port, seed=a.seed)


def main() -> None:
    top = argparse.ArgumentParser(description="Illiquid bond valuation with calibrated uncertainty")
    sub = top.add_subparsers(dest="cmd")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--alpha", type=float, default=0.10)
    common.add_argument("--seed", type=int, default=7)
    common.add_argument("--out", default="results")
    r = sub.add_parser("run", parents=[common], help="full evaluation + benchmark (default)")
    r.add_argument("--n", type=int, default=12000)
    r.add_argument("--html", action="store_true", help="render self-contained results/report.html")
    r.set_defaults(fn=cmd_run)
    v = sub.add_parser("value", parents=[common], help="value bonds from a CSV")
    v.add_argument("--input", required=True)
    v.add_argument("--settle", type=date.fromisoformat, default=SETTLE)
    v.add_argument("--curve-shift-bps", type=float, default=0.0)
    v.add_argument("--curve-beta0", type=float, default=None)
    v.add_argument("--curve-beta1", type=float, default=None)
    v.add_argument("--curve-beta2", type=float, default=None)
    v.add_argument("--curve-tau", type=float, default=None)
    v.add_argument("--recency-split", action="store_true")
    v.add_argument("--mondrian", action="store_true")
    v.add_argument("--mondrian-by", choices=["liquidity", "sector"], default="liquidity")
    v.set_defaults(fn=cmd_value)
    m = sub.add_parser("multiseed", parents=[common], help="mean/std over many seeds")
    m.add_argument("--seeds", type=int, default=20)
    m.add_argument("--first-seed", type=int, default=1)
    m.add_argument("--n", type=int, default=8000)
    m.set_defaults(fn=cmd_multiseed)
    s = sub.add_parser("make-sample", help="write a sample input CSV")
    s.add_argument("--output", default="data/sample_bonds.csv")
    s.set_defaults(fn=cmd_sample)
    u = sub.add_parser("ui", help="launch interactive local web workbench")
    u.add_argument("--host", default="127.0.0.1")
    u.add_argument("--port", type=int, default=8000)
    u.add_argument("--seed", type=int, default=7)
    u.set_defaults(fn=cmd_ui)

    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        argv = ["run"] + argv
    a = top.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
