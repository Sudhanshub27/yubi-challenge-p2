"""Self-contained one-page HTML report from results/report.json and results/calibration_curve.csv."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

CURVE_SERIES = (
    ("iid_raw", "A i.i.d. Raw QR", "#94a3b8", "4 3"),
    ("iid_cqr", "A i.i.d. Plain CQR", "#2563eb", ""),
    ("illiquid_raw", "B Illiquid Raw QR", "#cbd5e1", "2 3"),
    ("illiquid_cqr", "B Illiquid Plain CQR", "#d97706", ""),
    ("illiquid_weighted_cqr", "B Illiquid Weighted CQR", "#059669", ""),
)


def _svg_calibration_curve(rows: list[dict[str, float]]) -> str:
    w, h, pad_l, pad_r, pad_t, pad_b = 580, 310, 54, 180, 20, 44
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    lo_x, hi_x, lo_y, hi_y = 0.45, 1.0, 0.35, 1.0

    sx = lambda x: pad_l + (x - lo_x) / (hi_x - lo_x) * pw
    sy = lambda y: pad_t + (1.0 - (y - lo_y) / (hi_y - lo_y)) * ph

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Calibration curve">']
    for tick in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        y = sy(tick)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + pw}" y2="{y:.1f}" stroke="#e2e8f0"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{tick:.1f}</text>')
    for tick in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        x = sx(tick)
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{pad_t + ph}" stroke="#f1f5f9"/>')
        parts.append(f'<text x="{x:.1f}" y="{pad_t + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">{tick:.2f}</text>')

    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#94a3b8"/>')
    parts.append(f'<line x1="{sx(lo_x):.1f}" y1="{sy(lo_x):.1f}" x2="{sx(1.0):.1f}" y2="{sy(1.0):.1f}" '
                 'stroke="#0f172a" stroke-width="1.5" stroke-dasharray="5 4"/>')

    for key, label, color, dash in CURVE_SERIES:
        pts = [(sx(r["nominal"]), sy(r[key])) for r in rows if key in r]
        if not pts:
            continue
        pstr = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{d_attr} points="{pstr}"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="{color}"/>')

    lx, ly = pad_l + pw + 14, pad_t + 12
    parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 18}" y2="{ly}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="5 4"/>')
    parts.append(f'<text x="{lx + 24}" y="{ly + 4}" font-size="11" fill="#0f172a">Ideal (y = x)</text>')
    for idx, (_, label, color, dash) in enumerate(CURVE_SERIES, start=1):
        y = ly + idx * 22
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{y}" x2="{lx + 18}" y2="{y}" stroke="{color}" stroke-width="2.4"{d_attr}/>')
        parts.append(f'<text x="{lx + 24}" y="{y + 4}" font-size="11" fill="#1e293b">{html.escape(label)}</text>')

    parts.append(f'<text x="{pad_l + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="12" fill="#334155">Nominal Coverage (1 - alpha)</text>')
    parts.append(f'<text x="14" y="{pad_t + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="#334155" transform="rotate(-90 14 {pad_t + ph / 2:.1f})">Empirical Coverage</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _ablation_rows(rep: dict) -> str:
    trs = []
    for sc in ("A_iid", "B_illiquid_shift"):
        block = rep.get(sc, {})
        for method, m in block.items():
            if not isinstance(m, dict):
                continue
            trs.append(
                f"<tr><td><code>{html.escape(sc)}</code></td><td>{html.escape(method)}</td>"
                f"<td>{m['coverage']:.3f}</td><td>{m['mean_width_bps']:.1f}</td>"
                f"<td>{m['interval_score']:.1f}</td><td>{m['mae_bps']:.1f}</td>"
                f"<td>{m['worst_tercile_gap']:.3f}</td><td>{m['n']}</td></tr>"
            )
    return "\n".join(trs)


def _svg_stress_bars(rep: dict, nominal: float) -> str:
    w, h, pad_l, pad_r, bar_h = 560, 170, 175, 28, 22
    pw = w - pad_l - pad_r
    sx = lambda v: pad_l + max(0.0, min(1.0, v)) * pw
    tx = sx(nominal)
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="Scenario C and D before/after coverage">']
    for i, sc in enumerate(("C_regime_stress", "D_hard_world")):
        c = rep[sc]
        bef, aft = float(c["coverage_before_recalibration"]), float(c["coverage_after_recalibration"])
        y0 = 18 + i * 70
        parts.append(f'<text x="{pad_l - 8}" y="{y0 + 14}" text-anchor="end" font-size="12" font-weight="600" fill="#0f172a">{html.escape(sc)}</text>')
        parts.append(f'<text x="{pad_l - 8}" y="{y0 + 30}" text-anchor="end" font-size="10" fill="#64748b">{html.escape(str(c["shock"]))}</text>')
        for row_idx, (val, color, tag) in enumerate(((bef, "#f59e0b", "Before"), (aft, "#10b981", "After"))):
            y = y0 + row_idx * (bar_h + 4)
            bw = max(0.0, min(1.0, val)) * pw
            parts.append(f'<rect x="{pad_l}" y="{y}" width="{pw}" height="{bar_h - 3}" rx="3" fill="#f1f5f9"/>')
            parts.append(f'<rect x="{pad_l}" y="{y}" width="{bw:.1f}" height="{bar_h - 3}" rx="3" fill="{color}"/>')
            parts.append(f'<text x="{pad_l + bw + 6:.1f}" y="{y + 13}" font-size="11" fill="#1e293b">{tag}: {val:.3f}</text>')
    parts.append(f'<line x1="{tx:.1f}" y1="10" x2="{tx:.1f}" y2="{h - 14}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="4 3"/>')
    parts.append(f'<text x="{tx:.1f}" y="{h - 2}" text-anchor="middle" font-size="10" fill="#0f172a">Target {nominal:.2f}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_html(rep: dict, curve_rows: list[dict[str, float]]) -> str:
    cfg = rep.get("config", {})
    alpha = float(cfg.get("alpha", 0.10))
    nominal = 1.0 - alpha
    a_iid = rep.get("A_iid", {})
    b_shift = rep.get("B_illiquid_shift", {})
    bench = rep.get("benchmark", {})
    lat = bench.get("single_bond_latency_ms", {})
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Yubi P2 Valuation &amp; Calibration Report</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 1060px; margin: 24px auto; padding: 0 18px; color: #0f172a; background: #f8fafc; }}
  h1 {{ font-size: 1.4rem; margin: 0 0 6px; }}
  .sub {{ color: #475569; font-size: 0.9rem; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; }}
  .k {{ font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .v {{ font-size: 1.2rem; font-weight: 700; margin-top: 2px; }}
  .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px 16px; margin-bottom: 16px; }}
  h2 {{ font-size: 1.05rem; margin: 0 0 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  code {{ font-family: ui-monospace, monospace; font-size: 0.84em; }}
</style>
</head>
<body>
<h1>Illiquid Bond Valuation &amp; Uncertainty Calibration</h1>
<div class="sub">N={cfg.get('n', '?')} | Seed={cfg.get('seed', '?')} | Nominal={nominal:.2f} | Train={cfg.get('n_train', '?')} | Cal={cfg.get('n_cal', '?')} | i.i.d. Test={cfg.get('n_test_iid', '?')} | Illiquid Target={cfg.get('n_unlabelled_target', '?')}</div>
<div class="grid">
  <div class="card"><div class="k">Price MAE (A_iid)</div><div class="v">{a_iid.get('price_mae_pts', 0.0):.3f} pts</div></div>
  <div class="card"><div class="k">Price Coverage (A_iid)</div><div class="v">{a_iid.get('price_space_coverage', 0.0):.3f}</div></div>
  <div class="card"><div class="k">Single-Bond Latency p50/p99</div><div class="v">{lat.get('p50', 0.0):.2f} / {lat.get('p99', 0.0):.2f} ms</div></div>
  <div class="card"><div class="k">Batch Throughput</div><div class="v">{bench.get('batch_throughput_bonds_per_sec', 0.0):.0f} bonds/s</div></div>
  <div class="card"><div class="k">Weight ESS (B_illiquid_shift)</div><div class="v">{b_shift.get('weight_ess', 0.0):.0f} ({b_shift.get('weight_ess_ratio', 0.0):.0%})</div></div>
</div>
<div class="panel">
  <h2>Calibration Curve (Empirical vs Nominal)</h2>
  {_svg_calibration_curve(curve_rows)}
</div>
<div class="panel">
  <h2>Ablation Table (A_iid &amp; B_illiquid_shift)</h2>
  <table>
    <thead><tr><th>Scenario</th><th>Method</th><th>Coverage</th><th>Width (bps)</th><th>Interval Score</th><th>MAE (bps)</th><th>Worst Tercile Gap</th><th>n</th></tr></thead>
    <tbody>{_ablation_rows(rep)}</tbody>
  </table>
</div>
<div class="panel">
  <h2>Regime Stress &amp; Live Recalibration (C_regime_stress &amp; D_hard_world)</h2>
  {_svg_stress_bars(rep, nominal)}
</div>
</body>
</html>
"""


def render_html_report(report_json: str | Path = "results/report.json",
                       calibration_csv: str | Path = "results/calibration_curve.csv",
                       out_html: str | Path = "results/report.html") -> Path:
    rep = json.loads(Path(report_json).read_text())
    with open(calibration_csv, newline="") as fh:
        curve_rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(fh)]
    out_path = Path(out_html)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_html(rep, curve_rows), encoding="utf-8")
    return out_path

