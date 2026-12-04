"""Zero-dependency interactive local web UI (`python -m valuation ui`)."""
from __future__ import annotations

import copy
import csv
import json
import os
import tempfile
from dataclasses import dataclass, replace
from datetime import date
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from .cashflows import build_schedule
from .conformal import ConformalCQR, DensityRatio, MondrianCQR
from .curve import NelsonSiegel
from .engine import Valuer
from .evaluate import _regime_test, run_evaluation
from .features import LIQ_COL, SECTOR_COL, build_features
from .instruments import Bond
from .io import BASIS, load_bonds, _rating, _sector
from .pricing import convexity, modified_duration
from .synthetic import RATINGS, SECTORS, SETTLE, BondRecord, generate_universe

UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Meridian — Illiquid Bond Valuation &amp; Uncertainty Calibration</title>
<style>
  :root { --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --blue:#2563eb; --green:#059669; --amber:#d97706; --red:#dc2626; }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--ink); }
  header { background:#0f172a; color:#f8fafc; padding:14px 24px; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; }
  header h1 { margin:0; font-size:1.15rem; }
  header .tag { font-size:0.82rem; color:#94a3b8; }
  main { max-width:1220px; margin:18px auto; padding:0 16px 40px; }
  .tabs { display:flex; gap:8px; margin-bottom:16px; flex-wrap:wrap; }
  .tab { padding:8px 14px; border:1px solid var(--line); background:var(--card); border-radius:8px; cursor:pointer; font-weight:600; font-size:0.88rem; color:var(--muted); }
  .tab.active { background:var(--blue); color:#fff; border-color:var(--blue); }
  .panel { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px; margin-bottom:16px; }
  .split { display:grid; grid-template-columns: 360px 1fr; gap:16px; }
  @media (max-width: 900px) { .split { grid-template-columns: 1fr; } }
  .form-grid { display:grid; grid-template-columns: 1fr 1fr; gap:10px; }
  label { display:flex; flex-direction:column; gap:4px; font-size:0.78rem; font-weight:600; color:#334155; min-width:0; }
  input, select, textarea { width:100%; min-width:0; padding:7px 9px; border:1px solid #cbd5e1; border-radius:6px; font-size:0.86rem; background:#fff; color:var(--ink); }
  button.primary { background:var(--blue); color:#fff; border:none; border-radius:7px; padding:9px 14px; font-weight:600; cursor:pointer; font-size:0.88rem; }
  button.secondary { background:#f1f5f9; color:var(--ink); border:1px solid #cbd5e1; border-radius:7px; padding:8px 12px; font-weight:600; cursor:pointer; font-size:0.84rem; }
  .kpis { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:14px; }
  .kpi { border:1px solid var(--line); border-radius:8px; padding:10px 12px; background:#f8fafc; }
  .kpi .k { font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }
  .kpi .v { font-size:1.15rem; font-weight:700; margin-top:2px; }
  .badge { display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.75rem; font-weight:700; }
  .badge.ok { background:#d1fae5; color:#065f46; }
  .badge.warn { background:#fef3c7; color:#92400e; }
  table { width:100%; border-collapse:collapse; font-size:0.83rem; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }
  th { background:#f1f5f9; font-weight:600; position:sticky; top:0; }
  .scroll { max-height:360px; overflow:auto; border:1px solid var(--line); border-radius:8px; }
  .hidden { display:none; }
  .err { background:#fee2e2; color:#991b1b; padding:10px 12px; border-radius:8px; font-size:0.84rem; white-space:pre-wrap; margin-top:10px; }
  .bar-track { height:18px; background:#e2e8f0; border-radius:999px; position:relative; margin:8px 0 4px; overflow:hidden; }
  .bar-fill { position:absolute; top:0; bottom:0; background:rgba(37,99,235,0.28); border-left:3px solid var(--blue); border-right:3px solid var(--blue); }
  .bar-pt { position:absolute; top:0; bottom:0; width:3px; background:#0f172a; }
</style>
</head>
<body>
<header>
  <div>
    <h1>Meridian — Illiquid Bond Valuation &amp; Uncertainty Calibration</h1>
    <div class="tag">Track 2 Interactive Workbench &middot; Conformalized Quantile Regression + Deterministic Pricing</div>
  </div>
  <div id="hdr-meta" class="tag">Loading model...</div>
</header>
<main>
  <div class="tabs">
    <button class="tab active" onclick="showTab('pricer', this)">1. Live Bond Pricer</button>
    <button class="tab" onclick="showTab('portfolio', this)">2. Illiquid Bonds &amp; CSV</button>
    <button class="tab" onclick="showTab('stress', this)">3. Regime Stress &amp; Recalibration</button>
    <button class="tab" onclick="showTab('eval', this)">4. Calibration Curve &amp; Ablations</button>
  </div>

  <section id="tab-pricer" class="split">
    <div class="panel">
      <h2 style="margin:0 0 12px;font-size:1rem;">Bond Term Sheet &amp; Market State</h2>
      <div class="form-grid">
        <label>Maturity<input id="f-mat" type="date" value="2033-06-15"></label>
        <label>Coupon (decimal)<input id="f-cpn" type="number" step="0.0025" min="0" max="0.5" value="0.0825"></label>
        <label>Frequency<select id="f-freq"><option value="1">1 (Annual)</option><option value="2" selected>2 (Semi)</option><option value="4">4 (Quarterly)</option><option value="12">12 (Monthly)</option></select></label>
        <label>Day Count<select id="f-basis"><option>30E/360</option><option>ACT/365F</option><option>ACT/ACT</option></select></label>
        <label>Rating<select id="f-rating"><option>AAA</option><option>AA+</option><option>AA</option><option selected>A</option><option>BBB</option><option>BB</option><option>B</option><option>CCC</option></select></label>
        <label>Sector<select id="f-sector"><option>Banking</option><option selected>NBFC</option><option>Infra</option><option>Power</option><option>Manufacturing</option><option>RealEstate</option></select></label>
        <label>Issue Size (Cr)<input id="f-size" type="number" min="1" value="400"></label>
        <label>Secured<select id="f-sec"><option value="1" selected>1 (Secured)</option><option value="0">0 (Unsecured)</option></select></label>
        <label><span>Days Since Trade (<b id="lbl-days">90</b>d)</span><input id="f-days" type="range" min="0" max="365" value="90"></label>
        <label>Trades (30d)<input id="f-trades" type="number" min="0" value="1"></label>
        <label><span>Curve Shift (<b id="lbl-shift">0</b> bps)</span><input id="f-shift" type="range" min="-200" max="300" step="10" value="0"></label>
        <label>Confidence (1-&alpha;)<select id="f-alpha"><option value="0.20">80% (&alpha;=0.20)</option><option value="0.10" selected>90% (&alpha;=0.10)</option><option value="0.05">95% (&alpha;=0.05)</option></select></label>
      </div>
      <label style="margin-top:10px;">Conformal Calibration Mode
        <select id="f-mode">
          <option value="weighted" selected>Weighted CQR (Illiquid Covariate Shift)</option>
          <option value="plain">Plain Split CQR</option>
          <option value="mondrian_liq">Mondrian CQR (Liquidity Buckets)</option>
          <option value="mondrian_sec">Mondrian CQR (Per-Sector)</option>
        </select>
      </label>
      <div style="margin-top:12px;display:flex;flex-wrap:wrap;gap:8px;">
        <button id="btn-custom" class="primary" onclick="setActiveBtn('btn-custom'); priceLive()">Price Bond</button>
        <button id="btn-illiquid" class="secondary" onclick="loadPreset('illiquid')">Illiquid BBB Preset</button>
        <button id="btn-liquid" class="secondary" onclick="loadPreset('liquid')">Liquid AAA Preset</button>
      </div>
    </div>

    <div class="panel">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;">
        <h2 style="margin:0;font-size:1rem;">Valued Output &amp; Uncertainty Interval</h2>
        <div style="display:flex;align-items:center;gap:8px;">
          <span id="p-status" style="font-size:0.76rem;color:var(--muted);"></span>
          <span id="p-support" class="badge ok">in_support</span>
        </div>
      </div>
      <div id="p-err" class="err hidden"></div>
      <div class="kpis">
        <div class="kpi"><div class="k">Clean Price (pt)</div><div id="p-pt" class="v">--</div></div>
        <div class="kpi"><div class="k">Price Interval</div><div id="p-rng" class="v" style="font-size:1rem;">--</div></div>
        <div class="kpi"><div class="k">Spread (pt / width)</div><div id="p-spr" class="v" style="font-size:1rem;">--</div></div>
        <div class="kpi"><div class="k">Yield / Mod. Dur / Conv</div><div id="p-risk" class="v" style="font-size:0.95rem;">--</div></div>
      </div>
      <div style="font-size:0.78rem;color:var(--muted);display:flex;justify-content:space-between;">
        <span>Price Range Visual (per 100 face)</span><span id="p-accrued">Accrued: --</span>
      </div>
      <div class="bar-track"><div id="p-bar-fill" class="bar-fill"></div><div id="p-bar-pt" class="bar-pt"></div></div>
      <h3 style="margin:16px 0 6px;font-size:0.92rem;">Liquidity Sensitivity: How Price Width Expands as Days Since Trade Increases</h3>
      <div id="svg-sweep"></div>
    </div>
  </section>

  <section id="tab-portfolio" class="panel hidden">
    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;">
      <h2 style="margin:0;font-size:1rem;">Unlabelled Illiquid Bonds &amp; Custom CSV Upload</h2>
      <div style="display:flex;gap:8px;align-items:center;">
        <input id="csv-file" type="file" accept=".csv" onchange="uploadCsvFile(this)">
        <button class="secondary" onclick="runCsvText()">Value Pasted CSV</button>
      </div>
    </div>
    <textarea id="csv-box" rows="4" style="width:100%;font-family:ui-monospace,monospace;font-size:0.78rem;margin-bottom:10px;" placeholder="Optional: paste CSV with columns id,maturity,coupon,freq,basis,rating,sector,issue_size_cr,secured,days_since_trade,trades_30d[,spread_bps]"></textarea>
    <div id="csv-err" class="err hidden"></div>
    <div class="scroll">
      <table>
        <thead><tr><th>ID</th><th>Rating</th><th>Sector</th><th>Maturity</th><th>Idle (d)</th><th>Price Lo | Pt | Hi</th><th>Spread (bps)</th><th>Support</th><th>Actual</th></tr></thead>
        <tbody id="tbl-bonds"></tbody>
      </table>
    </div>
  </section>

  <section id="tab-stress" class="panel hidden">
    <h2 style="margin:0 0 8px;font-size:1rem;">Regime Stress &amp; Live Conformal Recalibration</h2>
    <p style="margin:0 0 12px;color:var(--muted);font-size:0.86rem;">Simulate sudden market shifts and watch coverage drop before recalibration, then recover toward 90% using only fresh labelled trades (no tree retraining).</p>
    <div style="display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-bottom:14px;">
      <label style="flex-direction:row;align-items:center;gap:8px;">Fresh Labels: <input id="s-fresh" type="number" min="50" max="600" step="50" value="300" style="width:85px;"></label>
      <button class="primary" onclick="runStress('stress')">Run C: Curve +100bps &amp; Spreads x1.25</button>
      <button class="primary" style="background:var(--amber);" onclick="runStress('hard')">Run D: Sector Shocks + 3% Outliers</button>
    </div>
    <div id="stress-out">Click a scenario above to run live stress + recalibration.</div>
  </section>

  <section id="tab-eval" class="hidden">
    <div class="panel">
      <h2 style="margin:0 0 10px;font-size:1rem;">Calibration Curve (Nominal vs Empirical Coverage)</h2>
      <div id="svg-cal"></div>
    </div>
    <div class="panel">
      <h2 style="margin:0 0 10px;font-size:1rem;">Ablation Table (Scenario A i.i.d. vs Scenario B Illiquid Shift)</h2>
      <div id="eval-kpis" class="kpis"></div>
      <div class="scroll">
        <table>
          <thead><tr><th>Scenario</th><th>Method</th><th>Coverage</th><th>Width (bps)</th><th>Interval Score</th><th>MAE (bps)</th><th>Worst Tercile Gap</th></tr></thead>
          <tbody id="tbl-ablation"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>
<script>
let STATE = null;
function showTab(name, btn) {
  for (const s of ['pricer','portfolio','stress','eval']) document.getElementById('tab-'+s).classList.toggle('hidden', s !== name);
  document.querySelectorAll('.tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
}
function setActiveBtn(activeId) {
  for (const id of ['btn-custom', 'btn-illiquid', 'btn-liquid']) {
    const el = document.getElementById(id);
    el.classList.toggle('primary', id === activeId);
    el.classList.toggle('secondary', id !== activeId);
  }
}
function loadPreset(kind) {
  if (kind === 'illiquid') {
    document.getElementById('f-rating').value = 'BBB';
    document.getElementById('f-sector').value = 'RealEstate';
    document.getElementById('f-days').value = 240;
    document.getElementById('f-trades').value = 0;
    document.getElementById('f-size').value = 120;
    setActiveBtn('btn-illiquid');
  } else {
    document.getElementById('f-rating').value = 'AAA';
    document.getElementById('f-sector').value = 'Banking';
    document.getElementById('f-days').value = 3;
    document.getElementById('f-trades').value = 18;
    document.getElementById('f-size').value = 2500;
    setActiveBtn('btn-liquid');
  }
  document.getElementById('lbl-days').textContent = document.getElementById('f-days').value;
  priceLive();
}
async function postJson(url, payload) {
  const r = await fetch(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload)});
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}
function renderSweepSvg(pts) {
  const w=640, h=190, pl=52, pr=20, pt=16, pb=34, pw=w-pl-pr, ph=h-pt-pb;
  const loP = Math.min(...pts.map(p=>p.price_lo)) - 0.5, hiP = Math.max(...pts.map(p=>p.price_hi)) + 0.5;
  const sx = d => pl + (d / 365) * pw;
  const sy = p => pt + (1 - (p - loP) / Math.max(1e-6, hiP - loP)) * ph;
  const upper = pts.map(p=>`${sx(p.days).toFixed(1)},${sy(p.price_hi).toFixed(1)}`);
  const lower = [...pts].reverse().map(p=>`${sx(p.days).toFixed(1)},${sy(p.price_lo).toFixed(1)}`);
  const mid = pts.map(p=>`${sx(p.days).toFixed(1)},${sy(p.price_pt).toFixed(1)}`).join(' ');
  document.getElementById('svg-sweep').innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%">
    <rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="#f8fafc" stroke="#cbd5e1"/>
    <polygon points="${upper.concat(lower).join(' ')}" fill="rgba(37,99,235,0.22)"/>
    <polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="${mid}"/>
    ${pts.map(p=>`<circle cx="${sx(p.days).toFixed(1)}" cy="${sy(p.price_pt).toFixed(1)}" r="3.2" fill="#0f172a"/>`).join('')}
    <text x="${pl-6}" y="${pt+10}" text-anchor="end" font-size="10" fill="#475569">${hiP.toFixed(1)}</text>
    <text x="${pl-6}" y="${pt+ph}" text-anchor="end" font-size="10" fill="#475569">${loP.toFixed(1)}</text>
    <text x="${pl+pw/2}" y="${h-6}" text-anchor="middle" font-size="11" fill="#334155">Days Since Last Trade (0d to 365d)</text>
  </svg>`;
}
let reqSeq = 0, debounceTimer = null;
function schedulePrice(immediate) {
  setActiveBtn('btn-custom');
  document.getElementById('lbl-days').textContent = document.getElementById('f-days').value;
  document.getElementById('lbl-shift').textContent = document.getElementById('f-shift').value;
  clearTimeout(debounceTimer);
  if (immediate) { priceLive(); return; }
  debounceTimer = setTimeout(priceLive, 60);
}
async function priceLive() {
  const seq = ++reqSeq;
  const errEl = document.getElementById('p-err');
  errEl.classList.add('hidden');
  document.getElementById('p-status').textContent = 'Updating...';
  const payload = {
    maturity: document.getElementById('f-mat').value,
    coupon: parseFloat(document.getElementById('f-cpn').value),
    freq: parseInt(document.getElementById('f-freq').value),
    basis: document.getElementById('f-basis').value,
    rating: document.getElementById('f-rating').value,
    sector: document.getElementById('f-sector').value,
    issue_size_cr: parseFloat(document.getElementById('f-size').value),
    secured: parseInt(document.getElementById('f-sec').value),
    days_since_trade: parseFloat(document.getElementById('f-days').value),
    trades_30d: parseInt(document.getElementById('f-trades').value),
    curve_shift_bps: parseFloat(document.getElementById('f-shift').value),
    alpha: parseFloat(document.getElementById('f-alpha').value),
    mode: document.getElementById('f-mode').value,
  };
  try {
    const d = await postJson('/api/price', payload);
    if (seq !== reqSeq) return;
    document.getElementById('p-pt').textContent = d.price_pt.toFixed(3);
    document.getElementById('p-rng').textContent = `${d.price_lo.toFixed(3)} — ${d.price_hi.toFixed(3)}`;
    document.getElementById('p-spr').textContent = `${d.spread_pt_bps.toFixed(1)} bps (±${((d.spread_hi_bps-d.spread_lo_bps)/2).toFixed(1)})`;
    document.getElementById('p-risk').textContent = `${(d.yield_pt*100).toFixed(2)}% | ${d.modified_duration.toFixed(2)}y | ${d.convexity.toFixed(1)}`;
    document.getElementById('p-accrued').textContent = `Accrued: ${d.accrued.toFixed(4)} / 100`;
    const badge = document.getElementById('p-support');
    badge.textContent = d.in_support ? 'In Support' : 'Extrapolating (Out of Support)';
    badge.className = 'badge ' + (d.in_support ? 'ok' : 'warn');
    const minP = Math.max(0, d.price_lo - 4), maxP = d.price_hi + 4, span = Math.max(1e-6, maxP - minP);
    const left = ((d.price_lo - minP) / span) * 100, right = ((d.price_hi - minP) / span) * 100, pt = ((d.price_pt - minP) / span) * 100;
    document.getElementById('p-bar-fill').style.left = left + '%';
    document.getElementById('p-bar-fill').style.width = Math.max(2, right - left) + '%';
    document.getElementById('p-bar-pt').style.left = pt + '%';
    document.getElementById('p-status').textContent = `${payload.rating} ${payload.sector} (${payload.basis})`;
    renderSweepSvg(d.liquidity_sweep);
  } catch (e) {
    if (seq !== reqSeq) return;
    errEl.textContent = e.message;
    errEl.classList.remove('hidden');
    document.getElementById('p-status').textContent = 'Invalid input';
  }
}
function renderBondRows(rows) {
  document.getElementById('tbl-bonds').innerHTML = rows.map(r => `<tr>
    <td><code>${r.id}</code></td><td>${r.rating}</td><td>${r.sector}</td><td>${r.maturity}</td>
    <td>${Number(r.days_since_trade).toFixed(0)}d</td>
    <td>${r.price_lo.toFixed(2)} | <b>${r.price_pt.toFixed(2)}</b> | ${r.price_hi.toFixed(2)}</td>
    <td>${r.spread_lo_bps.toFixed(0)}..${r.spread_hi_bps.toFixed(0)}</td>
    <td><span class="badge ${r.in_support ? 'ok' : 'warn'}">${r.in_support ? 'OK' : 'Out'}</span></td>
    <td>${r.actual_spread_bps != null ? Number(r.actual_spread_bps).toFixed(1) + ' bps' : '-'}</td>
  </tr>`).join('');
}
async function runCsvText(textOverride) {
  const errEl = document.getElementById('csv-err');
  errEl.classList.add('hidden');
  try {
    const res = await postJson('/api/csv', {csv: textOverride ?? document.getElementById('csv-box').value});
    renderBondRows(res.rows);
  } catch (e) {
    errEl.textContent = e.message;
    errEl.classList.remove('hidden');
  }
}
function uploadCsvFile(input) {
  const file = input.files[0];
  if (!file) return;
  file.text().then(txt => { document.getElementById('csv-box').value = txt; runCsvText(txt); });
}
async function runStress(regime) {
  const el = document.getElementById('stress-out');
  el.textContent = 'Running shock + live conformal recalibration...';
  const res = await postJson('/api/stress', {regime, n_fresh: parseInt(document.getElementById('s-fresh').value)});
  const b = res.coverage_before_recalibration, a = res.coverage_after_recalibration;
  el.innerHTML = `<div class="kpis">
    <div class="kpi"><div class="k">Shock</div><div class="v" style="font-size:0.95rem;">${res.shock}</div></div>
    <div class="kpi"><div class="k">Coverage Before</div><div class="v" style="color:var(--amber);">${(b*100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="k">Coverage After (${res.n_fresh_labels} labels)</div><div class="v" style="color:var(--green);">${(a*100).toFixed(1)}%</div></div>
    <div class="kpi"><div class="k">Post-Shock MAE</div><div class="v">${res.mae_bps.toFixed(1)} bps</div></div>
  </div>`;
}
function renderEvaluation(rep) {
  const curve = rep.calibration_curve || [];
  const w=640, h=240, pl=52, pr=170, pt=16, pb=34, pw=w-pl-pr, ph=h-pt-pb;
  const sx = x => pl + ((x - 0.45) / 0.55) * pw;
  const sy = y => pt + (1 - (y - 0.35) / 0.65) * ph;
  const series = [['iid_raw','A Raw QR','#94a3b8'],['iid_cqr','A Plain CQR','#2563eb'],['illiquid_cqr','B Plain CQR','#d97706'],['illiquid_weighted_cqr','B Weighted CQR','#059669']];
  let lines = `<line x1="${sx(0.45)}" y1="${sy(0.45)}" x2="${sx(1)}" y2="${sy(1)}" stroke="#0f172a" stroke-dasharray="4 3"/>`;
  series.forEach(([k, lbl, col], idx) => {
    const pts = curve.map(r => `${sx(r.nominal).toFixed(1)},${sy(r[k]).toFixed(1)}`).join(' ');
    lines += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${pts}"/>`;
    lines += `<text x="${pl+pw+14}" y="${pt+20+idx*20}" font-size="11" fill="${col}">&#9632; ${lbl}</text>`;
  });
  document.getElementById('svg-cal').innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%"><rect x="${pl}" y="${pt}" width="${pw}" height="${ph}" fill="#f8fafc" stroke="#cbd5e1"/>${lines}</svg>`;

  const a = rep.A_iid || {}, b = rep.B_illiquid_shift || {}, bench = rep.benchmark || {};
  document.getElementById('eval-kpis').innerHTML = `
    <div class="kpi"><div class="k">Price MAE (A_iid)</div><div class="v">${(a.price_mae_pts||0).toFixed(3)} pts</div></div>
    <div class="kpi"><div class="k">Price Coverage (A_iid)</div><div class="v">${(a.price_space_coverage||0).toFixed(3)}</div></div>
    <div class="kpi"><div class="k">Weight ESS (B)</div><div class="v">${(b.weight_ess||0).toFixed(0)} (${((b.weight_ess_ratio||0)*100).toFixed(0)}%)</div></div>
    <div class="kpi"><div class="k">Batch Throughput</div><div class="v">${(bench.batch_throughput_bonds_per_sec||0).toFixed(0)} /s</div></div>`;
  const trs = [];
  for (const sc of ['A_iid','B_illiquid_shift']) {
    for (const [m, d] of Object.entries(rep[sc] || {})) {
      if (d && typeof d === 'object' && 'coverage' in d) {
        trs.push(`<tr><td><code>${sc}</code></td><td>${m}</td><td>${d.coverage.toFixed(3)}</td><td>${d.mean_width_bps.toFixed(1)}</td><td>${d.interval_score.toFixed(1)}</td><td>${d.mae_bps.toFixed(1)}</td><td>${d.worst_tercile_gap.toFixed(3)}</td></tr>`);
      }
    }
  }
  document.getElementById('tbl-ablation').innerHTML = trs.join('');
}
async function boot() {
  const pricer = document.getElementById('tab-pricer');
  pricer.addEventListener('input', e => { if (e.target.matches('input')) schedulePrice(false); });
  pricer.addEventListener('change', e => { if (e.target.matches('input,select')) schedulePrice(true); });
  const r = await fetch('/api/state');
  STATE = await r.json();
  document.getElementById('hdr-meta').textContent = `Settle ${STATE.settle} | Fitted on ${STATE.n_fit} bonds | Nominal 90%`;
  renderBondRows(STATE.sample_bonds);
  renderEvaluation(STATE.report);
  await priceLive();
}
boot();
</script>
</body>
</html>
"""


@dataclass
class UIState:
    settle: date
    n_fit: int
    seed: int
    curve: NelsonSiegel
    plain: Valuer
    X_cal: np.ndarray
    y_cal: np.ndarray
    X_unobs: np.ndarray
    ratio: DensityRatio
    w_cal_oof: np.ndarray
    sample_bonds: list[dict]
    report: dict
    valuer_cache: dict[tuple[float, str], Valuer]


def _build_state(seed: int = 7, n_fit: int = 4000) -> UIState:
    u = generate_universe(n_fit, seed)
    X, y = build_features(u.records, u.schedules, u.curve), u.true_spread_bps
    obs, unobs = np.flatnonzero(u.observed), np.flatnonzero(~u.observed)
    h = int(0.65 * len(obs))
    tr, cal = obs[:h], obs[h:]
    plain = Valuer(u.curve, u.settle, 0.10, seed).fit(X[tr], y[tr], X[cal], y[cal])
    ratio = DensityRatio()
    w_cal_oof = ratio.fit_oof(X[np.r_[tr, cal]], X[unobs], seed=seed)[len(tr):]

    weighted = copy.deepcopy(plain)
    weighted.ratio = ratio
    weighted.conformal = ConformalCQR(0.10).calibrate(
        y[cal], *plain.bank.interval(X[cal], 0.10)[::2], w_cal=w_cal_oof
    )

    sample_idx = unobs[:25]
    sample_vals = weighted.value([u.records[i] for i in sample_idx])
    sample_bonds = [_val_row(f"ILLIQ{k:02d}", u.records[i], v, float(y[i]))
                    for k, (i, v) in enumerate(zip(sample_idx, sample_vals), start=1)]

    rep_path = Path("results/report.json")
    if rep_path.exists():
        rep = json.loads(rep_path.read_text())
    else:
        rep = run_evaluation(min(2000, n_fit), seed, out_dir=None, stress_n=1000)
    return UIState(u.settle, n_fit, seed, u.curve, plain, X[cal], y[cal], X[unobs], ratio, w_cal_oof, sample_bonds, rep, {})


def _val_row(bid: str, rec: BondRecord, v, actual: float | None = None) -> dict:
    return {
        "id": bid,
        "rating": RATINGS[rec.rating - 1],
        "sector": SECTORS[rec.sector],
        "maturity": rec.bond.maturity.isoformat(),
        "days_since_trade": rec.days_since_trade,
        "price_lo": v.price_lo,
        "price_pt": v.price_pt,
        "price_hi": v.price_hi,
        "spread_lo_bps": v.spread_lo_bps,
        "spread_pt_bps": v.spread_pt_bps,
        "spread_hi_bps": v.spread_hi_bps,
        "in_support": v.in_support,
        "actual_spread_bps": actual,
    }


def _valuer_for(state: UIState, alpha: float, mode: str, curve: NelsonSiegel) -> Valuer:
    key = (round(alpha, 6), mode)
    base_v = state.valuer_cache.get(key)
    if base_v is None:
        base_v = Valuer(state.curve, state.settle, alpha=alpha, seed=state.seed,
                        mondrian=mode.startswith("mondrian"),
                        mondrian_by="sector" if mode == "mondrian_sec" else "liquidity")
        base_v.bank = state.plain.bank
        lo, _, hi = base_v.bank.interval(state.X_cal, alpha)
        w_cal = state.w_cal_oof if mode == "weighted" else None
        base_v.ratio = state.ratio if mode == "weighted" else None
        base_v.conformal = base_v._new_conformal(state.X_cal)
        base_v.conformal.calibrate(state.y_cal, lo, hi, w_cal=w_cal, groups=state.X_cal[:, base_v._group_col])
        state.valuer_cache[key] = base_v
    if curve == state.curve:
        return base_v
    v = copy.copy(base_v)
    v.curve = curve
    return v


def _parse_bond(payload: dict, settle: date) -> BondRecord:
    mat = date.fromisoformat(str(payload["maturity"]))
    if mat <= settle:
        raise ValueError(f"maturity {mat} must be after settlement {settle}")
    basis = BASIS.get(str(payload["basis"]).strip().upper())
    if basis is None:
        raise ValueError(f"unknown basis '{payload['basis']}'")
    bond = Bond(mat, float(payload["coupon"]), int(payload["freq"]), basis)
    return BondRecord(
        bond, _rating(str(payload["rating"])), _sector(str(payload["sector"])),
        float(payload["issue_size_cr"]), int(payload["secured"]),
        float(payload["days_since_trade"]), int(payload["trades_30d"]),
    )


def create_server(host: str = "127.0.0.1", port: int = 8000, seed: int = 7, n_fit: int = 4000) -> ThreadingHTTPServer:
    state = _build_state(seed=seed, n_fit=n_fit)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: dict) -> None:
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

        def _read_json(self) -> dict:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8"))

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                self._send(HTTPStatus.OK, UI_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if self.path == "/api/state":
                self._json(HTTPStatus.OK, {
                    "settle": state.settle.isoformat(),
                    "n_fit": state.n_fit,
                    "sample_bonds": state.sample_bonds,
                    "report": state.report,
                })
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/price":
                    rec = _parse_bond(body, state.settle)
                    alpha = float(body.get("alpha", 0.10))
                    shift = float(body.get("curve_shift_bps", 0.0))
                    mode = str(body.get("mode", "weighted"))
                    curve = state.curve.shifted(shift)
                    v = _valuer_for(state, alpha, mode, curve)
                    val = v.value([rec])[0]
                    sched = build_schedule(rec.bond, state.settle)
                    sweep_days = [1, 15, 45, 90, 180, 270, 365]
                    sweep_recs = [replace(rec, days_since_trade=float(d)) for d in sweep_days]
                    sweep_vals = v.value(sweep_recs)
                    self._json(HTTPStatus.OK, {
                        "price_lo": val.price_lo, "price_pt": val.price_pt, "price_hi": val.price_hi,
                        "spread_lo_bps": val.spread_lo_bps, "spread_pt_bps": val.spread_pt_bps,
                        "spread_hi_bps": val.spread_hi_bps, "yield_pt": val.yield_pt,
                        "in_support": val.in_support, "confidence": val.confidence,
                        "accrued": sched.accrued,
                        "modified_duration": modified_duration(sched, val.yield_pt),
                        "convexity": convexity(sched, val.yield_pt),
                        "liquidity_sweep": [
                            {"days": d, "price_lo": sv.price_lo, "price_pt": sv.price_pt, "price_hi": sv.price_hi}
                            for d, sv in zip(sweep_days, sweep_vals)
                        ],
                    })
                    return

                if self.path == "/api/csv":
                    csv_text = str(body.get("csv", ""))
                    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8") as tmp:
                        tmp.write(csv_text)
                        tmp_path = tmp.name
                    try:
                        records, labels, ids = load_bonds(tmp_path, state.settle)
                    finally:
                        os.unlink(tmp_path)
                    v = _valuer_for(state, 0.10, "weighted", state.curve)
                    vals = v.value(records)
                    rows = [_val_row(bid, rec, val, None if np.isnan(lab) else float(lab))
                            for bid, rec, val, lab in zip(ids, records, vals, labels)]
                    self._json(HTTPStatus.OK, {"rows": rows})
                    return

                if self.path == "/api/stress":
                    regime = str(body.get("regime", "stress"))
                    n_fresh = int(body.get("n_fresh", 300))
                    res = _regime_test(state.plain, regime, state.seed + (1000 if regime == "stress" else 2000),
                                       0.10, n=3000, n_fresh=n_fresh)
                    shock = "curve +100bps, spreads x1.25" if regime == "stress" else "sector shocks N(0,25bps) + 3% outliers"
                    self._json(HTTPStatus.OK, {"shock": shock, **res})
                    return

                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except (ValueError, KeyError, json.JSONDecodeError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})

    return ThreadingHTTPServer((host, port), Handler)


def serve_ui(host: str = "127.0.0.1", port: int = 8000, seed: int = 7) -> None:
    srv = create_server(host=host, port=port, seed=seed)
    print(f"Meridian UI running at http://{host}:{port}  (Ctrl+C to stop)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown()
        srv.server_close()

