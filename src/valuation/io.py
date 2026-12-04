"""CSV input/output for valuing user-supplied bonds.

Required columns: maturity (YYYY-MM-DD), coupon (decimal, 0.085 = 8.5%), freq (1/2/4/12),
basis (30E/360 | ACT/365F | ACT/ACT), rating (AAA..CCC or 1-8), sector (name or 0-5),
issue_size_cr, secured (0/1), days_since_trade, trades_30d.
Optional: spread_bps (observed credit spread; rows with it are used as labels), id.
"""
from __future__ import annotations

import csv
import math
from datetime import date
from pathlib import Path

import numpy as np

from .daycount import DayCount
from .instruments import Bond
from .synthetic import RATINGS, SECTORS, BondRecord

REQUIRED = ["maturity", "coupon", "freq", "basis", "rating", "sector", "issue_size_cr", "secured",
            "days_since_trade", "trades_30d"]
BASIS = {"30E/360": DayCount.THIRTY_E_360, "30/360": DayCount.THIRTY_E_360, "ACT/365F": DayCount.ACT_365F,
         "ACT/365": DayCount.ACT_365F, "ACT/ACT": DayCount.ACT_ACT_ISDA}
SECTOR_IDX = {s.lower(): i for i, s in enumerate(SECTORS)}


def _rating(v: str) -> int:
    v = v.strip().upper()
    if v in RATINGS:
        return RATINGS.index(v) + 1
    if v.isdigit() and 1 <= int(v) <= len(RATINGS):
        return int(v)
    raise ValueError(f"unknown rating '{v}' (use {RATINGS} or 1-8)")


def _sector(v: str) -> int:
    v = v.strip().lower()
    if v in SECTOR_IDX:
        return SECTOR_IDX[v]
    if v.isdigit() and int(v) < len(SECTORS):
        return int(v)
    raise ValueError(f"unknown sector '{v}' (use {SECTORS} or 0-{len(SECTORS) - 1})")


def load_bonds(path: str, settle: date) -> tuple[list[BondRecord], np.ndarray, list[str]]:
    """Returns (records, labels with NaN where unlabelled, ids). Raises ValueError listing bad rows."""
    records, labels, ids, errors = [], [], [], []
    seen_ids: set[str] = set()
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"missing required columns: {missing}")
        for ln, row in enumerate(rd, start=2):
            try:
                if any(row.get(c) is None for c in REQUIRED):
                    raise ValueError("truncated row (missing column values)")
                mat = date.fromisoformat(row["maturity"].strip())
                if mat <= settle:
                    raise ValueError(f"maturity {mat} is not after settlement {settle}")
                cpn = float(row["coupon"])
                if not 0.0 <= cpn <= 0.5:
                    raise ValueError("coupon must be a decimal in [0, 0.5] (e.g. 0.085)")
                basis = BASIS.get(row["basis"].strip().upper())
                if basis is None:
                    raise ValueError(f"unknown basis '{row['basis']}' (use {list(BASIS)})")
                bond = Bond(mat, cpn, int(row["freq"]), basis)
                size = float(row["issue_size_cr"])
                days = float(row["days_since_trade"])
                secured = int(row["secured"])
                trades = int(row["trades_30d"])
                if not math.isfinite(size) or size <= 0:
                    raise ValueError("issue_size_cr must be finite and > 0")
                if not math.isfinite(days) or days < 0 or trades < 0:
                    raise ValueError("days_since_trade must be finite and >= 0; trades_30d must be >= 0")
                if secured not in (0, 1):
                    raise ValueError(f"secured must be 0 or 1, got {secured}")
                rec = BondRecord(bond, _rating(row["rating"]), _sector(row["sector"]), size, secured, days, trades)
                lab = (row.get("spread_bps") or "").strip()
                if lab:
                    val = float(lab)
                    if not math.isfinite(val):
                        raise ValueError("spread_bps must be finite")
                    labels.append(val)
                else:
                    labels.append(np.nan)
                row_id = (row.get("id") or str(ln - 1)).strip()
                if row_id in seen_ids:
                    raise ValueError(f"duplicate id '{row_id}'")
                seen_ids.add(row_id)
                records.append(rec)
                ids.append(row_id)
            except (ValueError, KeyError) as e:
                errors.append(f"line {ln}: {e}")
    if errors:
        raise ValueError("invalid input rows:\n  " + "\n  ".join(errors[:10]) + (f"\n  ... {len(errors)} total" if len(errors) > 10 else ""))
    if not records:
        raise ValueError("no bonds found in input file")
    return records, np.array(labels), ids


def write_sample(path: str, n: int = 400, n_labelled: int = 300, seed: int = 2026) -> None:
    from .synthetic import generate_universe
    u = generate_universe(n, seed)
    lab = set(np.flatnonzero(u.observed)[:n_labelled].tolist())
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id"] + REQUIRED + ["spread_bps"])
        for i, r in enumerate(u.records):
            w.writerow([f"BOND{i:04d}", r.bond.maturity.isoformat(), f"{r.bond.coupon:.4f}", r.bond.freq,
                        r.bond.basis.value, RATINGS[r.rating - 1], SECTORS[r.sector], f"{r.issue_size_cr:.1f}",
                        r.secured, f"{r.days_since_trade:.1f}", r.trades_30d,
                        f"{u.true_spread_bps[i]:.2f}" if i in lab else ""])


def write_valuations(path: str, ids, vals, labelled_mask) -> None:
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "price_lo", "price_pt", "price_hi", "spread_lo_bps", "spread_pt_bps", "spread_hi_bps",
                    "yield_pt", "in_support", "confidence", "used_as_label"])
        for i, v, m in zip(ids, vals, labelled_mask):
            w.writerow([i, f"{v.price_lo:.4f}", f"{v.price_pt:.4f}", f"{v.price_hi:.4f}", f"{v.spread_lo_bps:.2f}",
                        f"{v.spread_pt_bps:.2f}", f"{v.spread_hi_bps:.2f}", f"{v.yield_pt:.6f}", int(v.in_support),
                        v.confidence, int(m)])
