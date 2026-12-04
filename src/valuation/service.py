"""Value a user-supplied CSV of bonds end to end."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np

from .cashflows import build_schedule
from .curve import NelsonSiegel
from .engine import Valuer
from .features import build_features
from .io import load_bonds, write_valuations
from .synthetic import SETTLE, generate_universe

MIN_LABELS = 200


def value_csv(path: str, out: str = "results/valuations.csv", settle: date = SETTLE, alpha: float = 0.10,
              seed: int = 7, curve_shift_bps: float = 0.0, mondrian: bool = False,
              mondrian_by: str = "liquidity", curve: NelsonSiegel | None = None,
              split_by_recency: bool = False) -> dict:
    curve = (curve or NelsonSiegel()).shifted(curve_shift_bps)
    records, labels, ids = load_bonds(path, settle)
    sched = [build_schedule(r.bond, settle) for r in records]
    X = build_features(records, sched, curve)
    lab = ~np.isnan(labels)

    if lab.sum() >= MIN_LABELS:                       # train on the user's own labelled bonds
        source = "csv_labels"
        lab_idx = np.flatnonzero(lab)
        if split_by_recency:
            idx = lab_idx[np.argsort([-records[i].days_since_trade for i in lab_idx], kind="stable")]
        else:
            idx = np.random.default_rng(seed).permutation(lab_idx)
        h = int(0.7 * len(idx))
        tr, cal = idx[:h], idx[h:]
        unl = X[~lab] if (~lab).sum() >= 20 else None   # unlabelled rows => covariate-shift weighting
        v = Valuer(curve, settle, alpha, seed, mondrian=mondrian, mondrian_by=mondrian_by).fit(
            X[tr], labels[tr], X[cal], labels[cal], unl)
        used = lab
    else:                                             # fall back to a synthetic-trained model
        source = "synthetic_fallback"
        u = generate_universe(8000, seed, settle=settle)
        Xu, yu = build_features(u.records, u.schedules, curve), u.true_spread_bps
        o = np.flatnonzero(u.observed)
        h = int(0.7 * len(o))
        v = Valuer(curve, settle, alpha, seed, mondrian=mondrian, mondrian_by=mondrian_by).fit(
            Xu[o[:h]], yu[o[:h]], Xu[o[h:]], yu[o[h:]])
        used = np.zeros(len(records), dtype=bool)

    vals = v.value(records)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    write_valuations(out, ids, vals, used)
    return {"n_bonds": len(records), "n_labelled": int(lab.sum()), "model_source": source,
            "n_out_of_support": int(sum(not x.in_support for x in vals)), "output": out}
