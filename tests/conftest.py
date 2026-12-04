import numpy as np
import pytest

from valuation.engine import Valuer
from valuation.features import build_features
from valuation.synthetic import generate_universe


@pytest.fixture(scope="session")
def fitted():
    u = generate_universe(5000, seed=11)
    X, y = build_features(u.records, u.schedules, u.curve), u.true_spread_bps
    obs = np.flatnonzero(u.observed)
    h = int(len(obs) * 0.6)
    v = Valuer(u.curve, u.settle, 0.10, 11).fit(X[obs[:h]], y[obs[:h]], X[obs[h:]], y[obs[h:]])
    return u, X, y, v
