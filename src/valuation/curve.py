"""Benchmark (government) zero curve: Nelson-Siegel."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class NelsonSiegel:
    beta0: float = 0.072   # long-run level
    beta1: float = -0.018  # slope (short end = beta0 + beta1)
    beta2: float = 0.010   # curvature
    tau: float = 2.5

    def rate(self, t):
        t = np.maximum(np.asarray(t, dtype=float), 1e-6)
        x = t / self.tau
        f1 = (1.0 - np.exp(-x)) / x
        f2 = f1 - np.exp(-x)
        return self.beta0 + self.beta1 * f1 + self.beta2 * f2

    def shifted(self, bps: float) -> "NelsonSiegel":
        return replace(self, beta0=self.beta0 + bps / 1e4)
