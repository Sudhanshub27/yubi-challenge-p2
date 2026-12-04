"""Instrument definition: a fixed-rate bullet bond (term-sheet conventions)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from .daycount import DayCount

VALID_FREQ = (1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    maturity: date
    coupon: float            # annual coupon rate, decimal (0.085 = 8.5%); 0.0 => zero-coupon
    freq: int = 2            # coupons per year
    basis: DayCount = DayCount.THIRTY_E_360
    face: float = 100.0
    redemption: float = 100.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "basis", DayCount(self.basis))   # coerce/validate (rejects numpy str etc.)
        if self.freq not in VALID_FREQ:
            raise ValueError(f"freq must be one of {VALID_FREQ}, got {self.freq}")
        if self.coupon < 0:
            raise ValueError("coupon must be >= 0")
        if self.face <= 0 or self.redemption <= 0:
            raise ValueError("face and redemption must be > 0")
