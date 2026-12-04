"""Day-count conventions and calendar helpers. Pure, deterministic, no I/O."""
from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    THIRTY_E_360 = "30E/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT"


def days_in_month(y: int, m: int) -> int:
    return calendar.monthrange(y, m)[1]


def add_months(d: date, months: int, eom: bool = False, anchor_day: int | None = None) -> date:
    """Shift ``d`` by ``months`` keeping the anchor day, clipped to month length.

    ``eom=True`` pins the result to the last day of the month (end-of-month rule).
    """
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    last = days_in_month(y, m)
    day = last if eom else min(anchor_day or d.day, last)
    return date(y, m, day)


def days_between(d1: date, d2: date, basis: DayCount) -> int:
    """Day count between two dates under ``basis`` (30E/360 or actual)."""
    if basis is DayCount.THIRTY_E_360:
        dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
        return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)
    return (d2 - d1).days


def year_fraction(d1: date, d2: date, basis: DayCount) -> float:
    """Year fraction from d1 to d2 (d2 >= d1)."""
    if d2 < d1:
        raise ValueError("d2 must be >= d1")
    if basis is DayCount.THIRTY_E_360:
        return days_between(d1, d2, basis) / 360.0
    if basis is DayCount.ACT_365F:
        return (d2 - d1).days / 365.0
    # ACT/ACT ISDA: split across calendar years, each over its own year length.
    if d1.year == d2.year:
        return (d2 - d1).days / (366.0 if calendar.isleap(d1.year) else 365.0)
    total = 0.0
    start = d1
    for y in range(d1.year, d2.year):
        end = date(y + 1, 1, 1)
        total += (end - start).days / (366.0 if calendar.isleap(y) else 365.0)
        start = end
    total += (d2 - start).days / (366.0 if calendar.isleap(d2.year) else 365.0)
    return total
