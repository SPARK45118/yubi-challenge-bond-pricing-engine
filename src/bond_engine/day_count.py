"""Deterministic high-precision day-count fraction calculations."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal
from typing import Optional

from bond_engine.calendars import is_end_of_month
from bond_engine.models import DayCountConvention
from bond_engine.precision import high_precision_context


def _is_leap_year(year: int) -> bool:
    return calendar.isleap(year)


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: int = 1,
    is_termination: bool = False,
) -> Decimal:
    """Compute exact year fraction between `start` and `end` under `convention`."""
    if end == start:
        return Decimal("0")
    if end < start:
        return -year_fraction(
            end,
            start,
            convention=convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
            is_termination=is_termination,
        )

    with high_precision_context():
        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)

        if convention == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)

        if convention == DayCountConvention.ACT_ACT_ISDA:
            if start.year == end.year:
                denom = Decimal(366 if _is_leap_year(start.year) else 365)
                return Decimal((end - start).days) / denom

            total = Decimal(0)
            # First partial year
            year_end = date(start.year + 1, 1, 1)
            denom_start = Decimal(366 if _is_leap_year(start.year) else 365)
            total += Decimal((year_end - start).days) / denom_start

            # Full intervening years
            for y in range(start.year + 1, end.year):
                total += Decimal(1)

            # Final partial year
            year_start = date(end.year, 1, 1)
            denom_end = Decimal(366 if _is_leap_year(end.year) else 365)
            total += Decimal((end - year_start).days) / denom_end
            return total

        if convention == DayCountConvention.ACT_ACT_ICMA:
            r_start = ref_start or start
            r_end = ref_end or end
            ref_days = (r_end - r_start).days
            if ref_days <= 0:
                raise ValueError("ACT/ACT_ICMA requires ref_end > ref_start")
            freq = frequency if frequency > 0 else 1
            return Decimal((end - start).days) / (Decimal(freq) * Decimal(ref_days))

        if convention == DayCountConvention.THIRTY_360_US:
            d1 = start.day
            d2 = end.day
            m1, y1 = start.month, start.year
            m2, y2 = end.month, end.year

            d1_feb_eom = m1 == 2 and is_end_of_month(start)
            d2_feb_eom = m2 == 2 and is_end_of_month(end)
            if d1_feb_eom and d2_feb_eom:
                d2 = 30
            if d1_feb_eom:
                d1 = 30
            if d2 == 31 and d1 >= 30:
                d2 = 30
            if d1 == 31:
                d1 = 30

            days = 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)
            return Decimal(days) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360:
            d1 = 30 if start.day == 31 else start.day
            d2 = 30 if end.day == 31 else end.day
            days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
            return Decimal(days) / Decimal(360)

        if convention == DayCountConvention.THIRTY_E_360_ISDA:
            d1 = 30 if is_end_of_month(start) else start.day
            if is_end_of_month(end) and not (is_termination and end.month == 2):
                d2 = 30
            else:
                d2 = end.day
            days = 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)
            return Decimal(days) / Decimal(360)

    raise ValueError(f"Unsupported DayCountConvention: {convention}")
