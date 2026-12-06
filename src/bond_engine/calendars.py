"""Holiday calendars and business day conventions."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Dict, FrozenSet, Iterable, Optional

from bond_engine.models import BusinessDayConvention


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    _, last_day = calendar.monthrange(d.year, d.month)
    return d.day == last_day


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add `months` (positive or negative) to `d`, optionally preserving EOM."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year = total_months // 12
    target_month = (total_months % 12) + 1
    _, last_day = calendar.monthrange(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        return date(target_year, target_month, last_day)
    return date(target_year, target_month, min(d.day, last_day))


class HolidayCalendar:
    """Deterministic business-day calendar with weekend and holiday support."""

    def __init__(
        self,
        name: str,
        holidays: Optional[Iterable[date]] = None,
        weekend_days: FrozenSet[int] = frozenset({5, 6}),
    ) -> None:
        self.name = name
        self.holidays: FrozenSet[date] = frozenset(holidays or ())
        self.weekend_days = weekend_days

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention == BusinessDayConvention.UNADJUSTED:
            return d

        if self.is_business_day(d):
            return d

        if convention in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_FOLLOWING and cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        if convention in (BusinessDayConvention.PRECEDING, BusinessDayConvention.MODIFIED_PRECEDING):
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            if convention == BusinessDayConvention.MODIFIED_PRECEDING and cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur += timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")

    def advance_business_days(self, d: date, n: int) -> date:
        """Advance `n` business days (positive or negative) from `d`."""
        if n == 0:
            return d
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = d
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur


# Built-in calendar registry (fixed/common holidays; custom calendars can be registered)
_CALENDAR_REGISTRY: Dict[str, HolidayCalendar] = {
    "WEEKEND_ONLY": HolidayCalendar("WEEKEND_ONLY"),
    "TARGET": HolidayCalendar(
        "TARGET",
        holidays=[
            # Fixed annual TARGET2 holidays for 2024-2030
            *[date(y, 1, 1) for y in range(2020, 2040)],
            *[date(y, 5, 1) for y in range(2020, 2040)],
            *[date(y, 12, 25) for y in range(2020, 2040)],
            *[date(y, 12, 26) for y in range(2020, 2040)],
        ],
    ),
    "US_GOVT": HolidayCalendar(
        "US_GOVT",
        holidays=[
            *[date(y, 1, 1) for y in range(2020, 2040)],
            *[date(y, 7, 4) for y in range(2020, 2040)],
            *[date(y, 11, 11) for y in range(2020, 2040)],
            *[date(y, 12, 25) for y in range(2020, 2040)],
        ],
    ),
    "IN_MUMBAI": HolidayCalendar(
        "IN_MUMBAI",
        holidays=[
            *[date(y, 1, 26) for y in range(2020, 2040)],  # Republic Day
            *[date(y, 5, 1) for y in range(2020, 2040)],   # Maharashtra Day
            *[date(y, 8, 15) for y in range(2020, 2040)],  # Independence Day
            *[date(y, 10, 2) for y in range(2020, 2040)],  # Gandhi Jayanti
            *[date(y, 12, 25) for y in range(2020, 2040)], # Christmas
        ],
    ),
}


def register_calendar(cal: HolidayCalendar) -> None:
    """Register a custom holiday calendar by name."""
    _CALENDAR_REGISTRY[cal.name] = cal


def get_calendar(name: str) -> HolidayCalendar:
    """Retrieve a registered holiday calendar."""
    if name not in _CALENDAR_REGISTRY:
        raise KeyError(f"Unknown calendar {name!r}. Available: {sorted(_CALENDAR_REGISTRY)}")
    return _CALENDAR_REGISTRY[name]
