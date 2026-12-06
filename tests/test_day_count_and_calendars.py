from datetime import date
from decimal import Decimal

from bond_engine import (
    BusinessDayConvention,
    DayCountConvention,
    HolidayCalendar,
    get_calendar,
    year_fraction,
)


def test_act_360_and_act_365f():
    d1 = date(2025, 1, 1)
    d2 = date(2025, 7, 1)
    days = Decimal((d2 - d1).days)  # 181
    assert abs(year_fraction(d1, d2, DayCountConvention.ACT_360) - days / Decimal(360)) < Decimal("1e-27")
    assert abs(year_fraction(d1, d2, DayCountConvention.ACT_365F) - days / Decimal(365)) < Decimal("1e-27")


def test_act_act_isda_leap_split():
    # 2024 is leap (366), 2025 is non-leap (365)
    d1 = date(2024, 7, 1)
    d2 = date(2025, 7, 1)
    expected = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    actual = year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA)
    assert abs(actual - expected) < Decimal("1e-25")


def test_act_act_icma_semi_annual():
    d1 = date(2025, 1, 15)
    d2 = date(2025, 4, 15)
    ref_end = date(2025, 7, 15)
    actual = year_fraction(
        d1,
        d2,
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=d1,
        ref_end=ref_end,
        frequency=2,
    )
    expected = Decimal((d2 - d1).days) / (Decimal(2) * Decimal((ref_end - d1).days))
    assert abs(actual - expected) < Decimal("1e-27")


def test_thirty_360_variants():
    # Feb 28 (non-leap) to Mar 31 under 30/360_US vs 30E/360
    d1 = date(2025, 2, 28)
    d2 = date(2025, 3, 31)
    # 30/360_US: d1 is Feb EOM -> 30; d2=31 and d1>=30 -> d2=30 -> 30 days
    assert abs(year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) - Decimal(30) / Decimal(360)) < Decimal("1e-27")
    # 30E/360: d1=28, d2=30 -> 32 days
    assert abs(year_fraction(d1, d2, DayCountConvention.THIRTY_E_360) - Decimal(32) / Decimal(360)) < Decimal("1e-27")
    # 30E/360_ISDA: d1 is EOM -> 30, d2 is EOM (Mar) -> 30 -> 30 days
    assert abs(year_fraction(d1, d2, DayCountConvention.THIRTY_E_360_ISDA) - Decimal(30) / Decimal(360)) < Decimal("1e-27")


def test_business_day_conventions():
    cal = get_calendar("WEEKEND_ONLY")
    # 2025-05-31 is Saturday; FOLLOWING -> June 2 (month change), MODIFIED_FOLLOWING -> May 30 (Friday)
    sat = date(2025, 5, 31)
    assert cal.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat
    assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2025, 6, 2)
    assert cal.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2025, 5, 30)

    # 2025-06-01 is Sunday; PRECEDING -> May 30, MODIFIED_PRECEDING -> June 2
    sun = date(2025, 6, 1)
    assert cal.adjust(sun, BusinessDayConvention.PRECEDING) == date(2025, 5, 30)
    assert cal.adjust(sun, BusinessDayConvention.MODIFIED_PRECEDING) == date(2025, 6, 2)


def test_custom_holiday_calendar():
    cal = HolidayCalendar("CUSTOM", holidays=[date(2025, 7, 4)])
    assert not cal.is_business_day(date(2025, 7, 4))
    assert cal.advance_business_days(date(2025, 7, 3), 1) == date(2025, 7, 7)
