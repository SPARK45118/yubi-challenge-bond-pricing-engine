from datetime import date
from decimal import Decimal

from bond_engine import (
    AmortizationPoint,
    BondPricer,
    BondTermSheet,
    BusinessDayConvention,
    CouponType,
    DayCountConvention,
    EmbeddedOptionPoint,
    Frequency,
    InterpolationMethod,
    MarketDataSnapshot,
    StepCoupon,
    YieldCurve,
    generate_cash_flow_schedule,
)


def _sample_fixed_bond(**overrides) -> BondTermSheet:
    defaults = dict(
        bond_id="UST_5Y_FIXED",
        issue_date=date(2025, 1, 15),
        dated_date=date(2025, 1, 15),
        maturity_date=date(2030, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        coupon_type=CouponType.FIXED,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        calendar_name="WEEKEND_ONLY",
        settlement_days=0,
    )
    defaults.update(overrides)
    return BondTermSheet(**defaults)


def test_par_bond_pricing_and_ytm_roundtrip():
    bond = _sample_fixed_bond()
    pricer = BondPricer()
    res = pricer.price_from_ytm(bond, date(2025, 1, 15), "0.06")
    assert abs(res.dirty_price - Decimal("100")) < Decimal("1e-12")
    assert abs(res.clean_price - Decimal("100")) < Decimal("1e-12")
    assert res.accrued_interest == Decimal("0")

    # Round-trip YTM from clean price
    solved_ytm = pricer.ytm_from_clean_price(bond, date(2025, 4, 15), res.clean_price)
    res_mid = pricer.price_from_ytm(bond, date(2025, 4, 15), "0.06")
    solved_mid = pricer.ytm_from_clean_price(bond, date(2025, 4, 15), res_mid.clean_price)
    assert abs(solved_mid - Decimal("0.06")) < Decimal("1e-12")
    assert solved_ytm != Decimal("0")


def test_zero_coupon_bond():
    bond = _sample_fixed_bond(
        bond_id="ZERO_5Y",
        coupon_rate=Decimal("0"),
        coupon_type=CouponType.ZERO_COUPON,
        frequency=Frequency.ZERO,
        day_count=DayCountConvention.ACT_365F,
    )
    pricer = BondPricer()
    res = pricer.price_from_ytm(bond, date(2025, 1, 15), "0.05")
    # 5 years semi-annual compounding: 100 / (1.025)^(2 * 1826/365)
    assert Decimal("77") < res.dirty_price < Decimal("79")
    assert res.accrued_interest == Decimal("0")
    solved = pricer.ytm_from_clean_price(bond, date(2025, 1, 15), res.clean_price)
    assert abs(solved - Decimal("0.05")) < Decimal("1e-12")


def test_stub_periods_step_up_and_amortizing():
    bond = _sample_fixed_bond(
        bond_id="COMPLEX_STRUCTURED",
        dated_date=date(2025, 1, 15),
        first_coupon_date=date(2025, 4, 15),       # 3M short first stub
        penultimate_coupon_date=date(2026, 4, 15), # 9M long last stub to 2027-01-15
        maturity_date=date(2027, 1, 15),
        coupon_type=CouponType.STEP_UP,
        coupon_rate=Decimal("0.04"),
        step_schedule=(
            StepCoupon(effective_date=date(2026, 1, 15), rate=Decimal("0.06")),
        ),
        amortization_schedule=(
            AmortizationPoint(payment_date=date(2026, 4, 15), redemption_fraction=Decimal("0.50")),
        ),
    )
    sched = generate_cash_flow_schedule(bond)
    assert sched[0].is_stub is True
    assert sched[0].payment_date == date(2025, 4, 15)
    assert sched[-1].is_stub is True
    assert sched[-1].payment_date == date(2027, 1, 15)
    # After 50% amortization on 2026-04-15, final principal should be 50
    assert sched[-1].principal_amount == Decimal("50")
    assert sched[-1].coupon_rate == Decimal("0.06")
    assert sched[-1].remaining_notional == Decimal("0")


def test_floating_rate_with_floor_and_cap():
    bond = _sample_fixed_bond(
        bond_id="FRN_CAP_FLOOR",
        coupon_type=CouponType.FLOATING,
        spread_bps=Decimal("150"),
        floor_rate=Decimal("0.04"),
        cap_rate=Decimal("0.08"),
    )
    fixings = {
        date(2025, 1, 15): Decimal("0.01"),  # 1% + 150bps = 2.5% -> floored to 4%
        date(2026, 1, 15): Decimal("0.08"),  # 8% + 150bps = 9.5% -> capped to 8%
    }
    sched = generate_cash_flow_schedule(bond, reference_rates=fixings)
    assert sched[0].coupon_rate == Decimal("0.04")
    assert sched[2].coupon_rate == Decimal("0.08")


def test_ex_dividend_clean_price_continuity():
    bond = _sample_fixed_bond(ex_dividend_days=7)
    pricer = BondPricer()
    # Coupon is 2025-07-15; ex-div starts 2025-07-08
    res_before = pricer.price_from_ytm(bond, date(2025, 7, 7), "0.06")
    res_ex = pricer.price_from_ytm(bond, date(2025, 7, 8), "0.06")
    assert res_before.is_ex_dividend is False
    assert res_ex.is_ex_dividend is True
    assert res_ex.accrued_interest < Decimal("0")
    # Clean price should remain ~100 across the ex-div boundary
    assert abs(res_before.clean_price - Decimal("100")) < Decimal("0.05")
    assert abs(res_ex.clean_price - Decimal("100")) < Decimal("0.05")


def test_curve_pricing_z_spread_and_callable_ytw():
    curve = YieldCurve.from_points(
        [(0.5, "0.04"), (2.0, "0.045"), (5.0, "0.05"), (10.0, "0.055")],
        interpolation=InterpolationMethod.LOG_LINEAR_DF,
    )
    mkt = MarketDataSnapshot(
        valuation_date=date(2025, 1, 15),
        yield_curve=curve,
        credit_spread_bps=Decimal("125"),
    )
    bond = _sample_fixed_bond(
        coupon_rate=Decimal("0.07"),
        call_schedule=(
            EmbeddedOptionPoint(exercise_date=date(2027, 1, 15), price_pct=Decimal("101")),
        ),
    )
    pricer = BondPricer()
    res = pricer.price(bond, mkt, compute_z_spread=True)
    assert res.z_spread_bps is not None
    assert abs(res.z_spread_bps - Decimal("125")) < Decimal("1e-8")
    assert res.ytc is not None
    assert res.ytw is not None
    assert res.ytw <= res.ytm
