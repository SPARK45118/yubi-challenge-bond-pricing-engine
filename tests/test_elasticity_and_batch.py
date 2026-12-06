from datetime import date
from decimal import Decimal
import time

import numpy as np

from bond_engine import (
    BatchBondPricer,
    BondElasticityAnalyzer,
    BondPricer,
    BondTermSheet,
    BusinessDayConvention,
    ConstantElasticityDemand,
    CouponType,
    DayCountConvention,
    DemandModel,
    Frequency,
    InterpolationMethod,
    LinearDemand,
    LogisticDemand,
    MarketDataSnapshot,
    OrderBookDemand,
    YieldCurve,
)


def _make_bond(bond_id: str, coupon: str, years: int = 5) -> BondTermSheet:
    return BondTermSheet(
        bond_id=bond_id,
        issue_date=date(2025, 1, 15),
        dated_date=date(2025, 1, 15),
        maturity_date=date(2025 + years, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal(coupon),
        coupon_type=CouponType.FIXED,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar_name="TARGET",
        settlement_days=2,
    )


def test_demand_models_and_elasticity():
    iso = ConstantElasticityDemand(scale_a="1e8", elasticity_eta="2.5")
    assert abs(iso.point_elasticity(Decimal("100")) - Decimal("-2.5")) < Decimal("1e-12")
    q = iso.quantity(Decimal("100"))
    assert abs(iso.clearing_price(q) - Decimal("100")) < Decimal("1e-12")

    lin = LinearDemand(intercept_a="1000", slope_b="5")
    # At P=100, Q=500, eps = -5*100/500 = -1.0 (unit elastic)
    assert abs(lin.point_elasticity(Decimal("100")) - Decimal("-1")) < Decimal("1e-12")
    assert abs(lin.clearing_price(Decimal("500")) - Decimal("100")) < Decimal("1e-12")

    logi = LogisticDemand(max_quantity="1000", steepness_k="0.2", midpoint_price="100")
    assert abs(logi.quantity(Decimal("100")) - Decimal("500")) < Decimal("1e-12")
    # At midpoint Q=0.5*Q_max, eps = -k * P * 0.5 = -0.2 * 100 * 0.5 = -10
    assert abs(logi.point_elasticity(Decimal("100")) - Decimal("-10")) < Decimal("1e-12")

    book = OrderBookDemand([("101", "100"), ("100", "200"), ("99", "300")])
    assert book.quantity(Decimal("101")) == Decimal("100")
    assert book.quantity(Decimal("100")) == Decimal("300")
    assert book.quantity(Decimal("99")) == Decimal("600")
    assert book.clearing_price(Decimal("300")) == Decimal("100")

    arc = DemandModel.arc_elasticity(Decimal("100"), Decimal("300"), Decimal("99"), Decimal("600"))
    assert arc < Decimal("0")


def test_bond_coupled_elasticity_and_clearing():
    bond = _make_bond("CORP_5Y", "0.065")
    val_date = date(2025, 3, 10)
    curve = YieldCurve.from_points([(0.5, "0.045"), (2.0, "0.05"), (5.0, "0.055"), (10.0, "0.06")])
    mkt = MarketDataSnapshot(valuation_date=val_date, yield_curve=curve, credit_spread_bps=Decimal("100"))

    pricer = BondPricer()
    priced = pricer.price(bond, mkt)

    demand = LogisticDemand(max_quantity="500000000", steepness_k="0.35", midpoint_price="100")
    analyzer = BondElasticityAnalyzer(pricer)
    metrics = analyzer.analyze(priced, demand)

    # Higher yield -> lower price -> higher demand -> dq_dy > 0 and yield_elasticity > 0
    assert metrics.price_elasticity < Decimal("0")
    assert metrics.dq_dy > Decimal("0")
    assert metrics.yield_elasticity > Decimal("0")
    assert metrics.regime == "ELASTIC"

    clear = analyzer.solve_clearing_price_and_ytm(bond, val_date, demand, "250000000")
    assert abs(clear.clearing_clean_price - Decimal("100")) < Decimal("1e-12")
    assert clear.clearing_ytm > Decimal("0")


def test_batch_vs_exact_parity_and_determinism():
    bonds = [
        _make_bond(f"BOND_{i}", f"{0.03 + 0.005 * i:.4f}", years=2 + (i % 8))
        for i in range(20)
    ]
    val_date = date(2025, 3, 10)
    curve = YieldCurve.from_points(
        [(0.5, "0.04"), (2.0, "0.045"), (5.0, "0.05"), (10.0, "0.055")],
        interpolation=InterpolationMethod.FLAT_FORWARD,
    )
    mkt = MarketDataSnapshot(valuation_date=val_date, yield_curve=curve, credit_spread_bps=Decimal("75"))

    exact_pricer = BondPricer()
    compiled = BatchBondPricer.compile_portfolio(bonds, val_date)
    batch_res1 = BatchBondPricer.price_compiled(compiled, mkt)
    batch_res2 = BatchBondPricer.price_compiled(compiled, mkt)

    # Bit-for-bit determinism
    assert np.array_equal(batch_res1.dirty_prices, batch_res2.dirty_prices)
    assert np.array_equal(batch_res1.ytms, batch_res2.ytms)

    # Parity with Decimal exact pricer
    for i, bond in enumerate(bonds):
        exact = exact_pricer.price(bond, mkt)
        assert abs(batch_res1.dirty_prices[i] - float(exact.dirty_price)) < 1e-10
        assert abs(batch_res1.clean_prices[i] - float(exact.clean_price)) < 1e-10
        assert abs(batch_res1.ytms[i] - float(exact.ytm)) < 1e-10
        assert abs(batch_res1.modified_durations[i] - float(exact.modified_duration)) < 1e-9
        assert abs(batch_res1.convexities[i] - float(exact.convexity)) < 1e-8


def test_high_throughput_batch_10000_bonds():
    template_bonds = [_make_bond(f"T_{i}", f"{0.04 + 0.002 * i:.4f}", years=5) for i in range(10)]
    val_date = date(2025, 3, 10)
    base_compiled = BatchBondPricer.compile_portfolio(template_bonds, val_date)

    # Tile to 10,000 bonds
    n_tiles = 1000
    from bond_engine.batch_pricer import CompiledBondPortfolio

    large_portfolio = CompiledBondPortfolio(
        bond_ids=tuple(f"B_{k}" for k in range(10 * n_tiles)),
        times=np.tile(base_compiled.times, (n_tiles, 1)),
        ytm_times=np.tile(base_compiled.ytm_times, (n_tiles, 1)),
        amounts=np.tile(base_compiled.amounts, (n_tiles, 1)),
        active_mask=np.tile(base_compiled.active_mask, (n_tiles, 1)),
        accrued=np.tile(base_compiled.accrued, n_tiles),
        comp_freq=np.tile(base_compiled.comp_freq, n_tiles),
        valuation_date=val_date,
    )
    curve = YieldCurve.from_points([(0.5, "0.04"), (2.0, "0.045"), (5.0, "0.05"), (10.0, "0.055")])
    mkt = MarketDataSnapshot(valuation_date=val_date, yield_curve=curve, credit_spread_bps=Decimal("50"))

    t0 = time.perf_counter()
    res = BatchBondPricer.price_compiled(large_portfolio, mkt)
    elapsed = time.perf_counter() - t0

    assert len(res.dirty_prices) == 10_000
    assert np.all(np.isfinite(res.ytms))
    # Should easily price 10,000 bonds + solve YTM + duration + convexity in < 1 second
    assert elapsed < 1.0
