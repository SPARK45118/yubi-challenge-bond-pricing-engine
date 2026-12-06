"""End-to-end demo and throughput benchmark for the Bond Pricing & Elasticity Engine."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
import time

import numpy as np

from bond_engine import (
    AmortizationPoint,
    BatchBondPricer,
    BondElasticityAnalyzer,
    BondPricer,
    BondTermSheet,
    BusinessDayConvention,
    CompiledBondPortfolio,
    CouponType,
    DayCountConvention,
    EmbeddedOptionPoint,
    Frequency,
    InterpolationMethod,
    LogisticDemand,
    MarketDataSnapshot,
    StepCoupon,
    YieldCurve,
)


def main() -> None:
    val_date = date(2025, 3, 10)
    curve = YieldCurve.from_points(
        [(0.25, "0.042"), (1.0, "0.045"), (3.0, "0.048"), (5.0, "0.052"), (10.0, "0.056")],
        interpolation=InterpolationMethod.LOG_LINEAR_DF,
    )
    mkt = MarketDataSnapshot(
        valuation_date=val_date,
        yield_curve=curve,
        credit_spread_bps=Decimal("110"),
    )

    # 1. Complex structured bond: short first stub, step-up coupon, amortizing, callable
    complex_bond = BondTermSheet(
        bond_id="CORP_STEPUP_CALL_2030",
        issue_date=date(2025, 1, 15),
        dated_date=date(2025, 1, 15),
        first_coupon_date=date(2025, 4, 15),
        maturity_date=date(2030, 1, 15),
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.055"),
        coupon_type=CouponType.STEP_UP,
        frequency=Frequency.SEMI_ANNUAL,
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        calendar_name="IN_MUMBAI",
        settlement_days=2,
        step_schedule=(
            StepCoupon(effective_date=date(2027, 4, 15), rate=Decimal("0.0675")),
        ),
        amortization_schedule=(
            AmortizationPoint(payment_date=date(2028, 4, 15), redemption_fraction=Decimal("0.25")),
            AmortizationPoint(payment_date=date(2029, 4, 15), redemption_fraction=Decimal("0.25")),
        ),
        call_schedule=(
            EmbeddedOptionPoint(exercise_date=date(2028, 4, 15), price_pct=Decimal("101")),
        ),
    )

    pricer = BondPricer()
    res = pricer.price(complex_bond, mkt, compute_z_spread=True)
    print(f"=== Single Complex Bond Valuation ({res.bond_id}) ===")
    print(f"Settlement Date : {res.settlement_date}")
    print(f"Dirty Price     : {res.dirty_price:.6f}")
    print(f"Clean Price     : {res.clean_price:.6f}")
    print(f"Accrued Interest: {res.accrued_interest:.6f}")
    print(f"YTM / YTC / YTW : {res.ytm:.6%} / {res.ytc:.6%} / {res.ytw:.6%}")
    print(f"Z-Spread (bps)  : {res.z_spread_bps:.4f}")
    print(f"ModDur / Conv   : {res.modified_duration:.4f} / {res.convexity:.4f}")
    print(f"DV01            : {res.dv01:.6f}")

    # 2. Price Elasticity of Demand & Market Clearing
    demand = LogisticDemand(max_quantity="500000000", steepness_k="0.30", midpoint_price="100")
    analyzer = BondElasticityAnalyzer(pricer)
    elast = analyzer.analyze(res, demand)
    clearing = analyzer.solve_clearing_price_and_ytm(complex_bond, val_date, demand, "300000000")
    print("\n=== Price Elasticity of Demand ===")
    print(f"Quantity Demanded : {elast.quantity_demanded:,.2f}")
    print(f"Price Elasticity  : {elast.price_elasticity:.4f} ({elast.regime})")
    print(f"Yield Elasticity  : {elast.yield_elasticity:.4f}")
    print(f"Clearing Clean Px : {clearing.clearing_clean_price:.6f} (YTM={clearing.clearing_ytm:.6%})")

    # 3. High-Throughput Batch Benchmark (50,000 bonds)
    template = [
        BondTermSheet(
            bond_id=f"T_{i}",
            issue_date=date(2025, 1, 15),
            dated_date=date(2025, 1, 15),
            maturity_date=date(2030, 1, 15),
            face_value=Decimal("100"),
            coupon_rate=Decimal(f"{0.04 + 0.002 * i:.4f}"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        for i in range(10)
    ]
    base = BatchBondPricer.compile_portfolio(template, val_date)
    n_tiles = 5000  # 50,000 bonds
    portfolio = CompiledBondPortfolio(
        bond_ids=tuple(f"B_{k}" for k in range(10 * n_tiles)),
        times=np.tile(base.times, (n_tiles, 1)),
        ytm_times=np.tile(base.ytm_times, (n_tiles, 1)),
        amounts=np.tile(base.amounts, (n_tiles, 1)),
        active_mask=np.tile(base.active_mask, (n_tiles, 1)),
        accrued=np.tile(base.accrued, n_tiles),
        comp_freq=np.tile(base.comp_freq, n_tiles),
        valuation_date=val_date,
    )
    t0 = time.perf_counter()
    batch_res = BatchBondPricer.price_compiled(portfolio, mkt)
    elapsed = time.perf_counter() - t0
    throughput = len(batch_res.dirty_prices) / elapsed
    print("\n=== Batch Throughput Benchmark ===")
    print(f"Priced {len(batch_res.dirty_prices):,} bonds (PV + YTM + Duration + Convexity + DV01)")
    print(f"Elapsed: {elapsed:.4f} s | Throughput: {throughput:,.0f} bonds/sec")


if __name__ == "__main__":
    main()
