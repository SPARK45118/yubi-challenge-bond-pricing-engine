"""Deterministic high-precision bond pricer, YTM/Z-spread solver, and risk analytics."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from bond_engine.day_count import year_fraction
from bond_engine.market_data import MarketDataSnapshot, YieldCurve
from bond_engine.models import (
    BondTermSheet,
    CashFlow,
    CouponType,
    DayCountConvention,
    Frequency,
    PricingResult,
)
from bond_engine.precision import decimal_ln, decimal_pow, high_precision_context, to_decimal
from bond_engine.schedule import (
    compute_accrued_interest,
    compute_settlement_date,
    generate_cash_flow_schedule,
)


def _cashflow_time_years(
    settlement_date: date,
    cf: CashFlow,
    bond: BondTermSheet,
) -> Decimal:
    """Compute time in years from `settlement_date` to `cf.payment_date`."""
    freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 2
    if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
        return year_fraction(
            settlement_date,
            cf.payment_date,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=cf.accrual_start,
            ref_end=cf.accrual_end,
            frequency=freq,
        )
    return year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_365F)


def _effective_future_flows(
    bond: BondTermSheet,
    schedule: List[CashFlow],
    settlement_date: date,
    is_ex_div: bool,
) -> List[Tuple[Decimal, Decimal, Decimal]]:
    """Return list of (t_curve, t_ytm, effective_cash_amount) for future cash flows."""
    freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 2
    future: List[Tuple[Decimal, Decimal, Decimal]] = []

    with high_precision_context():
        cum_ytm_t = Decimal("0")
        started = False
        for cf in schedule:
            if cf.payment_date <= settlement_date:
                continue

            if bond.coupon_type == CouponType.ZERO_COUPON:
                t_curve = year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_365F)
                t_ytm = t_curve
            else:
                if not started:
                    started = True
                    if cf.accrual_start <= settlement_date < cf.accrual_end:
                        cum_ytm_t = year_fraction(
                            settlement_date,
                            cf.accrual_end,
                            bond.day_count,
                            ref_start=cf.accrual_start,
                            ref_end=cf.accrual_end,
                            frequency=freq,
                        )
                    else:
                        cum_ytm_t = year_fraction(
                            settlement_date,
                            cf.accrual_start,
                            DayCountConvention.ACT_365F,
                        ) + cf.year_fraction
                else:
                    cum_ytm_t += cf.year_fraction
                t_curve = year_fraction(settlement_date, cf.payment_date, DayCountConvention.ACT_365F)
                t_ytm = cum_ytm_t

            amt = cf.total_amount
            if is_ex_div and cf.accrual_start <= settlement_date < cf.accrual_end:
                # Buyer does not receive the coupon during ex-dividend window
                amt = cf.principal_amount
            if amt == Decimal("0"):
                continue
            future.append((t_curve, t_ytm, amt))
    return future


def pv_from_ytm(
    flows: List[Tuple[Decimal, Decimal, Decimal]],
    ytm: Decimal,
    compounding_freq: int,
) -> Tuple[Decimal, Decimal, Decimal]:
    """Compute (PV, dPV/dy, d2PV/dy2) at annualized yield `ytm` with `compounding_freq`."""
    with high_precision_context():
        m = Decimal(compounding_freq)
        base = Decimal("1") + (ytm / m)
        if base <= Decimal("0"):
            raise ValueError(f"Invalid yield {ytm} for compounding frequency {compounding_freq}")

        pv = Decimal("0")
        dpv = Decimal("0")
        d2pv = Decimal("0")
        for _, t, amt in flows:
            n = m * t
            df = decimal_pow(base, -n)
            pv_i = amt * df
            pv += pv_i
            dpv -= (t / base) * pv_i
            d2pv += (t * (t + Decimal("1") / m) / (base * base)) * pv_i
        return pv, dpv, d2pv


def solve_ytm(
    flows: List[Tuple[Decimal, Decimal, Decimal]],
    target_dirty_price: Decimal,
    compounding_freq: int,
    initial_guess: Decimal = Decimal("0.05"),
    tol: Decimal = Decimal("1e-14"),
    max_iter: int = 100,
) -> Decimal:
    """Deterministic bracketed Newton-Raphson solver for Yield to Maturity."""
    if not flows:
        return Decimal("0")
    if target_dirty_price <= Decimal("0"):
        raise ValueError(f"target_dirty_price must be positive, got {target_dirty_price}")

    with high_precision_context():
        m = Decimal(compounding_freq)
        lo = -m + Decimal("0.0001")
        hi = Decimal("5.0")  # 500% annualized yield upper bound

        y = max(lo + Decimal("0.0001"), min(hi - Decimal("0.0001"), initial_guess))

        for _ in range(max_iter):
            pv, dpv, _ = pv_from_ytm(flows, y, compounding_freq)
            diff = pv - target_dirty_price
            if abs(diff) <= tol:
                return y

            if diff > Decimal("0"):
                lo = y
            else:
                hi = y

            # Newton step
            if dpv != Decimal("0"):
                y_new = y - diff / dpv
            else:
                y_new = (lo + hi) / Decimal("2")

            # Safeguard within bracket
            if y_new <= lo or y_new >= hi:
                y = (lo + hi) / Decimal("2")
            else:
                y = y_new

            if abs(hi - lo) <= tol:
                return (lo + hi) / Decimal("2")

        return y


def solve_z_spread_bps(
    flows: List[Tuple[Decimal, Decimal, Decimal]],
    curve: YieldCurve,
    target_dirty_price: Decimal,
    tol: Decimal = Decimal("1e-12"),
    max_iter: int = 100,
) -> Decimal:
    """Solve for constant Z-spread (in bps) over `curve` matching `target_dirty_price`."""
    if not flows:
        return Decimal("0")

    with high_precision_context():
        lo = Decimal("-2000")  # -2000 bps
        hi = Decimal("10000")  # +10000 bps

        def f(spread_bps: Decimal) -> Decimal:
            return sum(
                amt * curve.discount_factor(t_curve, spread_bps=spread_bps)
                for t_curve, _, amt in flows
            ) - target_dirty_price

        f_lo = f(lo)
        f_hi = f(hi)
        if f_lo * f_hi > Decimal("0"):
            # Fallback wide bracket
            lo, hi = Decimal("-5000"), Decimal("50000")

        for _ in range(max_iter):
            mid = (lo + hi) / Decimal("2")
            f_mid = f(mid)
            if abs(f_mid) <= tol or abs(hi - lo) <= tol:
                return mid
            if f_mid > Decimal("0"):
                lo = mid
            else:
                hi = mid
        return (lo + hi) / Decimal("2")


class BondPricer:
    """High-precision deterministic single-bond valuation and risk engine."""

    def price(
        self,
        bond: BondTermSheet,
        market_data: MarketDataSnapshot,
        compute_z_spread: bool = False,
    ) -> PricingResult:
        """Price `bond` against `market_data` (yield curve + credit spread)."""
        settlement = compute_settlement_date(bond, market_data.valuation_date)
        schedule = generate_cash_flow_schedule(bond, reference_rates=market_data.reference_rates)
        accrued, is_ex_div = compute_accrued_interest(bond, schedule, settlement)
        future_flows = _effective_future_flows(bond, schedule, settlement, is_ex_div)

        with high_precision_context():
            dirty = Decimal("0")
            for t_curve, _, amt in future_flows:
                df = market_data.yield_curve.discount_factor(
                    t_curve, spread_bps=market_data.credit_spread_bps
                )
                dirty += amt * df

            clean = dirty - accrued
            comp_freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 2
            ytm = solve_ytm(future_flows, dirty, comp_freq)

            _, dpv, d2pv = pv_from_ytm(future_flows, ytm, comp_freq)
            mod_dur = (-dpv / dirty) if dirty > Decimal("0") else Decimal("0")
            mac_dur = mod_dur * (Decimal("1") + ytm / Decimal(comp_freq))
            convexity = (d2pv / dirty) if dirty > Decimal("0") else Decimal("0")
            dv01 = mod_dur * dirty * Decimal("0.0001")

            z_spread: Optional[Decimal] = None
            if compute_z_spread:
                z_spread = solve_z_spread_bps(future_flows, market_data.yield_curve, dirty)

            ytc: Optional[Decimal] = None
            ytw: Optional[Decimal] = None
            if bond.call_schedule:
                ytcs: List[Decimal] = []
                for call_pt in bond.call_schedule:
                    if call_pt.exercise_date <= settlement:
                        continue
                    call_flows = self._truncate_for_call(
                        bond, schedule, settlement, call_pt.exercise_date, call_pt.price_pct, is_ex_div
                    )
                    if call_flows:
                        ytcs.append(solve_ytm(call_flows, dirty, comp_freq, initial_guess=ytm))
                if ytcs:
                    ytc = ytcs[0]
                    ytw = min([ytm, *ytcs])

            return PricingResult(
                bond_id=bond.bond_id,
                valuation_date=market_data.valuation_date,
                settlement_date=settlement,
                dirty_price=dirty,
                clean_price=clean,
                accrued_interest=accrued,
                ytm=ytm,
                z_spread_bps=z_spread,
                ytc=ytc,
                ytw=ytw,
                macaulay_duration=mac_dur,
                modified_duration=mod_dur,
                convexity=convexity,
                dv01=dv01,
                is_ex_dividend=is_ex_div,
                cash_flows_count=len(future_flows),
            )

    def price_from_ytm(
        self,
        bond: BondTermSheet,
        valuation_date: date,
        ytm: Decimal | float | str,
        reference_rates: Optional[Dict[date, Decimal]] = None,
    ) -> PricingResult:
        """Price `bond` directly from a flat annualized Yield-to-Maturity."""
        y = to_decimal(ytm)
        settlement = compute_settlement_date(bond, valuation_date)
        schedule = generate_cash_flow_schedule(bond, reference_rates=reference_rates)
        accrued, is_ex_div = compute_accrued_interest(bond, schedule, settlement)
        future_flows = _effective_future_flows(bond, schedule, settlement, is_ex_div)
        comp_freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 2

        with high_precision_context():
            dirty, dpv, d2pv = pv_from_ytm(future_flows, y, comp_freq)
            clean = dirty - accrued
            mod_dur = (-dpv / dirty) if dirty > Decimal("0") else Decimal("0")
            mac_dur = mod_dur * (Decimal("1") + y / Decimal(comp_freq))
            convexity = (d2pv / dirty) if dirty > Decimal("0") else Decimal("0")
            dv01 = mod_dur * dirty * Decimal("0.0001")

            return PricingResult(
                bond_id=bond.bond_id,
                valuation_date=valuation_date,
                settlement_date=settlement,
                dirty_price=dirty,
                clean_price=clean,
                accrued_interest=accrued,
                ytm=y,
                macaulay_duration=mac_dur,
                modified_duration=mod_dur,
                convexity=convexity,
                dv01=dv01,
                is_ex_dividend=is_ex_div,
                cash_flows_count=len(future_flows),
            )

    def ytm_from_clean_price(
        self,
        bond: BondTermSheet,
        valuation_date: date,
        clean_price: Decimal | float | str,
        reference_rates: Optional[Dict[date, Decimal]] = None,
    ) -> Decimal:
        """Solve exact YTM given a market clean price."""
        cp = to_decimal(clean_price)
        settlement = compute_settlement_date(bond, valuation_date)
        schedule = generate_cash_flow_schedule(bond, reference_rates=reference_rates)
        accrued, is_ex_div = compute_accrued_interest(bond, schedule, settlement)
        future_flows = _effective_future_flows(bond, schedule, settlement, is_ex_div)
        comp_freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 2
        return solve_ytm(future_flows, cp + accrued, comp_freq)

    @staticmethod
    def _truncate_for_call(
        bond: BondTermSheet,
        schedule: List[CashFlow],
        settlement_date: date,
        call_date: date,
        call_price_pct: Decimal,
        is_ex_div: bool,
    ) -> List[Tuple[Decimal, Decimal, Decimal]]:
        flows: List[Tuple[Decimal, Decimal, Decimal]] = []
        notional_at_call = bond.face_value
        for cf in schedule:
            if cf.payment_date <= settlement_date:
                notional_at_call = cf.remaining_notional
                continue
            if cf.payment_date < call_date:
                amt = cf.principal_amount if (is_ex_div and cf.accrual_start <= settlement_date < cf.accrual_end) else cf.total_amount
                t_c = _cashflow_time_years(settlement_date, cf, bond)
                flows.append((t_c, t_c, amt))
                notional_at_call = cf.remaining_notional
            elif cf.payment_date == call_date:
                amt = (cf.coupon_amount if not (is_ex_div and cf.accrual_start <= settlement_date < cf.accrual_end) else Decimal("0")) + notional_at_call * (call_price_pct / Decimal("100"))
                t_c = _cashflow_time_years(settlement_date, cf, bond)
                flows.append((t_c, t_c, amt))
                break
            else:
                # Call falls between coupon dates: pay call price + accrued to call_date
                t_call = year_fraction(settlement_date, call_date, DayCountConvention.ACT_365F)
                acc_to_call = year_fraction(cf.accrual_start, call_date, bond.day_count) * notional_at_call * cf.coupon_rate
                amt = notional_at_call * (call_price_pct / Decimal("100")) + acc_to_call
                flows.append((t_call, t_call, amt))
                break
        return flows
