"""Deterministic cash-flow schedule generation and accrued interest calculation."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from bond_engine.calendars import add_months, get_calendar
from bond_engine.day_count import year_fraction
from bond_engine.models import (
    BondTermSheet,
    CashFlow,
    CouponType,
    DayCountConvention,
    Frequency,
)
from bond_engine.precision import high_precision_context, quantize_money


def compute_settlement_date(bond: BondTermSheet, valuation_date: date) -> date:
    """Compute settlement date by advancing `settlement_days` business days."""
    cal = get_calendar(bond.calendar_name)
    return cal.advance_business_days(valuation_date, bond.settlement_days)


def _generate_unadjusted_dates(bond: BondTermSheet) -> List[Tuple[date, bool]]:
    """Generate (unadjusted_date, is_stub) pairs from dated_date to maturity_date."""
    if bond.coupon_type == CouponType.ZERO_COUPON or bond.frequency == Frequency.ZERO:
        return [(bond.dated_date, False), (bond.maturity_date, False)]

    months_step = 12 // bond.frequency.value
    anchor_end = bond.penultimate_coupon_date or bond.maturity_date
    anchor_start = bond.first_coupon_date or bond.dated_date

    # Step backwards from anchor_end to anchor_start
    dates: List[date] = []
    if bond.penultimate_coupon_date is not None:
        dates.append(bond.maturity_date)

    cur = anchor_end
    k = 0
    while cur > anchor_start:
        dates.append(cur)
        k += 1
        cur = add_months(anchor_end, -k * months_step, preserve_eom=bond.end_of_month)

    dates.reverse()

    # Prepend dated_date (and first_coupon_date if distinct)
    full_dates: List[date] = [bond.dated_date]
    if bond.first_coupon_date is not None and bond.first_coupon_date not in dates:
        full_dates.append(bond.first_coupon_date)
    for d in dates:
        if d > full_dates[-1]:
            full_dates.append(d)

    if full_dates[-1] < bond.maturity_date:
        full_dates.append(bond.maturity_date)

    # Identify stub periods (length != regular months_step)
    result: List[Tuple[date, bool]] = [(full_dates[0], False)]
    for i in range(1, len(full_dates)):
        prev_d = full_dates[i - 1]
        cur_d = full_dates[i]
        expected_next = add_months(prev_d, months_step, preserve_eom=bond.end_of_month)
        is_stub = cur_d != expected_next
        result.append((cur_d, is_stub))
    return result


def _resolve_coupon_rate(
    bond: BondTermSheet,
    accrual_start: date,
    reference_rates: Optional[Dict[date, Decimal]] = None,
) -> Decimal:
    """Resolve annualized coupon rate for a given accrual period."""
    if bond.coupon_type == CouponType.ZERO_COUPON:
        return Decimal("0")

    if bond.coupon_type == CouponType.FIXED:
        return bond.coupon_rate

    if bond.coupon_type == CouponType.STEP_UP:
        sorted_steps = sorted(bond.step_schedule, key=lambda s: s.effective_date)
        rate = bond.coupon_rate
        for step in sorted_steps:
            if step.effective_date <= accrual_start:
                rate = step.rate
            else:
                break
        return rate

    if bond.coupon_type == CouponType.FLOATING:
        ref_rate = Decimal("0")
        if reference_rates:
            # Exact fixing date or most recent prior fixing
            eligible = [d for d in reference_rates if d <= accrual_start]
            if eligible:
                ref_rate = reference_rates[max(eligible)]
            else:
                ref_rate = next(iter(reference_rates.values()))
        rate = ref_rate + (bond.spread_bps / Decimal("10000"))
        if bond.floor_rate is not None and rate < bond.floor_rate:
            rate = bond.floor_rate
        if bond.cap_rate is not None and rate > bond.cap_rate:
            rate = bond.cap_rate
        return rate

    raise ValueError(f"Unsupported coupon type: {bond.coupon_type}")


def generate_cash_flow_schedule(
    bond: BondTermSheet,
    reference_rates: Optional[Dict[date, Decimal]] = None,
) -> List[CashFlow]:
    """Generate the complete deterministic cash-flow schedule for `bond`."""
    cal = get_calendar(bond.calendar_name)
    unadj = _generate_unadjusted_dates(bond)

    # Map amortization redemptions by date
    amort_map: Dict[date, Decimal] = {}
    for pt in bond.amortization_schedule:
        amort_map[pt.payment_date] = amort_map.get(pt.payment_date, Decimal("0")) + pt.redemption_fraction

    with high_precision_context():
        remaining_notional = bond.face_value
        flows: List[CashFlow] = []
        freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 1

        if bond.coupon_type == CouponType.ZERO_COUPON:
            pay_date = cal.adjust(bond.maturity_date, bond.business_day_convention)
            yf = year_fraction(
                bond.dated_date,
                bond.maturity_date,
                bond.day_count,
                frequency=1,
                is_termination=True,
            )
            principal = bond.face_value * (bond.redemption_price_pct / Decimal("100"))
            flows.append(
                CashFlow(
                    period_index=1,
                    accrual_start=bond.dated_date,
                    accrual_end=bond.maturity_date,
                    payment_date=pay_date,
                    year_fraction=yf,
                    coupon_rate=Decimal("0"),
                    coupon_amount=Decimal("0"),
                    principal_amount=principal,
                    total_amount=principal,
                    remaining_notional=Decimal("0"),
                    is_stub=False,
                )
            )
            return flows

        months_step = 12 // freq
        num_periods = len(unadj) - 1

        for idx in range(1, len(unadj)):
            acc_start = unadj[idx - 1][0]
            acc_end, is_stub = unadj[idx]
            pay_date = cal.adjust(acc_end, bond.business_day_convention)
            is_final = idx == num_periods

            # Reference period for ACT/ACT_ICMA
            ref_start = acc_start
            ref_end = acc_end
            if bond.day_count == DayCountConvention.ACT_ACT_ICMA and is_stub:
                if idx == 1:
                    ref_start = add_months(acc_end, -months_step, preserve_eom=bond.end_of_month)
                    ref_end = acc_end
                else:
                    ref_start = acc_start
                    ref_end = add_months(acc_start, months_step, preserve_eom=bond.end_of_month)

            yf = year_fraction(
                acc_start,
                acc_end,
                bond.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=freq,
                is_termination=is_final,
            )

            c_rate = _resolve_coupon_rate(bond, acc_start, reference_rates=reference_rates)
            coupon_amt = remaining_notional * c_rate * yf

            # Principal redemption
            principal_amt = Decimal("0")
            if acc_end in amort_map and not is_final:
                redemption = bond.face_value * amort_map[acc_end]
                principal_amt = min(redemption, remaining_notional)
                remaining_notional -= principal_amt
            elif pay_date in amort_map and not is_final:
                redemption = bond.face_value * amort_map[pay_date]
                principal_amt = min(redemption, remaining_notional)
                remaining_notional -= principal_amt

            if is_final:
                principal_amt = remaining_notional * (bond.redemption_price_pct / Decimal("100"))
                remaining_notional = Decimal("0")

            total_amt = coupon_amt + principal_amt
            flows.append(
                CashFlow(
                    period_index=idx,
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay_date,
                    year_fraction=yf,
                    coupon_rate=c_rate,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_amount=total_amt,
                    remaining_notional=remaining_notional,
                    is_stub=is_stub,
                )
            )

        return flows


def compute_accrued_interest(
    bond: BondTermSheet,
    schedule: List[CashFlow],
    settlement_date: date,
) -> Tuple[Decimal, bool]:
    """Compute exact accrued interest and ex-dividend flag at `settlement_date`.

    If `settlement_date` falls within `ex_dividend_days` prior to the next coupon's
    payment date, the bond trades ex-dividend and accrued interest is negative
    (representing the rebate of the upcoming coupon).
    """
    if bond.coupon_type == CouponType.ZERO_COUPON or not schedule:
        return Decimal("0"), False

    if settlement_date <= bond.dated_date or settlement_date >= bond.maturity_date:
        return Decimal("0"), False

    # Find the current accrual period containing settlement_date
    current_cf: Optional[CashFlow] = None
    prev_remaining_notional = bond.face_value
    for cf in schedule:
        if cf.accrual_start <= settlement_date < cf.accrual_end:
            current_cf = cf
            break
        prev_remaining_notional = cf.remaining_notional

    if current_cf is None:
        return Decimal("0"), False

    freq = bond.frequency.value if bond.frequency != Frequency.ZERO else 1
    with high_precision_context():
        # Check ex-dividend window
        is_ex_div = False
        if bond.ex_dividend_days > 0:
            ex_div_cutoff = current_cf.payment_date - timedelta(days=bond.ex_dividend_days)
            if settlement_date >= ex_div_cutoff:
                is_ex_div = True

        if is_ex_div:
            yf_rem = year_fraction(
                settlement_date,
                current_cf.accrual_end,
                bond.day_count,
                ref_start=current_cf.accrual_start,
                ref_end=current_cf.accrual_end,
                frequency=freq,
            )
            accrued = -(prev_remaining_notional * current_cf.coupon_rate * yf_rem)
            return accrued, True

        yf_acc = year_fraction(
            current_cf.accrual_start,
            settlement_date,
            bond.day_count,
            ref_start=current_cf.accrual_start,
            ref_end=current_cf.accrual_end,
            frequency=freq,
        )
        accrued = prev_remaining_notional * current_cf.coupon_rate * yf_acc
        return accrued, False
