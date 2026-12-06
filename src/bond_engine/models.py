"""Core domain models, enums, and term-sheet conventions."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from enum import Enum
from typing import Dict, List, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DayCountConvention(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360_ISDA"


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class Frequency(int, Enum):
    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12


class CouponType(str, Enum):
    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    FLOATING = "FLOATING"


class InterpolationMethod(str, Enum):
    LINEAR_ZERO = "LINEAR_ZERO"
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    FLAT_FORWARD = "FLAT_FORWARD"


class StepCoupon(BaseModel):
    """Defines a coupon rate effective from a given date."""

    model_config = ConfigDict(frozen=True)

    effective_date: date
    rate: Decimal


class AmortizationPoint(BaseModel):
    """Defines a principal redemption on a given date as fraction of original face."""

    model_config = ConfigDict(frozen=True)

    payment_date: date
    redemption_fraction: Decimal = Field(gt=Decimal(0), le=Decimal(1))


class EmbeddedOptionPoint(BaseModel):
    """Call or put option exercise date and price (% of remaining notional, e.g. 100)."""

    model_config = ConfigDict(frozen=True)

    exercise_date: date
    price_pct: Decimal = Field(gt=Decimal(0))


class BondTermSheet(BaseModel):
    """Complete deterministic specification of a fixed-income bond term sheet."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    issue_date: date
    dated_date: date
    maturity_date: date
    face_value: Decimal = Field(default=Decimal("100"), gt=Decimal(0))
    coupon_rate: Decimal = Field(default=Decimal("0"), ge=Decimal(0))
    coupon_type: CouponType = CouponType.FIXED
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    calendar_name: str = "TARGET"
    end_of_month: bool = False
    settlement_days: int = Field(default=2, ge=0)
    ex_dividend_days: int = Field(default=0, ge=0)

    # Stub & irregular schedule controls
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None

    # Floating rate fields
    spread_bps: Decimal = Decimal("0")
    floating_index: Optional[str] = None
    floor_rate: Optional[Decimal] = None
    cap_rate: Optional[Decimal] = None

    # Step-up / amortization / embedded options
    step_schedule: Tuple[StepCoupon, ...] = ()
    amortization_schedule: Tuple[AmortizationPoint, ...] = ()
    call_schedule: Tuple[EmbeddedOptionPoint, ...] = ()
    put_schedule: Tuple[EmbeddedOptionPoint, ...] = ()
    redemption_price_pct: Decimal = Field(default=Decimal("100"), gt=Decimal(0))

    @model_validator(mode="after")
    def _validate_dates_and_conventions(self) -> "BondTermSheet":
        if self.dated_date < self.issue_date:
            raise ValueError("dated_date cannot be earlier than issue_date")
        if self.maturity_date <= self.dated_date:
            raise ValueError("maturity_date must be strictly after dated_date")
        if self.first_coupon_date is not None:
            if not (self.dated_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must be in (dated_date, maturity_date]")
        if self.penultimate_coupon_date is not None:
            if not (self.dated_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must be in [dated_date, maturity_date)")
        if self.coupon_type == CouponType.ZERO_COUPON and self.frequency != Frequency.ZERO:
            raise ValueError("ZERO_COUPON bond must have Frequency.ZERO")
        if self.coupon_type == CouponType.STEP_UP and not self.step_schedule:
            raise ValueError("STEP_UP bond requires a non-empty step_schedule")
        return self


class CashFlow(BaseModel):
    """Single deterministic cash-flow event."""

    model_config = ConfigDict(frozen=True)

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    year_fraction: Decimal
    coupon_rate: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_amount: Decimal
    remaining_notional: Decimal
    is_stub: bool = False


class PricingResult(BaseModel):
    """Complete deterministic valuation & risk output for a single bond."""

    model_config = ConfigDict(frozen=True)

    bond_id: str
    valuation_date: date
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal
    ytm: Decimal
    z_spread_bps: Optional[Decimal] = None
    ytc: Optional[Decimal] = None
    ytw: Optional[Decimal] = None
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    is_ex_dividend: bool = False
    cash_flows_count: int = 0
