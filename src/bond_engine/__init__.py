"""High-precision, deterministic, high-throughput bond pricing & demand elasticity engine."""

from bond_engine.batch_pricer import BatchBondPricer, BatchPricingResult, CompiledBondPortfolio
from bond_engine.calendars import HolidayCalendar, get_calendar, register_calendar
from bond_engine.day_count import year_fraction
from bond_engine.elasticity import (
    BondElasticityAnalyzer,
    ClearingResult,
    ConstantElasticityDemand,
    DemandModel,
    ElasticityMetrics,
    LinearDemand,
    LogisticDemand,
    OrderBookDemand,
)
from bond_engine.market_data import MarketDataSnapshot, YieldCurve
from bond_engine.models import (
    AmortizationPoint,
    BondTermSheet,
    BusinessDayConvention,
    CashFlow,
    CouponType,
    DayCountConvention,
    EmbeddedOptionPoint,
    Frequency,
    InterpolationMethod,
    PricingResult,
    StepCoupon,
)
from bond_engine.pricer import BondPricer, solve_ytm, solve_z_spread_bps
from bond_engine.schedule import (
    compute_accrued_interest,
    compute_settlement_date,
    generate_cash_flow_schedule,
)

__all__ = [
    "AmortizationPoint",
    "BatchBondPricer",
    "BatchPricingResult",
    "BondElasticityAnalyzer",
    "BondPricer",
    "BondTermSheet",
    "BusinessDayConvention",
    "CashFlow",
    "ClearingResult",
    "CompiledBondPortfolio",
    "ConstantElasticityDemand",
    "CouponType",
    "DayCountConvention",
    "DemandModel",
    "ElasticityMetrics",
    "EmbeddedOptionPoint",
    "Frequency",
    "HolidayCalendar",
    "InterpolationMethod",
    "LinearDemand",
    "LogisticDemand",
    "MarketDataSnapshot",
    "OrderBookDemand",
    "PricingResult",
    "StepCoupon",
    "YieldCurve",
    "compute_accrued_interest",
    "compute_settlement_date",
    "generate_cash_flow_schedule",
    "get_calendar",
    "register_calendar",
    "solve_ytm",
    "solve_z_spread_bps",
    "year_fraction",
]
