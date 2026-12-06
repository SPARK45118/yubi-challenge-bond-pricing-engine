"""Price elasticity of demand models and bond-coupled issuance analytics."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bond_engine.models import BondTermSheet, PricingResult
from bond_engine.precision import decimal_exp, decimal_ln, decimal_pow, high_precision_context, to_decimal
from bond_engine.pricer import BondPricer


@dataclass(frozen=True)
class ElasticityMetrics:
    """Deterministic demand and elasticity metrics at a given bond price/yield."""

    price: Decimal
    ytm: Decimal
    quantity_demanded: Decimal
    dq_dp: Decimal
    dq_dy: Decimal
    price_elasticity: Decimal
    yield_elasticity: Decimal
    total_proceeds: Decimal
    marginal_revenue: Optional[Decimal]
    regime: str  # "ELASTIC" | "UNIT_ELASTIC" | "INELASTIC"


@dataclass(frozen=True)
class ClearingResult:
    """Market-clearing price, yield, and elasticity for a target issuance size."""

    target_quantity: Decimal
    clearing_clean_price: Decimal
    clearing_dirty_price: Decimal
    clearing_ytm: Decimal
    price_elasticity_at_clear: Decimal


class DemandModel(ABC):
    """Abstract base class for deterministic price-demand curves."""

    @abstractmethod
    def quantity(self, price: Decimal) -> Decimal:
        """Quantity demanded Q(P) at price P."""

    @abstractmethod
    def dq_dp(self, price: Decimal) -> Decimal:
        """Derivative dQ/dP at price P."""

    @abstractmethod
    def clearing_price(self, target_quantity: Decimal) -> Decimal:
        """Inverse demand P(Q) for a target quantity."""

    def point_elasticity(self, price: Decimal) -> Decimal:
        """Point price elasticity of demand: (dQ/dP) * (P / Q)."""
        with high_precision_context():
            q = self.quantity(price)
            if q == Decimal("0"):
                return Decimal("0")
            return self.dq_dp(price) * (price / q)

    @staticmethod
    def arc_elasticity(
        p1: Decimal,
        q1: Decimal,
        p2: Decimal,
        q2: Decimal,
    ) -> Decimal:
        """Midpoint (arc) price elasticity between (P1, Q1) and (P2, Q2)."""
        with high_precision_context():
            if p1 == p2 or (q1 + q2) == Decimal("0") or (p1 + p2) == Decimal("0"):
                return Decimal("0")
            pct_q = (q2 - q1) / ((q1 + q2) / Decimal("2"))
            pct_p = (p2 - p1) / ((p1 + p2) / Decimal("2"))
            return pct_q / pct_p


class ConstantElasticityDemand(DemandModel):
    """Isoelastic demand: Q(P) = A * P^(-eta), where eta > 0."""

    def __init__(self, scale_a: Decimal | float | str, elasticity_eta: Decimal | float | str) -> None:
        self.scale_a = to_decimal(scale_a)
        self.eta = to_decimal(elasticity_eta)
        if self.scale_a <= Decimal("0") or self.eta <= Decimal("0"):
            raise ValueError("scale_a and elasticity_eta must be strictly positive")

    def quantity(self, price: Decimal) -> Decimal:
        if price <= Decimal("0"):
            raise ValueError("Price must be strictly positive for isoelastic demand")
        with high_precision_context():
            return self.scale_a * decimal_pow(price, -self.eta)

    def dq_dp(self, price: Decimal) -> Decimal:
        if price <= Decimal("0"):
            raise ValueError("Price must be strictly positive for isoelastic demand")
        with high_precision_context():
            return -self.eta * self.scale_a * decimal_pow(price, -self.eta - Decimal("1"))

    def clearing_price(self, target_quantity: Decimal) -> Decimal:
        if target_quantity <= Decimal("0"):
            raise ValueError("target_quantity must be strictly positive")
        with high_precision_context():
            return decimal_pow(target_quantity / self.scale_a, -Decimal("1") / self.eta)

    def quantity_batch(self, prices: np.ndarray) -> np.ndarray:
        return float(self.scale_a) * np.power(prices, -float(self.eta))

    def elasticity_batch(self, prices: np.ndarray) -> np.ndarray:
        return np.full_like(prices, -float(self.eta), dtype=np.float64)


class LinearDemand(DemandModel):
    """Linear demand: Q(P) = max(0, a - b * P), where b > 0."""

    def __init__(self, intercept_a: Decimal | float | str, slope_b: Decimal | float | str) -> None:
        self.a = to_decimal(intercept_a)
        self.b = to_decimal(slope_b)
        if self.a <= Decimal("0") or self.b <= Decimal("0"):
            raise ValueError("intercept_a and slope_b must be strictly positive")

    def quantity(self, price: Decimal) -> Decimal:
        with high_precision_context():
            q = self.a - self.b * price
            return q if q > Decimal("0") else Decimal("0")

    def dq_dp(self, price: Decimal) -> Decimal:
        if self.quantity(price) <= Decimal("0"):
            return Decimal("0")
        return -self.b

    def clearing_price(self, target_quantity: Decimal) -> Decimal:
        if target_quantity < Decimal("0") or target_quantity > self.a:
            raise ValueError(f"target_quantity must be in [0, {self.a}]")
        with high_precision_context():
            return (self.a - target_quantity) / self.b

    def quantity_batch(self, prices: np.ndarray) -> np.ndarray:
        return np.maximum(0.0, float(self.a) - float(self.b) * prices)

    def elasticity_batch(self, prices: np.ndarray) -> np.ndarray:
        q = self.quantity_batch(prices)
        out = np.zeros_like(prices, dtype=np.float64)
        mask = q > 0.0
        out[mask] = (-float(self.b) * prices[mask]) / q[mask]
        return out


class LogisticDemand(DemandModel):
    """Sigmoidal book-building demand: Q(P) = Q_max / (1 + exp(k * (P - P0)))."""

    def __init__(
        self,
        max_quantity: Decimal | float | str,
        steepness_k: Decimal | float | str,
        midpoint_price: Decimal | float | str,
    ) -> None:
        self.q_max = to_decimal(max_quantity)
        self.k = to_decimal(steepness_k)
        self.p0 = to_decimal(midpoint_price)
        if self.q_max <= Decimal("0") or self.k <= Decimal("0"):
            raise ValueError("max_quantity and steepness_k must be strictly positive")

    def quantity(self, price: Decimal) -> Decimal:
        with high_precision_context():
            exponent = self.k * (price - self.p0)
            if exponent > Decimal("200"):
                return Decimal("0")
            if exponent < Decimal("-200"):
                return self.q_max
            return self.q_max / (Decimal("1") + decimal_exp(exponent))

    def dq_dp(self, price: Decimal) -> Decimal:
        with high_precision_context():
            q = self.quantity(price)
            return -self.k * q * (Decimal("1") - q / self.q_max)

    def clearing_price(self, target_quantity: Decimal) -> Decimal:
        if target_quantity <= Decimal("0") or target_quantity >= self.q_max:
            raise ValueError(f"target_quantity must be in (0, {self.q_max})")
        with high_precision_context():
            ratio = (self.q_max / target_quantity) - Decimal("1")
            return self.p0 + decimal_ln(ratio) / self.k

    def quantity_batch(self, prices: np.ndarray) -> np.ndarray:
        exp_arg = np.clip(float(self.k) * (prices - float(self.p0)), -200.0, 200.0)
        return float(self.q_max) / (1.0 + np.exp(exp_arg))

    def elasticity_batch(self, prices: np.ndarray) -> np.ndarray:
        q = self.quantity_batch(prices)
        return -float(self.k) * prices * (1.0 - q / float(self.q_max))


class OrderBookDemand(DemandModel):
    """Empirical piecewise-linear cumulative demand curve from bid levels (price, qty)."""

    def __init__(self, bids: Sequence[Tuple[Decimal | float | str, Decimal | float | str]]) -> None:
        if not bids:
            raise ValueError("OrderBookDemand requires at least one bid level")
        # Aggregate quantities at identical prices, sort descending by price
        agg: Dict[Decimal, Decimal] = {}
        for p_raw, q_raw in bids:
            p = to_decimal(p_raw)
            q = to_decimal(q_raw)
            if q < Decimal("0"):
                raise ValueError("Bid quantity cannot be negative")
            agg[p] = agg.get(p, Decimal("0")) + q

        sorted_desc = sorted(agg.items(), key=lambda x: x[0], reverse=True)
        # Build cumulative demand sorted ascending by price
        cum_pts: List[Tuple[Decimal, Decimal]] = []
        running = Decimal("0")
        for p, q in sorted_desc:
            running += q
            cum_pts.append((p, running))
        cum_pts.sort(key=lambda x: x[0])
        self.points: Tuple[Tuple[Decimal, Decimal], ...] = tuple(cum_pts)

    def quantity(self, price: Decimal) -> Decimal:
        if price <= self.points[0][0]:
            return self.points[0][1]
        if price > self.points[-1][0]:
            return Decimal("0")
        with high_precision_context():
            for i in range(1, len(self.points)):
                p0, q0 = self.points[i - 1]
                p1, q1 = self.points[i]
                if p0 <= price <= p1:
                    if p1 == p0:
                        return q1
                    w = (price - p0) / (p1 - p0)
                    return q0 + w * (q1 - q0)
        return Decimal("0")

    def dq_dp(self, price: Decimal) -> Decimal:
        if price < self.points[0][0] or price > self.points[-1][0]:
            return Decimal("0")
        with high_precision_context():
            for i in range(1, len(self.points)):
                p0, q0 = self.points[i - 1]
                p1, q1 = self.points[i]
                if p0 <= price <= p1 and p1 != p0:
                    return (q1 - q0) / (p1 - p0)
        return Decimal("0")

    def clearing_price(self, target_quantity: Decimal) -> Decimal:
        max_q = self.points[0][1]
        if target_quantity <= Decimal("0"):
            return self.points[-1][0]
        if target_quantity >= max_q:
            return self.points[0][0]
        with high_precision_context():
            # Cumulative quantity decreases as price increases
            for i in range(1, len(self.points)):
                p0, q0 = self.points[i - 1]
                p1, q1 = self.points[i]
                if q0 >= target_quantity >= q1:
                    if q0 == q1:
                        return p1
                    w = (q0 - target_quantity) / (q0 - q1)
                    return p0 + w * (p1 - p0)
        return self.points[0][0]


class BondElasticityAnalyzer:
    """Couples bond valuation/duration with price elasticity of demand."""

    def __init__(self, pricer: Optional[BondPricer] = None) -> None:
        self.pricer = pricer or BondPricer()

    def analyze(
        self,
        pricing: PricingResult,
        demand: DemandModel,
        use_dirty_price: bool = False,
    ) -> ElasticityMetrics:
        """Compute demand, price elasticity, yield elasticity, and marginal revenue."""
        p = pricing.dirty_price if use_dirty_price else pricing.clean_price
        with high_precision_context():
            q = demand.quantity(p)
            dq_dp_val = demand.dq_dp(p)
            # Chain rule: dQ/dy = (dQ/dP) * (dP/dy) = (dQ/dP) * (-ModDur * DirtyPrice)
            dp_dy = -pricing.modified_duration * pricing.dirty_price
            dq_dy_val = dq_dp_val * dp_dy

            eps_p = (dq_dp_val * (p / q)) if q > Decimal("0") else Decimal("0")
            eps_y = (dq_dy_val * (pricing.ytm / q)) if q > Decimal("0") else Decimal("0")

            proceeds = p * q
            mr: Optional[Decimal] = None
            if eps_p != Decimal("0"):
                mr = p * (Decimal("1") + Decimal("1") / eps_p)

            abs_eps = abs(eps_p)
            if abs_eps > Decimal("1") + Decimal("1e-9"):
                regime = "ELASTIC"
            elif abs_eps < Decimal("1") - Decimal("1e-9"):
                regime = "INELASTIC"
            else:
                regime = "UNIT_ELASTIC"

            return ElasticityMetrics(
                price=p,
                ytm=pricing.ytm,
                quantity_demanded=q,
                dq_dp=dq_dp_val,
                dq_dy=dq_dy_val,
                price_elasticity=eps_p,
                yield_elasticity=eps_y,
                total_proceeds=proceeds,
                marginal_revenue=mr,
                regime=regime,
            )

    def solve_clearing_price_and_ytm(
        self,
        bond: BondTermSheet,
        valuation_date: date,
        demand: DemandModel,
        target_quantity: Decimal | float | str,
        reference_rates: Optional[Dict[date, Decimal]] = None,
    ) -> ClearingResult:
        """Solve market-clearing clean price and YTM for `target_quantity`."""
        q_target = to_decimal(target_quantity)
        clear_clean = demand.clearing_price(q_target)
        clear_ytm = self.pricer.ytm_from_clean_price(
            bond, valuation_date, clear_clean, reference_rates=reference_rates
        )
        priced = self.pricer.price_from_ytm(
            bond, valuation_date, clear_ytm, reference_rates=reference_rates
        )
        eps = demand.point_elasticity(clear_clean)
        return ClearingResult(
            target_quantity=q_target,
            clearing_clean_price=clear_clean,
            clearing_dirty_price=priced.dirty_price,
            clearing_ytm=clear_ytm,
            price_elasticity_at_clear=eps,
        )
