"""Market data representation, yield curves, and deterministic interpolation."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from bond_engine.models import InterpolationMethod
from bond_engine.precision import decimal_exp, decimal_ln, high_precision_context, to_decimal


@dataclass(frozen=True)
class YieldCurve:
    """Deterministic zero-rate / discount-factor term structure."""

    tenors: Tuple[Decimal, ...]
    zero_rates: Tuple[Decimal, ...]
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO
    compounding_continuous: bool = True

    def __post_init__(self) -> None:
        if len(self.tenors) == 0 or len(self.tenors) != len(self.zero_rates):
            raise ValueError("tenors and zero_rates must be non-empty and equal length")
        for i in range(1, len(self.tenors)):
            if self.tenors[i] <= self.tenors[i - 1]:
                raise ValueError("tenors must be strictly increasing")
        if self.tenors[0] < Decimal("0"):
            raise ValueError("tenors must be non-negative")

    @classmethod
    def flat(
        cls,
        rate: Decimal | float | str,
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
        compounding_continuous: bool = True,
    ) -> "YieldCurve":
        r = to_decimal(rate)
        return cls(
            tenors=(Decimal("0.25"), Decimal("1"), Decimal("5"), Decimal("10"), Decimal("30")),
            zero_rates=(r, r, r, r, r),
            interpolation=interpolation,
            compounding_continuous=compounding_continuous,
        )

    @classmethod
    def from_points(
        cls,
        points: Iterable[Tuple[Decimal | float | str, Decimal | float | str]],
        interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO,
        compounding_continuous: bool = True,
    ) -> "YieldCurve":
        sorted_pts = sorted(((to_decimal(t), to_decimal(r)) for t, r in points), key=lambda x: x[0])
        return cls(
            tenors=tuple(t for t, _ in sorted_pts),
            zero_rates=tuple(r for _, r in sorted_pts),
            interpolation=interpolation,
            compounding_continuous=compounding_continuous,
        )

    @classmethod
    def from_discount_factors(
        cls,
        points: Iterable[Tuple[Decimal | float | str, Decimal | float | str]],
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    ) -> "YieldCurve":
        with high_precision_context():
            zero_pts: List[Tuple[Decimal, Decimal]] = []
            for t_raw, df_raw in points:
                t = to_decimal(t_raw)
                df = to_decimal(df_raw)
                if t <= Decimal("0") or df <= Decimal("0"):
                    raise ValueError("Tenor and discount factor must be strictly positive")
                r = -decimal_ln(df) / t
                zero_pts.append((t, r))
            zero_pts.sort(key=lambda x: x[0])
            return cls(
                tenors=tuple(t for t, _ in zero_pts),
                zero_rates=tuple(r for _, r in zero_pts),
                interpolation=interpolation,
                compounding_continuous=True,
            )

    def zero_rate(self, t: Decimal) -> Decimal:
        """Interpolate continuous (or annual) zero rate at time `t` in years."""
        if t <= self.tenors[0]:
            return self.zero_rates[0]
        if t >= self.tenors[-1]:
            return self.zero_rates[-1]

        with high_precision_context():
            # Binary search bracket
            lo, hi = 0, len(self.tenors) - 1
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if self.tenors[mid] <= t:
                    lo = mid
                else:
                    hi = mid

            t0, t1 = self.tenors[lo], self.tenors[hi]
            r0, r1 = self.zero_rates[lo], self.zero_rates[hi]
            w = (t - t0) / (t1 - t0)

            if self.interpolation == InterpolationMethod.LINEAR_ZERO:
                return r0 + w * (r1 - r0)

            if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
                # ln(DF(t)) = -r(t)*t is linear in t -> r(t)*t is linear in t
                rt = (r0 * t0) + w * ((r1 * t1) - (r0 * t0))
                return rt / t

            if self.interpolation == InterpolationMethod.FLAT_FORWARD:
                # Piecewise constant forward rate f on (t0, t1]:
                # r(t)*t = r0*t0 + f*(t - t0), where f = (r1*t1 - r0*t0)/(t1 - t0)
                f = (r1 * t1 - r0 * t0) / (t1 - t0)
                rt = r0 * t0 + f * (t - t0)
                return rt / t

        raise ValueError(f"Unsupported interpolation method: {self.interpolation}")

    def discount_factor(self, t: Decimal, spread_bps: Decimal = Decimal("0")) -> Decimal:
        """Compute discount factor exp(-(r(t) + s) * t) or (1 + r + s)^(-t)."""
        if t <= Decimal("0"):
            return Decimal("1")
        with high_precision_context():
            r = self.zero_rate(t) + (spread_bps / Decimal("10000"))
            if self.compounding_continuous:
                return decimal_exp(-r * t)
            return decimal_exp(-t * decimal_ln(Decimal("1") + r))

    def shifted(self, parallel_bps: Decimal | float | str) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by `parallel_bps`."""
        shift = to_decimal(parallel_bps) / Decimal("10000")
        return YieldCurve(
            tenors=self.tenors,
            zero_rates=tuple(r + shift for r in self.zero_rates),
            interpolation=self.interpolation,
            compounding_continuous=self.compounding_continuous,
        )

    def to_numpy(self) -> Tuple[np.ndarray, np.ndarray]:
        """Export tenors and zero rates as float64 NumPy arrays for batch pricing."""
        return (
            np.array([float(t) for t in self.tenors], dtype=np.float64),
            np.array([float(r) for r in self.zero_rates], dtype=np.float64),
        )


@dataclass(frozen=True)
class MarketDataSnapshot:
    """Deterministic point-in-time market data snapshot."""

    valuation_date: date
    yield_curve: YieldCurve
    credit_spread_bps: Decimal = Decimal("0")
    reference_rates: Dict[date, Decimal] = field(default_factory=dict)
