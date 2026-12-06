"""High-throughput deterministic vectorized batch bond pricing engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from bond_engine.market_data import MarketDataSnapshot, YieldCurve
from bond_engine.models import BondTermSheet, Frequency, InterpolationMethod
from bond_engine.pricer import _effective_future_flows
from bond_engine.schedule import (
    compute_accrued_interest,
    compute_settlement_date,
    generate_cash_flow_schedule,
)


@dataclass(frozen=True)
class CompiledBondPortfolio:
    """Contiguous NumPy representation of a bond portfolio for vectorized pricing."""

    bond_ids: Tuple[str, ...]
    times: np.ndarray       # shape (N, M), float64 (curve times in years)
    ytm_times: np.ndarray   # shape (N, M), float64 (YTM period times in years)
    amounts: np.ndarray     # shape (N, M), float64
    active_mask: np.ndarray # shape (N, M), bool
    accrued: np.ndarray     # shape (N,), float64
    comp_freq: np.ndarray   # shape (N,), float64
    valuation_date: date


@dataclass(frozen=True)
class BatchPricingResult:
    """Vectorized valuation and risk output for N bonds."""

    bond_ids: Tuple[str, ...]
    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interest: np.ndarray
    ytms: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    convexities: np.ndarray
    dv01s: np.ndarray


def _interpolate_zero_rates_vec(
    times: np.ndarray,
    curve_tenors: np.ndarray,
    curve_zeros: np.ndarray,
    method: InterpolationMethod,
) -> np.ndarray:
    """Vectorized deterministic yield-curve interpolation over arbitrary shape `times`."""
    flat_t = times.ravel()
    k = len(curve_tenors)
    idx = np.searchsorted(curve_tenors, flat_t, side="right") - 1
    idx_lo = np.clip(idx, 0, max(0, k - 2))
    idx_hi = np.clip(idx_lo + 1, 0, k - 1)

    t0 = curve_tenors[idx_lo]
    t1 = curve_tenors[idx_hi]
    r0 = curve_zeros[idx_lo]
    r1 = curve_zeros[idx_hi]

    denom = np.where(t1 > t0, t1 - t0, 1.0)
    w = np.clip((flat_t - t0) / denom, 0.0, 1.0)

    if method == InterpolationMethod.LINEAR_ZERO:
        r = r0 + w * (r1 - r0)
    elif method == InterpolationMethod.LOG_LINEAR_DF:
        rt = (r0 * t0) + w * ((r1 * t1) - (r0 * t0))
        safe_t = np.where(flat_t > 0.0, flat_t, 1.0)
        r = np.where(flat_t > 0.0, rt / safe_t, curve_zeros[0])
    elif method == InterpolationMethod.FLAT_FORWARD:
        f = np.where(t1 > t0, (r1 * t1 - r0 * t0) / denom, r0)
        rt = (r0 * t0) + f * np.maximum(flat_t - t0, 0.0)
        safe_t = np.where(flat_t > 0.0, flat_t, 1.0)
        r = np.where(flat_t > 0.0, rt / safe_t, curve_zeros[0])
    else:
        raise ValueError(f"Unsupported interpolation method: {method}")

    # Clamp ends
    r = np.where(flat_t <= curve_tenors[0], curve_zeros[0], r)
    r = np.where(flat_t >= curve_tenors[-1], curve_zeros[-1], r)
    return r.reshape(times.shape)


class BatchBondPricer:
    """High-throughput vectorized bond pricing and risk engine."""

    @staticmethod
    def compile_portfolio(
        bonds: Sequence[BondTermSheet],
        valuation_date: date,
        reference_rates: Optional[Dict[date, Decimal]] = None,
    ) -> CompiledBondPortfolio:
        """Compile bond term sheets into contiguous cash-flow matrices."""
        n = len(bonds)
        if n == 0:
            raise ValueError("Portfolio must contain at least one bond")

        per_bond_flows = []
        accrued_arr = np.zeros(n, dtype=np.float64)
        freq_arr = np.zeros(n, dtype=np.float64)
        bond_ids = []
        max_m = 1

        for i, bond in enumerate(bonds):
            bond_ids.append(bond.bond_id)
            settlement = compute_settlement_date(bond, valuation_date)
            schedule = generate_cash_flow_schedule(bond, reference_rates=reference_rates)
            acc, is_ex = compute_accrued_interest(bond, schedule, settlement)
            flows = _effective_future_flows(bond, schedule, settlement, is_ex)
            accrued_arr[i] = float(acc)
            freq_arr[i] = float(bond.frequency.value if bond.frequency != Frequency.ZERO else 2)
            per_bond_flows.append(flows)
            if len(flows) > max_m:
                max_m = len(flows)

        times = np.zeros((n, max_m), dtype=np.float64)
        ytm_times = np.zeros((n, max_m), dtype=np.float64)
        amounts = np.zeros((n, max_m), dtype=np.float64)
        mask = np.zeros((n, max_m), dtype=bool)

        for i, flows in enumerate(per_bond_flows):
            m = len(flows)
            if m > 0:
                times[i, :m] = [float(tc) for tc, _, _ in flows]
                ytm_times[i, :m] = [float(ty) for _, ty, _ in flows]
                amounts[i, :m] = [float(a) for _, _, a in flows]
                mask[i, :m] = True

        return CompiledBondPortfolio(
            bond_ids=tuple(bond_ids),
            times=times,
            ytm_times=ytm_times,
            amounts=amounts,
            active_mask=mask,
            accrued=accrued_arr,
            comp_freq=freq_arr,
            valuation_date=valuation_date,
        )

    @staticmethod
    def price_compiled(
        portfolio: CompiledBondPortfolio,
        market_data: MarketDataSnapshot,
        spreads_bps: Optional[np.ndarray] = None,
        ytm_tol: float = 1e-12,
        max_iter: int = 40,
    ) -> BatchPricingResult:
        """Price a compiled portfolio against `market_data` in vectorized NumPy."""
        curve_t, curve_r = market_data.yield_curve.to_numpy()
        zero_rates = _interpolate_zero_rates_vec(
            portfolio.times, curve_t, curve_r, market_data.yield_curve.interpolation
        )

        if spreads_bps is None:
            spread = float(market_data.credit_spread_bps) / 10000.0
            total_r = zero_rates + spread
        else:
            total_r = zero_rates + (spreads_bps[:, None] / 10000.0)

        if market_data.yield_curve.compounding_continuous:
            dfs = np.exp(-total_r * portfolio.times)
        else:
            dfs = np.power(1.0 + total_r, -portfolio.times)

        dfs = np.where(portfolio.active_mask, dfs, 0.0)
        dirty = np.sum(portfolio.amounts * dfs, axis=1)
        clean = dirty - portfolio.accrued

        ytms, mac_dur, mod_dur, conv = BatchBondPricer._solve_ytm_and_risk_vec(
            portfolio.ytm_times,
            portfolio.amounts,
            portfolio.active_mask,
            portfolio.comp_freq,
            dirty,
            tol=ytm_tol,
            max_iter=max_iter,
        )
        dv01 = mod_dur * dirty * 0.0001

        return BatchPricingResult(
            bond_ids=portfolio.bond_ids,
            dirty_prices=dirty,
            clean_prices=clean,
            accrued_interest=portfolio.accrued.copy(),
            ytms=ytms,
            macaulay_durations=mac_dur,
            modified_durations=mod_dur,
            convexities=conv,
            dv01s=dv01,
        )

    @staticmethod
    def price_from_ytms_vec(
        portfolio: CompiledBondPortfolio,
        ytms: np.ndarray,
    ) -> BatchPricingResult:
        """Vectorized pricing directly from a vector of annualized YTMs."""
        m = portfolio.comp_freq[:, None]
        base = 1.0 + ytms[:, None] / m
        n_exp = m * portfolio.ytm_times
        dfs = np.where(portfolio.active_mask, np.power(base, -n_exp), 0.0)
        pv_i = portfolio.amounts * dfs
        dirty = np.sum(pv_i, axis=1)
        clean = dirty - portfolio.accrued

        dpv = -np.sum((portfolio.ytm_times / base) * pv_i, axis=1)
        d2pv = np.sum((portfolio.ytm_times * (portfolio.ytm_times + 1.0 / m) / (base * base)) * pv_i, axis=1)

        safe_dirty = np.where(dirty > 0.0, dirty, 1.0)
        mod_dur = np.where(dirty > 0.0, -dpv / safe_dirty, 0.0)
        mac_dur = mod_dur * (1.0 + ytms / portfolio.comp_freq)
        conv = np.where(dirty > 0.0, d2pv / safe_dirty, 0.0)
        dv01 = mod_dur * dirty * 0.0001

        return BatchPricingResult(
            bond_ids=portfolio.bond_ids,
            dirty_prices=dirty,
            clean_prices=clean,
            accrued_interest=portfolio.accrued.copy(),
            ytms=ytms.copy(),
            macaulay_durations=mac_dur,
            modified_durations=mod_dur,
            convexities=conv,
            dv01s=dv01,
        )

    @staticmethod
    def _solve_ytm_and_risk_vec(
        times: np.ndarray,
        amounts: np.ndarray,
        mask: np.ndarray,
        comp_freq: np.ndarray,
        target_dirty: np.ndarray,
        tol: float = 1e-12,
        max_iter: int = 40,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(target_dirty)
        m = comp_freq[:, None]
        lo = -comp_freq + 1e-4
        hi = np.full(n, 5.0, dtype=np.float64)
        y = np.full(n, 0.05, dtype=np.float64)

        for _ in range(max_iter):
            base = 1.0 + y[:, None] / m
            dfs = np.where(mask, np.power(base, -m * times), 0.0)
            pv_i = amounts * dfs
            pv = np.sum(pv_i, axis=1)
            diff = pv - target_dirty

            if np.max(np.abs(diff)) <= tol:
                break

            lo = np.where(diff > 0.0, y, lo)
            hi = np.where(diff < 0.0, y, hi)

            dpv = -np.sum((times / base) * pv_i, axis=1)
            y_new = np.where(np.abs(dpv) > 1e-18, y - diff / dpv, 0.5 * (lo + hi))
            out_of_bounds = (y_new <= lo) | (y_new >= hi)
            y = np.where(out_of_bounds, 0.5 * (lo + hi), y_new)

        base = 1.0 + y[:, None] / m
        dfs = np.where(mask, np.power(base, -m * times), 0.0)
        pv_i = amounts * dfs
        dpv = -np.sum((times / base) * pv_i, axis=1)
        d2pv = np.sum((times * (times + 1.0 / m) / (base * base)) * pv_i, axis=1)

        safe_dirty = np.where(target_dirty > 0.0, target_dirty, 1.0)
        mod_dur = np.where(target_dirty > 0.0, -dpv / safe_dirty, 0.0)
        mac_dur = mod_dur * (1.0 + y / comp_freq)
        conv = np.where(target_dirty > 0.0, d2pv / safe_dirty, 0.0)
        return y, mac_dur, mod_dur, conv
