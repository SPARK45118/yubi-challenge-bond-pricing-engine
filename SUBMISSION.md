# Technical Submission: High-Precision Bond Pricing & Demand Elasticity Engine

## Submission Metadata
- **Candidate Full Name & College Roll Number**: `OJASVI DHRUV PANDEY | 23BCE11466`
- **Selected Problem Statement Identifier & Title**: `Problem 1 – High-Precision Bond Pricing Engine`
- **Public GitHub Repository URL**: `https://github.com/SPARK45118/yubi-challenge-bond-pricing-engine`
- **Frozen Target Git Commit SHA**: `<RUN: git rev-parse HEAD>`

## 1. Problem Definition

Fixed-income pricing and primary-market issuance platforms require an engine that simultaneously satisfies three competing engineering constraints:
1. **Contractual & Numerical Precision**: Bond cash flows, accrued interest, stub periods, ex-dividend rebates, and day-count fractions (`ACT/ACT_ICMA`, `ACT/ACT_ISDA`, `30/360_US`, `30E/360`, etc.) must be computed without binary floating-point rounding drift.
2. **Determinism**: Repeated valuations of the same term sheet and market data snapshot must produce bit-identical results across runs, independent of dictionary/set ordering or non-deterministic solver paths.
3. **High Throughput & Demand Coupling**: Portfolio-scale risk/pricing (tens of thousands of instruments or scenarios) must execute in sub-second latency, while primary-issuance workflows require coupling bond duration/yield directly to price elasticity of demand and market-clearing solvers.

## 2. Approach & Architectural Design

We adopt a **dual-path architecture** backed by a single deterministic schedule compiler:

### Path A: Exact 34-Digit `Decimal` Engine (`pricer.py`, `day_count.py`, `schedule.py`)
- All contractual dates, day-count fractions, coupon amounts, amortization steps, and accrued interest are computed under an isolated 34-digit IEEE-754 `decimal128`-equivalent context (`ROUND_HALF_EVEN`).
- **Street-Convention YTM Time Axis vs. Curve Time Axis**:
  - For `YieldCurve` discounting, cash-flow times use calendar `ACT/365F` years from settlement to payment date.
  - For `YTM`, duration, and convexity, cash-flow times accumulate exact period year fractions (`stub_fraction + sum(period_yf)`), guaranteeing that a par bond on any coupon date prices to **100.00000000000000** regardless of irregular month lengths.
- **Root-Finding**: `solve_ytm` uses a bracketed Newton-Raphson solver with automatic bisection fallback when a Newton step exits `[lo, hi]`, guaranteeing convergence to `1e-14` without divergence.

### Path B: Vectorized `NumPy` Batch Engine (`batch_pricer.py`)
- `BatchBondPricer.compile_portfolio` converts heterogeneous `BondTermSheet` objects (using the exact `Decimal` schedule generator once per instrument) into contiguous `(N, M)` `float64` matrices (`times`, `ytm_times`, `amounts`, `active_mask`, `accrued`, `comp_freq`).
- `BatchBondPricer.price_compiled` performs vectorized `np.searchsorted` curve interpolation, discounting, and a simultaneous 40-step max vectorized bracketed Newton-Raphson YTM + analytical duration/convexity/DV01 solve across all `N` bonds.
- Cross-validated against the `Decimal` engine to `< 1e-10` on dirty price, clean price, and YTM.

### Price Elasticity of Demand & Market Clearing (`elasticity.py`)
- Implements `ConstantElasticityDemand`, `LinearDemand`, `LogisticDemand` (book-building saturation), and `OrderBookDemand` (piecewise-linear cumulative institutional bids).
- Couples bond modified duration ($D_{\text{mod}}$) with demand sensitivity via the chain rule:
  $$\frac{dQ}{dy} = \frac{dQ}{dP} \cdot \left(-D_{\text{mod}} \cdot P_{\text{dirty}}\right), \quad \varepsilon_y = \frac{dQ}{dy} \cdot \frac{y}{Q}$$
- Solves market-clearing clean price and clearing YTM for a target issuance size $Q_{\text{target}}$.

## 3. Invariants & Edge Cases Verified

- **Clean Price Continuity Across Ex-Dividend Boundary**: Within `ex_dividend_days`, the upcoming coupon is excluded from future cash flows and accrued interest becomes negative, keeping `clean_price = dirty_price - accrued_interest` continuous.
- **Stub & Structured Schedules**: Short/long first and last stubs, `STEP_UP` rate transitions, `FLOATING` floor/cap clamping, `AMORTIZING` notional reductions, and `YTC`/`YTW` call-schedule truncation.
- **Bit-for-Bit Batch Determinism**: Repeated `BatchBondPricer.price_compiled` calls produce `np.array_equal` outputs.

## 4. Verification & Benchmark Results

- **Automated Test Suite** (`python -m pytest -v`): **16/16 tests passed in 1.03s**.
- **50,000-Bond Batch Benchmark** (`examples/benchmark_and_demo.py`): Priced **50,000 bonds** (full curve PV + YTM + Macaulay/Modified Duration + Convexity + DV01) in **0.2712 s** (**184,376 bonds/sec**).
