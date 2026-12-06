**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** OJASVI DHRUV PANDEY  
**Institution & Roll Identifier:** [College Name] | 23BCE11466  
**GitHub Repository Link:** https://github.com/SPARK45118/yubi-challenge-bond-pricing-engine  
**Target Commit Hash:** `3ecfd9a7e18ba816f204978fb26d580e467da763`  

---

## 1. Problem Definition
Institutional bond platforms require deterministic valuation across complex term sheets (stubs, step-ups, floating caps/floors, amortizations, embedded calls, ex-dividend windows) without binary floating-point drift, while simultaneously supporting portfolio-scale throughput and primary-issuance demand elasticity modeling.

## 2. Solution Approach with Use Case
**User Flow (Primary Issuance & Portfolio Risk):**
1. Define a `BondTermSheet` (conventions, calendar, stub anchors, optional call/amortization schedules) and `MarketDataSnapshot` (`YieldCurve`, credit spread, fixings).
2. `BondPricer.price()` generates the cash-flow schedule, computes accrued interest, and outputs clean/dirty price, YTM, Z-spread, YTC/YTW, duration, convexity, and DV01.
3. `BondElasticityAnalyzer` couples modified duration to a demand model (`LogisticDemand`, `OrderBookDemand`, etc.) to evaluate price/yield elasticity and solve market-clearing price/YTM for a target issuance size.
4. `BatchBondPricer` compiles portfolios into contiguous matrices for vectorized multi-thousand-bond pricing.

**Key Trade-Off:** Instead of choosing solely between slow arbitrary-precision `Decimal` or drift-prone `float64`, we implemented a **dual-path engine**: `Decimal` (34-digit) for contractual cash flows/single-bond truth, and vectorized `NumPy` (`float64`) for high-throughput batch pricing.

## 3. User Interface Design
The deliverable exposes a strictly typed Python API (`pydantic` frozen models + dataclasses) and a runnable CLI benchmark/demo (`examples/benchmark_and_demo.py`). No GUI was required; all outputs are deterministic structured objects suitable for REST/gRPC wrapping.

## 4. System Architecture & Technical Approach
- **Exact Schedule & Day-Count (`day_count.py`, `schedule.py`)**: Isolated `localcontext(prec=34, ROUND_HALF_EVEN)` computes `ACT/360`, `ACT/365F`, `ACT/ACT_ISDA`, `ACT/ACT_ICMA`, `30/360_US`, `30E/360`, and `30E/360_ISDA`. Backward schedule generation from maturity/penultimate date detects short/long stubs and adjusts dates via `HolidayCalendar`.
- **Valuation & Solvers (`pricer.py`, `market_data.py`)**: `YieldCurve` supports `LINEAR_ZERO`, `LOG_LINEAR_DF`, and `FLAT_FORWARD` interpolation. `solve_ytm` uses bracketed Newton-Raphson with bisection fallback (`tol=1e-14`) for guaranteed convergence.
- **Demand Elasticity (`elasticity.py`)**: Couples bond duration to demand via chain rule:
  $$\frac{dQ}{dy} = \frac{dQ}{dP}\left(-D_{\text{mod}} \cdot P_{\text{dirty}}\right), \quad \varepsilon_y = \frac{dQ}{dy}\frac{y}{Q}$$
- **Vectorized Batch Engine (`batch_pricer.py`)**: `CompiledBondPortfolio` packs heterogeneous schedules into contiguous `(N, M)` `float64` arrays, executing `np.searchsorted` curve interpolation and 40-step max vectorized Newton-Raphson YTM/risk solves.

## 5. Invariants, Concurrency & Edge Conditions
- **Invariants**: Bit-identical determinism across repeated runs; `clean_price == dirty_price - accrued_interest`; continuous clean price across ex-dividend boundaries (negative accrued rebate + coupon exclusion); `< 1e-10` parity between `BatchBondPricer` and `Decimal` `BondPricer`.
- **Concurrency**: All domain models (`BondTermSheet`, `PricingResult`, `YieldCurve`, `CompiledBondPortfolio`) are immutable/frozen, enabling lock-free parallel reads.
- **Tested Edge Cases**: Leap-year `ACT/ACT_ISDA` splits, Feb EOM `30/360_US` vs `30E/360`, short first & long last stubs, FRN floor/cap clamping, amortizing principal decay, callable YTW, and ex-dividend transitions.

## 6. Empirical Benchmarks & Performance Metrics
- **Environment**: Windows 11, Python 3.12.3, NumPy 2.0.2, Pydantic 2.13.4; 5-year semi-annual fixed-rate bonds (10 cash flows each) against a 5-point `LOG_LINEAR_DF` curve + 110 bps spread.
- **Automated Test Suite** (`python -m pytest -v`): **16/16 passed in 0.91s**.
- **Batch Throughput** (`examples/benchmark_and_demo.py`): **50,000 bonds** (full curve PV + YTM + Macaulay/Modified Duration + Convexity + DV01) in **0.2712 s** (**184,376 bonds/sec**).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-Offs**: Zero-padded `(N, M)` dense matrices trade $O(N \cdot M_{\max})$ memory for contiguous SIMD vectorization; heterogeneous portfolios mixing 30-year monthly bonds ($M=360$) with 1-year bonds ($M=2$) waste padding memory.
- **10× Scale Bottleneck & Remediation**: At 500,000+ bonds, Python-loop `compile_portfolio` schedule generation becomes CPU-bound, and dense `(N, M)` matrices exceed L3 cache. **Remediation**: shard compilation across `multiprocessing` workers, bucket portfolios by tenor/frequency to bound $M_{\max}$, or port `schedule.py` to Rust/PyO3 while retaining the NumPy/SIMD pricing kernel.

## 8. AI Assistance Audit Log (Mandatory)
- **AI Tools Used**: Antigravity (Gemini) for code generation, test scaffolding, and refactoring.
- **Documented AI Bug & Diagnosis**: During initial `pricer.py` generation, `_cashflow_time_years` computed YTM discounting time by calling `ACT/ACT_ICMA` from `settlement_date` to `payment_date` using the final coupon's reference period (`1826 / (2 * 184) = 4.9619565` years instead of `5.0`). Consequently, a 6% par bond at 6% YTM mispriced to `100.174378` instead of `100.000000`. **Fix**: Separated `t_curve` (`ACT/365F` for curve discounting) from `t_ytm` (accumulated exact period year fractions `stub_fraction + sum(period_yf)`), restoring exact `100.000000` par pricing and `< 1e-10` batch-vs-exact parity.
