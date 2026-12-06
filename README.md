# High-Precision Bond Pricing & Demand Elasticity Engine

A deterministic, high-precision, high-throughput fixed-income pricing engine supporting market data curves, complex term-sheet conventions, industry-standard day-count fractions, cash-flow schedule generation, vectorized batch valuation, and price elasticity of demand analytics.

## Repository Structure

```text
.
├── README.md                    # Architectural execution flow and run commands
├── SUBMISSION.md                # Problem definition, approach, and engineering write-up
├── Dockerfile                   # Reproducible production container definition
├── pyproject.toml               # Package metadata and pinned dependency constraints
├── src/
│   └── bond_engine/
│       ├── __init__.py          # Public API exports
│       ├── precision.py         # 34-digit Decimal context & transcendental helpers
│       ├── models.py            # Frozen Pydantic term-sheet, schedule, and result models
│       ├── calendars.py         # Holiday calendars & business-day adjustment rules
│       ├── day_count.py         # ACT/360, ACT/365F, ACT/ACT (ISDA/ICMA), 30/360 variants
│       ├── schedule.py          # Cash-flow schedule, stubs, step-up, FRN, ex-div accrued
│       ├── market_data.py       # YieldCurve interpolation (LINEAR_ZERO, LOG_LINEAR_DF, FLAT_FORWARD)
│       ├── pricer.py            # Exact Decimal BondPricer, YTM, Z-spread, YTC/YTW, risk metrics
│       ├── elasticity.py        # Demand models, yield elasticity coupling & clearing solver
│       └── batch_pricer.py      # Vectorized NumPy BatchBondPricer (180k+ bonds/sec)
├── tests/
│   ├── test_day_count_and_calendars.py
│   ├── test_schedule_and_pricer.py
│   └── test_elasticity_and_batch.py
└── examples/
    └── benchmark_and_demo.py    # Complex bond demo + 50,000-bond throughput benchmark
```

## Architectural Execution Flow

1. **Term-Sheet & Calendar Normalization** (`models.py`, `calendars.py`):
   - Validates `BondTermSheet` invariants (issue/dated/maturity dates, stub anchors, coupon type, option schedules).
   - Resolves settlement date (`valuation_date + settlement_days` business days) and adjusts accrual/payment dates via `HolidayCalendar` and `BusinessDayConvention`.
2. **Schedule & Accrued Interest Generation** (`schedule.py`, `day_count.py`):
   - Generates unadjusted period boundaries backwards from maturity/penultimate date, detects short/long stubs, applies step-up/floating/amortization rules, and computes exact `Decimal` year fractions and accrued interest (including negative ex-dividend accrued).
3. **Exact Valuation & Risk** (`market_data.py`, `pricer.py`):
   - Discounts future cash flows against `YieldCurve` + credit spread in 34-digit `Decimal` precision.
   - Solves `YTM` (bracketed Newton-Raphson), `Z-spread`, `YTC`/`YTW`, Macaulay/Modified duration, convexity, and DV01.
4. **Price Elasticity & Market Clearing** (`elasticity.py`):
   - Couples bond modified duration with demand curves (`ConstantElasticityDemand`, `LinearDemand`, `LogisticDemand`, `OrderBookDemand`) to compute point/arc price elasticity, yield elasticity ($\frac{dQ}{dy} = \frac{dQ}{dP} \cdot (-D_{\text{mod}} \cdot P_{\text{dirty}})$), and market-clearing price/YTM for target issuance sizes.
5. **High-Throughput Batch Execution** (`batch_pricer.py`):
   - Compiles heterogeneous bond schedules into contiguous `(N, M)` `float64` matrices (`CompiledBondPortfolio`) and executes vectorized curve interpolation, discounting, and YTM/risk solving.

## Quick Start & Run Commands

### Local Python Environment
```powershell
pip install -e ".[dev]"
```

Run the automated test suite:
```powershell
python -m pytest -v
```

Run the end-to-end demo and 50,000-bond throughput benchmark:
```powershell
$env:PYTHONPATH="src"; python examples\benchmark_and_demo.py
```

### Docker
```bash
docker build -t bond-pricing-engine .
docker run --rm bond-pricing-engine
```
