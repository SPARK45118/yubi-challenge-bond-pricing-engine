"""Deterministic high-precision decimal arithmetic helpers."""

from __future__ import annotations

from contextlib import contextmanager
from decimal import Context, Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP, localcontext
from typing import Iterator, Union

NumberLike = Union[Decimal, int, float, str]

DEFAULT_PRECISION = 34  # IEEE 754 decimal128 equivalent
DEFAULT_ROUNDING = ROUND_HALF_EVEN


def to_decimal(value: NumberLike) -> Decimal:
    """Convert an int, float, str, or Decimal deterministically to Decimal.

    Floats are converted via `str(value)` to avoid binary representation noise
    when users pass literals such as `0.05` or `100.25`.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    if isinstance(value, str):
        return Decimal(value.strip())
    raise TypeError(f"Unsupported numeric type: {type(value)!r}")


def quantize_money(value: Decimal, places: int = 8, rounding: str = ROUND_HALF_UP) -> Decimal:
    """Quantize a Decimal to a fixed number of decimal places."""
    quantum = Decimal(10) ** (-places)
    return value.quantize(quantum, rounding=rounding)


@contextmanager
def high_precision_context(
    prec: int = DEFAULT_PRECISION,
    rounding: str = DEFAULT_ROUNDING,
) -> Iterator[Context]:
    """Context manager enforcing deterministic high-precision Decimal math."""
    with localcontext() as ctx:
        ctx.prec = prec
        ctx.rounding = rounding
        yield ctx


def decimal_exp(x: Decimal) -> Decimal:
    """Deterministic exponential exp(x) using current Decimal context."""
    return x.exp()


def decimal_ln(x: Decimal) -> Decimal:
    """Deterministic natural logarithm ln(x) using current Decimal context."""
    if x <= Decimal(0):
        raise ValueError(f"ln(x) undefined for x <= 0, got {x}")
    return x.ln()


def decimal_pow(base: Decimal, exponent: Decimal) -> Decimal:
    """Deterministic base**exponent in high-precision Decimal."""
    if base == Decimal(0):
        if exponent == Decimal(0):
            return Decimal(1)
        return Decimal(0)
    if base < Decimal(0):
        # Integer exponent fallback
        if exponent == int(exponent):
            return base ** int(exponent)
        raise ValueError(f"Cannot raise negative base {base} to non-integer exponent {exponent}")
    return (exponent * base.ln()).exp()
