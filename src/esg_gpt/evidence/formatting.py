"""One place that decides how numbers are written (shared by evidence, chart labels and the checker)."""
from __future__ import annotations


def fmt(v: float | None) -> str | None:
    """>= 1000: no decimals (thousands separator); >= 10: 1 decimal; otherwise 2 decimals.

    Examples: 696.5002 -> '696.5', 31.3 -> '31.3', 0.7342 -> '0.73', 12345.6 -> '12,346', -23.6 -> '-23.6'.
    """
    if v is None:
        return None
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt_signed(v: float | None) -> str | None:
    s = fmt(v)
    return None if s is None else (s if s.startswith("-") or float(v) == 0 else "+" + s)
