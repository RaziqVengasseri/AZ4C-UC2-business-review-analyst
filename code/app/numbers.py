"""Rounding, per RS8: rupees, percentages and percentage points all to 2 decimal places."""
from decimal import ROUND_HALF_UP, Decimal


def r2(x: float | None) -> float | None:
    """Round half up to 2 decimals (Python's round() would round 0.125 down to 0.12)."""
    if x is None:
        return None
    return float(Decimal(repr(float(x))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def pct(part: float, whole: float) -> float | None:
    """part as a percentage of whole, unrounded; None when whole is zero."""
    return part / whole * 100 if whole else None
