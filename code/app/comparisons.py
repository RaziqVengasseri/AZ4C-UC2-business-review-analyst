"""How a question's comparison is chosen. Every rule lives here, in one place:

1. A change with no stated base compares with the previous month, quarter or financial year.
2. "Year on year" compares with the same period a year earlier.
3. "Against target" compares with the targets table (metrics.against_target).
4. A month with no year means the latest such month in the data, and the answer says which
   year (periods.parse sets Period.assumed_year).
5. Check the question's premise: if it says the margin dropped but it rose, the answer says so.
"""
from .periods import (Period, add_months, fy_of, fy_period, half_period, month_period, quarter_period,
                      range_period)


def quarter_number(month: str) -> int:
    """April-June is Q1, July-September Q2, October-December Q3, January-March Q4."""
    return (int(month[5:]) - 4) % 12 // 3 + 1


def _shift(period: Period, months: int) -> Period:
    """The same kind of period, moved by a number of months."""
    start = add_months(period.start, months)
    if period.kind == "month":
        return month_period(int(start[:4]), int(start[5:]))
    if period.kind == "quarter":
        return quarter_period(quarter_number(start), fy_of(start))
    if period.kind == "half":
        return half_period(1 if quarter_number(start) <= 2 else 2, fy_of(start))
    if period.kind == "fy":
        return fy_period(fy_of(start))
    return range_period(start, add_months(period.end, months))


def previous(period: Period) -> Period:
    """Rule 1: the period just before, of the same length."""
    return _shift(period, -len(period.months()))


def year_ago(period: Period) -> Period:
    """Rule 2: the same period a year earlier."""
    return _shift(period, -12)


def base_period(period: Period, comparison: str) -> Period | None:
    """The period to compare with: 'previous' or 'year_on_year'. Targets have no base period."""
    if comparison == "year_on_year":
        return year_ago(period)
    if comparison == "previous":
        return previous(period)
    return None


def check_premise(claimed: str | None, change: float | None) -> dict:
    """Rule 5. claimed is 'up', 'down' or None (the question takes no side)."""
    if change is None:
        return {"claimed": claimed, "actual": None, "holds": None}
    actual = "up" if change > 0 else "down" if change < 0 else "flat"
    return {"claimed": claimed, "actual": actual, "holds": claimed is None or claimed == actual}
