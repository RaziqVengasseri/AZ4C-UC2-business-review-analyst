"""Months, quarters and financial years, following docs/finance_calendar.md."""


def months_between(start: str, end: str) -> list[str]:
    """Every month from start to end inclusive, as YYYY-MM."""
    year, month = map(int, start.split("-"))
    end_year, end_month = map(int, end.split("-"))
    out = []
    while (year, month) <= (end_year, end_month):
        out.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out
