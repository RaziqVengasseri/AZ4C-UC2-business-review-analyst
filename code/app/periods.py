"""Months, quarters and financial years, following docs/finance_calendar.md.

- The financial year runs 1 April to 31 March and is named after the year it ends:
  FY27 = April 2026 to March 2027.
- Q1 = April-June, Q2 = July-September, Q3 = October-December, Q4 = January-March.
- H1 = April-September, H2 = October-March.
- A month (or quarter) with no year means the latest such one in the data, and the answer
  says which year (Period.assumed_year).

parse() turns the text of a period into a Period. It returns None for anything it cannot pin
down ("last year", "the festive season"): RS7 says ask instead of guessing.
"""
import re
from dataclasses import asdict, dataclass

MONTH_NAMES = ["January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December"]
_MONTH_NUMBER = {name.lower(): i + 1 for i, name in enumerate(MONTH_NAMES)}
_MONTH_NUMBER.update({name[:3].lower(): i + 1 for i, name in enumerate(MONTH_NAMES)})
_MONTH_NUMBER["sept"] = 9
_MONTH_WORD = r"(january|february|march|april|may|june|july|august|september|october|november|december" \
              r"|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)"


@dataclass(frozen=True)
class Period:
    kind: str  # month, quarter, half, fy or range
    start: str  # first month, YYYY-MM
    end: str  # last month, YYYY-MM
    label: str  # how answers name it (RS1), e.g. "Q1 FY27 (April to June 2026)"
    assumed_year: bool = False  # the question gave no year and we took the latest in the data

    def months(self) -> list[str]:
        return months_between(self.start, self.end)

    def to_dict(self) -> dict:
        return asdict(self)


def months_between(start: str, end: str) -> list[str]:
    """Every month from start to end inclusive, as YYYY-MM."""
    year, month = map(int, start.split("-"))
    end_year, end_month = map(int, end.split("-"))
    out = []
    while (year, month) <= (end_year, end_month):
        out.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return out


def add_months(month: str, n: int) -> str:
    year, m = map(int, month.split("-"))
    index = year * 12 + (m - 1) + n
    return f"{index // 12:04d}-{index % 12 + 1:02d}"


def _name(month: str) -> str:
    year, m = month.split("-")
    return f"{MONTH_NAMES[int(m) - 1]} {year}"


def _span(start: str, end: str) -> str:
    """'April to June 2026' or 'October 2025 to March 2026'."""
    if start[:4] == end[:4]:
        return f"{MONTH_NAMES[int(start[5:]) - 1]} to {_name(end)}"
    return f"{_name(start)} to {_name(end)}"


def fy_of(month: str) -> int:
    """The financial year a month belongs to: 2026-04 .. 2027-03 is FY2027."""
    year, m = map(int, month.split("-"))
    return year + 1 if m >= 4 else year


def month_period(year: int, month: int, assumed_year: bool = False) -> Period:
    m = f"{year:04d}-{month:02d}"
    return Period("month", m, m, _name(m), assumed_year)


def quarter_period(quarter: int, fy: int, assumed_year: bool = False) -> Period:
    start = add_months(f"{fy - 1:04d}-04", 3 * (quarter - 1))
    end = add_months(start, 2)
    return Period("quarter", start, end, f"Q{quarter} FY{fy % 100:02d} ({_span(start, end)})", assumed_year)


def half_period(half: int, fy: int) -> Period:
    start = add_months(f"{fy - 1:04d}-04", 6 * (half - 1))
    end = add_months(start, 5)
    return Period("half", start, end, f"H{half} FY{fy % 100:02d} ({_span(start, end)})")


def fy_period(fy: int) -> Period:
    start, end = f"{fy - 1:04d}-04", f"{fy:04d}-03"
    return Period("fy", start, end, f"FY{fy % 100:02d} ({_span(start, end)})")


def range_period(start: str, end: str) -> Period:
    if start == end:
        year, month = map(int, start.split("-"))
        return month_period(year, month)
    return Period("range", start, end, _span(start, end))


def _year(text: str) -> int:
    """'26' -> 2026, '2026' -> 2026."""
    return 2000 + int(text) if len(text) == 2 else int(text)


def parse(text: str, latest: str) -> Period | None:
    """A period as written ('August 2026', 'Q1 FY27', 'FY26', 'September', '2026-04..2026-06').

    latest is the last month in the data (YYYY-MM): it decides the year when none is given.
    """
    t = " ".join(text.lower().replace(",", " ").replace("'", "").replace("’", "").split())
    t = re.sub(r"\b(the|of|in|for|during|financial year|fiscal year|fiscal)\b", lambda m: {
        "financial year": "fy", "fiscal year": "fy", "fiscal": "fy"}.get(m.group(1), ""), t)
    t = " ".join(t.split())

    if t in ("latest month", "most recent month", "latest"):
        year, month = map(int, latest.split("-"))
        return month_period(year, month)
    if (m := re.fullmatch(r"(\d{4})-(\d{2})", t)) and 1 <= int(m[2]) <= 12:  # "2025-26" is a year, below
        return month_period(int(m[1]), int(m[2]))
    if m := re.fullmatch(r"(\d{4}-\d{2})\s*(?:\.\.|to|-|–)\s*(\d{4}-\d{2})", t):
        return range_period(m[1], m[2]) if m[1] <= m[2] else None
    if m := re.fullmatch(r"q([1-4])\s*fy\s*(\d{4}|\d{2})", t) or re.fullmatch(r"fy\s*(\d{4}|\d{2})\s*q([1-4])", t):
        q, fy = (m[1], m[2]) if t.startswith("q") else (m[2], m[1])
        return quarter_period(int(q), _year(fy))
    if m := re.fullmatch(r"h([12])\s*fy\s*(\d{4}|\d{2})", t):
        return half_period(int(m[1]), _year(m[2]))
    if m := re.fullmatch(r"fy\s*(\d{4}|\d{2})", t):
        return fy_period(_year(m[1]))
    if m := re.fullmatch(r"(?:fy\s*)?(\d{4})\s*[-/–]\s*(\d{4}|\d{2})", t):  # "FY 2025-26" or "2025-26"
        end_year = _year(m[2]) if len(m[2]) == 4 else int(m[1][:2] + m[2])
        return fy_period(end_year) if end_year == int(m[1]) + 1 else None
    if m := re.fullmatch(_MONTH_WORD + r"\s*(\d{4}|\d{2})", t):
        return month_period(_year(m[2]), _MONTH_NUMBER[m[1]])
    if m := re.fullmatch(r"(?:between\s+)?" + _MONTH_WORD + r"\s*(?:to|-|–|through|and|until)\s*"
                         + _MONTH_WORD + r"\s*(\d{4})", t):
        end = f"{int(m[3]):04d}-{_MONTH_NUMBER[m[2]]:02d}"
        start_month = _MONTH_NUMBER[m[1]]
        start = f"{int(m[3]) - (start_month > _MONTH_NUMBER[m[2]]):04d}-{start_month:02d}"
        return range_period(start, end)
    if m := re.fullmatch(_MONTH_WORD, t):  # no year: the latest such month in the data
        month = _MONTH_NUMBER[m[1]]
        year = int(latest[:4]) if month <= int(latest[5:]) else int(latest[:4]) - 1
        return month_period(year, month, assumed_year=True)
    if m := re.fullmatch(r"q([1-4])", t):  # no year: the latest such quarter fully in the data
        fy = fy_of(latest) + 1
        while quarter_period(int(m[1]), fy).end > latest:
            fy -= 1
        return quarter_period(int(m[1]), fy, assumed_year=True)
    return None


def missing_months(period: Period, first: str, last: str) -> list[str]:
    """The months of the period that fall outside the data (first..last)."""
    return [m for m in period.months() if m < first or m > last]
