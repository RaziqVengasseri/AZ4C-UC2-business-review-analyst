"""Part 3: the finance calendar, comparison rules and the data catalog."""
import pytest

from app import catalog, comparisons, periods
from app.errors import BadRequest, DataNotHeld

LATEST = "2026-09"


@pytest.mark.parametrize("text, kind, start, end, label", [
    ("August 2026", "month", "2026-08", "2026-08", "August 2026"),
    ("Aug 26", "month", "2026-08", "2026-08", "August 2026"),
    ("2026-08", "month", "2026-08", "2026-08", "August 2026"),
    ("Q1 FY27", "quarter", "2026-04", "2026-06", "Q1 FY27 (April to June 2026)"),
    ("Q2 of FY27", "quarter", "2026-07", "2026-09", "Q2 FY27 (July to September 2026)"),
    ("FY27 Q4", "quarter", "2027-01", "2027-03", "Q4 FY27 (January to March 2027)"),
    ("FY26", "fy", "2025-04", "2026-03", "FY26 (April 2025 to March 2026)"),
    ("financial year 2025-26", "fy", "2025-04", "2026-03", "FY26 (April 2025 to March 2026)"),
    ("H1 FY27", "half", "2026-04", "2026-09", "H1 FY27 (April to September 2026)"),
    ("July to September 2026", "range", "2026-07", "2026-09", "July to September 2026"),
    ("2026-04..2026-06", "range", "2026-04", "2026-06", "April to June 2026"),
])
def test_parse(text, kind, start, end, label):
    p = periods.parse(text, LATEST)
    assert (p.kind, p.start, p.end, p.label, p.assumed_year) == (kind, start, end, label, False)


def test_a_month_without_a_year_is_the_latest_one_in_the_data():
    assert periods.parse("September", LATEST).label == "September 2026"
    assert periods.parse("November", LATEST).label == "November 2025"  # no November 2026 yet
    assert periods.parse("September", LATEST).assumed_year
    assert periods.parse("Q3", LATEST).label == "Q3 FY26 (October to December 2025)"


@pytest.mark.parametrize("text", ["last year", "the festive season", "2025", "recently"])
def test_vague_periods_are_not_guessed(text):
    assert periods.parse(text, LATEST) is None  # RS7: ask instead


def test_months_outside_the_data():
    assert periods.missing_months(periods.parse("FY27", LATEST), "2025-04", LATEST)[0] == "2026-10"
    assert periods.missing_months(periods.parse("Q2 FY27", LATEST), "2025-04", LATEST) == []


def test_comparison_rules():
    q1 = periods.parse("Q1 FY27", LATEST)
    assert comparisons.previous(q1).label == "Q4 FY26 (January to March 2026)"
    assert comparisons.year_ago(q1).label == "Q1 FY26 (April to June 2025)"
    assert comparisons.previous(periods.parse("April 2026", LATEST)).label == "March 2026"
    assert comparisons.previous(periods.parse("FY27", LATEST)).label == "FY26 (April 2025 to March 2026)"
    assert comparisons.year_ago(periods.parse("September 2026", LATEST)).label == "September 2025"


def test_premise_check():
    assert comparisons.check_premise("down", 1.4)["holds"] is False  # "why did it drop?" but it rose
    assert comparisons.check_premise("down", -14.42)["holds"] is True
    assert comparisons.check_premise(None, 2.0)["holds"] is True


def test_catalog_reads_the_data():
    c = catalog.get()
    assert (c.first_month, c.last_month) == ("2025-04", "2026-09")
    assert c.regions == ["North", "South", "East", "West", "Central"]
    assert c.channels == ["E-commerce", "General Trade", "Modern Trade"]
    assert len(c.products) == 80 and len(c.promotions) == 12


@pytest.mark.parametrize("dim, written, stored", [
    ("channel", "modern trade", "Modern Trade"), ("channel", "MT", "Modern Trade"),
    ("channel", "ecommerce", "E-commerce"), ("region", "south region", "South"),
    ("category", "snack", "Snacks"), ("product", "p-101", "P-101"), ("product", "Masala Peanuts", "P-102"),
])
def test_normalize(dim, written, stored):
    assert catalog.normalize(dim, written) == stored


def test_values_the_data_does_not_hold():
    with pytest.raises(DataNotHeld):
        catalog.normalize("region", "Mumbai")
    with pytest.raises(BadRequest):
        catalog.normalize("product", "masala")  # several products match


@pytest.mark.parametrize("question, item", [
    ("What was gross margin by salesperson for North in June 2026?", "salesperson"),
    ("How much did we spend on marketing in Q1?", "marketing spend"),
    ("Forecast October revenue for West", "forecast"),
    ("What was net profit in FY26?", "operating costs"),
])
def test_not_held_words(question, item):
    assert item in catalog.not_held_words(question)


def test_ordinary_questions_have_no_not_held_words():
    assert catalog.not_held_words("Why did South's margin drop in September?") == []
