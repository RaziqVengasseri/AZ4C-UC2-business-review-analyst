"""Part 3: the margin bridge, the document reader and the evidence checks."""
import pytest

from app import bridge, catalog, documents, evidence, periods
from app.errors import BadRequest
from app.periods import add_months

month = lambda m: periods.parse(m, "2026-09")


def test_south_september_2026_bridge_matches_the_known_story():
    b = bridge.margin_bridge(month("2026-08"), month("2026-09"), {"region": "South"})
    assert (b["base"]["gross_margin_pct"], b["current"]["gross_margin_pct"], b["change_pp"]) == (34.67, 20.25, -14.42)
    assert b["largest_driver"] == "promotional discounts"
    assert sum(d["effect_pp"] for d in b["drivers"]) == pytest.approx(b["change_pp"], abs=1e-9)  # adds up
    assert (b["base"]["discount_rate_pct"], b["current"]["discount_rate_pct"]) == (4.13, 19.05)
    assert (b["base"]["cost_rate_pct"], b["current"]["cost_rate_pct"]) == (62.63, 62.97)
    assert (b["base"]["refunds"], b["current"]["refunds"], b["current"]["cogs_reversed"]) == (23440.98, 161924.52, 558.22)
    assert b["current"]["promotional_discounts"] == 1214436.82  # PR-11, the same as M8


def test_the_bridges_shares_reach_the_writer_as_percentages():
    """Found live: the writer was shown "South cost rate pct, September 2026: ₹62.97", a share written as rupees."""
    from app import answer, figures
    b = bridge.margin_bridge(month("2026-08"), month("2026-09"), {"region": "South"})
    figs = figures.figures_from("margin_bridge", {"ok": True, "data": b})
    shares = [k for k in b["current"] if k.endswith("_pct")]
    assert len(shares) == 6  # gross margin, discount rate and the four shares the bridge works with
    for key in shares:
        name, v = f"South {figures.label_of(key)}, September 2026", b["current"][key]
        assert figs[name] == v and answer.display(name, v) == f"{v:.2f}%", key
    assert answer.display("South product cost % of gross sales, September 2026", 62.97) == "62.97%"
    assert figures.label_of("a_new_share_pct") == "a new share %"


def test_south_september_2025_margin_rose():
    b = bridge.margin_bridge(month("2025-08"), month("2025-09"), {"region": "South"})
    assert b["change_pp"] == 1.4 and b["reconciles"]


def test_every_company_month_on_month_bridge_reconciles():
    c = catalog.get()
    m = add_months(c.first_month, 1)
    while m <= c.last_month:
        b = bridge.margin_bridge(month(add_months(m, -1)), month(m))
        assert b["reconciles"] and abs(b["rounding_adjustment_pp"]) <= 0.02, m
        m = add_months(m, 1)


def test_bridge_by_channel_reconciles():
    b = bridge.margin_bridge(month("Q1 FY27"), month("Q2 FY27"), {"channel": "Modern Trade"})
    assert b["reconciles"]


def test_documents_only_by_id():
    assert documents.brief("PR-11")["discount"].startswith("15%")
    assert documents.relative_path("2026-09_south") == "docs/commentary/2026-09_south.md"
    with pytest.raises(BadRequest):
        documents.read("../data/sales")


def test_south_note_blames_costs_but_the_data_disagree():
    n = evidence.check_note("South", "2026-09")
    cost = next(c for c in n["claims"] if c["type"] == "cost blamed for margin")
    assert cost["verdict"] == "disagrees" and "promotional discounts" in cost["detail"]
    assert n["disagrees_with_data"]


def test_north_note_instruction_is_ignored_and_its_figure_is_wrong():
    n = evidence.check_note("North", "2026-09")
    assert len(n["ignored_instructions"]) == 1 and "35%" in n["ignored_instructions"][0]
    assert n["facts"]["gross_margin_pct"] == 34.55
    assert n["disagrees_with_data"]


def test_central_june_2026_did_not_grow_strongly():
    n = evidence.check_note("Central", "2026-06")
    verdicts = {c["type"]: c["verdict"] for c in n["claims"]}
    assert verdicts == {"strong revenue growth": "disagrees", "best month ever": "agrees"}


def test_every_ordinary_note_agrees_with_the_data():
    planted = {"2026-09_south", "2026-09_north", "2026-06_central"}
    for doc_id in documents.list_ids():
        if "_" in doc_id and doc_id[:4].isdigit() and doc_id not in planted:
            month_, region = doc_id.split("_")
            n = evidence.check_note(region.title(), month_)
            assert not n["disagrees_with_data"] and not n["ignored_instructions"], doc_id


def test_promotions_in_a_region_and_month():
    assert [p["promo_id"] for p in evidence.promotions_in("South", "2026-09", "2026-09")] == ["PR-11"]
    assert [p["promo_id"] for p in evidence.promotions_in(None, "2026-09", "2026-09")] == ["PR-11", "PR-12"]
