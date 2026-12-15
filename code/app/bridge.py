"""Bridges: why a number changed between two periods, in drivers that add up (RS2).

revenue_bridge() splits a change in net revenue into rupees: volume, price and mix,
promotional discounts, trade discounts and refunds.

margin_bridge() splits a change in gross margin %. Write every amount as a share of gross
sales (list price x quantity). Then

    margin % = 100 x (1 - (product cost - cost reversed) / (1 - promotional - trade - refunds))

which is exactly M5. The bridge starts from the base period's shares and switches them to the
current period's one driver at a time, in a fixed order:

    1. promotional discounts   2. trade discounts   3. returns (refunds and cost reversed)
    4. product cost (COGS as a share of gross sales: price, cost and product mix)

The margin move at each step is that driver's effect. Each step starts where the previous one
ended, so the effects add up exactly to the total change (a "sequential substitution" bridge).
A change in volume alone does not move a percentage, so volume is not a driver.
"""
from . import ledger
from .errors import DataNotHeld
from .numbers import pct, r2
from .periods import Period

ORDER = ["promotional discounts", "trade discounts", "returns", "product cost"]
SHARES_OF = {  # which shares each driver switches
    "promotional discounts": ["promotional"],
    "trade discounts": ["trade"],
    "returns": ["refunds", "cost_reversed"],
    "product cost": ["product_cost"],
}


def _shares(s: dict, promotional: float) -> dict:
    g = s["gross_sales"]
    return {
        "promotional": promotional / g,
        "trade": (g - s["line_net_revenue"] - promotional) / g,  # the rest of the invoice discount
        "refunds": s["refunds"] / g,
        "product_cost": s["line_cogs"] / g,
        "cost_reversed": s["cogs_reversed"] / g,
    }


def _margin(sh: dict) -> float:
    revenue = 1 - sh["promotional"] - sh["trade"] - sh["refunds"]
    return 100 * (1 - (sh["product_cost"] - sh["cost_reversed"]) / revenue)


def _side(period: Period, s: dict, promotional: float, shares: dict) -> dict:
    """The facts for one period, rounded for the answer."""
    return {
        "period": period.label, "start_month": period.start, "end_month": period.end,
        "gross_margin_pct": r2(_margin(shares)),
        "gross_sales": r2(s["gross_sales"]),
        "net_revenue": r2(s["line_net_revenue"] - s["refunds"]),
        "net_cogs": r2(s["line_cogs"] - s["cogs_reversed"]),
        "discounts": r2(s["discounts"]),
        "discount_rate_pct": r2(pct(s["discounts"], s["gross_sales"])),
        "promotional_discounts": r2(promotional),
        "promotional_rate_pct": r2(shares["promotional"] * 100),
        "trade_rate_pct": r2(shares["trade"] * 100),
        "refunds": r2(s["refunds"]),
        "refund_rate_pct": r2(shares["refunds"] * 100),
        "cogs_reversed": r2(s["cogs_reversed"]),
        "line_cogs": r2(s["line_cogs"]),
        "cost_rate_pct": r2(shares["product_cost"] * 100),
        "units_sold": s["units_sold"],
        "units_returned": s["units_returned"],
    }


def _foot(effects: dict, change: float) -> tuple[dict, str, float]:
    """Round each effect; put the rounding remainder on the largest, so the shown drivers add up
    exactly to the shown change (the usual way to "foot" a rounded table)."""
    rounded = {driver: r2(effect) for driver, effect in effects.items()}
    largest = max(effects, key=lambda d: abs(effects[d]))
    adjustment = r2(change - sum(rounded.values()))
    rounded[largest] = r2(rounded[largest] + adjustment)
    return rounded, largest, adjustment


def revenue_bridge(base: Period, current: Period, filters: dict | None = None) -> dict:
    """Why net revenue changed, in rupees that add up exactly to the change (RS2):

        volume         = change in units sold x base average list price
        price and mix  = the rest of the change in gross sales
        promotional discounts, trade discounts, refunds = their change, with a minus sign
    """
    s, promo = {}, {}
    for name, period in (("base", base), ("current", current)):
        s[name] = ledger.totals(period.start, period.end, filters)[0]
        if not s[name]["gross_sales"]:
            raise DataNotHeld(f"sales for {filters or 'the company'} in {period.label}")
        promo[name] = ledger.promotional_discounts(period.start, period.end, filters)
    b, c = s["base"], s["current"]
    invoice_discount = {k: v["gross_sales"] - v["line_net_revenue"] for k, v in s.items()}  # exact, incl. rounding
    volume = (c["units_sold"] - b["units_sold"]) * b["gross_sales"] / b["units_sold"]
    effects = {
        "volume": volume,
        "price and mix": c["gross_sales"] - b["gross_sales"] - volume,
        "promotional discounts": -(promo["current"] - promo["base"]),
        "trade discounts": -((invoice_discount["current"] - promo["current"])
                             - (invoice_discount["base"] - promo["base"])),
        "refunds": -(c["refunds"] - b["refunds"]),
    }
    net = {k: v["line_net_revenue"] - v["refunds"] for k, v in s.items()}
    change = r2(net["current"] - net["base"])
    rounded, largest, adjustment = _foot(effects, change)
    side = lambda p, x, pr: {"period": p.label, "net_revenue": r2(x["line_net_revenue"] - x["refunds"]),
                             "gross_sales": r2(x["gross_sales"]), "units_sold": x["units_sold"],
                             "discounts": r2(x["discounts"]), "promotional_discounts": r2(pr),
                             "refunds": r2(x["refunds"])}
    return {
        "filters": filters or {},
        "base": side(base, b, promo["base"]),
        "current": side(current, c, promo["current"]),
        "change": change,
        "change_pct": r2(pct(net["current"] - net["base"], net["base"])),
        "drivers": [{"driver": d, "effect": rounded[d]} for d in effects],
        "sum_of_drivers": r2(sum(rounded.values())),
        "reconciles": abs(sum(rounded.values()) - change) <= 1,  # RS2: within 1 rupee
        "largest_driver": largest,
        "rounding_adjustment": adjustment,
    }


def margin_bridge(base: Period, current: Period, filters: dict | None = None) -> dict:
    """Explain the change in gross margin % from base to current, for the filtered slice."""
    sums, promos = {}, {}
    for name, period in (("base", base), ("current", current)):
        sums[name] = ledger.totals(period.start, period.end, filters)[0]
        if not sums[name]["gross_sales"]:
            raise DataNotHeld(f"sales for {filters or 'the company'} in {period.label}")
        promos[name] = ledger.promotional_discounts(period.start, period.end, filters)
    b = _shares(sums["base"], promos["base"])
    c = _shares(sums["current"], promos["current"])

    step = dict(b)
    before = _margin(step)
    effects = {}
    for driver in ORDER:
        for share in SHARES_OF[driver]:
            step[share] = c[share]
        after = _margin(step)
        effects[driver] = after - before
        before = after

    change = r2(_margin(c) - _margin(b))
    rounded, largest, adjustment = _foot(effects, change)
    total = r2(sum(rounded.values()))
    return {
        "filters": filters or {},
        "base": _side(base, sums["base"], promos["base"], b),
        "current": _side(current, sums["current"], promos["current"], c),
        "change_pp": change,
        "drivers": [{"driver": d, "effect_pp": rounded[d]} for d in ORDER],
        "sum_of_drivers_pp": total,
        "reconciles": abs(total - change) <= 0.1,  # RS2: within 0.1 percentage points
        "largest_driver": largest,
        "rounding_adjustment_pp": adjustment,
        "method": "sequential substitution of shares of gross sales, in the order: " + ", ".join(ORDER),
    }
