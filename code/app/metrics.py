"""The approved metrics M1-M8 (docs/metric_definitions.md), computed from the ledger sums.

Each public function returns a plain dict, rounded per RS8, that a tool hands back as its data.
The arithmetic is always done on unrounded sums and rounded once at the end.
"""
from . import db, ledger
from .errors import BadRequest, DataNotHeld
from .numbers import pct, r2
from .periods import months_between

# measure name: (metric ID in metric_definitions.md, unit, what it means)
MEASURES = {
    "gross_sales": ("M1", "INR", "list price x quantity, before any discount"),
    "discounts": ("M2", "INR", "trade and promotional discounts on the invoice"),
    "discount_rate_pct": ("M2", "%", "discounts as a share of gross sales (M2 / M1 x 100)"),
    "net_revenue": ("M3", "INR", "order-line net revenue minus refunds (refunds count in the month of the return)"),
    "net_cogs": ("M4", "INR", "order-line COGS minus COGS reversed on returns"),
    "gross_margin_pct": ("M5", "%", "(net revenue - net COGS) / net revenue x 100"),
    "gross_profit": ("M5", "INR", "net revenue - net COGS (the top line of M5)"),
    "contribution_margin": ("M6", "INR", "net revenue - net COGS - freight cost"),
    "freight_cost": ("M6", "INR", "freight per order, in the month of the order"),
    "refunds": ("M3", "INR", "refunds for returns, in the month of the return"),
    "units_sold": ("", "units", "quantity on order lines, in the month of the order"),
}
FREIGHT_MEASURES = {"contribution_margin", "freight_cost"}


def value_of(measure: str, s: dict) -> float | None:
    """One measure from a row of ledger sums, unrounded."""
    net_revenue = s["line_net_revenue"] - s["refunds"]
    net_cogs = s["line_cogs"] - s["cogs_reversed"]
    values = {
        "gross_sales": s["gross_sales"],
        "discounts": s["discounts"],
        "discount_rate_pct": pct(s["discounts"], s["gross_sales"]),
        "net_revenue": net_revenue,
        "net_cogs": net_cogs,
        "gross_margin_pct": pct(net_revenue - net_cogs, net_revenue),
        "gross_profit": net_revenue - net_cogs,
        "refunds": s["refunds"],
        "units_sold": s["units_sold"],
    }
    if "freight_cost" in s:
        values["freight_cost"] = s["freight_cost"]
        values["contribution_margin"] = net_revenue - net_cogs - s["freight_cost"]
    return values.get(measure)


def breakdown(s: dict) -> dict:
    """The building blocks behind a number, so the controller can check the arithmetic (RS3)."""
    out = {
        "units_sold": s["units_sold"],
        "units_returned": s["units_returned"],
        "gross_sales": r2(s["gross_sales"]),
        "discounts": r2(s["discounts"]),
        "line_net_revenue": r2(s["line_net_revenue"]),
        "refunds": r2(s["refunds"]),
        "net_revenue": r2(value_of("net_revenue", s)),
        "line_cogs": r2(s["line_cogs"]),
        "cogs_reversed": r2(s["cogs_reversed"]),
        "net_cogs": r2(value_of("net_cogs", s)),
        "gross_margin_pct": r2(value_of("gross_margin_pct", s)),
    }
    if "freight_cost" in s:
        out["freight_cost"] = r2(s["freight_cost"])
        out["contribution_margin"] = r2(value_of("contribution_margin", s))
    return out


def sums(start: str, end: str, filters: dict | None = None, group_by: str | None = None,
         with_freight: bool = False) -> list[dict]:
    """Ledger sums, with freight added per group when the measure needs it."""
    rows = ledger.totals(start, end, filters, group_by)
    if with_freight:
        freight = {row.get(group_by): row["freight_cost"] for row in ledger.freight(start, end, filters, group_by)}
        for row in rows:
            row["freight_cost"] = freight.get(row.get(group_by), 0.0)
    return rows


def get_metric(measure: str, start: str, end: str, filters: dict | None = None,
               group_by: str | None = None) -> dict:
    """One measure for months start..end, for the whole company or the filtered slice.

    With group_by, also one row per group (largest first) and a check that the groups
    add up to the total within 1 rupee (RS2).
    """
    if measure not in MEASURES:
        raise BadRequest(f"unknown measure {measure!r}; known measures: {', '.join(MEASURES)}")
    metric_id, unit, meaning = MEASURES[measure]
    with_freight = measure in FREIGHT_MEASURES
    total = sums(start, end, filters, None, with_freight)[0]
    result = {
        "measure": measure, "metric_id": metric_id, "unit": unit, "definition": meaning,
        "start_month": start, "end_month": end, "filters": filters or {},
        "value": r2(value_of(measure, total)),
        "breakdown": breakdown(total),
    }
    if not total["units_sold"] and not total["units_returned"]:
        result["note"] = "no sales or returns match these filters in this period"
    if group_by:
        rows = sums(start, end, filters, group_by, with_freight)
        small = len(rows) <= 6  # keep long lists (products, months) short for the model
        result["group_by"] = group_by
        whole = value_of(measure, total) if unit == "INR" else None  # for each group's share of the total
        result["rows"] = sorted((_group_row(group_by, measure, row, small, whole) for row in rows),
                                key=lambda r: (r["value"] is None, -(r["value"] or 0)))
        result["reconciliation"] = reconcile(rows, total)
    return result


def _group_row(group_by: str, measure: str, s: dict, with_breakdown: bool, whole: float | None = None) -> dict:
    row = {group_by: s[group_by]}
    if f"{group_by}_name" in s:  # products and customers carry their name
        row[f"{group_by}_name"] = s[f"{group_by}_name"]
    row["value"] = r2(value_of(measure, s))
    if whole:  # e.g. Modern Trade's share of net revenue
        row["share_pct"] = r2(pct(value_of(measure, s), whole))
    if with_breakdown:
        row["breakdown"] = breakdown(s)
    else:
        row["net_revenue"] = r2(value_of("net_revenue", s))
    return row


def reconcile(rows: list[dict], total: dict) -> dict:
    """RS2: the groups must add up to the total within 1 rupee (net revenue and net COGS)."""
    checks = {}
    for measure in ("net_revenue", "net_cogs"):
        parts = sum(r2(value_of(measure, row)) for row in rows)
        whole = r2(value_of(measure, total))
        checks[measure] = {"sum_of_groups": r2(parts), "total": whole, "difference": r2(parts - whole)}
    checks["within_1_rupee"] = all(abs(c["difference"]) <= 1 for c in checks.values())
    return checks


def rank(measure: str, start: str, end: str, by: str, filters: dict | None = None,
         top: int | None = None, lowest: bool = False) -> dict:
    """Groups ordered by the measure, highest first (or lowest first), with a rank number."""
    result = get_metric(measure, start, end, filters, group_by=by)
    rows = [r for r in result["rows"] if r["value"] is not None]
    rows.sort(key=lambda r: r["value"], reverse=not lowest)
    for i, row in enumerate(rows, 1):
        row["rank"] = i
    result["rows"] = rows[:top] if top else rows
    result["order"] = "lowest first" if lowest else "highest first"
    result["leader"] = rows[0] if rows else None
    return result


TARGETS = """
SELECT g.name AS region, t.month, t.revenue_target, t.gross_margin_target_pct
FROM targets t
JOIN regions g ON g.region_id = t.region_id
WHERE t.month BETWEEN ? AND ?{filters}
ORDER BY g.name, t.month"""


def against_target(start: str, end: str, region: str | None = None) -> dict:
    """M7: actual net revenue against revenue_target for the same region and calendar months.

    Gap = actual - target (negative means behind target), in rupees and as % of target.
    Also reports gross margin against gross_margin_target_pct, in percentage points.
    """
    filters = {"region": region} if region else {}
    sql = TARGETS.format(filters="\n  AND g.name = ?" if region else "")
    targets = db.query(sql, [start, end] + ([region] if region else []), purpose="revenue targets")
    months = months_between(start, end)
    by_region: dict[str, list[dict]] = {}
    for t in targets:
        by_region.setdefault(t["region"], []).append(t)
    if not by_region or any(len(rows) != len(months) for rows in by_region.values()):
        raise DataNotHeld(f"revenue targets for {region or 'every region'} for all of {start}..{end}")

    actuals = {row["region"]: row for row in sums(start, end, filters, "region")}
    rows = [_target_row(name, actuals[name], ts) for name, ts in sorted(by_region.items())]
    result = {"metric_id": "M7", "unit": "INR", "start_month": start, "end_month": end,
              "filters": filters, "rows": rows}
    if not region:  # company line: the regions' actuals and targets added up
        company = sums(start, end)[0]
        result["company"] = _target_row("Company", company, targets)
        result["reconciliation"] = reconcile(list(actuals.values()), company)
    return result


def _target_row(name: str, s: dict, targets: list[dict]) -> dict:
    actual = value_of("net_revenue", s)
    target = sum(t["revenue_target"] for t in targets)
    margin = value_of("gross_margin_pct", s)
    # Margin target for several months: weighted by each month's revenue target
    margin_target = sum(t["gross_margin_target_pct"] * t["revenue_target"] for t in targets) / target
    gap = actual - target
    return {
        "region": name,
        "net_revenue": r2(actual),
        "revenue_target": r2(target),
        "gap": r2(gap),
        "gap_pct_of_target": r2(pct(gap, target)),
        "status": "ahead of target" if gap >= 0 else "behind target",
        "gross_margin_pct": r2(margin),
        "gross_margin_target_pct": r2(margin_target),
        "margin_gap_pp": r2(margin - margin_target) if margin is not None else None,
    }


PROMOTIONS = """
SELECT pr.promo_id, pr.name, g.name AS region, pr.start_date, pr.end_date, pr.discount_pct,
       COUNT(DISTINCT o.order_id) AS orders,
       SUM(l.qty * l.list_price) AS gross_sales,
       SUM(l.discount_amount) AS discounts
FROM promotions pr
JOIN regions g ON g.region_id = pr.region_id
LEFT JOIN orders o ON o.region_id = pr.region_id
     AND o.order_date BETWEEN pr.start_date AND pr.end_date{order_months}
LEFT JOIN order_lines l ON l.order_id = o.order_id
WHERE 1 = 1{filters}
GROUP BY pr.promo_id, pr.name, g.name, pr.start_date, pr.end_date, pr.discount_pct
ORDER BY pr.start_date, pr.promo_id"""


def promotion_cost(promo_ids: list[str] | None = None, region: str | None = None,
                   start: str | None = None, end: str | None = None) -> dict:
    """M8: the promotional part of discounts on orders placed during a promotion, in its region.

    The promotional part is the promotion's discount_pct of gross sales (list price x quantity).
    The rest of each line's discount is the channel's trade discount, which is not promotion cost.
    With start..end, only orders placed in those months count.
    """
    order_months, on_params = "", []  # extra condition on the orders join
    where, where_params = "", []  # which promotions
    if start and end:
        order_months = "\n     AND substr(o.order_date, 1, 7) BETWEEN ? AND ?"
        on_params = [start, end]
        where += "\n  AND substr(pr.start_date, 1, 7) <= ? AND substr(pr.end_date, 1, 7) >= ?"
        where_params += [end, start]  # the promotion overlaps the months
    if promo_ids:
        where += f"\n  AND pr.promo_id IN ({', '.join('?' * len(promo_ids))})"
        where_params += list(promo_ids)
    if region:
        where += "\n  AND g.name = ?"
        where_params.append(region)
    sql = PROMOTIONS.format(order_months=order_months, filters=where)
    rows = db.query(sql, on_params + where_params, purpose="promotion cost")  # ON's ? come before WHERE's
    out = []
    for row in rows:
        gross = row["gross_sales"] or 0.0
        discounts = row["discounts"] or 0.0
        cost = gross * row["discount_pct"] / 100
        out.append({
            "promo_id": row["promo_id"], "name": row["name"], "region": row["region"],
            "start_date": row["start_date"], "end_date": row["end_date"], "discount_pct": row["discount_pct"],
            "orders": row["orders"], "gross_sales": r2(gross), "total_discounts": r2(discounts),
            "promotion_cost": r2(cost), "trade_discounts": r2(discounts - cost),
        })
    return {
        "metric_id": "M8", "unit": "INR",
        "filters": {"promo_ids": promo_ids or [], "region": region, "start_month": start, "end_month": end},
        "promotions": out,
        "total_promotion_cost": r2(sum(p["promotion_cost"] for p in out)),
        "note": None if out else "no promotion matches: promotion cost is zero",
    }
