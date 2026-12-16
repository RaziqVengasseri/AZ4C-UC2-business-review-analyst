"""Named figures, for the result's `figures` field and the answer writer.

RS1: every number is named with its metric and period, e.g.
    "South gross margin %, August 2026": 34.67
figures_from() reads one tool envelope; it only copies numbers the tool computed.
For changes and gaps it adds the size too ("... fall (pp)": 14.42), so a reader who
says "fell by 14.42 points" finds the same number.
"""
LABELS = {
    "gross_sales": "gross sales", "discounts": "discounts", "discount_rate_pct": "discount rate %",
    "net_revenue": "net revenue", "net_cogs": "net COGS",
    "gross_margin_pct": "gross margin %", "gross_profit": "gross profit", "contribution_margin": "contribution margin",
    "freight_cost": "freight cost", "refunds": "refunds", "units_sold": "units sold", "units_returned": "units returned",
    "line_net_revenue": "order-line net revenue", "line_cogs": "order-line COGS", "cogs_reversed": "COGS reversed",
    "promotional_discounts": "promotional discounts",
    # the margin bridge's shares of gross sales
    "promotional_rate_pct": "promotional discounts % of gross sales",
    "trade_rate_pct": "trade discounts % of gross sales",
    "refund_rate_pct": "refunds % of gross sales",
    "cost_rate_pct": "product cost % of gross sales",
}
MAX_ROWS = 10  # long rankings: the first ten rows become figures


def label_of(key: str) -> str:
    """A field's name in words. A percentage's name always has a %, so the writer is shown 62.63%, not ₹62.63."""
    if key in LABELS:
        return LABELS[key]
    return key.removesuffix("_pct").replace("_", " ") + (" %" if key.endswith("_pct") else "")


def who(filters: dict) -> str:
    """'South', 'South Modern Trade' or 'Company'."""
    return " ".join(str(v) if not isinstance(v, list) else "+".join(v) for v in filters.values()) or "Company"


def _short(period: str) -> str:
    """'Q1 FY27 (April to June 2026)' -> 'Q1 FY27'."""
    return period.split(" (")[0]


def figures_from(tool: str, envelope: dict) -> dict[str, float]:
    if not envelope.get("ok"):
        return {}
    d = envelope["data"]
    out: dict[str, float] = {}

    def add(name, value):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out[name] = value

    if tool == "get_metric":
        w, p, label = who(d["filters"]), _short(d["period"]), LABELS[d["measure"]]
        add(f"{w} {label}, {p}", d["value"])
        for k, v in d["breakdown"].items():
            add(f"{w} {label_of(k)}, {p}", v)
        for row in (d.get("rows") or [])[:MAX_ROWS]:
            add(f"{row[d['group_by']]} {label}, {p}", row["value"])
            add(f"{row[d['group_by']]} share of {w} {label} %, {p}", row.get("share_pct"))
    elif tool == "rank":
        p, label = _short(d["period"]), LABELS[d["measure"]]
        for row in d["rows"][:MAX_ROWS]:
            add(f"{row[d['group_by']]} {label}, {p}", row["value"])
    elif tool == "compare_periods" and d.get("group_by"):  # each group's change, ranked
        label, unit = LABELS[d["measure"]], " (pp)" if d["unit"] == "%" else ""
        now, base = _short(d["current_period"]), _short(d["base_period"])
        for row in d["rows"][:MAX_ROWS]:
            g = row[d["group_by"]]
            add(f"{g} {label}, {now}", row["current"])
            add(f"{g} {label}, {base}", row["base"])
            add(f"{g} {label} change, {base} to {now}{unit}", row["change"])
            add(f"{g} {label} {'rise' if row['change'] > 0 else 'fall'}, {base} to {now}{unit}", abs(row["change"]))
            add(f"{g} {label} change %, {base} to {now}", row["change_pct"])
    elif tool == "compare_periods":
        w, label = who(d["filters"]), LABELS[d["measure"]]
        now, base = _short(d["current"]["period"]), _short(d["base"]["period"])
        add(f"{w} {label}, {now}", d["current"]["value"])
        add(f"{w} {label}, {base}", d["base"]["value"])
        unit = " (pp)" if d["unit"] == "%" else ""
        add(f"{w} {label} change, {base} to {now}{unit}", d["change"])
        if d["change"] is not None:
            add(f"{w} {label} {'rise' if d['change'] > 0 else 'fall'}, {base} to {now}{unit}", abs(d["change"]))
        add(f"{w} {label} change %, {base} to {now}", d["change_pct"])
    elif tool == "revenue_against_target":
        p = _short(d["period"])
        for row in d["rows"] + ([d["company"]] if d.get("company") else []):
            r = row["region"]
            add(f"{r} net revenue, {p}", row["net_revenue"])
            add(f"{r} revenue target, {p}", row["revenue_target"])
            add(f"{r} gap to revenue target, {p}", row["gap"])
            add(f"{r} {'shortfall against' if row['gap'] < 0 else 'excess over'} revenue target, {p}", abs(row["gap"]))
            add(f"{r} gap as % of revenue target, {p}", row["gap_pct_of_target"])
            add(f"{r} gross margin %, {p}", row["gross_margin_pct"])
            add(f"{r} gross margin target %, {p}", row["gross_margin_target_pct"])
            add(f"{r} gross margin gap to target (pp), {p}", row["margin_gap_pp"])
    elif tool == "promotion_cost":
        for x in d["promotions"]:
            name = f"{x['promo_id']} {x['name']} ({x['region']})"
            add(f"{name} promotion cost", x["promotion_cost"])
            add(f"{name} gross sales during the promotion", x["gross_sales"])
            add(f"{name} discount %", x["discount_pct"])
            add(f"{name} trade discounts during the promotion", x["trade_discounts"])
        if len(d["promotions"]) != 1:
            add("total promotion cost", d["total_promotion_cost"])
    elif tool in ("margin_bridge", "revenue_bridge"):
        w = who(d["filters"])
        b, c = d["base"], d["current"]
        bp, cp = _short(b["period"]), _short(c["period"])
        for side, p in ((b, bp), (c, cp)):
            for k, v in side.items():
                if k not in ("period", "start_month", "end_month"):
                    add(f"{w} {label_of(k)}, {p}", v)
        if tool == "margin_bridge":
            add(f"{w} gross margin change, {bp} to {cp} (pp)", d["change_pp"])
            add(f"{w} gross margin {'rise' if d['change_pp'] > 0 else 'fall'}, {bp} to {cp} (pp)", abs(d["change_pp"]))
            for x in d["drivers"]:
                add(f"effect of {x['driver']} on {w} gross margin, {bp} to {cp} (pp)", x["effect_pp"])
        else:
            add(f"{w} net revenue change, {bp} to {cp}", d["change"])
            add(f"{w} net revenue change %, {bp} to {cp}", d["change_pct"])
            for x in d["drivers"]:
                add(f"effect of {x['driver']} on {w} net revenue, {bp} to {cp}", x["effect"])
    elif tool == "check_manager_note":
        f, region = d["facts"], d["doc_id"].split("_")[1].title()
        p = f["period"]
        add(f"{region} net revenue, {p}", f.get("net_revenue"))
        add(f"{region} gross margin %, {p}", f.get("gross_margin_pct"))
        add(f"{region} net revenue change on last month %, {p}", f.get("change_on_last_month_pct"))
        add(f"{region} revenue target, {p}", f.get("revenue_target"))
        add(f"{region} gap to revenue target, {p}", f.get("gap_to_target"))
    elif tool == "promotion_brief":
        x = d["data"]
        name = f"{x['promo_id']} {x['name']} ({x['region']})"
        add(f"{name} promotion cost", x["promotion_cost"])
        add(f"{name} discount %", x["discount_pct"])
    return out


def all_numbers(value) -> set[float]:
    """Every number anywhere in a tool result (and its size), for checking a text's numbers."""
    found: set[float] = set()
    if isinstance(value, bool):
        return found
    if isinstance(value, (int, float)):
        found.update({round(float(value), 2), round(abs(float(value)), 2)})
    elif isinstance(value, dict):
        for v in value.values():
            found |= all_numbers(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            found |= all_numbers(v)
    return found
