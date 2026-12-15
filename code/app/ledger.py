"""The sales-and-returns ledger: the one place where the metric definitions' timing rules live.

A sale line counts in the month of its ORDER date. A return counts in the month of its RETURN
date, with refund_amount and cogs_reversed (M3, M4). Region comes from the order
(orders.region_id), channel from the customer (customers.channel).

totals() sums the ledger for a range of months, optionally filtered and grouped. Every metric
in metrics.py is computed from those sums, so all answers share one set of rules.

Freight is recorded once per order (M6), so freight() sums it from orders on their own.
Joining it to order lines would count it once per line (July 2026: 423,954.90 instead of
115,905.60).
"""
from . import db
from .errors import DataNotHeld

LEDGER = """
WITH ledger AS (
    SELECT substr(o.order_date, 1, 7) AS month, o.region_id, o.customer_id, l.product_id,
           l.qty AS units_sold, l.qty * l.list_price AS gross_sales, l.discount_amount AS discounts,
           l.net_revenue AS line_net_revenue, l.cogs AS line_cogs,
           0 AS units_returned, 0.0 AS refunds, 0.0 AS cogs_reversed
    FROM order_lines l
    JOIN orders o ON o.order_id = l.order_id
    UNION ALL
    SELECT substr(r.return_date, 1, 7), o.region_id, o.customer_id, l.product_id,
           0, 0.0, 0.0, 0.0, 0.0,
           r.qty, r.refund_amount, r.cogs_reversed
    FROM returns r
    JOIN order_lines l ON l.order_id = r.order_id AND l.line_no = r.line_no
    JOIN orders o ON o.order_id = r.order_id
)
SELECT {columns}
       SUM(units_sold) AS units_sold, SUM(gross_sales) AS gross_sales, SUM(discounts) AS discounts,
       SUM(line_net_revenue) AS line_net_revenue, SUM(line_cogs) AS line_cogs,
       SUM(units_returned) AS units_returned, SUM(refunds) AS refunds, SUM(cogs_reversed) AS cogs_reversed
FROM ledger
JOIN regions g ON g.region_id = ledger.region_id
JOIN customers c ON c.customer_id = ledger.customer_id
JOIN products p ON p.product_id = ledger.product_id
WHERE ledger.month BETWEEN ? AND ?{filters}
{group_by}"""

FREIGHT = """
SELECT {columns}
       SUM(o.freight_cost) AS freight_cost, COUNT(*) AS orders
FROM orders o
JOIN customers c ON c.customer_id = o.customer_id
JOIN regions g ON g.region_id = o.region_id
WHERE substr(o.order_date, 1, 7) BETWEEN ? AND ?{filters}
{group_by}"""

# The promotional part of discounts (M8): the promotion's discount_pct of gross sales, on
# order lines placed during a promotion in that promotion's region.
PROMOTIONAL = """
SELECT {columns}
       SUM(l.qty * l.list_price * pr.discount_pct / 100) AS promotional_discounts
FROM order_lines l
JOIN orders o ON o.order_id = l.order_id
JOIN promotions pr ON pr.region_id = o.region_id AND o.order_date BETWEEN pr.start_date AND pr.end_date
JOIN regions g ON g.region_id = o.region_id
JOIN customers c ON c.customer_id = o.customer_id
JOIN products p ON p.product_id = l.product_id
WHERE substr(o.order_date, 1, 7) BETWEEN ? AND ?{filters}
{group_by}"""

# The dimensions a question can filter or group by, and the SQL column behind each.
# Only these fixed strings reach the SQL text; every value goes in as a parameter.
DIMENSIONS = {
    "region": "g.name",
    "channel": "c.channel",
    "customer": "c.customer_id",
    "product": "p.product_id",
    "category": "p.category",
    "brand": "p.brand",
    "month": "ledger.month",
}
FREIGHT_DIMENSIONS = {"region": "g.name", "channel": "c.channel", "customer": "c.customer_id",
                      "month": "substr(o.order_date, 1, 7)"}
PROMOTIONAL_DIMENSIONS = dict(DIMENSIONS, month="substr(o.order_date, 1, 7)")
NAMES = {"product": "p.name", "customer": "c.name"}  # shown next to the ID when grouping

SUM_COLUMNS = ["units_sold", "gross_sales", "discounts", "line_net_revenue", "line_cogs",
               "units_returned", "refunds", "cogs_reversed"]


def totals(start_month: str, end_month: str, filters: dict | None = None,
           group_by: str | None = None) -> list[dict]:
    """Ledger sums for months start..end (YYYY-MM, inclusive). One row, or one per group."""
    sql, params = _build(LEDGER, DIMENSIONS, start_month, end_month, filters, group_by)
    rows = db.query(sql, params, purpose=f"ledger totals {start_month}..{end_month} by {group_by or 'total'}")
    return [_zero_nulls(row, SUM_COLUMNS) for row in rows]


def freight(start_month: str, end_month: str, filters: dict | None = None,
            group_by: str | None = None) -> list[dict]:
    """Freight cost per order, in the month of the order (M6). One row, or one per group."""
    used = set(filters or {}) | ({group_by} if group_by else set())
    if used - set(FREIGHT_DIMENSIONS):
        raise DataNotHeld("freight cost by product, category or brand: freight is recorded per order, "
                          "not per product, and the data does not say how to split it")
    sql, params = _build(FREIGHT, FREIGHT_DIMENSIONS, start_month, end_month, filters, group_by)
    rows = db.query(sql, params, purpose=f"freight {start_month}..{end_month} by {group_by or 'total'}")
    return [_zero_nulls(row, ["freight_cost", "orders"]) for row in rows]


def promotional_discounts(start_month: str, end_month: str, filters: dict | None = None) -> float:
    """The promotional part of discounts on orders placed in these months (M8)."""
    sql, params = _build(PROMOTIONAL, PROMOTIONAL_DIMENSIONS, start_month, end_month, filters, None)
    rows = db.query(sql, params, purpose=f"promotional discounts {start_month}..{end_month}")
    return rows[0]["promotional_discounts"] or 0.0


def _build(template: str, dims: dict, start: str, end: str, filters: dict | None,
           group_by: str | None) -> tuple[str, list]:
    params: list = [start, end]
    where = ""
    for dim, value in (filters or {}).items():
        values = value if isinstance(value, list) else [value]
        where += f"\n  AND {dims[dim]} IN ({', '.join('?' * len(values))})"
        params += values
    columns, group = "", ""
    if group_by:
        columns = f"{dims[group_by]} AS {group_by},"
        group = f"GROUP BY {dims[group_by]}"
        if group_by in NAMES:
            columns += f" {NAMES[group_by]} AS {group_by}_name,"
            group += f", {NAMES[group_by]}"
    return template.format(columns=columns, filters=where, group_by=group), params


def _zero_nulls(row: dict, columns: list[str]) -> dict:
    """SUM over no rows gives NULL; for money and units that means zero."""
    return {k: (0 if v is None and k in columns else v) for k, v in row.items()}
