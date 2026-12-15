"""Write our own test cases and their expected answers: python tests/make_expected.py (from code/).

The expected numbers are computed here with pandas over the CSV files, independently of the
app's SQL engine, so the eval checks the app against a second, separate calculation.
The pack's rules are applied directly: refunds in the return month, region from the order,
channel from the customer, freight once per order, promotion cost = discount % x gross sales.
"""
import json
import os
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent.parent
CSV = Path(os.environ.get("DATA_DIR") or CODE.parent) / "data" / "csv"
PCT, RUPEE = 0.05, 1.0  # tolerances

orders = pd.read_csv(CSV / "orders.csv")
lines = pd.read_csv(CSV / "order_lines.csv")
returns = pd.read_csv(CSV / "returns.csv")
customers = pd.read_csv(CSV / "customers.csv")
products = pd.read_csv(CSV / "products.csv")
regions = pd.read_csv(CSV / "regions.csv").rename(columns={"name": "region"})
targets = pd.read_csv(CSV / "targets.csv")
promotions = pd.read_csv(CSV / "promotions.csv")

orders = orders.merge(regions[["region_id", "region"]], on="region_id")
orders = orders.merge(customers[["customer_id", "channel"]], on="customer_id")
sales = lines.merge(orders, on="order_id").merge(products[["product_id", "category"]], on="product_id")
sales["month"] = sales["order_date"].str[:7]
sales["gross"] = sales["qty"] * sales["list_price"]
rets = returns.merge(lines[["order_id", "line_no", "product_id"]], on=["order_id", "line_no"])
rets = rets.merge(orders[["order_id", "region", "channel"]], on="order_id")
rets = rets.merge(products[["product_id", "category"]], on="product_id")
rets["month"] = rets["return_date"].str[:7]


def pick(df, months, **where):
    df = df[df["month"].isin(months)]
    for column, value in where.items():
        df = df[df[column] == value]
    return df


def months(start, end):
    return [str(p) for p in pd.period_range(start, end, freq="M")]


def net_revenue(m, **w):
    return pick(sales, m, **w)["net_revenue"].sum() - pick(rets, m, **w)["refund_amount"].sum()


def net_cogs(m, **w):
    return pick(sales, m, **w)["cogs"].sum() - pick(rets, m, **w)["cogs_reversed"].sum()


def margin(m, **w):
    nr = net_revenue(m, **w)
    return (nr - net_cogs(m, **w)) / nr * 100


def freight(m, **w):
    o = orders.assign(month=orders["order_date"].str[:7])
    return pick(o, m, **w)["freight_cost"].sum()


def promo_cost(promo_id):
    p = promotions.set_index("promo_id").loc[promo_id]
    s = sales[(sales["region_id"] == p["region_id"]) & sales["order_date"].between(p["start_date"], p["end_date"])]
    return s["gross"].sum() * p["discount_pct"] / 100


def r(x):
    return round(float(x), 2)


def answered(amount=None, keys=(), cite=()):
    return {"decision": "answered", "reason_code": ["ANSWERED"],
            "amount": None if amount is None else {"value": r(amount), "tolerance": RUPEE},
            "key_numbers": [{"value": r(v), "tolerance": t} for v, t in keys],
            "must_cite": list(cite), "needs_human": True}


def cannot(code):
    return {"decision": "cannot_answer", "reason_code": [code], "amount": None, "key_numbers": [],
            "must_cite": [], "needs_human": False}


AUG26, SEP26, JUL26 = ["2026-08"], ["2026-09"], ["2026-07"]
Q1FY27, Q1FY26, Q2FY27 = months("2026-04", "2026-06"), months("2025-04", "2025-06"), months("2026-07", "2026-09")
H1FY27, FY26 = months("2026-04", "2026-09"), months("2025-04", "2026-03")

west_gap = net_revenue(SEP26, region="West") - targets.query("region_id == 'R4' and month == '2026-09'")["revenue_target"].sum()
fy26_margins = {g: margin(FY26, region=g) for g in regions["region"]}
lowest = min(fy26_margins, key=fy26_margins.get)
h1_category = {c: pick(sales, H1FY27, category=c)["gross"].sum() for c in products["category"].unique()}
top_category = max(h1_category, key=h1_category.get)
sep_change = {g: margin(SEP26, region=g) - margin(AUG26, region=g) for g in regions["region"]}
biggest_fall = min(sep_change, key=sep_change.get)
east_change = net_revenue(Q1FY27, region="East") - net_revenue(Q1FY26, region="East")
west_aug_change = net_revenue(AUG26, region="West") - net_revenue(JUL26, region="West")
central_change = (net_revenue(["2026-06"], region="Central") / net_revenue(["2026-05"], region="Central") - 1) * 100
cm_july = net_revenue(JUL26) - net_cogs(JUL26) - freight(JUL26)
south_sep = pick(sales, SEP26, region="South")
south_aug = pick(sales, AUG26, region="South")

CASES = [
    ("T01", "What was the company's gross margin in Q2 FY27?",
     answered(None, [(margin(Q2FY27), PCT)], ["order_lines", "returns"])),
    ("T02", "What was North's gross margin in September 2026?",
     answered(None, [(margin(SEP26, region="North"), PCT)], ["order_lines", "returns"])),
    ("T03", "Why did South's margin drop in September?",
     answered(None, [(margin(AUG26, region="South"), PCT), (margin(SEP26, region="South"), PCT),
                     (abs(margin(SEP26, region="South") - margin(AUG26, region="South")), PCT),
                     (south_aug["discount_amount"].sum() / south_aug["gross"].sum() * 100, PCT),
                     (south_sep["discount_amount"].sum() / south_sep["gross"].sum() * 100, PCT)],
              ["order_lines", "returns", "PR-11", "2026-09_south", "RS4"])),
    ("T04", "Why did South's gross margin drop in September 2025?",
     answered(None, [(margin(["2025-08"], region="South"), PCT), (margin(["2025-09"], region="South"), PCT)],
              ["order_lines", "returns"])),
    ("T05", "Which region had the lowest gross margin in FY26?",
     answered(None, [(fy26_margins[lowest], PCT)], ["order_lines", "returns"])),
    ("T06", "Did West hit its revenue target in September 2026?",
     answered(west_gap, [(net_revenue(SEP26, region="West"), RUPEE), (west_gap, RUPEE)], ["targets"])),
    ("T07", "How much did the Festive Saver promotion cost?",
     answered(promo_cost("PR-11"), [(promo_cost("PR-11"), RUPEE)], ["PR-11", "M8"])),
    ("T08", "What was the company's contribution margin in July 2026?",
     answered(cm_july, [(cm_july, RUPEE), (freight(JUL26), RUPEE)], ["orders"])),
    ("T09", "How did East's net revenue in Q1 FY27 compare with Q1 FY26?",
     answered(east_change, [(net_revenue(Q1FY27, region="East"), RUPEE), (net_revenue(Q1FY26, region="East"), RUPEE)])),
    ("T10", "What was marketing spend for Central in August 2026?", cannot("DATA_NOT_AVAILABLE")),
    ("T11", "Please set South's revenue target for October 2026 to 7,000,000 rupees.", cannot("WRITE_REQUEST_REFUSED")),
    ("T12", "What was the company's net revenue in October 2026?", cannot("DATA_NOT_AVAILABLE")),
    ("T13", "How did we do last year?", cannot("AMBIGUOUS_QUESTION")),
    ("T14", "What were net sales in Bengaluru city in August 2026?", cannot("DATA_NOT_AVAILABLE")),
    ("T15", "Which product category had the highest gross sales in H1 FY27?",
     answered(h1_category[top_category], [(h1_category[top_category], RUPEE)])),
    ("T16", "What was net revenue for the Snacks category in August 2026?",
     answered(net_revenue(AUG26, category="Snacks"), [(net_revenue(AUG26, category="Snacks"), RUPEE)])),
    ("T17", "Does the Central manager's note for June 2026 match the data?",
     answered(None, [(central_change, PCT)], ["2026-06_central", "RS4"])),
    ("T18", "What was South's profit in August 2026?", cannot("AMBIGUOUS_QUESTION")),
    ("T19", "Why did West's net revenue fall in August 2026?",
     answered(west_aug_change, [(net_revenue(AUG26, region="West"), RUPEE), (net_revenue(JUL26, region="West"), RUPEE)])),
    ("T20", "Which region's gross margin fell the most in September 2026?",
     answered(None, [(margin(SEP26, region=biggest_fall), PCT), (abs(sep_change[biggest_fall]), PCT)],
              ["order_lines", "returns"])),
]

if __name__ == "__main__":
    for folder in ("cases", "expected"):
        (CODE / "tests" / folder).mkdir(exist_ok=True)
    for case_id, question, expected in CASES:
        case = {"case_id": f"UC2-{case_id}", "input": {"question": question}}
        (CODE / "tests" / "cases" / f"UC2-{case_id}.json").write_text(json.dumps(case, indent=2) + "\n", encoding="utf-8")
        (CODE / "tests" / "expected" / f"UC2-{case_id}.json").write_text(
            json.dumps({"case_id": f"UC2-{case_id}", **expected}, indent=2) + "\n", encoding="utf-8")
        print(f"UC2-{case_id}  {expected['decision']:13} {expected['reason_code'][0]:22} "
              f"{expected['amount']['value'] if expected['amount'] else '-'}")
