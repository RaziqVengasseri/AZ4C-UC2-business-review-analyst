"""What the data pack holds, and what it doesn't (RS5), read from the data itself.

get() loads the lists once per run: regions, channels, categories, brands, products, customers,
promotions, and the first and last month with sales. normalize() turns what a person or a model
wrote ("modern trade", "MT", "south region") into the exact value stored in the tables.
"""
import re
from dataclasses import dataclass

from . import db
from .errors import BadRequest, DataNotHeld

# What we do not hold, worded so the answer can name what is missing (RS5).
NOT_HELD = {
    "salesperson": "sales by salesperson or sales representative (the tables have no salesperson field)",
    "marketing spend": "marketing or advertising spend (not in the data)",
    "location below region": "sales by city, state or store (the data has five regions only)",
    "forecast": "forecasts or projections (the data holds actuals only; RS5 forbids estimating)",
    "inventory": "stock or inventory levels (not in the data)",
    "competitors": "competitor sales or market share (not in the data)",
    "operating costs": "overheads, salaries and other operating costs, so no net profit or EBITDA",
    "freight by product": "freight cost by product, category or brand (freight is recorded per order)",
}

# Words that point at data we do not hold: a safety net next to the model's own judgement.
NOT_HELD_WORDS = {
    "salesperson": r"\bsales ?(person|persons|people|rep|reps|representatives?|executives?|man|men)\b"
                   r"|\bsalesmen\b|\baccount managers?\b",
    "marketing spend": r"\bmarketing (spend|budget|costs?|expenses?)\b|\bspen[dt] on marketing\b"
                       r"|\badvertis(ing|ement)|\bad spend\b|\bmedia spend\b",
    "location below region": r"\b(city|cities|state-wise|by state|per state|district|pin ?code|by store|"
                             r"per store|store-level)\b"
                             r"|\b(which|what|each|every|per|by|top|all|other|individual) (states?|stores?)\b",
    "forecast": r"\bforecast|\bprojection|\bpredict",
    "inventory": r"\binventory\b|\bstock levels?\b|\bwarehouse stock\b",
    "competitors": r"\bcompetitors?'? (sales|revenue|share)|\bmarket share\b",
    "operating costs": r"\bnet profit\b|\bebitda\b|\boperating (profit|costs?|expenses)\b|\boverheads?\b"
                       r"|\bsalar(y|ies)\b|\bheadcount\b",
}

SYNONYMS = {
    "channel": {"ecommerce": "E-commerce", "e commerce": "E-commerce", "online": "E-commerce",
                "mt": "Modern Trade", "modern": "Modern Trade", "gt": "General Trade", "general": "General Trade"},
}


@dataclass
class Catalog:
    first_month: str
    last_month: str
    regions: list[str]
    channels: list[str]
    categories: list[str]
    brands: list[str]
    products: dict[str, str]  # product_id -> name
    customers: dict[str, str]  # customer_id -> name
    promotions: list[dict]

    def summary(self) -> dict:
        """A short description for prompts (no product or customer lists: too long)."""
        return {
            "data_months": f"{self.first_month} to {self.last_month}",
            "regions": self.regions,
            "channels": self.channels,
            "categories": self.categories,
            "brands": self.brands,
            "products": f"{len(self.products)} products, IDs like P-101 (find them with the find_product tool)",
            "customers": f"{len(self.customers)} customers, IDs like C-1001",
            "promotions": [f"{p['promo_id']} {p['name']} ({p['region']}, {p['start_date']} to {p['end_date']}, "
                           f"{p['discount_pct']:g}%)" for p in self.promotions],
            "not_held": list(NOT_HELD.values()),
        }


_current: Catalog | None = None


def load() -> Catalog:
    """Read the lists from the database (a handful of small queries)."""
    def q(sql):
        return db.query(sql, purpose="catalog")

    months = q("SELECT MIN(substr(order_date, 1, 7)) AS first, MAX(substr(order_date, 1, 7)) AS last FROM orders")[0]
    return Catalog(
        first_month=months["first"],
        last_month=months["last"],
        regions=[r["name"] for r in q("SELECT name FROM regions ORDER BY region_id")],
        channels=[r["channel"] for r in q("SELECT DISTINCT channel FROM customers ORDER BY channel")],
        categories=[r["category"] for r in q("SELECT DISTINCT category FROM products ORDER BY category")],
        brands=[r["brand"] for r in q("SELECT DISTINCT brand FROM products ORDER BY brand")],
        products={r["product_id"]: r["name"] for r in q("SELECT product_id, name FROM products ORDER BY product_id")},
        customers={r["customer_id"]: r["name"] for r in q("SELECT customer_id, name FROM customers ORDER BY customer_id")},
        promotions=q("SELECT pr.promo_id, pr.name, g.name AS region, pr.start_date, pr.end_date, pr.discount_pct "
                     "FROM promotions pr JOIN regions g ON g.region_id = pr.region_id ORDER BY pr.promo_id"),
    )


def get() -> Catalog:
    """The catalog for this run, loaded on first use."""
    global _current
    if _current is None:
        _current = load()
    return _current


def reset() -> None:
    """Forget the catalog, so the next run reloads it (and lists those queries as its own)."""
    global _current
    _current = None


def _simple(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", " ", str(text).lower())
    return re.sub(r"\b(region|channel|category|brand|zone)\b", "", text).strip()


def normalize(dim: str, value: str) -> str:
    """The stored value for what someone wrote, or DataNotHeld naming what the data does hold."""
    c = get()
    if dim == "product":
        return _find(value, c.products, "product")
    if dim == "customer":
        return _find(value, c.customers, "customer")
    if dim == "month":
        return value
    options = {"region": c.regions, "channel": c.channels, "category": c.categories, "brand": c.brands}.get(dim)
    if options is None:
        raise BadRequest(f"unknown dimension {dim!r}")
    key = _simple(value)
    for option in options:
        if key in (_simple(option), _simple(option).rstrip("s")) or key.rstrip("s") == _simple(option):
            return option
    if key in SYNONYMS.get(dim, {}):
        return SYNONYMS[dim][key]
    raise DataNotHeld(f"{dim} {value!r}: the data holds {', '.join(options)}")


def _find(value: str, names: dict[str, str], what: str) -> str:
    """An ID from an ID or a (part of a) name."""
    if value.upper() in names:
        return value.upper()
    key = _simple(value)
    exact = [i for i, name in names.items() if _simple(name) == key]
    partial = [i for i, name in names.items() if key and key in _simple(name)]
    found = exact or partial
    if len(found) == 1:
        return found[0]
    if found:
        raise BadRequest(f"{value!r} matches several {what}s: " + ", ".join(f"{i} {names[i]}" for i in found[:10]))
    raise DataNotHeld(f"{what} {value!r} (not in the {what} list)")


def not_held_words(question: str) -> list[str]:
    """Which NOT_HELD items the question's words point at (a hint for the gate)."""
    q = question.lower()
    return [item for item, pattern in NOT_HELD_WORDS.items() if re.search(pattern, q)]
