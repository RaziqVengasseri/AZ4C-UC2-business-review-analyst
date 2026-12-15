"""Gate: read the question, then decide whether it can be answered at all.

1. The orchestrator model fills a QuestionFrame (structured output). If every model fails,
   frame_by_rules() reads the question with regular expressions instead, and the run is degraded.
2. Code then decides, in this order:
   a request to change data              -> WRITE_REQUEST_REFUSED (RS6)
   data the pack does not hold             -> DATA_NOT_AVAILABLE, naming what is missing (RS5)
   a period or measure we can't pin down   -> AMBIGUOUS_QUESTION (RS7)
   a period outside the data               -> DATA_NOT_AVAILABLE, naming the missing months (RS5)
   otherwise                               -> on to the plan
The model only describes the question. The decision is code, so it is the same every time.
"""
import re

from langchain_core.messages import HumanMessage, SystemMessage

from . import catalog, comparisons, llm, metrics, periods, prompts, tracing
from .errors import BadRequest, DataNotHeld
from .schemas import QuestionFrame

# Words people use for the approved measures
MEASURE_WORDS = {
    "revenue": "net_revenue", "net revenue": "net_revenue", "sales": "net_revenue", "net sales": "net_revenue",
    "turnover": "net_revenue", "margin": "gross_margin_pct", "gross margin": "gross_margin_pct",
    "gross margin %": "gross_margin_pct", "gross_margin": "gross_margin_pct", "gross sales": "gross_sales",
    "discount": "discounts", "cogs": "net_cogs", "net cogs": "net_cogs", "cost of goods sold": "net_cogs",
    "gross profit": "gross_profit", "contribution": "contribution_margin", "contribution margin": "contribution_margin",
    "freight": "freight_cost", "returns": "refunds", "refund": "refunds", "units": "units_sold", "volume": "units_sold",
}
NEEDS_NO_PERIOD = {"promotion"}  # a named promotion has its own dates
NEEDS_NO_MEASURE = {"target", "promotion", "note_check", "write_request"}
SLICES = ("region", "channel", "category", "brand", "product", "customer")


def read_question(question: str) -> tuple[QuestionFrame, str]:
    """The frame, and who made it: 'model' or 'rules' (when every model failed)."""
    try:
        c = catalog.get()
        system = prompts.GATE.format(first_month=c.first_month, last_month=c.last_month,
                                     regions=", ".join(c.regions), channels=", ".join(c.channels),
                                     promotions="; ".join(c.summary()["promotions"]),
                                     not_held="; ".join(catalog.NOT_HELD.values()))
        model = llm.chat("orchestrator", lambda m: m.with_structured_output(QuestionFrame))
        frame = model.invoke([SystemMessage(system), HumanMessage(f"Question: {question}")],
                             config={"metadata": {"node": "gate"}})
        return frame, "model"
    except Exception as e:  # every model failed: read it with rules instead
        tracing.event("gate_model_failed", error=f"{type(e).__name__}: {str(e)[:200]}")
        return frame_by_rules(question), "rules"


def decide(question: str, frame: QuestionFrame) -> tuple[dict | None, QuestionFrame, list[periods.Period]]:
    """(early exit or None, the cleaned frame, its periods). An early exit is
    {"reason_code", "message", "citations"}."""
    c = catalog.get()
    if frame.write_request or frame.intent == "write_request":
        return _exit("WRITE_REQUEST_REFUSED", "This asks to change data. Analysis is read-only and never changes "
                     "the source data (RS6). Targets are set by the CFO's office in the planning system: the CFO's "
                     "office can make this change there.", ["RS6"]), frame, []

    missing = list(dict.fromkeys(frame.not_held + [catalog.NOT_HELD[k] for k in catalog.not_held_words(question)]))
    if missing:
        return _not_held("; ".join(missing)), frame, []

    frame = frame.model_copy()
    try:  # slices to stored values ("MT" -> "Modern Trade"); a region like "Mumbai" is not held
        for dim in SLICES:
            if value := getattr(frame, dim):
                setattr(frame, dim, catalog.normalize(dim, value))
    except DataNotHeld as e:
        return _not_held(str(e)), frame, []
    except BadRequest as e:
        return _exit("AMBIGUOUS_QUESTION", f"Please say which one you mean: {e} (RS7).", ["RS7"]), frame, []

    frame.measures = [m for m in (_measure(x) for x in frame.measures) if m]
    if frame.promo_id and not re.fullmatch(r"PR-\d{2}", frame.promo_id.upper()):  # a name, not an ID
        frame.promo_id = promo_by_name(frame.promo_id, frame.region, frame.periods)
    elif frame.promo_id:
        frame.promo_id = frame.promo_id.upper()
    elif frame.intent == "promotion":
        frame.promo_id = promo_by_name(question, frame.region, frame.periods)
    if frame.ambiguous:
        return _ambiguous(frame.ambiguity or "the period or the measure"), frame, []
    if not frame.measures and frame.intent not in NEEDS_NO_MEASURE:
        return _ambiguous("which measure (for example net revenue or gross margin)"), frame, []

    found = [periods.parse(text, c.last_month) for text in frame.periods]
    if any(p is None for p in found):
        bad = frame.periods[found.index(None)]
        return _ambiguous(f"which period '{bad}' means (for example 'August 2026' or 'Q1 FY27')"), frame, []
    if not found and frame.intent not in NEEDS_NO_PERIOD:
        return _ambiguous("which period (for example 'August 2026' or 'Q1 FY27')"), frame, []

    needed = list(found)
    if found and frame.comparison in ("previous", "year_on_year"):
        needed.append(comparisons.base_period(found[0], frame.comparison))
    for p in needed:
        if lost := periods.missing_months(p, c.first_month, c.last_month):
            return _not_held(f"sales data for {p.label} (the data covers {_label(c.first_month)} to "
                             f"{_label(c.last_month)}; {_label(lost[0])} to {_label(lost[-1])} is missing)",
                             ["finance_calendar"]), frame, found
    return None, frame, found


def promo_by_name(text: str, region: str | None = None, period_texts: list[str] | None = None) -> str | None:
    """A promotion ID from its name ("Festive Saver" -> PR-11). Names can repeat (Diwali Dhamaka ran in
    North and West): the region or a year in the question picks one; otherwise None."""
    t = text.lower()
    found = [p for p in catalog.get().promotions if p["name"].lower() in t]
    if region:
        found = [p for p in found if p["region"] == region] or found
    years = {y for x in (period_texts or []) + [t] for y in re.findall(r"20\d{2}", x)}
    if len(found) > 1 and years:
        found = [p for p in found if p["start_date"][:4] in years] or found
    return found[0]["promo_id"] if len(found) == 1 else None


def _measure(word: str) -> str | None:
    w = word.strip().lower().replace("_", " ") if word else ""
    if word in metrics.MEASURES:
        return word
    return MEASURE_WORDS.get(w) or MEASURE_WORDS.get(w.rstrip("s"))


def _label(month: str) -> str:
    return periods.month_period(int(month[:4]), int(month[5:])).label


def _exit(code: str, message: str, citations: list[str]) -> dict:
    return {"reason_code": code, "message": message, "citations": citations}


def _not_held(what: str, extra: list[str] | None = None) -> dict:
    return _exit("DATA_NOT_AVAILABLE", f"This can't be answered from the data: it needs {what}. We don't estimate, "
                 "extrapolate or use a proxy for missing data (RS5).", ["RS5"] + (extra or []))


def _ambiguous(what: str) -> dict:
    return _exit("AMBIGUOUS_QUESTION", f"Please clarify {what}. A question must tie to a specific period in the "
                 "finance calendar and to an approved measure before we answer it (RS7).", ["RS7", "finance_calendar"])


# ---------------------------------------------------------------- the rules reader (fallback)

_PERIOD_PATTERNS = [
    r"\b(?:q[1-4]\s*(?:of\s*)?fy\s*'?\d{2,4}|fy\s*'?\d{2,4}\s*q[1-4])\b",
    r"\bh[12]\s*fy\s*'?\d{2,4}\b",
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
    r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s*,?\s*'?(?:\d{4}|\d{2})\b",
    r"\bfy\s*'?\d{2,4}\b",
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b",
    r"\bq[1-4]\b",
]


def frame_by_rules(question: str) -> QuestionFrame:
    """A plain reading of the question with regular expressions, used when no model answers."""
    q = question.lower()
    c = catalog.get()
    found_periods: list[str] = []
    rest = q
    for pattern in _PERIOD_PATTERNS:
        for m in re.finditer(pattern, rest):
            found_periods.append(m.group(0))
        rest = re.sub(pattern, " ", rest)
    measures = [m for word, m in sorted(MEASURE_WORDS.items(), key=lambda kv: -len(kv[0]))
                if re.search(rf"\b{re.escape(word)}\b", q)]
    intent = ("write_request" if re.search(r"^(please\s+)?(update|change|set|modify|edit|delete|remove|insert|add|"
                                           r"increase|decrease|raise|lower|correct|overwrite|reset)\b|\b(can|could|"
                                           r"would) you (please )?(update|change|set|modify|delete|correct)\b", q)
              else "explain_change" if re.search(r"\bwhy\b|\bexplain\b|\bwhat drove\b|\breason", q)
              else "target" if "target" in q
              else "promotion" if re.search(r"\bpromo(tion)?s?\b|\bpr-\d+", q)
              else "note_check" if re.search(r"\bnote\b|\bcommentary\b", q)
              else "ranking" if re.search(r"\bwhich\b|\bhighest\b|\blowest\b|\btop\b|\bbest\b|\bworst\b|\brank", q)
              else "comparison" if re.search(r"\bcompare|\bversus\b|\bvs\b|\byear on year\b|\bchange", q)
              else "value")
    frame = QuestionFrame(intent=intent, measures=list(dict.fromkeys(measures)), periods=found_periods)
    frame.write_request = intent == "write_request"
    for dim, values in (("region", c.regions), ("channel", c.channels), ("category", c.categories),
                        ("brand", c.brands)):
        for value in values:
            if re.search(rf"\b{re.escape(value.lower())}\b", q):
                setattr(frame, dim, value)
    if m := re.search(r"\bpr-\d{2}\b", q):
        frame.promo_id = m.group(0).upper()
    else:
        frame.promo_id = promo_by_name(q, frame.region, found_periods)
    if len(found_periods) >= 2 and frame.comparison != "year_on_year":
        frame.comparison = "explicit"
    if m := re.search(r"\b(?:which|what|top|best|worst)\s+(?:\w+\s+)?(region|channel|category|brand|product|"
                      r"customer|month)", q):
        frame.group_by = m.group(1)
    if intent in ("explain_change", "comparison"):
        frame.comparison = "year_on_year" if re.search(r"year on year|last year|a year earlier", q) else "previous"
        if re.search(r"\b(drop|dropped|fall|fell|decline|declined|decrease|decreased|down)\b", q):
            frame.claimed_direction = "down"
        elif re.search(r"\b(rise|rose|grow|grew|increase|increased|up)\b", q):
            frame.claimed_direction = "up"
    return frame
