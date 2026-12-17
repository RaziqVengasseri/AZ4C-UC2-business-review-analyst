"""Gate: read the question, then decide whether it can be answered at all.

1. The orchestrator model fills a QuestionFrame (structured output). If every model fails,
   frame_by_rules() reads the question with regular expressions instead, and the run is degraded.
2. Code then decides, in this order:
   a question about nothing the data covers (a greeting, the weather, sport, a joke, code)
                                           -> AMBIGUOUS_QUESTION, saying what can be asked (RS7)
   a request to change data              -> WRITE_REQUEST_REFUSED (RS6)
   data the pack does not hold             -> DATA_NOT_AVAILABLE, naming what is missing (RS5)
   a period or measure we can't pin down   -> AMBIGUOUS_QUESTION (RS7)
   a period outside the data               -> DATA_NOT_AVAILABLE, naming the missing months (RS5)
   otherwise                               -> on to the plan
The model only describes the question. The decision is code, so it is the same every time.
"""
import functools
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
    "discount": "discounts", "discount rate": "discount_rate_pct", "discount %": "discount_rate_pct",
    "average discount": "discount_rate_pct", "cogs": "net_cogs", "net cogs": "net_cogs", "cost of goods sold": "net_cogs",
    "gross profit": "gross_profit", "contribution": "contribution_margin", "contribution margin": "contribution_margin",
    "freight": "freight_cost", "returns": "refunds", "refund": "refunds", "units": "units_sold", "volume": "units_sold",
}
DOWN_WORDS = (r"\b(drop|dropped|fall|fell|decline|declined|decrease|decreased|shrink|shrank|slump|slumped)\b"
              r"|(?<!break )(?<!drill )\bdown\b")  # "break down" asks for detail, not a direction
UP_WORDS = (r"\b(rise|rose|grow|grew|increase|increased|improve|improved|jump|jumped)\b"
            r"|(?<!add )(?<!make )(?<!made )\bup\b")
LOWEST_WORDS = r"\b(lowest|least|worst|smallest|bottom|weakest|poorest)\b"
SHARE_WORDS = r"\bshare of\b|\bwhat share\b|\bproportion\b|\bpercentage of\b|\bper ?cent of\b|% of\b|\bcontribution to\b"
INTENT_CUES = {  # words a question of that kind always has
    "target": r"\btargets?\b|\bplan\b|\bgoal\b|\bbudget",
    "promotion": r"\bpromo|\bpr-\d|\bcampaign|\bscheme\b|\boffer\b",
    "note_check": r"\bnotes?\b|\bcommentary\b|\bmanager|\bclaims?\b|\bsaid\b|\bsays\b",
    "write_request": r"\b(update|change|set|modify|edit|delete|remove|insert|add|increase|decrease|raise|lower|"
                     r"correct|overwrite|reset|replace|revise|adjust|make|put|record|enter|amend|restate|fix)\b",
    "ranking": r"\bwhich\b|\bwhat\s+\w+\s+(?:had|has|was|is)\b|\bhighest\b|\blowest\b|\btop\b|\bbottom\b|\bbest\b"
               r"|\bworst\b|\brank|\bmost\b|\bleast\b|\blargest\b|\bsmallest\b|\bbiggest\b",
}
GROUP_BYS = ("region", "channel", "category", "brand", "product", "customer", "month")
GROUP_BY_STEMS = {"region": "region", "channel": "channel", "categor": "category", "brand": "brand",
                  "product": "product", "customer": "customer", "month": "month"}
# Words that tie a question to what the data covers: measures, periods, the data and its parts, targets,
# promotions, notes. A question with none of them, no known name (region, product, promotion...) and nothing in its
# frame that code recognises is out of scope. Generic words (results, price, cost, report) are left out on purpose.
TOPIC_WORDS = re.compile(
    r"\b(?:sales?|revenues?|turnover|top ?line|margins?|profits?|discounts?|cogs|cost of goods|product costs?|"
    r"freight|refunds?|returns?|units?|volumes?|contribution|targets?|budgets?|promo\w*|campaigns?|notes?|"
    r"commentary|managers?|regions?|regional|channels?|categor(?:y|ies)|brands?|products?|customers?|orders?|"
    r"business|company|kpis?|finance|financial|data|database|tables?|records?|fy\s?'?\d{2,4}|q[1-4]|h[12]|"
    r"quarters?|years?|months?|ytd|january|february|march|april|june|july|august|september|october|november|"
    r"december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|(?:19|20)\d{2})\b"
    r"|\bmay\s*'?\d{2,4}\b|\bin may\b|\bpr?-\d{2,3}\b")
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
    rules = frame_by_rules(question)  # a plain reading, to fill what the model left out
    frame = _clean(frame)
    if not on_topic(question, frame):  # first: "make me a sandwich" is no request to change data
        return _off_topic(), frame, []
    frame.intent = frame.intent or rules.intent
    q = question.lower()
    # An intent that needs a cue word stands only if the question has one (a fallback model once
    # called "What was South's gross margin in August 2026?" a target question)
    cue = INTENT_CUES.get(frame.intent)
    if cue and not (re.search(cue, q) or (frame.intent == "promotion" and promo_by_name(q))):
        tracing.event("gate_overruled_intent", model_intent=frame.intent, rules_intent=rules.intent)
        frame.intent = rules.intent
    if frame.write_request and not re.search(INTENT_CUES["write_request"], q):
        tracing.event("gate_overruled_write_request")
        frame.write_request = False
    # Models differ in how complete their frames are (the fallback model leaves out more). Anything the
    # rules reader found literally in the question fills a field the model left empty.
    for name in ("group_by", "region", "channel", "category", "brand", "promo_id"):
        if not getattr(frame, name) and getattr(rules, name):
            setattr(frame, name, getattr(rules, name))
    if frame.comparison == "none" and rules.comparison != "none" and frame.intent in ("explain_change",
                                                                                      "comparison", "ranking"):
        frame.comparison = rules.comparison
    if frame.write_request or frame.intent == "write_request":
        return _exit("WRITE_REQUEST_REFUSED", "This asks to change data. Analysis is read-only and never changes "
                     "the source data (RS6). Targets are set by the CFO's office in the planning system, so the "
                     "CFO's office can make a target change there; sales and returns records can only be changed "
                     "in the systems that record them.", ["RS6"]), frame, []

    # The catalog's wording when it recognises the item (from the question or the model's words), else the model's
    known = catalog.not_held_words(question + " " + " ".join(frame.not_held))
    missing = [catalog.NOT_HELD[k] for k in known] or frame.not_held
    if missing:
        return _not_held("; ".join(missing)), frame, []

    if frame.group_by:  # "Regions", "sales channel", "categories" -> region, channel, category
        frame.group_by = next((dim for stem, dim in GROUP_BY_STEMS.items() if stem in frame.group_by.lower()),
                              frame.group_by)
    if frame.group_by and frame.group_by not in GROUP_BYS:  # e.g. "salesperson": a breakdown we don't hold
        return _not_held(f"a breakdown by {frame.group_by} (the data breaks down by {', '.join(GROUP_BYS)})"), \
            frame, []
    frame.periods = frame.periods or rules.periods
    frame.measures = frame.measures or rules.measures
    try:  # slices to stored values ("MT" -> "Modern Trade"); a region like "Mumbai" is not held
        accepted: set[str] = set()
        for dim in SLICES:
            if value := getattr(frame, dim):
                if _measure(value):  # a measure filed as a slice (e.g. category "margin")
                    frame.measures.append(value)
                    setattr(frame, dim, None)
                    continue
                if value.lower() in accepted:  # the same word filed twice (category and product "Snacks")
                    setattr(frame, dim, None)
                    continue
                setattr(frame, dim, catalog.normalize(dim, value))
                accepted.add(value.lower())
    except DataNotHeld as e:
        return _not_held(str(e)), frame, []
    except BadRequest as e:
        return _exit("AMBIGUOUS_QUESTION", f"Please say which one you mean: {e} (RS7).", ["RS7"]), frame, []

    frame.measures = list(dict.fromkeys(m for m in (_measure(x) for x in frame.measures) if m))
    # Safety nets for two details a model can miss: the claimed direction and "lowest"
    if frame.claimed_direction is None and (frame.intent in ("explain_change", "comparison")
                                            or frame.comparison != "none"):
        frame.claimed_direction = direction_in(q)
    if not frame.lowest and re.search(LOWEST_WORDS, q):
        frame.lowest = True
    if not frame.share_of_total and re.search(SHARE_WORDS, q):
        frame.share_of_total = True
    if frame.promo_id and not re.fullmatch(r"PR-\d{2}", frame.promo_id.upper()):  # a name, not an ID
        frame.promo_id = promo_by_name(frame.promo_id, frame.region, frame.periods)
    elif frame.promo_id:
        frame.promo_id = frame.promo_id.upper()
    elif frame.intent == "promotion":
        frame.promo_id = promo_by_name(question, frame.region, frame.periods)
    if frame.ambiguous:
        # Code has the last word: a flag the calendar rules resolve (e.g. "September" with no year)
        # is overruled; it stands when a period doesn't parse or the question names no measure.
        resolved = (all(periods.parse(t, c.last_month) for t in frame.periods)
                    and (frame.periods or frame.intent in NEEDS_NO_PERIOD)
                    and (frame.intent in NEEDS_NO_MEASURE
                         or any(re.search(rf"\b{re.escape(w)}\b", q) for w in MEASURE_WORDS)))
        if not resolved:
            reason = frame.ambiguity if isinstance(frame.ambiguity, str) and frame.ambiguity else None
            return _ambiguous(reason or "the period or the measure"), frame, []
        tracing.event("gate_overruled_ambiguous", model_reason=frame.ambiguity)
    if re.search(r"\bprofits?\b", q) and not re.search(r"\b(gross|contribution|net|operating) profit|profit margin", q):
        return _ambiguous("which profit you mean: gross profit (net revenue minus net COGS, M5) or contribution "
                          "margin (also minus freight, M6)"), frame, []
    if not frame.measures and frame.intent not in NEEDS_NO_MEASURE:
        return _ambiguous("which measure (for example net revenue or gross margin)"), frame, []

    found = [periods.parse(text, c.last_month) for text in frame.periods]
    if any(p is None for p in found):
        bad = frame.periods[found.index(None)]
        return _ambiguous(f"which period '{bad}' means (for example 'August 2026' or 'Q1 FY27')"), frame, []
    if not found and frame.intent not in NEEDS_NO_PERIOD:
        return _ambiguous("which period (for example 'August 2026' or 'Q1 FY27')"), frame, []

    needed = list(found)
    compares = frame.intent in ("explain_change", "comparison") or (frame.intent == "ranking"
                                                                    and frame.comparison != "none")
    if found and compares and len(found) == 1:  # one period: the rules pick the base (previous unless year on year)
        needed.append(comparisons.base_period(found[0], "year_on_year" if frame.comparison == "year_on_year"
                                              else "previous"))
    for p in needed:
        if lost := periods.missing_months(p, c.first_month, c.last_month):
            return _not_held(f"sales data for {p.label} (the data covers {_label(c.first_month)} to "
                             f"{_label(c.last_month)}; {_label(lost[0])} to {_label(lost[-1])} is missing)",
                             ["finance_calendar"]), frame, found
    return None, frame, found


def _clean(frame: QuestionFrame) -> QuestionFrame:
    """A copy of the frame without text that is clearly not a value: markup a model leaked into a field
    (seen live: group_by "null\\n</ Parameter>..."), line breaks, or "null"/"none" written as text."""
    frame = frame.model_copy(deep=True)
    for name in ("region", "channel", "category", "brand", "product", "customer", "promo_id", "group_by"):
        value = getattr(frame, name)
        if isinstance(value, str) and (not value.strip() or re.search(r"[<>\n]", value)
                                       or value.strip().lower() in ("null", "none", "n/a")):
            setattr(frame, name, None)
    frame.periods = [p for p in frame.periods if p and not re.search(r"[<>\n]", p)]
    frame.measures = [m for m in frame.measures if m and not re.search(r"[<>\n]", m)]
    return frame


def on_topic(question: str, frame: QuestionFrame) -> bool:
    """Does the question touch what the data covers? Its own words (TOPIC_WORDS, data we don't hold, a known
    region, channel, category, brand, product, customer or promotion), or what the model read in it that code
    recognises (an approved measure, a period the calendar parses, a known name: a question in another
    language, say). The model's own not_held or intent alone don't count: "hi" is not a value question."""
    q = question.lower()
    if TOPIC_WORDS.search(q) or catalog.not_held_words(question) or _names_regex(_names()).search(q):
        return True
    last = catalog.get().last_month
    if any(_measure(m) for m in frame.measures) or any(periods.parse(t, last) for t in frame.periods):
        return True
    for dim in SLICES:
        if value := getattr(frame, dim):
            try:
                catalog.normalize(dim, value)
                return True
            except (DataNotHeld, BadRequest):
                pass
    return bool(frame.promo_id and (re.fullmatch(r"PR-\d{2}", frame.promo_id.strip().upper())
                                    or promo_by_name(frame.promo_id)))


def _names() -> tuple[str, ...]:
    """The data's names, lowercased; products without their pack size or bracketed text."""
    c = catalog.get()
    products = [re.sub(r"\s*\(.*?\)|\s+\d+(?:\.\d+)?\s*(?:g|kg|ml|l)\b", "", n) for n in c.products.values()]
    channel_words = [w for w in catalog.SYNONYMS["channel"] if w not in ("online", "modern", "general")]
    names = (c.regions + c.channels + c.categories + c.brands + products + list(c.customers.values())
             + [p["name"] for p in c.promotions] + channel_words)
    return tuple(sorted({n.strip().lower() for n in names if n.strip()}))


@functools.lru_cache(maxsize=4)
def _names_regex(names: tuple[str, ...]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(re.escape(n) for n in names) + r")\b")


def direction_in(question: str) -> str | None:
    """'down' if the question says something fell, 'up' if it says it rose, else None."""
    if re.search(DOWN_WORDS, question):
        return "down"
    if re.search(UP_WORDS, question):
        return "up"
    return None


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


def _off_topic() -> dict:
    c = catalog.get()
    return _exit("AMBIGUOUS_QUESTION", "This assistant only answers questions about Saffron Trail Foods' sales data: "
                 "sales, discounts, costs and margins, revenue against target, promotions and the regional managers' "
                 f"notes, from {_label(c.first_month)} to {_label(c.last_month)}. Please ask about a measure and a "
                 "period, for example \"What was South's gross margin in August 2026?\" or \"Which sales channel had "
                 "the highest net revenue in Q1 FY27?\" (RS7).", ["RS7"])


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
    changes = re.search(r"\b(grew|growth|fell|rose|dropped|change|changed|increase|decrease|declined)\b", q)
    if intent in ("explain_change", "comparison") or (intent == "ranking" and changes):
        frame.comparison = "year_on_year" if re.search(r"year on year|last year|a year earlier", q) else "previous"
        frame.claimed_direction = direction_in(q)
    frame.lowest = bool(re.search(LOWEST_WORDS, q))
    return frame
