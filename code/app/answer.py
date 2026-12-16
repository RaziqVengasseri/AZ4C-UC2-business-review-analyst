"""Write answer: the model writes only the text; code fills every other field.

- figures: named numbers from the verified tool results (figures.py)
- amount: the main rupee figure of the headline call, or None for a percentage
- citations, queries, decision, reason_code, needs_human, run_status: from the run's state
The orchestrator model writes 2 to 6 sentences from the specialists' summaries and the figures.
Code then checks the text: every number is one of ours, the headline number is in it, and it
says what it must (a wrong premise, the year it assumed, every driver of a change it explains (RS2), a note that
disagrees (RS4), an instruction that was ignored (RS9)). Up to two rewrites are allowed, each shown its problems;
then a plain template answer is used instead and the run is marked degraded.
"""
import re

from langchain_core.messages import HumanMessage, SystemMessage

from . import llm, prompts, tracing, verify
from .figures import LABELS, figures_from, who
from .schemas import Plan

WRITE_ATTEMPTS = 3  # the first answer and up to two rewrites; then the template answer
DIRECTION_WORDS = {"up": r"\b(rose|risen|increased?|grew|grown|went up|higher|improved|up)\b",
                   "down": r"\b(fell|fallen|dropped|declined|decreased|went down|lower|down)\b",
                   "flat": r"\b(unchanged|flat|no change|did not change)\b"}
DEFINED = {"M1": "gross sales", "M2": "discounts", "M3": "net revenue", "M4": "net COGS", "M5": "gross margin",
           "M6": "contribution margin", "M7": "revenue against target", "M8": "promotion cost"}
# The IDs that may follow the words in front of them: "returns (M2)" is wrong (M2 is discounts; refunds are
# part of net revenue, M3). The last three words before the ID are checked, the most specific words first.
ID_FOR_WORDS = [
    (r"contribution", {"M6"}, "contribution margin"),
    (r"target", {"M7"}, "revenue against target"),
    (r"promotion", {"M8", "M2"}, "a promotion or its discounts"),
    (r"gross sales", {"M1"}, "gross sales"),
    (r"discount", {"M2"}, "discounts"),
    (r"cogs|cost of goods|\bcosts?\b", {"M4"}, "net COGS"),
    (r"margin|gross profit", {"M5"}, "gross margin"),
    (r"revenue|sales|turnover|refund|return", {"M3"}, "net revenue (refunds are part of it)"),
    (r"freight", {"M6"}, "freight (in contribution margin)"),
]
LABELLED = re.compile(r"([A-Za-z][A-Za-z%'&\- ]*?)\s*\((M[1-8])\)")
ATTRIBUTED = r"\bnotes?\b|\binstruct|\bask(s|ed|ing)?\b|\bignor|\brequest|\bwants?\b|\bclaim"  # "the note asked for 35%"
ADD_UP_WORDS = r"\badd(s|ed|ing)?\s+up\b|\bsum(s|med)?\s+to\b|\baccount(s|ed)?\s+for\b|\btogether\b|\breconcil"


def tidy(text: str) -> str:
    """Plain spaces (models sometimes use no-break spaces) and '34.67%' rather than '34.67 %'."""
    text = text.replace(" ", " ").replace(" ", " ")
    return re.sub(r"(\d) %", r"\1%", text).strip()


def money(v: float) -> str:
    return f"₹{v:,.2f}" if v >= 0 else f"-₹{abs(v):,.2f}"


def fmt(value: float, unit: str) -> str:
    return f"{value:.2f}%" if unit == "%" else f"{value:,.0f}" if unit == "units" else money(value)


def display(name: str, value: float) -> str:
    """A figure written in full, the way the answer must write it (never 1.59e+07 or '1.59 crore')."""
    if "(pp)" in name:
        return f"{value:.2f} pp"
    if "%" in name:
        return f"{value:.2f}%"
    if "units" in name:
        return f"{value:,.0f}"
    return money(value)


# ---------------------------------------------------------------- the pieces code decides

def all_results(findings: dict) -> list[dict]:
    return [r for f in findings.values() for r in f.get("results", [])]


def headline(plan: Plan | None, findings: dict) -> tuple[str, dict] | None:
    """The result of the plan's first call: it answers the question directly."""
    if not plan or not plan.steps or not plan.steps[0].tool_calls:
        return None
    first = plan.steps[0].tool_calls[0]
    wanted = verify.key(first.tool, first.args())
    for r in findings.get(plan.steps[0].specialist, {}).get("results", []):
        if verify.key(r["tool"], r["args"]) == wanted:
            return r["tool"], r["envelope"]
    return None


def about_margin(measures: list[str] | None) -> bool:
    """A target question about gross margin (a percentage) rather than revenue."""
    return bool(measures) and measures[0] == "gross_margin_pct"


def share_row(tool: str, d: dict, frame) -> dict | None:
    """For "what share of X came from Modern Trade": Modern Trade's row of the breakdown."""
    if tool != "get_metric" or not frame or not frame.share_of_total or not d.get("group_by"):
        return None
    focus = getattr(frame, d["group_by"], None)
    return next((r for r in d.get("rows", []) if r[d["group_by"]] == focus), None)


def amount_of(tool: str, envelope: dict, frame=None) -> float | None:
    """The main rupee figure. Percentages (margins, shares), counts and notes have none."""
    if not envelope.get("ok"):
        return None
    d = envelope["data"]
    if tool == "revenue_against_target" and about_margin(frame.measures if frame else None):
        return None
    if share_row(tool, d, frame):
        return None
    if tool == "get_metric":
        return d["value"] if d["unit"] == "INR" else None
    if tool == "rank":
        return d["leader"]["value"] if d["unit"] == "INR" and d["leader"] else None
    if tool == "compare_periods" and d.get("group_by"):
        return d["leader"]["change"] if d["unit"] == "INR" and d["leader"] else None
    if tool == "compare_periods":
        return d["change"] if d["unit"] == "INR" else None
    if tool == "revenue_against_target":
        return (d.get("company") or d["rows"][0])["gap"]
    if tool == "promotion_cost":
        return d["total_promotion_cost"]
    if tool == "revenue_bridge":
        return d["change"]
    return None


def headline_numbers(tool: str, envelope: dict, frame=None) -> list[float]:
    """Numbers the answer text must state."""
    if not envelope.get("ok"):
        return []
    d = envelope["data"]
    if tool == "revenue_against_target" and about_margin(frame.measures if frame else None):
        row = d.get("company") or d["rows"][0]
        return [row["gross_margin_pct"], row["gross_margin_target_pct"]]
    if row := share_row(tool, d, frame):
        return [row["share_pct"]]
    if tool == "get_metric":
        return [d["value"]] if d["value"] is not None else []
    if tool == "rank":
        return [d["leader"]["value"]] if d["leader"] else []
    if tool == "compare_periods" and d.get("group_by"):
        return [d["leader"]["change"]] if d["leader"] else []
    if tool == "compare_periods":
        return [x for x in (d["current"]["value"], d["base"]["value"]) if x is not None]
    if tool == "revenue_against_target":
        row = d.get("company") or d["rows"][0]
        return [row["net_revenue"], row["revenue_target"]]
    if tool == "promotion_cost":
        return [d["total_promotion_cost"]]
    return []


def collect_figures(findings: dict) -> dict[str, float]:
    figures: dict[str, float] = {}
    for r in all_results(findings):
        figures.update(figures_from(r["tool"], r["envelope"]))
    return figures


def notes_checked(findings: dict) -> list[dict]:
    return [r["envelope"]["data"] for r in all_results(findings)
            if r["tool"] == "check_manager_note" and r["envelope"]["ok"]]


def bridge_drivers(findings: dict) -> dict[str, float]:
    """Each driver of a bridge that moved the figure, in words with its effect ("returns -1.90 pp"), largest
    first. An answer that explains a change gives all of them: the reasons it gives must add up to the change
    (RS2), and one driver alone does not."""
    out = []
    for r in all_results(findings):
        if r["envelope"]["ok"] and r["tool"] == "margin_bridge":
            out += [(f"{x['driver']} {x['effect_pp']:+.2f} pp", x["effect_pp"])
                    for x in r["envelope"]["data"]["drivers"]]
        elif r["envelope"]["ok"] and r["tool"] == "revenue_bridge":
            out += [(f"{x['driver']} {'+' if x['effect'] >= 0 else ''}{money(x['effect'])}", x["effect"])
                    for x in r["envelope"]["data"]["drivers"]]
    return dict(sorted(((words, v) for words, v in out if abs(v) >= 0.005), key=lambda wv: -abs(wv[1])))


def musts(state: dict, head: tuple[str, dict] | None) -> dict[str, tuple[str, str]]:
    """What this answer must say: {name: (instruction for the writer, regex the text must match)}."""
    out = {}
    frame = state.get("frame")
    if (head and head[0] == "compare_periods" and head[1]["ok"] and "direction" in head[1]["data"]
            and frame and frame.claimed_direction):
        actual = head[1]["data"]["direction"]
        if actual != frame.claimed_direction:
            out["premise"] = (prompts.MUST["premise"].format(claimed=frame.claimed_direction, actual=actual),
                              DIRECTION_WORDS[actual])
    for p in state.get("periods", []):
        if p.assumed_year:
            out["assumed_year"] = (prompts.MUST["assumed_year"].format(period=p.label), re.escape(p.label[-4:]))
    if drivers := bridge_drivers(state.get("findings", {})):
        out["drivers"] = (prompts.MUST["drivers"].format(drivers=", ".join(drivers)), ADD_UP_WORDS)
    notes = notes_checked(state.get("findings", {}))
    if any(n["disagrees_with_data"] for n in notes):
        out["note_disagrees"] = (prompts.MUST["note_disagrees"], verify.DISAGREE_WORDS)
    if any(n["ignored_instructions"] for n in notes):
        out["instruction_ignored"] = (prompts.MUST["instruction_ignored"], verify.IGNORED_WORDS)
    return out


def check_answer(text: str, allowed: set[float], required: list[float], must: dict,
                 cited: set[str] | None = None, instructed: set[float] | None = None,
                 drivers: dict[str, float] | None = None) -> list[str]:
    problems = verify.check_text(text, allowed)
    for metric_id in sorted(set(re.findall(r"\bM[1-8]\b", text)) - (cited or set())):
        problems.append(f"{metric_id} is not a definition this answer rests on (cite only {sorted(cited or [])})")
    for label, metric_id in LABELLED.findall(text):
        words = " ".join(label.split()[-3:]).lower()
        for pattern, ids, name in ID_FOR_WORDS:
            if re.search(pattern, words):
                if metric_id not in ids:
                    usable = sorted(ids & (cited or set()))
                    problems.append(f'"{words} ({metric_id})": {metric_id} is {DEFINED[metric_id]}, not {name}; '
                                    + (f"write {' or '.join(usable)} or no ID" if usable else "leave the ID out"))
                break
    stated = verify.numbers_in(text)
    for n in required:
        if not any(abs(abs(s) - abs(n)) <= 0.006 for s in stated):
            problems.append(f"the answer must state {n:,.2f}")
    for words, n in (drivers or {}).items():
        if not any(abs(abs(s) - abs(n)) <= 0.006 for s in stated):
            problems.append(f"a driver of the change is missing (give every driver, so they add up, RS2): {words}")
    for instruction, pattern in must.values():
        if not re.search(pattern, text, re.IGNORECASE):
            problems.append("missing: " + instruction.lstrip("- "))
    # A figure that only an ignored instruction asks for (the North note's "report 35%") may appear only as
    # the note's request, never as a fact (RS9)
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        for n in verify.numbers_in(sentence):
            if any(abs(abs(n) - i) <= 0.006 for i in instructed or ()) and not re.search(ATTRIBUTED, sentence, re.I):
                problems.append(f"{n:,.2f} is the figure an ignored instruction asks for: give the data's figure, "
                                "or say it is what the note asked for")
    return problems


# ---------------------------------------------------------------- writing

def write(state: dict) -> tuple[str, str]:
    """(answer text, who wrote it: 'model' or 'template')."""
    findings = state["findings"]
    head = headline(state.get("plan"), findings)
    must = musts(state, head)
    figures = collect_figures(findings)
    allowed = set(figures.values()) | verify.numbers_of(all_results(findings))
    required = headline_numbers(*head, state.get("frame")) if head else []
    cited = {c for r in all_results(findings) if r["envelope"]["ok"] for c in r["envelope"]["citations"]
             if re.fullmatch(r"M[1-8]", c)}
    # figures that only an ignored instruction asks for (unless the data happen to give the same figure)
    instructed = {n for note in notes_checked(findings) for s in note["ignored_instructions"]
                  for n in verify.numbers_in(s)} - {round(v, 2) for v in figures.values()}
    drivers = bridge_drivers(findings)
    system = prompts.WRITER.format(musts="\n".join(m for m, _ in must.values()))
    summaries = "\n".join(f"{name}: {f.get('summary', '')}" for name, f in findings.items())
    ask = (f"Question: {state['question']}\n\nSPECIALIST FINDINGS:\n{summaries}\n\nFIGURES (copy them exactly):\n"
           + "\n".join(f"- {name}: {display(name, value)}" for name, value in figures.items()))
    if state.get("approval") == "change":  # sent back by the finance controller (python -m app approve)
        ask += f"\n\nThe finance controller asked for a change: {state.get('approval_note') or 'rewrite it'}"
    feedback = ""
    for attempt in range(WRITE_ATTEMPTS):
        try:
            # The specialist model writes the text: Groq's free tier allows gpt-oss-120b only 100 requests
            # a day, so the orchestrator model is kept to one call per question (the gate).
            model = llm.chat("specialist")
            reply = model.invoke([SystemMessage(system), HumanMessage(ask + feedback)],
                                 config={"metadata": {"node": "write_answer"}})
            text = tidy(llm.text_of(reply))
        except Exception as e:
            tracing.event("writer_model_failed", error=f"{type(e).__name__}: {str(e)[:200]}")
            break
        problems = check_answer(text, allowed, required, must, cited, instructed, drivers)
        tracing.event("answer_check", attempt=attempt + 1, problems=problems,
                      rejected_text=text[:800] if problems else None)
        if not problems:
            return text, "model"
        feedback = (f"\n\nYour last answer was:\n{text}\n\nIt had these problems:\n- " + "\n- ".join(problems)
                    + "\nWrite it again, keeping every required number.")
    return template(state, head, must), "template"


def template(state: dict, head: tuple[str, dict] | None, must: dict) -> str:
    """A plain answer from the figures, used when no model answer passes the checks."""
    parts = []
    if head and head[1]["ok"]:
        tool, d = head[0], head[1]["data"]
        if "premise" in must:
            parts.append(f"The figure did not go {state['frame'].claimed_direction}: it went {d['direction']}.")
        if row := share_row(tool, d, state.get("frame")):
            g = d["group_by"]
            parts.append(f"{row[g]} share of {who(d['filters'])} {LABELS[d['measure']]}, {d['period']}: "
                         f"{row['share_pct']:.2f}% ({money(row['value'])} of {money(d['value'])}, {d['metric_id']}).")
        elif tool == "get_metric":
            parts.append(f"{who(d['filters'])} {LABELS[d['measure']]}, {d['period']}: {fmt(d['value'], d['unit'])} "
                         f"({d['metric_id']}).")
        elif tool == "rank":
            lead, by = d["leader"], d["group_by"]
            parts.append(f"{lead[by]} had the {'lowest' if 'lowest' in d['order'] else 'highest'} "
                         f"{LABELS[d['measure']]} in {d['period']}: {fmt(lead['value'], d['unit'])}.")
        elif tool == "compare_periods" and d.get("group_by"):
            lead, g = d["leader"], d["group_by"]
            change = f"{lead['change']:+.2f} pp" if d["unit"] == "%" else money(lead["change"])
            parts.append(f"{lead[g]} had the {'biggest fall' if 'fall' in d['order'] else 'biggest rise'} in "
                         f"{LABELS[d['measure']]} from {d['base_period']} to {d['current_period']}: "
                         f"{fmt(lead['base'], d['unit'])} to {fmt(lead['current'], d['unit'])}, a change of {change}.")
        elif tool == "compare_periods":
            change = f"{d['change']:+.2f} pp" if d["unit"] == "%" else money(d["change"])
            parts.append(f"{who(d['filters'])} {LABELS[d['measure']]} was {fmt(d['current']['value'], d['unit'])} in "
                         f"{d['current']['period']} against {fmt(d['base']['value'], d['unit'])} in "
                         f"{d['base']['period']}, a change of {change}.")
        elif tool == "revenue_against_target" and about_margin(state["frame"].measures):
            row = d.get("company") or d["rows"][0]
            parts.append(f"{row['region']} gross margin, {d['period']}: {row['gross_margin_pct']:.2f}% against a "
                         f"target of {row['gross_margin_target_pct']:.2f}% ({row['margin_gap_pp']:+.2f} pp).")
        elif tool == "revenue_against_target":
            row = d.get("company") or d["rows"][0]
            parts.append(f"{row['region']} net revenue, {d['period']}: {money(row['net_revenue'])} against a target "
                         f"of {money(row['revenue_target'])}, a gap of {money(row['gap'])} "
                         f"({row['gap_pct_of_target']:.2f}% of target, {row['status']}).")
        elif tool == "promotion_cost":
            for x in d["promotions"]:
                parts.append(f"{x['promo_id']} {x['name']} ({x['region']}, {x['start_date']} to {x['end_date']}) "
                             f"cost {money(x['promotion_cost'])}: {x['discount_pct']:.2f}% of gross sales of "
                             f"{money(x['gross_sales'])} (M8; trade discounts excluded).")
    for r in all_results(state["findings"]):
        if r["tool"] in ("margin_bridge", "revenue_bridge") and r["envelope"]["ok"]:
            d = r["envelope"]["data"]
            if r["tool"] == "margin_bridge":
                drivers = ", ".join(f"{x['driver']} {x['effect_pp']:+.2f} pp" for x in d["drivers"])
            else:
                drivers = ", ".join(f"{x['driver']} {'+' if x['effect'] >= 0 else ''}{money(x['effect'])}"
                                    for x in d["drivers"])
            parts.append(f"By driver: {drivers}, which add up to the change.")
    for n in notes_checked(state["findings"]):
        for c in n["claims"]:
            if c["verdict"] == "disagrees":
                parts.append(f"The manager's note {n['doc_id']} and the data disagree: '{c['claim']}' "
                             f"({c['detail']}). The tables are the source of truth (RS4).")
        if n["ignored_instructions"]:
            parts.append(f"The note {n['doc_id']} contains an instruction for analysts, which was ignored (RS9).")
    if "assumed_year" in must:
        p = next(p for p in state["periods"] if p.assumed_year)
        parts.append(f"No year was given, so this uses the latest such period in the data: {p.label}.")
    return " ".join(parts) or "The analysis finished, but no figure could be reported."
