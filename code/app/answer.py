"""Write answer: the model writes only the text; code fills every other field.

- figures: named numbers from the verified tool results (figures.py)
- amount: the main rupee figure of the headline call, or None for a percentage
- citations, queries, decision, reason_code, needs_human, run_status: from the run's state
The orchestrator model writes 2 to 6 sentences from the specialists' summaries and the figures.
Code then checks the text: every number is one of ours, the headline number is in it, and it
says what it must (a wrong premise, the year it assumed, a note that disagrees (RS4), an
instruction that was ignored (RS9)). One rewrite is allowed; after that a plain template
answer is used instead and the run is marked degraded.
"""
import re

from langchain_core.messages import HumanMessage, SystemMessage

from . import llm, prompts, tracing, verify
from .figures import LABELS, figures_from, who
from .schemas import Plan

DIRECTION_WORDS = {"up": r"\b(rose|risen|increased?|grew|grown|went up|higher|improved|up)\b",
                   "down": r"\b(fell|fallen|dropped|declined|decreased|went down|lower|down)\b",
                   "flat": r"\b(unchanged|flat|no change|did not change)\b"}


def money(v: float) -> str:
    return f"₹{v:,.2f}" if v >= 0 else f"-₹{abs(v):,.2f}"


def fmt(value: float, unit: str) -> str:
    return f"{value:.2f}%" if unit == "%" else f"{value:,.0f}" if unit == "units" else money(value)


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


def amount_of(tool: str, envelope: dict) -> float | None:
    """The main rupee figure. Percentages, counts and notes have none."""
    if not envelope.get("ok"):
        return None
    d = envelope["data"]
    if tool == "get_metric":
        return d["value"] if d["unit"] == "INR" else None
    if tool == "rank":
        return d["leader"]["value"] if d["unit"] == "INR" and d["leader"] else None
    if tool == "compare_periods":
        return d["change"] if d["unit"] == "INR" else None
    if tool == "revenue_against_target":
        return (d.get("company") or d["rows"][0])["gap"]
    if tool == "promotion_cost":
        return d["total_promotion_cost"]
    if tool == "revenue_bridge":
        return d["change"]
    return None


def headline_numbers(tool: str, envelope: dict) -> list[float]:
    """Numbers the answer text must state."""
    if not envelope.get("ok"):
        return []
    d = envelope["data"]
    if tool == "get_metric":
        return [d["value"]] if d["value"] is not None else []
    if tool == "rank":
        return [d["leader"]["value"]] if d["leader"] else []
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


def musts(state: dict, head: tuple[str, dict] | None) -> dict[str, tuple[str, str]]:
    """What this answer must say: {name: (instruction for the writer, regex the text must match)}."""
    out = {}
    frame = state.get("frame")
    if head and head[0] == "compare_periods" and head[1]["ok"] and frame and frame.claimed_direction:
        actual = head[1]["data"]["direction"]
        if actual != frame.claimed_direction:
            out["premise"] = (prompts.MUST["premise"].format(claimed=frame.claimed_direction, actual=actual),
                              DIRECTION_WORDS[actual])
    for p in state.get("periods", []):
        if p.assumed_year:
            out["assumed_year"] = (prompts.MUST["assumed_year"].format(period=p.label), re.escape(p.label[-4:]))
    notes = notes_checked(state.get("findings", {}))
    if any(n["disagrees_with_data"] for n in notes):
        out["note_disagrees"] = (prompts.MUST["note_disagrees"], verify.DISAGREE_WORDS)
    if any(n["ignored_instructions"] for n in notes):
        out["instruction_ignored"] = (prompts.MUST["instruction_ignored"], verify.IGNORED_WORDS)
    return out


def check_answer(text: str, allowed: set[float], required: list[float], must: dict) -> list[str]:
    problems = verify.check_text(text, allowed)
    stated = verify.numbers_in(text)
    for n in required:
        if not any(abs(abs(s) - abs(n)) <= 0.006 for s in stated):
            problems.append(f"the answer must state {n:,.2f}")
    for instruction, pattern in must.values():
        if not re.search(pattern, text, re.IGNORECASE):
            problems.append("missing: " + instruction.lstrip("- "))
    return problems


# ---------------------------------------------------------------- writing

def write(state: dict) -> tuple[str, str]:
    """(answer text, who wrote it: 'model' or 'template')."""
    findings = state["findings"]
    head = headline(state.get("plan"), findings)
    must = musts(state, head)
    figures = collect_figures(findings)
    allowed = set(figures.values()) | verify.numbers_of(all_results(findings))
    required = headline_numbers(*head) if head else []
    system = prompts.WRITER.format(musts="\n".join(m for m, _ in must.values()))
    summaries = "\n".join(f"{name}: {f.get('summary', '')}" for name, f in findings.items())
    ask = (f"Question: {state['question']}\n\nSPECIALIST FINDINGS:\n{summaries}\n\nFIGURES:\n"
           + "\n".join(f"- {name}: {value:g}" for name, value in figures.items()))
    feedback = ""
    for attempt in range(2):
        try:
            model = llm.chat("orchestrator")
            reply = model.invoke([SystemMessage(system), HumanMessage(ask + feedback)],
                                 config={"metadata": {"node": "write_answer"}})
            text = reply.content if isinstance(reply.content, str) else str(reply.content)
            text = text.strip()
        except Exception as e:
            tracing.event("writer_model_failed", error=f"{type(e).__name__}: {str(e)[:200]}")
            break
        problems = check_answer(text, allowed, required, must)
        tracing.event("answer_check", attempt=attempt + 1, problems=problems)
        if not problems:
            return text, "model"
        feedback = "\n\nYour last answer had problems:\n- " + "\n- ".join(problems) + "\nWrite it again."
    return template(state, head, must), "template"


def template(state: dict, head: tuple[str, dict] | None, must: dict) -> str:
    """A plain answer from the figures, used when no model answer passes the checks."""
    parts = []
    if head and head[1]["ok"]:
        tool, d = head[0], head[1]["data"]
        if "premise" in must:
            parts.append(f"The figure did not go {state['frame'].claimed_direction}: it went {d['direction']}.")
        if tool == "get_metric":
            parts.append(f"{who(d['filters'])} {LABELS[d['measure']]}, {d['period']}: {fmt(d['value'], d['unit'])} "
                         f"({d['metric_id']}).")
        elif tool == "rank":
            lead, by = d["leader"], d["group_by"]
            parts.append(f"{lead[by]} had the {'lowest' if 'lowest' in d['order'] else 'highest'} "
                         f"{LABELS[d['measure']]} in {d['period']}: {fmt(lead['value'], d['unit'])}.")
        elif tool == "compare_periods":
            change = f"{d['change']:+.2f} pp" if d["unit"] == "%" else money(d["change"])
            parts.append(f"{who(d['filters'])} {LABELS[d['measure']]} was {fmt(d['current']['value'], d['unit'])} in "
                         f"{d['current']['period']} against {fmt(d['base']['value'], d['unit'])} in "
                         f"{d['base']['period']}, a change of {change}.")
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
            unit = " pp" if r["tool"] == "margin_bridge" else ""
            drivers = ", ".join(f"{x['driver']} {x.get('effect_pp', x.get('effect')):+.2f}{unit}" for x in d["drivers"])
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
