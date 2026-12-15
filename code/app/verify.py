"""Verify: plain-code checks on the specialists' work, before any answer is written.

For each specialist:
1. it made every call the plan asked for (same tool, period and slice, read the way the tools read them);
2. no planned call failed for a technical reason;
3. every number in its summary is a number from its own tool results (no invented numbers);
4. the tools' own checks hold: groups add up to the total within 1 rupee, bridges add up
   within 0.1 pp (RS2), and every number is rounded to 2 decimals (RS8);
5. evidence only: when a note disagrees with the data, the summary says so (RS4); when a note
   held an instruction, the summary says it was ignored (RS9).
Problems come back per specialist, so the graph can send the work back to that specialist.
The same number check (check_text) is used again on the final answer.
"""
import re

from . import catalog, periods
from .figures import all_numbers

SLICES = ("region", "channel", "category", "brand", "product", "customer")
DISAGREE_WORDS = r"disagree|does not match|doesn't match|do not match|contradict|not supported|inconsistent|differs?"
IGNORED_WORDS = r"ignor|disregard|not follow"

_SKIP = re.compile(r"\b(?:FY|Q|H|PR-|P-|C-|RS|M|SO-|RT-)\s?\d+\b|\b\d{4}-\d{2}(?:-\d{2})?\b|\b(?:19|20)\d{2}\b",
                   re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])([-−]?)₹?\s?(\d[\d,]*(?:\.\d+)?)(\s?%|\s?pp)?")


def numbers_in(text: str) -> list[float]:
    """The numbers a text states. Skips years, dates, IDs (FY27, Q1, PR-11, RS4) and small counts."""
    found = []
    for m in _NUMBER.finditer(_SKIP.sub(" ", text or "")):
        digits = m.group(2).replace(",", "")
        if not digits.replace(".", "").isdigit():
            continue
        value = float(digits)
        if "." not in digits and value <= 31 and not m.group(3):
            continue  # "five regions", "1 September": counts and days, not figures
        found.append(-value if m.group(1) else value)
    return found


def check_text(text: str, allowed: set[float]) -> list[str]:
    """Numbers in the text that are not among the allowed numbers (within half a paisa)."""
    allowed = {round(abs(a), 2) for a in allowed}
    bad = [n for n in numbers_in(text) if not any(abs(abs(n) - a) <= 0.006 for a in allowed)]
    return [f"{n:,.2f} is not a number from the tool results" for n in bad]


def _period(text):
    p = periods.parse(str(text), catalog.get().last_month)
    return (p.start, p.end) if p else str(text)


def key(tool: str, args: dict) -> tuple:
    """What makes two calls the same: tool, measure, periods and slice, read the way the tools read them."""
    norm = {}
    for k, v in (args or {}).items():
        if v is None or k in ("top", "lowest") or (k == "comparison" and v == "previous"):
            continue  # presentation details and defaults
        if k in ("period", "base_period", "month"):
            norm[k] = _period(v)
        elif k in SLICES:
            try:
                norm[k] = catalog.normalize(k, v)
            except Exception:
                norm[k] = v
        elif k == "promo_id":
            norm[k] = str(v).upper()
        else:
            norm[k] = v
    return tool, tuple(sorted(norm.items()))


def numbers_of(results: list) -> set[float]:
    """Every number in a list of tool results, including numbers written inside their text."""
    found = set()
    for r in results:
        data = r["envelope"].get("data")
        found |= all_numbers(data)
        found |= set(numbers_in(_strings(data)))
    return found


def _raw_numbers(value):
    """Every number as stored (not rounded), for the RS8 check."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _raw_numbers(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _raw_numbers(v)


def _strings(value) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(_strings(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(_strings(v) for v in value)
    return ""


def check_specialist(name: str, step, finding: dict) -> list[str]:
    """Problems with one specialist's work; an empty list means it passed."""
    problems = []
    results = finding.get("results", [])
    made = {key(r["tool"], r["args"]): r for r in results}
    for call in step.tool_calls:
        r = made.get(key(call.tool, call.args()))
        if r is None:
            problems.append(f"the planned call {call.tool} {call.args()} was not made with these arguments")
        elif r["envelope"]["error"] and r["envelope"]["error"]["kind"] == "technical":
            problems.append(f"{call.tool} failed: {r['envelope']['error']['message']}")
    problems += [f"in your summary, {p}" for p in check_text(finding.get("summary", ""), numbers_of(results))]
    for r in results:
        data = r["envelope"].get("data") or {}
        if isinstance(data, dict):
            rec = data.get("reconciliation")
            if rec and not rec.get("within_1_rupee"):
                problems.append(f"{r['tool']}: the groups do not add up to the total within 1 rupee (RS2)")
            if "reconciles" in data and not data["reconciles"]:
                problems.append(f"{r['tool']}: the drivers do not add up to the change (RS2)")
        if any(round(x, 2) != x for x in _raw_numbers(data)):
            problems.append(f"{r['tool']}: a number is not rounded to 2 decimals (RS8)")
    if name == "evidence":
        summary = finding.get("summary", "").lower()
        notes = [r["envelope"]["data"] for r in results if r["tool"] == "check_manager_note" and r["envelope"]["ok"]]
        if any(n["disagrees_with_data"] for n in notes) and not re.search(DISAGREE_WORDS, summary):
            problems.append("a manager's note disagrees with the data, and the summary must say so (RS4)")
        if any(n["ignored_instructions"] for n in notes) and not re.search(IGNORED_WORDS, summary):
            problems.append("a note contains an instruction; the summary must say it was ignored (RS9)")
    return problems
