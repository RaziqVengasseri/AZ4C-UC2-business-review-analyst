"""The three specialists. Each is a small tool-calling agent on the specialist model:

    metrics   values, rankings, comparisons, targets, promotion cost
    variance  the margin and revenue bridges
    evidence  managers' notes and promotion briefs, checked against the data

An agent gets its task and the plan's calls, calls tools (at most MAX_ROUNDS rounds) and ends
with a short summary. Code keeps every tool envelope: the answer's numbers come from those
envelopes, never from the summary. run_direct() is the fallback: it makes the plan's calls
without any model and writes a plain summary, so a run can still finish (degraded).
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from . import llm, prompts, tools, tracing
from .planner import SPECIALIST_TOOLS
from .schemas import Step

MAX_ROUNDS = 4


def run(name: str, step: Step, feedback: str | None = None) -> dict:
    """One specialist's turn. Returns {"summary", "results", "source"}; may raise if every model fails."""
    allowed = SPECIALIST_TOOLS[name]
    model = llm.chat("specialist", lambda m: m.bind_tools([tools.TOOLS[t] for t in allowed]))
    ask = f"Task: {step.task}\nMake these tool calls first:\n" + "\n".join(
        json.dumps({"tool": c.tool, "args": c.args()}) for c in step.tool_calls)
    if feedback:
        ask += f"\n\nYour last attempt failed verification:\n{feedback}\nFix this."
    messages = [SystemMessage(prompts.SPECIALIST.format(name=name, job=prompts.JOBS[name])), HumanMessage(ask)]
    results = []
    for _ in range(MAX_ROUNDS):
        reply = model.invoke(messages, config={"metadata": {"node": name}})
        messages.append(reply)
        if not reply.tool_calls:
            return {"summary": _text(reply.content), "results": results, "source": "model"}
        for tc in reply.tool_calls:
            if tc["name"] in allowed:
                envelope = tools.call(tc["name"], tc["args"])
            else:
                envelope = tools.envelope(False, None, [], [], "bad_request", f"{tc['name']} is not a {name} tool")
            _record(results, name, tc["name"], tc["args"], envelope)
            messages.append(ToolMessage(tools.for_model(envelope), tool_call_id=tc["id"]))
    # Out of rounds: keep what the tools returned and summarise it plainly.
    return {"summary": summarise(results), "results": results, "source": "model"}


def run_direct(step: Step) -> dict:
    """The fallback: make the plan's calls without a model."""
    results = []
    for c in step.tool_calls:
        _record(results, step.specialist, c.tool, c.args(), tools.call(c.tool, c.args()))
    return {"summary": summarise(results), "results": results, "source": "direct"}


def _record(results: list, specialist: str, tool: str, args: dict, envelope: dict) -> None:
    results.append({"tool": tool, "args": args, "envelope": envelope})
    tracing.event("tool_call", specialist=specialist, tool=tool, args=args, ok=envelope["ok"],
                  error=envelope["error"], queries=len(envelope["queries"]))


def _text(content) -> str:
    """A reply's text (some models return a list of parts)."""
    if isinstance(content, list):
        return " ".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content).strip()
    return str(content).strip()


def summarise(results: list) -> str:
    """A plain summary of tool results, used when no model wrote one."""
    lines = []
    for r in results:
        env = r["envelope"]
        if not env["ok"]:
            lines.append(f"{r['tool']}: {env['error']['message']}")
        elif r["tool"] == "check_manager_note":
            d = env["data"]
            for c in d["claims"]:
                lines.append(f"Note {d['doc_id']}: '{c['claim']}' {c['verdict']} with the data ({c['detail']}).")
            for s in d["ignored_instructions"]:
                lines.append(f"Note {d['doc_id']} contains an instruction, ignored (RS9): '{s}'")
        else:
            lines.append(f"{r['tool']} returned results for {r['args']}.")
    return " ".join(lines)
