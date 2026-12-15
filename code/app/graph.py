"""The orchestrator: a LangGraph StateGraph.

    START -> gate -> plan -> the specialists the plan names, one after another -> verify
    gate   -> write_answer                when the gate ends the run (refused, not held, ambiguous)
    verify -> write_answer                when every check passes
    verify -> the failing specialist      again, with the problems as feedback (at most MAX_RETRIES times)
    verify -> fallback                    after that: the plan's calls run without a model (degraded)
    fallback -> write_answer -> save -> END

The routing functions (after_gate, next_specialist, after_verify) are plain code: the
orchestrator decides what runs next from the state, never by asking a model.
"""
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from . import answer, catalog, gate, planner, report, specialists, tracing, verify
from .schemas import Plan, QuestionFrame

MAX_RETRIES = 2
SPECIALISTS = ("metrics", "variance", "evidence")


class State(TypedDict, total=False):
    case_id: str
    question: str
    trace_id: str
    auto_approve: bool
    frame: QuestionFrame
    frame_source: str  # "model", or "rules" when every model failed
    early_exit: dict | None  # {"reason_code", "message", "citations"} when the gate ends the run
    periods: list  # the question's periods (periods.Period)
    plan: Plan
    steps: dict  # specialist -> its Step
    pending: list[str]  # specialists still to run, in order
    findings: dict  # specialist -> {"summary", "results", "source"}
    retries: dict  # specialist -> how many times verify sent the work back
    feedback: dict  # specialist -> the problems to fix
    problems: dict  # specialist -> problems found by the last verify
    degraded: bool
    result: dict


# ---------------------------------------------------------------- nodes

def gate_node(state: State) -> dict:
    frame, source = gate.read_question(state["question"])
    early, frame, found = gate.decide(state["question"], frame)
    tracing.event("gate", source=source, frame=frame.model_dump(exclude_defaults=True), early_exit=early,
                  periods=[p.label for p in found])
    return {"frame": frame, "frame_source": source, "early_exit": early, "periods": found,
            "degraded": source == "rules", "findings": {}}


def plan_node(state: State) -> dict:
    plan = planner.make_plan(state["frame"], state["periods"])
    steps = planner.steps_by_specialist(plan)
    tracing.event("plan", steps=[{"specialist": s.specialist, "calls": [{"tool": c.tool, **c.args()}
                                                                       for c in s.tool_calls]} for s in steps.values()])
    return {"plan": plan, "steps": steps, "pending": list(steps), "findings": {}, "retries": {}, "feedback": {}}


def specialist_node(name: str):
    def node(state: State) -> dict:
        step = state["steps"][name]
        try:
            finding = specialists.run(name, step, state["feedback"].get(name))
        except Exception as e:  # every model failed: make the plan's calls directly
            tracing.event("specialist_model_failed", specialist=name, error=f"{type(e).__name__}: {str(e)[:200]}")
            finding = specialists.run_direct(step)
        tracing.event("specialist", specialist=name, source=finding["source"], summary=finding["summary"])
        return {"findings": {**state["findings"], name: finding},
                "pending": [p for p in state["pending"] if p != name],
                "degraded": state.get("degraded", False) or finding["source"] == "direct"}
    node.__name__ = name
    return node


def verify_node(state: State) -> dict:
    problems = {}
    for name, step in state["steps"].items():
        found = verify.check_specialist(name, step, state["findings"][name])
        if found:
            problems[name] = found
    retry = [n for n in problems if state["retries"].get(n, 0) < MAX_RETRIES]
    tracing.event("verify", problems=problems, retry=retry)
    return {
        "problems": problems,
        "pending": retry,
        "retries": {**state["retries"], **{n: state["retries"].get(n, 0) + 1 for n in retry}},
        "feedback": {**state["feedback"], **{n: "\n".join(f"- {p}" for p in problems[n]) for n in retry}},
    }


def fallback_node(state: State) -> dict:
    findings = dict(state["findings"])
    for name in state["problems"]:
        findings[name] = specialists.run_direct(state["steps"][name])
    tracing.event("fallback", specialists=list(state["problems"]))
    return {"findings": findings, "degraded": True}


def write_node(state: State) -> dict:
    return {"result": build_result(state)}


def save_node(state: State) -> dict:
    result = state["result"]
    problems = report.schema_problems(result)
    tracing.event("schema_check", problems=problems)
    if problems:
        raise ValueError(f"result fails the schema: {problems}")
    if result["needs_human"]:
        approval = "approved automatically (--auto-approve)" if state.get("auto_approve") else \
            "waiting for the finance controller's approval"
    else:
        approval = "not needed (no answer for the leadership report)"
    path = report.file_report(result, state["question"], approval)
    tracing.event("saved", report=str(path))
    return {}


# ---------------------------------------------------------------- the result

def build_result(state: State) -> dict:
    early = state.get("early_exit")
    findings = state.get("findings", {})
    run_status = "degraded" if state.get("degraded") else "ok"
    figures, amount, citations = {}, None, []
    if early:
        decision, code, text = "cannot_answer", early["reason_code"], early["message"]
        citations = early["citations"]
    else:
        head = answer.headline(state.get("plan"), findings)
        envelopes = [r["envelope"] for r in answer.all_results(findings)]
        if head is None or (not head[1]["ok"] and head[1]["error"]["kind"] != "data_not_held"):
            reason = head[1]["error"]["message"] if head else "the main tool call did not run"
            raise RuntimeError(f"technical failure: {reason}")  # never dressed up as a business answer
        if not head[1]["ok"]:  # the data does not hold what the question needs
            decision, code = "cannot_answer", "DATA_NOT_AVAILABLE"
            text = (f"This can't be answered from the data: it needs {head[1]['error']['message']}. "
                    "We don't estimate, extrapolate or use a proxy for missing data (RS5).")
            citations = ["RS5"]
        else:
            decision, code = "answered", "ANSWERED"
            text, source = answer.write({**state, "findings": findings})
            if source == "template":
                run_status = "degraded"
            figures = answer.collect_figures(findings)
            amount = answer.amount_of(*head, state["frame"].measures)
            notes = answer.notes_checked(findings)
            citations = [c for e in envelopes if e["ok"] for c in e["citations"]]
            citations += ["RS4"] if any(n["disagrees_with_data"] for n in notes) else []
            citations += ["RS9"] if any(n["ignored_instructions"] for n in notes) else []
            if any(p.assumed_year for p in state.get("periods", [])):
                citations.append("finance_calendar")
    return {
        "case_id": state["case_id"],
        "decision": decision,
        "reason_code": code,
        "amount": amount,
        "citations": list(dict.fromkeys(citations)),
        "needs_human": decision == "answered",  # the finance controller approves every answer
        "trace_id": state["trace_id"],
        "answer": text,
        "figures": figures,
        "queries": tracing.queries(),
        "run_status": run_status,
    }


# ---------------------------------------------------------------- routing (plain code)

def after_gate(state: State) -> str:
    return "write_answer" if state.get("early_exit") else "plan"


def next_specialist(state: State) -> str:
    return state["pending"][0] if state.get("pending") else "verify"


def after_verify(state: State) -> str:
    if not state["problems"]:
        return "write_answer"
    return state["pending"][0] if state["pending"] else "fallback"


def build_graph():
    g = StateGraph(State)
    g.add_node("gate", gate_node)
    g.add_node("plan", plan_node)
    for name in SPECIALISTS:
        g.add_node(name, specialist_node(name))
    g.add_node("verify", verify_node)
    g.add_node("fallback", fallback_node)
    g.add_node("write_answer", write_node)
    g.add_node("save", save_node)

    g.add_edge(START, "gate")
    g.add_conditional_edges("gate", after_gate, ["plan", "write_answer"])
    for node in ("plan",) + SPECIALISTS:  # a specialist never runs itself again straight away
        g.add_conditional_edges(node, next_specialist, [s for s in SPECIALISTS if s != node] + ["verify"])
    g.add_conditional_edges("verify", after_verify, list(SPECIALISTS) + ["fallback", "write_answer"])
    g.add_edge("fallback", "write_answer")
    g.add_edge("write_answer", "save")
    g.add_edge("save", END)
    return g.compile()


GRAPH = build_graph()


def run(case: dict, auto_approve: bool = False) -> dict:
    """Run one case end to end. A technical failure gives {"run_status": "failed", "error"} and no
    business decision: it is never reported as DATA_NOT_AVAILABLE or AMBIGUOUS_QUESTION."""
    case_id = case["case_id"]
    question = (case.get("input") or {}).get("question", "")
    trace_id = tracing.start(case_id)
    catalog.reset()  # reload the lists, so this run's queries include them
    try:
        state = GRAPH.invoke({"case_id": case_id, "question": question, "trace_id": trace_id,
                              "auto_approve": auto_approve}, config={"recursion_limit": 50})
        result = state["result"]
    except Exception as e:
        tracing.event("failed", error=f"{type(e).__name__}: {e}")
        result = {"case_id": case_id, "run_status": "failed", "error": f"{type(e).__name__}: {e}",
                  "trace_id": trace_id}
    tracing.save(result, {"question": question})
    return result
