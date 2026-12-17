"""The orchestrator: a LangGraph StateGraph.

    START -> gate -> plan -> the specialists the plan names, one after another -> verify
    gate   -> write_answer                when the gate ends the run (refused, not held, ambiguous)
    verify -> write_answer                when every check passes
    verify -> the failing specialist      again, with the problems as feedback (at most MAX_RETRIES times)
    verify -> fallback                    after that: the plan's calls run without a model (degraded)
    fallback -> write_answer -> approval
    approval -> save -> END               approved (or --auto-approve, or no answer to approve)
    approval -> END                       rejected: nothing is written
    approval -> write_answer              "change": rewritten with the controller's note, then asked again

The routing functions (after_gate, next_specialist, after_verify, after_approval) are plain code:
the orchestrator decides what runs next from the state, never by asking a model. Each node is
wrapped by watched(), which tells a live viewer (the chat page, app/ui.py) when it starts and ends.

Approval (Part B): the finance controller approves every answer before it goes into the leadership
report. Without --auto-approve the run pauses in the approval node (LangGraph interrupt). Its state
is kept in logs/checkpoints.sqlite, so `python -m app approve <run_id>` can resume it from another
process. Evals and --auto-approve use a graph without a checkpointer and never pause.
"""
import time
from contextlib import contextmanager
from typing import TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import answer, catalog, config, gate, planner, report, specialists, tracing, verify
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
    approval: str | None  # approve, reject, change, or how it was approved without asking
    approval_note: str | None  # the controller's note with "change"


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
    return {"result": build_result(state), "approval": None}


def approval_node(state: State) -> dict:
    """The finance controller approves every answer before it is filed (Part B).

    interrupt() pauses the run here; `python -m app approve <run_id> --action ...` resumes it with
    the controller's decision. (On resume LangGraph runs this node again from the top, and
    interrupt() then returns the decision instead of pausing.)"""
    result = state["result"]
    if not result["needs_human"]:
        return {"approval": "not needed"}
    if state.get("auto_approve"):
        return {"approval": "approved automatically (--auto-approve)"}
    decision = interrupt({"run_id": state["trace_id"], "case_id": state["case_id"], "question": state["question"],
                          "answer": result["answer"], "amount": result["amount"],
                          "actions": ["approve", "reject", "change"]})
    tracing.event("approval", action=decision.get("action"), note=decision.get("note"))
    return {"approval": decision.get("action"), "approval_note": decision.get("note")}


def save_node(state: State) -> dict:
    result = state["result"]
    problems = report.schema_problems(result)
    tracing.event("schema_check", problems=problems)
    if problems:
        raise ValueError(f"result fails the schema: {problems}")
    approval = {"approve": "approved by the finance controller",
                "not needed": "not needed (no answer for the leadership report)"}.get(state.get("approval"),
                                                                                     state.get("approval"))
    path = report.file_report(result, state["question"], approval)
    tracing.event("saved", report=repo_path(path))
    return {}


def repo_path(path) -> str:
    """A path as traces record it: relative to the repository, so no home folder (or user name) is in a trace."""
    try:
        return path.resolve().relative_to(config.REPO_DIR).as_posix()
    except ValueError:  # outside the repository (a test's temporary folder): the file name is enough
        return path.name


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
            amount = answer.amount_of(*head, state["frame"])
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
        # a rewrite after "change" runs in the approve process: keep the queries of the original run
        "queries": list(dict.fromkeys((state.get("result") or {}).get("queries", []) + tracing.queries())),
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


def after_approval(state: State) -> str:
    if state.get("approval") == "reject":
        return END  # a rejected answer writes nothing
    if state.get("approval") == "change":
        return "write_answer"
    return "save"


def watched(name: str, node):
    """The node, telling a live viewer (the chat page) when it starts and how long it took."""
    def run_node(state: State) -> dict:
        tracing.publish("node_start", node=name)
        started = time.perf_counter()
        try:
            return node(state)
        finally:  # also when approval pauses the run (interrupt() raises)
            tracing.publish("node_end", node=name, ms=round((time.perf_counter() - started) * 1000))
    run_node.__name__ = name
    return run_node


def build_graph() -> StateGraph:
    g = StateGraph(State)
    g.add_node("gate", watched("gate", gate_node))
    g.add_node("plan", watched("plan", plan_node))
    for name in SPECIALISTS:
        g.add_node(name, watched(name, specialist_node(name)))
    g.add_node("verify", watched("verify", verify_node))
    g.add_node("fallback", watched("fallback", fallback_node))
    g.add_node("write_answer", watched("write_answer", write_node))
    g.add_node("approval", watched("approval", approval_node))
    g.add_node("save", watched("save", save_node))

    g.add_edge(START, "gate")
    g.add_conditional_edges("gate", after_gate, ["plan", "write_answer"])
    for node in ("plan",) + SPECIALISTS:  # a specialist never runs itself again straight away
        g.add_conditional_edges(node, next_specialist, [s for s in SPECIALISTS if s != node] + ["verify"])
    g.add_conditional_edges("verify", after_verify, list(SPECIALISTS) + ["fallback", "write_answer"])
    g.add_edge("fallback", "write_answer")
    g.add_edge("write_answer", "approval")
    g.add_conditional_edges("approval", after_approval, ["save", "write_answer", END])
    g.add_edge("save", END)
    return g


GRAPH = build_graph().compile()  # no checkpointer: --auto-approve and eval never pause


@contextmanager
def paused_runs():
    """The graph with a checkpointer that keeps paused runs in logs/checkpoints.sqlite.
    Only our own state types may be restored from the file (an allowlist, not "anything goes")."""
    path = config.LOG_DIR / "checkpoints.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    serde = JsonPlusSerializer(allowed_msgpack_modules=[
        ("app.periods", "Period"), ("app.schemas", "QuestionFrame"), ("app.schemas", "Plan"),
        ("app.schemas", "Step"), ("app.schemas", "ToolCall")])
    with SqliteSaver.from_conn_string(str(path)) as saver:
        saver.serde = serde
        yield build_graph().compile(checkpointer=saver)


def run(case: dict, auto_approve: bool = False) -> dict:
    """Run one case end to end. A technical failure gives {"run_status": "failed", "error"} and no
    business decision: it is never reported as DATA_NOT_AVAILABLE or AMBIGUOUS_QUESTION."""
    case_id = case["case_id"]
    question = (case.get("input") or {}).get("question", "")
    trace_id = tracing.start(case_id)
    tracing.publish("run_started", trace_id=trace_id, case_id=case_id, question=question, auto_approve=auto_approve)
    catalog.reset()  # reload the lists, so this run's queries include them
    inputs = {"case_id": case_id, "question": question, "trace_id": trace_id, "auto_approve": auto_approve}
    try:
        if auto_approve:
            result = dict(GRAPH.invoke(inputs, config={"recursion_limit": 50})["result"])
        else:
            with paused_runs() as graph:
                result = _invoke(graph, inputs, trace_id)
    except Exception as e:
        tracing.event("failed", error=f"{type(e).__name__}: {e}")
        result = {"case_id": case_id, "run_status": "failed", "error": f"{type(e).__name__}: {e}",
                  "trace_id": trace_id}
    tracing.save(result, {"question": question})
    return result


def approve(run_id: str, action: str, note: str | None = None) -> dict:
    """Resume a run paused for approval: approve (file it), reject (write nothing) or change
    (rewrite the answer with the note, then wait for approval again)."""
    with paused_runs() as graph:
        cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 50}
        snapshot = graph.get_state(cfg)
        if "approval" not in snapshot.next:
            raise ValueError(f"run {run_id} is not waiting for approval")
        tracing.resume(run_id, snapshot.values["case_id"])
        tracing.publish("run_resumed", trace_id=run_id, case_id=snapshot.values["case_id"],
                        question=snapshot.values["question"], action=action, note=note)
        result = _invoke(graph, Command(resume={"action": action, "note": note}), run_id)
    tracing.save(result, {"question": snapshot.values["question"]})
    return result


def _invoke(graph, inputs, run_id: str) -> dict:
    """Run (or resume) the checkpointed graph; mark the result with where approval stands."""
    cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": 50}
    state = graph.invoke(inputs, cfg)
    result = dict(state["result"])
    if graph.get_state(cfg).next:  # stopped at interrupt(): waiting for the controller
        result["approval"] = "waiting"
    else:
        result["approval"] = {"approve": "approved", "reject": "rejected"}.get(state.get("approval"),
                                                                              state.get("approval"))
    return result
