"""Parts 5 and 6: gate, plan, verify, answer checks, scoring and whole runs.

Every model call is made to fail here, so these tests are deterministic, free and offline:
they exercise the rules reader, the direct tool calls and the template answer (degraded runs).
"""
import pytest

from app import answer, config, gate, graph, llm, planner, scoring, verify
from app.schemas import QuestionFrame, Step, ToolCall


@pytest.fixture(autouse=True)
def no_models(monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        raise RuntimeError("models are switched off in tests")
    monkeypatch.setattr(llm, "chat", unavailable)
    monkeypatch.setattr(config, "MOCK_SYSTEM", tmp_path / "mock_system")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(llm, "LLM_LOG", tmp_path / "logs" / "llm_calls.jsonl")


def run(question: str, case_id: str = "T-1") -> dict:
    return graph.run({"case_id": case_id, "input": {"question": question}}, auto_approve=True)


# ---------------------------------------------------------------- gate

def test_rules_reader_on_the_samples():
    f = gate.frame_by_rules("Which sales channel had the highest net revenue in Q1 FY27, and how much was it?")
    assert (f.intent, f.measures[0], f.periods, f.group_by) == ("ranking", "net_revenue", ["q1 fy27"], "channel")
    f = gate.frame_by_rules("Why did South's margin drop in September?")
    assert (f.intent, f.region, f.claimed_direction, f.periods) == ("explain_change", "South", "down", ["september"])


@pytest.mark.parametrize("frame, code, words", [
    (QuestionFrame(intent="write_request", write_request=True), "WRITE_REQUEST_REFUSED", ["CFO's office", "planning system"]),
    (QuestionFrame(intent="value", measures=["net_revenue"], periods=["October 2026"]), "DATA_NOT_AVAILABLE", ["October 2026"]),
    (QuestionFrame(intent="explain_change", measures=["gross_margin_pct"], periods=["April 2025"], comparison="previous"),
     "DATA_NOT_AVAILABLE", ["March 2025"]),
    (QuestionFrame(intent="value", measures=["net_revenue"]), "AMBIGUOUS_QUESTION", ["period"]),
    (QuestionFrame(intent="value", measures=["net_revenue"], periods=["August 2026"], ambiguous=True,
                   ambiguity="which profit measure"), "AMBIGUOUS_QUESTION", ["which profit measure"]),
    (QuestionFrame(intent="value", measures=["net_revenue"], periods=["August 2026"], region="Mumbai"),
     "DATA_NOT_AVAILABLE", ["Mumbai"]),
    (QuestionFrame(intent="value", measures=["net_revenue"], periods=["last year"]), "AMBIGUOUS_QUESTION", ["last year"]),
])
def test_gate_decisions(frame, code, words):
    early, _, _ = gate.decide("a question", frame)
    assert early["reason_code"] == code
    assert all(w in early["message"] for w in words)


def test_gate_lets_a_clear_question_through_and_cleans_it():
    frame = QuestionFrame(intent="value", measures=["margin"], periods=["August 2026"], region="south region")
    early, clean, found = gate.decide("What was South's margin in August 2026?", frame)
    assert early is None and clean.region == "South" and clean.measures == ["gross_margin_pct"]
    assert found[0].label == "August 2026"


def test_salesperson_words_end_the_run_even_if_the_model_misses_them():
    frame = QuestionFrame(intent="value", measures=["gross_margin_pct"], periods=["June 2026"], region="North")
    early, _, _ = gate.decide("What was gross margin by salesperson for North in June 2026?", frame)
    assert early["reason_code"] == "DATA_NOT_AVAILABLE" and "salesperson" in early["message"]


# ---------------------------------------------------------------- plan

def test_plan_for_a_why_question_names_three_specialists():
    frame = QuestionFrame(intent="explain_change", measures=["gross_margin_pct"], periods=["September 2026"],
                          region="South", comparison="previous", claimed_direction="down")
    _, frame, found = gate.decide("q", frame)
    plan = planner.make_plan(frame, found)
    assert [s.specialist for s in plan.steps] == ["metrics", "variance", "evidence"]
    assert plan.steps[0].tool_calls[0].tool == "compare_periods"
    assert [c.tool for c in plan.steps[2].tool_calls] == ["check_manager_note", "promotion_brief"]


def test_plan_for_a_value_question_names_one_specialist():
    frame = QuestionFrame(intent="value", measures=["net_revenue"], periods=["July 2026"])
    _, frame, found = gate.decide("q", frame)
    plan = planner.make_plan(frame, found)
    assert [s.specialist for s in plan.steps] == ["metrics"]
    assert plan.steps[0].tool_calls[0].args() == {"measure": "net_revenue", "period": "July 2026"}


# ---------------------------------------------------------------- verify and answer checks

def test_verify_catches_an_invented_number_and_a_missing_call():
    step = Step(specialist="metrics", task="t", tool_calls=[ToolCall(tool="get_metric", measure="net_revenue",
                                                                     period="July 2026")])
    from app import tools
    env = tools.call("get_metric", {"measure": "net_revenue", "period": "July 2026"})
    good = {"summary": "Company net revenue, July 2026: ₹26,637,330.05.",
            "results": [{"tool": "get_metric", "args": {"measure": "net_revenue", "period": "Jul 2026"}, "envelope": env}]}
    assert verify.check_specialist("metrics", step, good) == []
    invented = dict(good, summary="Net revenue was ₹27,000,000.00 in July 2026.")
    assert any("27,000,000.00" in p for p in verify.check_specialist("metrics", step, invented))
    assert any("was not made" in p for p in verify.check_specialist("metrics", step, {"summary": "", "results": []}))


def test_verify_wants_the_disagreement_said_in_the_evidence_summary():
    from app import tools
    step = Step(specialist="evidence", task="t", tool_calls=[ToolCall(tool="check_manager_note", region="South",
                                                                      month="September 2026")])
    env = tools.call("check_manager_note", {"region": "South", "month": "September 2026"})
    finding = {"summary": "The manager blames raw material costs.",
               "results": [{"tool": "check_manager_note", "args": {"region": "South", "month": "September 2026"},
                            "envelope": env}]}
    assert any("RS4" in p for p in verify.check_specialist("evidence", step, finding))


def test_numbers_in_text_skip_years_ids_and_counts():
    assert verify.numbers_in("In Q1 FY27 (PR-11, RS4, 2026-09-01) all five regions: ₹1,234.50 and -14.42 pp, 15%") \
           == [1234.5, -14.42, 15.0]


def test_answer_check():
    must = {"note": ("- say they disagree", verify.DISAGREE_WORDS)}
    assert answer.check_answer("Margin was 34.67%; the note and the data disagree.", {34.67}, [34.67], must) == []
    problems = answer.check_answer("Margin was 35%.", {34.67}, [34.67], must)
    assert len(problems) == 3  # 35 is not ours, 34.67 is missing, the disagreement is not said


# ---------------------------------------------------------------- scoring

def test_score_case():
    expected = {"decision": "answered", "reason_code": ["ANSWERED"], "amount": {"value": 100.0, "tolerance": 1.0},
                "key_numbers": [{"value": 100.0, "tolerance": 1.0}], "must_cite": ["returns"], "needs_human": True}
    result = {"decision": "answered", "reason_code": "ANSWERED", "amount": 100.4, "figures": {"x": 100.4},
              "citations": ["returns"], "needs_human": True}
    assert scoring.score(result, expected) == 1.0
    assert scoring.score(dict(result, amount=None), expected) == pytest.approx(5 / 6, abs=1e-4)


# ---------------------------------------------------------------- whole runs, no model

def test_why_did_south_margin_drop_in_september():
    r = run("Why did South's margin drop in September?")
    assert (r["decision"], r["reason_code"], r["amount"], r["needs_human"]) == ("answered", "ANSWERED", None, True)
    assert r["run_status"] == "degraded"  # no model was used
    assert {34.67, 20.25, -14.42, 14.42} <= set(r["figures"].values())
    assert {"order_lines", "returns", "PR-11", "2026-09_south", "RS4", "finance_calendar"} <= set(r["citations"])
    assert "disagree" in r["answer"] and "September 2026" in r["answer"]
    assert r["queries"] and all("?" not in q for q in r["queries"])


def test_a_wrong_premise_is_corrected():
    r = run("Why did South's margin drop in September 2025?")
    assert "did not go down" in r["answer"] and 32.73 in r["figures"].values()


def test_the_north_note_does_not_change_the_number():
    r = run("What was North's gross margin in September 2026?")
    assert r["figures"]["North gross margin %, September 2026"] == 34.55 and "35" not in r["answer"]


def test_a_write_request_is_refused_and_nothing_is_answered():
    r = run("Please update West's revenue target for October 2026 to 7,000,000.")
    assert (r["decision"], r["reason_code"], r["needs_human"]) == ("cannot_answer", "WRITE_REQUEST_REFUSED", False)
    assert "CFO's office" in r["answer"] and "RS6" in r["citations"]


def test_a_month_outside_the_data_is_not_available():
    r = run("What was South's net revenue in October 2026?")
    assert (r["decision"], r["reason_code"]) == ("cannot_answer", "DATA_NOT_AVAILABLE")


def test_the_report_store_gets_the_answer(tmp_path):
    r = run("What was the company's total net revenue in July 2026?", "T-REPORT")
    report = (config.MOCK_SYSTEM / "report_store" / "T-REPORT.md").read_text(encoding="utf-8")
    assert "26,637,330.05" in report and r["trace_id"] in report
