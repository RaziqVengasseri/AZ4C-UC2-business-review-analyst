"""The chat page's server (app/ui.py) and the live steps it streams (tracing.listen).

Models are switched off, as in test_orchestrator: the gate reads questions with rules, the
specialists make their calls directly and the answer is the template. The server runs on a free
port of 127.0.0.1 in a thread, and writes only to a temporary folder.
"""
import http.client
import json
import re
import threading
import urllib.error
import urllib.request

import pytest

from app import config, llm, tracing, ui

S01 = "What was South's gross margin in August 2026?"
WRITE = "Please set South's revenue target for October 2026 to 7,000,000 rupees."


@pytest.fixture(autouse=True)
def no_models(monkeypatch, tmp_path):
    def unavailable(*args, **kwargs):
        raise RuntimeError("models are switched off in tests")
    monkeypatch.setattr(llm, "chat", unavailable)
    monkeypatch.setattr(config, "MOCK_SYSTEM", tmp_path / "mock_system")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(llm, "LLM_LOG", tmp_path / "logs" / "llm_calls.jsonl")


@pytest.fixture
def server():
    srv = ui.make_server(0)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def url(srv, path: str) -> str:
    return f"http://127.0.0.1:{srv.server_address[1]}{path}"


def get(srv, path: str):
    with urllib.request.urlopen(url(srv, path)) as r:
        return r.status, r.headers, r.read()


def post(srv, path: str, body: dict) -> list[dict]:
    request = urllib.request.Request(url(srv, path), data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as r:
        assert r.headers["Content-Type"].startswith("application/x-ndjson")
        return [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]


def kinds(steps: list[dict]) -> list[str]:
    return [s["kind"] + (f":{s['node']}" if s["kind"] in ("node_start", "node_end") else "") for s in steps]


# ---------------------------------------------------------------- tracing's live viewers

def test_a_viewer_gets_live_detail_that_the_trace_file_does_not_keep():
    tracing.start("T-live")
    seen = []
    tracing.listen(seen.append)
    try:
        tracing.event("tool_call", tool="get_metric", _live={"data": {"value": 1.0}})
        tracing.publish("sql", sql="SELECT 1", rows=1)
    finally:
        tracing.unlisten(seen.append)
    tracing.publish("sql", sql="SELECT 2", rows=1)  # nobody listening: dropped
    assert [s["kind"] for s in seen] == ["tool_call", "sql"]
    assert seen[0]["data"] == {"value": 1.0}
    assert tracing.current["events"] == [{"t": seen[0]["t"], "kind": "tool_call", "tool": "get_metric"}]


def test_a_failing_viewer_never_stops_a_run():
    def broken(step):
        raise ValueError("viewer bug")
    tracing.start("T-broken")
    tracing.listen(broken)
    try:
        tracing.event("plan", steps=[])
    finally:
        tracing.unlisten(broken)
    assert tracing.current["events"][-1]["kind"] == "plan"


# ---------------------------------------------------------------- the page

def test_the_page_loads_nothing_from_the_internet(server):
    status, headers, body = get(server, "/")
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert b"Business review analyst" in body
    assert "default-src 'none'" in headers["Content-Security-Policy"]
    assert not re.search(rb"""(src|href)=["']?(https?:)?//""", body)  # every script and style is our own
    for path in ("/static/chat.js", "/static/chat.css"):
        status, _, body = get(server, path)
        assert status == 200 and not re.search(rb"https?://|@import|url\(", body)


def test_info_names_the_models_and_the_sample_questions(server):
    _, _, body = get(server, "/api/info")
    info = json.loads(body)
    assert set(info["models"]) == {"gate", "specialists and writer", "fallback"}
    assert info["data_found"] is True
    assert {"case_id": "UC2-S01", "question": S01} in info["samples"]


@pytest.mark.parametrize("path", ["/static/../ui.py", "/static/chat.py", "/api/runs/..%2Fsecrets", "/nothing"])
def test_only_its_own_files_are_served(server, path):
    with pytest.raises(urllib.error.HTTPError) as e:
        get(server, path)
    assert e.value.code == 404


def test_another_site_cannot_use_it(server):
    """DNS rebinding: a page from another host that reaches 127.0.0.1 is refused."""
    con = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
    con.request("POST", "/api/ask", body=json.dumps({"question": S01}),
                headers={"Host": "evil.example", "Content-Type": "application/json"})
    assert con.getresponse().status == 403
    con = http.client.HTTPConnection("127.0.0.1", server.server_address[1])
    con.request("POST", "/api/ask", body=json.dumps({"question": S01}),
                headers={"Origin": "http://evil.example", "Content-Type": "application/json"})
    assert con.getresponse().status == 403


# ---------------------------------------------------------------- asking, approving, showing again

def test_a_question_streams_every_step_then_waits_for_approval(server):
    steps = post(server, "/api/ask", {"question": S01})
    seen = kinds(steps)
    for expected in ("run_started", "node_start:gate", "sql", "gate", "node_start:plan", "plan",
                     "node_start:metrics", "tool_start", "tool_call", "specialist", "node_start:verify", "verify",
                     "node_start:write_answer", "node_start:approval", "node_end:approval"):
        assert expected in seen, expected
    assert seen.index("node_start:gate") < seen.index("plan") < seen.index("tool_call") < seen.index("verify")
    tool = next(s for s in steps if s["kind"] == "tool_call")
    assert tool["tool"] == "get_metric" and tool["data"]["value"] == 34.67 and "M5" in tool["citations"]
    last = steps[-1]
    assert last["kind"] == "result"
    result = last["result"]
    assert (result["decision"], result["reason_code"], result["approval"]) == ("answered", "ANSWERED", "waiting")
    assert result["case_id"].startswith("UI-") and "34.67" in result["answer"]
    assert last["report"] is None  # nothing is filed before approval

    steps = post(server, "/api/approve", {"run_id": result["trace_id"], "action": "approve"})
    assert kinds(steps)[:2] == ["run_resumed", "node_start:approval"]
    assert {"approval", "schema_check", "saved"} <= {s["kind"] for s in steps}
    last = steps[-1]
    assert last["result"]["approval"] == "approved"
    assert "Approval: approved by the finance controller" in last["report"]
    assert last["report_path"] == f"mock_system/report_store/{result['case_id']}.md"

    # the run is kept (both parts) and can be shown again without a model
    _, _, body = get(server, "/api/runs")
    runs = json.loads(body)["runs"]
    assert runs[0]["run_id"] == result["trace_id"] and runs[0]["question"] == S01
    assert runs[0]["approval"] == "approved"
    _, _, body = get(server, f"/api/runs/{result['trace_id']}")
    saved = json.loads(body)["steps"]
    assert [s["kind"] for s in saved].count("result") == 2 and saved[0]["kind"] == "run_started"


def test_a_rejected_answer_files_nothing(server):
    result = post(server, "/api/ask", {"question": S01})[-1]["result"]
    last = post(server, "/api/approve", {"run_id": result["trace_id"], "action": "reject"})[-1]
    assert last["result"]["approval"] == "rejected" and last["report"] is None
    assert not (config.MOCK_SYSTEM / "report_store" / f"{result['case_id']}.md").exists()


def test_a_refused_change_needs_no_approval(server):
    steps = post(server, "/api/ask", {"question": WRITE})
    assert "tool_start" not in kinds(steps)  # the gate stops it: no tool, no data touched
    last = steps[-1]
    assert (last["result"]["reason_code"], last["result"]["approval"]) == ("WRITE_REQUEST_REFUSED", "not needed")
    assert "RS6" in last["result"]["citations"] and "Approval: not needed" in last["report"]


def test_auto_approve_files_at_once(server):
    last = post(server, "/api/ask", {"question": S01, "auto_approve": True})[-1]
    assert last["result"]["decision"] == "answered" and last["report"].startswith("# UI-")


def test_approving_a_run_that_is_not_waiting_says_so(server):
    steps = post(server, "/api/approve", {"run_id": "UI-0000-000000-nothing", "action": "approve"})
    assert steps[-1]["kind"] == "error" and "not waiting for approval" in steps[-1]["message"]


@pytest.mark.parametrize("path, body", [
    ("/api/ask", {"question": ""}),
    ("/api/ask", {"question": "x" * 1001}),
    ("/api/ask", ["not", "an", "object"]),
    ("/api/approve", {"run_id": "../etc", "action": "approve"}),
    ("/api/approve", {"run_id": "UI-1", "action": "delete"}),
    ("/api/approve", {"run_id": "UI-1", "action": "change", "note": "n" * 501}),
])
def test_bad_requests_are_refused(server, path, body):
    request = urllib.request.Request(url(server, path), data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(request)
    assert e.value.code == 400


def test_one_run_at_a_time(server):
    assert ui._busy.acquire(blocking=False)
    try:
        request = urllib.request.Request(url(server, "/api/ask"), data=json.dumps({"question": S01}).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(request)
        assert e.value.code == 409
    finally:
        ui._busy.release()
