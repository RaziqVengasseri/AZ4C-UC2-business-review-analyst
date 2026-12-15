"""Part 4: the tool envelope and the model layer (no network calls here)."""
import json

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool

from app import llm, metrics, tools


def test_metric_tool_returns_the_envelope():
    env = tools.call("get_metric", {"measure": "gross_margin_pct", "period": "August 2026", "region": "south"})
    assert env["ok"] and env["error"] is None
    assert env["data"]["value"] == 34.67 and env["data"]["period"] == "August 2026"
    assert {"order_lines", "returns", "M5"} <= set(env["citations"])
    assert env["queries"] and env["queries"][0].startswith("WITH ledger AS")


def test_missing_months_are_data_not_held():
    env = tools.call("get_metric", {"measure": "net_revenue", "period": "October 2026"})
    assert not env["ok"] and env["error"]["kind"] == "data_not_held"
    assert "October 2026" in env["error"]["message"] and "RS5" in env["citations"]


def test_bad_arguments_are_bad_requests():
    assert tools.call("get_metric", {"measure": "profit", "period": "August 2026"})["error"]["kind"] == "bad_request"
    assert tools.call("get_metric", {"measure": "net_revenue", "period": "last year"})["error"]["kind"] == "bad_request"
    assert tools.call("no_such_tool", {})["error"]["kind"] == "bad_request"


def test_a_crash_is_technical_never_missing_data(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(metrics, "get_metric", boom)
    env = tools.call("get_metric", {"measure": "net_revenue", "period": "August 2026"})
    assert env["error"]["kind"] == "technical"


def test_rank_tool_cites_the_calendar_for_quarters():
    env = tools.call("rank", {"measure": "net_revenue", "period": "Q1 FY27", "by": "channel"})
    leader = env["data"]["leader"]
    assert (leader["channel"], leader["value"], leader["rank"]) == ("Modern Trade", 43055486.49, 1)
    assert leader["share_pct"] == round(43055486.49 / env["data"]["value"] * 100, 2)  # its share of the total
    assert "finance_calendar" in env["citations"]


def test_compare_periods_defaults_to_the_previous_period():
    env = tools.call("compare_periods", {"measure": "gross_margin_pct", "period": "September 2026", "region": "South"})
    d = env["data"]
    assert (d["base"]["period"], d["current"]["value"], d["change"], d["direction"]) == ("August 2026", 20.25, -14.42, "down")
    yoy = tools.call("compare_periods", {"measure": "net_revenue", "period": "September 2026", "comparison": "year_on_year"})
    assert yoy["data"]["base"]["period"] == "September 2025"


def test_bridge_tool_says_which_year_it_assumed_and_cites_the_promotion():
    env = tools.call("margin_bridge", {"period": "September", "region": "South"})
    assert env["ok"] and "September 2026" in env["data"]["period_note"]
    assert "PR-11" in env["citations"] and "RS2" in env["citations"]


def test_note_tool_cites_rs9_when_it_ignored_an_instruction():
    env = tools.call("check_manager_note", {"region": "North", "month": "September 2026"})
    assert {"2026-09_north", "docs/commentary/2026-09_north.md", "RS4", "RS9"} <= set(env["citations"])


def test_target_and_promotion_tools():
    row = tools.call("revenue_against_target", {"period": "September 2026", "region": "West"})["data"]["rows"][0]
    assert row["gap"] == -91110.44
    env = tools.call("promotion_cost", {"promo_id": "pr-11"})
    assert env["data"]["total_promotion_cost"] == 1214436.82 and "PR-11" in env["citations"]


def test_models_see_tools_without_sql():
    for t in tools.TOOLS.values():
        convert_to_openai_tool(t)  # every schema converts for bind_tools
    content = json.loads(tools.TOOLS["get_metric"].invoke({"measure": "net_revenue", "period": "July 2026"}))
    assert content["data"]["value"] == 26637330.05 and "queries" not in content


def test_models_are_built_per_role_with_fallbacks(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-not-a-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-not-a-key")
    monkeypatch.delenv("ORCHESTRATOR_MODEL", raising=False)
    chain = llm.chat("orchestrator")
    assert len(chain.fallbacks) == 2  # the fallback model, then the other provider
    assert llm.spec_for("specialist").startswith("google_genai:")
    with pytest.raises(ValueError):
        llm.build("openai:gpt-4o")  # only Groq and Gemini
