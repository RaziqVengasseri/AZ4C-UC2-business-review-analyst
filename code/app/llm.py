"""The chat models, one per role, built from .env with LangChain's init_chat_model.

Each role has one .env setting, written "provider:model":
    ORCHESTRATOR_MODEL  the gate: one call per question            (default groq:openai/gpt-oss-120b)
    SPECIALIST_MODEL    the three agents and the answer text       (default google_genai:gemini-3.5-flash-lite)
    FALLBACK_MODEL      used when a role's own model fails         (default groq:qwen/qwen3.8-27b)

Every model is asked for temperature 0 (Gemini 3 models use fixed sampling and ignore it; the
numbers and decisions are code, so answers stay consistent anyway). The provider's SDK retries
rate limits (429) and server errors with exponential backoff (max_retries). If a model still
fails, .with_fallbacks() tries the fallback model, then the other role's model (the other provider).
Keys and addresses come only from GROQ_API_KEY, GROQ_BASE_URL, GEMINI_API_KEY, GEMINI_BASE_URL.
Every call is written to logs/llm_calls.jsonl and to the run's trace by LLMCallLogger.
"""
import json
import os
import time
import warnings
from datetime import datetime, timezone

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import BaseCallbackHandler

from . import config, tracing

ROLES = {"orchestrator": "ORCHESTRATOR_MODEL", "specialist": "SPECIALIST_MODEL", "fallback": "FALLBACK_MODEL"}
DEFAULTS = {
    "ORCHESTRATOR_MODEL": "groq:openai/gpt-oss-120b",
    "SPECIALIST_MODEL": "google_genai:gemini-3.5-flash-lite",
    "FALLBACK_MODEL": "groq:qwen/qwen3.8-27b",
}
MAX_RETRIES = 4  # SDK retries with exponential backoff on 429 and 5xx
TIMEOUT_SECONDS = 90
QWEN_MAX_TOKENS = 900  # Groq's on-demand tier allows Qwen 1,000 output tokens a minute; asking for more is refused
LLM_LOG = config.LOG_DIR / "llm_calls.jsonl"

# Gemini 3 notes that it ignores temperature (fixed sampling): known and expected, so not printed on every run
warnings.filterwarnings("ignore", message=r".*fixed sampling defaults.*")
warnings.filterwarnings("ignore", message=r".*is served by.*")


class LLMCallLogger(BaseCallbackHandler):
    """One JSON line per model call: which node, which model, how long, tokens, ok or error.
    A live viewer (the chat page) also sees each call's prompt and reply; the log files don't."""

    def __init__(self):
        self.started: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, tags=None, metadata=None, **kwargs):
        params = kwargs.get("invocation_params") or {}
        self.started[run_id] = {
            "t0": time.perf_counter(),
            "node": (metadata or {}).get("node", ""),
            "model": (metadata or {}).get("model") or params.get("model") or params.get("model_name", ""),
            "messages": len(messages[0]) if messages else 0,
        }
        start = self.started[run_id]
        tracing.publish("llm_start", node=start["node"], model=start["model"],
                        prompt=[preview(m) for m in (messages[0] if messages else [])])

    def on_llm_end(self, response, *, run_id, **kwargs):
        start = self.started.pop(run_id, {})
        message = getattr(response.generations[0][0], "message", None) if response.generations else None
        usage = getattr(message, "usage_metadata", None) or {}
        self._write(start, status="ok",
                    input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                    tool_calls=[c["name"] for c in getattr(message, "tool_calls", None) or []],
                    _live={"reply": preview(message) if message is not None else None})

    def on_llm_error(self, error, *, run_id, **kwargs):
        start = self.started.pop(run_id, {})
        self._write(start, status="error", error=f"{type(error).__name__}: {str(error)[:300]}")

    def _write(self, start: dict, _live: dict | None = None, **fields):
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "trace_id": tracing.current["trace_id"], "case_id": tracing.current["case_id"],
            "node": start.get("node", ""), "model": start.get("model", ""),
            "ms": round((time.perf_counter() - start["t0"]) * 1000) if "t0" in start else None,
            **fields,
        }
        tracing.event("llm_call", _live=_live,
                      **{k: v for k, v in record.items() if k not in ("ts", "trace_id", "case_id")})
        LLM_LOG.parent.mkdir(parents=True, exist_ok=True)
        with LLM_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


PREVIEW_CHARS = 6000  # a long prompt (the gate's lists of regions, promotions...) is cut for the viewer


def preview(message) -> dict:
    """One chat message for a live viewer: its role, text, and any tool calls it makes."""
    text = text_of(message)
    item = {"role": getattr(message, "type", "message"),
            "text": text if len(text) <= PREVIEW_CHARS else text[:PREVIEW_CHARS] + f" … [{len(text):,} characters]"}
    if getattr(message, "tool_calls", None):
        item["tool_calls"] = [{"name": c.get("name"), "args": c.get("args")} for c in message.tool_calls]
    return item


LOGGER = LLMCallLogger()


def spec_for(role: str) -> str:
    var = ROLES[role]
    return os.environ.get(var) or DEFAULTS[var]


def build(spec: str):
    """One chat model from "provider:model". Only Groq and Gemini are allowed."""
    provider, _, name = spec.partition(":")
    if provider == "groq":
        extra = {"api_key": os.environ.get("GROQ_API_KEY"), "base_url": os.environ.get("GROQ_BASE_URL")}
        if "gpt-oss" in name:
            extra["reasoning_effort"] = "low"  # short hidden reasoning: faster, fewer tokens
        elif "qwen" in name:
            extra.update(reasoning_effort="none", max_tokens=QWEN_MAX_TOKENS)
    elif provider == "google_genai":
        extra = {"api_key": os.environ.get("GEMINI_API_KEY"), "base_url": os.environ.get("GEMINI_BASE_URL")}
        # least hidden thinking: the tools do the reasoning, and it makes each call several times faster
        if name.startswith("gemini-2"):
            extra["thinking_budget"] = 0
        else:
            extra["thinking_level"] = "minimal"
    else:
        raise ValueError(f"{spec!r}: use a groq: or google_genai: model")
    return init_chat_model(spec, temperature=0, max_retries=MAX_RETRIES, timeout=TIMEOUT_SECONDS,
                           callbacks=[LOGGER], **extra)


def text_of(message) -> str:
    """A reply's text. Gemini returns a list of parts ({"type": "text", "text": ...}); Groq a string."""
    content = message.content
    if isinstance(content, list):
        content = " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content).strip()


def check() -> list[str]:
    """Ping each role's model once (python -m app check-models). Prints no keys."""
    lines = []
    for role in ROLES:
        spec = spec_for(role)
        try:
            reply = build(spec).invoke("Reply with the single word OK.", config={"metadata": {"node": "check"}})
            lines.append(f"{role:12} {spec:40} OK ({text_of(reply)[:20]!r})")
        except Exception as e:
            lines.append(f"{role:12} {spec:40} FAILED: {type(e).__name__}: {str(e)[:160]}")
    return lines


def chat(role: str, prepare=None):
    """The role's model, prepared (e.g. bind_tools or with_structured_output), with fallbacks:
    first FALLBACK_MODEL, then the other role's model (the other provider)."""
    prepare = prepare or (lambda model: model)
    other = "specialist" if role == "orchestrator" else "orchestrator"
    specs = list(dict.fromkeys([spec_for(role), spec_for("fallback"), spec_for(other)]))
    chain = [prepare(build(spec)).with_config(metadata={"model": spec}) for spec in specs]
    return chain[0].with_fallbacks(chain[1:])
