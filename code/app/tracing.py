"""The current run's identity and its trace: logs/traces/<trace_id>.json, one file per run.

Nodes, model calls, tool calls and verification results each add an event, so a reviewer can
replay a run step by step. The result's trace_id is the file name.

A live viewer (the chat page, app/ui.py) can listen() to a run while it happens. It gets every
trace event, plus detail that stays out of the trace file: each node's start and end, each SQL
query, each model prompt and reply, each tool's data (publish(), and event()'s _live argument).
With no listener, publish() does nothing.
"""
import json
import time
import uuid
from datetime import datetime
from pathlib import Path

from . import config

current = {"trace_id": "", "case_id": "", "started": 0.0, "events": [], "queries": []}
_listeners: list = []  # live viewers: each is called with every event as it happens


def start(case_id: str) -> str:
    """Begin a new run and return its trace ID, e.g. UC2-S01-20261216T101500-1a2b3c."""
    trace_id = f"{case_id}-{datetime.now():%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    current.update(trace_id=trace_id, case_id=case_id, started=time.time(), events=[], queries=[])
    return trace_id


def resume(trace_id: str, case_id: str) -> None:
    """Carry on the trace of a paused run (python -m app approve): its events so far come back."""
    path = config.LOG_DIR / "traces" / f"{trace_id}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    current.update(trace_id=trace_id, case_id=case_id, started=time.time() - old.get("seconds", 0),
                   events=old.get("events", []), queries=[])


def queries() -> list[str]:
    """Every query this run made, in order, without repeats (the result's `queries`, RS3)."""
    return list(dict.fromkeys(current["queries"]))


def event(kind: str, _live: dict | None = None, **data) -> None:
    """Add one step to the trace, stamped with seconds since the run began. `_live` is extra detail
    for a live viewer only (a model's prompt, a tool's data): it is not written to the trace file."""
    step = {"t": round(time.time() - current["started"], 3), "kind": kind, **data}
    current["events"].append(step)
    _send({**step, **(_live or {})})


def publish(kind: str, **data) -> None:
    """A step only a live viewer sees (a node starting, one SQL query, a model call starting)."""
    if _listeners:
        _send({"t": round(time.time() - current["started"], 3), "kind": kind, **data})


def listen(viewer) -> None:
    """Call viewer(step) with every step from now on, until unlisten(viewer)."""
    _listeners.append(viewer)


def unlisten(viewer) -> None:
    if viewer in _listeners:
        _listeners.remove(viewer)


def _send(step: dict) -> None:
    for viewer in list(_listeners):
        try:
            viewer(step)
        except Exception:  # a viewer never stops a run
            pass


def save(result: dict, extra: dict | None = None) -> Path:
    """Write the trace file next to the others and return its path."""
    path = config.LOG_DIR / "traces" / f"{current['trace_id']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    trace = {"trace_id": current["trace_id"], "case_id": current["case_id"],
             "seconds": round(time.time() - current["started"], 2), **(extra or {}),
             "result": result, "events": current["events"]}
    path.write_text(json.dumps(trace, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path
