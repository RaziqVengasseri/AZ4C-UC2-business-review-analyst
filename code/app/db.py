"""Read-only gateway to the sales database. Every query in the app goes through query().

Three safety rules live here:
1. The file is opened read-only (SQLite URI mode=ro, plus PRAGMA query_only), so nothing
   can change the source data (RS6).
2. Values are passed as parameters, never pasted into the SQL text. The SQL itself is written
   in our own code; a model never writes SQL.
3. Every query is appended to mock_system/audit/query_log.jsonl, and collected for the run's
   `queries` field, with its parameters filled in so the controller can rerun it (RS3).
"""
import json
import sqlite3
import time
from contextlib import closing, contextmanager
from datetime import datetime, timezone

from . import config

AUDIT_LOG = config.MOCK_SYSTEM / "audit" / "query_log.jsonl"

_run = {"run_id": "", "case_id": ""}  # which run the audit lines belong to
_collectors: list[list[str]] = []  # open collect() blocks; each gets the text of every query


def set_run(run_id: str, case_id: str) -> None:
    """Tag the audit lines that follow with this run."""
    _run.update(run_id=run_id, case_id=case_id)


@contextmanager
def collect():
    """Collect the text of every query run inside the with-block:

        with db.collect() as ran:
            rows = db.query(...)
        # ran == ["SELECT ... "]
    """
    ran: list[str] = []
    _collectors.append(ran)
    try:
        yield ran
    finally:
        _collectors.remove(ran)


def connect() -> sqlite3.Connection:
    path = config.db_path()
    if not path.is_file():
        raise FileNotFoundError(f"sales database not found at {path}: set DATA_DIR to the data pack folder")
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only = ON")
    return con


def query(sql: str, params: tuple | list = (), purpose: str = "") -> list[dict]:
    """Run one SELECT with parameters and return the rows as dicts."""
    if not sql.lstrip().upper().startswith(("SELECT", "WITH")):
        raise ValueError("the gateway runs SELECT queries only")
    started = time.perf_counter()
    with closing(connect()) as con:
        rows = [dict(row) for row in con.execute(sql, list(params))]
    text = as_text(sql, params)
    for ran in _collectors:
        ran.append(text)
    _audit({
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": _run["run_id"],
        "case_id": _run["case_id"],
        "purpose": purpose,
        "sql": text,
        "rows": len(rows),
        "ms": round((time.perf_counter() - started) * 1000, 1),
    })
    return rows


def as_text(sql: str, params: tuple | list = ()) -> str:
    """The query on one line with its parameters filled in, ready to paste into any SQLite tool."""
    parts = " ".join(sql.split()).split("?")
    if len(parts) - 1 != len(params):
        return " ".join(sql.split()) + f" -- params: {list(params)}"
    text = parts[0]
    for value, part in zip(params, parts[1:]):
        text += _literal(value) + part
    return text


def _literal(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, (int, float)):
        return repr(value)
    return "'" + str(value).replace("'", "''") + "'"


def _audit(record: dict) -> None:
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    with AUDIT_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
