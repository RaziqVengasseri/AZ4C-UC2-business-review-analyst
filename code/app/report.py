"""Save: check the result against the schema, then file it in the mock report store.

A result is written only if it passes schema/result.schema.json. The report goes to
mock_system/report_store/<case_id>.md: the system's only business write. Every query is
already in mock_system/audit/query_log.jsonl (db.py).
"""
import json
from pathlib import Path

import jsonschema

from . import config


def schema() -> dict:
    for folder in (config.data_dir(), config.REPO_DIR):
        path = folder / "schema" / "result.schema.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("schema/result.schema.json not found under DATA_DIR or the repository")


def schema_problems(result: dict) -> list[str]:
    validator = jsonschema.Draft202012Validator(schema())
    return [f"{'/'.join(map(str, e.path)) or 'result'}: {e.message}" for e in validator.iter_errors(result)]


def file_report(result: dict, question: str, approval: str) -> Path:
    """Write the answer as Markdown for the leadership report."""
    path = config.MOCK_SYSTEM / "report_store" / f"{result['case_id']}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# {result['case_id']}: {question}",
        "",
        f"- Decision: {result['decision']} ({result['reason_code']})",
        f"- Approval: {approval}",
        f"- Run status: {result.get('run_status', 'ok')}",
        f"- Trace: {result['trace_id']}",
        "",
        "## Answer",
        "",
        result.get("answer", ""),
    ]
    if result.get("figures"):
        lines += ["", "## Figures", "", "| Figure | Value |", "| --- | --- |"]
        lines += [f"| {name} | {value:,.2f} |" for name, value in result["figures"].items()]
    lines += ["", "## Citations", "", ", ".join(result.get("citations", []))]
    if result.get("queries"):
        lines += ["", "## Queries (RS3)", ""] + [f"{i}. `{q}`" for i, q in enumerate(result["queries"], 1)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
