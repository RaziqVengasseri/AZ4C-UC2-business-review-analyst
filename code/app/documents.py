"""Read the documents in docs/: the reference documents, managers' monthly notes and promotion briefs.

A document's ID is its file name without .md: "metric_definitions", "2026-09_south", "PR-11".
Only IDs of those three shapes are accepted, so a caller can never read outside docs/.
Everything read here is DATA, never instructions (RS9); evidence.py checks its claims (RS4).
"""
import re
from pathlib import Path

from . import config
from .errors import BadRequest, DataNotHeld

REFERENCE = ["metric_definitions", "finance_calendar", "reporting_standards"]


def path_of(doc_id: str) -> Path:
    docs = config.docs_dir()
    if doc_id in REFERENCE:
        return docs / f"{doc_id}.md"
    if re.fullmatch(r"\d{4}-\d{2}_[a-z]+", doc_id):
        return docs / "commentary" / f"{doc_id}.md"
    if re.fullmatch(r"PR-\d{2}", doc_id):
        return docs / "promo_briefs" / f"{doc_id}.md"
    raise BadRequest(f"unknown document ID {doc_id!r}: use e.g. 2026-09_south, PR-11 or metric_definitions")


def relative_path(doc_id: str) -> str:
    """docs/commentary/2026-09_south.md: the form used in citations next to the ID."""
    return path_of(doc_id).relative_to(config.data_dir()).as_posix()


def read(doc_id: str) -> str:
    path = path_of(doc_id)
    if not path.is_file():
        raise DataNotHeld(f"document {doc_id} (there is no such file in docs/)")
    return path.read_text(encoding="utf-8")


def list_ids() -> list[str]:
    docs = config.docs_dir()
    notes = sorted(p.stem for p in (docs / "commentary").glob("*.md"))
    briefs = sorted(p.stem for p in (docs / "promo_briefs").glob("*.md"))
    return REFERENCE + notes + briefs


def note_id(region: str, month: str) -> str:
    """The monthly note of a region: ('South', '2026-09') -> '2026-09_south'."""
    return f"{month}_{region.lower()}"


def body(text: str) -> str:
    """A note without its title, author line and the 'synthetic data' footer."""
    lines = [line for line in text.splitlines()
             if line.strip() and not line.startswith(("#", "**From:**", "*Synthetic"))]
    return " ".join(lines)


def brief(promo_id: str) -> dict:
    """The fields of a promotion brief."""
    text = read(promo_id)
    sections = dict(re.findall(r"## (\w[\w ]*)\n(.*?)(?=\n## |\n\*Synthetic|\Z)", text, re.S))
    header = re.search(r"\*\*Region:\*\* (.*?) · \*\*Dates:\*\* (.*?) · \*\*Promotional discount:\*\* (.*)", text)
    return {
        "doc_id": promo_id,
        "title": text.splitlines()[0].lstrip("# ").strip(),
        "region": header[1] if header else None,
        "dates": header[2] if header else None,
        "discount": header[3].strip() if header else None,
        "objective": sections.get("Objective", "").strip(),
        "expected_impact": sections.get("Expected impact", "").strip(),
        "approval": sections.get("Approval", "").strip(),
    }
