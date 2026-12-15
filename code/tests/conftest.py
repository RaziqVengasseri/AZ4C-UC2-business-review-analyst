"""Shared test setup: unit tests must not write to the real audit log in mock_system/."""
import pytest

from app import db


@pytest.fixture(autouse=True)
def audit_log_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(db, "AUDIT_LOG", tmp_path / "query_log.jsonl")
    return tmp_path / "query_log.jsonl"
