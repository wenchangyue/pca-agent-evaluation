"""Offline diagnostic checks; synthetic credentials never authorize live actions."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "first_literature_readiness",
    Path(__file__).resolve().parents[2] / "scripts/check_first_literature_readiness.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def root(tmp_path):
    (tmp_path / "schemas").mkdir()
    (tmp_path / "schemas/example.json").write_text("{}", encoding="utf-8")
    baseline = tmp_path / MODULE.BASELINE
    baseline.parent.mkdir(parents=True)
    baseline.write_text(json.dumps({"files": {
        "schemas/example.json": hashlib.sha256(b"{}").hexdigest(),
    }}), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("email,configured", [
    ("", False), ("invalid", False), (" a@b.org", False),
    ("researcher@example.invalid", True),
])
def test_credentials_do_not_authorize_execution(root, monkeypatch, email, configured):
    monkeypatch.setenv("NCBI_EMAIL", email)
    monkeypatch.setenv("NCBI_API_KEY", "synthetic-private-value")
    report = MODULE.inspect_readiness(root)
    assert report["status"] == "OFFLINE_CHECKS_PASS"
    assert report["credentials"]["contact_email_configured"] is configured
    assert report["credentials"]["api_key_configured"] is True
    assert not report["network_authorized"]
    assert not report["model_execution_authorized"]
    assert "synthetic-private-value" not in json.dumps(report)
    assert "researcher@example.invalid" not in json.dumps(report)


@pytest.mark.parametrize("change", ["modify", "add", "remove", "symlink"])
def test_schema_baseline_is_exact(root, change):
    path = root / "schemas/example.json"
    if change == "modify":
        path.write_text('{"type":"object"}', encoding="utf-8")
    elif change == "add":
        path.with_name("new.json").write_text("{}", encoding="utf-8")
    else:
        path.unlink()
        if change == "symlink":
            target = root / "target.json"
            target.write_text("{}", encoding="utf-8")
            path.symlink_to(target)
    assert MODULE.inspect_readiness(root)["status"] == "BLOCKED"
