import importlib.util
import json
from pathlib import Path

import pytest
from jsonschema import FormatChecker

SPEC = importlib.util.spec_from_file_location(
    "format_inventory", Path(__file__).resolve().parents[2]
    / "scripts/inventory_format_preflight.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_inventory_records_nested_sites_and_hashes_without_values(tmp_path):
    (tmp_path / "schemas").mkdir()
    (tmp_path / "runs").mkdir()
    schema = {"$defs": {"nested/key": {"type": "string", "format": "date-time"}},
              "anyOf": [{"format": "uri", "pattern": ".+"}]}
    (tmp_path / "schemas/test.json").write_text(json.dumps(schema))
    artifact = tmp_path / "runs/artifact.json"
    artifact.write_text('{"value":"synthetic-private-value"}')
    before = artifact.read_bytes()
    report = MODULE.inventory(tmp_path)
    assert len(report["format_sites"]) == 2
    assert report["format_sites"][0]["pointer"] == "/$defs/nested~1key"
    assert report["status"] == "INCOMPLETE_NOT_COMPATIBILITY_APPROVAL"
    assert "synthetic-private-value" not in json.dumps(report)
    assert artifact.read_bytes() == before
    assert len(report["inputs"]) == 2


def test_inventory_reports_unread_symlink_and_bad_json(tmp_path):
    (tmp_path / "runs").mkdir()
    target = tmp_path / "runs/bad.json"
    target.write_text("not json")
    (tmp_path / "runs/link.json").symlink_to(target)
    report = MODULE.inventory(tmp_path)
    assert {item["reason"] for item in report["read_failures"]} == {
        "INVALID_JSON", "SYMLINK_NOT_READ",
    }


def test_comparison_requires_registered_validators(tmp_path, monkeypatch):
    monkeypatch.setattr(MODULE, "FormatChecker", lambda: FormatChecker(formats=[]))
    with pytest.raises(RuntimeError, match="validators are required"):
        MODULE.compare_formats(tmp_path)


def test_comparison_reports_candidates_without_exposing_values(tmp_path, monkeypatch):
    # Deterministic test doubles exercise audit plumbing, not RFC correctness.
    checker = FormatChecker(formats=[])
    checker.checks("date-time")(lambda value: value == "2026-09-14T12:00:00Z")
    checker.checks("uri")(lambda value: value == "https://example.org/resource")
    monkeypatch.setattr(MODULE, "FormatChecker", lambda: checker)
    (tmp_path / "schemas").mkdir()
    (tmp_path / "runs").mkdir()
    schema = {"type": "object", "additionalProperties": False,
              "required": ["when"], "properties": {
                  "when": {"type": "string", "format": "date-time"}}}
    for name in ("one", "ambiguous"):
        (tmp_path / "schemas" / f"{name}.json").write_text(json.dumps(schema))
    source = tmp_path / "runs/bad.json"
    source.write_text('{"when":"synthetic-confidential-invalid-date"}')
    (tmp_path / "runs/unmatched.json").write_text('{"other":true}')
    before = source.read_bytes()
    report = MODULE.compare_formats(tmp_path)
    summary = report["comparison_summary"]
    assert summary == {
        "artifacts_examined": 2, "artifacts_with_candidates": 1,
        "artifacts_without_candidates": 1, "artifacts_with_new_errors": 1,
        "artifacts_with_audit_errors": 0, "changed_input_count": 0,
    }
    row = report["candidate_comparisons"][0]
    assert row["binding_status"] == "UNVERIFIED_CANDIDATES"
    assert len(row["candidates"]) == 2
    assert row["candidates"][0]["new_errors"][0]["keyword"] == "format"
    assert "synthetic-confidential" not in json.dumps(report)
    assert source.read_bytes() == before
    assert report["status"] == "INCOMPLETE_NOT_COMPATIBILITY_APPROVAL"


def test_comparison_does_not_fetch_remote_schema(tmp_path, monkeypatch):
    checker = FormatChecker(formats=[])
    checker.checks("date-time")(lambda value: value == "2026-09-14T12:00:00Z")
    checker.checks("uri")(lambda value: value == "https://example.org/resource")
    monkeypatch.setattr(MODULE, "FormatChecker", lambda: checker)
    (tmp_path / "schemas").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "schemas/remote.json").write_text(
        '{"$ref":"https://example.invalid/not-allowed"}'
    )
    (tmp_path / "runs/input.json").write_text('{}')
    report = MODULE.compare_formats(tmp_path)
    assert report["comparison_summary"]["artifacts_with_audit_errors"] == 1
    assert report["comparison_summary"]["artifacts_without_candidates"] == 1
