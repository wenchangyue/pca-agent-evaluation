"""Production format checks must be installed and reject invalid values."""

import ast
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from pca_research_agent.schema_validation import require_format_support


@pytest.mark.parametrize("name,valid,invalid", [
    ("date-time", "2026-09-14T12:30:00Z", "not-a-date"),
    ("date-time", "2026-09-14T12:30:00+02:00", "2026-02-30T12:30:00Z"),
    ("uri", "https://example.org/resource", "not a URI"),
    ("uri", "urn:example:artifact", "/relative/path"),
])
def test_required_formats_validate(name, valid, invalid):
    require_format_support()
    for checker in (FormatChecker(), Draft202012Validator.FORMAT_CHECKER):
        validator = Draft202012Validator(
            {"type": "string", "format": name}, format_checker=checker,
        )
        validator.validate(valid)
        with pytest.raises(ValidationError):
            validator.validate(invalid)


def test_missing_dependency_fails_closed(monkeypatch):
    monkeypatch.delitem(Draft202012Validator.FORMAT_CHECKER.checkers, "uri")
    with pytest.raises(RuntimeError, match="format validators are missing: uri"):
        require_format_support()


def test_production_validator_constructors_supply_format_checker():
    root = Path(__file__).resolve().parents[2] / "src"
    missing = []
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            is_jsonschema_validate = (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "jsonschema" and name == "validate"
            )
            if (name == "Draft202012Validator" or is_jsonschema_validate) and not any(
                keyword.arg == "format_checker" for keyword in node.keywords
            ):
                missing.append(f"{path.relative_to(root)}:{node.lineno}")
    assert not missing, missing
