from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from scripts import validate_project_governance as governance

ROOT = Path(__file__).resolve().parents[2]


def test_project_governance_contract() -> None:
    completed = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_project_governance.py")],
        cwd=ROOT,
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_state_authoritative_paths_and_current_counts_are_verified() -> None:
    state_text = (ROOT / "STATE.md").read_text(encoding="utf-8")
    errors: list[str] = []

    checked_paths = governance._validate_state_paths(state_text, errors)
    governance._validate_snapshot_facts(state_text, errors)

    assert checked_paths >= 10
    assert "docs/specs/PUBLIC_DATASET_AUDIT_INTEGRATION_V0.md" in (
        governance._state_path_tokens(state_text)
    )
    assert errors == []


def test_history_files_are_not_treated_as_current_route_sources() -> None:
    assert governance._is_history_file(ROOT / "PROJECT_LOG.md")
    assert governance._is_history_file(ROOT / "DECISIONS.md")
    assert not governance._is_history_file(ROOT / "AGENTS.md")


def test_forbidden_state_patterns_are_line_anchored() -> None:
    legitimate_current_text = "- 当前外部审核费用预算仍需研究者决定。\n- 示例字符串 `- [x]`。"
    historical_heading = "## 变更历史\n"

    assert not any(
        pattern.search(legitimate_current_text)
        for pattern, _label in governance.FORBIDDEN_STATE_PATTERNS
    )
    assert any(
        pattern.search(historical_heading)
        for pattern, _label in governance.FORBIDDEN_STATE_PATTERNS
    )


def test_snapshot_byte_limit_is_enforced(monkeypatch) -> None:
    state_bytes = len((ROOT / "STATE.md").read_bytes())
    monkeypatch.setattr(governance, "MAX_STATE_BYTES", state_bytes - 1)
    errors, metrics = governance.validate()
    assert metrics["state_bytes"] == state_bytes
    assert any("bytes; maximum" in error for error in errors)


def test_missing_current_rule_section_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(governance, "AGENTS_HEADINGS", ("## Missing required rule",))
    errors, _metrics = governance.validate()
    assert "AGENTS.md missing heading: ## Missing required rule" in errors


def test_research_agent_anchors_and_retired_queue_are_checked() -> None:
    valid = "D-255 前列腺癌专用科研 Agent 宿主 LLM 举例不缩小产品范围 同一 LLM"
    errors: list[str] = []
    governance._validate_current_direction(valid, valid, errors)
    assert errors == []
    governance._validate_current_direction(valid + " D252_SCOPED_BOUNDARY_PREPARED", "", errors)
    assert any("retired literature queue" in error for error in errors)
    assert any("missing research-agent-direction anchor" in error for error in errors)


def test_supporting_document_requires_explicit_authority_boundary(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(governance, "ROOT", tmp_path)
    for relative in (*governance.CURRENT_DESIGN_FILES, "DECISIONS.md", "PROJECT_LOG.md"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Current\n")
    reference = tmp_path / "docs/old_plan.md"
    reference.write_text("# Old plan\n")
    errors: list[str] = []
    governance._validate_document_authority(errors)
    assert any("reference-only boundary" in error for error in errors)
    reference.write_text(governance.REFERENCE_MARKER + "\n# Old plan\n")
    errors.clear()
    governance._validate_document_authority(errors)
    assert not errors


def test_current_scope_reference_marker_is_accepted(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(governance, "ROOT", tmp_path)
    for relative in (*governance.CURRENT_DESIGN_FILES, "DECISIONS.md", "PROJECT_LOG.md"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Current\n")
    (tmp_path / "docs/audit.md").write_text("<!-- REFERENCE_ONLY: D-255 -->\n# Audit\n")
    errors: list[str] = []
    governance._validate_document_authority(errors)
    assert not errors
