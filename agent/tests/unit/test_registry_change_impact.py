from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from scripts.registry_change_impact import (
    DIRECTORIES,
    ScanError,
    build_report,
    main,
    registry_snapshot,
)


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path, Path]:
    before, after, artifacts = (tmp_path / name for name in ("before", "after", "artifacts"))
    for kind, directory in DIRECTORIES.items():
        filename = "selection.json" if kind == "policies" else "example.json"
        _write(before / directory / filename, {"version": "0.1.0", "id": kind})
    shutil.copytree(before, after)
    artifacts.mkdir()
    return before, after, artifacts


def _argv(roots: tuple[Path, Path, Path]) -> list[str]:
    return ["--before", str(roots[0]), "--after", str(roots[1]), "--artifacts-root", str(roots[2])]


def test_runtime_hashes_match_real_registry_properties() -> None:
    from pca_research_agent.capabilities.registry import CapabilityRegistry

    root = Path(__file__).resolve().parents[2]
    snapshot = registry_snapshot(root)
    runtime = CapabilityRegistry()
    assert snapshot["issues"] == []
    assert snapshot["binding_hashes"] == {
        "capabilities": runtime.registry_sha256,
        "playbooks": runtime.playbook_registry_sha256,
        "selection_policy": runtime.selection_policy_registry_sha256,
    }
    assert snapshot["directory_hashes"]["policies"] != runtime.selection_policy_registry_sha256


def test_unrelated_playbook_addition_impacts_full_directory_binding(roots) -> None:
    before, after, artifacts = roots
    digest = registry_snapshot(before)["binding_hashes"]["playbooks"]
    _write(artifacts / "prior.json", {"playbook_registry_sha256": digest})
    _write(after / DIRECTORIES["playbooks"] / "unrelated.json", {"version": "0.1.0"})
    report = build_report(*roots)
    assert report["counts"]["introduced_by_change_files"] == 1
    assert report["counts"]["affected_unique_files"] == 1
    assert report["affected_files"][0]["bindings"][0]["classification"] == "introduced_by_change"
    assert report["changed_files"][0]["before_sha256"] is None
    assert main(_argv(roots)) == 1


def test_same_version_descriptor_change_and_nested_binding_dedup(roots) -> None:
    before, after, artifacts = roots
    digest = registry_snapshot(before)["binding_hashes"]["capabilities"]
    _write(artifacts / "prior.json", {"registry_sha256": digest,
                                     "nested": [{"registry_sha256": digest}]})
    _write(after / DIRECTORIES["capabilities"] / "example.json",
           {"version": "0.1.0", "id": "capabilities", "description": "changed"})
    report = build_report(*roots)
    assert report["changed_files"][0]["same_version"] is True
    assert report["counts"]["reference_occurrences"] == 2
    assert report["counts"]["affected_unique_files"] == 1
    assert len(report["affected_files"][0]["bindings"]) == 1
    assert len(report["affected_files"][0]["bindings"][0]["pointers"]) == 2


def test_unchanged_and_no_references_never_claim_clean(roots) -> None:
    digest = registry_snapshot(roots[0])["binding_hashes"]["capabilities"]
    _write(roots[2] / "prior.json", {"capability_registry_sha256": digest})
    report = build_report(*roots)
    assert report["changed_files"] == []
    assert report["counts"]["affected_unique_files"] == 0
    assert report["scope_limited"] is True
    assert main(_argv(roots)) == 0
    (roots[2] / "prior.json").unlink()
    report = build_report(*roots)
    assert report["counts"]["files_with_hash_references"] == 0
    assert any("does not mean clean" in line for line in report["limits"])


def test_preexisting_mismatch_is_not_introduced_by_change(roots) -> None:
    _write(roots[2] / "prior.json", {"selection_policy_registry_sha256": "f" * 64})
    report = build_report(*roots)
    assert report["counts"]["preexisting_mismatch_files"] == 1
    assert report["counts"]["introduced_by_change_files"] == 0


def test_selection_policy_uses_file_not_directory_hash(roots) -> None:
    digest = registry_snapshot(roots[0])["binding_hashes"]["selection_policy"]
    _write(roots[2] / "prior.json", {"selection_policy_registry_sha256": digest})
    _write(roots[1] / DIRECTORIES["policies"] / "other.json", {"version": "0.1.0"})
    report = build_report(*roots)
    assert report["registry_directory_hashes"]["before"]["policies"] != report["registry_directory_hashes"]["after"]["policies"]
    assert report["affected_files"] == []


def test_malformed_oversize_and_symlink_are_incomplete(roots) -> None:
    artifacts = roots[2]
    (artifacts / "malformed.json").write_text('{"secret":')
    (artifacts / "large.json").write_text('"' + "s" * 256 + '"')
    (artifacts / "linked.json").symlink_to(roots[0] / DIRECTORIES["capabilities"] / "example.json")
    (artifacts / "linked-directory").symlink_to(roots[0], target_is_directory=True)
    report = build_report(*roots, max_bytes=128)
    assert report["incomplete"] is True
    assert {item["code"] for item in report["issues"]} == {"MALFORMED_JSON", "OVERSIZE", "SYMLINK_NOT_FOLLOWED"}
    assert report["counts"]["incomplete_items"] == 4
    assert "secret" not in json.dumps(report)
    assert main(_argv(roots) + ["--max-file-bytes", "128"]) == 2


def test_unreadable_is_reported_without_source_exception_text(roots, monkeypatch) -> None:
    path = roots[2] / "private.json"
    _write(path, {})
    original = os.open

    def fail_private(target, *args, **kwargs):
        if Path(target) == path:
            raise PermissionError("do not expose this content")
        return original(target, *args, **kwargs)

    monkeypatch.setattr(os, "open", fail_private)
    report = build_report(*roots)
    assert report["issues"] == [{"source": "artifacts", "path": "private.json", "code": "UNREADABLE"}]
    assert "do not expose" not in json.dumps(report)


def test_unsupported_descriptor_references_are_visible(roots) -> None:
    _write(roots[2] / "descriptor-only.json", {"capability_descriptor_sha256": "a" * 64,
           "nested": {"selected_capability_descriptors_sha256": {"private": "b" * 64}}})
    report = build_report(*roots)
    assert report["counts"]["unsupported_binding_files"] == 1
    assert report["counts"]["files_with_hash_references"] == 0
    assert report["recognized_binding_types_complete"] is False
    assert report["scope_only"] == "three_full_registry_bindings"
    assert len(report["files_with_unsupported_bindings"][0]["fields"]) == 2


@pytest.mark.parametrize("root_index", [0, 1, 2])
def test_output_cannot_write_inside_any_input_root(roots, root_index) -> None:
    output = roots[root_index] / "output.json"
    assert main(_argv(roots) + ["--output", str(output)]) == 2
    assert not output.exists()


def test_output_is_exclusive_and_input_bytes_unchanged(roots, tmp_path) -> None:
    before = {str(p): p.read_bytes() for root in roots for p in root.rglob("*.json")}
    output = tmp_path / "report.json"
    assert main(_argv(roots) + ["--output", str(output)]) == 0
    content = output.read_bytes()
    assert main(_argv(roots) + ["--output", str(output)]) == 2
    assert output.read_bytes() == content
    assert before == {str(p): p.read_bytes() for root in roots for p in root.rglob("*.json")}


def test_symlink_root_and_runs_output_are_rejected(roots, tmp_path) -> None:
    link = tmp_path / "linked-root"
    link.symlink_to(roots[0], target_is_directory=True)
    with pytest.raises(ScanError, match="SYMLINK_NOT_FOLLOWED"):
        build_report(link, roots[1], roots[2])
    out_dir = tmp_path / "runs"
    out_dir.mkdir()
    assert main(_argv(roots) + ["--output", str(out_dir / "report.json")]) == 2


def test_incomplete_registry_does_not_report_spurious_introduced_drift(roots) -> None:
    path = roots[0] / DIRECTORIES["capabilities"] / "example.json"
    path.write_text("not JSON")
    _write(roots[2] / "old.json", {"capability_registry_sha256": "c" * 64})
    report = build_report(*roots)
    assert report["incomplete"] is True
    assert report["counts"]["introduced_by_change_files"] == 0
    assert report["affected_files"][0]["bindings"][0]["classification"] == "before_comparison_unavailable"


def test_incomplete_exit_takes_precedence_over_known_impact(roots) -> None:
    _write(roots[2] / "old.json", {"capability_registry_sha256": "a" * 64})
    (roots[2] / "broken.json").write_text("{")
    report = build_report(*roots)
    assert report["counts"]["affected_unique_files"] == 1
    assert main(_argv(roots)) == 2


def test_output_parent_traversal_cannot_bypass_input_boundary(roots, tmp_path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    output = outside / ".." / "before" / "injected.json"
    assert main(_argv(roots) + ["--output", str(output)]) == 2
    assert not (roots[0] / "injected.json").exists()
