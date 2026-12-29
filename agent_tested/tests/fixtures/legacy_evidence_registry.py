"""Exact historical Registry authority for August 11 compatibility tests only."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

SNAPSHOT = Path(__file__).with_suffix(".json")
SNAPSHOT_SHA256 = "2388effb4e40d2def9828d2af11f2a68917643ff613df3323ba1b5c569024008"
SOURCE_COMMIT = "bb4ea67e68ca05f8afdb2b7e69d5878a812b2e37"


def materialize_legacy_evidence_registry(root: Path, *, snapshot: Path = SNAPSHOT) -> Path:
    """Verify the frozen bytes before writing an isolated test-only Registry."""

    raw = snapshot.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SNAPSHOT_SHA256:
        raise ValueError("Historical Registry snapshot hash mismatch")
    payload = json.loads(raw)
    if payload["schema_version"] != "1.0.0" or payload["source_commit"] != SOURCE_COMMIT:
        raise ValueError("Unexpected historical Registry snapshot identity")
    seen = set()
    entries = []
    for entry in payload["files"]:
        path = Path(entry["path"])
        if (
            len(path.parts) != 3
            or path.parts[0] != "registry"
            or path.parts[1] not in {"capabilities", "capability_policies", "research_playbooks"}
            or path.suffix != ".json"
            or path in seen
        ):
            raise ValueError("Unsafe or duplicate historical Registry path")
        seen.add(path)
        content = entry["content"].encode("utf-8")
        if hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise ValueError("Historical Registry file hash mismatch")
        entries.append((path, content))
    for path, content in entries:
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return root


@pytest.fixture
def legacy_evidence_registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Scope default Registry lookup to one test; pytest restores cwd on exit."""

    root = materialize_legacy_evidence_registry(tmp_path / "legacy_registry")
    monkeypatch.chdir(root)
    return root
