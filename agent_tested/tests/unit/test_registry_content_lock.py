from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.validate_registry_content_lock import (
    DIRECTORIES,
    LOCK_PATH,
    canonical_sha256,
    main,
    validate,
)

ROOT = Path(__file__).resolve().parents[2]


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def locked_root(tmp_path: Path) -> Path:
    files = {
        f"{DIRECTORIES[0]}/example.json": {"version": "0.1.0", "description": "original"},
        f"{DIRECTORIES[0]}/classes.json": {"registry_version": "0.1.0", "classes": []},
        f"{DIRECTORIES[1]}/example.json": {"version": "0.1.0", "id": "example"},
        f"{DIRECTORIES[2]}/selection.json": {"registry_version": "0.1.0", "policies": []},
    }
    for path, payload in files.items():
        _write(tmp_path / path, payload)
    _write(tmp_path / LOCK_PATH, {
        "schema_version": "1.0.0",
        "entries": {f"{path}@0.1.0": canonical_sha256(payload) for path, payload in files.items()},
    })
    return tmp_path


def _snapshot(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_current_baseline_and_cli_are_read_only() -> None:
    before = {p: (ROOT / p).read_bytes() for p in [LOCK_PATH]}
    errors, checked = validate(ROOT)
    assert errors == []
    assert checked == sum(len(list((ROOT / d).glob("*.json"))) for d in DIRECTORIES)
    assert main(["--root", str(ROOT)]) == 0
    assert before == {p: (ROOT / p).read_bytes() for p in before}


def test_same_version_content_change_fails_without_writes(locked_root: Path) -> None:
    path = locked_root / DIRECTORIES[0] / "example.json"
    _write(path, {"version": "0.1.0", "description": "changed"})
    before = _snapshot(locked_root)
    assert any("content changed at locked version" in e for e in validate(locked_root)[0])
    assert main(["--root", str(locked_root)]) == 1
    assert _snapshot(locked_root) == before


def test_new_version_needs_new_entry_and_old_entry_is_retained(locked_root: Path) -> None:
    relative = f"{DIRECTORIES[0]}/example.json"
    changed = {"version": "0.2.0", "description": "reviewed change"}
    _write(locked_root / relative, changed)
    assert any("unlocked path/version" in e for e in validate(locked_root)[0])
    lock = json.loads((locked_root / LOCK_PATH).read_text())
    old_entries = dict(lock["entries"])
    lock["entries"][f"{relative}@0.2.0"] = canonical_sha256(changed)
    _write(locked_root / LOCK_PATH, lock)
    before = _snapshot(locked_root)
    assert validate(locked_root) == ([], 4)
    assert all(lock["entries"][key] == value for key, value in old_entries.items())
    assert _snapshot(locked_root) == before


@pytest.mark.parametrize("value", [None, 1, "", "future", "0.1", "v0.1.0"])
def test_unknown_or_missing_version_is_rejected(locked_root: Path, value: object) -> None:
    _write(locked_root / DIRECTORIES[0] / "example.json", {"version": value})
    assert any("missing or unsupported version" in e for e in validate(locked_root)[0])


def test_registry_version_is_used_and_schema_version_cannot_substitute(locked_root: Path) -> None:
    _write(locked_root / DIRECTORIES[2] / "selection.json", {"schema_version": "1.0.0"})
    assert any("missing or unsupported registry_version" in e for e in validate(locked_root)[0])


def test_retained_removed_file_entry_does_not_claim_current_availability(locked_root: Path) -> None:
    (locked_root / DIRECTORIES[0] / "example.json").unlink()
    assert validate(locked_root) == ([], 3)


def test_whitespace_and_object_order_do_not_change_canonical_identity(locked_root: Path) -> None:
    path = locked_root / DIRECTORIES[0] / "example.json"
    path.write_text('{\n "description": "original", "version": "0.1.0"\n}\n')
    assert validate(locked_root) == ([], 4)


def test_duplicate_lock_key_is_rejected(locked_root: Path) -> None:
    (locked_root / LOCK_PATH).write_text('{"schema_version":"1.0.0","entries":{},"entries":{}}')
    assert any("duplicate JSON key" in e for e in validate(locked_root)[0])


def test_missing_registry_directory_cannot_pass_vacuously(locked_root: Path) -> None:
    (locked_root / DIRECTORIES[1] / "example.json").unlink()
    assert any("empty registry directory" in e for e in validate(locked_root)[0])
