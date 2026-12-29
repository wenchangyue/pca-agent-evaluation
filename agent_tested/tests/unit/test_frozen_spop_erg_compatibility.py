from __future__ import annotations

import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FROZEN_TASK = PROJECT_ROOT / "runs" / "m2-spop-erg-tcga-final-20260728"
MANIFEST = PROJECT_ROOT / "tests" / "fixtures" / "frozen_spop_erg_sha256.txt"


def test_frozen_spop_erg_tree_matches_committed_sha256_inventory() -> None:
    expected = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        sha256, relative_path = line.split("  ", 1)
        expected[relative_path] = sha256

    observed = {}
    for path in sorted(FROZEN_TASK.rglob("*")):
        assert not path.is_symlink()
        if not path.is_file():
            continue
        relative_path = path.relative_to(PROJECT_ROOT).as_posix()
        observed[relative_path] = hashlib.sha256(path.read_bytes()).hexdigest()

    assert len(expected) == 52
    assert observed == expected
