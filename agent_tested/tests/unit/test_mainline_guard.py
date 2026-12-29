"""Command-budget enforcement only; cannot constrain an interactive model."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest


def test_fixed_record_exhaustion_and_expiry(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/mainline_guard.py"
    spec = importlib.util.spec_from_file_location("mainline_guard_test", path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    monkeypatch.setattr(guard, "ROOT", tmp_path)
    monkeypatch.setattr(guard, "RECORD", tmp_path / "guard.json")
    monkeypatch.setattr(sys, "argv", [str(path), "run", sys.executable, "-c", "pass"])
    guard.RECORD.write_text(json.dumps({"deadline_epoch": time.time() + 60, "attempts": []}))
    assert guard.main() == 0
    assert guard.main() == 0
    with pytest.raises(SystemExit, match="exhausted"):
        guard.main()
    state = json.loads(guard.RECORD.read_text())
    assert len(state["attempts"]) == 2
    assert all(r["status"] == "EXITED" for r in state["attempts"])
    state["corrective_validation_authority"] = "D-251"
    guard.RECORD.write_text(json.dumps(state))
    assert guard.main() == 0
    with pytest.raises(SystemExit, match="exhausted"):
        guard.main()
    assert len(json.loads(guard.RECORD.read_text())["attempts"]) == 3
    guard.RECORD.write_text(json.dumps({"deadline_epoch": time.time() - 1, "attempts": []}))
    with pytest.raises(SystemExit, match="exhausted"):
        guard.main()
