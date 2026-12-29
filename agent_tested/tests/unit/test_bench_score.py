import csv
import importlib.util
import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "bench_score", Path(__file__).resolve().parents[2] / "scripts/eval/bench_score.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def _setup(tmp_path):
    key = tmp_path / "key.json"
    key.write_text(json.dumps([
        {"id": "P1", "category": "A", "answer": "RFX9", "scoring": "exact_upper", "tolerance": None},
        {"id": "P2", "category": "C", "answer": "B", "scoring": "letter", "tolerance": None},
        {"id": "P3", "category": "E", "answer": 12.5, "scoring": "numeric_tolerance", "tolerance": 0.5}]))
    tasks = tmp_path / "tasks.json"
    tasks.write_text(json.dumps([{"id": i, "question": "q"} for i in ("P1_r1", "P2_r1", "P3_r1")]))
    root = tmp_path / "runs"
    for task, answer in (("P1_r1", "rfx9\n"), ("P2_r1", "**B**\nbecause"), ("P3_r1", "12.9")):
        d = root / task / "A"
        d.mkdir(parents=True)
        (d / "run.json").write_text("{}")
        (d / "ANSWER.md").write_text(answer)
    return key, tasks, root


def _score(argv):
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        bench.main(argv)
    return list(csv.DictReader(io.StringIO(buffer.getvalue()), delimiter="\t"))


def test_rules_missing_runs_and_first_line(tmp_path):
    key, tasks, root = _setup(tmp_path)
    rows = _score(["--key", str(key), "--tasks", str(tasks), "--run", f"A={root}", "--run", f"B={root}"])
    by = {(r["item"], r["system"]): r for r in rows}
    assert by[("P1", "A")]["reward"] == "1.0"
    assert by[("P2", "A")]["reward"] == "0.0" and by[("P2", "A")]["reward_first_line"] == "1.0"
    assert by[("P3", "A")]["reward"] == "1.0"
    assert all(by[(i, "B")]["status"] == "MISSING" and by[(i, "B")]["reward"] == "0.0" for i in ("P1", "P2", "P3"))


def test_unexpected_directory_rejected(tmp_path):
    key, tasks, root = _setup(tmp_path)
    (root / "P9_r1" / "A").mkdir(parents=True)
    with pytest.raises(SystemExit, match="unexpected run directory"):
        _score(["--key", str(key), "--tasks", str(tasks), "--run", f"A={root}"])


def test_numeric_relative_tolerance():
    entry = {"scoring": "numeric_tolerance", "answer": 200, "tolerance": {"relative": 0.05}}
    assert bench.reward(entry, "209") == 1.0 and bench.reward(entry, "211") == 0.0
    assert bench.reward(entry, "about 200") == 0.0
