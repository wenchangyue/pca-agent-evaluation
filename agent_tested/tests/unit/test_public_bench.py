import importlib.util
import json
import stat
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score = load("public_bench_score", "scripts/eval/public_bench/score.py")


@pytest.mark.parametrize("text,group,expected", [
    ("[ANSWER]C[/ANSWER]", "lab_bench_dbqa", "C"),
    ("I think\n[ANSWER] B [/ANSWER]\n", "lab_bench_seqqa", "B"),
    ("[ANSWER]B[/ANSWER] again [ANSWER]B[/ANSWER]", "lab_bench_seqqa", "B"),
    ("[ANSWER]A[/ANSWER]\n[ANSWER]B[/ANSWER]", "lab_bench_dbqa", None),  # conflicting: ambiguous
    ("- Most relevant method (select one letter a-f): c\n", "crispr_delivery", "c"),
    ("- Most relevant method (select one letter a-f):\nb", "crispr_delivery",
     "- Most relevant method (select one letter a-f):\nb"),  # value must be on the template line
    ("- unrelated label: B", "crispr_delivery", "- unrelated label: B"),  # only the prompt's label
    ("[ANSWER]B[/ANSWER]", "hle", "[ANSWER]B[/ANSWER]"),  # HLE asks for a bare letter
    ("- label: B", "gwas_causal_gene_opentargets", "- label: B"),  # no template for this task
    (" BRCA1 ", "screen_gene_retrieval", "BRCA1"),
])
def test_parse_applies_only_the_format_the_item_requests(text, group, expected):
    assert score.parse(text, group) == expected


def test_letter_rule_and_unknown_rule():
    assert score.reward({"rule": "letter", "answer": "a"}, " A ", None) == 1.0
    assert score.reward({"rule": "letter", "answer": "a"}, "B", None) == 0.0
    with pytest.raises(ValueError, match="unknown rule"):
        score.reward({"rule": "other", "answer": "a"}, "a", None)


def test_scoring_ambiguous_missing_and_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(score, "official_reward", lambda: None)
    key = tmp_path / "key.json"
    key.write_text(json.dumps({"X": {"group": "hle", "rule": "letter", "answer": "B"}}))
    out = tmp_path / "run"
    (out / "X" / "A").mkdir(parents=True)
    (out / "X" / "B").mkdir(parents=True)
    (out / "X" / "A" / "ANSWER.md").write_text("[ANSWER]B[/ANSWER]")
    rows = score.score([out], key, tmp_path / "s.tsv")
    assert [(r["arm"], r["reward"]) for r in rows] == [("A", 0.0), ("B", 0.0)]  # B has no ANSWER.md
    empty = tmp_path / "empty.tsv"
    key.write_text("{}")
    score.score([out], key, empty)
    assert empty.read_text().splitlines()[0].split("\t") == score.FIELDS


@pytest.mark.skipif(not score.OFFICIAL.exists(), reason="Biomni checkout not present")
def test_official_eval1_reward_is_used():
    pytest.importorskip("pandas")  # the official scorer module imports pandas
    compute = score.official_reward()
    assert compute("gwas_causal_gene_opentargets", "brca1", "BRCA1") == 1.0
    assert compute("rare_disease_diagnosis", "{'OMIM_ID': '108120'}", '{"OMIM_ID": "108120"}') == 1.0


def test_builder_ids_unique_key_owner_only_and_not_overwritten(tmp_path, monkeypatch):
    sys.modules.setdefault("pandas", types.ModuleType("pandas"))
    build = load("public_bench_build", "scripts/eval/public_bench/build_tasks.py")
    items = [{"id": "E1_t_1", "group": "t", "question": "q1", "answer": "SECRET_A", "rule": "eval1"},
             {"id": "HLE_x", "group": "hle", "question": "q2", "answer": "SECRET_B", "rule": "letter",
              "has_image": False}]
    monkeypatch.setattr(build, "eval1_items", lambda path: iter(items[:1]))
    monkeypatch.setattr(build, "hle_items", lambda path: iter(items[1:]))
    key = tmp_path / "key.json"
    counts = build.build(tmp_path, None, None, 42, tmp_path / "tasks.json", key)
    assert counts == {"hle": 1, "t": 1}
    assert stat.S_IMODE(key.stat().st_mode) == 0o600
    tasks_text = (tmp_path / "tasks.json").read_text()
    assert "SECRET_A" not in tasks_text and "SECRET_B" not in tasks_text and "SECRET_A" in key.read_text()
    with pytest.raises(FileExistsError):
        build.build(tmp_path, None, None, 42, tmp_path / "tasks2.json", key)
    monkeypatch.setattr(build, "hle_items", lambda path: iter([dict(items[1], id="E1_t_1")]))
    with pytest.raises(ValueError, match="duplicate item ids"):
        build.build(tmp_path, None, None, 42, tmp_path / "t3.json", tmp_path / "k3.json")
