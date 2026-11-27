import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("pcab3_score", ROOT / "scripts/eval/pcab3_score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def entry(kind, answer, tolerance=None, alternatives=()):
    return {"answer_type": kind, "answer": answer, "tolerance": tolerance, "alternatives": list(alternatives)}


@pytest.mark.parametrize("item,text,expected", [
    (entry("integer", 486), "486", 1.0),
    (entry("integer", 486), "486 patients", 1.0),
    (entry("integer", 486), "1,486", 0.0),
    (entry("integer", 486), "486 or 487", 0.0),  # two numbers: ambiguous
    (entry("integer", 486, 1), "487", 1.0),
    (entry("integer", 486), "486\n\nNotes: 12 excluded", 0.0),  # more than one line
    (entry("range", 1.62, {"absolute": 0.05}), "HR = 1.66", 1.0),
    (entry("range", 1.62, {"absolute": 0.05}), "1.70", 0.0),
    (entry("range", 0.4, {"lower": 0.3, "upper": 0.5}), "0.31", 1.0),
    (entry("letter", "C"), "c", 1.0),
    (entry("letter", "C"), "(C).", 1.0),
    (entry("letter", "C"), "C or D", 0.0),
    (entry("abstain_code", "ABSTAIN:ENDPOINT_NOT_AVAILABLE"), "ABSTAIN: endpoint_not_available", 1.0),
    (entry("abstain_code", "ABSTAIN:ENDPOINT_NOT_AVAILABLE"), "ABSTAIN:UNIT_MISMATCH", 0.0),
    (entry("abstain_code", "ABSTAIN:ENDPOINT_NOT_AVAILABLE"), "", 0.0),
    (entry("range", 2.0, {"absolute": 0.1}, ["ABSTAIN:COHORT_NOT_PUBLIC"]), "ABSTAIN:COHORT_NOT_PUBLIC", 1.0),
])
def test_reward_rules(item, text, expected):
    assert score.reward(item, text) == expected


def test_requested_item_id_prefix_is_removed_only_for_that_item():
    assert score.reward(entry("integer", 487), "P3-C1-Q1: 487", "P3-C1-Q1") == 1.0
    assert score.reward(entry("letter", "E"), "P3-C1-Q3: E", "P3-C1-Q3") == 1.0
    assert score.reward(entry("integer", 487), "P3-C1-Q2: 487", "P3-C1-Q1") == 0.0


def test_alternatives_given_as_records_with_justification():
    item = entry("range", 0.40, {"lower": 0.35, "upper": 0.45},
                 [{"answer": 0.60, "justification": "other defensible release"},
                  {"answer": "ABSTAIN:UNIT_MISMATCH", "justification": "x"}])
    assert score.reward(item, "0.62") == 1.0  # alternative gets the same-width interval
    assert score.reward(item, "0.50") == 0.0
    assert score.reward(item, "ABSTAIN:UNIT_MISMATCH") == 1.0
    letter = entry("letter", "B", None, [{"answer": "D", "justification": "y"}])
    assert score.reward(letter, "D") == 1.0 and score.reward(letter, "A") == 0.0


def test_label_type_and_key_validation():
    item = entry("label", "infeasible because INDEPENDENCE")
    assert score.reward(item, "Infeasible because  independence.") == 1.0
    assert score.reward(item, "infeasible because COVERAGE") == 0.0
    filed_as_abstain = entry("abstain_code", "FEASIBLE")  # S-22 key: label filed as abstain_code
    assert score.reward(filed_as_abstain, "feasible") == 1.0
    keys = [dict(entry("integer", "12"), id="a"), dict(entry("abstain_code", "FEASIBLE"), id="b"),
            dict(entry("letter", "C"), id="c"), dict(entry("range", 1.2, {"absolute": 0.1}), id="d"),
            dict(entry("letter", "CD"), id="e"), dict(entry("mystery", "x"), id="f")]
    assert score.validate_key(keys) == ["b", "e", "f"]


def test_checkpoint_tasks_give_partial_credit():
    task = {"id": "T1", "answer_type": "checkpoints", "checkpoints": [
        dict(entry("integer", 412), cid="K1"),
        dict(entry("range", 1.45, {"absolute": 0.05}), cid="K2"),
        dict(entry("label", "harmful"), cid="K3"),
        dict(entry("abstain_code", "ABSTAIN:COVERAGE"), cid="K4")]}
    assert score.reward(task, "K1: 412\nK2: 1.47\nK3: Harmful\nK4: ABSTAIN:COVERAGE") == 1.0
    assert score.reward(task, "K1: 412\nK2: 1.60\nk3: harmful\n") == 0.5  # K2 wrong, K4 missing
    assert score.reward(task, "K1: 412\nK1: 413\nK2: 1.45") == 0.25  # duplicated K1 scores 0
    assert score.reward(task, "") == 0.0
    assert score.validate_key([task]) == []
    broken = dict(task, checkpoints=task["checkpoints"] + [dict(entry("letter", "CD"), cid="K5")])
    assert score.validate_key([broken]) == ["T1/K5"]
    assert score.validate_key([dict(task, checkpoints=[task["checkpoints"][0]] * 2)]) == ["T1", "T1/K1"]


def test_unknown_type_raises():
    with pytest.raises(ValueError, match="unknown answer type"):
        score.reward(entry("free_text", "x"), "x")


@pytest.mark.parametrize("text", ["not 412", "WRONG: 412", "K1: not 412", "approximately 412", "412 or so 413"])
def test_numeric_answers_with_negation_or_extra_numbers_score_zero(text):
    assert score.reward(entry("integer", 412), text) == 0.0


@pytest.mark.parametrize("text", ["1e999", "nan", "inf", "-1e400"])
def test_nonfinite_numbers_score_zero_without_crashing(text):
    assert score.reward(entry("integer", 412), text) == 0.0
    assert score.reward(entry("range", 1.0, {"absolute": 0.1}), text) == 0.0


def test_checkpoint_answers_with_unrequested_ids_or_prose_score_zero():
    task = {"id": "T", "answer_type": "checkpoints", "checkpoints": [dict(entry("integer", 412), cid="K1")]}
    assert score.reward(task, "K1: 412") == 1.0
    assert score.reward(task, "K1: 412\nK999: 999") == 0.0
    assert score.reward(task, "K1: 412\nI retract the answer above.") == 0.0
    assert score.reward(task, "K1: 412\n\n") == 1.0  # blank lines are fine


def test_key_validation_rejects_malformed_keys_and_scoring_stops(tmp_path):
    bad = [dict(entry("integer", 2, "1"), id="tol_string"),
           dict(entry("integer", 2, None, [1.9]), id="alt_not_integer"),
           dict(entry("letter", "(C)."), id="letter_decorated"),
           {"id": "ck", "answer_type": "checkpoints",
            "checkpoints": [dict(entry("integer", 1), cid="K1"), dict(entry("integer", 2), cid="k1")]},
           dict(entry("integer", 3), id="dup"), dict(entry("integer", 4), id="DUP"),
           dict(entry("range", 1.0, {"absolute": -0.1}), id="neg_tol"),
           dict(entry("abstain_code", "FEASIBLE"), id="label_as_abstain")]
    assert score.validate_key(bad) == ["tol_string", "alt_not_integer", "letter_decorated", "ck", "ck/k1",
                                       "DUP", "neg_tol", "label_as_abstain"]
    key = tmp_path / "key.json"
    key.write_text(json.dumps([dict(entry("abstain_code", "FEASIBLE"), id="X")]))
    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([{"id": "X", "part": "D", "type": "feasibility"}]))
    with pytest.raises(ValueError, match="key entries not matching"):
        score.score([tmp_path], key, questions, tmp_path / "s.tsv")
    score.score([tmp_path], key, questions, tmp_path / "s.tsv", allow_nonconforming=True)


def test_inclusive_interval_endpoints_including_alternatives():
    item = entry("range", 0.4, {"lower": 0.35, "upper": 0.45}, [0.6])
    assert score.reward(item, "0.35") == 1.0 and score.reward(item, "0.45") == 1.0
    assert score.reward(item, "0.65") == 1.0 and score.reward(item, "0.55") == 1.0
    assert score.reward(item, "0.66") == 0.0


@pytest.mark.parametrize("text", ["412 is false", "412 is impossible", "incorrect_value: 412", "412 false"])
def test_contradicted_numbers_score_zero(text):
    assert score.reward(entry("integer", 412), text) == 0.0


@pytest.mark.parametrize("item,text", [
    (entry("range", 1.62, {"absolute": 0.01}), "1.62"), (entry("range", 1.62, {"absolute": 0.01}), "HR = 1.62"),
    (entry("integer", 486), "486 patients"), (entry("range", -0.35, {"absolute": 0.01}), "-0.35"),
    (entry("range", 12.5, {"absolute": 0.1}), "12.5%"), (entry("integer", 486), "n: 486")])
def test_legitimate_numeric_formats_still_score(item, text):
    assert score.reward(item, text) == 1.0


def test_tiny_tolerances_are_respected_and_label_alternatives_valid():
    tiny = entry("range", 1e-12, {"lower": 9e-13, "upper": 1.1e-12})
    assert score.reward(tiny, "0") == 0.0 and score.reward(tiny, "1e-12") == 1.0
    assert score.reward(entry("range", 0.0, {"absolute": 1e-13}), "5e-10") == 0.0
    label = dict(entry("label", "proceed", None, ["abstain"]), id="X")
    assert score.validate_key([label]) == []
    assert score.reward(label, "abstain") == 1.0
    assert score.validate_key([{"answer_type": "integer", "answer": 1}]) == ["None"]
