"""Synthetic composition tests; fixture verifiers never become production authority."""
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from pca_research_agent.analysis import dataset_passport as admission


def binding():
    return {"task_id": "task", "plan_id": "plan", "work_node_id": "work",
            "question_node_id": "question", "recipe_sha256": "a" * 64,
            "intended_use": "survival_cox", "statistical_unit": "PATIENT", "parameters": {},
            "inputs": {"table": {"dataset_id": "synthetic", "release_id": "v1", "sha256": "b" * 64}}}


def install(monkeypatch, *, decision="ACCEPT"):
    def verifier(component):
        return lambda value: admission.ComponentVerification(
            component, admission._digest(value), decision, ("c" * 64,),
            controls_verified=decision == "ACCEPT_WITH_CONTROLS")
    monkeypatch.setattr(admission, "_VERIFIERS", {c: verifier(c) for c in admission.COMPONENTS})


def test_production_cannot_accept_assertions():
    result = admission.assess_dataset_admission(binding())
    assert len(result["blockers"]) == 5
    assert result["decision"] == "REVIEW_REQUIRED"
    assert not result["passport_verified"] and not result["execution_authorized"]
    with pytest.raises(ValueError):
        admission.assess_dataset_admission({**binding(), "passport_verified": True})


@pytest.mark.parametrize("decision", sorted(admission.DECISIONS))
def test_composition(monkeypatch, decision):
    install(monkeypatch, decision=decision)
    result = admission.assess_dataset_admission(binding())
    assert result["decision"] == decision
    assert result["passport_verified"] == (decision in {"ACCEPT", "ACCEPT_WITH_CONTROLS"})
    assert not result["execution_authorized"]


def test_missing_component_and_rejection_dominate(monkeypatch):
    install(monkeypatch)
    del admission._VERIFIERS["access_and_license"]
    assert not admission.assess_dataset_admission(binding())["passport_verified"]
    admission._VERIFIERS["identity_and_reuse"] = lambda value: admission.ComponentVerification(
        "identity_and_reuse", admission._digest(value), "REJECT_FOR_THIS_USE", ("d" * 64,))
    assert admission.assess_dataset_admission(binding())["decision"] == "REJECT_FOR_THIS_USE"


@pytest.mark.parametrize("field,value", [
    ("component", "wrong"), ("binding_sha256", "e" * 64), ("decision", "PASS"),
    ("evidence_sha256", ()), ("evidence_sha256", ("bad",)),
    ("controls_verified", "yes"),
])
def test_invalid_verifier_evidence(monkeypatch, field, value):
    install(monkeypatch)
    original = admission._VERIFIERS["identity_and_reuse"]
    admission._VERIFIERS["identity_and_reuse"] = lambda b: replace(original(b), **{field: value})
    with pytest.raises(ValueError):
        admission.assess_dataset_admission(binding())


def test_controls_and_scope_changes(monkeypatch):
    install(monkeypatch, decision="ACCEPT_WITH_CONTROLS")
    original = admission._VERIFIERS["identity_and_reuse"]
    admission._VERIFIERS["identity_and_reuse"] = lambda b: replace(original(b), controls_verified=False)
    with pytest.raises(ValueError, match="Unverified controls"):
        admission.assess_dataset_admission(binding())
    install(monkeypatch)
    old = admission.assess_dataset_admission(binding())
    for key in ("task_id", "plan_id", "work_node_id", "question_node_id", "intended_use"):
        changed = binding(); changed[key] = "different"
        assert admission.assess_dataset_admission(changed)["binding_sha256"] != old["binding_sha256"]
    changed = deepcopy(binding()); changed["inputs"]["table"]["sha256"] = "f" * 64
    assert admission.assess_dataset_admission(changed)["binding_sha256"] != old["binding_sha256"]


def test_verifier_cannot_mutate_other_scope(monkeypatch):
    install(monkeypatch)
    def mutate(value):
        digest = admission._digest(value)
        value["inputs"].clear()
        return admission.ComponentVerification("identity_and_reuse", digest, "ACCEPT", ("c" * 64,))
    admission._VERIFIERS["identity_and_reuse"] = mutate
    assert admission.assess_dataset_admission(binding())["binding"] == binding()


def test_output_schema_rejects_claimed_execution_and_inconsistent_passport(monkeypatch):
    schema = json.loads((Path(__file__).parents[2] / "schemas/dataset_admission.v1.schema.json").read_text())
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    output = admission.assess_dataset_admission(binding())
    validator.validate(output)
    for key in ("passport_verified", "execution_authorized"):
        forged = deepcopy(output); forged[key] = True
        assert list(validator.iter_errors(forged))
    install(monkeypatch)
    validator.validate(admission.assess_dataset_admission(binding()))


def test_recipe_parameters_are_required_in_binding_and_schema():
    value = binding()
    del value["parameters"]
    with pytest.raises(ValueError, match="binding"):
        admission.validate_binding(value)
    schema = json.loads((Path(__file__).parents[2] / "schemas/dataset_admission.v1.schema.json").read_text())
    output = admission.assess_dataset_admission(binding())
    del output["binding"]["parameters"]
    assert list(Draft202012Validator(schema).iter_errors(output))
