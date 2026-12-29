"""Closed wire/local labels and immutable replay of real v1 failure receipts."""
import json
import shutil
from copy import deepcopy
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from pca_research_agent.decomposition.strict_composition import strict_intent_candidate_schema
from pca_research_agent.providers.codex_subscription import subscription_wire_schema
from pca_research_agent.providers.subscription_receipts import (
    SubscriptionCallStore,
    subscription_contract,
)
from tests.unit.test_strict_preparation import candidate

ROOT = Path(__file__).parents[2]


def test_v3_explains_local_unknown_contract_without_rewriting_v2():
    from pca_research_agent.decomposition.strict_composition import STRICT_INTENT_V2_RULES

    current, version, rules = subscription_contract("research_intent_extraction", ROOT / "schemas")
    old, old_version, old_rules = subscription_contract(
        "research_intent_extraction", ROOT / "schemas", prompt_version="research_intent_strict_v2")
    assert current == old  # Clarifies existing constraints, does not weaken admission.
    assert version == "research_intent_strict_v3" and old_version == "research_intent_strict_v2"
    assert old_rules == STRICT_INTENT_V2_RULES
    assert "values MUST be []" in rules and "values MUST be []" not in old_rules
    assert "not variant class" in rules and "not the publication" in rules
    assert "analysis" in current["properties"]["question_types"]["items"]["enum"]


@pytest.mark.parametrize("field", ["disease_stage", "specimen_site", "time_origin", "biological_compartment"])
def test_unknown_text_is_not_a_valid_unresolved_value(field):
    schema, _, _ = subscription_contract("research_intent_extraction", ROOT / "schemas")
    output = candidate()
    output["context"][field] = {"status": "UNRESOLVED", "values": ["unknown"], "evidence": []}
    errors = list(Draft202012Validator(schema).iter_errors(output))
    assert any(list(error.absolute_path) == ["context", field, "values"] for error in errors)
    output["context"][field]["values"] = []
    assert not any(list(error.absolute_path) == ["context", field, "values"]
                   for error in Draft202012Validator(schema).iter_errors(output))


def test_v2_closes_wire_and_local_labels_without_changing_legacy_schema():
    original = json.loads((ROOT / "schemas/research_intent_candidate.schema.json").read_text())
    before = deepcopy(original)
    schema = strict_intent_candidate_schema(original)
    assert original == before
    current, version, instructions = subscription_contract("research_intent_extraction", ROOT / "schemas")
    assert current == schema and version == "research_intent_strict_v3"
    assert "extraction gaps" in instructions
    wire = subscription_wire_schema(current)
    assert wire["properties"]["subjects"]["items"]["properties"]["subject_type"]["enum"] == schema["properties"]["subjects"]["items"]["properties"]["subject_type"]["enum"]
    old, prompt, _ = subscription_contract("research_intent_extraction", ROOT / "schemas",
                                         prompt_version="research_intent_strict_v1")
    assert old == original and prompt == "research_intent_strict_v1"


@pytest.mark.parametrize("field", ["subject", "clarification"])
def test_v2_rejects_unroutable_output_before_decomposition(field):
    schema, _, _ = subscription_contract("research_intent_extraction", ROOT / "schemas")
    output = candidate()
    if field == "subject":
        output["subjects"][0]["subject_type"] = "基因/基因组变异暴露"
    else:
        output["critical_ambiguities"] = [{"field": "specimen_and_assay",
                                           "reason": "Unknown metadata", "question": "Which assay?"}]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(output)


@pytest.mark.parametrize("task", ["semantic_2b3b7250accc63a3049e", "semantic_8cf16aad819698e704eb"])
def test_real_v1_failure_receipt_remains_readable_offline(task, tmp_path):
    source = ROOT / "tests/fixtures/semantic_intent_v1_receipts_20260921" / task
    shutil.copytree(source, tmp_path / task)
    call_dir, = (tmp_path / task / "provider_calls").iterdir()
    before = {p.name: p.read_bytes() for p in call_dir.iterdir()}
    bundle = SubscriptionCallStore(tmp_path).load(task_id=task, call_id=call_dir.name)
    assert bundle.receipt.prompt_version == "research_intent_strict_v1"
    assert bundle.receipt.status == "SUCCESS"  # Transport, not valid research or scope.
    assert {p.name: p.read_bytes() for p in call_dir.iterdir()} == before


def test_unknown_intent_contract_version_is_not_silently_upgraded():
    with pytest.raises(ValueError, match="Unsupported strict intent"):
        subscription_contract("research_intent_extraction", ROOT / "schemas",
                              prompt_version="research_intent_strict_unrecognized")


def test_preparation_scope_pins_prompt_versions(monkeypatch):
    from types import SimpleNamespace

    from pca_research_agent.coordinator import preparation_scope as scope_module

    arguments = {"symbols": SimpleNamespace(sha256="a" * 64)}
    before = scope_module.preparation_scope("SPOP", **arguments)
    assert before["schema_version"] == "1.1.0"
    assert before["intent_prompt_version"] == "research_intent_strict_v3"
    monkeypatch.setattr(scope_module, "STRICT_INTENT_VERSION", "synthetic_changed_contract")
    after = scope_module.preparation_scope("SPOP", **arguments)
    assert scope_module.preparation_scope_sha256(before) != scope_module.preparation_scope_sha256(after)
