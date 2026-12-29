"""Synthetic versioned ledger admission; never a real approved research result."""

from copy import deepcopy

import pytest

import tests.unit.test_claim_direction_screening as direction_fixture
import tests.unit.test_scientific_literature_flow as science_fixture
import tests.unit.test_task_literature_executor as executor_fixture
from pca_research_agent.coordinator.task_literature_executor import execute_task_literature_plan
from pca_research_agent.evidence.claim_ledger import ClaimLedgerError, ClaimLedgerStore
from pca_research_agent.reporting.abstract_claim_admission import (
    _record_id,
    admit_abstract_direction_claims,
    prepare_abstract_ledger_admission,
    verify_abstract_ledger_source,
)
from pca_research_agent.reporting.claim_ledger_consumption import (
    ClaimLedgerReportConsumptionError,
    ClaimLedgerReportConsumptionWorkflow,
)
from tests.unit.test_claim_ledger import _entry


def setup(tmp_path, monkeypatch, *, quantified):
    if quantified:
        span = direction_fixture.SUPPORT_SPAN + " In n = 494 tumors, P < 0.001."
        for module in (direction_fixture, science_fixture, executor_fixture):
            monkeypatch.setattr(module, "SUPPORT_SPAN", span)
    caller, network, plan, queries, sdk, fake = executor_fixture.prepared(tmp_path)
    sdk.two_claims = True
    execute_task_literature_plan(caller=caller, network=network, plan_id=plan.plan_id, queries=queries)
    return caller, plan, sdk, fake


def test_atomic_abstract_entries_preserve_source_classification_and_replay(tmp_path, monkeypatch):
    caller, plan, sdk, fake = setup(tmp_path, monkeypatch, quantified=True)
    args = {"runs_root": caller.root, "task_id": caller.task_id, "plan_id": plan.plan_id}
    draft = prepare_abstract_ledger_admission(**args)
    forged = deepcopy(draft["entries"][0])
    forged["assessed_target_claim"] = "A different proposition than the reviewed source."
    forged["record_id"] = _record_id(forged)
    with pytest.raises(ValueError, match="verified native source content"):
        ClaimLedgerStore(caller.root).append(task_id=caller.task_id, entry=forged)
    result = admit_abstract_direction_claims(**args)
    ledger, ref = result["ledger_snapshot"], result["ledger_artifact"]
    assert ledger["schema_version"] == "1.1.0" and ledger["version"] == 1
    assert len(ledger["entries"]) == 2
    assert all(e["evidence_strength"] == "NOT_ASSESSED" and not e["target_claim_asserted"] for e in ledger["entries"])
    assert all(e["claim_level"] == "DESCRIPTIVE_SOURCE_CLASSIFICATION" for e in ledger["entries"])
    assert all(e["assessed_target_claim"] not in e["statement"] for e in ledger["entries"])
    assert not result["report_authorized"] and not result["task_completion_authorized"]
    assert admit_abstract_direction_claims(**args) == result
    assert verify_abstract_ledger_source(**args, reference=ref)["entries"] == result["entries"]
    assert len(fake.calls) == 3 and len(sdk.calls) == 8
    store = ClaimLedgerStore(caller.root)
    for field, value in (("evidence_strength", "HIGH"), ("target_claim_asserted", True),
                         ("axis_claim_ceiling", "HYPOTHESIS_ONLY"),
                         ("statement", "The gene causes the disease.")):
        tampered = deepcopy(ledger["entries"][0])
        tampered[field] = value
        with pytest.raises((ValueError, ClaimLedgerError)):
            store.append(task_id=caller.task_id, entry=tampered)
    assert store.latest(task_id=caller.task_id)[1] == ref
    with pytest.raises(ClaimLedgerReportConsumptionError, match="record type"):
        ClaimLedgerReportConsumptionWorkflow(caller.root).prepare(
            task_id=caller.task_id, record_id=ledger["entries"][0]["record_id"],
        )
    source = caller.root / ledger["entries"][0]["source_artifacts"][0]["relative_path"]
    original = source.read_bytes()
    source.write_bytes(original + b" ")
    with pytest.raises((ValueError, RuntimeError)):
        store.latest(task_id=caller.task_id)
    with pytest.raises((ValueError, RuntimeError)):
        store.load_reference(ref)
    source.write_bytes(original)
    legacy = _entry("f", ledger["created_at_utc"])
    legacy["task_id"] = caller.task_id
    legacy["source_artifacts"][0]["relative_path"] = caller.task_id + "/synthetic-certainty.json"
    mixed, mixed_ref = store.append(task_id=caller.task_id, entry=legacy)
    assert mixed["schema_version"] == "1.1.0" and mixed["version"] == 2
    assert mixed["entries"][:2] == ledger["entries"] and mixed["entries"][-1] == legacy
    assert store.load_reference(ref) == ledger
    assert verify_abstract_ledger_source(**args, reference=mixed_ref)["entries"] == result["entries"]
    assert len(fake.calls) == 3 and len(sdk.calls) == 8


def test_missing_quantities_cannot_enter_ledger(tmp_path, monkeypatch):
    caller, plan, _, _ = setup(tmp_path, monkeypatch, quantified=False)
    result = admit_abstract_direction_claims(runs_root=caller.root, task_id=caller.task_id, plan_id=plan.plan_id)
    assert result["status"] == "NO_REPORT" and result["ledger_snapshot"] is None
    assert sum(e.get("reason") == "QUANTITY_GATE_NOT_PASSED" for e in result["exclusions"]) == 2
    assert not (caller.root / caller.task_id / "claim_ledger").exists()
