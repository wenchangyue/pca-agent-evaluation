"""Native provider-source audit tests; all science is synthetic."""

import hashlib
import json
from copy import deepcopy

import pytest

from pca_research_agent.coordinator.scientific_receipt_audit import audit_from_journal, audit_pair
from tests.unit.test_task_literature_admission import prepared
from tests.unit.test_task_relevance_subset import prepared as prepared_subset


def test_integer_confidence_matches_native_typed_proposal(tmp_path):
    flow, arguments, sdk, _, _ = prepared(tmp_path)
    original_create = sdk.create

    def integer_confidence(**body):
        response = original_create(**body)
        if body["text"]["format"]["name"] == "pubmed_relevance_proposal_candidate":
            payload = json.loads(response.output_text)
            for record in payload["records"]:
                record["confidence"] = 1
            response.output_text = json.dumps(payload)
        return response

    sdk.create = integer_confidence
    result = flow.run(**arguments)
    before = hashes(flow.root)
    audit = audit_from_journal(root=flow.root, task_id=flow.caller.task_id,
                               workflow_id=result["relevance"]["workflow_id"], stage="RELEVANCE")
    assert audit["status"] == "EXACT_PROVIDER_SOURCE_MATCH"
    assert hashes(flow.root) == before and len(sdk.calls) == 6


@pytest.mark.parametrize(("stage", "call_count"), [
    ("RELEVANCE", 2), ("EXPLICIT_CLAIMS", 4), ("CLAIM_DIRECTION", 6),
])
def test_flow_stops_at_a_failed_receipt_audit(tmp_path, monkeypatch, stage, call_count):
    from pca_research_agent.coordinator import scientific_flow

    flow, arguments, sdk, _, _ = prepared(tmp_path)
    native_audit = scientific_flow.audit_from_journal

    def reject_stage(**kwargs):
        result = native_audit(**kwargs)
        if kwargs["stage"] == stage:
            raise ValueError("Injected receipt-integrity failure")
        return result

    monkeypatch.setattr(scientific_flow, "audit_from_journal", reject_stage)
    with pytest.raises(ValueError, match="receipt-integrity failure"):
        flow.run(**arguments)
    assert len(sdk.calls) == call_count


def test_native_journal_audit_preserves_mixed_relevance_exclusions(tmp_path, monkeypatch):
    flow, arguments, sdk = prepared_subset(tmp_path, monkeypatch)
    result = flow.run(**arguments)
    before = hashes(flow.root)
    audit = audit_from_journal(root=flow.root, task_id=flow.caller.task_id,
                               workflow_id=result["relevance"]["workflow_id"], stage="RELEVANCE")
    assert audit["status"] == "EXACT_PROVIDER_SOURCE_MATCH"
    assert result["relevance"]["status"] == "APPROVED_WITH_EXCLUSIONS"
    assert result["excluded_relevance_records"][0]["pmid"] == "222"
    assert hashes(flow.root) == before and len(sdk.calls) == 6


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_exact_six_stage_receipts_match_native_outputs_without_writes(tmp_path):
    flow, arguments, sdk, _, _ = prepared(tmp_path)
    result = flow.run(**arguments)
    rows = flow.caller.control.model_calls(flow.caller.task_id)
    before = hashes(flow.root)
    stages = [("RELEVANCE", result["relevance"]["workflow_id"]),
              ("EXPLICIT_CLAIMS", result["explicit_claims"]["workflow_id"]),
              ("CLAIM_DIRECTION", result["directions"][0]["workflow_id"])]
    for stage, workflow_id in stages:
        audit = audit_pair(root=flow.root, task_id=flow.caller.task_id, workflow_id=workflow_id,
                           stage=stage, model_rows=rows)
        assert len(audit["receipt_artifacts"]) == 2
        assert set(audit["operation_attempt_counts"].values()) == {1}
        assert not audit["scientific_validity_assessed"] and not audit["plan_completion_authorized"]
    assert hashes(flow.root) == before and len(sdk.calls) == 6


@pytest.mark.parametrize("mutation", ["missing", "duplicate_success", "pending", "request_substitution", "receipt_substitution"])
def test_stage_audit_rejects_broken_provider_binding(tmp_path, mutation):
    flow, arguments, _, _, _ = prepared(tmp_path)
    result = flow.run(**arguments)
    rows = deepcopy(list(flow.caller.control.model_calls(flow.caller.task_id)))
    proposal = next(row for row in rows if row["reservation"]["stage"] == "pubmed_relevance_proposal")
    if mutation == "missing":
        rows.remove(proposal)
    elif mutation == "duplicate_success":
        rows.append(deepcopy(proposal))
    elif mutation == "pending":
        proposal["settlement"] = None
    elif mutation == "request_substitution":
        proposal["request"]["input_payload"]["task_context"]["workflow_id"] = "another"
    else:
        proposal["receipt_artifact"]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        audit_pair(root=flow.root, task_id=flow.caller.task_id,
                   workflow_id=result["relevance"]["workflow_id"], stage="RELEVANCE", model_rows=rows)
