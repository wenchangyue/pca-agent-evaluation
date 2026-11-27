"""Context extraction contracts, not clinical or model-performance validation."""
from copy import deepcopy
from dataclasses import replace
from hashlib import sha256

import pytest
from jsonschema import ValidationError

from pca_research_agent.evidence.study_context import (
    FIELDS,
    study_context_request,
    validate_study_context_candidate,
)
from tests.unit.test_relevance_blind_assessment import _snapshot
from tests.unit.test_relevance_screening import _prepare, _verified_bundle


def candidate(snapshot):
    request = study_context_request(snapshot)
    return {"schema_version": "1.0.0", **{k: request["task_context"][k]
            for k in ("workflow_id", "source_snapshot_sha256")},
            "records": [{"pmid": r.pmid, "reported": {}} for r in snapshot.records]}


def test_quote_presence_never_means_semantic_or_biological_verification():
    snapshot = _snapshot()
    value = candidate(snapshot)
    quote = snapshot.records[0].abstract_text
    value["records"][0]["reported"] = {"disease_state": [quote]}
    result = validate_study_context_candidate(snapshot, value)
    assert result["text_presence_verified"] and not result["semantic_assignment_verified"]
    assert not result["biological_identity_verified"] and not result["report_admission_authorized"]
    assert result["records"][0]["fields"]["disease_state"] == {
        "status": "REPORTED_TEXT_UNREVIEWED", "evidence_spans": [quote]}
    assert len(result["records"][0]["fields"]) == len(FIELDS)
    assert all(f["status"] == "UNKNOWN_FROM_ABSTRACT" for f in result["records"][-1]["fields"].values())
    assert not result["magnitude_claim_authorized"] and not result["research_question_completed"]


@pytest.mark.parametrize("change", ["foreign_quote", "missing_abstract", "repeated_pmid", "wrong_hash",
                                   "missing_pmid", "unknown_field", "normalized_value", "whitespace_quote"])
def test_unbound_or_invented_context_is_rejected(change):
    snapshot = _snapshot()
    value = candidate(snapshot)
    if change == "foreign_quote":
        value["records"][0]["reported"]["disease_state"] = [snapshot.records[1].abstract_text]
    elif change == "missing_abstract":
        value["records"][-1]["reported"]["species"] = ["human"]
    elif change == "repeated_pmid":
        value["records"][1] = deepcopy(value["records"][0])
    elif change == "wrong_hash":
        value["source_snapshot_sha256"] = "0" * 64
    elif change == "missing_pmid":
        value["records"].pop()
    elif change == "unknown_field":
        value["records"][0]["reported"]["causality_proven"] = [snapshot.records[0].abstract_text]
    elif change == "normalized_value":
        value["records"][0]["reported"]["species"] = "human"
    else:
        value["records"][0]["reported"]["species"] = [" "]
    with pytest.raises((ValueError, ValidationError)):
        validate_study_context_candidate(snapshot, value)


def test_changed_source_and_availability_are_rejected():
    snapshot = _snapshot()
    altered = replace(snapshot.records[0], abstract_text="Replacement abstract")
    with pytest.raises(ValueError, match="hash"):
        study_context_request(replace(snapshot, records=(altered, *snapshot.records[1:])))
    with pytest.raises(ValueError, match="availability"):
        study_context_request(replace(snapshot, records=(replace(snapshot.records[-1],
            availability=snapshot.records[0].availability),)))


def test_request_does_not_grant_model_permission_or_duplicate_workflow_state():
    request = study_context_request(_snapshot())
    assert not request["permissions"]["model_call_authorized"]
    assert "untrusted" in " ".join(request["system_rules"]).lower()
    assert "biological identity" in " ".join(request["system_rules"])


def _native(tmp_path):
    from pca_research_agent.evidence.relevance import PubMedRelevanceWorkflow

    store, evidence, citation = _verified_bundle(tmp_path, task_id="context-native")
    workflow = PubMedRelevanceWorkflow(evidence_store=store)
    prepared = _prepare(workflow, task_id="context-native", evidence=evidence, citation=citation)
    args = {"task_id": "context-native", "workflow_id": prepared["model_request"]["task_context"]["workflow_id"]}
    return workflow, args, workflow.prepared_snapshot(**args)


def test_native_candidate_roundtrip_is_immutable_and_does_not_advance_relevance(tmp_path):
    workflow, args, snapshot = _native(tmp_path)
    before = {p: sha256(p.read_bytes()).hexdigest() for p in tmp_path.rglob("*") if p.is_file()}
    value = candidate(snapshot)
    value["records"][0]["reported"] = {"gene_or_alteration": [snapshot.records[0].abstract_text]}
    assert workflow.prepare_study_context_request(**args) == study_context_request(snapshot)
    reference = workflow.submit_study_context_candidate(**args, candidate=value)
    assert workflow.submit_study_context_candidate(**args, candidate=value) == reference
    loaded = workflow.load_study_context_candidate(**args, reference=reference)
    assert not loaded["semantic_assignment_verified"]
    assert not loaded["report_admission_authorized"]
    assert all(sha256(p.read_bytes()).hexdigest() == digest for p, digest in before.items())
    added = {p for p in tmp_path.rglob("*") if p.is_file()} - before.keys()
    assert added == {tmp_path / reference.relative_path}
    with pytest.raises(ValidationError):
        workflow.submit_study_context_candidate(**args, candidate={**value, "report_authorized": True})
    from pca_research_agent.evidence.relevance import RelevanceScreeningError

    with pytest.raises(RelevanceScreeningError, match="differs"):
        workflow.submit_study_context_candidate(**args, candidate=candidate(snapshot))


@pytest.mark.parametrize("tamper", ["candidate", "source", "reference"])
def test_native_candidate_rechecks_sources_and_pinned_artifact(tmp_path, tamper):
    from pca_research_agent.evidence.artifacts import EvidenceArtifactIntegrityError
    from pca_research_agent.evidence.relevance import RelevanceScreeningError

    workflow, args, snapshot = _native(tmp_path)
    reference = workflow.submit_study_context_candidate(**args, candidate=candidate(snapshot))
    if tamper == "reference":
        reference = replace(reference, relative_path=reference.relative_path.replace("context-native", "other-task"))
    else:
        path = tmp_path / reference.relative_path
        if tamper == "source":
            path = path.with_name("abstract_snapshot.json")
        path.write_text("{}")
    with pytest.raises((ValueError, EvidenceArtifactIntegrityError, RelevanceScreeningError)):
        workflow.load_study_context_candidate(**args, reference=reference)
