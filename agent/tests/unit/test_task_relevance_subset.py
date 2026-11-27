"""New-route per-record continuation; old relevance contracts stay unchanged."""

import json
import xml.etree.ElementTree as ET
from copy import deepcopy
from dataclasses import replace

import pytest

import tests.unit.test_task_literature_admission as fixture
from pca_research_agent.evidence.relevance import PubMedRelevanceWorkflow, RelevanceWorkflowStore
from pca_research_agent.evidence.relevance_models import (
    RelevanceScreeningManifest,
    RelevanceWorkflowStatus,
)
from tests.unit.test_claim_direction_screening import SUPPORT_SPAN
from tests.unit.test_scientific_literature_flow import ScientificSDK


class MixedReviewSDK(ScientificSDK):
    def __init__(self, *, all_blocked=False):
        super().__init__()
        self.all_blocked = all_blocked

    def create(self, **body):
        response = super().create(**body)
        operation = body["text"]["format"]["name"].removesuffix("_candidate")
        payload = json.loads(response.output_text)
        if operation in {"pubmed_relevance_proposal", "pubmed_relevance_blind_review"}:
            second = deepcopy(payload["records"][0])
            second["pmid"] = "222"
            if operation == "pubmed_relevance_blind_review":
                second.update(status="UNRESOLVED_BLOCK", decision=None, evidence_spans=[])
                if self.all_blocked:
                    payload["records"][0].update(status="UNRESOLVED_BLOCK", decision=None, evidence_spans=[])
            payload["records"].append(second)
        response.output_text = json.dumps(payload)
        return response


def prepared(tmp_path, monkeypatch, *, all_blocked=False, legacy=False):
    original_xml = fixture._efetch_xml

    def clear_xml(pmid, **kwargs):
        kwargs["publication_types"] = ("Journal Article",)
        xml = ET.fromstring(original_xml(pmid, **kwargs))
        if pmid == "222":
            abstract = ET.SubElement(xml.find(".//Article"), "Abstract")
            ET.SubElement(abstract, "AbstractText").text = SUPPORT_SPAN
        return ET.tostring(xml)

    monkeypatch.setattr(fixture, "_efetch_xml", clear_xml)
    if legacy:
        original_prepare = PubMedRelevanceWorkflow.prepare

        def old_prepare(self, **kwargs):
            return original_prepare(self, **kwargs, task_snapshot_schema_version="3.0.0")

        monkeypatch.setattr(PubMedRelevanceWorkflow, "prepare", old_prepare)
    flow, arguments, _, _, _ = fixture.prepared(tmp_path)
    sdk = MixedReviewSDK(all_blocked=all_blocked)
    flow.caller.client = sdk
    return flow, arguments, sdk


def test_mixed_review_keeps_eligible_record_and_records_excluded_one(tmp_path, monkeypatch):
    flow, args, sdk = prepared(tmp_path, monkeypatch)
    result = flow.run(**args)
    relevance = result["relevance"]
    assert relevance["schema_version"] == "2.0.0"
    assert relevance["status"] == "APPROVED_WITH_EXCLUSIONS"
    assert relevance["relevant_count"] == relevance["blocked_count"] == 1
    assert len(relevance["records"]) == 2
    assert relevance["can_proceed_to_claim_direction_screening"] is True
    assert result["directions"][0]["supports_count"] == 1 and len(sdk.calls) == 6
    assert [row["stage"] for row in result["scientific_receipt_audits"]] == [
        "RELEVANCE", "EXPLICIT_CLAIMS", "CLAIM_DIRECTION",
    ]
    assert result["excluded_relevance_records"] == [{
        "pmid": "222", "reason": "RELEVANCE_REVIEW_BLOCKED", "rationale": "Synthetic blind relevance rationale.",
    }]
    assert flow.run(**args) == result and len(sdk.calls) == 6
    assert result["report_authorized"] is result["can_enter_claim_ledger"] is False


def test_all_blocked_relevance_has_no_downstream_model_call(tmp_path, monkeypatch):
    flow, args, sdk = prepared(tmp_path, monkeypatch, all_blocked=True)
    result = flow.run(**args)
    assert result["relevance"]["status"] == "BLOCKED"
    assert not result["relevance"]["can_proceed_to_claim_direction_screening"]
    assert result["explicit_claims"] is None and not result["directions"]
    assert len(result["excluded_relevance_records"]) == 2 and len(sdk.calls) == 2
    assert [row["stage"] for row in result["scientific_receipt_audits"]] == ["RELEVANCE"]


def test_legacy_task_snapshot_keeps_old_entire_batch_gate(tmp_path, monkeypatch):
    flow, args, sdk = prepared(tmp_path, monkeypatch, legacy=True)
    result = flow.run(**args)
    assert result["relevance"]["schema_version"] == "1.0.0"
    assert result["relevance"]["status"] == "BLOCKED"
    assert result["explicit_claims"] is None and len(sdk.calls) == 2
    forged = replace(RelevanceScreeningManifest.from_dict(result["relevance"]),
                     schema_version="2.0.0", status=RelevanceWorkflowStatus.APPROVED_WITH_EXCLUSIONS,
                     can_proceed_to_claim_direction_screening=True)
    with pytest.raises(RuntimeError, match="v3.1"):
        RelevanceWorkflowStore(flow.root).verify_manifest(forged)


def test_new_terminal_cannot_drop_excluded_record_or_retag_as_legacy(tmp_path, monkeypatch):
    flow, args, _ = prepared(tmp_path, monkeypatch)
    result = flow.run(**args)
    manifest = RelevanceScreeningManifest.from_dict(result["relevance"])
    changed = replace(manifest, records=(manifest.records[0],), blocked_count=0,
                      status=RelevanceWorkflowStatus.APPROVED)
    with pytest.raises(RuntimeError, match="reconstruct"):
        RelevanceWorkflowStore(flow.root).verify_manifest(changed)
    payload = manifest.to_dict()
    payload["schema_version"] = "1.0.0"
    with pytest.raises(ValueError, match="status differs"):
        RelevanceScreeningManifest.from_dict(payload)


def test_terminal_refuses_duplicate_pmids(tmp_path, monkeypatch):
    flow, args, _ = prepared(tmp_path, monkeypatch)
    payload = flow.run(**args)["relevance"]
    payload["records"].append(deepcopy(payload["records"][0]))
    with pytest.raises(ValueError, match="repeats a PMID"):
        RelevanceScreeningManifest.from_dict(payload)
