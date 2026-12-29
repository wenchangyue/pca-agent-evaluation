"""Pure admission derivation checks with synthetic sources; no live evidence."""

from copy import deepcopy
from dataclasses import replace

import pytest

from pca_research_agent.coordinator.task_literature_admission import (
    derive_admission as derive,
)
from pca_research_agent.coordinator.task_literature_admission import (
    validate_admission_request as validate,
)
from pca_research_agent.coordinator.task_pubmed_citations import verify_confirmed_pubmed_citations
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from tests.unit.test_citation_verification import _efetch_xml, _FakeResponse
from tests.unit.test_task_pubmed_citations import searched


def source(tmp_path, *, retracted=False, retry=False):
    network, fake, evidence = searched(tmp_path)
    if retry:
        fake._responses.append(_FakeResponse(503, content=b"busy"))
    fake._responses.append(_FakeResponse(200, content=_efetch_xml(
        "111", publication_types=("Retracted Publication",) if retracted else ("Journal Article",))))
    citation, _ = verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    return {
        "root": network.control._runs_root, "task_id": network.task_id,
        "confirmation": network.control.confirmed_boundary(network.task_id),
        "budget": network.control.budget(network.task_id),
        "network_rows": network.control.network_calls(network.task_id),
        "evidence_manifest_id": evidence.manifest_id, "citation_verification_id": citation.verification_id,
    }


@pytest.mark.parametrize("retracted", [False, True])
def test_eligibility_never_grants_claims_and_all_excluded_has_no_eligible_records(tmp_path, retracted):
    args = source(tmp_path, retracted=retracted)
    proof = derive(**args)
    assert proof["original_pmids"] == ["111"]
    assert proof["eligible_pmids"] == ([] if retracted else ["111"])
    assert proof["status"] == ("NO_ELIGIBLE_CITATIONS" if retracted else "ELIGIBLE_FOR_RELEVANCE")
    assert not proof["report_authorized"] and not proof["can_enter_claim_ledger"]
    if retracted:
        assert proof["records"][0]["exclusion_reasons"] == ["PUBLICATION_RETRACTED"]


def test_self_authored_pass_is_not_source_evidence(tmp_path):
    args = source(tmp_path, retracted=True)
    proof = derive(**args)
    proof["eligible_pmids"] = ["111"]
    proof["status"] = "ELIGIBLE_FOR_RELEVANCE"
    request = {"schema_version": "1.0.0", "task_id": args["task_id"],
               "evidence_manifest_id": args.pop("evidence_manifest_id"),
               "citation_verification_id": args.pop("citation_verification_id"), "admission": proof}
    with pytest.raises(ValueError, match="differs from original"):
        validate(**args, request=request)


def test_lost_attempt_is_not_a_valid_provenance_projection(tmp_path):
    args = source(tmp_path, retry=True)
    args["network_rows"] = tuple(r for r in args["network_rows"] if r["result"]["outcome"] != "FAILED")
    with pytest.raises(ValueError, match="time/attempts"):
        derive(**args)


def test_cross_node_source_cannot_be_used(tmp_path):
    args = source(tmp_path)
    rows = deepcopy(args["network_rows"])
    rows[-1]["request"]["node_id"] = "other-node"
    args["network_rows"] = rows
    with pytest.raises(ValueError, match="all three exact"):
        derive(**args)


@pytest.mark.parametrize("kind", ["title", "time"])
def test_native_manifest_must_match_original_journal_bytes(tmp_path, monkeypatch, kind):
    args = source(tmp_path)
    original = EvidenceArtifactStore.load_evidence_manifest

    def changed(self, **kw):
        evidence = original(self, **kw)
        if kind == "title":
            return replace(evidence, records=(replace(evidence.records[0], title="Forged metadata"),))
        return replace(evidence, retrieved_at_utc="2020-01-01T00:00:00+00:00")

    monkeypatch.setattr(EvidenceArtifactStore, "load_evidence_manifest", changed)
    with pytest.raises(ValueError, match="differ.*journal"):
        derive(**args)
