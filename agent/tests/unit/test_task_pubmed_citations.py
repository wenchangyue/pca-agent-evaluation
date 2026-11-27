"""Offline task citation bridge; synthetic publications are not scientific evidence."""

import json
import xml.etree.ElementTree as ET

import pytest

from pca_research_agent.coordinator.task_pubmed_citations import verify_confirmed_pubmed_citations
from pca_research_agent.coordinator.task_pubmed_search import search_confirmed_pubmed
from pca_research_agent.evidence.citations import CitationVerificationError
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest
from tests.unit.test_citation_verification import _efetch_xml, _esummary, _FakeResponse
from tests.unit.test_task_network_calls import setup


def searched(tmp_path, *, two=False):
    network, args, fake, _ = setup(tmp_path)
    summary = _esummary("111")
    if two:
        raw = json.loads(fake._responses[0].content)
        raw["esearchresult"].update(count="2", retmax="2", idlist=["111", "222"])
        fake._responses[0] = _FakeResponse(200, content=json.dumps(raw).encode())
        summary["result"]["uids"].append("222")
        summary["result"]["222"] = _esummary("222")["result"]["222"]
    fake._responses.append(_FakeResponse(200, content=json.dumps(summary).encode()))
    request = QuestionBoundPubMedSearchRequest(
        **args["parameters"], source_decomposition_bundle_id=args["source_decomposition_bundle_id"],
        research_question_graph_id=args["graph_id"], research_question_node_id=args["node_id"],
    )
    evidence = search_confirmed_pubmed(network, request)
    return network, fake, evidence


def test_native_citation_replay_retains_receipt_time_attempts_and_integrity(tmp_path):
    network, fake, evidence = searched(tmp_path)
    fake._responses.extend([_FakeResponse(503, content=b"busy"),
                            _FakeResponse(200, content=_efetch_xml("111"))])
    result, rows = verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    assert result.schema_version == "2.0.0" and result.request_count == 2
    assert result.records[0].publication_integrity is None  # Legacy meaning is unchanged.
    assert rows[0].eligible and rows[0].record.publication_integrity.status.value == "CLEAR"
    receipt = network.control.network_calls(network.task_id)[-1]["result"]
    assert result.verified_at_utc == receipt["received_at_utc"]
    assert verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id) == (result, rows)
    assert len(fake.calls) == 4 and not result.can_enter_claim_ledger


@pytest.mark.parametrize("fields,reason", [
    ({"publication_types": ("Retracted Publication",)}, "PUBLICATION_RETRACTED"),
    ({"publication_types": ()}, "PUBLICATION_METADATA_UNRESOLVED"),
    ({"correction_references": (("ErratumIn", "333", None),)}, "PUBLICATION_CORRECTION_REVIEW_REQUIRED"),
    ({"title": "A different title"}, "CITATION_CONFLICT"),
    ({"include_article": False}, "CITATION_INCOMPLETE"),
])
def test_bad_record_excluded_without_dropping_original_universe(tmp_path, fields, reason):
    network, fake, evidence = searched(tmp_path, two=True)
    root = ET.fromstring(_efetch_xml("111"))
    root.extend(ET.fromstring(_efetch_xml("222", **fields)))
    fake._responses.append(_FakeResponse(200, content=ET.tostring(root)))
    manifest, rows = verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    assert tuple(r.record.pmid for r in rows) == ("111", "222")
    assert rows[0].eligible and not rows[1].eligible
    assert reason in rows[1].exclusion_reasons
    assert manifest.requested_count == 2 and not manifest.can_enter_claim_ledger


@pytest.mark.parametrize("kind", ["unexpected", "duplicate", "malformed"])
def test_structural_xml_failures_are_not_per_record_exclusions(tmp_path, kind):
    network, fake, evidence = searched(tmp_path)
    root = ET.fromstring(_efetch_xml("111"))
    root.extend(ET.fromstring(_efetch_xml("999" if kind == "unexpected" else "111")))
    raw = b"broken" if kind == "malformed" else ET.tostring(root)
    fake._responses.append(_FakeResponse(200, content=raw))
    with pytest.raises(CitationVerificationError):
        verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    assert len(fake.calls) == 3
    # Re-analysis of the same bad source never spends another network attempt.
    with pytest.raises(CitationVerificationError):
        verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    assert len(fake.calls) == 3


def test_citation_artifact_corruption_blocks_replay(tmp_path):
    network, fake, evidence = searched(tmp_path)
    fake._responses.append(_FakeResponse(200, content=_efetch_xml("111")))
    result, _ = verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    path = network.control._runs_root / result.source_artifact.relative_path
    path.write_bytes(path.read_bytes().replace(b"prostate", b"bladder"))
    with pytest.raises(RuntimeError, match="hash|integrity|byte size"):
        verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    assert len(fake.calls) == 3


def test_landed_efetch_recovers_before_replaying_search(tmp_path, monkeypatch):
    network, fake, evidence = searched(tmp_path)
    fake._responses.append(_FakeResponse(200, content=_efetch_xml("111")))
    settle = network.control.settle_network_call
    monkeypatch.setattr(network.control, "settle_network_call",
                        lambda *args: (_ for _ in ()).throw(RuntimeError("synthetic crash")))
    with pytest.raises(RuntimeError, match="synthetic crash"):
        verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    monkeypatch.setattr(network.control, "settle_network_call", settle)
    _, rows = verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    assert rows[0].eligible and len(fake.calls) == 3


def test_unknown_efetch_outcome_is_not_retried(tmp_path):
    from pca_research_agent.coordinator.task_network_calls import TaskNetworkTransportError

    network, fake, evidence = searched(tmp_path)
    fake.get = lambda *a, **k: (_ for _ in ()).throw(TimeoutError("unknown"))
    with pytest.raises(TaskNetworkTransportError):
        verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
    with pytest.raises(ValueError, match="unresolved"):
        verify_confirmed_pubmed_citations(network, evidence_manifest_id=evidence.manifest_id)
