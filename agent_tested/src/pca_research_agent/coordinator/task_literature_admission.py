"""Derive task literature admission from a verified native journal prefix.

No external transport, legacy grants, or separate mutable state live here.
"""

import hashlib
import json
from dataclasses import asdict, replace
from datetime import datetime

from pca_research_agent.coordinator.reviewed_task_source import verified_reviewed_bundle
from pca_research_agent.coordinator.scoped_literature_source import evidence_source_prefix
from pca_research_agent.coordinator.task_network_contract import assert_network_open, digest
from pca_research_agent.coordinator.task_pubmed_citations import citation_eligibility
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.pubmed import _parse_esearch, _parse_esummary
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationMode,
    compile_query_semantic_contract,
    evaluate_query_semantics,
    extract_pubmed_query_diagnostics,
)


def derive_admission(*, root, task_id, confirmation, budget, network_rows,
                     evidence_manifest_id, citation_verification_id):
    """No control-store read or write: the caller owns the verified prefix."""
    with evidence_source_prefix(root=root, task_id=task_id, confirmation=confirmation, budget=budget):
        return _derive_admission(root=root, task_id=task_id, confirmation=confirmation, budget=budget,
            network_rows=network_rows, evidence_manifest_id=evidence_manifest_id,
            citation_verification_id=citation_verification_id)


def _derive_admission(*, root, task_id, confirmation, budget, network_rows,
                      evidence_manifest_id, citation_verification_id):
    if confirmation is None or budget is None:
        raise ValueError("Literature admission requires confirmed task accounting")
    budget.assert_can_continue()
    boundary = confirmation["packet"]["front_door"]["task_boundary"]
    assert_network_open(network_rows, boundary["max_attempts"])
    store = EvidenceArtifactStore(root)
    evidence = store.load_evidence_manifest(task_id=task_id, manifest_id=evidence_manifest_id)
    citation = store.load_citation_manifest(task_id=task_id, evidence_manifest_id=evidence_manifest_id,
                                           verification_id=citation_verification_id)
    provenance = evidence.execution_provenance
    if evidence.schema_version != "2.0.0" or citation.schema_version != "2.0.0" or provenance is None:
        raise ValueError("Task admission requires the explicit native task-source versions")
    bundle = verified_reviewed_bundle(
        root=root, task_id=task_id, confirmation=confirmation, budget=budget,
        decomposition_bundle_id=provenance.source_decomposition_bundle_id,
    )
    nodes = [n for n in bundle.question_graph["nodes"]
             if n["node_id"] == provenance.research_question_node_id]
    if (len(nodes) != 1 or bundle.question_graph["graph_id"] != provenance.research_question_graph_id
            or "evidence_search" not in nodes[0]["candidate_capability_classes"]):
        raise ValueError("Literature source is not a reviewed search node")
    rows = [r for r in network_rows
            if r["request"]["source_decomposition_bundle_id"] == bundle.decomposition_bundle_id
            and r["request"]["graph_id"] == provenance.research_question_graph_id
            and r["request"]["node_id"] == provenance.research_question_node_id]
    parameters = {"query": evidence.query, "retmax": evidence.requested_retmax, "sort": evidence.sort}
    selected_searches = [r for r in rows if r["request"]["operation"] == "PUBMED_ESEARCH"
                         and r["request"]["parameters"] == parameters]
    search_hashes = {r["receipt_sha256"] for r in selected_searches
                     if r["result"] is not None and r["result"]["outcome"] == "SUCCESS"}
    rows = selected_searches + [r for r in rows if r["request"]["operation"] != "PUBMED_ESEARCH"
                               and r["request"]["parameters"].get("search_receipt_sha256") in search_hashes]
    sources = {}
    for operation in ("PUBMED_ESEARCH", "PUBMED_ESUMMARY", "PUBMED_EFETCH"):
        successes = [r for r in rows if r["request"]["operation"] == operation
                     and r["result"] is not None and r["result"]["outcome"] == "SUCCESS"]
        if len(successes) != 1:
            raise ValueError("Literature admission requires all three exact journaled sources")
        sources[operation] = successes[0]
    search, summary, fetched = (sources[o] for o in ("PUBMED_ESEARCH", "PUBMED_ESUMMARY", "PUBMED_EFETCH"))
    for row in (summary, fetched):
        if row["request"]["parameters"]["search_receipt_sha256"] != search["receipt_sha256"]:
            raise ValueError("Literature source receipt linkage differs")
    params = search["request"]["parameters"]
    if params != {"query": evidence.query, "retmax": evidence.requested_retmax, "sort": evidence.sort}:
        raise ValueError("Search request differs from its native manifest")
    search_json, summary_json = (json.loads(r["result"]["response_text"]) for r in (search, summary))
    total, pmids, translation = _parse_esearch(search_json)
    records = _parse_esummary(summary_json, pmids)
    if (records != evidence.records or total != evidence.total_count
            or translation != evidence.query_translation or len(records) != evidence.returned_count):
        raise ValueError("Search records differ from journaled PubMed responses")
    for row in (summary, fetched):
        if row["request"]["parameters"]["pmids"] != list(pmids):
            raise ValueError("Literature follow-up PMID universe differs")
    limits = boundary["retrieval_limits"]
    if (evidence.requested_retmax > limits["retmax"] or total > limits["maximum_unbounded_total_count"]
            or len(records) > limits["max_records"]):
        raise ValueError("Literature source exceeds the confirmed search limits")
    raw_sources = {}
    for kind, expected in (("ncbi_esearch_response", search_json), ("ncbi_esummary_response", summary_json)):
        refs = [ref for ref in evidence.raw_response_artifacts if ref.artifact_type == kind]
        if len(refs) != 1 or json.loads(store.read_verified_artifact(refs[0])) != expected:
            raise ValueError("Native search raw artifact differs from its task receipt")
        raw_sources[kind] = refs[0]
    search_rows = [r for r in rows if r["request"]["operation"] != "PUBMED_EFETCH"]
    if (evidence.request_count != len(search_rows)
            or datetime.fromisoformat(evidence.retrieved_at_utc) != max(
                datetime.fromisoformat(r["result"]["received_at_utc"]) for r in search_rows)):
        raise ValueError("Native search time or attempt count differs from the journal")
    raw_xml = fetched["result"]["response_text"].encode("utf-8")
    if (citation.source_artifact is None or store.read_verified_artifact(citation.source_artifact) != raw_xml
            or hashlib.sha256(raw_xml).hexdigest() != citation.source_response_sha256
            or citation.verified_at_utc != fetched["result"]["received_at_utc"]
            or citation.request_count != len(rows) - len(search_rows)):
        raise ValueError("Native citation source/time/attempts differ from the journal")
    eligibility = citation_eligibility(evidence.records, raw_xml)
    if citation.records != tuple(replace(row.record, publication_integrity=None) for row in eligibility):
        raise ValueError("Native citation assessments differ from original PubMed bytes")
    contract = compile_query_semantic_contract(
        evidence.query, validation_mode=QuerySemanticValidationMode.PROSPECTIVE_GATE,
    )
    diagnostics = extract_pubmed_query_diagnostics(
        search_json, raw_esearch_artifact=asdict(raw_sources["ncbi_esearch_response"]),
    )
    assessment = evaluate_query_semantics(contract=contract, diagnostics=diagnostics,
        search_manifest_query_translation=evidence.query_translation,
        comparison_version=("PUBMED_ASCII_CASE_V2" if search["request"]["schema_version"] == "1.1.0"
                            else search["result"].get("comparison_version", "EXACT_V1")))
    if not assessment.prospective_pass:
        raise ValueError("Literature source failed prospective query semantics")
    eligible = [row.record.pmid for row in eligibility if row.eligible]
    payload = {
        "schema_version": "1.0.0", "task_id": task_id,
        "confirmation_sha256": digest(confirmation),
        "source_decomposition_bundle_id": bundle.decomposition_bundle_id,
        "graph_id": provenance.research_question_graph_id,
        "node_id": provenance.research_question_node_id,
        "research_question": nodes[0]["question"],
        "search_artifact": asdict(store.evidence_manifest_reference(evidence)),
        "citation_artifact": asdict(store.citation_manifest_reference(citation)),
        "network_receipt_sha256": {op: row["receipt_sha256"] for op, row in sources.items()},
        "query_semantics": {"contract": contract.to_dict(), "diagnostics": diagnostics.to_dict(),
                            "assessment": asdict(assessment)},
        "original_pmids": [record.pmid for record in records],
        "records": [asdict(row) for row in eligibility], "eligible_pmids": eligible,
        "status": "ELIGIBLE_FOR_RELEVANCE" if eligible else "NO_ELIGIBLE_CITATIONS",
        "can_enter_claim_ledger": False, "report_authorized": False,
    }
    return json.loads(json.dumps(payload, ensure_ascii=False, allow_nan=False))


def validate_admission_request(*, root, task_id, confirmation, budget, network_rows, request):
    if (set(request) != {"schema_version", "task_id", "evidence_manifest_id", "citation_verification_id", "admission"}
            or request["schema_version"] != "1.0.0" or request["task_id"] != task_id):
        raise ValueError("Invalid task literature admission request")
    expected = derive_admission(
        root=root, task_id=task_id, confirmation=confirmation, budget=budget, network_rows=network_rows,
        evidence_manifest_id=request["evidence_manifest_id"],
        citation_verification_id=request["citation_verification_id"],
    )
    if digest(request["admission"]) != digest(expected):
        raise ValueError("Literature admission differs from original source evidence")
