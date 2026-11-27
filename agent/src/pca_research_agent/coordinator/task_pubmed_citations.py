"""Task-journaled EFetch and native citation artifacts, without legacy grants.

The native v2 citation manifest deliberately keeps its historical meaning.
Per-record integrity assessments here are derived evidence, not durable task
admission, relevance permission, or a claim/report approval.
"""

from dataclasses import dataclass, replace

from pca_research_agent.coordinator.task_pubmed_search import search_confirmed_pubmed
from pca_research_agent.evidence.artifacts import EvidenceArtifactError, EvidenceArtifactStore
from pca_research_agent.evidence.citation_models import CitationVerificationRecord
from pca_research_agent.evidence.citations import PubMedCitationVerifier, compare_pubmed_citations
from pca_research_agent.evidence.models import QuestionBoundPubMedSearchRequest


@dataclass(frozen=True)
class CitationEligibility:
    """One row for every original PMID; eligibility is only for later admission."""

    record: CitationVerificationRecord
    eligible: bool
    exclusion_reasons: tuple[str, ...]


def citation_eligibility(records, raw_xml: bytes) -> tuple[CitationEligibility, ...]:
    result = []
    for record in compare_pubmed_citations(records, raw_xml):
        reasons = []
        if not record.can_cite:
            reasons.append(f"CITATION_{record.status.value}")
        integrity = record.publication_integrity
        if integrity is None or not integrity.can_support_claim:
            reasons.append("PUBLICATION_" + (integrity.status.value if integrity else "METADATA_UNRESOLVED"))
        result.append(CitationEligibility(record, not reasons, tuple(reasons)))
    return tuple(result)


class _TaskCitationTransport:
    def __init__(self, caller, search_row):
        self.caller, self.search_row = caller, search_row
        self.row = None

    @property
    def api_key_used(self):
        return bool(self.caller._api_key)

    @property
    def contact_email_supplied(self):
        return bool(self.caller._email)

    def _credential_values(self):
        return tuple(v for v in (self.caller._email, self.caller._api_key) if v)

    def fetch_pubmed_xml(self, pmids):
        source = self.search_row["request"]
        self.row = self.caller.execute(
            source_decomposition_bundle_id=source["source_decomposition_bundle_id"],
            graph_id=source["graph_id"], node_id=source["node_id"], operation="PUBMED_EFETCH",
            parameters={"search_receipt_sha256": self.search_row["receipt_sha256"], "pmids": list(pmids)},
            successor_authorization_sha256=source.get("successor_authorization_sha256"),
        )
        rows = self.caller.control.network_calls(self.caller.task_id)
        attempts = sum(r["request"]["operation"] == "PUBMED_EFETCH"
                       and r["request"]["parameters"].get("search_receipt_sha256") == self.search_row["receipt_sha256"]
                       and r["request"]["node_id"] == source["node_id"]
                       and r["request"]["source_decomposition_bundle_id"] == source["source_decomposition_bundle_id"]
                       for r in rows)
        return self.row["result"]["response_text"].encode("utf-8"), attempts


class _TaskCitationVerifier(PubMedCitationVerifier):
    def _verification_timestamp(self):
        return self._transport.row["result"]["received_at_utc"]


class _TaskCitationStore(EvidenceArtifactStore):
    def persist_citation_verification(self, **kwargs):
        evidence, manifest = kwargs["evidence_manifest"], kwargs["verification_manifest"]
        target = (self.root / manifest.task_id / "evidence" / evidence.manifest_id
                  / "citation_verification" / manifest.verification_id)
        if target.exists():
            existing = self.load_citation_manifest(
                task_id=manifest.task_id, evidence_manifest_id=evidence.manifest_id,
                verification_id=manifest.verification_id,
            )
            expected = replace(manifest, source_artifact=existing.source_artifact,
                               artifact_index_relative_path=existing.artifact_index_relative_path)
            if existing != expected:
                raise EvidenceArtifactError("Task citation replay differs from the native artifact")
            return existing
        return super().persist_citation_verification(**kwargs)


def verify_confirmed_pubmed_citations(caller, *, evidence_manifest_id: str):
    """Reconstruct task search, then verify EFetch with persisted native evidence.

    Returns the unchanged native citation contract and complete per-record
    eligibility. Neither return value bypasses the separate admission gate.
    """
    store = _TaskCitationStore(caller.control._runs_root)
    evidence = store.load_evidence_manifest(task_id=caller.task_id, manifest_id=evidence_manifest_id)
    provenance = evidence.execution_provenance
    if evidence.schema_version != "2.0.0" or provenance is None:
        raise ValueError("Task citation requires a native question-bound v2 search")
    rows = caller.control.network_calls(caller.task_id)
    sources = [r for r in rows if r["request"]["operation"] == "PUBMED_ESEARCH"
               and r["request"]["parameters"] == {
                   "query": evidence.query, "retmax": evidence.requested_retmax, "sort": evidence.sort,
               }
               and r["request"]["source_decomposition_bundle_id"] == provenance.source_decomposition_bundle_id
               and r["request"]["graph_id"] == provenance.research_question_graph_id
               and r["request"]["node_id"] == provenance.research_question_node_id
               and r["result"] is not None and r["result"]["outcome"] == "SUCCESS"]
    summaries = [r for r in rows if r["request"]["operation"] == "PUBMED_ESUMMARY"
                 and r["result"] is not None and r["result"]["outcome"] == "SUCCESS"
                 and len(sources) == 1
                 and r["request"]["parameters"]["search_receipt_sha256"] == sources[0]["receipt_sha256"]]
    if len(sources) != 1 or len(summaries) != 1:
        raise ValueError("Citation requires existing task-journaled search and summary responses")
    source = sources[0]["request"]
    pending = [row for row in rows if row["result"] is None]
    if pending:
        expected = {
            "schema_version": "1.0.0", "task_id": caller.task_id,
            "source_decomposition_bundle_id": source["source_decomposition_bundle_id"],
            "graph_id": source["graph_id"], "node_id": source["node_id"],
            "operation": "PUBMED_EFETCH",
            "parameters": {"search_receipt_sha256": sources[0]["receipt_sha256"],
                           "pmids": [record.pmid for record in evidence.records]},
        }
        if source.get("successor_authorization_sha256") is not None:
            expected.update(schema_version="1.1.0",
                            successor_authorization_sha256=source["successor_authorization_sha256"])
        if {k: v for k, v in pending[0]["request"].items() if k != "attempt_index"} != expected:
            raise ValueError("A different network operation is pending")
        receipt = caller.control.pending_network_receipt(caller.task_id)
        if receipt is None:
            raise ValueError("Network outcome unresolved; transport must not repeat")
        # Settle only the exact already-landed response; no I/O during recovery.
        caller.control.settle_network_call(caller.task_id, receipt)
    caller.control.assert_scientific_can_continue(caller.task_id)
    request = QuestionBoundPubMedSearchRequest(
        **source["parameters"], source_decomposition_bundle_id=source["source_decomposition_bundle_id"],
        research_question_graph_id=source["graph_id"], research_question_node_id=source["node_id"],
    )
    if search_confirmed_pubmed(caller, request,
            successor_authorization_sha256=source.get("successor_authorization_sha256")) != evidence:
        raise ValueError("Citation source differs from task-journaled search")
    transport = _TaskCitationTransport(caller, sources[0])
    manifest = _TaskCitationVerifier(transport).verify(evidence, artifact_store=store)
    raw_xml = transport.row["result"]["response_text"].encode("utf-8")
    return manifest, citation_eligibility(evidence.records, raw_xml)
