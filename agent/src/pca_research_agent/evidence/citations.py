"""Verify persisted PubMed citations against independent EFetch XML records."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime

from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.citation_models import (
    CitationCorrectionReference,
    CitationFieldCheck,
    CitationFieldStatus,
    CitationPublicationIntegrity,
    CitationVerificationManifest,
    CitationVerificationRecord,
    CitationVerificationStatus,
    PublicationIntegrityStatus,
)
from pca_research_agent.evidence.models import EvidenceSearchManifest, PubMedRecord
from pca_research_agent.evidence.provenance import (
    PUBMED_CITATION_CAPABILITY,
    compile_evidence_execution_provenance,
    pubmed_citation_execution_request,
)
from pca_research_agent.evidence.pubmed import (
    TOOL_NAME,
    PubMedEUtilitiesAdapter,
)


class CitationVerificationError(RuntimeError):
    """Raised when PubMed citation identity cannot be checked safely."""


@dataclass(frozen=True, slots=True)
class _FetchedCitation:
    pmid: str
    title: str
    doi: str | None
    pmcid: str | None
    publication_types: tuple[str, ...]
    correction_references: tuple[CitationCorrectionReference, ...]
    source_conflicts: tuple[str, ...]


class PubMedCitationVerifier:
    """Compare normalized ESummary metadata with full PubMed EFetch XML."""

    def __init__(self, transport: PubMedEUtilitiesAdapter | None = None) -> None:
        self._transport = transport or PubMedEUtilitiesAdapter()

    def _verification_timestamp(self) -> str:
        return datetime.now(UTC).isoformat()

    def verify(
        self,
        evidence_manifest: EvidenceSearchManifest,
        *,
        artifact_store: EvidenceArtifactStore,
        coordinator_binding: Mapping[str, object] | None = None,
    ) -> CitationVerificationManifest:
        if evidence_manifest.task_id is None:
            raise CitationVerificationError(
                "Citation Verification requires a persisted EvidenceSearchManifest"
            )
        if evidence_manifest.source != "PubMed":
            raise CitationVerificationError(
                "PubMed Citation Verification only accepts PubMed evidence"
            )
        if not evidence_manifest.records:
            raise CitationVerificationError(
                "Citation Verification requires at least one PubMed record"
            )

        pmids = tuple(record.pmid for record in evidence_manifest.records)
        execution_provenance = None
        if evidence_manifest.schema_version in {"2.0.0", "3.0.0"}:
            source_provenance = evidence_manifest.execution_provenance
            if source_provenance is None:
                raise CitationVerificationError(
                    "Question-bound Evidence search lacks execution provenance"
                )
            if (evidence_manifest.schema_version == "3.0.0") is not (
                coordinator_binding is not None
            ):
                raise CitationVerificationError(
                    "Coordinator-bound Citation requires an exact coordinator binding"
                )
            upstream_reference = artifact_store.evidence_manifest_reference(evidence_manifest)
            execution_request = pubmed_citation_execution_request(
                task_id=evidence_manifest.task_id,
                evidence_manifest_id=evidence_manifest.manifest_id,
                pmids=pmids,
            )
            execution_provenance = compile_evidence_execution_provenance(
                runs_root=artifact_store.root,
                task_id=evidence_manifest.task_id,
                source_decomposition_bundle_id=(source_provenance.source_decomposition_bundle_id),
                research_question_graph_id=(source_provenance.research_question_graph_id),
                research_question_node_id=(source_provenance.research_question_node_id),
                capability_id=PUBMED_CITATION_CAPABILITY[0],
                capability_version=PUBMED_CITATION_CAPABILITY[1],
                execution_request=execution_request,
                upstream_manifest_artifact=upstream_reference,
                capability_registry=artifact_store.capability_registry,
                coordinator_binding=coordinator_binding,
            )
        elif coordinator_binding is not None:
            raise CitationVerificationError(
                "Legacy Citation verification cannot set a coordinator binding"
            )
        raw_xml, request_count = self._transport.fetch_pubmed_xml(pmids)
        coordinator_bound = (
            execution_provenance is not None and execution_provenance.schema_version == "2.0.0"
        )
        compared_records = compare_pubmed_citations(evidence_manifest.records, raw_xml)
        records = (
            compared_records
            if coordinator_bound
            else tuple(replace(record, publication_integrity=None) for record in compared_records)
        )
        status = _aggregate_status(records)
        verified_count = sum(
            record.status is CitationVerificationStatus.VERIFIED for record in records
        )
        incomplete_count = sum(
            record.status is CitationVerificationStatus.INCOMPLETE for record in records
        )
        conflict_count = sum(
            record.status is CitationVerificationStatus.CONFLICT for record in records
        )
        verified_at = self._verification_timestamp()
        raw_hash = hashlib.sha256(raw_xml).hexdigest()
        publication_integrity_clear_count = sum(
            record.publication_integrity is not None
            and record.publication_integrity.can_support_claim
            for record in records
        )
        publication_integrity_blocked_count = len(records) - publication_integrity_clear_count
        if execution_provenance is not None and execution_provenance.schema_version == "2.0.0":
            upstream = execution_provenance.upstream_manifest_artifact
            if upstream is None:
                raise CitationVerificationError(
                    "Coordinator-bound Citation lacks its Search manifest Artifact"
                )
            verification_identity = {
                "task_id": evidence_manifest.task_id,
                "evidence_network_attempt_id": (execution_provenance.evidence_network_attempt_id),
                "generation": execution_provenance.generation,
                "operation_kind": "CITATION",
                "search_manifest_sha256": upstream.sha256,
            }
        else:
            verification_identity = {
                "evidence_manifest_id": evidence_manifest.manifest_id,
                "verified_at": verified_at,
                "raw_hash": raw_hash,
                "record_statuses": [
                    {"pmid": record.pmid, "status": record.status} for record in records
                ],
            }
            if execution_provenance is not None:
                verification_identity["execution_request_sha256"] = (
                    execution_provenance.execution_request_sha256
                )
        verification_key = json.dumps(verification_identity, sort_keys=True)
        warnings = tuple(
            message
            for record in records
            for message in (
                *(
                    record.messages
                    if record.status is not CitationVerificationStatus.VERIFIED
                    else ()
                ),
                *(
                    record.publication_integrity.messages
                    if coordinator_bound and record.publication_integrity is not None
                    else ()
                ),
            )
        )
        manifest = CitationVerificationManifest(
            schema_version=(
                "4.0.0"
                if coordinator_bound
                else "2.0.0"
                if execution_provenance is not None
                else "1.0.0"
            ),
            verification_id=(
                f"citation_{hashlib.sha256(verification_key.encode()).hexdigest()[:16]}"
            ),
            task_id=evidence_manifest.task_id,
            evidence_manifest_id=evidence_manifest.manifest_id,
            source="PubMed EFetch",
            source_url=("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"),
            verified_at_utc=verified_at,
            requested_count=len(records),
            verified_count=verified_count,
            incomplete_count=incomplete_count,
            conflict_count=conflict_count,
            records=records,
            tool_name=TOOL_NAME,
            api_key_used=self._transport.api_key_used,
            contact_email_supplied=self._transport.contact_email_supplied,
            request_count=request_count,
            source_response_sha256=raw_hash,
            source_artifact=None,
            artifact_index_relative_path=None,
            status=status,
            can_proceed_to_relevance_screening=(
                status is CitationVerificationStatus.VERIFIED
                and bool(records)
                and (not coordinator_bound or publication_integrity_blocked_count == 0)
            ),
            can_enter_claim_ledger=False,
            warnings=warnings,
            publication_integrity_clear_count=(
                publication_integrity_clear_count if coordinator_bound else None
            ),
            publication_integrity_blocked_count=(
                publication_integrity_blocked_count if coordinator_bound else None
            ),
            publication_integrity_status=(
                "CLEAR" if publication_integrity_blocked_count == 0 else "BLOCKED"
            )
            if coordinator_bound
            else None,
            execution_provenance=execution_provenance,
        )
        return artifact_store.persist_citation_verification(
            evidence_manifest=evidence_manifest,
            verification_manifest=manifest,
            raw_xml=raw_xml,
            forbidden_values=self._transport._credential_values(),
        )


def compare_pubmed_citations(
    expected: Sequence[PubMedRecord], raw_xml: bytes,
) -> tuple[CitationVerificationRecord, ...]:
    """Derive identity and publication status without granting report admission.

    Missing requested records remain explicit INCOMPLETE rows. Unexpected or
    duplicated source identifiers are structural errors, not silent exclusions.
    Legacy manifests retain their own version-specific projection of these rows.
    """
    pmids = tuple(record.pmid for record in expected)
    if not pmids or len(set(pmids)) != len(pmids):
        raise CitationVerificationError("Expected citation universe must be nonempty and unique")
    fetched = _parse_pubmed_efetch_xml(raw_xml)
    if set(fetched) - set(pmids):
        raise CitationVerificationError(
            "PubMed EFetch returned citation records that were not requested"
        )
    return tuple(_compare_citation(record, fetched.get(record.pmid)) for record in expected)


def _parse_pubmed_efetch_xml(raw_xml: bytes) -> dict[str, _FetchedCitation]:
    if b"<!ENTITY" in raw_xml.upper():
        raise CitationVerificationError("PubMed EFetch XML contains an entity declaration")
    try:
        root = ET.fromstring(raw_xml)
    except ET.ParseError as error:
        raise CitationVerificationError("PubMed EFetch returned invalid XML") from error
    if root.tag != "PubmedArticleSet":
        raise CitationVerificationError("PubMed EFetch XML root must be PubmedArticleSet")

    records: dict[str, _FetchedCitation] = {}
    for article in root.findall("./PubmedArticle"):
        pmid = _element_text(article.find("./MedlineCitation/PMID"))
        if not pmid or not pmid.isdigit():
            raise CitationVerificationError(
                "PubMed EFetch article lacks a numeric MedlineCitation PMID"
            )
        if pmid in records:
            raise CitationVerificationError("PubMed EFetch returned duplicate PMID records")
        title = _element_text(article.find("./MedlineCitation/Article/ArticleTitle"))
        identifiers: dict[str, list[str]] = {}
        for identifier in article.findall("./PubmedData/ArticleIdList/ArticleId"):
            identifier_type = identifier.attrib.get("IdType", "").casefold()
            value = _element_text(identifier)
            if identifier_type and value:
                identifiers.setdefault(identifier_type, []).append(value)

        source_conflicts: list[str] = []
        pubmed_ids = tuple(dict.fromkeys(identifiers.get("pubmed", ())))
        if pubmed_ids and pubmed_ids != (pmid,):
            source_conflicts.append(
                "EFetch MedlineCitation PMID conflicts with ArticleIdList pubmed ID."
            )
        doi, doi_conflict = _single_identifier(identifiers.get("doi", ()))
        if doi_conflict:
            source_conflicts.append("EFetch contains multiple distinct DOI values.")
        pmcid, pmcid_conflict = _single_identifier(identifiers.get("pmc", ()))
        if pmcid_conflict:
            source_conflicts.append("EFetch contains multiple distinct PMCID values.")
        publication_types = tuple(
            dict.fromkeys(
                value
                for item in article.findall(
                    "./MedlineCitation/Article/PublicationTypeList/PublicationType"
                )
                if (value := _element_text(item))
            )
        )
        correction_references = tuple(
            CitationCorrectionReference(
                ref_type=str(item.attrib.get("RefType", "")).strip(),
                pmid=(_element_text(item.find("./PMID")) or None),
                note=(_element_text(item.find("./Note")) or None),
            )
            for item in article.findall(
                "./MedlineCitation/CommentsCorrectionsList/CommentsCorrections"
            )
        )
        records[pmid] = _FetchedCitation(
            pmid=pmid,
            title=title,
            doi=doi,
            pmcid=pmcid,
            publication_types=publication_types,
            correction_references=correction_references,
            source_conflicts=tuple(source_conflicts),
        )
    return records


def _compare_citation(
    expected: PubMedRecord,
    observed: _FetchedCitation | None,
) -> CitationVerificationRecord:
    if observed is None:
        checks = (
            _compare_field("pmid", expected.pmid, None, _normalize_pmid),
            _compare_field("title", expected.title, None, _normalize_title),
            _compare_field("doi", expected.doi, None, _normalize_doi),
            _compare_field("pmcid", expected.pmcid, None, _normalize_pmcid),
        )
        return CitationVerificationRecord(
            pmid=expected.pmid,
            checks=checks,
            status=CitationVerificationStatus.INCOMPLETE,
            can_cite=False,
            messages=("EFetch did not return the requested PMID.",),
            publication_integrity=CitationPublicationIntegrity(
                publication_types=(),
                correction_references=(),
                status=PublicationIntegrityStatus.METADATA_UNRESOLVED,
                can_support_claim=False,
                messages=("Publication integrity cannot be resolved without an EFetch record.",),
            ),
        )

    checks = (
        _compare_field("pmid", expected.pmid, observed.pmid, _normalize_pmid),
        _compare_field("title", expected.title, observed.title, _normalize_title),
        _compare_field("doi", expected.doi, observed.doi, _normalize_doi),
        _compare_field("pmcid", expected.pmcid, observed.pmcid, _normalize_pmcid),
    )
    conflict = any(check.status is CitationFieldStatus.CONFLICT for check in checks) or bool(
        observed.source_conflicts
    )
    incomplete = any(check.status is CitationFieldStatus.MISSING for check in checks)
    if conflict:
        status = CitationVerificationStatus.CONFLICT
    elif incomplete:
        status = CitationVerificationStatus.INCOMPLETE
    else:
        status = CitationVerificationStatus.VERIFIED
    messages = [
        (
            f"{check.field} is missing from one source."
            if check.status is CitationFieldStatus.MISSING
            else f"{check.field} conflicts between ESummary and EFetch."
        )
        for check in checks
        if check.status
        in {
            CitationFieldStatus.MISSING,
            CitationFieldStatus.CONFLICT,
        }
    ]
    messages.extend(observed.source_conflicts)
    publication_integrity = _classify_publication_integrity(observed)
    return CitationVerificationRecord(
        pmid=expected.pmid,
        checks=checks,
        status=status,
        can_cite=status is CitationVerificationStatus.VERIFIED,
        messages=tuple(messages),
        publication_integrity=publication_integrity,
    )


def _classify_publication_integrity(
    observed: _FetchedCitation,
) -> CitationPublicationIntegrity:
    publication_types = tuple(observed.publication_types)
    references = tuple(observed.correction_references)
    normalized_types = {value.casefold() for value in publication_types}
    normalized_refs = {value.ref_type.casefold() for value in references}
    messages: list[str] = []

    if "retracted publication" in normalized_types or "retractionin" in normalized_refs:
        status = PublicationIntegrityStatus.RETRACTED
        messages.append("PubMed marks this record as retracted or linked to a retraction.")
    elif "retraction of publication" in normalized_types or "retractionof" in normalized_refs:
        status = PublicationIntegrityStatus.RETRACTION_NOTICE
        messages.append("PubMed identifies this record as a retraction notice.")
    elif (
        normalized_refs.intersection({"expressionofconcernin", "expressionofconcernfor"})
        or "expression of concern" in normalized_types
    ):
        status = PublicationIntegrityStatus.EXPRESSION_OF_CONCERN
        messages.append("PubMed links this record to an expression of concern.")
    elif normalized_refs.intersection(
        {
            "erratumin",
            "erratumfor",
            "correctedandrepublishedin",
            "correctedandrepublishedfrom",
            "republishedin",
            "republishedfrom",
            "updatein",
            "updateof",
        }
    ) or normalized_types.intersection({"published erratum", "corrected and republished article"}):
        status = PublicationIntegrityStatus.CORRECTION_REVIEW_REQUIRED
        messages.append(
            "PubMed correction/update metadata requires impact review before claim support."
        )
    elif not publication_types:
        status = PublicationIntegrityStatus.METADATA_UNRESOLVED
        messages.append("PubMed EFetch did not provide PublicationType metadata.")
    else:
        status = PublicationIntegrityStatus.CLEAR

    return CitationPublicationIntegrity(
        publication_types=publication_types,
        correction_references=references,
        status=status,
        can_support_claim=status is PublicationIntegrityStatus.CLEAR,
        messages=tuple(messages),
    )


def _compare_field(
    field: str,
    expected: str | None,
    observed: str | None,
    normalizer: Callable[[str], str],
) -> CitationFieldCheck:
    if expected is None and observed is None:
        status = CitationFieldStatus.NOT_APPLICABLE
    elif expected is None or observed is None:
        status = CitationFieldStatus.MISSING
    elif normalizer(expected) == normalizer(observed):
        status = CitationFieldStatus.MATCH
    else:
        status = CitationFieldStatus.CONFLICT
    return CitationFieldCheck(
        field=field,
        expected=expected,
        observed=observed,
        status=status,
    )


def _aggregate_status(
    records: tuple[CitationVerificationRecord, ...],
) -> CitationVerificationStatus:
    if any(record.status is CitationVerificationStatus.CONFLICT for record in records):
        return CitationVerificationStatus.CONFLICT
    if not records or any(
        record.status is CitationVerificationStatus.INCOMPLETE for record in records
    ):
        return CitationVerificationStatus.INCOMPLETE
    return CitationVerificationStatus.VERIFIED


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return " ".join("".join(element.itertext()).split())


def _single_identifier(values: Sequence[str]) -> tuple[str | None, bool]:
    unique = tuple(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))
    return (unique[0] if unique else None), len(unique) > 1


def _normalize_pmid(value: str) -> str:
    return value.strip()


def _normalize_title(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", html.unescape(value))
    normalized = " ".join(normalized.split()).casefold()
    return normalized[:-1].rstrip() if normalized.endswith(".") else normalized


def _normalize_doi(value: str) -> str:
    normalized = html.unescape(value).strip().casefold()
    normalized = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", normalized)
    normalized = re.sub(r"^doi:\s*", "", normalized)
    return normalized.rstrip(" .;,")


def _normalize_pmcid(value: str) -> str:
    normalized = value.strip().upper()
    return normalized if normalized.startswith("PMC") else f"PMC{normalized}"
