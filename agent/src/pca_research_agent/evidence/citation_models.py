"""Typed citation identity verification results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any

from pca_research_agent.evidence.models import (
    EvidenceArtifactReference,
    EvidenceExecutionProvenance,
)

_CITATION_MANIFEST_FIELDS = (
    "schema_version",
    "verification_id",
    "task_id",
    "evidence_manifest_id",
    "source",
    "source_url",
    "verified_at_utc",
    "requested_count",
    "verified_count",
    "incomplete_count",
    "conflict_count",
    "records",
    "tool_name",
    "api_key_used",
    "contact_email_supplied",
    "request_count",
    "source_response_sha256",
    "source_artifact",
    "artifact_index_relative_path",
    "status",
    "can_proceed_to_relevance_screening",
    "can_enter_claim_ledger",
    "warnings",
)
_CITATION_MANIFEST_FIELDS_BY_VERSION = {
    "1.0.0": _CITATION_MANIFEST_FIELDS,
    "2.0.0": _CITATION_MANIFEST_FIELDS + ("execution_provenance",),
    "3.0.0": _CITATION_MANIFEST_FIELDS + ("execution_provenance",),
    "4.0.0": _CITATION_MANIFEST_FIELDS
    + (
        "publication_integrity_clear_count",
        "publication_integrity_blocked_count",
        "publication_integrity_status",
        "execution_provenance",
    ),
}


class CitationFieldStatus(StrEnum):
    MATCH = "MATCH"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    MISSING = "MISSING"
    CONFLICT = "CONFLICT"


class CitationVerificationStatus(StrEnum):
    VERIFIED = "VERIFIED"
    INCOMPLETE = "INCOMPLETE"
    CONFLICT = "CONFLICT"


class PublicationIntegrityStatus(StrEnum):
    CLEAR = "CLEAR"
    RETRACTED = "RETRACTED"
    RETRACTION_NOTICE = "RETRACTION_NOTICE"
    EXPRESSION_OF_CONCERN = "EXPRESSION_OF_CONCERN"
    CORRECTION_REVIEW_REQUIRED = "CORRECTION_REVIEW_REQUIRED"
    METADATA_UNRESOLVED = "METADATA_UNRESOLVED"


@dataclass(frozen=True, slots=True)
class CitationCorrectionReference:
    ref_type: str
    pmid: str | None
    note: str | None


@dataclass(frozen=True, slots=True)
class CitationPublicationIntegrity:
    publication_types: tuple[str, ...]
    correction_references: tuple[CitationCorrectionReference, ...]
    status: PublicationIntegrityStatus
    can_support_claim: bool
    messages: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CitationFieldCheck:
    field: str
    expected: str | None
    observed: str | None
    status: CitationFieldStatus


@dataclass(frozen=True, slots=True)
class CitationVerificationRecord:
    pmid: str
    checks: tuple[CitationFieldCheck, ...]
    status: CitationVerificationStatus
    can_cite: bool
    messages: tuple[str, ...]
    publication_integrity: CitationPublicationIntegrity | None = None


@dataclass(frozen=True, slots=True)
class CitationVerificationManifest:
    schema_version: str
    verification_id: str
    task_id: str
    evidence_manifest_id: str
    source: str
    source_url: str
    verified_at_utc: str
    requested_count: int
    verified_count: int
    incomplete_count: int
    conflict_count: int
    records: tuple[CitationVerificationRecord, ...]
    tool_name: str
    api_key_used: bool
    contact_email_supplied: bool
    request_count: int
    source_response_sha256: str
    source_artifact: EvidenceArtifactReference | None
    artifact_index_relative_path: str | None
    status: CitationVerificationStatus
    can_proceed_to_relevance_screening: bool
    can_enter_claim_ledger: bool
    warnings: tuple[str, ...]
    publication_integrity_clear_count: int | None = None
    publication_integrity_blocked_count: int | None = None
    publication_integrity_status: str | None = None
    execution_provenance: EvidenceExecutionProvenance | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        if self.schema_version != "4.0.0":
            for record in payload["records"]:
                record.pop("publication_integrity", None)
        if self.execution_provenance is not None:
            payload["execution_provenance"] = self.execution_provenance.to_dict()
        fields = _CITATION_MANIFEST_FIELDS_BY_VERSION.get(self.schema_version)
        if fields is None:
            raise ValueError("Unsupported CitationVerificationManifest schema")
        return {field: payload[field] for field in fields}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CitationVerificationManifest:
        try:
            records = tuple(
                CitationVerificationRecord(
                    pmid=str(item["pmid"]),
                    checks=tuple(
                        CitationFieldCheck(
                            field=str(check["field"]),
                            expected=(
                                str(check["expected"]) if check["expected"] is not None else None
                            ),
                            observed=(
                                str(check["observed"]) if check["observed"] is not None else None
                            ),
                            status=CitationFieldStatus(str(check["status"])),
                        )
                        for check in item["checks"]
                    ),
                    status=CitationVerificationStatus(str(item["status"])),
                    can_cite=_require_bool(item, "can_cite"),
                    messages=tuple(str(value) for value in item["messages"]),
                    publication_integrity=(
                        _publication_integrity_from_dict(item["publication_integrity"])
                        if isinstance(item.get("publication_integrity"), dict)
                        else None
                    ),
                )
                for item in payload["records"]
            )
            artifact_payload = payload["source_artifact"]
            if not isinstance(artifact_payload, dict):
                raise TypeError("source_artifact must be an object")
            source_artifact = EvidenceArtifactReference(
                artifact_type=str(artifact_payload["artifact_type"]),
                relative_path=str(artifact_payload["relative_path"]),
                sha256=str(artifact_payload["sha256"]),
                byte_size=int(artifact_payload["byte_size"]),
                media_type=str(artifact_payload["media_type"]),
            )
            provenance_payload = payload.get("execution_provenance")
            provenance = (
                EvidenceExecutionProvenance.from_dict(provenance_payload)
                if isinstance(provenance_payload, dict)
                else None
            )
            manifest = cls(
                schema_version=str(payload["schema_version"]),
                verification_id=str(payload["verification_id"]),
                task_id=str(payload["task_id"]),
                evidence_manifest_id=str(payload["evidence_manifest_id"]),
                source=str(payload["source"]),
                source_url=str(payload["source_url"]),
                verified_at_utc=str(payload["verified_at_utc"]),
                requested_count=int(payload["requested_count"]),
                verified_count=int(payload["verified_count"]),
                incomplete_count=int(payload["incomplete_count"]),
                conflict_count=int(payload["conflict_count"]),
                records=records,
                tool_name=str(payload["tool_name"]),
                api_key_used=_require_bool(payload, "api_key_used"),
                contact_email_supplied=_require_bool(
                    payload,
                    "contact_email_supplied",
                ),
                request_count=int(payload["request_count"]),
                source_response_sha256=str(payload["source_response_sha256"]),
                source_artifact=source_artifact,
                artifact_index_relative_path=str(payload["artifact_index_relative_path"]),
                status=CitationVerificationStatus(str(payload["status"])),
                can_proceed_to_relevance_screening=_require_bool(
                    payload,
                    "can_proceed_to_relevance_screening",
                ),
                can_enter_claim_ledger=_require_bool(payload, "can_enter_claim_ledger"),
                warnings=tuple(str(value) for value in payload["warnings"]),
                publication_integrity_clear_count=(
                    int(payload["publication_integrity_clear_count"])
                    if "publication_integrity_clear_count" in payload
                    else None
                ),
                publication_integrity_blocked_count=(
                    int(payload["publication_integrity_blocked_count"])
                    if "publication_integrity_blocked_count" in payload
                    else None
                ),
                publication_integrity_status=(
                    str(payload["publication_integrity_status"])
                    if "publication_integrity_status" in payload
                    else None
                ),
                execution_provenance=provenance,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid CitationVerificationManifest payload") from error
        if set(payload) != set(manifest.to_dict()):
            raise ValueError("CitationVerificationManifest payload fields do not match schema")
        if (
            manifest.schema_version not in _CITATION_MANIFEST_FIELDS_BY_VERSION
            or manifest.source != "PubMed EFetch"
            or manifest.tool_name != "prostate_cancer_research_agent"
        ):
            raise ValueError("Unsupported CitationVerificationManifest schema or source")
        if (manifest.schema_version in {"2.0.0", "3.0.0", "4.0.0"}) is not (
            manifest.execution_provenance is not None
        ):
            raise ValueError(
                "CitationVerificationManifest v2 requires provenance and v1 forbids it"
            )
        if manifest.execution_provenance is not None:
            expected_provenance_version = (
                "2.0.0" if manifest.schema_version in {"3.0.0", "4.0.0"} else "1.0.0"
            )
            if manifest.execution_provenance.schema_version != expected_provenance_version:
                raise ValueError(
                    "CitationVerificationManifest provenance version does not match manifest"
                )
        if manifest.requested_count != len(records):
            raise ValueError("Citation requested_count differs from records")
        if manifest.verified_count != sum(
            item.status is CitationVerificationStatus.VERIFIED for item in records
        ):
            raise ValueError("Citation verified_count differs from records")
        if manifest.incomplete_count != sum(
            item.status is CitationVerificationStatus.INCOMPLETE for item in records
        ):
            raise ValueError("Citation incomplete_count differs from records")
        if manifest.conflict_count != sum(
            item.status is CitationVerificationStatus.CONFLICT for item in records
        ):
            raise ValueError("Citation conflict_count differs from records")
        if any(
            item.can_cite is not (item.status is CitationVerificationStatus.VERIFIED)
            for item in records
        ):
            raise ValueError("Citation can_cite conflicts with record status")
        if manifest.schema_version == "4.0.0":
            if any(item.publication_integrity is None for item in records):
                raise ValueError("Citation v4 requires publication integrity per record")
            clear_count = sum(
                item.publication_integrity is not None
                and item.publication_integrity.can_support_claim
                for item in records
            )
            blocked_count = len(records) - clear_count
            if (
                manifest.publication_integrity_clear_count != clear_count
                or manifest.publication_integrity_blocked_count != blocked_count
                or manifest.publication_integrity_status
                != ("CLEAR" if blocked_count == 0 else "BLOCKED")
            ):
                raise ValueError("Citation publication-integrity summary differs from records")
            for item in records:
                integrity = item.publication_integrity
                assert integrity is not None
                if (
                    len(integrity.publication_types) != len(set(integrity.publication_types))
                    or any(
                        not value.strip() or len(value) > 500
                        for value in integrity.publication_types
                    )
                    or any(
                        not reference.ref_type.strip()
                        or len(reference.ref_type) > 100
                        or (reference.pmid is not None and not reference.pmid.isdigit())
                        or (
                            reference.note is not None
                            and (not reference.note.strip() or len(reference.note) > 2_000)
                        )
                        for reference in integrity.correction_references
                    )
                    or any(
                        not message.strip() or len(message) > 2_000
                        for message in integrity.messages
                    )
                ):
                    raise ValueError("Citation publication-integrity metadata is invalid")
                if integrity.can_support_claim is not (
                    integrity.status is PublicationIntegrityStatus.CLEAR
                ):
                    raise ValueError("Citation publication-integrity permission is invalid")
        else:
            if any(item.publication_integrity is not None for item in records):
                raise ValueError("Legacy Citation record cannot contain publication integrity")
            if any(
                value is not None
                for value in (
                    manifest.publication_integrity_clear_count,
                    manifest.publication_integrity_blocked_count,
                    manifest.publication_integrity_status,
                )
            ):
                raise ValueError("Legacy Citation manifest cannot contain integrity summary")
            blocked_count = 0
        eligible = (
            manifest.status is CitationVerificationStatus.VERIFIED
            and bool(records)
            and blocked_count == 0
        )
        if manifest.can_proceed_to_relevance_screening is not eligible:
            raise ValueError("Citation relevance gate conflicts with status")
        if manifest.can_enter_claim_ledger:
            raise ValueError("Citation identity cannot enter ClaimLedger")
        return manifest


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_compatible(item) for item in value]
    return value


def _publication_integrity_from_dict(
    payload: dict[str, Any],
) -> CitationPublicationIntegrity:
    required = {
        "publication_types",
        "correction_references",
        "status",
        "can_support_claim",
        "messages",
    }
    if set(payload) != required:
        raise ValueError("Citation publication-integrity fields do not match schema")
    try:
        raw_references = payload["correction_references"]
        if not isinstance(raw_references, list) or any(
            not isinstance(item, dict) or set(item) != {"ref_type", "pmid", "note"}
            for item in raw_references
        ):
            raise ValueError("Citation correction-reference fields do not match schema")
        references = tuple(
            CitationCorrectionReference(
                ref_type=str(item["ref_type"]),
                pmid=str(item["pmid"]) if item["pmid"] is not None else None,
                note=str(item["note"]) if item["note"] is not None else None,
            )
            for item in raw_references
        )
        return CitationPublicationIntegrity(
            publication_types=tuple(str(value) for value in payload["publication_types"]),
            correction_references=references,
            status=PublicationIntegrityStatus(str(payload["status"])),
            can_support_claim=_require_bool(payload, "can_support_claim"),
            messages=tuple(str(value) for value in payload["messages"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Invalid citation publication-integrity payload") from error


def _require_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload[key]
    if type(value) is not bool:
        raise ValueError(f"{key} must be boolean")
    return value
