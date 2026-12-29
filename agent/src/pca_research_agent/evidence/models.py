"""Typed objects for reproducible literature evidence search."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

_PROVENANCE_BASE_FIELDS = (
    "schema_version",
    "source_decomposition_bundle_id",
    "source_decomposition_bundle_artifact",
    "research_question_graph_id",
    "research_question_graph_artifact",
    "research_question_node_id",
    "research_question_node_sha256",
    "scientific_review_id",
    "scientific_review_artifact",
    "capability_id",
    "capability_version",
    "capability_descriptor_snapshot",
    "capability_descriptor_sha256",
    "execution_request_sha256",
    "upstream_manifest_artifact",
)
_PROVENANCE_COORDINATOR_FIELDS = (
    "control_session_id",
    "source_control_action_intent_event_id",
    "source_control_action_key_sha256",
    "evidence_entry_bundle_id",
    "evidence_network_decision_id",
    "evidence_execution_release_sha256",
    "evidence_network_attempt_id",
    "operation_kind",
    "generation",
    "attempt_context_artifact",
)
_PROVENANCE_FIELDS_BY_VERSION = {
    "1.0.0": _PROVENANCE_BASE_FIELDS,
    "2.0.0": _PROVENANCE_BASE_FIELDS + _PROVENANCE_COORDINATOR_FIELDS,
}
_SEARCH_MANIFEST_FIELDS = (
    "schema_version",
    "manifest_id",
    "source",
    "source_url",
    "query",
    "query_translation",
    "sort",
    "requested_retmax",
    "total_count",
    "returned_count",
    "records",
    "retrieved_at_utc",
    "tool_name",
    "api_key_used",
    "contact_email_supplied",
    "request_count",
    "raw_response_sha256",
    "task_id",
    "artifact_index_relative_path",
    "raw_response_artifacts",
    "validation_results",
    "status",
    "warnings",
)
_SEARCH_MANIFEST_FIELDS_BY_VERSION = {
    "1.1.0": _SEARCH_MANIFEST_FIELDS,
    "2.0.0": _SEARCH_MANIFEST_FIELDS + ("execution_provenance",),
    "3.0.0": _SEARCH_MANIFEST_FIELDS + ("execution_provenance",),
}


class EvidenceManifestStatus(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    INVALID = "INVALID"


class EvidenceValidationSeverity(StrEnum):
    PASS = "PASS"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class EvidenceArtifactReference:
    artifact_type: str
    relative_path: str
    sha256: str
    byte_size: int
    media_type: str

    def __post_init__(self) -> None:
        path = Path(self.relative_path)
        if (
            not self.artifact_type
            or not self.relative_path
            or path.is_absolute()
            or ".." in path.parts
        ):
            raise ValueError("Artifact references require a safe relative path and type")
        if len(self.sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.sha256
        ):
            raise ValueError("Artifact SHA-256 must contain 64 lowercase hexadecimal characters")
        if self.byte_size < 1:
            raise ValueError("Artifact byte_size must be positive")
        if self.media_type not in {
            "application/json",
            "application/xml",
            "text/markdown",
        }:
            raise ValueError(
                "Evidence Artifacts require application/json, application/xml, "
                "or text/markdown"
            )


@dataclass(frozen=True, slots=True)
class PubMedSearchRequest:
    query: str
    retmax: int = 20
    sort: str = "relevance"

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("PubMed query must not be empty")
        if not 1 <= self.retmax <= 100:
            raise ValueError("PubMed retmax must be between 1 and 100")
        if self.sort not in {"relevance", "pub_date", "Author", "JournalName"}:
            raise ValueError("Unsupported PubMed sort mode")


@dataclass(frozen=True, slots=True)
class QuestionBoundPubMedSearchRequest:
    """A new-run PubMed request bound to one approved question node."""

    query: str
    source_decomposition_bundle_id: str
    research_question_graph_id: str
    research_question_node_id: str
    retmax: int = 20
    sort: str = "relevance"

    def __post_init__(self) -> None:
        PubMedSearchRequest(
            query=self.query,
            retmax=self.retmax,
            sort=self.sort,
        )
        for label, value in (
            ("source_decomposition_bundle_id", self.source_decomposition_bundle_id),
            ("research_question_graph_id", self.research_question_graph_id),
            ("research_question_node_id", self.research_question_node_id),
        ):
            if not value.strip():
                raise ValueError(f"{label} must not be empty")


@dataclass(frozen=True, slots=True)
class EvidenceExecutionProvenance:
    """Exact approved-question and Capability identity for one Evidence execution."""

    schema_version: str
    source_decomposition_bundle_id: str
    source_decomposition_bundle_artifact: EvidenceArtifactReference
    research_question_graph_id: str
    research_question_graph_artifact: EvidenceArtifactReference
    research_question_node_id: str
    research_question_node_sha256: str
    scientific_review_id: str
    scientific_review_artifact: EvidenceArtifactReference
    capability_id: str
    capability_version: str
    capability_descriptor_snapshot: dict[str, Any]
    capability_descriptor_sha256: str
    execution_request_sha256: str
    upstream_manifest_artifact: EvidenceArtifactReference | None
    control_session_id: str | None = None
    source_control_action_intent_event_id: str | None = None
    source_control_action_key_sha256: str | None = None
    evidence_entry_bundle_id: str | None = None
    evidence_network_decision_id: str | None = None
    evidence_execution_release_sha256: str | None = None
    evidence_network_attempt_id: str | None = None
    operation_kind: str | None = None
    generation: int | None = None
    attempt_context_artifact: EvidenceArtifactReference | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        fields = _PROVENANCE_FIELDS_BY_VERSION.get(self.schema_version)
        if fields is None:
            raise ValueError("Unsupported EvidenceExecutionProvenance schema")
        return {field: payload[field] for field in fields}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceExecutionProvenance:
        try:
            upstream = payload["upstream_manifest_artifact"]
            if upstream is not None and not isinstance(upstream, dict):
                raise TypeError("upstream_manifest_artifact must be an object or null")
            schema_version = str(payload["schema_version"])
            attempt_artifact = payload.get("attempt_context_artifact")
            if attempt_artifact is not None and not isinstance(attempt_artifact, dict):
                raise TypeError("attempt_context_artifact must be an object or null")
            provenance = cls(
                schema_version=schema_version,
                source_decomposition_bundle_id=str(
                    payload["source_decomposition_bundle_id"]
                ),
                source_decomposition_bundle_artifact=_artifact_reference_from_dict(
                    payload["source_decomposition_bundle_artifact"]
                ),
                research_question_graph_id=str(payload["research_question_graph_id"]),
                research_question_graph_artifact=_artifact_reference_from_dict(
                    payload["research_question_graph_artifact"]
                ),
                research_question_node_id=str(payload["research_question_node_id"]),
                research_question_node_sha256=str(
                    payload["research_question_node_sha256"]
                ),
                scientific_review_id=str(payload["scientific_review_id"]),
                scientific_review_artifact=_artifact_reference_from_dict(
                    payload["scientific_review_artifact"]
                ),
                capability_id=str(payload["capability_id"]),
                capability_version=str(payload["capability_version"]),
                capability_descriptor_snapshot=_require_object(
                    payload["capability_descriptor_snapshot"],
                    "capability_descriptor_snapshot",
                ),
                capability_descriptor_sha256=str(
                    payload["capability_descriptor_sha256"]
                ),
                execution_request_sha256=str(payload["execution_request_sha256"]),
                upstream_manifest_artifact=(
                    _artifact_reference_from_dict(upstream)
                    if isinstance(upstream, dict)
                    else None
                ),
                control_session_id=_optional_string(payload.get("control_session_id")),
                source_control_action_intent_event_id=_optional_string(
                    payload.get("source_control_action_intent_event_id")
                ),
                source_control_action_key_sha256=_optional_string(
                    payload.get("source_control_action_key_sha256")
                ),
                evidence_entry_bundle_id=_optional_string(
                    payload.get("evidence_entry_bundle_id")
                ),
                evidence_network_decision_id=_optional_string(
                    payload.get("evidence_network_decision_id")
                ),
                evidence_execution_release_sha256=_optional_string(
                    payload.get("evidence_execution_release_sha256")
                ),
                evidence_network_attempt_id=_optional_string(
                    payload.get("evidence_network_attempt_id")
                ),
                operation_kind=_optional_string(payload.get("operation_kind")),
                generation=_optional_integer(payload.get("generation")),
                attempt_context_artifact=(
                    _artifact_reference_from_dict(attempt_artifact)
                    if isinstance(attempt_artifact, dict)
                    else None
                ),
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid EvidenceExecutionProvenance payload") from error
        if set(payload) != set(provenance.to_dict()):
            raise ValueError("EvidenceExecutionProvenance fields do not match schema")
        if provenance.schema_version not in _PROVENANCE_FIELDS_BY_VERSION:
            raise ValueError("Unsupported EvidenceExecutionProvenance schema")
        for value in (
            provenance.research_question_node_sha256,
            provenance.capability_descriptor_sha256,
            provenance.execution_request_sha256,
        ):
            if len(value) != 64 or any(
                character not in "0123456789abcdef" for character in value
            ):
                raise ValueError("Evidence provenance hashes must be lowercase SHA-256")
        coordinator_values = tuple(
            getattr(provenance, field) for field in _PROVENANCE_COORDINATOR_FIELDS
        )
        if provenance.schema_version == "1.0.0" and any(
            value is not None for value in coordinator_values
        ):
            raise ValueError("Evidence provenance v1 forbids coordinator fields")
        if provenance.schema_version == "2.0.0":
            if any(value is None for value in coordinator_values):
                raise ValueError("Evidence provenance v2 requires coordinator fields")
            if provenance.operation_kind not in {"SEARCH", "CITATION"}:
                raise ValueError("Evidence provenance v2 operation is invalid")
            if provenance.generation is None or provenance.generation < 1:
                raise ValueError("Evidence provenance v2 generation must be positive")
            for value in (
                provenance.source_control_action_key_sha256,
                provenance.evidence_execution_release_sha256,
            ):
                if value is None or len(value) != 64 or any(
                    character not in "0123456789abcdef" for character in value
                ):
                    raise ValueError("Evidence provenance coordinator hashes are invalid")
        return provenance


@dataclass(frozen=True, slots=True)
class PubMedRecord:
    pmid: str
    title: str
    journal: str
    publication_date: str
    authors: tuple[str, ...]
    doi: str | None
    pmcid: str | None
    publication_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EvidenceValidationResult:
    code: str
    severity: EvidenceValidationSeverity
    message: str
    pmid: str | None = None


@dataclass(frozen=True, slots=True)
class EvidenceSearchManifest:
    schema_version: str
    manifest_id: str
    source: str
    source_url: str
    query: str
    query_translation: str
    sort: str
    requested_retmax: int
    total_count: int
    returned_count: int
    records: tuple[PubMedRecord, ...]
    retrieved_at_utc: str
    tool_name: str
    api_key_used: bool
    contact_email_supplied: bool
    request_count: int
    raw_response_sha256: tuple[str, ...]
    task_id: str | None
    artifact_index_relative_path: str | None
    raw_response_artifacts: tuple[EvidenceArtifactReference, ...]
    validation_results: tuple[EvidenceValidationResult, ...]
    status: EvidenceManifestStatus
    warnings: tuple[str, ...]
    execution_provenance: EvidenceExecutionProvenance | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = _json_compatible(asdict(self))
        if self.execution_provenance is not None:
            payload["execution_provenance"] = self.execution_provenance.to_dict()
        fields = _SEARCH_MANIFEST_FIELDS_BY_VERSION.get(self.schema_version)
        if fields is None:
            raise ValueError("Unsupported EvidenceSearchManifest schema")
        return {field: payload[field] for field in fields}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> EvidenceSearchManifest:
        try:
            records = tuple(
                PubMedRecord(
                    pmid=str(item["pmid"]),
                    title=str(item["title"]),
                    journal=str(item["journal"]),
                    publication_date=str(item["publication_date"]),
                    authors=tuple(str(value) for value in item["authors"]),
                    doi=str(item["doi"]) if item["doi"] is not None else None,
                    pmcid=str(item["pmcid"]) if item["pmcid"] is not None else None,
                    publication_types=tuple(str(value) for value in item["publication_types"]),
                )
                for item in payload["records"]
            )
            artifacts = tuple(
                EvidenceArtifactReference(
                    artifact_type=str(item["artifact_type"]),
                    relative_path=str(item["relative_path"]),
                    sha256=str(item["sha256"]),
                    byte_size=int(item["byte_size"]),
                    media_type=str(item["media_type"]),
                )
                for item in payload["raw_response_artifacts"]
            )
            validation_results = tuple(
                EvidenceValidationResult(
                    code=str(item["code"]),
                    severity=EvidenceValidationSeverity(str(item["severity"])),
                    message=str(item["message"]),
                    pmid=str(item["pmid"]) if item["pmid"] is not None else None,
                )
                for item in payload["validation_results"]
            )
            provenance_payload = payload.get("execution_provenance")
            provenance = (
                EvidenceExecutionProvenance.from_dict(provenance_payload)
                if isinstance(provenance_payload, dict)
                else None
            )
            manifest = cls(
                schema_version=str(payload["schema_version"]),
                manifest_id=str(payload["manifest_id"]),
                source=str(payload["source"]),
                source_url=str(payload["source_url"]),
                query=str(payload["query"]),
                query_translation=str(payload["query_translation"]),
                sort=str(payload["sort"]),
                requested_retmax=int(payload["requested_retmax"]),
                total_count=int(payload["total_count"]),
                returned_count=int(payload["returned_count"]),
                records=records,
                retrieved_at_utc=str(payload["retrieved_at_utc"]),
                tool_name=str(payload["tool_name"]),
                api_key_used=_require_bool(payload, "api_key_used"),
                contact_email_supplied=_require_bool(
                    payload,
                    "contact_email_supplied",
                ),
                request_count=int(payload["request_count"]),
                raw_response_sha256=tuple(str(value) for value in payload["raw_response_sha256"]),
                task_id=(str(payload["task_id"]) if payload["task_id"] is not None else None),
                artifact_index_relative_path=(
                    str(payload["artifact_index_relative_path"])
                    if payload["artifact_index_relative_path"] is not None
                    else None
                ),
                raw_response_artifacts=artifacts,
                validation_results=validation_results,
                status=EvidenceManifestStatus(str(payload["status"])),
                warnings=tuple(str(value) for value in payload["warnings"]),
                execution_provenance=provenance,
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("Invalid EvidenceSearchManifest payload") from error
        if set(payload) != set(manifest.to_dict()):
            raise ValueError("EvidenceSearchManifest payload fields do not match schema")
        if (
            manifest.schema_version not in _SEARCH_MANIFEST_FIELDS_BY_VERSION
            or manifest.source != "PubMed"
        ):
            raise ValueError("Unsupported EvidenceSearchManifest schema or source")
        if (manifest.schema_version in {"2.0.0", "3.0.0"}) is not (
            manifest.execution_provenance is not None
        ):
            raise ValueError(
                "EvidenceSearchManifest v2 requires provenance and v1 forbids it"
            )
        if manifest.execution_provenance is not None:
            expected_provenance_version = (
                "2.0.0" if manifest.schema_version == "3.0.0" else "1.0.0"
            )
            if manifest.execution_provenance.schema_version != expected_provenance_version:
                raise ValueError(
                    "EvidenceSearchManifest provenance version does not match manifest"
                )
        if manifest.returned_count != len(manifest.records):
            raise ValueError(
                "EvidenceSearchManifest returned_count differs from records"
            )
        if any(
            reference.media_type != "application/json"
            for reference in manifest.raw_response_artifacts
        ):
            raise ValueError("PubMed search raw Artifacts must contain JSON")
        return manifest


def _json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_compatible(item) for item in value]
    return value


def _require_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload[key]
    if type(value) is not bool:
        raise ValueError(f"{key} must be boolean")
    return value


def _artifact_reference_from_dict(value: Any) -> EvidenceArtifactReference:
    if not isinstance(value, dict):
        raise TypeError("Artifact reference must be an object")
    return EvidenceArtifactReference(
        artifact_type=str(value["artifact_type"]),
        relative_path=str(value["relative_path"]),
        sha256=str(value["sha256"]),
        byte_size=int(value["byte_size"]),
        media_type=str(value["media_type"]),
    )


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{label} must be an object")
    return dict(value)


def _optional_string(value: Any) -> str | None:
    return str(value) if value is not None else None


def _optional_integer(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError("Optional integer must be an integer")
    return value
