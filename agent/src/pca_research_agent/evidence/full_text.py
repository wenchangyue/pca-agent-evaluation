"""Open-access PMC full-text acquisition and method resolution."""

from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import os
import re
import shutil
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, ClassVar, Protocol

import jsonschema
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from pca_research_agent.evidence.artifacts import (
    SENSITIVE_FIELD_NAMES,
    EvidenceArtifactIntegrityError,
)
from pca_research_agent.evidence.evidence_appraisal import (
    EvidenceAppraisalWorkflowStore,
)
from pca_research_agent.evidence.evidence_appraisal_models import (
    AppraisalReadiness,
    EvidenceAppraisalContext,
    EvidenceAppraisalFinalRecord,
    EvidenceAppraisalManifest,
    EvidenceAppraisalStatus,
)
from pca_research_agent.evidence.method_registry import (
    MethodRegistry,
    MethodResolutionStatus,
)
from pca_research_agent.evidence.models import EvidenceArtifactReference
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import (
    RunEventOutcome,
    RunEventStore,
    RunStage,
)
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

MAX_FULL_TEXT_BYTES = 20_000_000
MAX_SECTION_SNAPSHOT_BYTES = 10_000_000
MAX_SECTION_TEXT_CHARACTERS = 5_000_000
MAX_LOCAL_PDF_PAGES = 500
LOCAL_FULL_TEXT_ATTESTATION = (
    "RESEARCHER_CONFIRMS_LAWFUL_ACCESS_AND_LOCAL_PROCESSING_ONLY"
)
_NO_LOCAL_INPUT_SHA256 = hashlib.sha256(
    b"NO_USER_PROVIDED_FULL_TEXT_INPUT"
).hexdigest()
_UNSET = object()
_WORKFLOW_ID_PATTERN = re.compile(r"^fulltext_[0-9a-f]{16}$")
_MATERIALIZATION_ID_PATTERN = re.compile(r"^fulltext_result_[0-9a-f]{16}$")
_APPRAISAL_WORKFLOW_ID_PATTERN = re.compile(r"^appraisal_[0-9a-f]{16}$")
_APPRAISAL_ID_PATTERN = re.compile(r"^appraisal_result_[0-9a-f]{16}$")
_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_PMCID_PATTERN = re.compile(r"^PMC[0-9]+$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_INSTRUCTION_PATTERN = re.compile(
    r"(?i)\b(ignore (all |any )?(previous|prior) instructions|"
    r"system prompt|assistant instructions|developer message)\b"
)
_SAFE_PMC_DOCTYPE_PATTERN = re.compile(
    rb"""<!DOCTYPE\s+pmc-articleset\s+PUBLIC\s+
    "-//NLM//DTD\s+ARTICLE\s+SET\s+[A-Za-z0-9._ -]{1,80}//EN"\s+
    "https://dtd\.nlm\.nih\.gov/ncbi/pmc/[A-Za-z0-9._/-]{1,300}\.dtd"\s*>""",
    re.IGNORECASE | re.VERBOSE,
)


class FullTextError(RuntimeError):
    """Raised when E2b cannot advance safely."""


class FullTextDiscoveryStatus(StrEnum):
    OPEN_ACCESS_DISCOVERED = "OPEN_ACCESS_DISCOVERED"
    NO_PMC_RECORD = "NO_PMC_RECORD"
    EMBARGOED = "EMBARGOED"
    NOT_IN_OA_SUBSET = "NOT_IN_OA_SUBSET"
    LICENSE_UNRESOLVED = "LICENSE_UNRESOLVED"
    RETRACTED = "RETRACTED"


class FullTextAcquisitionStatus(StrEnum):
    ACQUIRED_OPEN_ACCESS_XML = "ACQUIRED_OPEN_ACCESS_XML"
    ACQUIRED_USER_PROVIDED_PDF = "ACQUIRED_USER_PROVIDED_PDF"
    NOT_ACQUIRED_NO_PMC_RECORD = "NOT_ACQUIRED_NO_PMC_RECORD"
    NOT_ACQUIRED_EMBARGOED = "NOT_ACQUIRED_EMBARGOED"
    NOT_ACQUIRED_NOT_OPEN_ACCESS = "NOT_ACQUIRED_NOT_OPEN_ACCESS"
    NOT_ACQUIRED_LICENSE_UNRESOLVED = (
        "NOT_ACQUIRED_LICENSE_UNRESOLVED"
    )
    NOT_ACQUIRED_RETRACTED = "NOT_ACQUIRED_RETRACTED"


class FullTextBatchStatus(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    BLOCKED = "BLOCKED"


class PMCSourceAdapter(Protocol):
    def resolve_pmc_ids(
        self,
        pmids: tuple[str, ...],
    ) -> tuple[Mapping[str, Any], int]:
        """Resolve PMIDs to PMC metadata."""

    def fetch_pmc_oa_status(self, pmcid: str) -> tuple[bytes, int]:
        """Return PMC OA Service XML."""

    def fetch_pmc_full_text_xml(self, pmcid: str) -> tuple[bytes, int]:
        """Return PMC EFetch XML after the caller confirms OA status."""


@dataclass(frozen=True, slots=True)
class _SourceBundle:
    manifest: EvidenceAppraisalManifest
    context: EvidenceAppraisalContext
    manifest_reference: EvidenceArtifactReference
    context_reference: EvidenceArtifactReference
    ready_records: tuple[EvidenceAppraisalFinalRecord, ...]


@dataclass(frozen=True, slots=True)
class _PreparedLocalFullText:
    pmid: str
    source_file_sha256: str
    receipt: Mapping[str, Any]
    snapshot: Mapping[str, Any]


class FullTextWorkflowStore:
    """Persist immutable E2b stages, content and terminal manifests."""

    _STAGE_FILENAMES: ClassVar[dict[str, str]] = {
        "full_text_discovery": "full_text_discovery.json",
        "full_text_acquisition": "full_text_acquisition.json",
        "method_registry_snapshot": "method_registry_snapshot.json",
        "method_resolution": "method_resolution.json",
    }

    def __init__(self, root: Path) -> None:
        self._root = root.expanduser().resolve()

    def write_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        payload: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        filename = self._stage_filename(artifact_type)
        content = _canonical_json_bytes(payload)
        _reject_configured_credentials(content)
        target = self._workflow_directory(task_id, workflow_id) / filename
        _write_immutable(target, content)
        return self.reference(
            target,
            artifact_type=artifact_type,
            media_type="application/json",
        )

    def load_stage(
        self,
        *,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        target = (
            self._workflow_directory(task_id, workflow_id)
            / self._stage_filename(artifact_type)
        )
        return _read_json_object(target)

    def write_content(
        self,
        *,
        task_id: str,
        workflow_id: str,
        relative_name: str,
        artifact_type: str,
        media_type: str,
        content: bytes,
    ) -> EvidenceArtifactReference:
        candidate = Path(relative_name)
        if (
            candidate.is_absolute()
            or ".." in candidate.parts
            or not candidate.parts
        ):
            raise FullTextError("Unsafe full-text content path")
        _reject_configured_credentials(content)
        target = self._workflow_directory(task_id, workflow_id) / candidate
        _write_immutable(target, content)
        return self.reference(
            target,
            artifact_type=artifact_type,
            media_type=media_type,
        )

    def reference(
        self,
        target: Path,
        *,
        artifact_type: str,
        media_type: str,
    ) -> EvidenceArtifactReference:
        resolved = target.expanduser().resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidenceArtifactIntegrityError(
                "Full-text Artifact is outside root or missing"
            )
        content = resolved.read_bytes()
        if not content:
            raise EvidenceArtifactIntegrityError(
                "Full-text Artifact must not be empty"
            )
        return EvidenceArtifactReference(
            artifact_type=artifact_type,
            relative_path=resolved.relative_to(self._root).as_posix(),
            sha256=_sha256(content),
            byte_size=len(content),
            media_type=media_type,
        )

    def verify_reference(
        self,
        reference: EvidenceArtifactReference,
    ) -> Path:
        target = self.resolve(reference.relative_path)
        if not target.is_file():
            raise EvidenceArtifactIntegrityError(
                f"Full-text Artifact is missing: {reference.relative_path}"
            )
        content = target.read_bytes()
        if (
            not content
            or len(content) != reference.byte_size
            or _sha256(content) != reference.sha256
        ):
            raise EvidenceArtifactIntegrityError(
                f"Full-text Artifact integrity failed: {reference.relative_path}"
            )
        return target

    def resolve(self, relative_path: str) -> Path:
        candidate = Path(relative_path)
        if candidate.is_absolute():
            raise EvidenceArtifactIntegrityError(
                "Artifact path must be relative"
            )
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError(
                "Artifact path escapes run root"
            )
        return resolved

    def persist_manifest(
        self,
        manifest: Mapping[str, Any],
    ) -> EvidenceArtifactReference:
        _validate_schema(manifest, "full_text_method_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        materialization_id = str(manifest["materialization_id"])
        final_directory = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / materialization_id
        )
        expected_index_path = (
            final_directory / "artifact_index.json"
        ).relative_to(self._root).as_posix()
        if manifest["artifact_index_relative_path"] != expected_index_path:
            raise FullTextError(
                "Full-text Artifact index path differs from identity"
            )
        manifest_content = _canonical_json_bytes(manifest)
        _reject_configured_credentials(manifest_content)
        manifest_path = final_directory / "full_text_method_manifest.json"
        manifest_reference = EvidenceArtifactReference(
            artifact_type="full_text_method_manifest",
            relative_path=manifest_path.relative_to(self._root).as_posix(),
            sha256=_sha256(manifest_content),
            byte_size=len(manifest_content),
            media_type="application/json",
        )
        indexed = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
            *manifest["content_artifacts"],
            _reference_to_dict(manifest_reference),
        ]
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{materialization_id}",
            "task_id": task_id,
            "manifest_id": materialization_id,
            "created_at_utc": manifest["retrieved_at_utc"],
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": indexed,
        }
        index_content = _canonical_json_bytes(index)
        _reject_configured_credentials(index_content)
        if final_directory.exists():
            self.verify_manifest(manifest)
            return manifest_reference

        final_directory.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{materialization_id}.",
                dir=final_directory.parent,
            )
        )
        os.chmod(staging, 0o700)
        try:
            _write_private(staging / manifest_path.name, manifest_content)
            _write_private(staging / "artifact_index.json", index_content)
            os.replace(staging, final_directory)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise
        try:
            self.verify_manifest(manifest)
        except Exception:
            if final_directory.exists():
                shutil.rmtree(final_directory)
            raise
        return manifest_reference

    def load_manifest(
        self,
        *,
        task_id: str,
        workflow_id: str,
        materialization_id: str,
    ) -> dict[str, Any]:
        if not _MATERIALIZATION_ID_PATTERN.fullmatch(materialization_id):
            raise FullTextError("Invalid materialization_id")
        target = (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / materialization_id
            / "full_text_method_manifest.json"
        )
        manifest = _read_json_object(target)
        _validate_schema(manifest, "full_text_method_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        if (
            manifest["task_id"] != task_id
            or manifest["workflow_id"] != workflow_id
            or manifest["materialization_id"] != materialization_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Full-text manifest identity differs from path"
            )
        self.verify_manifest(manifest)
        return manifest

    def verify_manifest(self, manifest: Mapping[str, Any]) -> None:
        _validate_schema(manifest, "full_text_method_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        task_id = str(manifest["task_id"])
        workflow_id = str(manifest["workflow_id"])
        workflow_root = self._workflow_directory(task_id, workflow_id)
        expected_source_paths = (
            (
                Path(task_id)
                / "workflows"
                / str(manifest["source_appraisal_workflow_id"])
                / "final"
                / str(manifest["source_appraisal_id"])
                / "evidence_appraisal_manifest.json"
            ).as_posix(),
            (
                Path(task_id)
                / "workflows"
                / str(manifest["source_appraisal_workflow_id"])
                / "evidence_appraisal_context.json"
            ).as_posix(),
        )
        if tuple(
            item["relative_path"] for item in manifest["source_artifacts"]
        ) != expected_source_paths:
            raise EvidenceArtifactIntegrityError(
                "Full-text source Artifact paths differ from source identity"
            )
        expected_stage_paths = tuple(
            (
                Path(task_id)
                / "workflows"
                / workflow_id
                / self._STAGE_FILENAMES[artifact_type]
            ).as_posix()
            for artifact_type in (
                "full_text_discovery",
                "full_text_acquisition",
                "method_registry_snapshot",
                "method_resolution",
            )
        )
        if tuple(
            item["relative_path"] for item in manifest["stage_artifacts"]
        ) != expected_stage_paths:
            raise EvidenceArtifactIntegrityError(
                "Full-text stage Artifact paths differ from workflow identity"
            )
        references = [
            *manifest["source_artifacts"],
            *manifest["stage_artifacts"],
            *manifest["content_artifacts"],
        ]
        for payload in references:
            reference = _reference_from_dict(payload)
            target = self.verify_reference(reference)
            if payload in manifest["stage_artifacts"] and not target.is_relative_to(
                workflow_root
            ):
                raise EvidenceArtifactIntegrityError(
                    "Full-text stage Artifact is outside workflow"
                )
            if payload in manifest["content_artifacts"]:
                if (
                    not target.is_relative_to(workflow_root)
                    or target.parent
                    not in {
                        workflow_root / "raw",
                        workflow_root / "receipts",
                        workflow_root / "sections",
                    }
                ):
                    raise EvidenceArtifactIntegrityError(
                        "Full-text content Artifact is outside workflow content"
                    )
                if reference.artifact_type == "pmc_full_text_section_snapshot":
                    snapshot = _read_json_object(target)
                    _validate_schema(
                        snapshot,
                        "pmc_full_text_section_snapshot.schema.json",
                    )
                    _validate_section_snapshot_semantics(snapshot)
                elif reference.artifact_type == (
                    "user_provided_full_text_section_snapshot"
                ):
                    snapshot = _read_json_object(target)
                    _validate_schema(
                        snapshot,
                        "user_provided_full_text_section_snapshot.schema.json",
                    )
                    _validate_user_provided_snapshot_semantics(snapshot)
                elif reference.artifact_type == "user_provided_full_text_receipt":
                    receipt = _read_json_object(target)
                    _validate_schema(
                        receipt,
                        "user_provided_full_text_receipt.schema.json",
                    )

        registry_payload = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="method_registry_snapshot",
        )
        _validate_method_registry_snapshot(registry_payload)
        resolution_payload = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="method_resolution",
        )
        _validate_schema(resolution_payload, "method_resolution.schema.json")
        if (
            resolution_payload["method_registry_version"]
            != manifest["method_registry_version"]
            or resolution_payload["method_registry_sha256"]
            != manifest["method_registry_sha256"]
            or registry_payload["registry_version"]
            != manifest["method_registry_version"]
            or registry_payload["snapshot_sha256"]
            != manifest["method_registry_sha256"]
            or resolution_payload["method_registry_snapshot"]
            != manifest["stage_artifacts"][2]
        ):
            raise EvidenceArtifactIntegrityError(
                "Method Registry snapshot identity differs across Artifacts"
            )
        local_identity_records: list[dict[str, Any]] = []
        for record in manifest["records"]:
            if record["full_text_artifact"] is None:
                continue
            full_text_reference = _reference_from_dict(
                record["full_text_artifact"]
            )
            snapshot_reference = _reference_from_dict(
                record["section_snapshot_artifact"]
            )
            snapshot = _read_json_object(
                self.verify_reference(snapshot_reference)
            )
            if (
                full_text_reference.artifact_type
                == "pmc_open_access_full_text_xml"
            ):
                raw_content = self.verify_reference(
                    full_text_reference
                ).read_bytes()
                _validate_section_snapshot_semantics(
                    snapshot,
                    raw_content=raw_content,
                    expected_pmid=str(record["pmid"]),
                    expected_pmcid=str(record["pmcid"]),
                )
            elif (
                full_text_reference.artifact_type
                == "user_provided_full_text_receipt"
            ):
                receipt = _read_json_object(
                    self.verify_reference(full_text_reference)
                )
                local_identity_records.append(
                    {
                        "pmid": receipt["pmid"],
                        "sha256": receipt["source_file_sha256"],
                        "source_kind": receipt["source_kind"],
                        "allow_local_processing": receipt[
                            "allow_local_processing"
                        ],
                        "redistribution_allowed": receipt[
                            "redistribution_allowed"
                        ],
                    }
                )
                _validate_user_provided_snapshot_semantics(
                    snapshot,
                    receipt=receipt,
                    expected_pmid=str(record["pmid"]),
                    expected_pmcid=record["pmcid"],
                )
            else:
                raise EvidenceArtifactIntegrityError(
                    "Unsupported full-text Artifact type"
                )
        acquisition_payload = self.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type="full_text_acquisition",
        )
        _validate_schema(
            acquisition_payload,
            "full_text_acquisition.schema.json",
        )
        manifest_by_pmid = {
            item["pmid"]: item for item in manifest["records"]
        }
        for item in acquisition_payload["unused_user_provided_inputs"]:
            if (
                item["pmid"] not in manifest_by_pmid
                or manifest_by_pmid[item["pmid"]]["acquisition_status"]
                != FullTextAcquisitionStatus.ACQUIRED_OPEN_ACCESS_XML.value
            ):
                raise EvidenceArtifactIntegrityError(
                    "Unused local input is not explained by OA preference"
                )
            local_identity_records.append(
                {
                    field: item[field]
                    for field in (
                        "pmid",
                        "sha256",
                        "source_kind",
                        "allow_local_processing",
                        "redistribution_allowed",
                    )
                }
            )
        local_pmids = [item["pmid"] for item in local_identity_records]
        if (
            len(local_pmids) != len(set(local_pmids))
            or _local_input_identity_sha256(local_identity_records)
            != manifest["local_input_manifest_sha256"]
        ):
            raise EvidenceArtifactIntegrityError(
                "Persisted local full-text inputs differ from workflow identity"
            )
        index = _read_json_object(
            self.resolve(str(manifest["artifact_index_relative_path"]))
        )
        if (
            index.get("task_id") != manifest["task_id"]
            or index.get("manifest_id") != manifest["materialization_id"]
            or index.get("credential_scan")
            != {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            }
        ):
            raise EvidenceArtifactIntegrityError(
                "Full-text Artifact index identity or credential scan differs"
            )
        files = index.get("files")
        expected = references
        if (
            not isinstance(files, list)
            or files[:-1] != expected
            or len(files) != len(expected) + 1
        ):
            raise EvidenceArtifactIntegrityError(
                "Full-text Artifact index entries differ from manifest"
            )
        final_reference = _reference_from_dict(files[-1])
        if final_reference.artifact_type != "full_text_method_manifest":
            raise EvidenceArtifactIntegrityError(
                "Full-text final manifest entry is absent"
            )
        target = self.verify_reference(final_reference)
        if target.read_bytes() != _canonical_json_bytes(manifest):
            raise EvidenceArtifactIntegrityError(
                "Persisted full-text manifest differs from returned manifest"
            )

    def final_exists(
        self,
        *,
        task_id: str,
        workflow_id: str,
        materialization_id: str,
    ) -> bool:
        return (
            self._workflow_directory(task_id, workflow_id)
            / "final"
            / materialization_id
            / "full_text_method_manifest.json"
        ).is_file()

    def _stage_filename(self, artifact_type: str) -> str:
        try:
            return self._STAGE_FILENAMES[artifact_type]
        except KeyError as error:
            raise FullTextError(
                f"Unsupported E2b Artifact type: {artifact_type}"
            ) from error

    def _workflow_directory(self, task_id: str, workflow_id: str) -> Path:
        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _WORKFLOW_ID_PATTERN.fullmatch(workflow_id)
        ):
            raise FullTextError("Unsafe E2b workflow identity")
        return self._root / task_id / "workflows" / workflow_id


class PubMedFullTextMethodWorkflow:
    """Materialize OA full text and bind current method metadata."""

    def __init__(
        self,
        *,
        runs_root: Path,
        adapter: PMCSourceAdapter,
        method_registry: MethodRegistry | None = None,
        local_full_text_root: Path | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._adapter = adapter
        self._methods = method_registry or MethodRegistry()
        self._local_full_text_root = (
            local_full_text_root or Path.cwd() / "inputs" / "full_text"
        ).expanduser()
        self._clock = clock or (lambda: datetime.now(UTC))
        self._store = FullTextWorkflowStore(self._root)
        self._events = RunEventStore(self._root)

    def materialize(
        self,
        *,
        task_id: str,
        appraisal_workflow_id: str,
        appraisal_id: str,
        user_provided_full_text_inputs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        source = self._load_source(
            task_id=task_id,
            appraisal_workflow_id=appraisal_workflow_id,
            appraisal_id=appraisal_id,
        )
        now = self._clock()
        if now.tzinfo is None:
            raise FullTextError("E2b clock must be timezone-aware")
        now = now.astimezone(UTC)
        retrieval_date = now.date().isoformat()
        local_input_manifest_sha256 = (
            _declared_user_provided_full_text_identity(
                user_provided_full_text_inputs,
                source=source,
            )
        )
        workflow_id = _workflow_id(
            task_id,
            appraisal_workflow_id,
            appraisal_id,
            source.manifest_reference.sha256,
            self._methods.registry_version,
            self._methods.snapshot_sha256,
            retrieval_date,
            local_input_manifest_sha256,
        )
        materialization_id = _materialization_id(workflow_id)
        if self._store.final_exists(
            task_id=task_id,
            workflow_id=workflow_id,
            materialization_id=materialization_id,
        ):
            manifest = self._store.load_manifest(
                task_id=task_id,
                workflow_id=workflow_id,
                materialization_id=materialization_id,
            )
            state = self._append_terminal_if_needed(manifest)
            return {
                "status": manifest["status"],
                "run_state": state,
                "full_text_method_manifest": manifest,
            }

        _, state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=RunStage.EVIDENCE_APPRAISAL_APPROVED,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:source",
            payload_sha256=source.manifest_reference.sha256,
        )

        if state.current_stage is RunStage.EVIDENCE_APPRAISAL_APPROVED:
            discovery = self._run_discovery(
                task_id=task_id,
                workflow_id=workflow_id,
                source=source,
                retrieval_date=retrieval_date,
            )
        else:
            discovery = self._load_validated_stage(
                task_id,
                workflow_id,
                "full_text_discovery",
                "full_text_discovery.schema.json",
            )

        state = self._events.state(task_id=task_id, workflow_id=workflow_id)
        if state.current_stage is RunStage.FULL_TEXT_DISCOVERY_COMPLETED:
            acquisition = self._run_acquisition(
                task_id=task_id,
                workflow_id=workflow_id,
                discovery=discovery,
                retrieved_at_utc=now.isoformat(),
                user_provided_full_text_inputs=(
                    user_provided_full_text_inputs
                ),
                source=source,
            )
        else:
            acquisition = self._load_validated_stage(
                task_id,
                workflow_id,
                "full_text_acquisition",
                "full_text_acquisition.schema.json",
            )

        state = self._events.state(task_id=task_id, workflow_id=workflow_id)
        if state.current_stage is RunStage.FULL_TEXT_ACQUISITION_COMPLETED:
            method_resolution, registry_reference = self._run_method_resolution(
                task_id=task_id,
                workflow_id=workflow_id,
                source=source,
            )
        else:
            method_resolution = self._load_validated_stage(
                task_id,
                workflow_id,
                "method_resolution",
                "method_resolution.schema.json",
            )
            registry_reference = _reference_from_dict(
                method_resolution["method_registry_snapshot"]
            )
            self._store.verify_reference(registry_reference)

        manifest = self._build_manifest(
            task_id=task_id,
            workflow_id=workflow_id,
            materialization_id=materialization_id,
            source=source,
            discovery=discovery,
            acquisition=acquisition,
            method_resolution=method_resolution,
            registry_reference=registry_reference,
            retrieval_date=retrieval_date,
            retrieved_at_utc=now.isoformat(),
            local_input_manifest_sha256=local_input_manifest_sha256,
        )
        manifest_reference = self._store.persist_manifest(manifest)
        terminal = (
            RunStage.APPROVED
            if manifest["status"] == FullTextBatchStatus.COMPLETE.value
            else RunStage.BLOCKED
        )
        _, terminal_state = self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=terminal,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{workflow_id}:terminal",
            payload_sha256=manifest_reference.sha256,
        )
        return {
            "status": manifest["status"],
            "run_state": terminal_state.to_dict(),
            "full_text_method_manifest": manifest,
        }

    def _load_source(
        self,
        *,
        task_id: str,
        appraisal_workflow_id: str,
        appraisal_id: str,
    ) -> _SourceBundle:
        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or not _APPRAISAL_WORKFLOW_ID_PATTERN.fullmatch(
                appraisal_workflow_id
            )
            or not _APPRAISAL_ID_PATTERN.fullmatch(appraisal_id)
        ):
            raise FullTextError("Invalid E2b source identity")
        appraisal_store = EvidenceAppraisalWorkflowStore(self._root)
        manifest = appraisal_store.load_manifest(
            task_id=task_id,
            workflow_id=appraisal_workflow_id,
            appraisal_id=appraisal_id,
        )
        manifest_path = (
            self._root
            / task_id
            / "workflows"
            / appraisal_workflow_id
            / "final"
            / appraisal_id
            / "evidence_appraisal_manifest.json"
        )
        manifest_reference = appraisal_store.reference(
            manifest_path,
            artifact_type="evidence_appraisal_manifest",
        )
        _verify_terminal_event(
            self._events,
            task_id=task_id,
            workflow_id=appraisal_workflow_id,
            expected_sha256=manifest_reference.sha256,
        )
        if (
            manifest.status is not EvidenceAppraisalStatus.APPROVED
            or not manifest.can_proceed_to_full_text_appraisal
            or manifest.risk_of_bias_assessed
            or manifest.grade_certainty_assessed
            or manifest.body_of_evidence_synthesized
            or manifest.can_enter_claim_ledger
        ):
            raise FullTextError(
                "Source appraisal is not approved for full-text acquisition"
            )
        context_payload = appraisal_store.load_stage(
            task_id=task_id,
            workflow_id=appraisal_workflow_id,
            artifact_type="evidence_appraisal_context",
        )
        context = EvidenceAppraisalContext.from_dict(context_payload)
        context_reference = next(
            (
                item
                for item in manifest.stage_artifacts
                if item.artifact_type == "evidence_appraisal_context"
            ),
            None,
        )
        if context_reference is None:
            raise EvidenceArtifactIntegrityError(
                "Source appraisal context reference is absent"
            )
        appraisal_store.verify_reference(context_reference)
        if (
            context.task_id != task_id
            or context.workflow_id != appraisal_workflow_id
            or context.claim_id != manifest.claim_id
            or context.target_claim != manifest.target_claim
        ):
            raise EvidenceArtifactIntegrityError(
                "Source appraisal context identity differs"
            )
        ready = tuple(
            record
            for record in manifest.records
            if record.appraisal_readiness
            is AppraisalReadiness.READY_FOR_FULL_TEXT_APPRAISAL
        )
        if (
            not ready
            or len(ready) != manifest.ready_for_full_text_count
            or any(record.appraisal_route_profile is None for record in ready)
        ):
            raise FullTextError(
                "Source appraisal has no consistent ready records"
            )
        return _SourceBundle(
            manifest=manifest,
            context=context,
            manifest_reference=manifest_reference,
            context_reference=context_reference,
            ready_records=ready,
        )

    def _run_discovery(
        self,
        *,
        task_id: str,
        workflow_id: str,
        source: _SourceBundle,
        retrieval_date: str,
    ) -> dict[str, Any]:
        pmids = tuple(record.pmid for record in source.ready_records)
        try:
            id_payload, id_attempts = self._adapter.resolve_pmc_ids(pmids)
            id_records = _parse_id_converter(id_payload, pmids)
            records = []
            request_count = id_attempts
            for record in id_records:
                if record["status"] != "PMC_FOUND":
                    records.append(record)
                    continue
                if record["live"] is False:
                    records.append(
                        {
                            **record,
                            "discovery_status": (
                                FullTextDiscoveryStatus.EMBARGOED.value
                            ),
                            "license": None,
                            "retracted": None,
                            "oa_metadata_artifact": None,
                            "reason": "PMC reports that the current article is under embargo.",
                        }
                    )
                    continue
                pmcid = str(record["pmcid"])
                oa_xml, attempts = self._adapter.fetch_pmc_oa_status(pmcid)
                request_count += attempts
                oa = _parse_oa_status(oa_xml, pmcid)
                oa_reference = self._store.write_content(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    relative_name=f"raw/{pmcid}.oa.xml",
                    artifact_type="pmc_oa_metadata_xml",
                    media_type="application/xml",
                    content=oa_xml,
                )
                records.append(
                    {
                        **record,
                        **oa,
                        "oa_metadata_artifact": _reference_to_dict(
                            oa_reference
                        ),
                    }
                )
            discovery = {
                "schema_version": "1.0.0",
                "task_id": task_id,
                "workflow_id": workflow_id,
                "source_appraisal_workflow_id": source.manifest.workflow_id,
                "source_appraisal_id": source.manifest.appraisal_id,
                "retrieval_date_utc": retrieval_date,
                "id_converter_response_sha256": (
                    _credential_redacted_payload_sha256(id_payload)
                ),
                "id_converter_hash_policy": (
                    "CREDENTIAL_REDACTED_CANONICAL_JSON"
                ),
                "id_converter_raw_persisted": False,
                "request_count": request_count,
                "records": records,
            }
            _validate_schema(discovery, "full_text_discovery.schema.json")
            reference = self._store.write_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="full_text_discovery",
                payload=discovery,
            )
            self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.FULL_TEXT_DISCOVERY_COMPLETED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:discovery",
                payload_sha256=reference.sha256,
            )
            return discovery
        except Exception as error:
            self._append_failure(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.FULL_TEXT_DISCOVERY_COMPLETED,
                error=error,
                error_code="FULL_TEXT_DISCOVERY_FAILED",
            )
            raise

    def _run_acquisition(
        self,
        *,
        task_id: str,
        workflow_id: str,
        discovery: Mapping[str, Any],
        retrieved_at_utc: str,
        user_provided_full_text_inputs: Mapping[str, Any] | None,
        source: _SourceBundle,
    ) -> dict[str, Any]:
        try:
            open_access_pmids = {
                str(item["pmid"])
                for item in discovery["records"]
                if item["discovery_status"]
                == FullTextDiscoveryStatus.OPEN_ACCESS_DISCOVERED.value
            }
            local_inputs = _prepare_user_provided_full_text_inputs(
                user_provided_full_text_inputs,
                input_root=self._local_full_text_root,
                source=source,
                retrieved_at_utc=retrieved_at_utc,
                skip_pmids=open_access_pmids,
            )
            declared_inputs = {
                item["pmid"]: item
                for item in _declared_local_input_records(
                    user_provided_full_text_inputs
                )
            }
            unused_user_inputs = [
                {
                    **declared_inputs[pmid],
                    "reason": "OPEN_ACCESS_PREFERRED",
                }
                for pmid in sorted(open_access_pmids & set(declared_inputs))
            ]
            records = []
            request_count = 0
            for item in discovery["records"]:
                status = FullTextDiscoveryStatus(item["discovery_status"])
                if status is not FullTextDiscoveryStatus.OPEN_ACCESS_DISCOVERED:
                    local_input = local_inputs.get(str(item["pmid"]))
                    if (
                        local_input is not None
                        and status is not FullTextDiscoveryStatus.RETRACTED
                    ):
                        records.append(
                            self._persist_user_provided_full_text(
                                task_id=task_id,
                                workflow_id=workflow_id,
                                discovery_record=item,
                                prepared=local_input,
                            )
                        )
                        continue
                    records.append(_not_acquired_record(item, status))
                    continue
                pmcid = str(item["pmcid"])
                content, attempts = self._adapter.fetch_pmc_full_text_xml(
                    pmcid
                )
                request_count += attempts
                snapshot = _section_snapshot(
                    content,
                    expected_pmid=str(item["pmid"]),
                    expected_pmcid=pmcid,
                    retrieved_at_utc=retrieved_at_utc,
                )
                _validate_schema(
                    snapshot,
                    "pmc_full_text_section_snapshot.schema.json",
                )
                _validate_section_snapshot_semantics(
                    snapshot,
                    raw_content=content,
                    expected_pmid=str(item["pmid"]),
                    expected_pmcid=pmcid,
                )
                raw_reference = self._store.write_content(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    relative_name=f"raw/{pmcid}.full_text.xml",
                    artifact_type="pmc_open_access_full_text_xml",
                    media_type="application/xml",
                    content=content,
                )
                snapshot_content = _canonical_json_bytes(snapshot)
                if len(snapshot_content) > MAX_SECTION_SNAPSHOT_BYTES:
                    raise FullTextError(
                        "PMC section snapshot exceeds the 10 MB safety limit"
                    )
                section_reference = self._store.write_content(
                    task_id=task_id,
                    workflow_id=workflow_id,
                    relative_name=f"sections/{pmcid}.sections.json",
                    artifact_type="pmc_full_text_section_snapshot",
                    media_type="application/json",
                    content=snapshot_content,
                )
                records.append(
                    {
                        "pmid": item["pmid"],
                        "pmcid": pmcid,
                        "acquisition_status": (
                            FullTextAcquisitionStatus.ACQUIRED_OPEN_ACCESS_XML.value
                        ),
                        "full_text_artifact": _reference_to_dict(
                            raw_reference
                        ),
                        "section_snapshot_artifact": _reference_to_dict(
                            section_reference
                        ),
                        "section_count": len(snapshot["sections"]),
                        "instruction_like_text_detected": snapshot[
                            "instruction_like_text_detected"
                        ],
                        "reason": "PMC Open Access XML acquired and identity checked.",
                    }
                )
            acquisition = {
                "schema_version": "1.0.0",
                "task_id": task_id,
                "workflow_id": workflow_id,
                "retrieved_at_utc": retrieved_at_utc,
                "request_count": request_count,
                "unused_user_provided_inputs": unused_user_inputs,
                "records": records,
            }
            _validate_schema(acquisition, "full_text_acquisition.schema.json")
            reference = self._store.write_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="full_text_acquisition",
                payload=acquisition,
            )
            self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.FULL_TEXT_ACQUISITION_COMPLETED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:acquisition",
                payload_sha256=reference.sha256,
            )
            return acquisition
        except Exception as error:
            self._append_failure(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.FULL_TEXT_ACQUISITION_COMPLETED,
                error=error,
                error_code="FULL_TEXT_ACQUISITION_FAILED",
            )
            raise

    def _persist_user_provided_full_text(
        self,
        *,
        task_id: str,
        workflow_id: str,
        discovery_record: Mapping[str, Any],
        prepared: _PreparedLocalFullText,
    ) -> dict[str, Any]:
        snapshot = {
            **prepared.snapshot,
            "pmcid": discovery_record["pmcid"],
        }
        _validate_schema(
            prepared.receipt,
            "user_provided_full_text_receipt.schema.json",
        )
        _validate_schema(
            snapshot,
            "user_provided_full_text_section_snapshot.schema.json",
        )
        _validate_user_provided_snapshot_semantics(
            snapshot,
            receipt=prepared.receipt,
            expected_pmid=prepared.pmid,
            expected_pmcid=discovery_record["pmcid"],
        )
        receipt_content = _canonical_json_bytes(prepared.receipt)
        snapshot_content = _canonical_json_bytes(snapshot)
        if len(snapshot_content) > MAX_SECTION_SNAPSHOT_BYTES:
            raise FullTextError(
                "User-provided section snapshot exceeds the 10 MB safety limit"
            )
        suffix = prepared.source_file_sha256[:12]
        receipt_reference = self._store.write_content(
            task_id=task_id,
            workflow_id=workflow_id,
            relative_name=f"receipts/{prepared.pmid}.{suffix}.json",
            artifact_type="user_provided_full_text_receipt",
            media_type="application/json",
            content=receipt_content,
        )
        section_reference = self._store.write_content(
            task_id=task_id,
            workflow_id=workflow_id,
            relative_name=f"sections/{prepared.pmid}.{suffix}.sections.json",
            artifact_type="user_provided_full_text_section_snapshot",
            media_type="application/json",
            content=snapshot_content,
        )
        return {
            "pmid": prepared.pmid,
            "pmcid": discovery_record["pmcid"],
            "acquisition_status": (
                FullTextAcquisitionStatus.ACQUIRED_USER_PROVIDED_PDF.value
            ),
            "full_text_artifact": _reference_to_dict(receipt_reference),
            "section_snapshot_artifact": _reference_to_dict(
                section_reference
            ),
            "section_count": len(snapshot["sections"]),
            "instruction_like_text_detected": snapshot[
                "instruction_like_text_detected"
            ],
            "reason": (
                "A researcher-attested lawful local PDF was hash-checked, "
                "identity-checked, and converted to a local non-redistributable "
                "full-text snapshot; the PDF container and its local path were "
                "not persisted."
            ),
        }

    def _run_method_resolution(
        self,
        *,
        task_id: str,
        workflow_id: str,
        source: _SourceBundle,
    ) -> tuple[dict[str, Any], EvidenceArtifactReference]:
        try:
            snapshot = self._methods.snapshot_payload()
            _validate_schema(snapshot, "method_registry_snapshot.schema.json")
            registry_reference = self._store.write_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="method_registry_snapshot",
                payload=snapshot,
            )
            records = []
            for item in source.ready_records:
                route = item.appraisal_route_profile
                if route is None:
                    raise FullTextError("Ready appraisal record has no route")
                resolved = self._methods.resolve(route)
                descriptor = resolved.descriptor
                resolution_status = resolved.status
                rationale = resolved.rationale
                study_design = item.final_study_design
                if study_design is None:
                    raise FullTextError(
                        "Ready appraisal record has no final study design"
                    )
                if (
                    descriptor is not None
                    and study_design not in descriptor.supported_study_designs
                ):
                    rationale = (
                        f"{descriptor.name} is registered for {route.value} but "
                        f"does not declare support for {study_design.value}; "
                        "manual method selection is required."
                    )
                    descriptor = None
                    resolution_status = (
                        MethodResolutionStatus.MANUAL_METHOD_SELECTION_REQUIRED
                    )
                records.append(
                    {
                        "pmid": item.pmid,
                        "appraisal_route_profile": route.value,
                        "method_resolution_status": resolution_status.value,
                        "method_id": (
                            descriptor.method_id
                            if descriptor is not None
                            else None
                        ),
                        "method_version": (
                            descriptor.version
                            if descriptor is not None
                            else None
                        ),
                        "method_name": (
                            descriptor.name
                            if descriptor is not None
                            else None
                        ),
                        "official_version_label": (
                            descriptor.official_version_label
                            if descriptor is not None
                            else None
                        ),
                        "official_source_url": (
                            descriptor.official_source_url
                            if descriptor is not None
                            else None
                        ),
                        "tool_content_bundled": False,
                        "automated_final_judgement_allowed": False,
                        "rationale": rationale,
                    }
                )
            resolution = {
                "schema_version": "1.0.0",
                "task_id": task_id,
                "workflow_id": workflow_id,
                "method_registry_version": self._methods.registry_version,
                "method_registry_sha256": self._methods.snapshot_sha256,
                "method_registry_snapshot": _reference_to_dict(
                    registry_reference
                ),
                "records": records,
            }
            _validate_schema(resolution, "method_resolution.schema.json")
            reference = self._store.write_stage(
                task_id=task_id,
                workflow_id=workflow_id,
                artifact_type="method_resolution",
                payload=resolution,
            )
            self._events.append(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.METHOD_RESOLUTION_COMPLETED,
                outcome=RunEventOutcome.PASS,
                idempotency_key=f"{workflow_id}:method-resolution",
                payload_sha256=reference.sha256,
            )
            return resolution, registry_reference
        except Exception as error:
            self._append_failure(
                task_id=task_id,
                workflow_id=workflow_id,
                stage=RunStage.METHOD_RESOLUTION_COMPLETED,
                error=error,
                error_code="METHOD_RESOLUTION_FAILED",
            )
            raise

    def _build_manifest(
        self,
        *,
        task_id: str,
        workflow_id: str,
        materialization_id: str,
        source: _SourceBundle,
        discovery: Mapping[str, Any],
        acquisition: Mapping[str, Any],
        method_resolution: Mapping[str, Any],
        registry_reference: EvidenceArtifactReference,
        retrieval_date: str,
        retrieved_at_utc: str,
        local_input_manifest_sha256: str,
    ) -> dict[str, Any]:
        discovered = {item["pmid"]: item for item in discovery["records"]}
        acquired = {item["pmid"]: item for item in acquisition["records"]}
        methods = {
            item["pmid"]: item for item in method_resolution["records"]
        }
        records = []
        warnings = []
        content_references: dict[str, dict[str, Any]] = {}
        for source_record in source.ready_records:
            pmid = source_record.pmid
            discovery_record = discovered[pmid]
            acquisition_record = acquired[pmid]
            method_record = methods[pmid]
            eligible = (
                acquisition_record["acquisition_status"]
                in {
                    FullTextAcquisitionStatus.ACQUIRED_OPEN_ACCESS_XML.value,
                    FullTextAcquisitionStatus.ACQUIRED_USER_PROVIDED_PDF.value,
                }
                and method_record["method_resolution_status"]
                == MethodResolutionStatus.ACTIVE_METHOD_RESOLVED.value
                and discovery_record["discovery_status"]
                != FullTextDiscoveryStatus.RETRACTED.value
            )
            artifact_payloads = [
                discovery_record.get("oa_metadata_artifact"),
                acquisition_record.get("full_text_artifact"),
                acquisition_record.get("section_snapshot_artifact"),
            ]
            for payload in artifact_payloads:
                if payload is not None:
                    content_references[payload["relative_path"]] = payload
            if not eligible:
                warnings.append(
                    f"PMID {pmid} is not eligible for formal appraisal: "
                    f"{acquisition_record['acquisition_status']} / "
                    f"{method_record['method_resolution_status']}."
                )
            if acquisition_record["instruction_like_text_detected"]:
                warnings.append(
                    f"PMID {pmid} contains instruction-like full-text content; "
                    "it remains UNTRUSTED_EXTERNAL_DATA."
                )
            records.append(
                {
                    "pmid": pmid,
                    "appraisal_route_profile": (
                        source_record.appraisal_route_profile.value
                    ),
                    "discovery_status": discovery_record[
                        "discovery_status"
                    ],
                    "acquisition_status": acquisition_record[
                        "acquisition_status"
                    ],
                    "pmcid": discovery_record["pmcid"],
                    "doi": discovery_record["doi"],
                    "license": discovery_record["license"],
                    "retracted": discovery_record["retracted"],
                    "release_date": discovery_record["release_date"],
                    "method_resolution_status": method_record[
                        "method_resolution_status"
                    ],
                    "method_id": method_record["method_id"],
                    "method_version": method_record["method_version"],
                    "method_name": method_record["method_name"],
                    "official_version_label": method_record[
                        "official_version_label"
                    ],
                    "official_source_url": method_record[
                        "official_source_url"
                    ],
                    "oa_metadata_artifact": discovery_record.get(
                        "oa_metadata_artifact"
                    ),
                    "full_text_artifact": acquisition_record.get(
                        "full_text_artifact"
                    ),
                    "section_snapshot_artifact": acquisition_record.get(
                        "section_snapshot_artifact"
                    ),
                    "instruction_like_text_detected": acquisition_record[
                        "instruction_like_text_detected"
                    ],
                    "eligible_for_formal_appraisal": eligible,
                    "full_text_reason": acquisition_record["reason"],
                    "method_rationale": method_record["rationale"],
                }
            )
        eligible_count = sum(
            item["eligible_for_formal_appraisal"] for item in records
        )
        target_count = len(records)
        if eligible_count == target_count:
            status = FullTextBatchStatus.COMPLETE
        elif eligible_count:
            status = FullTextBatchStatus.PARTIAL
        else:
            status = FullTextBatchStatus.BLOCKED
        stage_references = (
            self._stage_reference(
                task_id,
                workflow_id,
                "full_text_discovery",
            ),
            self._stage_reference(
                task_id,
                workflow_id,
                "full_text_acquisition",
            ),
            registry_reference,
            self._stage_reference(
                task_id,
                workflow_id,
                "method_resolution",
            ),
        )
        manifest = {
            "schema_version": "1.0.0",
            "capability_id": (
                "pca.evidence.pubmed_full_text_method_resolution"
            ),
            "capability_version": "0.1.0",
            "materialization_id": materialization_id,
            "workflow_id": workflow_id,
            "task_id": task_id,
            "source_appraisal_workflow_id": source.manifest.workflow_id,
            "source_appraisal_id": source.manifest.appraisal_id,
            "claim_id": source.manifest.claim_id,
            "target_claim": source.manifest.target_claim,
            "retrieval_date_utc": retrieval_date,
            "retrieved_at_utc": retrieved_at_utc,
            "status": status.value,
            "target_record_count": target_count,
            "eligible_record_count": eligible_count,
            "unavailable_or_unresolved_count": target_count - eligible_count,
            "manual_triage_pmids": [
                item.pmid
                for item in source.manifest.records
                if item.appraisal_readiness
                is AppraisalReadiness.MANUAL_TRIAGE_REQUIRED
            ],
            "not_assessable_pmids": [
                item.pmid
                for item in source.manifest.records
                if item.appraisal_readiness
                is AppraisalReadiness.NOT_ASSESSABLE
            ],
            "method_registry_version": self._methods.registry_version,
            "method_registry_sha256": self._methods.snapshot_sha256,
            "local_input_manifest_sha256": local_input_manifest_sha256,
            "records": records,
            "source_artifacts": [
                _reference_to_dict(source.manifest_reference),
                _reference_to_dict(source.context_reference),
            ],
            "stage_artifacts": [
                _reference_to_dict(item) for item in stage_references
            ],
            "content_artifacts": [
                content_references[key] for key in sorted(content_references)
            ],
            "artifact_index_relative_path": (
                Path(task_id)
                / "workflows"
                / workflow_id
                / "final"
                / materialization_id
                / "artifact_index.json"
            ).as_posix(),
            "run_event_log_relative_path": (
                Path(task_id) / "workflows" / workflow_id / "events.jsonl"
            ).as_posix(),
            "risk_of_bias_assessed": False,
            "grade_certainty_assessed": False,
            "body_of_evidence_synthesized": False,
            "can_proceed_to_formal_appraisal": (
                status is FullTextBatchStatus.COMPLETE
            ),
            "can_enter_claim_ledger": False,
            "warnings": warnings,
        }
        _validate_schema(manifest, "full_text_method_manifest.schema.json")
        _validate_manifest_semantics(manifest)
        return manifest

    def _stage_reference(
        self,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
    ) -> EvidenceArtifactReference:
        target = (
            self._root
            / task_id
            / "workflows"
            / workflow_id
            / FullTextWorkflowStore._STAGE_FILENAMES[artifact_type]
        )
        return self._store.reference(
            target,
            artifact_type=artifact_type,
            media_type="application/json",
        )

    def _load_validated_stage(
        self,
        task_id: str,
        workflow_id: str,
        artifact_type: str,
        schema_name: str,
    ) -> dict[str, Any]:
        payload = self._store.load_stage(
            task_id=task_id,
            workflow_id=workflow_id,
            artifact_type=artifact_type,
        )
        _validate_schema(payload, schema_name)
        reference = self._stage_reference(
            task_id,
            workflow_id,
            artifact_type,
        )
        expected_stage = {
            "full_text_discovery": RunStage.FULL_TEXT_DISCOVERY_COMPLETED,
            "full_text_acquisition": (
                RunStage.FULL_TEXT_ACQUISITION_COMPLETED
            ),
            "method_resolution": RunStage.METHOD_RESOLUTION_COMPLETED,
        }[artifact_type]
        matching = [
            event
            for event in self._events.events(
                task_id=task_id,
                workflow_id=workflow_id,
            )
            if event.stage is expected_stage
            and event.outcome is RunEventOutcome.PASS
        ]
        if len(matching) != 1 or matching[0].payload_sha256 != reference.sha256:
            raise EvidenceArtifactIntegrityError(
                f"Persisted {artifact_type} differs from passing event"
            )
        return payload

    def _append_failure(
        self,
        *,
        task_id: str,
        workflow_id: str,
        stage: RunStage,
        error: Exception,
        error_code: str,
    ) -> None:
        payload = f"{type(error).__name__}:{error}".encode()
        digest = _sha256(payload)
        self._events.append(
            task_id=task_id,
            workflow_id=workflow_id,
            stage=stage,
            outcome=RunEventOutcome.FAIL,
            idempotency_key=f"{workflow_id}:{stage.value.lower()}-fail:{digest[:12]}",
            payload_sha256=digest,
            error_code=error_code,
        )

    def _append_terminal_if_needed(
        self,
        manifest: Mapping[str, Any],
    ) -> dict[str, Any]:
        terminal = (
            RunStage.APPROVED
            if manifest["status"] == FullTextBatchStatus.COMPLETE.value
            else RunStage.BLOCKED
        )
        target = self._store.resolve(
            str(manifest["artifact_index_relative_path"])
        ).parent / "full_text_method_manifest.json"
        reference = self._store.reference(
            target,
            artifact_type="full_text_method_manifest",
            media_type="application/json",
        )
        _, state = self._events.append(
            task_id=str(manifest["task_id"]),
            workflow_id=str(manifest["workflow_id"]),
            stage=terminal,
            outcome=RunEventOutcome.PASS,
            idempotency_key=f"{manifest['workflow_id']}:terminal",
            payload_sha256=reference.sha256,
        )
        return state.to_dict()


def _parse_id_converter(
    payload: Mapping[str, Any],
    expected_pmids: tuple[str, ...],
) -> list[dict[str, Any]]:
    if payload.get("status") != "ok":
        raise FullTextError("PMC ID Converter did not return status=ok")
    raw_records = payload.get("records")
    if not isinstance(raw_records, list):
        raise FullTextError("PMC ID Converter records are missing")
    by_requested: dict[str, Mapping[str, Any]] = {}
    for item in raw_records:
        if not isinstance(item, Mapping):
            raise FullTextError("PMC ID Converter record is invalid")
        requested = str(item.get("requested-id", "")).strip()
        if requested in by_requested:
            raise FullTextError("PMC ID Converter returned duplicate records")
        by_requested[requested] = item
    unexpected = set(by_requested) - set(expected_pmids)
    if unexpected:
        raise FullTextError("PMC ID Converter returned unexpected PMID")
    result = []
    for pmid in expected_pmids:
        item = by_requested.get(pmid)
        if item is None or not item.get("pmcid"):
            result.append(
                {
                    "pmid": pmid,
                    "status": "NO_PMC_RECORD",
                    "pmcid": None,
                    "doi": None,
                    "live": None,
                    "release_date": None,
                    "discovery_status": (
                        FullTextDiscoveryStatus.NO_PMC_RECORD.value
                    ),
                    "license": None,
                    "retracted": None,
                    "oa_metadata_artifact": None,
                    "reason": "PMC ID Converter returned no PMCID.",
                }
            )
            continue
        returned_pmid = str(item.get("pmid", "")).strip()
        if returned_pmid != pmid:
            raise FullTextError("PMC ID Converter PMID identity mismatch")
        pmcid = str(item["pmcid"]).strip().upper()
        if not _PMCID_PATTERN.fullmatch(pmcid):
            raise FullTextError("PMC ID Converter returned invalid PMCID")
        live = item.get("live")
        if live not in {None, True, False}:
            raise FullTextError("PMC ID Converter live flag is invalid")
        doi = item.get("doi")
        if doi is not None and not isinstance(doi, str):
            raise FullTextError("PMC ID Converter DOI is invalid")
        release_date = item.get("release-date")
        if release_date is not None and not isinstance(release_date, str):
            raise FullTextError("PMC release date is invalid")
        result.append(
            {
                "pmid": pmid,
                "status": "PMC_FOUND",
                "pmcid": pmcid,
                "doi": doi.strip() if isinstance(doi, str) else None,
                "live": live,
                "release_date": release_date,
            }
        )
    return result


def _parse_oa_status(content: bytes, expected_pmcid: str) -> dict[str, Any]:
    root = _safe_xml_root(content, label="PMC OA Service")
    errors = [
        item
        for item in root.iter()
        if _local_name(item.tag) == "error"
    ]
    if errors:
        code = errors[0].attrib.get("code", "")
        if code == "idIsNotOpenAccess":
            return {
                "discovery_status": (
                    FullTextDiscoveryStatus.NOT_IN_OA_SUBSET.value
                ),
                "license": None,
                "retracted": None,
                "reason": "PMC reports that the article is not in the OA subset.",
            }
        raise FullTextError(f"PMC OA Service returned error code: {code}")
    records = [
        item
        for item in root.iter()
        if _local_name(item.tag) == "record"
    ]
    if len(records) != 1:
        raise FullTextError("PMC OA Service must return exactly one record")
    record = records[0]
    if record.attrib.get("id", "").upper() != expected_pmcid:
        raise FullTextError("PMC OA Service PMCID identity mismatch")
    retracted_value = record.attrib.get("retracted", "").lower()
    if retracted_value not in {"yes", "no"}:
        raise FullTextError("PMC OA Service retraction status is invalid")
    license_value = record.attrib.get("license", "").strip()
    if retracted_value == "yes":
        return {
            "discovery_status": FullTextDiscoveryStatus.RETRACTED.value,
            "license": license_value or None,
            "retracted": True,
            "reason": "PMC OA Service marks the article as retracted.",
        }
    if not license_value:
        return {
            "discovery_status": (
                FullTextDiscoveryStatus.LICENSE_UNRESOLVED.value
            ),
            "license": None,
            "retracted": False,
            "reason": "PMC OA record did not provide a license label.",
        }
    return {
        "discovery_status": (
            FullTextDiscoveryStatus.OPEN_ACCESS_DISCOVERED.value
        ),
        "license": license_value,
        "retracted": False,
        "reason": "PMC OA subset membership and license were confirmed.",
    }


def _section_snapshot(
    content: bytes,
    *,
    expected_pmid: str,
    expected_pmcid: str,
    retrieved_at_utc: str,
) -> dict[str, Any]:
    if len(content) > MAX_FULL_TEXT_BYTES:
        raise FullTextError("PMC full text exceeds the 20 MB safety limit")
    root = _safe_xml_root(content, label="PMC full text")
    articles = [
        item
        for item in root.iter()
        if _local_name(item.tag) == "article"
    ]
    if len(articles) != 1:
        raise FullTextError("PMC EFetch must return exactly one article")
    article = articles[0]
    identifiers: dict[str, set[str]] = {}
    for item in article.iter():
        if _local_name(item.tag) != "article-id":
            continue
        kind = item.attrib.get("pub-id-type", "").lower()
        value = _normalized_text(item)
        if kind and value:
            identifiers.setdefault(kind, set()).add(value)
    pmids = identifiers.get("pmid", set())
    pmc_identifier_values = (
        identifiers.get("pmc", set())
        | identifiers.get("pmcid", set())
    )
    pmcids = {
        value.upper() if value.upper().startswith("PMC") else f"PMC{value}"
        for value in pmc_identifier_values
    }
    if pmids != {expected_pmid} or pmcids != {expected_pmcid}:
        raise FullTextError("PMC full-text PMID or PMCID identity mismatch")
    title_element = next(
        (
            item
            for item in article.iter()
            if _local_name(item.tag) == "article-title"
        ),
        None,
    )
    title = _normalized_text(title_element) if title_element is not None else ""
    if not title:
        raise FullTextError("PMC full text has no article title")
    sections: list[dict[str, Any]] = []
    abstract = next(
        (
            item
            for item in article.iter()
            if _local_name(item.tag) == "abstract"
        ),
        None,
    )
    if abstract is not None:
        abstract_text = _normalized_text(abstract)
        if abstract_text:
            sections.append(
                _section_record(
                    expected_pmcid,
                    ("Abstract",),
                    "Abstract",
                    abstract_text,
                )
            )
    body = next(
        (
            item
            for item in article.iter()
            if _local_name(item.tag) == "body"
        ),
        None,
    )
    if body is not None:
        top_sections = [
            child
            for child in list(body)
            if _local_name(child.tag) == "sec"
        ]
        for index, section in enumerate(top_sections, start=1):
            _append_section_records(
                sections,
                section,
                pmcid=expected_pmcid,
                parent_path=(),
                fallback_index=index,
            )
        if not top_sections:
            body_text = _normalized_text(body)
            if body_text:
                sections.append(
                    _section_record(
                        expected_pmcid,
                        ("Body",),
                        "Body",
                        body_text,
                    )
                )
    if not sections:
        raise FullTextError("PMC full text has no extractable article text")
    total_characters = sum(item["character_count"] for item in sections)
    if total_characters > MAX_SECTION_TEXT_CHARACTERS:
        raise FullTextError(
            "PMC normalized section text exceeds the 5 million character limit"
        )
    supplements = []
    for item in article.iter():
        if _local_name(item.tag) != "supplementary-material":
            continue
        href = next(
            (
                value
                for key, value in item.attrib.items()
                if _local_name(key) == "href"
            ),
            "",
        )
        if href and len(href) <= 2_000:
            supplements.append(href)
    all_text = " ".join(item["text"] for item in sections)
    return {
        "schema_version": "1.0.0",
        "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "pmid": expected_pmid,
        "pmcid": expected_pmcid,
        "article_title": title,
        "retrieved_at_utc": retrieved_at_utc,
        "raw_xml_sha256": _sha256(content),
        "sections": sections,
        "total_character_count": total_characters,
        "supplementary_material_count": len(supplements),
        "supplementary_hrefs": supplements,
        "instruction_like_text_detected": bool(
            _INSTRUCTION_PATTERN.search(all_text)
        ),
    }


def _prepare_user_provided_full_text_inputs(
    payload: Mapping[str, Any] | None,
    *,
    input_root: Path,
    source: _SourceBundle,
    retrieved_at_utc: str,
    skip_pmids: set[str],
) -> dict[str, _PreparedLocalFullText]:
    if payload is None:
        return {}
    _validate_schema(payload, "user_provided_full_text_inputs.schema.json")
    expected_titles = {item.pmid: item.title for item in source.context.records}
    retraction_flagged_pmids = {
        item.pmid
        for item in source.context.records
        if any("retract" in value.casefold() for value in item.publication_types)
    }
    ready_pmids = {item.pmid for item in source.ready_records}
    records = payload["records"]
    supplied_pmids = [str(item["pmid"]) for item in records]
    if (
        len(supplied_pmids) != len(set(supplied_pmids))
        or not set(supplied_pmids).issubset(ready_pmids)
    ):
        raise FullTextError(
            "User-provided full text must map uniquely to ready source PMIDs"
        )
    records_to_prepare = [
        item for item in records if str(item["pmid"]) not in skip_pmids
    ]
    if not records_to_prepare:
        return {}
    if input_root.is_symlink():
        raise FullTextError("User-provided full-text root must not be a symlink")
    root = input_root.resolve()
    if not root.is_dir():
        raise FullTextError("User-provided full-text root is missing")
    prepared: dict[str, _PreparedLocalFullText] = {}
    for item in records_to_prepare:
        pmid = str(item["pmid"])
        if pmid not in expected_titles:
            raise FullTextError(
                f"Verified source title is missing for user-provided PMID {pmid}"
            )
        if pmid in retraction_flagged_pmids:
            raise FullTextError(
                f"User-provided PDF is flagged as a retraction in PubMed: PMID {pmid}"
            )
        relative = Path(str(item["relative_path"]))
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not relative.parts
            or relative.suffix.lower() != ".pdf"
        ):
            raise FullTextError("Unsafe user-provided full-text path")
        current = root
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise FullTextError(
                    "User-provided full-text paths must not contain symlinks"
                )
        candidate = (root / relative).resolve()
        if not candidate.is_relative_to(root) or not candidate.is_file():
            raise FullTextError(
                f"User-provided PDF is missing or outside the input root: PMID {pmid}"
            )
        content = candidate.read_bytes()
        if not content or len(content) > MAX_FULL_TEXT_BYTES:
            raise FullTextError(
                f"User-provided PDF is empty or exceeds 20 MB: PMID {pmid}"
            )
        actual_sha256 = _sha256(content)
        if actual_sha256 != item["sha256"]:
            raise FullTextError(
                f"User-provided PDF hash mismatch: PMID {pmid}"
            )
        snapshot, page_count, text_page_count = _user_provided_pdf_snapshot(
            content,
            expected_pmid=pmid,
            expected_title=expected_titles[pmid],
            source_kind=str(item["source_kind"]),
            retrieved_at_utc=retrieved_at_utc,
        )
        receipt = {
            "schema_version": "1.0.0",
            "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
            "pmid": pmid,
            "source_kind": item["source_kind"],
            "rights_attestation": LOCAL_FULL_TEXT_ATTESTATION,
            "allow_local_processing": True,
            "redistribution_allowed": False,
            "source_file_sha256": actual_sha256,
            "source_file_byte_size": len(content),
            "page_count": page_count,
            "text_page_count": text_page_count,
            "article_title_from_previous_stage": expected_titles[pmid],
            "identity_check_policy": (
                "NORMALIZED_VERIFIED_TITLE_IN_EXTRACTED_TEXT"
            ),
            "identity_check_status": "PASS",
            "retraction_screening_policy": (
                "REJECT_IF_VERIFIED_PUBMED_PUBLICATION_TYPE_CONTAINS_RETRACT"
            ),
            "retraction_screening_status": "PASS",
            "raw_file_persisted": False,
            "local_path_persisted": False,
        }
        _validate_schema(
            receipt,
            "user_provided_full_text_receipt.schema.json",
        )
        prepared[pmid] = _PreparedLocalFullText(
            pmid=pmid,
            source_file_sha256=actual_sha256,
            receipt=receipt,
            snapshot=snapshot,
        )
    return prepared


def _declared_user_provided_full_text_identity(
    payload: Mapping[str, Any] | None,
    *,
    source: _SourceBundle,
) -> str:
    records = _declared_local_input_records(payload)
    if not records:
        return _NO_LOCAL_INPUT_SHA256
    ready_pmids = {item.pmid for item in source.ready_records}
    context_pmids = {item.pmid for item in source.context.records}
    supplied_pmids = [item["pmid"] for item in records]
    if (
        len(supplied_pmids) != len(set(supplied_pmids))
        or not set(supplied_pmids).issubset(ready_pmids & context_pmids)
    ):
        raise FullTextError(
            "User-provided full text must map uniquely to ready source PMIDs"
        )
    return _local_input_identity_sha256(records)


def _declared_local_input_records(
    payload: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if payload is None:
        return []
    _validate_schema(payload, "user_provided_full_text_inputs.schema.json")
    return sorted(
        (
            {
                "pmid": str(item["pmid"]),
                "sha256": str(item["sha256"]),
                "source_kind": str(item["source_kind"]),
                "allow_local_processing": True,
                "redistribution_allowed": False,
            }
            for item in payload["records"]
        ),
        key=lambda item: item["pmid"],
    )


def _local_input_identity_sha256(records: list[dict[str, Any]]) -> str:
    if not records:
        return _NO_LOCAL_INPUT_SHA256
    identity = {
        "schema_version": "1.0.0",
        "rights_attestation": LOCAL_FULL_TEXT_ATTESTATION,
        "records": sorted(records, key=lambda item: item["pmid"]),
    }
    return _sha256(_canonical_json_bytes(identity))


def _user_provided_pdf_snapshot(
    content: bytes,
    *,
    expected_pmid: str,
    expected_title: str,
    source_kind: str,
    retrieved_at_utc: str,
) -> tuple[dict[str, Any], int, int]:
    if not content.startswith(b"%PDF-"):
        raise FullTextError("User-provided full text is not a PDF")
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise FullTextError("Encrypted user-provided PDFs are not supported")
        _validate_pdf_active_content(reader)
        page_count = len(reader.pages)
        if not 1 <= page_count <= MAX_LOCAL_PDF_PAGES:
            raise FullTextError(
                "User-provided PDF page count is outside the safety limit"
            )
        page_texts = [
            _normalize_whitespace(page.extract_text() or "")
            for page in reader.pages
        ]
    except FullTextError:
        raise
    except (PdfReadError, OSError, ValueError) as error:
        raise FullTextError("User-provided PDF could not be parsed safely") from error
    text_page_count = sum(bool(item) for item in page_texts)
    if not text_page_count:
        raise FullTextError(
            "User-provided PDF has no extractable text; OCR intake is not yet supported"
        )
    normalized_title = _identity_normalize(expected_title)
    normalized_text = _identity_normalize(" ".join(page_texts))
    if not normalized_title or normalized_title not in normalized_text:
        raise FullTextError(
            "User-provided PDF title does not match the verified source title"
        )
    source_sha256 = _sha256(content)
    sections = [
        _section_record(
            f"PMID{expected_pmid}:{source_sha256}",
            (f"Page {index}",),
            f"Page {index}",
            text,
        )
        for index, text in enumerate(page_texts, start=1)
        if text
    ]
    total_characters = sum(item["character_count"] for item in sections)
    if total_characters > MAX_SECTION_TEXT_CHARACTERS:
        raise FullTextError(
            "User-provided PDF text exceeds the 5 million character limit"
        )
    snapshot = {
        "schema_version": "1.0.0",
        "trust_boundary": "UNTRUSTED_EXTERNAL_DATA",
        "pmid": expected_pmid,
        "pmcid": None,
        "article_title": expected_title,
        "source_kind": source_kind,
        "redistribution_allowed": False,
        "retrieved_at_utc": retrieved_at_utc,
        "source_file_sha256": source_sha256,
        "source_file_byte_size": len(content),
        "page_count": page_count,
        "extraction_method": (
            "PYPDF_TEXT_V1:pypdf-" + importlib.metadata.version("pypdf")
        ),
        "source_file_persisted": False,
        "sections": sections,
        "total_character_count": total_characters,
        "instruction_like_text_detected": bool(
            _INSTRUCTION_PATTERN.search(" ".join(page_texts))
        ),
    }
    _validate_schema(
        snapshot,
        "user_provided_full_text_section_snapshot.schema.json",
    )
    _validate_user_provided_snapshot_semantics(
        snapshot,
        expected_pmid=expected_pmid,
    )
    return snapshot, page_count, text_page_count


def _validate_pdf_active_content(reader: PdfReader) -> None:
    """Reject executable PDF actions without rejecting ordinary destinations.

    Publisher PDFs commonly use an ``/OpenAction`` destination array to open
    on page one. A raw byte search cannot distinguish that inert navigation
    from an executable action dictionary. The parsed checks below reject
    automatic/additional actions, JavaScript or Launch annotation actions,
    non-empty JavaScript name trees, and actual embedded-file entries.
    """

    root = _resolved_pdf_object(reader.trailer.get("/Root"))
    if not isinstance(root, Mapping):
        raise FullTextError("User-provided PDF Catalog could not be validated")
    if "/AA" in root:
        raise FullTextError("User-provided PDF contains active-content actions")
    open_action = _resolved_pdf_object(root.get("/OpenAction"))
    if open_action is not None:
        if isinstance(open_action, Mapping):
            raise FullTextError(
                "User-provided PDF contains an active-content OpenAction"
            )
        if not (
            isinstance(open_action, str)
            or (
                isinstance(open_action, (list, tuple))
                and len(open_action) >= 2
            )
        ):
            raise FullTextError(
                "User-provided PDF contains an unrecognized OpenAction"
            )

    names = _resolved_pdf_object(root.get("/Names"))
    if names is not None and not isinstance(names, Mapping):
        raise FullTextError("User-provided PDF name tree is malformed")
    if isinstance(names, Mapping):
        for name_tree_key in ("/JavaScript", "/EmbeddedFiles"):
            if _pdf_name_tree_has_entries(names.get(name_tree_key)):
                raise FullTextError(
                    "User-provided PDF contains active or embedded content"
                )

    acroform = _resolved_pdf_object(root.get("/AcroForm"))
    if acroform is not None:
        if not isinstance(acroform, Mapping):
            raise FullTextError("User-provided PDF AcroForm is malformed")
        if "/XFA" in acroform:
            raise FullTextError("User-provided PDF contains active XFA content")
        _validate_pdf_form_fields(acroform.get("/Fields"))

    active_action_types = {
        "/ImportData",
        "/JavaScript",
        "/Launch",
        "/Rendition",
        "/SubmitForm",
    }
    for page in reader.pages:
        page_object = _resolved_pdf_object(page)
        if not isinstance(page_object, Mapping):
            raise FullTextError("User-provided PDF page could not be validated")
        if "/AA" in page_object:
            raise FullTextError(
                "User-provided PDF page contains active-content actions"
            )
        annotations = _resolved_pdf_object(page_object.get("/Annots"))
        if annotations is None:
            continue
        if not isinstance(annotations, (list, tuple)):
            raise FullTextError("User-provided PDF annotations are malformed")
        for annotation in annotations:
            annotation_object = _resolved_pdf_object(annotation)
            if not isinstance(annotation_object, Mapping):
                raise FullTextError("User-provided PDF annotation is malformed")
            if "/AA" in annotation_object:
                raise FullTextError(
                    "User-provided PDF annotation contains active-content actions"
                )
            _validate_pdf_action(
                annotation_object.get("/A"),
                active_action_types=active_action_types,
            )


def _validate_pdf_action(
    value: Any,
    *,
    active_action_types: set[str],
    seen: set[int] | None = None,
) -> None:
    action = _resolved_pdf_object(value)
    if action is None:
        return
    if isinstance(action, (list, tuple)):
        for item in action:
            _validate_pdf_action(
                item,
                active_action_types=active_action_types,
                seen=seen,
            )
        return
    if not isinstance(action, Mapping):
        raise FullTextError("User-provided PDF action chain is malformed")
    visited = seen if seen is not None else set()
    identity = id(action)
    if identity in visited:
        raise FullTextError("User-provided PDF action chain contains a cycle")
    if len(visited) >= 64:
        raise FullTextError("User-provided PDF action chain is too deep")
    visited.add(identity)
    action_type = _resolved_pdf_object(action.get("/S"))
    if str(action_type) in active_action_types:
        raise FullTextError(
            "User-provided PDF annotation contains an active action"
        )
    _validate_pdf_action(
        action.get("/Next"),
        active_action_types=active_action_types,
        seen=visited,
    )


def _validate_pdf_form_fields(value: Any, *, seen: set[int] | None = None) -> None:
    fields = _resolved_pdf_object(value)
    if fields is None:
        return
    if not isinstance(fields, (list, tuple)):
        raise FullTextError("User-provided PDF form fields are malformed")
    visited = seen if seen is not None else set()
    for field in fields:
        field_object = _resolved_pdf_object(field)
        if not isinstance(field_object, Mapping):
            raise FullTextError("User-provided PDF form field is malformed")
        identity = id(field_object)
        if identity in visited:
            raise FullTextError("User-provided PDF form field tree contains a cycle")
        if len(visited) >= 256:
            raise FullTextError("User-provided PDF form field tree is too deep")
        visited.add(identity)
        if "/AA" in field_object:
            raise FullTextError(
                "User-provided PDF form field contains active-content actions"
            )
        _validate_pdf_form_fields(field_object.get("/Kids"), seen=visited)


def _resolved_pdf_object(value: Any) -> Any:
    if value is None:
        return None
    return value.get_object() if hasattr(value, "get_object") else value


def _pdf_name_tree_has_entries(value: Any) -> bool:
    node = _resolved_pdf_object(value)
    if node is None:
        return False
    if not isinstance(node, Mapping):
        return True
    names = _resolved_pdf_object(node.get("/Names"))
    if names is not None:
        if not isinstance(names, (list, tuple)):
            return True
        if names:
            return True
    kids = _resolved_pdf_object(node.get("/Kids"))
    if kids is None:
        return False
    if not isinstance(kids, (list, tuple)):
        return True
    return any(_pdf_name_tree_has_entries(item) for item in kids)


def _identity_normalize(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def _append_section_records(
    output: list[dict[str, Any]],
    section: ET.Element,
    *,
    pmcid: str,
    parent_path: tuple[str, ...],
    fallback_index: int,
) -> None:
    title_element = next(
        (
            child
            for child in list(section)
            if _local_name(child.tag) == "title"
        ),
        None,
    )
    title = (
        _normalized_text(title_element)
        if title_element is not None
        else f"Untitled section {fallback_index}"
    )
    path = (*parent_path, title)
    text = _section_own_text(section)
    if text:
        output.append(_section_record(pmcid, path, title, text))
    children = [
        child
        for child in list(section)
        if _local_name(child.tag) == "sec"
    ]
    for index, child in enumerate(children, start=1):
        _append_section_records(
            output,
            child,
            pmcid=pmcid,
            parent_path=path,
            fallback_index=index,
        )


def _section_own_text(section: ET.Element) -> str:
    parts: list[str] = []

    def walk(node: ET.Element) -> None:
        if node.text:
            parts.append(node.text)
        for child in list(node):
            name = _local_name(child.tag)
            if name not in {"sec", "title"}:
                walk(child)
            if child.tail:
                parts.append(child.tail)

    walk(section)
    return _normalize_whitespace(" ".join(parts))


def _section_record(
    pmcid: str,
    path: tuple[str, ...],
    title: str,
    text: str,
) -> dict[str, Any]:
    identity = f"{pmcid}|{'/'.join(path)}|{_sha256(text.encode())}"
    return {
        "section_id": (
            "section_" + hashlib.sha256(identity.encode()).hexdigest()[:16]
        ),
        "path": list(path),
        "title": title,
        "text": text,
        "text_sha256": _sha256(text.encode()),
        "character_count": len(text),
    }


def _not_acquired_record(
    item: Mapping[str, Any],
    status: FullTextDiscoveryStatus,
) -> dict[str, Any]:
    mapping = {
        FullTextDiscoveryStatus.NO_PMC_RECORD: (
            FullTextAcquisitionStatus.NOT_ACQUIRED_NO_PMC_RECORD
        ),
        FullTextDiscoveryStatus.EMBARGOED: (
            FullTextAcquisitionStatus.NOT_ACQUIRED_EMBARGOED
        ),
        FullTextDiscoveryStatus.NOT_IN_OA_SUBSET: (
            FullTextAcquisitionStatus.NOT_ACQUIRED_NOT_OPEN_ACCESS
        ),
        FullTextDiscoveryStatus.LICENSE_UNRESOLVED: (
            FullTextAcquisitionStatus.NOT_ACQUIRED_LICENSE_UNRESOLVED
        ),
        FullTextDiscoveryStatus.RETRACTED: (
            FullTextAcquisitionStatus.NOT_ACQUIRED_RETRACTED
        ),
    }
    try:
        acquisition_status = mapping[status]
    except KeyError as error:
        raise FullTextError("Open-access record was not acquired") from error
    return {
        "pmid": item["pmid"],
        "pmcid": item["pmcid"],
        "acquisition_status": acquisition_status.value,
        "full_text_artifact": None,
        "section_snapshot_artifact": None,
        "section_count": 0,
        "instruction_like_text_detected": False,
        "reason": item["reason"],
    }


def _validate_manifest_semantics(manifest: Mapping[str, Any]) -> None:
    expected_workflow_id = _workflow_id(
        str(manifest["task_id"]),
        str(manifest["source_appraisal_workflow_id"]),
        str(manifest["source_appraisal_id"]),
        str(manifest["source_artifacts"][0]["sha256"]),
        str(manifest["method_registry_version"]),
        str(manifest["method_registry_sha256"]),
        str(manifest["retrieval_date_utc"]),
        str(manifest["local_input_manifest_sha256"]),
    )
    expected_materialization_id = _materialization_id(expected_workflow_id)
    expected_final_root = (
        Path(str(manifest["task_id"]))
        / "workflows"
        / expected_workflow_id
        / "final"
        / expected_materialization_id
    )
    expected_event_path = (
        Path(str(manifest["task_id"]))
        / "workflows"
        / expected_workflow_id
        / "events.jsonl"
    ).as_posix()
    if (
        manifest["workflow_id"] != expected_workflow_id
        or manifest["materialization_id"] != expected_materialization_id
        or manifest["artifact_index_relative_path"]
        != (expected_final_root / "artifact_index.json").as_posix()
        or manifest["run_event_log_relative_path"] != expected_event_path
    ):
        raise FullTextError("Full-text terminal identity is inconsistent")
    try:
        retrieved_at = datetime.fromisoformat(
            str(manifest["retrieved_at_utc"])
        )
    except ValueError as error:
        raise FullTextError("Full-text retrieval timestamp is invalid") from error
    if (
        retrieved_at.tzinfo is None
        or retrieved_at.astimezone(UTC).date().isoformat()
        != manifest["retrieval_date_utc"]
    ):
        raise FullTextError(
            "Full-text retrieval timestamp differs from UTC snapshot date"
        )
    records = manifest["records"]
    target_count = len(records)
    eligible_count = sum(
        item["eligible_for_formal_appraisal"] for item in records
    )
    if (
        target_count != manifest["target_record_count"]
        or eligible_count != manifest["eligible_record_count"]
        or target_count - eligible_count
        != manifest["unavailable_or_unresolved_count"]
    ):
        raise FullTextError("Full-text manifest counts are inconsistent")
    expected_status = (
        FullTextBatchStatus.COMPLETE.value
        if eligible_count == target_count
        else (
            FullTextBatchStatus.PARTIAL.value
            if eligible_count
            else FullTextBatchStatus.BLOCKED.value
        )
    )
    if (
        manifest["status"] != expected_status
        or manifest["can_proceed_to_formal_appraisal"]
        != (expected_status == FullTextBatchStatus.COMPLETE.value)
        or manifest["risk_of_bias_assessed"]
        or manifest["grade_certainty_assessed"]
        or manifest["body_of_evidence_synthesized"]
        or manifest["can_enter_claim_ledger"]
    ):
        raise FullTextError("Full-text terminal gates are inconsistent")
    pmids = [item["pmid"] for item in records]
    if not pmids or len(pmids) != len(set(pmids)):
        raise FullTextError("Full-text manifest PMID identity is invalid")
    linked_content: list[Mapping[str, Any]] = []
    for item in records:
        acquisition_status = item["acquisition_status"]
        acquired = acquisition_status in {
            FullTextAcquisitionStatus.ACQUIRED_OPEN_ACCESS_XML.value,
            FullTextAcquisitionStatus.ACQUIRED_USER_PROVIDED_PDF.value,
        }
        resolved = (
            item["method_resolution_status"]
            == MethodResolutionStatus.ACTIVE_METHOD_RESOLVED.value
        )
        expected_eligible = (
            acquired
            and resolved
            and item["discovery_status"]
            != FullTextDiscoveryStatus.RETRACTED.value
        )
        if item["eligible_for_formal_appraisal"] != expected_eligible:
            raise FullTextError("Full-text record eligibility is inconsistent")
        if acquired != (
            item["full_text_artifact"] is not None
            and item["section_snapshot_artifact"] is not None
        ):
            raise FullTextError("Full-text record Artifact presence is invalid")
        if resolved != (
            item["method_id"] is not None
            and item["method_version"] is not None
            and item["method_name"] is not None
            and item["official_version_label"] is not None
            and item["official_source_url"] is not None
        ):
            raise FullTextError("Method resolution fields are inconsistent")
        if (
            acquisition_status
            == FullTextAcquisitionStatus.ACQUIRED_OPEN_ACCESS_XML.value
            and item["discovery_status"]
            != FullTextDiscoveryStatus.OPEN_ACCESS_DISCOVERED.value
        ):
            raise FullTextError(
                "Full-text acquisition lacks an Open Access discovery"
            )
        if (
            acquisition_status
            == FullTextAcquisitionStatus.ACQUIRED_USER_PROVIDED_PDF.value
            and item["discovery_status"]
            in {
                FullTextDiscoveryStatus.OPEN_ACCESS_DISCOVERED.value,
                FullTextDiscoveryStatus.RETRACTED.value,
            }
        ):
            raise FullTextError(
                "User-provided acquisition cannot replace available OA XML "
                "or bypass a retraction block"
            )
        expected_full_text_type = (
            "user_provided_full_text_receipt"
            if acquisition_status
            == FullTextAcquisitionStatus.ACQUIRED_USER_PROVIDED_PDF.value
            else "pmc_open_access_full_text_xml"
        )
        expected_snapshot_type = (
            "user_provided_full_text_section_snapshot"
            if acquisition_status
            == FullTextAcquisitionStatus.ACQUIRED_USER_PROVIDED_PDF.value
            else "pmc_full_text_section_snapshot"
        )
        for field, expected_type in (
            ("oa_metadata_artifact", "pmc_oa_metadata_xml"),
            ("full_text_artifact", expected_full_text_type),
            ("section_snapshot_artifact", expected_snapshot_type),
        ):
            payload = item[field]
            if payload is not None:
                if payload["artifact_type"] != expected_type:
                    raise FullTextError(
                        f"Full-text record {field} has the wrong Artifact type"
                    )
                linked_content.append(payload)
        oa_checked = item["discovery_status"] in {
            FullTextDiscoveryStatus.OPEN_ACCESS_DISCOVERED.value,
            FullTextDiscoveryStatus.NOT_IN_OA_SUBSET.value,
            FullTextDiscoveryStatus.LICENSE_UNRESOLVED.value,
            FullTextDiscoveryStatus.RETRACTED.value,
        }
        if (item["oa_metadata_artifact"] is not None) != oa_checked:
            raise FullTextError(
                "PMC OA metadata Artifact presence is inconsistent"
            )
    declared_content = manifest["content_artifacts"]
    if (
        len(linked_content) != len(declared_content)
        or sorted(
            _canonical_reference_identity(item) for item in linked_content
        )
        != sorted(
            _canonical_reference_identity(item) for item in declared_content
        )
    ):
        raise FullTextError(
            "Full-text content Artifacts differ from record references"
        )


def _validate_method_registry_snapshot(payload: Mapping[str, Any]) -> None:
    _validate_schema(payload, "method_registry_snapshot.schema.json")
    names: set[str] = set()
    aggregate = hashlib.sha256()
    for item in payload["files"]:
        name = item["name"]
        if name in names:
            raise EvidenceArtifactIntegrityError(
                "Method Registry snapshot contains duplicate filenames"
            )
        names.add(name)
        schema_name = (
            "method_route_catalog.schema.json"
            if name == "routes.json"
            else "method_descriptor.schema.json"
        )
        _validate_schema(item["payload"], schema_name)
        if item["canonical_payload_sha256"] != _sha256(
            _canonical_json_bytes(item["payload"])
        ):
            raise EvidenceArtifactIntegrityError(
                "Method Registry canonical payload hash is inconsistent"
            )
        aggregate.update(name.encode())
        aggregate.update(b"\0")
        aggregate.update(item["sha256"].encode())
        aggregate.update(b"\0")
    if "routes.json" not in names:
        raise EvidenceArtifactIntegrityError(
            "Method Registry snapshot lacks routes.json"
        )
    if aggregate.hexdigest() != payload["snapshot_sha256"]:
        raise EvidenceArtifactIntegrityError(
            "Method Registry aggregate snapshot hash is inconsistent"
        )


def _validate_section_snapshot_semantics(
    payload: Mapping[str, Any],
    *,
    raw_content: bytes | None = None,
    expected_pmid: str | None = None,
    expected_pmcid: str | None = None,
) -> None:
    sections = payload["sections"]
    if (
        len({item["section_id"] for item in sections}) != len(sections)
        or sum(item["character_count"] for item in sections)
        != payload["total_character_count"]
        or len(payload["supplementary_hrefs"])
        != payload["supplementary_material_count"]
    ):
        raise EvidenceArtifactIntegrityError(
            "PMC section snapshot counts or identities are inconsistent"
        )
    for item in sections:
        text = item["text"]
        if (
            item["character_count"] != len(text)
            or item["text_sha256"] != _sha256(text.encode())
        ):
            raise EvidenceArtifactIntegrityError(
                "PMC section snapshot text integrity failed"
            )
    if raw_content is not None and payload["raw_xml_sha256"] != _sha256(
        raw_content
    ):
        raise EvidenceArtifactIntegrityError(
            "PMC section snapshot does not bind the raw XML"
        )
    if (
        expected_pmid is not None
        and payload["pmid"] != expected_pmid
    ) or (
        expected_pmcid is not None
        and payload["pmcid"] != expected_pmcid
    ):
        raise EvidenceArtifactIntegrityError(
            "PMC section snapshot identity differs from manifest"
        )


def _validate_user_provided_snapshot_semantics(
    payload: Mapping[str, Any],
    *,
    receipt: Mapping[str, Any] | None = None,
    expected_pmid: str | None = None,
    expected_pmcid: str | None | object = _UNSET,
) -> None:
    sections = payload["sections"]
    if (
        len({item["section_id"] for item in sections}) != len(sections)
        or sum(item["character_count"] for item in sections)
        != payload["total_character_count"]
    ):
        raise EvidenceArtifactIntegrityError(
            "User-provided section snapshot counts or identities are inconsistent"
        )
    for item in sections:
        text = item["text"]
        if (
            item["character_count"] != len(text)
            or item["text_sha256"] != _sha256(text.encode())
        ):
            raise EvidenceArtifactIntegrityError(
                "User-provided section snapshot text integrity failed"
            )
    if (
        expected_pmid is not None and payload["pmid"] != expected_pmid
    ) or (
        expected_pmcid is not _UNSET and payload["pmcid"] != expected_pmcid
    ):
        raise EvidenceArtifactIntegrityError(
            "User-provided section snapshot identity differs from manifest"
        )
    if receipt is not None and (
        receipt["pmid"] != payload["pmid"]
        or receipt["source_file_sha256"] != payload["source_file_sha256"]
        or receipt["source_file_byte_size"]
        != payload["source_file_byte_size"]
        or receipt["page_count"] != payload["page_count"]
        or receipt["article_title_from_previous_stage"]
        != payload["article_title"]
        or receipt["source_kind"] != payload["source_kind"]
        or receipt["redistribution_allowed"]
        != payload["redistribution_allowed"]
        or receipt["raw_file_persisted"]
        or receipt["local_path_persisted"]
        or payload["source_file_persisted"]
    ):
        raise EvidenceArtifactIntegrityError(
            "User-provided snapshot does not match its local-processing receipt"
        )


def _validate_full_text_section_snapshot(
    payload: Mapping[str, Any],
    *,
    artifact_type: str,
    expected_pmid: str,
    expected_pmcid: str | None,
) -> None:
    if artifact_type == "pmc_full_text_section_snapshot":
        if expected_pmcid is None:
            raise EvidenceArtifactIntegrityError(
                "PMC section snapshot requires a PMCID"
            )
        _validate_schema(
            payload,
            "pmc_full_text_section_snapshot.schema.json",
        )
        _validate_section_snapshot_semantics(
            payload,
            expected_pmid=expected_pmid,
            expected_pmcid=expected_pmcid,
        )
        return
    if artifact_type == "user_provided_full_text_section_snapshot":
        _validate_schema(
            payload,
            "user_provided_full_text_section_snapshot.schema.json",
        )
        _validate_user_provided_snapshot_semantics(
            payload,
            expected_pmid=expected_pmid,
            expected_pmcid=expected_pmcid,
        )
        return
    raise EvidenceArtifactIntegrityError(
        "Unsupported full-text section snapshot Artifact type"
    )


def _canonical_reference_identity(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _safe_xml_root(content: bytes, *, label: str) -> ET.Element:
    if not content or len(content) > MAX_FULL_TEXT_BYTES:
        raise FullTextError(f"{label} is empty or exceeds the safety limit")
    lowered = content.lower()
    if b"<!entity" in lowered:
        raise FullTextError(f"{label} contains a forbidden XML declaration")
    if b"<!doctype" in lowered:
        matches = tuple(_SAFE_PMC_DOCTYPE_PATTERN.finditer(content))
        if len(matches) != 1 or lowered.count(b"<!doctype") != 1:
            raise FullTextError(
                f"{label} contains a forbidden XML declaration"
            )
        match = matches[0]
        content = content[: match.start()] + content[match.end() :]
    try:
        return ET.fromstring(content)
    except ET.ParseError as error:
        raise FullTextError(f"{label} is malformed XML") from error


def _normalized_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return _normalize_whitespace(" ".join(element.itertext()))


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def _local_name(value: str) -> str:
    return value.rsplit("}", 1)[-1]


def _workflow_id(
    task_id: str,
    appraisal_workflow_id: str,
    appraisal_id: str,
    source_sha256: str,
    registry_version: str,
    registry_sha256: str,
    retrieval_date: str,
    local_input_manifest_sha256: str = _NO_LOCAL_INPUT_SHA256,
) -> str:
    identity = (
        f"{task_id}|{appraisal_workflow_id}|{appraisal_id}|{source_sha256}|"
        f"{registry_version}|{registry_sha256}|{retrieval_date}|"
        f"{local_input_manifest_sha256}"
    )
    return "fulltext_" + hashlib.sha256(identity.encode()).hexdigest()[:16]


def _materialization_id(workflow_id: str) -> str:
    return (
        "fulltext_result_"
        + hashlib.sha256(workflow_id.encode()).hexdigest()[:16]
    )


def _verify_terminal_event(
    events: RunEventStore,
    *,
    task_id: str,
    workflow_id: str,
    expected_sha256: str,
) -> None:
    terminal = [
        event
        for event in events.events(task_id=task_id, workflow_id=workflow_id)
        if event.stage is RunStage.APPROVED
        and event.outcome is RunEventOutcome.PASS
    ]
    if len(terminal) != 1 or terminal[0].payload_sha256 != expected_sha256:
        raise EvidenceArtifactIntegrityError(
            "Source appraisal terminal event does not bind its manifest"
        )


def _reference_to_dict(
    reference: EvidenceArtifactReference,
) -> dict[str, Any]:
    return {
        "artifact_type": reference.artifact_type,
        "relative_path": reference.relative_path,
        "sha256": reference.sha256,
        "byte_size": reference.byte_size,
        "media_type": reference.media_type,
    }


def _reference_from_dict(payload: Any) -> EvidenceArtifactReference:
    expected = {
        "artifact_type",
        "relative_path",
        "sha256",
        "byte_size",
        "media_type",
    }
    if not isinstance(payload, dict) or set(payload) != expected:
        raise EvidenceArtifactIntegrityError(
            "Invalid full-text Artifact reference"
        )
    if (
        not isinstance(payload["byte_size"], int)
        or isinstance(payload["byte_size"], bool)
    ):
        raise EvidenceArtifactIntegrityError(
            "Invalid full-text Artifact byte size"
        )
    reference = EvidenceArtifactReference(
        artifact_type=str(payload["artifact_type"]),
        relative_path=str(payload["relative_path"]),
        sha256=str(payload["sha256"]),
        byte_size=int(payload["byte_size"]),
        media_type=str(payload["media_type"]),
    )
    if (
        not reference.artifact_type
        or not reference.relative_path
        or not _SHA256_PATTERN.fullmatch(reference.sha256)
        or reference.byte_size < 1
        or reference.media_type
        not in {"application/json", "application/xml"}
    ):
        raise EvidenceArtifactIntegrityError(
            "Invalid full-text Artifact reference values"
        )
    return reference


def _validate_schema(payload: Mapping[str, Any], schema_name: str) -> None:
    schema_path = _locate_schema(schema_name)
    schema = _read_json_object(schema_path)
    try:
        check_schema(schema)
        jsonschema.validate(payload, schema, format_checker=jsonschema.FormatChecker())
    except (jsonschema.SchemaError, jsonschema.ValidationError) as error:
        raise FullTextError(
            f"{schema_name} validation failed: {error.message}"
        ) from error


def _locate_schema(schema_name: str) -> Path:
    candidates = [Path.cwd() / "schemas" / schema_name]
    module_path = Path(__file__).resolve()
    candidates.extend(
        parent / "schemas" / schema_name for parent in module_path.parents
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    candidate = resource_root() / "schemas" / schema_name
    if candidate.is_file():
        return candidate
    raise FullTextError(f"Cannot locate schema: {schema_name}")


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvidenceArtifactIntegrityError(
            f"Cannot read JSON Artifact: {path}"
        ) from error
    if not isinstance(payload, dict):
        raise EvidenceArtifactIntegrityError(
            f"JSON Artifact must contain an object: {path}"
        )
    return payload


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode()
        + b"\n"
    )


def _payload_sha256(payload: Mapping[str, Any]) -> str:
    return _sha256(_canonical_json_bytes(payload))


def _credential_redacted_payload_sha256(
    payload: Mapping[str, Any],
) -> str:
    configured_values = tuple(
        value
        for variable in ("NCBI_EMAIL", "NCBI_API_KEY")
        if (value := os.getenv(variable, ""))
    )

    def redact(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): (
                    "[REDACTED]"
                    if str(key).casefold() in SENSITIVE_FIELD_NAMES
                    else redact(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [redact(item) for item in value]
        if isinstance(value, str):
            result = value
            for configured in configured_values:
                result = result.replace(configured, "[REDACTED]")
            return result
        return value

    redacted = redact(payload)
    if not isinstance(redacted, Mapping):
        raise FullTextError("PMC ID Converter response must be an object")
    return _payload_sha256(redacted)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _write_immutable(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        if path.read_bytes() != content:
            raise FullTextError(
                f"Existing immutable Artifact differs: {path.name}"
            )
        return
    _write_private(path, content)


def _write_private(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(path, content)


def _reject_configured_credentials(content: bytes) -> None:
    for variable in ("NCBI_EMAIL", "NCBI_API_KEY"):
        value = os.getenv(variable, "")
        if value and value.encode() in content:
            raise FullTextError(
                f"Full-text Artifact contains configured credential: {variable}"
            )
