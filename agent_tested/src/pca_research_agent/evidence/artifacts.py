"""Fail-closed persistence for evidence artifacts under a local run directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.citation_models import CitationVerificationManifest
from pca_research_agent.evidence.models import (
    EvidenceArtifactReference,
    EvidenceSearchManifest,
    QuestionBoundPubMedSearchRequest,
)
from pca_research_agent.evidence.provenance import (
    PUBMED_CITATION_CAPABILITY,
    PUBMED_SEARCH_CAPABILITY,
    EvidenceProvenanceError,
    pubmed_citation_execution_request,
    pubmed_search_execution_request,
    verify_evidence_execution_provenance,
)
from pca_research_agent.runtime.store_primitives import fsync_directory, write_private

TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
EVIDENCE_MANIFEST_ID_PATTERN = re.compile(r"^evidence_[0-9a-f]{16}$")
CITATION_VERIFICATION_ID_PATTERN = re.compile(r"^citation_[0-9a-f]{16}$")
SENSITIVE_FIELD_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "email",
        "ncbi_api_key",
        "ncbi_email",
        "secret",
        "token",
    }
)
RAW_ARTIFACT_NAMES = {
    "esearch": ("ncbi_esearch_response", "raw/ncbi_esearch.json"),
    "esummary": ("ncbi_esummary_response", "raw/ncbi_esummary.json"),
}


class EvidenceArtifactError(RuntimeError):
    """Raised when an evidence bundle cannot be persisted safely."""


class EvidenceArtifactIntegrityError(EvidenceArtifactError):
    """Raised when a persisted evidence bundle fails integrity verification."""


class EvidenceArtifactStore:
    """Persist raw responses and a manifest without exposing them to the host model."""

    def __init__(
        self,
        root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = root.expanduser().resolve()
        self._capability_registry = capability_registry

    @property
    def root(self) -> Path:
        return self._root

    @property
    def capability_registry(self) -> CapabilityRegistry:
        if self._capability_registry is None:
            self._capability_registry = CapabilityRegistry()
        return self._capability_registry

    def validate_task_id(self, task_id: str) -> None:
        if not TASK_ID_PATTERN.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
            raise EvidenceArtifactError(
                "task_id must be 1-80 characters using letters, numbers, '.', '_' or '-', "
                "must start with a letter or number, and must not contain '..'"
            )

    def load_evidence_manifest(
        self,
        *,
        task_id: str,
        manifest_id: str,
    ) -> EvidenceSearchManifest:
        self.validate_task_id(task_id)
        if not EVIDENCE_MANIFEST_ID_PATTERN.fullmatch(manifest_id):
            raise EvidenceArtifactError(
                "manifest_id must match evidence_<16 lowercase hexadecimal characters>"
            )
        relative_path = (
            Path(task_id) / "evidence" / manifest_id / "evidence_manifest.json"
        ).as_posix()
        payload = _load_json_object(self._resolve_relative(relative_path))
        try:
            manifest = EvidenceSearchManifest.from_dict(payload)
        except ValueError as error:
            raise EvidenceArtifactIntegrityError(
                "Persisted EvidenceSearchManifest is invalid"
            ) from error
        if manifest.task_id != task_id or manifest.manifest_id != manifest_id:
            raise EvidenceArtifactIntegrityError(
                "Persisted EvidenceSearchManifest identity does not match requested bundle"
            )
        self.verify(manifest)
        return manifest

    def load_citation_manifest(
        self,
        *,
        task_id: str,
        evidence_manifest_id: str,
        verification_id: str,
    ) -> CitationVerificationManifest:
        self.validate_task_id(task_id)
        if not EVIDENCE_MANIFEST_ID_PATTERN.fullmatch(evidence_manifest_id):
            raise EvidenceArtifactError(
                "evidence_manifest_id must match evidence_<16 lowercase hexadecimal characters>"
            )
        if not CITATION_VERIFICATION_ID_PATTERN.fullmatch(verification_id):
            raise EvidenceArtifactError(
                "verification_id must match citation_<16 lowercase hexadecimal characters>"
            )
        relative_path = (
            Path(task_id)
            / "evidence"
            / evidence_manifest_id
            / "citation_verification"
            / verification_id
            / "citation_verification_manifest.json"
        ).as_posix()
        payload = _load_json_object(self._resolve_relative(relative_path))
        try:
            manifest = CitationVerificationManifest.from_dict(payload)
        except ValueError as error:
            raise EvidenceArtifactIntegrityError(
                "Persisted CitationVerificationManifest is invalid"
            ) from error
        if (
            manifest.task_id != task_id
            or manifest.evidence_manifest_id != evidence_manifest_id
            or manifest.verification_id != verification_id
        ):
            raise EvidenceArtifactIntegrityError(
                "Persisted CitationVerificationManifest identity does not match requested bundle"
            )
        self.verify_citation(manifest)
        return manifest

    def read_verified_artifact(self, reference: EvidenceArtifactReference) -> bytes:
        """Read one Artifact only after its size and SHA-256 have been checked."""

        self._verify_reference(reference)
        return self._resolve_relative(reference.relative_path).read_bytes()

    def evidence_manifest_reference(
        self,
        manifest: EvidenceSearchManifest,
    ) -> EvidenceArtifactReference:
        """Return the verified immutable manifest Artifact reference."""

        self.verify(manifest)
        return self._evidence_manifest_reference_from_verified(manifest)

    def citation_manifest_reference(
        self,
        manifest: CitationVerificationManifest,
    ) -> EvidenceArtifactReference:
        """Return the verified immutable Citation manifest Artifact reference."""

        self.verify_citation(manifest)
        if manifest.artifact_index_relative_path is None:
            raise EvidenceArtifactIntegrityError(
                "Citation manifest does not reference an Artifact index"
            )
        index = _load_json_object(self._resolve_relative(manifest.artifact_index_relative_path))
        entries = [
            item
            for item in index.get("files", ())
            if isinstance(item, dict)
            and item.get("artifact_type") == "citation_verification_manifest"
        ]
        if len(entries) != 1:
            raise EvidenceArtifactIntegrityError(
                "Artifact index must contain one citation_verification_manifest"
            )
        reference = _reference_from_dict(entries[0])
        self._verify_reference(reference)
        return reference

    def _evidence_manifest_reference_from_verified(
        self,
        manifest: EvidenceSearchManifest,
    ) -> EvidenceArtifactReference:
        if manifest.artifact_index_relative_path is None:
            raise EvidenceArtifactIntegrityError(
                "Evidence manifest does not reference an Artifact index"
            )
        index = _load_json_object(self._resolve_relative(manifest.artifact_index_relative_path))
        entries = [
            item
            for item in index.get("files", ())
            if isinstance(item, dict) and item.get("artifact_type") == "evidence_search_manifest"
        ]
        if len(entries) != 1:
            raise EvidenceArtifactIntegrityError(
                "Artifact index must contain one evidence_search_manifest"
            )
        reference = _reference_from_dict(entries[0])
        self._verify_reference(reference)
        return reference

    def persist_pubmed_execution(
        self,
        *,
        task_id: str,
        manifest: EvidenceSearchManifest,
        raw_payloads: tuple[tuple[str, Mapping[str, Any]], ...],
        forbidden_values: tuple[str, ...] = (),
    ) -> EvidenceSearchManifest:
        self.validate_task_id(task_id)
        if not raw_payloads:
            raise EvidenceArtifactError("At least one raw response is required")
        labels = tuple(label for label, _ in raw_payloads)
        if labels not in {("esearch",), ("esearch", "esummary")}:
            raise EvidenceArtifactError(
                "PubMed raw payloads must contain ESearch and optional ESummary in order"
            )

        raw_files: list[tuple[EvidenceArtifactReference, bytes]] = []
        for label, payload in raw_payloads:
            _reject_sensitive_fields(payload)
            content = _canonical_json_bytes(payload)
            _reject_forbidden_values(content, forbidden_values)
            artifact_type, filename = RAW_ARTIFACT_NAMES[label]
            relative_path = (
                Path(task_id) / "evidence" / manifest.manifest_id / filename
            ).as_posix()
            raw_files.append(
                (
                    EvidenceArtifactReference(
                        artifact_type=artifact_type,
                        relative_path=relative_path,
                        sha256=_sha256(content),
                        byte_size=len(content),
                        media_type="application/json",
                    ),
                    content,
                )
            )

        computed_hashes = tuple(reference.sha256 for reference, _ in raw_files)
        if computed_hashes != manifest.raw_response_sha256:
            raise EvidenceArtifactIntegrityError(
                "Raw response hashes do not match the in-memory EvidenceSearchManifest"
            )

        bundle_relative = Path(task_id) / "evidence" / manifest.manifest_id
        index_relative = (bundle_relative / "artifact_index.json").as_posix()
        persisted_manifest = replace(
            manifest,
            task_id=task_id,
            artifact_index_relative_path=index_relative,
            raw_response_artifacts=tuple(reference for reference, _ in raw_files),
        )
        manifest_content = _canonical_json_bytes(persisted_manifest.to_dict())
        _reject_forbidden_values(manifest_content, forbidden_values)
        manifest_reference = EvidenceArtifactReference(
            artifact_type="evidence_search_manifest",
            relative_path=(bundle_relative / "evidence_manifest.json").as_posix(),
            sha256=_sha256(manifest_content),
            byte_size=len(manifest_content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{manifest.manifest_id}",
            "task_id": task_id,
            "manifest_id": manifest.manifest_id,
            "created_at_utc": manifest.retrieved_at_utc,
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": [
                *(_reference_to_dict(reference) for reference, _ in raw_files),
                _reference_to_dict(manifest_reference),
            ],
        }
        index_content = _canonical_json_bytes(index)
        _reject_forbidden_values(index_content, forbidden_values)

        target = self._resolve_relative(bundle_relative.as_posix())
        if target.exists():
            if manifest.schema_version == "3.0.0":
                existing = self.load_evidence_manifest(
                    task_id=task_id,
                    manifest_id=manifest.manifest_id,
                )
                if existing == persisted_manifest:
                    return existing
                raise EvidenceArtifactIntegrityError(
                    "Coordinator-bound Evidence target contains different bytes"
                )
            raise EvidenceArtifactError(f"Artifact bundle already exists: {bundle_relative}")
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{manifest.manifest_id}.",
                dir=target.parent,
            )
        )
        os.chmod(staging, 0o700)
        try:
            for reference, content in raw_files:
                relative_within_bundle = Path(reference.relative_path).relative_to(bundle_relative)
                _write_private_file(staging / relative_within_bundle, content)
            _write_private_file(staging / "evidence_manifest.json", manifest_content)
            _write_private_file(staging / "artifact_index.json", index_content)
            os.replace(staging, target)
            if manifest.schema_version == "3.0.0":
                fsync_directory(target.parent)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise

        try:
            self.verify(persisted_manifest)
        except Exception:
            if target.exists() and manifest.schema_version != "3.0.0":
                shutil.rmtree(target)
            raise
        return persisted_manifest

    def persist_citation_verification(
        self,
        *,
        evidence_manifest: EvidenceSearchManifest,
        verification_manifest: CitationVerificationManifest,
        raw_xml: bytes,
        forbidden_values: tuple[str, ...] = (),
    ) -> CitationVerificationManifest:
        self.verify(evidence_manifest)
        if evidence_manifest.task_id is None:
            raise EvidenceArtifactIntegrityError("Evidence manifest does not have a task_id")
        if verification_manifest.task_id != evidence_manifest.task_id:
            raise EvidenceArtifactIntegrityError(
                "Citation verification task_id differs from evidence manifest"
            )
        if verification_manifest.evidence_manifest_id != evidence_manifest.manifest_id:
            raise EvidenceArtifactIntegrityError(
                "Citation verification references the wrong evidence manifest"
            )
        if hashlib.sha256(raw_xml).hexdigest() != verification_manifest.source_response_sha256:
            raise EvidenceArtifactIntegrityError(
                "EFetch XML hash differs from CitationVerificationManifest"
            )
        _reject_sensitive_xml_fields(raw_xml)
        _reject_forbidden_values(raw_xml, forbidden_values)

        bundle_relative = (
            Path(evidence_manifest.task_id)
            / "evidence"
            / evidence_manifest.manifest_id
            / "citation_verification"
            / verification_manifest.verification_id
        )
        source_reference = EvidenceArtifactReference(
            artifact_type="ncbi_efetch_response",
            relative_path=(bundle_relative / "raw" / "ncbi_efetch.xml").as_posix(),
            sha256=hashlib.sha256(raw_xml).hexdigest(),
            byte_size=len(raw_xml),
            media_type="application/xml",
        )
        index_relative = (bundle_relative / "artifact_index.json").as_posix()
        persisted_manifest = replace(
            verification_manifest,
            source_artifact=source_reference,
            artifact_index_relative_path=index_relative,
        )
        manifest_content = _canonical_json_bytes(persisted_manifest.to_dict())
        _reject_forbidden_values(manifest_content, forbidden_values)
        manifest_reference = EvidenceArtifactReference(
            artifact_type="citation_verification_manifest",
            relative_path=(bundle_relative / "citation_verification_manifest.json").as_posix(),
            sha256=_sha256(manifest_content),
            byte_size=len(manifest_content),
            media_type="application/json",
        )
        index = {
            "schema_version": "1.0.0",
            "artifact_index_id": f"index_{verification_manifest.verification_id}",
            "task_id": evidence_manifest.task_id,
            "manifest_id": verification_manifest.verification_id,
            "created_at_utc": verification_manifest.verified_at_utc,
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
            },
            "files": [
                _reference_to_dict(source_reference),
                _reference_to_dict(manifest_reference),
            ],
        }
        index_content = _canonical_json_bytes(index)
        _reject_forbidden_values(index_content, forbidden_values)

        target = self._resolve_relative(bundle_relative.as_posix())
        if target.exists():
            if verification_manifest.schema_version in {"3.0.0", "4.0.0"}:
                existing = self.load_citation_manifest(
                    task_id=evidence_manifest.task_id,
                    evidence_manifest_id=evidence_manifest.manifest_id,
                    verification_id=verification_manifest.verification_id,
                )
                if existing == persisted_manifest:
                    return existing
                raise EvidenceArtifactIntegrityError(
                    "Coordinator-bound Citation target contains different bytes"
                )
            raise EvidenceArtifactError(f"Artifact bundle already exists: {bundle_relative}")
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{verification_manifest.verification_id}.",
                dir=target.parent,
            )
        )
        os.chmod(staging, 0o700)
        try:
            _write_private_file(
                staging / "raw" / "ncbi_efetch.xml",
                raw_xml,
            )
            _write_private_file(
                staging / "citation_verification_manifest.json",
                manifest_content,
            )
            _write_private_file(
                staging / "artifact_index.json",
                index_content,
            )
            os.replace(staging, target)
            if verification_manifest.schema_version in {"3.0.0", "4.0.0"}:
                fsync_directory(target.parent)
        except Exception:
            if staging.exists():
                shutil.rmtree(staging)
            raise

        try:
            self.verify_citation(persisted_manifest)
        except Exception:
            if target.exists() and verification_manifest.schema_version not in {
                "3.0.0",
                "4.0.0",
            }:
                shutil.rmtree(target)
            raise
        return persisted_manifest

    def verify(self, manifest: EvidenceSearchManifest) -> tuple[str, ...]:
        if manifest.task_id is None or manifest.artifact_index_relative_path is None:
            raise EvidenceArtifactIntegrityError("Manifest does not reference an Artifact bundle")
        self.validate_task_id(manifest.task_id)
        expected_bundle = Path(manifest.task_id) / "evidence" / manifest.manifest_id
        expected_index = (expected_bundle / "artifact_index.json").as_posix()
        if manifest.artifact_index_relative_path != expected_index:
            raise EvidenceArtifactIntegrityError(
                "Artifact index path does not match task_id and manifest_id"
            )
        if tuple(reference.sha256 for reference in manifest.raw_response_artifacts) != tuple(
            manifest.raw_response_sha256
        ):
            raise EvidenceArtifactIntegrityError(
                "Artifact references do not match raw_response_sha256"
            )
        checks: list[str] = []
        for reference in manifest.raw_response_artifacts:
            try:
                Path(reference.relative_path).relative_to(expected_bundle)
            except ValueError as error:
                raise EvidenceArtifactIntegrityError(
                    "Raw Artifact reference is outside the manifest bundle"
                ) from error
            self._verify_reference(reference)
        checks.append("RAW_RESPONSE_FILES_MATCH_MANIFEST")

        index_path = self._resolve_relative(manifest.artifact_index_relative_path)
        index = _load_json_object(index_path)
        if index.get("task_id") != manifest.task_id:
            raise EvidenceArtifactIntegrityError("Artifact index task_id does not match manifest")
        if index.get("manifest_id") != manifest.manifest_id:
            raise EvidenceArtifactIntegrityError("Artifact index manifest_id does not match")
        credential_scan = index.get("credential_scan")
        if not isinstance(credential_scan, dict) or credential_scan.get("status") != "PASS":
            raise EvidenceArtifactIntegrityError("Artifact index credential scan did not pass")
        checks.append("ARTIFACT_INDEX_MATCHES_MANIFEST")

        files = index.get("files")
        if not isinstance(files, list):
            raise EvidenceArtifactIntegrityError("Artifact index files must be a list")
        raw_entries = [
            item
            for item in files
            if isinstance(item, dict) and item.get("artifact_type") != "evidence_search_manifest"
        ]
        expected_raw_entries = [
            _reference_to_dict(reference) for reference in manifest.raw_response_artifacts
        ]
        if raw_entries != expected_raw_entries:
            raise EvidenceArtifactIntegrityError(
                "Artifact index raw files differ from the returned manifest"
            )
        manifest_entries = [
            item
            for item in files
            if isinstance(item, dict) and item.get("artifact_type") == "evidence_search_manifest"
        ]
        if len(manifest_entries) != 1:
            raise EvidenceArtifactIntegrityError(
                "Artifact index must contain one evidence_search_manifest"
            )
        manifest_reference = _reference_from_dict(manifest_entries[0])
        self._verify_reference(manifest_reference)
        persisted_manifest = self._resolve_relative(manifest_reference.relative_path).read_bytes()
        if persisted_manifest != _canonical_json_bytes(manifest.to_dict()):
            raise EvidenceArtifactIntegrityError(
                "Persisted EvidenceSearchManifest differs from the returned manifest"
            )
        checks.append("PERSISTED_MANIFEST_MATCHES_RETURN_VALUE")
        if manifest.schema_version in {"2.0.0", "3.0.0", "4.0.0"}:
            checks.extend(self._verify_search_provenance(manifest))
            checks.append("EVIDENCE_EXECUTION_PROVENANCE_VERIFIED")
        return tuple(checks)

    def verify_citation(
        self,
        manifest: CitationVerificationManifest,
    ) -> tuple[str, ...]:
        if manifest.source_artifact is None or manifest.artifact_index_relative_path is None:
            raise EvidenceArtifactIntegrityError(
                "Citation manifest does not reference an Artifact bundle"
            )
        self.validate_task_id(manifest.task_id)
        expected_bundle = (
            Path(manifest.task_id)
            / "evidence"
            / manifest.evidence_manifest_id
            / "citation_verification"
            / manifest.verification_id
        )
        expected_index = (expected_bundle / "artifact_index.json").as_posix()
        if manifest.artifact_index_relative_path != expected_index:
            raise EvidenceArtifactIntegrityError(
                "Citation Artifact index path does not match manifest identity"
            )
        try:
            Path(manifest.source_artifact.relative_path).relative_to(expected_bundle)
        except ValueError as error:
            raise EvidenceArtifactIntegrityError(
                "Citation source Artifact is outside its bundle"
            ) from error
        if manifest.source_artifact.sha256 != manifest.source_response_sha256:
            raise EvidenceArtifactIntegrityError(
                "Citation source Artifact hash differs from manifest"
            )
        self._verify_reference(manifest.source_artifact)
        checks = ["CITATION_SOURCE_FILE_MATCHES_MANIFEST"]

        index = _load_json_object(self._resolve_relative(manifest.artifact_index_relative_path))
        if index.get("task_id") != manifest.task_id:
            raise EvidenceArtifactIntegrityError("Citation Artifact index task_id does not match")
        if index.get("manifest_id") != manifest.verification_id:
            raise EvidenceArtifactIntegrityError(
                "Citation Artifact index verification_id does not match"
            )
        credential_scan = index.get("credential_scan")
        if not isinstance(credential_scan, dict) or credential_scan.get("status") != "PASS":
            raise EvidenceArtifactIntegrityError("Citation Artifact credential scan did not pass")
        files = index.get("files")
        if not isinstance(files, list):
            raise EvidenceArtifactIntegrityError("Citation Artifact index files must be a list")
        source_entries = [
            item
            for item in files
            if isinstance(item, dict) and item.get("artifact_type") == "ncbi_efetch_response"
        ]
        if source_entries != [_reference_to_dict(manifest.source_artifact)]:
            raise EvidenceArtifactIntegrityError(
                "Citation Artifact index source differs from manifest"
            )
        manifest_entries = [
            item
            for item in files
            if isinstance(item, dict)
            and item.get("artifact_type") == "citation_verification_manifest"
        ]
        if len(manifest_entries) != 1:
            raise EvidenceArtifactIntegrityError(
                "Citation Artifact index must contain one verification manifest"
            )
        manifest_reference = _reference_from_dict(manifest_entries[0])
        self._verify_reference(manifest_reference)
        persisted = self._resolve_relative(manifest_reference.relative_path).read_bytes()
        if persisted != _canonical_json_bytes(manifest.to_dict()):
            raise EvidenceArtifactIntegrityError(
                "Persisted CitationVerificationManifest differs from returned manifest"
            )
        checks.extend(
            [
                "CITATION_ARTIFACT_INDEX_MATCHES_MANIFEST",
                "PERSISTED_CITATION_MANIFEST_MATCHES_RETURN_VALUE",
            ]
        )
        if manifest.schema_version in {"2.0.0", "3.0.0", "4.0.0"}:
            checks.extend(self._verify_citation_provenance(manifest))
            checks.append("CITATION_EXECUTION_PROVENANCE_VERIFIED")
        return tuple(checks)

    def _verify_search_provenance(self, manifest: EvidenceSearchManifest) -> tuple[str, ...]:
        provenance = manifest.execution_provenance
        if provenance is None or manifest.task_id is None:
            raise EvidenceArtifactIntegrityError(
                "EvidenceSearchManifest v2 lacks execution provenance"
            )
        request = QuestionBoundPubMedSearchRequest(
            query=manifest.query,
            source_decomposition_bundle_id=(provenance.source_decomposition_bundle_id),
            research_question_graph_id=provenance.research_question_graph_id,
            research_question_node_id=provenance.research_question_node_id,
            retmax=manifest.requested_retmax,
            sort=manifest.sort,
        )
        try:
            return verify_evidence_execution_provenance(
                provenance,
                runs_root=self._root,
                task_id=manifest.task_id,
                capability_id=PUBMED_SEARCH_CAPABILITY[0],
                capability_version=PUBMED_SEARCH_CAPABILITY[1],
                execution_request=pubmed_search_execution_request(
                    task_id=manifest.task_id,
                    request=request,
                ),
                upstream_manifest_artifact=None,
            )
        except (EvidenceProvenanceError, ValueError) as error:
            raise EvidenceArtifactIntegrityError(
                "EvidenceSearchManifest execution provenance failed verification"
            ) from error

    def _verify_citation_provenance(
        self,
        manifest: CitationVerificationManifest,
    ) -> tuple[str, ...]:
        provenance = manifest.execution_provenance
        if provenance is None:
            raise EvidenceArtifactIntegrityError(
                "CitationVerificationManifest v2 lacks execution provenance"
            )
        evidence = self.load_evidence_manifest(
            task_id=manifest.task_id,
            manifest_id=manifest.evidence_manifest_id,
        )
        evidence_provenance = evidence.execution_provenance
        expected_evidence_version = (
            "3.0.0" if manifest.schema_version in {"3.0.0", "4.0.0"} else "2.0.0"
        )
        if evidence.schema_version != expected_evidence_version or evidence_provenance is None:
            raise EvidenceArtifactIntegrityError(
                "Citation provenance requires a question-bound EvidenceSearchManifest"
            )
        source_fields = (
            "source_decomposition_bundle_id",
            "source_decomposition_bundle_artifact",
            "research_question_graph_id",
            "research_question_graph_artifact",
            "research_question_node_id",
            "research_question_node_sha256",
            "scientific_review_id",
            "scientific_review_artifact",
        )
        if manifest.schema_version in {"3.0.0", "4.0.0"}:
            source_fields += (
                "control_session_id",
                "source_control_action_intent_event_id",
                "source_control_action_key_sha256",
                "evidence_entry_bundle_id",
                "evidence_network_decision_id",
                "evidence_execution_release_sha256",
                "evidence_network_attempt_id",
                "attempt_context_artifact",
            )
        if any(
            getattr(provenance, field) != getattr(evidence_provenance, field)
            for field in source_fields
        ):
            raise EvidenceArtifactIntegrityError(
                "Citation provenance question source differs from Evidence search"
            )
        upstream_reference = self._evidence_manifest_reference_from_verified(evidence)
        try:
            return verify_evidence_execution_provenance(
                provenance,
                runs_root=self._root,
                task_id=manifest.task_id,
                capability_id=PUBMED_CITATION_CAPABILITY[0],
                capability_version=PUBMED_CITATION_CAPABILITY[1],
                execution_request=pubmed_citation_execution_request(
                    task_id=manifest.task_id,
                    evidence_manifest_id=manifest.evidence_manifest_id,
                    pmids=tuple(record.pmid for record in manifest.records),
                ),
                upstream_manifest_artifact=upstream_reference,
            )
        except EvidenceProvenanceError as error:
            raise EvidenceArtifactIntegrityError(
                "CitationVerificationManifest execution provenance failed verification"
            ) from error

    def _verify_reference(self, reference: EvidenceArtifactReference) -> None:
        path = self._resolve_relative(reference.relative_path)
        if not path.is_file():
            raise EvidenceArtifactIntegrityError(
                f"Artifact file does not exist: {reference.relative_path}"
            )
        content = path.read_bytes()
        if len(content) != reference.byte_size:
            raise EvidenceArtifactIntegrityError(
                f"Artifact byte size mismatch: {reference.relative_path}"
            )
        if _sha256(content) != reference.sha256:
            raise EvidenceArtifactIntegrityError(
                f"Artifact SHA-256 mismatch: {reference.relative_path}"
            )

    def _resolve_relative(self, relative_path: str) -> Path:
        path = Path(relative_path)
        if path.is_absolute():
            raise EvidenceArtifactIntegrityError("Artifact paths must be relative")
        resolved = (self._root / path).resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceArtifactIntegrityError("Artifact path escapes the configured root")
        return resolved


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _reject_sensitive_fields(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = str(key).strip().casefold().replace("-", "_")
            if normalized in SENSITIVE_FIELD_NAMES:
                raise EvidenceArtifactError(
                    f"Raw response contains a forbidden credential field at {path}.{key}"
                )
            _reject_sensitive_fields(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_sensitive_fields(item, f"{path}[{index}]")


def _reject_forbidden_values(content: bytes, forbidden_values: tuple[str, ...]) -> None:
    for value in forbidden_values:
        if value and value.encode("utf-8") in content:
            raise EvidenceArtifactError(
                "Artifact content contains a configured credential value and was not written"
            )


def _reject_sensitive_xml_fields(content: bytes) -> None:
    try:
        root = ET.fromstring(content)
    except ET.ParseError as error:
        raise EvidenceArtifactError("Citation source XML is invalid") from error
    for element in root.iter():
        tag = str(element.tag).rsplit("}", 1)[-1]
        normalized_tag = tag.strip().casefold().replace("-", "_")
        if normalized_tag in SENSITIVE_FIELD_NAMES:
            raise EvidenceArtifactError(
                "Citation source XML contains a forbidden credential element"
            )
        for attribute in element.attrib:
            normalized_attribute = str(attribute).strip().casefold().replace("-", "_")
            if normalized_attribute in SENSITIVE_FIELD_NAMES:
                raise EvidenceArtifactError(
                    "Citation source XML contains a forbidden credential attribute"
                )


def _write_private_file(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    write_private(path, content)


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise EvidenceArtifactIntegrityError(f"Invalid JSON artifact: {path}") from error
    if not isinstance(value, dict):
        raise EvidenceArtifactIntegrityError(f"JSON artifact must be an object: {path}")
    return value


def _reference_from_dict(value: dict[str, Any]) -> EvidenceArtifactReference:
    try:
        return EvidenceArtifactReference(
            artifact_type=str(value["artifact_type"]),
            relative_path=str(value["relative_path"]),
            sha256=str(value["sha256"]),
            byte_size=int(value["byte_size"]),
            media_type=str(value["media_type"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidenceArtifactIntegrityError("Invalid Artifact reference") from error


def _reference_to_dict(reference: EvidenceArtifactReference) -> dict[str, Any]:
    return {
        "artifact_type": reference.artifact_type,
        "relative_path": reference.relative_path,
        "sha256": reference.sha256,
        "byte_size": reference.byte_size,
        "media_type": reference.media_type,
    }
