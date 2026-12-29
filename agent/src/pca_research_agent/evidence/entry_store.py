"""Immutable Store for reviewed prospective Evidence-entry bundles."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.evidence.entry import (
    EvidenceEntryCandidate,
    EvidenceEntryCandidateError,
    EvidenceEntryReviewError,
    EvidenceEntryReviewStatus,
    EvidenceEntryScientificReview,
    evidence_entry_candidate_from_dict,
    evidence_entry_scientific_review_from_dict,
    validate_evidence_entry_candidate_identity,
    validate_evidence_entry_scientific_review_identity,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import (
    FileLock,
    artifact_reference,
    canonical_json_bytes,
    ensure_private_directory_chain,
    fsync_directory,
    reject_sensitive_json_fields,
    write_private,
)
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_BUNDLE_ID_PATTERN = re.compile(r"^evidence_entry_[0-9a-f]{16}$")
_FILES = {
    "candidate": "evidence_entry_candidate.json",
    "review": "evidence_entry_scientific_review.json",
    "source_binding": "host_model_action_source_binding.json",
    "manifest": "evidence_entry_bundle_manifest.json",
    "index": "artifact_index.json",
}


class EvidenceEntryBundleStoreError(RuntimeError):
    """Raised when an Evidence-entry bundle cannot be trusted."""


@dataclass(frozen=True, slots=True)
class EvidenceEntryBundle:
    task_id: str
    evidence_entry_bundle_id: str
    candidate: EvidenceEntryCandidate
    scientific_review: EvidenceEntryScientificReview
    host_model_action_source_binding: dict[str, Any]
    manifest: dict[str, Any]
    artifact_index: dict[str, Any]
    manifest_artifact: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


class EvidenceEntryBundleStore:
    """Persist approved Evidence-entry proposals without executing them."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"

    def persist(
        self,
        *,
        task_id: str,
        candidate: EvidenceEntryCandidate,
        scientific_review: EvidenceEntryScientificReview,
    ) -> EvidenceEntryBundle:
        _validate_task_id(task_id)
        self._validate_typed_inputs(task_id, candidate, scientific_review)
        candidate_content = _canonical(candidate.to_dict())
        review_content = _canonical(scientific_review.to_dict())
        source_binding = dict(candidate.host_model_action_source_binding)
        source_content = _canonical(source_binding)
        source_files = {
            "candidate": candidate_content,
            "review": review_content,
            "source_binding": source_content,
        }
        for content in source_files.values():
            _reject_credentials(content)
        bundle_id = _bundle_id(task_id, source_files)
        collection = self._collection(task_id)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceEntryBundleStoreError,
            invalid_directory_message="Evidence-entry Store directory is unsafe",
            create=True,
        )
        lock_path = collection / ".evidence_entry.lock"
        with FileLock(
            lock_path,
            error_type=EvidenceEntryBundleStoreError,
            invalid_lock_message="Evidence-entry Store lock is unsafe",
        ):
            target = collection / bundle_id
            if target.exists():
                bundle = self._load_unlocked(task_id=task_id, bundle_id=bundle_id)
                if (
                    bundle.candidate != candidate
                    or bundle.scientific_review != scientific_review
                    or bundle.host_model_action_source_binding != source_binding
                ):
                    raise EvidenceEntryBundleStoreError(
                        "Evidence-entry bundle ID collided with different content"
                    )
                return bundle
            manifest, index, manifest_content, index_content = self._build_metadata(
                task_id=task_id,
                bundle_id=bundle_id,
                candidate=candidate,
                review=scientific_review,
                source_files=source_files,
            )
            _validate_schema(
                _json_object(candidate_content),
                self._schema_root / "evidence_entry_candidate.schema.json",
            )
            _validate_schema(
                _json_object(review_content),
                self._schema_root / "evidence_entry_scientific_review.schema.json",
            )
            _validate_schema(
                manifest,
                self._schema_root / "evidence_entry_bundle_manifest.schema.json",
            )
            _validate_schema(
                index,
                self._schema_root / "evidence_entry_artifact_index.schema.json",
            )
            pending = Path(tempfile.mkdtemp(prefix=".pending-evidence-entry-", dir=collection))
            pending.chmod(0o700)
            try:
                for key, content in source_files.items():
                    write_private(pending / _FILES[key], content)
                write_private(pending / _FILES["manifest"], manifest_content)
                write_private(pending / _FILES["index"], index_content)
                fsync_directory(pending)
                os.rename(pending, target)
                fsync_directory(collection)
            except BaseException:
                if pending.exists():
                    shutil.rmtree(pending)
                raise
            return self._load_unlocked(task_id=task_id, bundle_id=bundle_id)

    def load(
        self,
        *,
        task_id: str,
        evidence_entry_bundle_id: str,
    ) -> EvidenceEntryBundle:
        _validate_task_id(task_id)
        _validate_bundle_id(evidence_entry_bundle_id)
        collection = self._collection(task_id)
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=EvidenceEntryBundleStoreError,
            invalid_directory_message="Evidence-entry Store directory is unsafe",
            create=False,
        )
        with FileLock(
            collection / ".evidence_entry.lock",
            error_type=EvidenceEntryBundleStoreError,
            invalid_lock_message="Evidence-entry Store lock is unsafe",
            create=False,
            shared=True,
        ):
            return self._load_unlocked(
                task_id=task_id,
                bundle_id=evidence_entry_bundle_id,
            )

    def _load_unlocked(self, *, task_id: str, bundle_id: str) -> EvidenceEntryBundle:
        _validate_bundle_id(bundle_id)
        bundle_path = self._collection(task_id) / bundle_id
        ensure_private_directory_chain(
            self._root,
            bundle_path,
            error_type=EvidenceEntryBundleStoreError,
            invalid_directory_message="Evidence-entry bundle directory is unsafe",
            create=False,
        )
        observed_names = {path.name for path in bundle_path.iterdir()}
        if observed_names != set(_FILES.values()):
            raise EvidenceEntryBundleStoreError("Evidence-entry bundle file set changed")
        payloads = {
            key: _read_canonical_json(bundle_path / filename) for key, filename in _FILES.items()
        }
        candidate_payload = payloads["candidate"]
        review_payload = payloads["review"]
        manifest = payloads["manifest"]
        index = payloads["index"]
        _validate_schema(
            candidate_payload,
            self._schema_root / "evidence_entry_candidate.schema.json",
        )
        _validate_schema(
            review_payload,
            self._schema_root / "evidence_entry_scientific_review.schema.json",
        )
        _validate_schema(
            manifest,
            self._schema_root / "evidence_entry_bundle_manifest.schema.json",
        )
        _validate_schema(
            index,
            self._schema_root / "evidence_entry_artifact_index.schema.json",
        )
        try:
            candidate = evidence_entry_candidate_from_dict(candidate_payload)
            review = evidence_entry_scientific_review_from_dict(
                review_payload,
                candidate=candidate,
            )
        except (EvidenceEntryCandidateError, EvidenceEntryReviewError) as error:
            raise EvidenceEntryBundleStoreError(
                "Persisted Evidence-entry candidate or review is invalid"
            ) from error
        self._validate_typed_inputs(task_id, candidate, review)
        source_files = {
            "candidate": _canonical(candidate_payload),
            "review": _canonical(review_payload),
            "source_binding": _canonical(payloads["source_binding"]),
        }
        if bundle_id != _bundle_id(task_id, source_files):
            raise EvidenceEntryBundleStoreError("Evidence-entry bundle identity drifted")
        expected_manifest, expected_index, manifest_content, index_content = self._build_metadata(
            task_id=task_id,
            bundle_id=bundle_id,
            candidate=candidate,
            review=review,
            source_files=source_files,
        )
        if manifest != expected_manifest or index != expected_index:
            raise EvidenceEntryBundleStoreError("Evidence-entry metadata drifted")
        if payloads["source_binding"] != candidate.host_model_action_source_binding:
            raise EvidenceEntryBundleStoreError("Evidence-entry Host source binding drifted")
        manifest_artifact = artifact_reference(
            artifact_type="evidence_entry_bundle_manifest",
            relative_path=(
                Path(task_id) / "evidence_entries" / bundle_id / _FILES["manifest"]
            ).as_posix(),
            content=manifest_content,
        )
        index_artifact = artifact_reference(
            artifact_type="evidence_entry_artifact_index",
            relative_path=(
                Path(task_id) / "evidence_entries" / bundle_id / _FILES["index"]
            ).as_posix(),
            content=index_content,
        )
        return EvidenceEntryBundle(
            task_id=task_id,
            evidence_entry_bundle_id=bundle_id,
            candidate=candidate,
            scientific_review=review,
            host_model_action_source_binding=dict(payloads["source_binding"]),
            manifest=manifest,
            artifact_index=index,
            manifest_artifact=manifest_artifact,
            artifact_index_artifact=index_artifact,
        )

    def _build_metadata(
        self,
        *,
        task_id: str,
        bundle_id: str,
        candidate: EvidenceEntryCandidate,
        review: EvidenceEntryScientificReview,
        source_files: dict[str, bytes],
    ) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes]:
        base = Path(task_id) / "evidence_entries" / bundle_id
        references = {
            "candidate": artifact_reference(
                artifact_type="evidence_entry_candidate",
                relative_path=(base / _FILES["candidate"]).as_posix(),
                content=source_files["candidate"],
            ),
            "review": artifact_reference(
                artifact_type="evidence_entry_scientific_review",
                relative_path=(base / _FILES["review"]).as_posix(),
                content=source_files["review"],
            ),
            "source_binding": artifact_reference(
                artifact_type="host_model_action_source_binding",
                relative_path=(base / _FILES["source_binding"]).as_posix(),
                content=source_files["source_binding"],
            ),
        }
        manifest = {
            "schema_version": "0.1.0",
            "evidence_entry_bundle_id": bundle_id,
            "task_id": task_id,
            "candidate_id": candidate.candidate_id,
            "candidate_sha256": candidate.candidate_sha256,
            "scientific_review_id": review.review_id,
            "scientific_review_sha256": review.review_sha256,
            "source_decomposition_bundle_id": (candidate.source_decomposition_bundle_id),
            "source_decomposition_bundle_artifact": (
                candidate.source_decomposition_bundle_artifact
            ),
            "status": "APPROVED_FOR_RESEARCHER_DECISION",
            "network_execution_authorized": False,
            "full_scope_claim": False,
            "candidate_artifact": references["candidate"],
            "scientific_review_artifact": references["review"],
            "host_model_action_source_binding_artifact": references["source_binding"],
        }
        manifest_content = _canonical(manifest)
        _reject_credentials(manifest_content)
        manifest_reference = artifact_reference(
            artifact_type="evidence_entry_bundle_manifest",
            relative_path=(base / _FILES["manifest"]).as_posix(),
            content=manifest_content,
        )
        files = [
            references["candidate"],
            references["review"],
            references["source_binding"],
            manifest_reference,
        ]
        index_identity = {
            "task_id": task_id,
            "evidence_entry_bundle_id": bundle_id,
            "files": files,
        }
        index = {
            "schema_version": "0.1.0",
            "artifact_index_id": (
                "evidence_entry_index_"
                f"{hashlib.sha256(_canonical(index_identity)).hexdigest()[:16]}"
            ),
            "task_id": task_id,
            "evidence_entry_bundle_id": bundle_id,
            "terminal_status": "RESEARCHER_DECISION_REQUIRED",
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": [
                    "api_key",
                    "apikey",
                    "authorization",
                    "email",
                    "ncbi_api_key",
                    "ncbi_email",
                    "secret",
                    "token",
                ],
            },
            "files": files,
        }
        index_content = _canonical(index)
        _reject_credentials(index_content)
        return manifest, index, manifest_content, index_content

    @staticmethod
    def _validate_typed_inputs(
        task_id: str,
        candidate: EvidenceEntryCandidate,
        review: EvidenceEntryScientificReview,
    ) -> None:
        try:
            validate_evidence_entry_candidate_identity(candidate)
            validate_evidence_entry_scientific_review_identity(
                review,
                candidate=candidate,
            )
        except (EvidenceEntryCandidateError, EvidenceEntryReviewError) as error:
            raise EvidenceEntryBundleStoreError(
                "Evidence-entry candidate or review failed identity validation"
            ) from error
        if candidate.task_id != task_id:
            raise EvidenceEntryBundleStoreError("Evidence-entry candidate belongs to another task")
        if (
            review.status is not EvidenceEntryReviewStatus.APPROVED
            or not review.can_enter_researcher_decision
        ):
            raise EvidenceEntryBundleStoreError(
                "Only approved Evidence-entry reviews may be bundled"
            )

    def _collection(self, task_id: str) -> Path:
        return self._root / task_id / "evidence_entries"


def _canonical(payload: dict[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=EvidenceEntryBundleStoreError,
        error_message="Evidence-entry JSON cannot be canonicalized",
    )


def _bundle_id(task_id: str, source_files: dict[str, bytes]) -> str:
    identity = {
        "task_id": task_id,
        "source_sha256": {
            key: hashlib.sha256(content).hexdigest()
            for key, content in sorted(source_files.items())
        },
    }
    return f"evidence_entry_{hashlib.sha256(_canonical(identity)).hexdigest()[:16]}"


def _read_canonical_json(path: Path) -> dict[str, Any]:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise EvidenceEntryBundleStoreError(
            "Evidence-entry Artifact cannot be inspected"
        ) from error
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or stat.S_IMODE(metadata.st_mode) & 0o077
    ):
        raise EvidenceEntryBundleStoreError("Evidence-entry Artifact is unsafe")
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        current = os.fstat(descriptor)
        if (
            not stat.S_ISREG(current.st_mode)
            or current.st_nlink != 1
            or current.st_ino != metadata.st_ino
            or current.st_dev != metadata.st_dev
        ):
            raise EvidenceEntryBundleStoreError("Evidence-entry Artifact changed")
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
    except OSError as error:
        raise EvidenceEntryBundleStoreError("Evidence-entry Artifact cannot be read") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    _reject_credentials(content)
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise EvidenceEntryBundleStoreError("Evidence-entry Artifact is not JSON") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise EvidenceEntryBundleStoreError("Evidence-entry Artifact is not canonical JSON")
    return payload


def _json_object(content: bytes) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise EvidenceEntryBundleStoreError("Evidence-entry Artifact is not JSON") from error
    if not isinstance(value, dict):
        raise EvidenceEntryBundleStoreError("Evidence-entry Artifact must be an object")
    return value


def _reject_credentials(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=EvidenceEntryBundleStoreError,
        invalid_json_message="Evidence-entry Artifact is invalid JSON",
        sensitive_field_message="Evidence-entry Artifact contains a credential field",
        nesting_message="Evidence-entry Artifact nesting is unsafe",
    )


def _validate_schema(payload: dict[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(payload)
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise EvidenceEntryBundleStoreError(
            f"Evidence-entry Artifact failed Schema validation: {path.name}"
        ) from error


def _validate_task_id(value: str) -> None:
    if not _TASK_ID_PATTERN.fullmatch(value):
        raise EvidenceEntryBundleStoreError("Invalid Evidence-entry task_id")


def _validate_bundle_id(value: str) -> None:
    if not _BUNDLE_ID_PATTERN.fullmatch(value):
        raise EvidenceEntryBundleStoreError("Invalid Evidence-entry bundle ID")
