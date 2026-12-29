"""Immutable deterministic checks for Evidence completion-import candidates."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import SENSITIVE_FIELD_NAMES
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
    EvidencePlanStage,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.store_primitives import write_private
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CANDIDATE_ID_PATTERN = re.compile(
    r"^completion_import_candidate_[0-9a-f]{16}$"
)
_CHECK_ID_PATTERN = re.compile(r"^completion_import_check_[0-9a-f]{16}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_CHECKS = (
    "CANDIDATE_SCHEMA_VALID",
    "WORK_UNIT_BINDING_SCHEMA_VALID",
    "WORK_UNIT_IDENTITY_RECALCULATED",
    "CANDIDATE_IDENTITY_RECALCULATED",
    "CURRENT_PROJECTION_MATCHES_CANDIDATE",
    "SOURCE_TERMINAL_DEEP_VERIFIED",
    "QUESTION_BINDING_VERIFIED",
    "CAPABILITY_PROVENANCE_VERIFIED",
    "IMPORTABLE_SUCCESS_CONFIRMED",
    "AUTHORITY_REMAINS_CLOSED",
)
_FINAL_FILENAMES = frozenset(
    {"completion_import_deterministic_check.json", "artifact_index.json"}
)
_LOCK_REGISTRY_GUARD = threading.Lock()
_LOCK_REGISTRY: dict[str, threading.RLock] = {}
CREDENTIAL_VALUE_VARIABLES = (
    "NCBI_EMAIL",
    "NCBI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)


class EvidenceCompletionImportCheckError(RuntimeError):
    """Raised when an import candidate cannot be checked or loaded safely."""


class EvidenceCompletionImportCheckStore:
    """Persist one immutable, closed Artifact bundle per exact checked candidate."""

    _CHECK_SCHEMA = "evidence_completion_import_deterministic_check.schema.json"
    _INDEX_SCHEMA = "evidence_completion_import_check_artifact_index.schema.json"
    _CANDIDATE_SCHEMA = "evidence_completion_import_candidate.schema.json"
    _BINDING_SCHEMA = "evidence_work_unit_binding.schema.json"

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._projector = EvidenceLaneProjector(
            self._root,
            capability_registry=capability_registry,
        )

    def persist_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_candidate_id: str,
        candidate_sha256: str,
    ) -> dict[str, Any]:
        # Preflight before creating a lock file or output directory.
        self._build_current_check(
            request=request,
            stage=stage,
            completion_import_candidate_id=completion_import_candidate_id,
            candidate_sha256=candidate_sha256,
        )
        task_id = request.task_id
        with _CheckFileLock(self._lock_path(task_id)):
            # The write path itself must rerun the authoritative projection. It never
            # accepts a caller-supplied PASS payload or snapshots.
            payload = self._build_current_check(
                request=request,
                stage=stage,
                completion_import_candidate_id=completion_import_candidate_id,
                candidate_sha256=candidate_sha256,
            )
            check_id = str(payload["completion_import_check_id"])
            final_directory = self._bundle(task_id, check_id)
            if final_directory.exists():
                existing = self._load_snapshot(task_id=task_id, check_id=check_id)
                if existing["check"] != payload:
                    raise EvidenceCompletionImportCheckError(
                        "Existing completion-import check differs from repeated request"
                    )
                return existing

            check_content = _canonical_json_bytes(payload)
            scanned_variables = _scan_sensitive_content_for_write(payload, check_content)
            check_path = final_directory / "completion_import_deterministic_check.json"
            check_reference = _artifact_reference(
                root=self._root,
                path=check_path,
                artifact_type="evidence_completion_import_deterministic_check",
                content=check_content,
            )
            created_at = datetime.now(UTC).isoformat()
            index = {
                "schema_version": "0.1.0",
                "artifact_index_id": f"index_{check_id}",
                "task_id": task_id,
                "completion_import_check_id": check_id,
                "completion_import_candidate_id": payload[
                    "completion_import_candidate_id"
                ],
                "created_at_utc": created_at,
                "credential_scan": {
                    "status": "PASS",
                    "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
                    "configured_value_variables_scanned": scanned_variables,
                },
                "files": [check_reference],
            }
            self._validate_schema(index, self._INDEX_SCHEMA)
            index_content = _canonical_json_bytes(index)
            _reject_sensitive_fields(index)

            parent = final_directory.parent
            _mkdir_private_if_missing(parent)
            staging = Path(
                tempfile.mkdtemp(prefix=f".{check_id}.", dir=parent)
            )
            os.chmod(staging, 0o700)
            try:
                _write_private(
                    staging / "completion_import_deterministic_check.json",
                    check_content,
                )
                _write_private(staging / "artifact_index.json", index_content)
                _fsync_directory(staging)
                os.rename(staging, final_directory)
                _fsync_directory(parent)
            except OSError as error:
                if final_directory.exists():
                    existing = self._load_snapshot(task_id=task_id, check_id=check_id)
                    if existing["check"] == payload:
                        return existing
                raise EvidenceCompletionImportCheckError(
                    "Cannot atomically persist completion-import check"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)

            return self.load_current(
                request=request,
                stage=stage,
                check_id=check_id,
            )

    def load_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        check_id: str,
    ) -> dict[str, Any]:
        bundle = self._load_snapshot(task_id=request.task_id, check_id=check_id)
        node = self._current_node(request=request, stage=stage)
        expected = _check_payload(
            candidate=_json_object(node["completion_import_candidate"]),
            binding=_json_object(node["work_unit_binding"]),
        )
        if bundle["check"] != expected:
            raise EvidenceCompletionImportCheckError(
                "Completion-import check no longer matches current Evidence state"
            )
        return bundle

    def _load_snapshot(self, *, task_id: str, check_id: str) -> dict[str, Any]:
        final_directory = self._bundle(task_id, check_id)
        _assert_no_symlink_components(final_directory, root=self._root)
        try:
            names = frozenset(item.name for item in final_directory.iterdir())
        except OSError as error:
            raise EvidenceCompletionImportCheckError(
                "Cannot enumerate completion-import check bundle"
            ) from error
        if names != _FINAL_FILENAMES:
            raise EvidenceCompletionImportCheckError(
                "Completion-import check bundle has an unexpected file set"
            )

        check_path = final_directory / "completion_import_deterministic_check.json"
        index_path = final_directory / "artifact_index.json"
        check, check_content = _read_canonical_private_json(check_path)
        index, _ = _read_canonical_private_json(index_path)
        self.validate_check(check)
        self._validate_schema(index, self._INDEX_SCHEMA)
        if (
            check["task_id"] != task_id
            or check["completion_import_check_id"] != check_id
            or index["task_id"] != task_id
            or index["completion_import_check_id"] != check_id
            or index["completion_import_candidate_id"]
            != check["completion_import_candidate_id"]
            or index["artifact_index_id"] != f"index_{check_id}"
        ):
            raise EvidenceCompletionImportCheckError(
                "Completion-import check identity differs from its bundle path"
            )
        expected_reference = _artifact_reference(
            root=self._root,
            path=check_path,
            artifact_type="evidence_completion_import_deterministic_check",
            content=check_content,
        )
        if index["files"] != [expected_reference]:
            raise EvidenceCompletionImportCheckError(
                "Completion-import check Artifact index differs"
            )
        return {
            "check": check,
            "artifact": expected_reference,
            "artifact_index": index,
        }

    def _build_current_check(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_candidate_id: str,
        candidate_sha256: str,
    ) -> dict[str, Any]:
        if not isinstance(stage, EvidencePlanStage):
            raise EvidenceCompletionImportCheckError(
                "Completion-import check stage must be an EvidencePlanStage"
            )
        if (
            not _CANDIDATE_ID_PATTERN.fullmatch(completion_import_candidate_id)
            or not _SHA256_PATTERN.fullmatch(candidate_sha256)
        ):
            raise EvidenceCompletionImportCheckError(
                "Invalid completion-import candidate identity"
            )
        node = self._current_node(request=request, stage=stage)
        candidate = _json_object(node["completion_import_candidate"])
        binding = _json_object(node["work_unit_binding"])
        if (
            candidate["candidate_status"] != "READY_FOR_DETERMINISTIC_CHECK"
            or candidate["candidate_ready"] is not True
            or candidate["can_run_deterministic_check"] is not True
        ):
            raise EvidenceCompletionImportCheckError(
                "Evidence stage has no ready completion-import candidate"
            )
        if (
            candidate["completion_import_candidate_id"]
            != completion_import_candidate_id
            or candidate["candidate_sha256"] != candidate_sha256
        ):
            raise EvidenceCompletionImportCheckError(
                "Requested completion-import candidate differs from current Evidence state"
            )
        check = _check_payload(candidate=candidate, binding=binding)
        self.validate_check(check)
        return check

    def _current_node(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
    ) -> dict[str, Any]:
        try:
            projection = self._projector.project(request)
        except Exception as error:
            raise EvidenceCompletionImportCheckError(
                "Cannot deep-verify the current Evidence completion-import candidate"
            ) from error
        matches = [node for node in projection["nodes"] if node["stage"] == stage.value]
        if len(matches) != 1:
            raise EvidenceCompletionImportCheckError(
                "Current Evidence projection does not contain one exact stage"
            )
        return _json_object(matches[0])

    def validate_check(self, check: Mapping[str, Any]) -> None:
        payload = _json_object(check)
        self._validate_schema(payload, self._CHECK_SCHEMA)
        candidate = _json_object(payload["candidate_snapshot"])
        binding = _json_object(payload["work_unit_binding_snapshot"])
        self._validate_schema(candidate, self._CANDIDATE_SCHEMA)
        self._validate_schema(binding, self._BINDING_SCHEMA)
        _validate_check_semantics(payload, candidate=candidate, binding=binding)

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise EvidenceCompletionImportCheckError(
                f"Completion-import check failed schema validation: {schema_name}"
            ) from error

    def _bundle(self, task_id: str, check_id: str) -> Path:
        _validate_identity(task_id, check_id)
        candidate = self._root / task_id / "completion_import_checks" / check_id
        _assert_no_symlink_components(candidate, root=self._root)
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceCompletionImportCheckError(
                "Completion-import check path escapes runs root"
            )
        return resolved

    def _lock_path(self, task_id: str) -> Path:
        if not _TASK_ID_PATTERN.fullmatch(task_id) or task_id in {".", ".."}:
            raise EvidenceCompletionImportCheckError("Invalid completion-import task_id")
        candidate = self._root / task_id / ".completion_import_checks.lock"
        _assert_no_symlink_components(candidate, root=self._root)
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceCompletionImportCheckError(
                "Completion-import lock path escapes runs root"
            )
        return resolved


class EvidenceCompletionImportDeterministicChecker:
    """Recompute one candidate from Evidence authority and persist a PASS Artifact."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._store = EvidenceCompletionImportCheckStore(
            self._root,
            capability_registry=capability_registry,
        )

    def prepare(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_candidate_id: str,
        candidate_sha256: str,
    ) -> dict[str, Any]:
        bundle = self._store.persist_current(
            request=request,
            stage=stage,
            completion_import_candidate_id=completion_import_candidate_id,
            candidate_sha256=candidate_sha256,
        )
        return {
            "status": "DETERMINISTIC_CHECK_PASSED",
            "completion_import_check": bundle["check"],
            "artifact": bundle["artifact"],
            "artifact_index": bundle["artifact_index"],
            "next_action": "REQUEST_EXPLICIT_RESEARCHER_DECISION",
            "authority": {
                "deterministic_check_completed": True,
                "researcher_decision_gate_implemented": True,
                "can_request_researcher_decision": True,
                "can_materialize_work_node_completion": False,
                "work_node_completion_materialized": False,
                "releases_dependents": False,
                "scientific_claim_truth_assessed": False,
            },
        }

    def load_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        check_id: str,
    ) -> dict[str, Any]:
        return self._store.load_current(
            request=request,
            stage=stage,
            check_id=check_id,
        )


def _check_payload(
    *,
    candidate: Mapping[str, Any],
    binding: Mapping[str, Any],
) -> dict[str, Any]:
    candidate_snapshot = _json_object(candidate)
    binding_snapshot = _json_object(binding)
    candidate_snapshot_sha256 = _sha256(_canonical_identity_bytes(candidate_snapshot))
    binding_snapshot_sha256 = _sha256(_canonical_identity_bytes(binding_snapshot))
    identity_payload = {
        "schema_version": "0.2.0",
        "task_id": candidate_snapshot["task_id"],
        "research_question_graph_id": candidate_snapshot[
            "research_question_graph_id"
        ],
        "research_question_node_id": candidate_snapshot[
            "research_question_node_id"
        ],
        "stage": candidate_snapshot["stage"],
        "capability_id": candidate_snapshot["capability_id"],
        "capability_version": candidate_snapshot["capability_version"],
        "completion_import_candidate_id": candidate_snapshot[
            "completion_import_candidate_id"
        ],
        "candidate_sha256": candidate_snapshot["candidate_sha256"],
        "candidate_snapshot_sha256": candidate_snapshot_sha256,
        "work_unit_binding_id": binding_snapshot["work_unit_binding_id"],
        "work_unit_identity_sha256": binding_snapshot["identity_sha256"],
        "work_unit_binding_snapshot_sha256": binding_snapshot_sha256,
        "check_contract_version": "0.2.0",
    }
    check_identity_sha256 = _sha256(_canonical_identity_bytes(identity_payload))
    return {
        "schema_version": "0.2.0",
        "completion_import_check_id": (
            f"completion_import_check_{check_identity_sha256[:16]}"
        ),
        "check_identity_sha256": check_identity_sha256,
        "status": "PASS",
        "task_id": candidate_snapshot["task_id"],
        "research_question_graph_id": candidate_snapshot[
            "research_question_graph_id"
        ],
        "research_question_node_id": candidate_snapshot[
            "research_question_node_id"
        ],
        "stage": candidate_snapshot["stage"],
        "capability_id": candidate_snapshot["capability_id"],
        "capability_version": candidate_snapshot["capability_version"],
        "completion_import_candidate_id": candidate_snapshot[
            "completion_import_candidate_id"
        ],
        "candidate_sha256": candidate_snapshot["candidate_sha256"],
        "candidate_snapshot_sha256": candidate_snapshot_sha256,
        "work_unit_binding_id": binding_snapshot["work_unit_binding_id"],
        "work_unit_identity_sha256": binding_snapshot["identity_sha256"],
        "work_unit_binding_snapshot_sha256": binding_snapshot_sha256,
        "candidate_snapshot": candidate_snapshot,
        "work_unit_binding_snapshot": binding_snapshot,
        "checks": list(_CHECKS),
        "candidate_recomputed_from_authoritative_sources": True,
        "source_terminal_deep_verified": True,
        "deterministic_check_completed": True,
        "researcher_decision_status": "NOT_REQUESTED",
        "researcher_decision_gate_implemented": True,
        "can_request_researcher_decision": True,
        "can_materialize_work_node_completion": False,
        "work_node_completion_materialized": False,
        "releases_dependents": False,
        "scientific_claim_truth_assessed": False,
    }


def _validate_check_semantics(
    check: Mapping[str, Any],
    *,
    candidate: Mapping[str, Any],
    binding: Mapping[str, Any],
) -> None:
    if candidate["candidate_status"] != "READY_FOR_DETERMINISTIC_CHECK":
        raise EvidenceCompletionImportCheckError(
            "Deterministic check candidate is not ready"
        )
    source = candidate.get("source_terminal")
    if (
        not isinstance(source, dict)
        or source.get("disposition") != "IMPORTABLE_SUCCESS"
        or source.get("question_binding_verified") is not True
        or source.get("capability_provenance_verified") is not True
        or not isinstance(source.get("eligible_output_count"), int)
        or source["eligible_output_count"] < 1
    ):
        raise EvidenceCompletionImportCheckError(
            "Deterministic check source terminal is not importable"
        )
    if (
        binding["binding_status"] != "READY"
        or binding["identity_ready"] is not True
        or binding["can_materialize_work_node"] is not False
    ):
        raise EvidenceCompletionImportCheckError(
            "Deterministic check Work Unit binding is not ready"
        )
    shared_fields = (
        "task_id",
        "research_question_graph_id",
        "research_question_node_id",
        "stage",
        "capability_id",
        "capability_version",
    )
    if any(
        check[field] != candidate[field]
        or check[field] != binding[field]
        for field in shared_fields
    ):
        raise EvidenceCompletionImportCheckError(
            "Deterministic check identity differs from its snapshots"
        )
    if (
        check["completion_import_candidate_id"]
        != candidate["completion_import_candidate_id"]
        or check["candidate_sha256"] != candidate["candidate_sha256"]
        or check["work_unit_binding_id"] != binding["work_unit_binding_id"]
        or check["work_unit_identity_sha256"] != binding["identity_sha256"]
        or candidate["work_unit_binding_id"] != binding["work_unit_binding_id"]
        or candidate["work_unit_identity_sha256"] != binding["identity_sha256"]
    ):
        raise EvidenceCompletionImportCheckError(
            "Deterministic check candidate and Work Unit identities differ"
        )

    binding_identity = {
        "schema_version": binding["schema_version"],
        "task_id": binding["task_id"],
        "research_question_graph_id": binding["research_question_graph_id"],
        "research_question_node_id": binding["research_question_node_id"],
        "stage": binding["stage"],
        "capability_id": binding["capability_id"],
        "capability_version": binding["capability_version"],
        "scope_kind": binding["scope_kind"],
        "claim_binding_workflow_id": binding["claim_binding_workflow_id"],
        "claim_binding_id": binding["claim_binding_id"],
        "claim_id": binding["claim_id"],
    }
    binding_sha256 = _sha256(_canonical_identity_bytes(binding_identity))
    if (
        binding["identity_sha256"] != binding_sha256
        or binding["work_unit_binding_id"]
        != f"work_unit_binding_{binding_sha256[:16]}"
    ):
        raise EvidenceCompletionImportCheckError(
            "Work Unit identity does not recalculate"
        )

    candidate_identity = {
        "schema_version": candidate["schema_version"],
        "task_id": candidate["task_id"],
        "research_question_graph_id": candidate["research_question_graph_id"],
        "research_question_node_id": candidate["research_question_node_id"],
        "stage": candidate["stage"],
        "capability_id": candidate["capability_id"],
        "capability_version": candidate["capability_version"],
        "work_unit_binding_id": candidate["work_unit_binding_id"],
        "work_unit_identity_sha256": candidate["work_unit_identity_sha256"],
        "source_terminal": candidate["source_terminal"],
    }
    candidate_sha256 = _sha256(_canonical_identity_bytes(candidate_identity))
    if (
        candidate["candidate_sha256"] != candidate_sha256
        or candidate["completion_import_candidate_id"]
        != f"completion_import_candidate_{candidate_sha256[:16]}"
    ):
        raise EvidenceCompletionImportCheckError(
            "Completion-import candidate identity does not recalculate"
        )

    candidate_snapshot_sha256 = _sha256(_canonical_identity_bytes(candidate))
    binding_snapshot_sha256 = _sha256(_canonical_identity_bytes(binding))
    if (
        check["candidate_snapshot_sha256"] != candidate_snapshot_sha256
        or check["work_unit_binding_snapshot_sha256"] != binding_snapshot_sha256
    ):
        raise EvidenceCompletionImportCheckError(
            "Completion-import check snapshot hash differs"
        )
    identity_payload = {
        "schema_version": check["schema_version"],
        "task_id": check["task_id"],
        "research_question_graph_id": check["research_question_graph_id"],
        "research_question_node_id": check["research_question_node_id"],
        "stage": check["stage"],
        "capability_id": check["capability_id"],
        "capability_version": check["capability_version"],
        "completion_import_candidate_id": check["completion_import_candidate_id"],
        "candidate_sha256": check["candidate_sha256"],
        "candidate_snapshot_sha256": check["candidate_snapshot_sha256"],
        "work_unit_binding_id": check["work_unit_binding_id"],
        "work_unit_identity_sha256": check["work_unit_identity_sha256"],
        "work_unit_binding_snapshot_sha256": check[
            "work_unit_binding_snapshot_sha256"
        ],
        "check_contract_version": "0.2.0",
    }
    check_sha256 = _sha256(_canonical_identity_bytes(identity_payload))
    if (
        check["check_identity_sha256"] != check_sha256
        or check["completion_import_check_id"]
        != f"completion_import_check_{check_sha256[:16]}"
    ):
        raise EvidenceCompletionImportCheckError(
            "Completion-import deterministic-check identity does not recalculate"
        )


class _CheckFileLock:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._handle: Any | None = None
        self._thread_lock: threading.RLock | None = None

    def __enter__(self) -> Self:
        _mkdir_private_if_missing(self._path.parent)
        key = str(self._path)
        with _LOCK_REGISTRY_GUARD:
            self._thread_lock = _LOCK_REGISTRY.setdefault(key, threading.RLock())
        self._thread_lock.acquire()
        try:
            descriptor = os.open(
                self._path,
                os.O_RDWR
                | os.O_CREAT
                | getattr(os, "O_NOFOLLOW", 0),
                0o600,
            )
            self._handle = os.fdopen(descriptor, "a+b", closefd=True)
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX)
        except Exception:
            self._thread_lock.release()
            self._thread_lock = None
            raise
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if self._handle is not None:
                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
                self._handle.close()
        finally:
            self._handle = None
            if self._thread_lock is not None:
                self._thread_lock.release()
                self._thread_lock = None


def _validate_identity(task_id: str, check_id: str) -> None:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
        or not _CHECK_ID_PATTERN.fullmatch(check_id)
    ):
        raise EvidenceCompletionImportCheckError(
            "Invalid completion-import check identity"
        )


def _assert_no_symlink_components(path: Path, *, root: Path) -> None:
    unresolved = path.expanduser()
    for candidate in (unresolved, *unresolved.parents):
        if candidate == root.parent:
            break
        if candidate.is_symlink():
            raise EvidenceCompletionImportCheckError(
                "Completion-import check path contains a symlink"
            )


def _artifact_reference(
    *,
    root: Path,
    path: Path,
    artifact_type: str,
    content: bytes,
) -> dict[str, Any]:
    return {
        "artifact_type": artifact_type,
        "relative_path": path.relative_to(root).as_posix(),
        "sha256": _sha256(content),
        "byte_size": len(content),
        "media_type": "application/json",
    }


def _canonical_identity_bytes(payload: Mapping[str, Any]) -> bytes:
    try:
        return json.dumps(
            payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (RecursionError, TypeError, ValueError) as error:
        raise EvidenceCompletionImportCheckError(
            "Completion-import identity must be strict JSON"
        ) from error


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return _canonical_identity_bytes(payload) + b"\n"


def _json_object(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceCompletionImportCheckError(
            "Completion-import check value must be a JSON object"
        )
    try:
        return json.loads(_canonical_identity_bytes(value))
    except json.JSONDecodeError as error:  # pragma: no cover - canonical encoder output
        raise EvidenceCompletionImportCheckError(
            "Completion-import check value is not strict JSON"
        ) from error


def _write_private(path: Path, content: bytes) -> None:
    write_private(path, content)


def _read_canonical_private_json(path: Path) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise EvidenceCompletionImportCheckError(
            "Completion-import check file is missing or unsafe"
        )
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise EvidenceCompletionImportCheckError(
            "Completion-import check file is not private"
        )
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, json.JSONDecodeError) as error:
        raise EvidenceCompletionImportCheckError(
            "Cannot read completion-import check JSON"
        ) from error
    if not isinstance(payload, dict) or content != _canonical_json_bytes(payload):
        raise EvidenceCompletionImportCheckError(
            "Completion-import check JSON is not canonical"
        )
    return payload, content


def _reject_sensitive_fields(payload: Mapping[str, Any]) -> None:
    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                normalized = str(key).strip().casefold().replace("-", "_")
                if normalized in SENSITIVE_FIELD_NAMES:
                    raise EvidenceCompletionImportCheckError(
                        "Completion-import check contains a sensitive field"
                    )
                visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)

    visit(payload)


def _scan_sensitive_content_for_write(
    payload: Mapping[str, Any],
    content: bytes,
) -> list[str]:
    _reject_sensitive_fields(payload)
    scanned_variables: list[str] = []
    for variable in CREDENTIAL_VALUE_VARIABLES:
        configured = os.getenv(variable, "")
        if not configured:
            continue
        scanned_variables.append(variable)
        if configured.encode("utf-8") in content:
            raise EvidenceCompletionImportCheckError(
                "Completion-import check contains a configured credential value"
            )
    return scanned_variables


def _mkdir_private_if_missing(path: Path) -> None:
    if path.exists():
        if path.is_symlink() or not path.is_dir():
            raise EvidenceCompletionImportCheckError(
                "Completion-import check parent is not a safe directory"
            )
        return
    try:
        path.mkdir(parents=True, mode=0o700)
    except FileExistsError:
        if path.is_symlink() or not path.is_dir():
            raise EvidenceCompletionImportCheckError(
                "Completion-import check parent is not a safe directory"
            )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
