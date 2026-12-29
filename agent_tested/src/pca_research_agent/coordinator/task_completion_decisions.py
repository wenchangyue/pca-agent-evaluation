"""Immutable researcher routing records for M5 E2o control transitions."""

from __future__ import annotations

import hashlib
import json
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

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


class TaskCompletionDecisionError(RuntimeError):
    """Raised when an M5 task-completion routing record cannot be trusted."""


@dataclass(frozen=True, slots=True)
class CoverageEpochSelectionBundle:
    selection: dict[str, Any]
    artifact: dict[str, Any]

    @property
    def selection_id(self) -> str:
        return str(self.selection["selection_id"])


@dataclass(frozen=True, slots=True)
class ExecutionResolutionDecisionBundle:
    decision: dict[str, Any]
    artifact: dict[str, Any]

    @property
    def decision_id(self) -> str:
        return str(self.decision["decision_id"])


@dataclass(frozen=True, slots=True)
class ApprovedReportSelectionBundle:
    selection: dict[str, Any]
    artifact: dict[str, Any]

    @property
    def selection_id(self) -> str:
        return str(self.selection["selection_id"])


class TaskCompletionDecisionStore:
    """Persist exact E2o researcher selections without changing scientific state."""

    _TASK_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
    _SELECTION_PATTERN = re.compile(r"^coverage_epoch_selection_[0-9a-f]{16}$")
    _DECISION_PATTERN = re.compile(r"^execution_resolution_decision_[0-9a-f]{16}$")
    _REPORT_SELECTION_PATTERN = re.compile(r"^approved_report_selection_[0-9a-f]{16}$")

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"

    def persist_coverage_epoch_selection(
        self,
        *,
        task_id: str,
        delivery_scope_contract_id: str,
        candidate_coverage_epoch_ids: Sequence[str],
        selected_coverage_epoch_id: str,
        selected_coverage_epoch_artifact: Mapping[str, Any],
        researcher_id: str,
        selection_reason: str,
        confirmation: Mapping[str, Any],
        selected_at_utc: str,
    ) -> CoverageEpochSelectionBundle:
        normalized_task = self._task_id(task_id)
        candidates = sorted(str(item) for item in candidate_coverage_epoch_ids)
        if len(candidates) < 2 or len(candidates) != len(set(candidates)):
            raise TaskCompletionDecisionError(
                "Coverage epoch selection requires at least two unique candidates"
            )
        if selected_coverage_epoch_id not in candidates:
            raise TaskCompletionDecisionError(
                "Selected coverage epoch is absent from the exact candidate inventory"
            )
        selection: dict[str, Any] = {
            "schema_version": "1.0.0",
            "selection_id": "",
            "task_id": normalized_task,
            "delivery_scope_contract_id": delivery_scope_contract_id,
            "candidate_coverage_epoch_ids": candidates,
            "selected_coverage_epoch_id": selected_coverage_epoch_id,
            "selected_coverage_epoch_artifact": dict(selected_coverage_epoch_artifact),
            "researcher_id": researcher_id,
            "selection_reason": selection_reason,
            "confirmation": dict(confirmation),
            "selected_at_utc": selected_at_utc,
            "selection_sha256": "",
        }
        selection["selection_id"] = self._identity(
            selection,
            prefix="coverage_epoch_selection_",
            id_field="selection_id",
            digest_field="selection_sha256",
        )
        selection["selection_sha256"] = self._digest(
            selection,
            digest_field="selection_sha256",
        )
        artifact = self._persist(
            task_id=normalized_task,
            payload=selection,
            identity=str(selection["selection_id"]),
            id_field="selection_id",
            digest_field="selection_sha256",
            schema_name="task_completion_coverage_epoch_selection.schema.json",
            subdirectory="coverage_epoch_selections",
            artifact_type="task_completion_coverage_epoch_selection",
        )
        return CoverageEpochSelectionBundle(selection=artifact[0], artifact=artifact[1])

    def persist_execution_resolution(
        self,
        *,
        task_id: str,
        sources: Mapping[str, Any],
        action: str,
        researcher_id: str,
        decision_reason: str,
        confirmation: Mapping[str, Any],
        decided_at_utc: str,
    ) -> ExecutionResolutionDecisionBundle:
        normalized_task = self._task_id(task_id)
        if action not in {
            "CONTINUE_EXISTING_EXECUTION",
            "CREATE_SUCCESSOR_DELIVERY_SCOPE",
            "CANCEL_TASK",
        }:
            raise TaskCompletionDecisionError("Execution-resolution action is unsupported")
        required_sources = {
            "delivery_scope_contract_id",
            "delivery_scope_contract_artifact",
            "delivery_scope_approval_id",
            "delivery_scope_approval_artifact",
            "coverage_epoch_id",
            "coverage_epoch_artifact",
            "coverage_matrix_id",
            "coverage_matrix_artifact",
        }
        if set(sources) != required_sources:
            raise TaskCompletionDecisionError(
                "Execution-resolution sources are incomplete or contain excess fields"
            )
        decision: dict[str, Any] = {
            "schema_version": "1.0.0",
            "decision_id": "",
            "task_id": normalized_task,
            **dict(sources),
            "action": action,
            "researcher_id": researcher_id,
            "decision_reason": decision_reason,
            "confirmation": dict(confirmation),
            "decided_at_utc": decided_at_utc,
            "decision_sha256": "",
        }
        decision["decision_id"] = self._identity(
            decision,
            prefix="execution_resolution_decision_",
            id_field="decision_id",
            digest_field="decision_sha256",
        )
        decision["decision_sha256"] = self._digest(
            decision,
            digest_field="decision_sha256",
        )
        artifact = self._persist(
            task_id=normalized_task,
            payload=decision,
            identity=str(decision["decision_id"]),
            id_field="decision_id",
            digest_field="decision_sha256",
            schema_name="task_completion_execution_resolution_decision.schema.json",
            subdirectory="execution_resolution_decisions",
            artifact_type="task_completion_execution_resolution_decision",
        )
        return ExecutionResolutionDecisionBundle(decision=artifact[0], artifact=artifact[1])

    def persist_approved_report_selection(
        self,
        *,
        task_id: str,
        coverage_matrix_id: str,
        candidate_reports: Sequence[Mapping[str, Any]],
        selected_report_workflow_id: str,
        selected_report_result_id: str,
        selected_report_manifest_artifact: Mapping[str, Any],
        researcher_id: str,
        selection_reason: str,
        confirmation: Mapping[str, Any],
        selected_at_utc: str,
    ) -> ApprovedReportSelectionBundle:
        normalized_task = self._task_id(task_id)
        candidates = sorted(
            (
                {
                    "report_workflow_id": str(item["report_workflow_id"]),
                    "report_result_id": str(item["report_result_id"]),
                    "report_manifest_artifact": dict(item["report_manifest_artifact"]),
                }
                for item in candidate_reports
            ),
            key=lambda item: (item["report_result_id"], item["report_workflow_id"]),
        )
        identities = [(item["report_workflow_id"], item["report_result_id"]) for item in candidates]
        if len(candidates) < 2 or len(identities) != len(set(identities)):
            raise TaskCompletionDecisionError(
                "Approved-report selection requires at least two unique candidates"
            )
        selected = (selected_report_workflow_id, selected_report_result_id)
        if selected not in identities:
            raise TaskCompletionDecisionError(
                "Selected approved report is absent from the exact candidate inventory"
            )
        candidate = candidates[identities.index(selected)]
        if candidate["report_manifest_artifact"] != dict(selected_report_manifest_artifact):
            raise TaskCompletionDecisionError(
                "Selected approved-report Artifact differs from its candidate inventory"
            )
        selection: dict[str, Any] = {
            "schema_version": "1.0.0",
            "selection_id": "",
            "task_id": normalized_task,
            "coverage_matrix_id": coverage_matrix_id,
            "candidate_reports": candidates,
            "selected_report_workflow_id": selected_report_workflow_id,
            "selected_report_result_id": selected_report_result_id,
            "selected_report_manifest_artifact": dict(selected_report_manifest_artifact),
            "researcher_id": researcher_id,
            "selection_reason": selection_reason,
            "confirmation": dict(confirmation),
            "selected_at_utc": selected_at_utc,
            "selection_sha256": "",
        }
        selection["selection_id"] = self._identity(
            selection,
            prefix="approved_report_selection_",
            id_field="selection_id",
            digest_field="selection_sha256",
        )
        selection["selection_sha256"] = self._digest(
            selection,
            digest_field="selection_sha256",
        )
        artifact = self._persist(
            task_id=normalized_task,
            payload=selection,
            identity=str(selection["selection_id"]),
            id_field="selection_id",
            digest_field="selection_sha256",
            schema_name="task_completion_approved_report_selection.schema.json",
            subdirectory="approved_report_selections",
            artifact_type="task_completion_approved_report_selection",
        )
        return ApprovedReportSelectionBundle(selection=artifact[0], artifact=artifact[1])

    def load_coverage_epoch_selection(
        self,
        *,
        task_id: str,
        selection_id: str,
    ) -> CoverageEpochSelectionBundle:
        if not self._SELECTION_PATTERN.fullmatch(selection_id):
            raise TaskCompletionDecisionError("Coverage epoch selection ID is invalid")
        payload, artifact = self._load(
            task_id=self._task_id(task_id),
            identity=selection_id,
            id_field="selection_id",
            digest_field="selection_sha256",
            schema_name="task_completion_coverage_epoch_selection.schema.json",
            subdirectory="coverage_epoch_selections",
            artifact_type="task_completion_coverage_epoch_selection",
        )
        return CoverageEpochSelectionBundle(selection=payload, artifact=artifact)

    def load_execution_resolution(
        self,
        *,
        task_id: str,
        decision_id: str,
    ) -> ExecutionResolutionDecisionBundle:
        if not self._DECISION_PATTERN.fullmatch(decision_id):
            raise TaskCompletionDecisionError("Execution-resolution decision ID is invalid")
        payload, artifact = self._load(
            task_id=self._task_id(task_id),
            identity=decision_id,
            id_field="decision_id",
            digest_field="decision_sha256",
            schema_name="task_completion_execution_resolution_decision.schema.json",
            subdirectory="execution_resolution_decisions",
            artifact_type="task_completion_execution_resolution_decision",
        )
        return ExecutionResolutionDecisionBundle(decision=payload, artifact=artifact)

    def load_approved_report_selection(
        self,
        *,
        task_id: str,
        selection_id: str,
    ) -> ApprovedReportSelectionBundle:
        if not self._REPORT_SELECTION_PATTERN.fullmatch(selection_id):
            raise TaskCompletionDecisionError("Approved-report selection ID is invalid")
        payload, artifact = self._load(
            task_id=self._task_id(task_id),
            identity=selection_id,
            id_field="selection_id",
            digest_field="selection_sha256",
            schema_name="task_completion_approved_report_selection.schema.json",
            subdirectory="approved_report_selections",
            artifact_type="task_completion_approved_report_selection",
        )
        return ApprovedReportSelectionBundle(selection=payload, artifact=artifact)

    def _persist(
        self,
        *,
        task_id: str,
        payload: Mapping[str, Any],
        identity: str,
        id_field: str,
        digest_field: str,
        schema_name: str,
        subdirectory: str,
        artifact_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        normalized = dict(payload)
        self._validate(normalized, schema_name)
        content = self._canonical(normalized)
        self._reject_sensitive(content)
        directory = self._directory(task_id, subdirectory=subdirectory, create=True)
        target = directory / f"{identity}.json"
        with FileLock(
            directory / ".records.lock",
            error_type=TaskCompletionDecisionError,
            invalid_lock_message="Task-completion decision lock is unsafe",
        ):
            if target.exists():
                existing = self._load(
                    task_id=task_id,
                    identity=identity,
                    id_field=id_field,
                    digest_field=digest_field,
                    schema_name=schema_name,
                    subdirectory=subdirectory,
                    artifact_type=artifact_type,
                )
                if existing[0] != normalized:
                    raise TaskCompletionDecisionError(
                        "Task-completion decision ID binds different content"
                    )
                return existing
            write_private(target, content)
            fsync_directory(directory)
        return self._load(
            task_id=task_id,
            identity=identity,
            id_field=id_field,
            digest_field=digest_field,
            schema_name=schema_name,
            subdirectory=subdirectory,
            artifact_type=artifact_type,
        )

    def _load(
        self,
        *,
        task_id: str,
        identity: str,
        id_field: str,
        digest_field: str,
        schema_name: str,
        subdirectory: str,
        artifact_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        path = (
            self._directory(task_id, subdirectory=subdirectory, create=False) / f"{identity}.json"
        )
        try:
            metadata = path.lstat()
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise TaskCompletionDecisionError(
                "Cannot load task-completion decision record"
            ) from error
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise TaskCompletionDecisionError("Task-completion decision file is unsafe")
        if not isinstance(payload, dict) or content != self._canonical(payload):
            raise TaskCompletionDecisionError("Task-completion decision is not canonical JSON")
        self._validate(payload, schema_name)
        self._reject_sensitive(content)
        if (
            payload.get("task_id") != task_id
            or payload.get(id_field) != identity
            or payload.get(digest_field) != self._digest(payload, digest_field=digest_field)
        ):
            raise TaskCompletionDecisionError(
                "Task-completion decision identity failed verification"
            )
        return payload, artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )

    def _directory(self, task_id: str, *, subdirectory: str, create: bool) -> Path:
        directory = self._root / task_id / "coordinator" / "task_completion" / subdirectory
        ensure_private_directory_chain(
            self._root,
            directory,
            error_type=TaskCompletionDecisionError,
            invalid_directory_message="Task-completion decision directory is unsafe",
            create=create,
        )
        return directory

    def _validate(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise TaskCompletionDecisionError(
                "Task-completion decision failed schema validation"
            ) from error

    @classmethod
    def _task_id(cls, value: str) -> str:
        if not cls._TASK_PATTERN.fullmatch(value):
            raise TaskCompletionDecisionError("task_id is invalid")
        return value

    @classmethod
    def _identity(
        cls,
        payload: Mapping[str, Any],
        *,
        prefix: str,
        id_field: str,
        digest_field: str,
    ) -> str:
        normalized = dict(payload)
        normalized[id_field] = ""
        normalized[digest_field] = ""
        return prefix + hashlib.sha256(cls._canonical(normalized)).hexdigest()[:16]

    @classmethod
    def _digest(cls, payload: Mapping[str, Any], *, digest_field: str) -> str:
        normalized = dict(payload)
        normalized[digest_field] = ""
        return hashlib.sha256(cls._canonical(normalized)).hexdigest()

    @staticmethod
    def _canonical(value: Mapping[str, Any]) -> bytes:
        return canonical_json_bytes(
            value,
            error_type=TaskCompletionDecisionError,
            error_message="Cannot canonicalize task-completion decision",
        )

    @staticmethod
    def _reject_sensitive(content: bytes) -> None:
        reject_sensitive_json_fields(
            content,
            error_type=TaskCompletionDecisionError,
            invalid_json_message="Task-completion decision scan could not parse JSON",
            sensitive_field_message="Task-completion decision contains credential-like fields",
            nesting_message="Task-completion decision exceeds the scan nesting limit",
        )
