"""Closed-authority, plan-bound validation before Evidence completion materialization.

The validator persists evidence about one exact current Plan/WorkNode/decision
tuple.  It deliberately cannot create a materialization authorization, a
completion, a WorkNode event, an AnalysisAttempt, or a dependency release.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import SENSITIVE_FIELD_NAMES
from pca_research_agent.planning.evidence_completion_import import (
    CREDENTIAL_VALUE_VARIABLES,
    EvidenceCompletionImportCheckError,
    _artifact_reference,
    _assert_no_symlink_components,
    _canonical_json_bytes,
    _CheckFileLock,
    _fsync_directory,
    _mkdir_private_if_missing,
    _read_canonical_private_json,
    _scan_sensitive_content_for_write,
    _sha256,
    _write_private,
)
from pca_research_agent.planning.evidence_completion_import_decision import (
    EvidenceCompletionImportDecisionError,
    EvidenceCompletionImportDecisionStore,
)
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateCompiler,
    EvidenceAwarePlanCandidateError,
)
from pca_research_agent.planning.evidence_plan_v5 import (
    EvidencePlanV5Error,
    EvidencePlanV5Request,
)
from pca_research_agent.planning.evidence_projection import EvidencePlanStage
from pca_research_agent.planning.models import ResearchPlanGraph, WorkNode, work_node_sha256
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema
from pca_research_agent.security.identity_assurance import (
    IDENTITY_POLICY_CONFIGURATION_STATE,
    IDENTITY_POLICY_REQUIRED_STATUS,
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_PLAN_ID = re.compile(r"^plan_[0-9a-f]{16}$")
_WORK_NODE_ID = re.compile(r"^work_[0-9a-f]{16}$")
_COMPLETION_DECISION_ID = re.compile(r"^completion_import_decision_[0-9a-f]{16}$")
_VALIDATION_ID = re.compile(r"^materialization_validation_[0-9a-f]{20}$")
_FILES = {
    "candidate": "evidence_completion_materialization_validation.json",
    "index": "artifact_index.json",
}


class EvidenceMaterializationValidationError(RuntimeError):
    """Raised when a plan-bound materialization candidate cannot be trusted."""


@dataclass(frozen=True, slots=True)
class EvidenceMaterializationValidationRequest:
    task_id: str
    plan_id: str
    work_node_id: str
    completion_import_researcher_decision_id: str

    def __post_init__(self) -> None:
        if (
            not _TASK_ID.fullmatch(self.task_id)
            or self.task_id in {".", ".."}
            or ".." in self.task_id
            or not _PLAN_ID.fullmatch(self.plan_id)
            or not _WORK_NODE_ID.fullmatch(self.work_node_id)
            or not _COMPLETION_DECISION_ID.fullmatch(self.completion_import_researcher_decision_id)
        ):
            raise ValueError("Invalid materialization-validation request identity")

    def to_dict(self) -> dict[str, str]:
        return {
            "task_id": self.task_id,
            "plan_id": self.plan_id,
            "work_node_id": self.work_node_id,
            "completion_import_researcher_decision_id": (
                self.completion_import_researcher_decision_id
            ),
        }

    @classmethod
    def from_dict(
        cls,
        payload: Mapping[str, Any],
    ) -> EvidenceMaterializationValidationRequest:
        required = {
            "task_id",
            "plan_id",
            "work_node_id",
            "completion_import_researcher_decision_id",
        }
        if set(payload) != required:
            raise EvidenceMaterializationValidationError(
                "Materialization-validation request fields are invalid"
            )
        try:
            return cls(**{key: str(payload[key]) for key in required})
        except (KeyError, TypeError, ValueError) as error:
            raise EvidenceMaterializationValidationError(
                "Materialization-validation request identity is invalid"
            ) from error


class EvidenceMaterializationValidator:
    """Build the only current candidate for one exact Plan WorkNode."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._registry = capability_registry or CapabilityRegistry()
        self._plans = ResearchPlanStore(self._root)
        self._candidates = EvidenceAwarePlanCandidateCompiler(
            self._root,
            capability_registry=self._registry,
        )
        self._decisions = EvidenceCompletionImportDecisionStore(
            self._root,
            capability_registry=self._registry,
        )
        self._validator = _load_validator(
            resource_root()
            / "schemas"
            / "evidence_completion_materialization_validation.schema.json"
        )

    def compile(
        self,
        request: EvidenceMaterializationValidationRequest,
    ) -> dict[str, Any]:
        try:
            plan, plan_artifact = self._plans.load_with_artifact(
                task_id=request.task_id,
                plan_id=request.plan_id,
            )
        except ResearchPlanStoreError as error:
            raise EvidenceMaterializationValidationError(
                "CURRENT_PLAN_REPLAY_FAILED: exact persisted Plan is not current"
            ) from error
        if plan.schema_version != "5.0.0" or plan.can_execute:
            raise EvidenceMaterializationValidationError(
                "TARGET_PLAN_NOT_NON_EXECUTABLE_V5: target Plan is ineligible"
            )
        node = _exact_work_node(plan, request.work_node_id)
        plan_request = _plan_request(plan)
        try:
            candidate = self._candidates.compile(plan_request.candidate_request)
        except EvidenceAwarePlanCandidateError as error:
            raise EvidenceMaterializationValidationError(
                "CURRENT_CANDIDATE_REPLAY_FAILED: Plan source candidate is not current"
            ) from error
        wrapped_node = _candidate_node(candidate, node)
        try:
            stage = EvidencePlanStage(str(wrapped_node["stage"]))
        except (KeyError, ValueError) as error:
            raise EvidenceMaterializationValidationError(
                "Current candidate WorkNode stage is invalid"
            ) from error
        decision_reference = next(
            (
                item
                for item in plan_request.candidate_request.decision_references
                if item.stage is stage
            ),
            None,
        )
        if decision_reference is None:
            raise EvidenceMaterializationValidationError(
                "PLAN_DECISION_REFERENCE_MISSING: exact Evidence stage is unbound"
            )
        if (
            decision_reference.completion_import_researcher_decision_id
            != request.completion_import_researcher_decision_id
        ):
            raise EvidenceMaterializationValidationError(
                "COMPLETION_DECISION_MISMATCH: caller decision differs from Plan source"
            )
        try:
            decision_bundle = self._decisions.load_current(
                request=plan_request.candidate_request.evidence_lane,
                stage=stage,
                completion_import_check_id=(decision_reference.completion_import_check_id),
            )
        except EvidenceCompletionImportDecisionError as error:
            raise EvidenceMaterializationValidationError(
                "CURRENT_COMPLETION_DECISION_REPLAY_FAILED"
            ) from error
        decision = _object(decision_bundle.get("decision"), "completion decision")
        check = _object(
            decision_bundle.get("completion_import_check"),
            "completion check",
        )
        _validate_exact_decision(
            request=request,
            plan=plan,
            node=node,
            stage=stage,
            wrapped_node=wrapped_node,
            decision=decision,
            check=check,
        )
        work_unit = _object(check.get("work_unit_binding_snapshot"), "Work Unit")
        source_candidate = _object(check.get("candidate_snapshot"), "source candidate")
        source_terminal = _object(source_candidate.get("source_terminal"), "source terminal")
        registry_binding = _object(candidate.get("registry_binding"), "Registry binding")
        dependencies = list(node.dependencies)
        reason_codes = ["IDENTITY_ASSURANCE_POLICY_NOT_CONFIGURED"]
        if dependencies:
            reason_codes.insert(0, "DEPENDENCY_COMPLETION_REQUIRED")
        checks = [
            {"check": name, "status": "PASS"}
            for name in (
                "CURRENT_V5_PLAN_REPLAYED",
                "PLAN_ARTIFACT_INTEGRITY_VERIFIED",
                "WORK_NODE_IDENTITY_RECALCULATED",
                "WORK_UNIT_BINDING_MATCHES_PLAN_NODE",
                "CURRENT_EVIDENCE_CANDIDATE_RECOMPILED",
                "EXACT_COMPLETION_DECISION_REPLAYED",
                "COMPLETION_DECISION_APPROVED",
                "SOURCE_TERMINAL_DEEP_VERIFIED",
                "REGISTRY_BINDING_CURRENT",
                "MATERIALIZATION_RUNTIME_NOT_IMPLEMENTED_CONFIRMED",
                "IDENTITY_ASSURANCE_POLICY_NOT_CONFIGURED_CONFIRMED",
                "AUTHORITY_REMAINS_CLOSED",
            )
        ]
        body = {
            "schema_version": "0.1.0",
            "contract_version": "0.1.0",
            "request": request.to_dict(),
            "plan_binding": {
                "schema_version": plan.schema_version,
                "plan_id": plan.plan_id,
                "plan_version": plan.plan_version,
                "plan_series_id": plan.plan_series_id,
                "plan_artifact": plan_artifact,
                "plan_artifact_sha256": plan_artifact["sha256"],
                "current_plan_revalidated": True,
                "can_execute": False,
            },
            "work_node_binding": {
                "work_node_id": node.work_node_id,
                "work_node_sha256": work_node_sha256(
                    node,
                    plan_schema_version=plan.schema_version,
                ),
                "work_node_identity_sha256": node.work_node_identity_sha256,
                "work_node_candidate_sha256": node.work_node_candidate_sha256,
                "work_node_kind": node.work_node_kind,
                "question_node_id": node.question_node_id,
                "capability_id": node.capability_id,
                "capability_version": node.capability_version,
                "work_unit_binding_id": node.work_unit_binding_id,
                "work_unit_identity_sha256": node.work_unit_identity_sha256,
                "source_work_unit_binding": dict(work_unit),
                "analysis_attempt_allowed": False,
                "runtime_status": "NOT_MATERIALIZED",
            },
            "evidence_authority_binding": {
                "evidence_aware_plan_candidate_id": candidate["evidence_aware_plan_candidate_id"],
                "plan_candidate_sha256": candidate["candidate_sha256"],
                "plan_researcher_decision_id": plan_request.evidence_plan_researcher_decision_id,
                "completion_import_candidate_id": check["completion_import_candidate_id"],
                "completion_import_candidate_sha256": check["candidate_sha256"],
                "completion_import_check_id": check["completion_import_check_id"],
                "completion_import_check_identity_sha256": check["check_identity_sha256"],
                "completion_import_check_artifact": decision_bundle["check_artifact"],
                "completion_import_researcher_decision_id": decision[
                    "completion_import_researcher_decision_id"
                ],
                "completion_import_decision_identity_sha256": decision["decision_identity_sha256"],
                "completion_import_decision_artifact": decision_bundle["artifact"],
                "source_terminal": source_terminal,
                "current_evidence_revalidated": True,
                "scientific_claim_truth_assessed": False,
            },
            "registry_binding": registry_binding,
            "dependency_validation": {
                "required_work_node_ids": dependencies,
                "completed_work_node_ids": [],
                "status": (
                    "DEPENDENCY_COMPLETION_REQUIRED"
                    if dependencies
                    else "ROOT_NODE_HAS_NO_DEPENDENCIES"
                ),
            },
            "identity_assurance_validation": {
                "observed_researcher_identity_assurance": decision["researcher_identity_assurance"],
                "identity_assurance_policy": IDENTITY_POLICY_CONFIGURATION_STATE,
                "status": IDENTITY_POLICY_REQUIRED_STATUS,
            },
            "delivery_scope_validation": {"status": "NOT_REQUIRED_BY_RESEARCH_PLAN_GRAPH_V5_0_0"},
            "checks": checks,
            "reason_codes": reason_codes,
            "status": "BLOCKED_BEFORE_MATERIALIZATION_AUTHORIZATION",
            "next_stage": "DEFINE_DEPLOYMENT_IDENTITY_ASSURANCE_POLICY",
            "authority": closed_materialization_authority(),
        }
        identity_sha256 = _sha256(_canonical_json_bytes(body))
        result = {
            "materialization_validation_id": (f"materialization_validation_{identity_sha256[:20]}"),
            "validation_identity_sha256": identity_sha256,
            **body,
        }
        try:
            self._validator.validate(result)
        except ValidationError as error:
            raise EvidenceMaterializationValidationError(
                "MATERIALIZATION_VALIDATION_SCHEMA_INVALID"
            ) from error
        try:
            _scan_sensitive_content_for_write(result, _canonical_json_bytes(result))
        except EvidenceCompletionImportCheckError as error:
            raise EvidenceMaterializationValidationError(
                "Materialization validation contains sensitive content"
            ) from error
        return result


class EvidenceMaterializationValidationStore:
    """Immutable Store whose public read always recompiles current authority."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._compiler = EvidenceMaterializationValidator(
            self._root,
            capability_registry=capability_registry,
        )
        schema_root = resource_root() / "schemas"
        self._candidate_validator = _load_validator(
            schema_root / "evidence_completion_materialization_validation.schema.json"
        )
        self._index_validator = _load_validator(
            schema_root
            / "evidence_completion_materialization_validation_artifact_index.schema.json"
        )

    def prepare(
        self,
        request: EvidenceMaterializationValidationRequest,
    ) -> dict[str, Any]:
        return {
            "status": "MATERIALIZATION_VALIDATION_CANDIDATE_READY",
            "validation_candidate": self._compiler.compile(request),
            "authority": {
                **closed_materialization_authority(),
                "can_persist_validation_candidate": True,
            },
        }

    def persist(
        self,
        request: EvidenceMaterializationValidationRequest,
    ) -> dict[str, Any]:
        task_root = self._root / request.task_id
        try:
            _assert_no_symlink_components(task_root, root=self._root)
            task_info = task_root.lstat()
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidenceMaterializationValidationError(
                "Materialization-validation task directory is unsafe"
            ) from error
        if not task_root.is_dir() or task_info.st_mode & 0o077:
            raise EvidenceMaterializationValidationError(
                "Materialization-validation task directory is not private"
            )
        parent = task_root / "evidence_completion_materialization_validations"
        lock_path = task_root / ".evidence_materialization_validation.lock"
        with _MaterializationLock(lock_path):
            candidate = self._compiler.compile(request)
            try:
                _mkdir_private_if_missing(parent)
                _validate_private_directory(parent, "materialization-validation parent")
            except (EvidenceCompletionImportCheckError, OSError) as error:
                raise EvidenceMaterializationValidationError(
                    "Materialization-validation parent directory is unsafe"
                ) from error
            target = parent / candidate["materialization_validation_id"]
            if target.exists():
                loaded = self.load_current(
                    task_id=request.task_id,
                    materialization_validation_id=str(candidate["materialization_validation_id"]),
                )
                if loaded["validation_candidate"] != candidate:
                    raise EvidenceMaterializationValidationError(
                        "Existing materialization validation differs"
                    )
                return loaded
            candidate_content = _canonical_json_bytes(candidate)
            try:
                scanned = set(_scan_sensitive_content_for_write(candidate, candidate_content))
            except EvidenceCompletionImportCheckError as error:
                raise EvidenceMaterializationValidationError(
                    "Materialization validation contains sensitive content"
                ) from error
            reference = _artifact_reference(
                root=self._root,
                path=target / _FILES["candidate"],
                artifact_type="evidence_completion_materialization_validation",
                content=candidate_content,
            )
            index = {
                "schema_version": "0.1.0",
                "artifact_index_id": (f"index_{candidate['materialization_validation_id']}"),
                "task_id": request.task_id,
                "materialization_validation_id": candidate["materialization_validation_id"],
                "created_at_source": "PERSISTENCE_TIME_NOT_IDENTITY",
                "credential_scan": {
                    "status": "PASS",
                    "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
                    "configured_value_variables_scanned": sorted(scanned),
                },
                "files": [reference],
            }
            self._index_validator.validate(index)
            index_content = _canonical_json_bytes(index)
            try:
                scanned.update(_scan_sensitive_content_for_write(index, index_content))
            except EvidenceCompletionImportCheckError as error:
                raise EvidenceMaterializationValidationError(
                    "Materialization validation index contains sensitive content"
                ) from error
            index["credential_scan"]["configured_value_variables_scanned"] = sorted(scanned)
            self._index_validator.validate(index)
            index_content = _canonical_json_bytes(index)
            try:
                final_scanned = set(_scan_sensitive_content_for_write(index, index_content))
            except EvidenceCompletionImportCheckError as error:
                raise EvidenceMaterializationValidationError(
                    "Materialization validation index contains sensitive content"
                ) from error
            if not final_scanned.issubset(scanned):
                raise EvidenceMaterializationValidationError(
                    "Materialization validation index credential scan did not converge"
                )
            staging = Path(tempfile.mkdtemp(prefix=".staging_", dir=parent))
            os.chmod(staging, 0o700)
            try:
                _write_private(staging / _FILES["candidate"], candidate_content)
                _write_private(staging / _FILES["index"], index_content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(parent)
            except OSError as error:
                if target.exists():
                    return self.load_current(
                        task_id=request.task_id,
                        materialization_validation_id=str(
                            candidate["materialization_validation_id"]
                        ),
                    )
                raise EvidenceMaterializationValidationError(
                    "Cannot atomically persist materialization validation"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        return {
            "status": "MATERIALIZATION_VALIDATION_CURRENT",
            "validation_candidate": candidate,
            "artifact": reference,
            "authority": {
                **closed_materialization_authority(),
                "can_persist_validation_candidate": False,
            },
        }

    def load_current(
        self,
        *,
        task_id: str,
        materialization_validation_id: str,
    ) -> dict[str, Any]:
        target = self._bundle(task_id, materialization_validation_id)
        _validate_validation_bundle_layout(target)
        try:
            candidate, candidate_content = _read_canonical_private_json(
                target / _FILES["candidate"]
            )
            index, _ = _read_canonical_private_json(target / _FILES["index"])
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidenceMaterializationValidationError(
                "Materialization validation bundle is unsafe"
            ) from error
        try:
            self._candidate_validator.validate(candidate)
            self._index_validator.validate(index)
        except ValidationError as error:
            raise EvidenceMaterializationValidationError(
                "Materialization validation bundle violates Schema"
            ) from error
        request = EvidenceMaterializationValidationRequest.from_dict(
            _object(candidate.get("request"), "persisted request")
        )
        if request.task_id != task_id:
            raise EvidenceMaterializationValidationError(
                "Materialization validation differs from current sources"
            )
        expected = self._compiler.compile(request)
        if (
            candidate != expected
            or candidate["materialization_validation_id"] != materialization_validation_id
        ):
            raise EvidenceMaterializationValidationError(
                "Materialization validation differs from current sources"
            )
        reference = _artifact_reference(
            root=self._root,
            path=target / _FILES["candidate"],
            artifact_type="evidence_completion_materialization_validation",
            content=candidate_content,
        )
        if (
            index["artifact_index_id"] != f"index_{materialization_validation_id}"
            or index["task_id"] != task_id
            or index["materialization_validation_id"] != materialization_validation_id
            or index["files"] != [reference]
            or index["credential_scan"]["status"] != "PASS"
            or index["credential_scan"]["rejected_field_names"] != sorted(SENSITIVE_FIELD_NAMES)
            or not all(
                isinstance(item, str) and item
                for item in index["credential_scan"]["configured_value_variables_scanned"]
            )
            or index["credential_scan"]["configured_value_variables_scanned"]
            != sorted(index["credential_scan"]["configured_value_variables_scanned"])
            or not set(
                index["credential_scan"]["configured_value_variables_scanned"]
            ).issubset(CREDENTIAL_VALUE_VARIABLES)
        ):
            raise EvidenceMaterializationValidationError(
                "Materialization validation Artifact index failed replay"
            )
        return {
            "status": "MATERIALIZATION_VALIDATION_CURRENT",
            "validation_candidate": candidate,
            "artifact": reference,
            "authority": {
                **closed_materialization_authority(),
                "can_persist_validation_candidate": False,
            },
        }

    def _bundle(self, task_id: str, validation_id: str) -> Path:
        if (
            not _TASK_ID.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
            or not _VALIDATION_ID.fullmatch(validation_id)
        ):
            raise EvidenceMaterializationValidationError(
                "Invalid materialization validation path identity"
            )
        target = (
            self._root / task_id / "evidence_completion_materialization_validations" / validation_id
        )
        try:
            _assert_no_symlink_components(target, root=self._root)
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidenceMaterializationValidationError(
                "Materialization validation path is unsafe"
            ) from error
        resolved = target.resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceMaterializationValidationError(
                "Materialization validation path escapes runs root"
            )
        return resolved


def closed_materialization_authority() -> dict[str, bool]:
    return {
        "can_create_materialization_authorization": False,
        "materialization_authorization_created": False,
        "can_materialize_work_node_completion": False,
        "work_node_completion_materialized": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "releases_dependents": False,
        "can_write_research_task_completion": False,
        "can_start_coordinator": False,
        "scientific_claim_truth_assessed": False,
    }


class _MaterializationLock:
    """Translate lock-acquisition failures without relabeling body errors."""

    def __init__(self, path: Path) -> None:
        self._lock = _CheckFileLock(path)

    def __enter__(self) -> None:
        try:
            self._lock.__enter__()
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidenceMaterializationValidationError(
                "Materialization-validation lock path is unsafe"
            ) from error

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._lock.__exit__(exc_type, exc, traceback)


def _validate_private_directory(path: Path, label: str) -> None:
    info = path.lstat()
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077:
        raise EvidenceMaterializationValidationError(f"{label} directory is unsafe")


def _validate_validation_bundle_layout(target: Path) -> None:
    task_root = target.parent.parent
    for path, label in (
        (task_root, "task"),
        (target.parent, "validation parent"),
        (target, "validation bundle"),
    ):
        try:
            _validate_private_directory(path, label)
        except OSError as error:
            raise EvidenceMaterializationValidationError(
                f"Materialization {label} directory is unsafe"
            ) from error
    try:
        entries = tuple(target.iterdir())
    except OSError as error:
        raise EvidenceMaterializationValidationError(
            "Cannot enumerate materialization validation"
        ) from error
    if frozenset(path.name for path in entries) != frozenset(_FILES.values()):
        raise EvidenceMaterializationValidationError(
            "Materialization validation has an unexpected file set"
        )
    for path in entries:
        try:
            info = path.lstat()
        except OSError as error:
            raise EvidenceMaterializationValidationError(
                "Materialization validation file is unsafe"
            ) from error
        if (
            stat.S_ISLNK(info.st_mode)
            or not stat.S_ISREG(info.st_mode)
            or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_nlink != 1
        ):
            raise EvidenceMaterializationValidationError(
                "Materialization validation file is unsafe"
            )


def _plan_request(plan: ResearchPlanGraph) -> EvidencePlanV5Request:
    authorization = plan.evidence_plan_authorization
    if not isinstance(authorization, Mapping):
        raise EvidenceMaterializationValidationError("Current Plan lacks Evidence authorization")
    request = authorization.get("persistence_request")
    if not isinstance(request, Mapping):
        raise EvidenceMaterializationValidationError("Current Plan lacks its persistence request")
    try:
        return EvidencePlanV5Request.from_dict(request)
    except EvidencePlanV5Error as error:
        raise EvidenceMaterializationValidationError(
            "Current Plan persistence request is invalid"
        ) from error


def _exact_work_node(plan: ResearchPlanGraph, work_node_id: str) -> WorkNode:
    matches = [node for node in plan.nodes if node.work_node_id == work_node_id]
    if len(matches) != 1:
        raise EvidenceMaterializationValidationError(
            "TARGET_WORK_NODE_NOT_FOUND: exact WorkNode is absent"
        )
    node = matches[0]
    if (
        node.work_node_kind != "EVIDENCE_TERMINAL_IMPORT"
        or node.analysis_attempt_allowed is not False
        or node.runtime_status != "NOT_MATERIALIZED"
        or node.runtime_action != "IMPORT_VERIFIED_EVIDENCE_COMPLETION"
        or node.completion_source_kind != "EVIDENCE_TERMINAL_IMPORT"
        or node.work_node_identity_sha256 is None
        or node.work_node_candidate_sha256 is None
        or node.work_unit_binding_id is None
        or node.work_unit_identity_sha256 is None
    ):
        raise EvidenceMaterializationValidationError(
            "TARGET_WORK_NODE_NOT_EVIDENCE_IMPORT: WorkNode boundary is invalid"
        )
    return node


def _candidate_node(candidate: Mapping[str, Any], node: WorkNode) -> dict[str, Any]:
    wrapped = candidate.get("nodes")
    if not isinstance(wrapped, list):
        raise EvidenceMaterializationValidationError("Current candidate nodes are invalid")
    matches: list[dict[str, Any]] = []
    for item in wrapped:
        if not isinstance(item, Mapping):
            continue
        work_candidate = item.get("work_node_candidate")
        if (
            isinstance(work_candidate, Mapping)
            and work_candidate.get("work_node_id") == node.work_node_id
        ):
            matches.append(dict(item))
    if len(matches) != 1:
        raise EvidenceMaterializationValidationError(
            "Current candidate does not contain the exact WorkNode"
        )
    work_candidate = _object(matches[0]["work_node_candidate"], "WorkNode candidate")
    if (
        work_candidate.get("work_node_candidate_sha256") != node.work_node_candidate_sha256
        or work_candidate.get("work_node_identity_sha256") != node.work_node_identity_sha256
        or work_candidate.get("work_unit_identity_sha256") != node.work_unit_identity_sha256
        or work_candidate.get("source_work_unit_binding") != node.source_work_unit_binding
    ):
        raise EvidenceMaterializationValidationError(
            "Current candidate WorkNode differs from persisted Plan"
        )
    return matches[0]


def _validate_exact_decision(
    *,
    request: EvidenceMaterializationValidationRequest,
    plan: ResearchPlanGraph,
    node: WorkNode,
    stage: EvidencePlanStage,
    wrapped_node: Mapping[str, Any],
    decision: Mapping[str, Any],
    check: Mapping[str, Any],
) -> None:
    decision_binding = _object(
        wrapped_node.get("decision_binding"),
        "candidate decision binding",
    )
    work_unit = _object(check.get("work_unit_binding_snapshot"), "Work Unit")
    if (
        decision.get("completion_import_researcher_decision_id")
        != request.completion_import_researcher_decision_id
        or decision_binding.get("completion_import_researcher_decision_id")
        != request.completion_import_researcher_decision_id
        or decision.get("action") != "APPROVE"
        or decision.get("researcher_decision_status") != "APPROVED"
        or decision.get("current_state_revalidated") is not True
        or decision.get("researcher_identity_assurance") != "SELF_DECLARED_UNVERIFIED"
        or decision.get("task_id") != plan.task_id
        or decision.get("stage") != stage.value
        or decision.get("capability_id") != node.capability_id
        or decision.get("capability_version") != node.capability_version
        or decision.get("work_unit_binding_id") != node.work_unit_binding_id
        or decision.get("work_unit_identity_sha256") != node.work_unit_identity_sha256
        or check.get("status") != "PASS"
        or check.get("source_terminal_deep_verified") is not True
        or check.get("work_unit_binding_id") != node.work_unit_binding_id
        or check.get("work_unit_identity_sha256") != node.work_unit_identity_sha256
        or work_unit != node.source_work_unit_binding
    ):
        raise EvidenceMaterializationValidationError(
            "Exact completion-import decision is not eligible for Plan binding"
        )


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceMaterializationValidationError(f"Invalid {label}")
    return dict(value)


def _load_validator(path: Path) -> Draft202012Validator:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        return Draft202012Validator(schema, format_checker=FormatChecker())
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise EvidenceMaterializationValidationError(
            "Materialization-validation Schema is missing or invalid"
        ) from error
