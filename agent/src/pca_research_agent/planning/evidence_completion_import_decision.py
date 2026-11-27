"""Immutable human decisions for current Evidence completion-import checks."""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import SENSITIVE_FIELD_NAMES
from pca_research_agent.planning.evidence_completion_import import (
    EvidenceCompletionImportCheckError,
    EvidenceCompletionImportCheckStore,
    _artifact_reference,
    _assert_no_symlink_components,
    _canonical_identity_bytes,
    _canonical_json_bytes,
    _CheckFileLock,
    _fsync_directory,
    _json_object,
    _mkdir_private_if_missing,
    _read_canonical_private_json,
    _reject_sensitive_fields,
    _scan_sensitive_content_for_write,
    _sha256,
    _write_private,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidencePlanStage,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CHECK_ID_PATTERN = re.compile(r"^completion_import_check_[0-9a-f]{16}$")
_DECISION_ID_PATTERN = re.compile(r"^completion_import_decision_[0-9a-f]{16}$")
_FINAL_FILENAMES = frozenset(
    {"completion_import_researcher_decision.json", "artifact_index.json"}
)
_ACTIONS = {
    "APPROVE": (
        "APPROVED",
        "RESEARCHER_APPROVED_EXACT_CHECK",
        "EVIDENCE_AWARE_COMPLETION_CONTRACT_NOT_IMPLEMENTED",
    ),
    "REJECT": (
        "REJECTED",
        "RESEARCHER_REJECTED_EXACT_CHECK",
        "NEW_CURRENT_CHECK_AND_RESEARCHER_DECISION_REQUIRED",
    ),
}
_RESERVED_AUTOMATION_IDENTITIES = frozenset(
    {"agent", "ai", "automation", "chatgpt", "claude", "codex", "gpt", "llm", "system"}
)


class EvidenceCompletionImportDecisionError(EvidenceCompletionImportCheckError):
    """Raised when an exact researcher decision cannot be trusted."""


def completion_import_denied_authority() -> dict[str, bool]:
    """Return the closed authority envelope for every v0 decision outcome."""

    return {
        "can_materialize_work_node_completion": False,
        "work_node_completion_materialized": False,
        "can_release_dependents": False,
        "releases_dependents": False,
        "can_write_research_task_completion": False,
        "can_start_coordinator": False,
        "scientific_claim_truth_assessed": False,
    }


class EvidenceCompletionImportDecisionStore:
    """Persist one immutable final researcher decision per exact current check."""

    _DECISION_SCHEMA = "evidence_completion_import_researcher_decision.schema.json"
    _INDEX_SCHEMA = "evidence_completion_import_decision_artifact_index.schema.json"

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schema_root = resource_root() / "schemas"
        self._check_store = EvidenceCompletionImportCheckStore(
            self._root,
            capability_registry=capability_registry,
        )

    def persist_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        reviewed_exact_deterministic_check: bool,
        reviewed_exact_candidate_and_work_unit_binding: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_scientific_truth_not_assessed: bool,
        confirms_no_completion_or_dependent_release: bool,
        decision_source: str = "EXPLICIT_RESEARCHER_INPUT",
    ) -> dict[str, Any]:
        try:
            return self._persist_current(
                request=request,
                stage=stage,
                completion_import_check_id=completion_import_check_id,
                action=action,
                researcher_id=researcher_id,
                decision_reason=decision_reason,
                reviewed_exact_deterministic_check=reviewed_exact_deterministic_check,
                reviewed_exact_candidate_and_work_unit_binding=(
                    reviewed_exact_candidate_and_work_unit_binding
                ),
                confirms_current_state_revalidation_required=(
                    confirms_current_state_revalidation_required
                ),
                confirms_scientific_truth_not_assessed=(
                    confirms_scientific_truth_not_assessed
                ),
                confirms_no_completion_or_dependent_release=(
                    confirms_no_completion_or_dependent_release
                ),
                decision_source=decision_source,
            )
        except EvidenceCompletionImportDecisionError:
            raise
        except EvidenceCompletionImportCheckError as error:
            raise EvidenceCompletionImportDecisionError(str(error)) from error

    def _persist_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        reviewed_exact_deterministic_check: bool,
        reviewed_exact_candidate_and_work_unit_binding: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_scientific_truth_not_assessed: bool,
        confirms_no_completion_or_dependent_release: bool,
        decision_source: str,
    ) -> dict[str, Any]:
        inputs = {
            "action": action,
            "researcher_id": researcher_id,
            "decision_reason": decision_reason,
            "reviewed_exact_deterministic_check": reviewed_exact_deterministic_check,
            "reviewed_exact_candidate_and_work_unit_binding": (
                reviewed_exact_candidate_and_work_unit_binding
            ),
            "confirms_current_state_revalidation_required": (
                confirms_current_state_revalidation_required
            ),
            "confirms_scientific_truth_not_assessed": (
                confirms_scientific_truth_not_assessed
            ),
            "confirms_no_completion_or_dependent_release": (
                confirms_no_completion_or_dependent_release
            ),
            "decision_source": decision_source,
        }
        # Preflight verifies both human input and authoritative Evidence before any write.
        self._build_current_decision(
            request=request,
            stage=stage,
            completion_import_check_id=completion_import_check_id,
            **inputs,
        )
        with _CheckFileLock(self._lock_path(request.task_id)):
            # Rerun current-state verification while holding the decision lock.
            decision = self._build_current_decision(
                request=request,
                stage=stage,
                completion_import_check_id=completion_import_check_id,
                **inputs,
            )
            decision_id = str(decision["completion_import_researcher_decision_id"])
            final_directory = self._bundle(request.task_id, completion_import_check_id)
            if final_directory.exists():
                existing = self._load_snapshot(
                    task_id=request.task_id,
                    completion_import_check_id=completion_import_check_id,
                )
                if existing["decision"] != decision:
                    raise EvidenceCompletionImportDecisionError(
                        "Exact completion-import check already has a different final decision"
                    )
                return existing

            decision_content = _canonical_json_bytes(decision)
            scanned_variables = _scan_sensitive_content_for_write(
                decision, decision_content
            )
            decision_path = (
                final_directory / "completion_import_researcher_decision.json"
            )
            decision_reference = _artifact_reference(
                root=self._root,
                path=decision_path,
                artifact_type="evidence_completion_import_researcher_decision",
                content=decision_content,
            )
            index = {
                "schema_version": "0.1.0",
                "artifact_index_id": f"index_{decision_id}",
                "task_id": request.task_id,
                "completion_import_check_id": completion_import_check_id,
                "completion_import_researcher_decision_id": decision_id,
                "created_at_utc": datetime.now(UTC).isoformat(),
                "credential_scan": {
                    "status": "PASS",
                    "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
                    "configured_value_variables_scanned": scanned_variables,
                },
                "files": [decision_reference],
            }
            self._validate_schema(index, self._INDEX_SCHEMA)
            _reject_sensitive_fields(index)
            index_content = _canonical_json_bytes(index)

            parent = final_directory.parent
            _mkdir_private_if_missing(parent)
            staging = Path(
                tempfile.mkdtemp(prefix=f".{completion_import_check_id}.", dir=parent)
            )
            os.chmod(staging, 0o700)
            try:
                _write_private(
                    staging / "completion_import_researcher_decision.json",
                    decision_content,
                )
                _write_private(staging / "artifact_index.json", index_content)
                _fsync_directory(staging)
                os.rename(staging, final_directory)
                _fsync_directory(parent)
            except OSError as error:
                if final_directory.exists():
                    existing = self._load_snapshot(
                        task_id=request.task_id,
                        completion_import_check_id=completion_import_check_id,
                    )
                    if existing["decision"] == decision:
                        return existing
                raise EvidenceCompletionImportDecisionError(
                    "Cannot atomically persist completion-import researcher decision"
                ) from error
            finally:
                if staging.exists():
                    shutil.rmtree(staging)

            return self.load_current(
                request=request,
                stage=stage,
                completion_import_check_id=completion_import_check_id,
            )

    def load_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_check_id: str,
    ) -> dict[str, Any]:
        try:
            check_bundle = self._check_store.load_current(
                request=request,
                stage=stage,
                check_id=completion_import_check_id,
            )
        except EvidenceCompletionImportCheckError as error:
            raise EvidenceCompletionImportDecisionError(
                "Cannot verify researcher decision against current Evidence state"
            ) from error
        try:
            bundle = self._load_snapshot(
                task_id=request.task_id,
                completion_import_check_id=completion_import_check_id,
            )
            stored = bundle["decision"]
            expected = _decision_payload(
                check_bundle=check_bundle,
                action=str(stored["action"]),
                researcher_id=str(stored["researcher_id"]),
                decision_reason=str(stored["decision_reason"]),
                reviewed_exact_deterministic_check=bool(
                    stored["reviewed_exact_deterministic_check"]
                ),
                reviewed_exact_candidate_and_work_unit_binding=bool(
                    stored["reviewed_exact_candidate_and_work_unit_binding"]
                ),
                confirms_current_state_revalidation_required=bool(
                    stored["confirms_current_state_revalidation_required"]
                ),
                confirms_scientific_truth_not_assessed=bool(
                    stored["confirms_scientific_truth_not_assessed"]
                ),
                confirms_no_completion_or_dependent_release=bool(
                    stored["confirms_no_completion_or_dependent_release"]
                ),
                decision_source=str(stored["decision_source"]),
            )
            if stored != expected:
                raise EvidenceCompletionImportDecisionError(
                    "Researcher decision no longer matches the exact current check"
                )
            return {
                **bundle,
                "completion_import_check": check_bundle["check"],
                "check_artifact": check_bundle["artifact"],
            }
        except EvidenceCompletionImportDecisionError:
            raise
        except EvidenceCompletionImportCheckError as error:
            raise EvidenceCompletionImportDecisionError(str(error)) from error

    def _load_snapshot(
        self,
        *,
        task_id: str,
        completion_import_check_id: str,
    ) -> dict[str, Any]:
        final_directory = self._bundle(task_id, completion_import_check_id)
        try:
            names = frozenset(item.name for item in final_directory.iterdir())
        except OSError as error:
            raise EvidenceCompletionImportDecisionError(
                "Cannot enumerate completion-import decision bundle"
            ) from error
        if names != _FINAL_FILENAMES:
            raise EvidenceCompletionImportDecisionError(
                "Completion-import decision bundle has an unexpected file set"
            )

        decision_path = final_directory / "completion_import_researcher_decision.json"
        index_path = final_directory / "artifact_index.json"
        decision, decision_content = _read_canonical_private_json(decision_path)
        index, _ = _read_canonical_private_json(index_path)
        self.validate_decision(decision)
        self._validate_schema(index, self._INDEX_SCHEMA)
        decision_id = str(decision["completion_import_researcher_decision_id"])
        if (
            decision["task_id"] != task_id
            or decision["completion_import_check_id"] != completion_import_check_id
            or index["task_id"] != task_id
            or index["completion_import_check_id"] != completion_import_check_id
            or index["completion_import_researcher_decision_id"] != decision_id
            or index["artifact_index_id"] != f"index_{decision_id}"
        ):
            raise EvidenceCompletionImportDecisionError(
                "Completion-import decision identity differs from its bundle path"
            )
        expected_reference = _artifact_reference(
            root=self._root,
            path=decision_path,
            artifact_type="evidence_completion_import_researcher_decision",
            content=decision_content,
        )
        if index["files"] != [expected_reference]:
            raise EvidenceCompletionImportDecisionError(
                "Completion-import decision Artifact index differs"
            )
        return {
            "decision": decision,
            "artifact": expected_reference,
            "artifact_index": index,
        }

    def _build_current_decision(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        reviewed_exact_deterministic_check: bool,
        reviewed_exact_candidate_and_work_unit_binding: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_scientific_truth_not_assessed: bool,
        confirms_no_completion_or_dependent_release: bool,
        decision_source: str,
    ) -> dict[str, Any]:
        normalized_action = _normalize_human_inputs(
            stage=stage,
            completion_import_check_id=completion_import_check_id,
            action=action,
            researcher_id=researcher_id,
            decision_reason=decision_reason,
            reviewed_exact_deterministic_check=reviewed_exact_deterministic_check,
            reviewed_exact_candidate_and_work_unit_binding=(
                reviewed_exact_candidate_and_work_unit_binding
            ),
            confirms_current_state_revalidation_required=(
                confirms_current_state_revalidation_required
            ),
            confirms_scientific_truth_not_assessed=(
                confirms_scientific_truth_not_assessed
            ),
            confirms_no_completion_or_dependent_release=(
                confirms_no_completion_or_dependent_release
            ),
            decision_source=decision_source,
        )
        try:
            check_bundle = self._check_store.load_current(
                request=request,
                stage=stage,
                check_id=completion_import_check_id,
            )
        except EvidenceCompletionImportCheckError as error:
            raise EvidenceCompletionImportDecisionError(
                "Cannot verify exact current completion-import check"
            ) from error
        check = _json_object(check_bundle["check"])
        if (
            check["status"] != "PASS"
            or check["deterministic_check_completed"] is not True
            or check["researcher_decision_status"] != "NOT_REQUESTED"
            or check["researcher_decision_gate_implemented"] is not True
            or check["can_request_researcher_decision"] is not True
        ):
            raise EvidenceCompletionImportDecisionError(
                "Exact deterministic check is not eligible for researcher decision"
            )
        decision = _decision_payload(
            check_bundle=check_bundle,
            action=normalized_action,
            researcher_id=researcher_id.strip(),
            decision_reason=decision_reason.strip(),
            reviewed_exact_deterministic_check=(reviewed_exact_deterministic_check),
            reviewed_exact_candidate_and_work_unit_binding=(
                reviewed_exact_candidate_and_work_unit_binding
            ),
            confirms_current_state_revalidation_required=(
                confirms_current_state_revalidation_required
            ),
            confirms_scientific_truth_not_assessed=(
                confirms_scientific_truth_not_assessed
            ),
            confirms_no_completion_or_dependent_release=(
                confirms_no_completion_or_dependent_release
            ),
            decision_source=decision_source,
        )
        self.validate_decision(decision)
        return decision

    def validate_decision(self, decision: Mapping[str, Any]) -> None:
        payload = _json_object(decision)
        self._validate_schema(payload, self._DECISION_SCHEMA)
        _validate_decision_semantics(payload)

    def _validate_schema(self, payload: Mapping[str, Any], schema_name: str) -> None:
        try:
            schema = json.loads((self._schema_root / schema_name).read_text(encoding="utf-8"))
            check_schema(schema)
            Draft202012Validator(
                schema,
                format_checker=FormatChecker(),
            ).validate(payload)
        except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
            raise EvidenceCompletionImportDecisionError(
                f"Completion-import decision failed schema validation: {schema_name}"
            ) from error

    def _bundle(self, task_id: str, completion_import_check_id: str) -> Path:
        _validate_path_identity(task_id, completion_import_check_id)
        candidate = (
            self._root
            / task_id
            / "completion_import_decisions"
            / completion_import_check_id
        )
        _assert_no_symlink_components(candidate, root=self._root)
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceCompletionImportDecisionError(
                "Completion-import decision path escapes runs root"
            )
        return resolved

    def _lock_path(self, task_id: str) -> Path:
        if (
            not _TASK_ID_PATTERN.fullmatch(task_id)
            or task_id in {".", ".."}
            or ".." in task_id
        ):
            raise EvidenceCompletionImportDecisionError(
                "Invalid completion-import decision task_id"
            )
        candidate = self._root / task_id / ".completion_import_decisions.lock"
        _assert_no_symlink_components(candidate, root=self._root)
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise EvidenceCompletionImportDecisionError(
                "Completion-import decision lock path escapes runs root"
            )
        return resolved


class EvidenceCompletionImportResearcherDecisionGate:
    """Record an explicit human decision without materializing any completion."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._store = EvidenceCompletionImportDecisionStore(
            runs_root,
            capability_registry=capability_registry,
        )

    def decide(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        reviewed_exact_deterministic_check: bool,
        reviewed_exact_candidate_and_work_unit_binding: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_scientific_truth_not_assessed: bool,
        confirms_no_completion_or_dependent_release: bool,
        decision_source: str = "EXPLICIT_RESEARCHER_INPUT",
    ) -> dict[str, Any]:
        bundle = self._store.persist_current(
            request=request,
            stage=stage,
            completion_import_check_id=completion_import_check_id,
            action=action,
            researcher_id=researcher_id,
            decision_reason=decision_reason,
            reviewed_exact_deterministic_check=reviewed_exact_deterministic_check,
            reviewed_exact_candidate_and_work_unit_binding=(
                reviewed_exact_candidate_and_work_unit_binding
            ),
            confirms_current_state_revalidation_required=(
                confirms_current_state_revalidation_required
            ),
            confirms_scientific_truth_not_assessed=(
                confirms_scientific_truth_not_assessed
            ),
            confirms_no_completion_or_dependent_release=(
                confirms_no_completion_or_dependent_release
            ),
            decision_source=decision_source,
        )
        decision = bundle["decision"]
        return {
            "status": decision["status"],
            "completion_import_researcher_decision": decision,
            "artifact": bundle["artifact"],
            "artifact_index": bundle["artifact_index"],
            "next_action": decision["next_stage"],
            "authority": decision["authority_constraints"],
        }

    def load_current(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        completion_import_check_id: str,
    ) -> dict[str, Any]:
        return self._store.load_current(
            request=request,
            stage=stage,
            completion_import_check_id=completion_import_check_id,
        )


def _normalize_human_inputs(
    *,
    stage: EvidencePlanStage,
    completion_import_check_id: str,
    action: str,
    researcher_id: str,
    decision_reason: str,
    reviewed_exact_deterministic_check: bool,
    reviewed_exact_candidate_and_work_unit_binding: bool,
    confirms_current_state_revalidation_required: bool,
    confirms_scientific_truth_not_assessed: bool,
    confirms_no_completion_or_dependent_release: bool,
    decision_source: str,
) -> str:
    if not isinstance(stage, EvidencePlanStage):
        raise EvidenceCompletionImportDecisionError(
            "Completion-import decision stage must be an EvidencePlanStage"
        )
    if not _CHECK_ID_PATTERN.fullmatch(completion_import_check_id):
        raise EvidenceCompletionImportDecisionError(
            "Invalid completion-import deterministic-check identity"
        )
    normalized_action = str(action).strip().upper()
    if normalized_action not in _ACTIONS:
        raise EvidenceCompletionImportDecisionError(
            "Completion-import researcher action must be APPROVE or REJECT"
        )
    if not isinstance(researcher_id, str) or not researcher_id.strip():
        raise EvidenceCompletionImportDecisionError("Researcher identity is required")
    normalized_identity = unicodedata.normalize("NFKC", researcher_id).casefold()
    identity_tokens = {
        token for token in re.split(r"[^a-z0-9]+", normalized_identity) if token
    }
    if identity_tokens & _RESERVED_AUTOMATION_IDENTITIES:
        raise EvidenceCompletionImportDecisionError(
            "Automated actor cannot be recorded as the researcher decision maker"
        )
    if not isinstance(decision_reason, str) or not decision_reason.strip():
        raise EvidenceCompletionImportDecisionError("Decision reason is required")
    if decision_source != "EXPLICIT_RESEARCHER_INPUT":
        raise EvidenceCompletionImportDecisionError(
            "v0 decision only accepts explicit researcher input provenance"
        )
    attestations = (
        reviewed_exact_deterministic_check,
        reviewed_exact_candidate_and_work_unit_binding,
        confirms_current_state_revalidation_required,
        confirms_scientific_truth_not_assessed,
        confirms_no_completion_or_dependent_release,
    )
    if not all(value is True for value in attestations):
        raise EvidenceCompletionImportDecisionError(
            "Researcher decision requires every exact-source and authority confirmation"
        )
    return normalized_action


def _decision_payload(
    *,
    check_bundle: Mapping[str, Any],
    action: str,
    researcher_id: str,
    decision_reason: str,
    reviewed_exact_deterministic_check: bool,
    reviewed_exact_candidate_and_work_unit_binding: bool,
    confirms_current_state_revalidation_required: bool,
    confirms_scientific_truth_not_assessed: bool,
    confirms_no_completion_or_dependent_release: bool,
    decision_source: str,
) -> dict[str, Any]:
    check = _json_object(check_bundle["check"])
    check_artifact = _json_object(check_bundle["artifact"])
    researcher_status, status, next_stage = _ACTIONS[action]
    identity = {
        "schema_version": "0.1.0",
        "task_id": check["task_id"],
        "research_question_graph_id": check["research_question_graph_id"],
        "research_question_node_id": check["research_question_node_id"],
        "stage": check["stage"],
        "capability_id": check["capability_id"],
        "capability_version": check["capability_version"],
        "completion_import_check_id": check["completion_import_check_id"],
        "check_identity_sha256": check["check_identity_sha256"],
        "check_artifact_sha256": check_artifact["sha256"],
        "completion_import_candidate_id": check["completion_import_candidate_id"],
        "candidate_sha256": check["candidate_sha256"],
        "work_unit_binding_id": check["work_unit_binding_id"],
        "work_unit_identity_sha256": check["work_unit_identity_sha256"],
        "action": action,
        "researcher_id": researcher_id,
        "researcher_role": "RESEARCHER_DECISION_MAKER",
        "researcher_identity_assurance": "SELF_DECLARED_UNVERIFIED",
        "decision_source": decision_source,
        "automated_decision": False,
        "decision_reason": decision_reason,
        "reviewed_exact_deterministic_check": reviewed_exact_deterministic_check,
        "reviewed_exact_candidate_and_work_unit_binding": (
            reviewed_exact_candidate_and_work_unit_binding
        ),
        "confirms_current_state_revalidation_required": (
            confirms_current_state_revalidation_required
        ),
        "confirms_scientific_truth_not_assessed": (
            confirms_scientific_truth_not_assessed
        ),
        "confirms_no_completion_or_dependent_release": (
            confirms_no_completion_or_dependent_release
        ),
        "current_state_revalidated": True,
        "researcher_decision_status": researcher_status,
        "status": status,
        "next_stage": next_stage,
        "authority_constraints": completion_import_denied_authority(),
    }
    decision_sha256 = _sha256(_canonical_identity_bytes(identity))
    return {
        "completion_import_researcher_decision_id": (
            f"completion_import_decision_{decision_sha256[:16]}"
        ),
        "decision_identity_sha256": decision_sha256,
        **identity,
    }


def _validate_decision_semantics(decision: Mapping[str, Any]) -> None:
    identity = dict(decision)
    decision_id = str(identity.pop("completion_import_researcher_decision_id"))
    decision_sha256 = str(identity.pop("decision_identity_sha256"))
    recalculated = _sha256(_canonical_identity_bytes(identity))
    if (
        recalculated != decision_sha256
        or decision_id != f"completion_import_decision_{recalculated[:16]}"
        or not _DECISION_ID_PATTERN.fullmatch(decision_id)
    ):
        raise EvidenceCompletionImportDecisionError(
            "Completion-import researcher decision identity does not recalculate"
        )
    researcher_status, status, next_stage = _ACTIONS[str(decision["action"])]
    if (
        decision["researcher_decision_status"] != researcher_status
        or decision["status"] != status
        or decision["next_stage"] != next_stage
        or decision["authority_constraints"] != completion_import_denied_authority()
    ):
        raise EvidenceCompletionImportDecisionError(
            "Completion-import researcher decision semantics differ"
        )


def _validate_path_identity(task_id: str, completion_import_check_id: str) -> None:
    if (
        not _TASK_ID_PATTERN.fullmatch(task_id)
        or task_id in {".", ".."}
        or ".." in task_id
        or not _CHECK_ID_PATTERN.fullmatch(completion_import_check_id)
    ):
        raise EvidenceCompletionImportDecisionError(
            "Invalid completion-import researcher decision path identity"
        )
