"""Researcher authority and two-leg release for managed claim formulation."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.evidence.managed_explicit_claim import (
    ManagedExplicitClaimEntryBundle,
    ManagedExplicitClaimError,
    validate_managed_explicit_claim_entry,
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

EXPLICIT_CLAIM_MODEL_STAGES = (
    "ExplicitClaimProposal",
    "ExplicitClaimFormulationReview",
)
EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS = (
    "reviewed_exact_question_node_and_record_count",
    "approves_proposal_title_abstract_pmid_disclosure",
    "approves_review_proposal_and_same_abstract_disclosure",
    "understands_formulation_does_not_assess_truth_quality_or_clinical_meaning",
    "understands_prior_relevance_permission_does_not_carry_over",
    "understands_executor_and_session_identity_are_self_asserted",
    "accepts_exact_contract_prompts_and_adapter_versions",
    "understands_no_automatic_claim_direction_or_claim_ledger_permission",
    "accepts_same_executor_distinct_session_minimum_if_allowlists_overlap",
)
EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION = (
    "confirms_both_release_legs_are_unconsumed_and_cancellation_is_final"
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENTRY_ID = re.compile(r"^explicit_claim_entry_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^explicit_claim_access_decision_[0-9a-f]{16}$")
_RELEASE_ID = re.compile(r"^explicit_claim_execution_release_[0-9a-f]{16}$")
_CANCELLATION_ID = re.compile(r"^explicit_claim_access_cancellation_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ExplicitClaimAccessError(ManagedExplicitClaimError):
    """Raised when model authority for claim formulation cannot be trusted."""


class ExplicitClaimModelAccessAction(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class ExplicitClaimAccessDecisionBundle:
    decision: dict[str, Any]
    decision_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ExplicitClaimExecutionReleaseBundle:
    release: dict[str, Any]
    release_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ExplicitClaimAccessCancellationBundle:
    cancellation: dict[str, Any]
    cancellation_artifact: dict[str, Any]


def build_explicit_claim_model_access_decision(
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    action: ExplicitClaimModelAccessAction | str,
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    model_plan: Mapping[str, Sequence[Mapping[str, Any]]],
    decided_at_utc: str,
) -> dict[str, Any]:
    try:
        normalized_action = ExplicitClaimModelAccessAction(action)
    except ValueError as error:
        raise ExplicitClaimAccessError(
            "Unsupported Explicit Claim model-access decision"
        ) from error
    entry = entry_bundle.entry
    validate_managed_explicit_claim_entry(entry)
    if (
        not entry["can_request_explicit_claim_model_access"]
        or entry["model_access_authorized"]
        or entry["claims_formulated"]
        or entry["can_execute_claim_direction"]
    ):
        raise ExplicitClaimAccessError("Explicit Claim entry is not eligible for access")
    researcher = _text(researcher_id, "researcher_id", 200)
    reason = _text(decision_reason, "decision_reason", 2000)
    _utc(decided_at_utc)
    positive = normalized_action is ExplicitClaimModelAccessAction.APPROVE
    normalized_confirmations = _confirmations(confirmations, positive=positive)
    normalized_plan = _model_plan(model_plan, require_executors=positive)
    plan_payload = {
        stage: [dict(item) for item in normalized_plan[stage]]
        for stage in EXPLICIT_CLAIM_MODEL_STAGES
    }
    proposal_ids = {
        item["executor_identity_sha256"] for item in plan_payload["ExplicitClaimProposal"]
    }
    review_ids = {
        item["executor_identity_sha256"] for item in plan_payload["ExplicitClaimFormulationReview"]
    }
    overlap = sorted(proposal_ids & review_ids)
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
        "explicit_claim_entry_artifact": entry_bundle.entry_artifact,
        "inner_explicit_claim_workflow_id": entry["inner_explicit_claim_workflow_id"],
        "research_question_node_id": entry["research_question_node_id"],
        "research_question_node_sha256": entry["research_question_node_sha256"],
        "ordered_record_sha256": entry["ordered_record_sha256"],
        "record_count": entry["record_count"],
        "managed_contract_sha256": entry["managed_contract_sha256"],
        "proposal_prompt_version": entry["managed_contract"]["proposal_prompt_version"],
        "review_prompt_version": entry["managed_contract"]["review_prompt_version"],
        "action": normalized_action.value,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": reason,
        "confirmations": normalized_confirmations,
        "model_plan": plan_payload,
        "model_plan_sha256": _sha(plan_payload),
        "allowlist_overlap_executor_sha256": overlap,
        "independent_review_minimum": "DISTINCT_SESSION_SELF_ASSERTED",
        "runtime_verifiable_model_identity": False,
    }
    decision_id = f"explicit_claim_access_decision_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_access_decision_id": decision_id,
        **identity,
        "decided_at_utc": decided_at_utc,
    }
    decision = {**body, "decision_sha256": _sha(body)}
    validate_explicit_claim_model_access_decision(decision, entry_bundle=entry_bundle)
    return decision


def validate_explicit_claim_model_access_decision(
    decision: Mapping[str, Any],
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
) -> None:
    value = dict(decision)
    _validate_schema(value, "explicit_claim_model_access_decision.schema.json")
    required = {
        "schema_version",
        "explicit_claim_access_decision_id",
        "decision_sha256",
        "task_id",
        "control_session_id",
        "explicit_claim_entry_id",
        "explicit_claim_entry_artifact",
        "inner_explicit_claim_workflow_id",
        "research_question_node_id",
        "research_question_node_sha256",
        "ordered_record_sha256",
        "record_count",
        "managed_contract_sha256",
        "proposal_prompt_version",
        "review_prompt_version",
        "action",
        "researcher_id",
        "researcher_assurance",
        "decision_reason",
        "confirmations",
        "model_plan",
        "model_plan_sha256",
        "allowlist_overlap_executor_sha256",
        "independent_review_minimum",
        "runtime_verifiable_model_identity",
        "decided_at_utc",
    }
    if set(value) != required:
        raise ExplicitClaimAccessError("Explicit Claim access fields drifted")
    body = dict(value)
    digest = str(body.pop("decision_sha256"))
    identity = dict(body)
    identity.pop("schema_version")
    decision_id = str(identity.pop("explicit_claim_access_decision_id"))
    identity.pop("decided_at_utc")
    entry = entry_bundle.entry
    if (
        value["schema_version"] != "0.1.0"
        or not _DECISION_ID.fullmatch(decision_id)
        or decision_id != f"explicit_claim_access_decision_{_sha(identity)[:16]}"
        or digest != _sha(body)
        or value["explicit_claim_entry_id"] != entry["explicit_claim_entry_id"]
        or value["explicit_claim_entry_artifact"] != entry_bundle.entry_artifact
        or value["managed_contract_sha256"] != entry["managed_contract_sha256"]
        or value["ordered_record_sha256"] != entry["ordered_record_sha256"]
        or value["record_count"] != entry["record_count"]
    ):
        raise ExplicitClaimAccessError("Explicit Claim access identity drifted")
    positive = value["action"] == "APPROVE"
    if value["action"] not in {"APPROVE", "REJECT"}:
        raise ExplicitClaimAccessError("Explicit Claim access action is invalid")
    _confirmations(value["confirmations"], positive=positive)
    normalized = _model_plan(value["model_plan"], require_executors=positive)
    plan_payload = {
        stage: [dict(item) for item in normalized[stage]] for stage in EXPLICIT_CLAIM_MODEL_STAGES
    }
    proposal_ids = {
        item["executor_identity_sha256"] for item in plan_payload["ExplicitClaimProposal"]
    }
    review_ids = {
        item["executor_identity_sha256"] for item in plan_payload["ExplicitClaimFormulationReview"]
    }
    if (
        value["model_plan"] != plan_payload
        or value["model_plan_sha256"] != _sha(plan_payload)
        or value["allowlist_overlap_executor_sha256"] != sorted(proposal_ids & review_ids)
        or value["independent_review_minimum"] != "DISTINCT_SESSION_SELF_ASSERTED"
        or value["runtime_verifiable_model_identity"] is not False
    ):
        raise ExplicitClaimAccessError("Explicit Claim model plan drifted")


def build_explicit_claim_execution_release(
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    decision_bundle: ExplicitClaimAccessDecisionBundle,
    source_control_revision: int,
    source_control_event_sha256: str,
) -> dict[str, Any]:
    decision = decision_bundle.decision
    validate_explicit_claim_model_access_decision(decision, entry_bundle=entry_bundle)
    if decision["action"] != "APPROVE":
        raise ExplicitClaimAccessError("Rejected access cannot receive a release")
    if source_control_revision < 1 or not _SHA256.fullmatch(source_control_event_sha256):
        raise ExplicitClaimAccessError("Explicit Claim release control source is invalid")
    entry = entry_bundle.entry
    stage_legs = {
        "ExplicitClaimProposal": {
            "prompt_version": decision["proposal_prompt_version"],
            "allowed_executor_identity_sha256": [
                item["executor_identity_sha256"]
                for item in decision["model_plan"]["ExplicitClaimProposal"]
            ],
            "single_use": True,
            "proposal_artifact_binding_required": False,
        },
        "ExplicitClaimFormulationReview": {
            "prompt_version": decision["review_prompt_version"],
            "allowed_executor_identity_sha256": [
                item["executor_identity_sha256"]
                for item in decision["model_plan"]["ExplicitClaimFormulationReview"]
            ],
            "single_use": True,
            "proposal_artifact_binding_required": True,
        },
    }
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "source_control_revision": source_control_revision,
        "source_control_event_sha256": source_control_event_sha256,
        "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
        "explicit_claim_entry_artifact": entry_bundle.entry_artifact,
        "explicit_claim_access_decision_id": decision["explicit_claim_access_decision_id"],
        "explicit_claim_access_decision_artifact": (decision_bundle.decision_artifact),
        "inner_explicit_claim_workflow_id": entry["inner_explicit_claim_workflow_id"],
        "research_question_node_id": entry["research_question_node_id"],
        "research_question_node_sha256": entry["research_question_node_sha256"],
        "ordered_record_sha256": entry["ordered_record_sha256"],
        "managed_contract_sha256": entry["managed_contract_sha256"],
        "model_plan_sha256": decision["model_plan_sha256"],
        "stage_sequence": [
            "ExplicitClaimProposal",
            "LocalDeterministicCheck",
            "ExplicitClaimFormulationReview",
        ],
        "stage_legs": stage_legs,
        "release_is_two_leg": True,
        "each_leg_single_use": True,
        "review_leg_requires_exact_proposal_artifact": True,
        "runtime_verifiable_model_identity": False,
        "release_status": "READY_FOR_EXPLICIT_CLAIM_PROPOSAL",
    }
    release_id = f"explicit_claim_execution_release_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_execution_release_id": release_id,
        **identity,
    }
    release = {**body, "explicit_claim_execution_release_sha256": _sha(body)}
    validate_explicit_claim_execution_release(
        release,
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
    )
    return release


def validate_explicit_claim_execution_release(
    release: Mapping[str, Any],
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    decision_bundle: ExplicitClaimAccessDecisionBundle,
) -> None:
    value = dict(release)
    _validate_schema(value, "explicit_claim_execution_release.schema.json")
    required = {
        "schema_version",
        "explicit_claim_execution_release_id",
        "explicit_claim_execution_release_sha256",
        "task_id",
        "control_session_id",
        "source_control_revision",
        "source_control_event_sha256",
        "explicit_claim_entry_id",
        "explicit_claim_entry_artifact",
        "explicit_claim_access_decision_id",
        "explicit_claim_access_decision_artifact",
        "inner_explicit_claim_workflow_id",
        "research_question_node_id",
        "research_question_node_sha256",
        "ordered_record_sha256",
        "managed_contract_sha256",
        "model_plan_sha256",
        "stage_sequence",
        "stage_legs",
        "release_is_two_leg",
        "each_leg_single_use",
        "review_leg_requires_exact_proposal_artifact",
        "runtime_verifiable_model_identity",
        "release_status",
    }
    if set(value) != required:
        raise ExplicitClaimAccessError("Explicit Claim release fields drifted")
    body = dict(value)
    digest = str(body.pop("explicit_claim_execution_release_sha256"))
    identity = dict(body)
    identity.pop("schema_version")
    release_id = str(identity.pop("explicit_claim_execution_release_id"))
    entry = entry_bundle.entry
    decision = decision_bundle.decision
    if (
        value["schema_version"] != "0.1.0"
        or not _RELEASE_ID.fullmatch(release_id)
        or release_id != f"explicit_claim_execution_release_{_sha(identity)[:16]}"
        or digest != _sha(body)
        or decision["action"] != "APPROVE"
        or value["explicit_claim_entry_id"] != entry["explicit_claim_entry_id"]
        or value["explicit_claim_entry_artifact"] != entry_bundle.entry_artifact
        or value["explicit_claim_access_decision_id"]
        != decision["explicit_claim_access_decision_id"]
        or value["explicit_claim_access_decision_artifact"] != decision_bundle.decision_artifact
        or value["release_is_two_leg"] is not True
        or value["each_leg_single_use"] is not True
        or value["review_leg_requires_exact_proposal_artifact"] is not True
        or value["runtime_verifiable_model_identity"] is not False
        or value["release_status"] != "READY_FOR_EXPLICIT_CLAIM_PROPOSAL"
    ):
        raise ExplicitClaimAccessError("Explicit Claim release identity drifted")
    if set(value["stage_legs"]) != set(EXPLICIT_CLAIM_MODEL_STAGES):
        raise ExplicitClaimAccessError("Explicit Claim release legs drifted")


def build_explicit_claim_model_access_cancellation(
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    decision_bundle: ExplicitClaimAccessDecisionBundle,
    release_bundle: ExplicitClaimExecutionReleaseBundle,
    researcher_id: str,
    cancellation_reason: str,
    confirmation: Mapping[str, bool],
    cancelled_at_utc: str,
) -> dict[str, Any]:
    """Build a final cancellation while both release legs remain unconsumed."""

    validate_explicit_claim_execution_release(
        release_bundle.release,
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
    )
    if set(confirmation) != {EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION} or (
        confirmation.get(EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION) is not True
    ):
        raise ExplicitClaimAccessError(
            "Explicit Claim cancellation requires the exact final confirmation"
        )
    _utc(cancelled_at_utc)
    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
        "inner_explicit_claim_workflow_id": entry["inner_explicit_claim_workflow_id"],
        "explicit_claim_access_decision_id": decision["explicit_claim_access_decision_id"],
        "explicit_claim_execution_release_id": release["explicit_claim_execution_release_id"],
        "explicit_claim_execution_release_sha256": release[
            "explicit_claim_execution_release_sha256"
        ],
        "explicit_claim_execution_release_artifact": release_bundle.release_artifact,
        "researcher_id": _text(researcher_id, "researcher_id", 200),
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "cancellation_reason": _text(cancellation_reason, "cancellation_reason", 2000),
        "confirmation": {
            EXPLICIT_CLAIM_ACCESS_CANCELLATION_CONFIRMATION: True,
        },
        "both_release_legs_unconsumed": True,
        "cancellation_is_final": True,
    }
    cancellation_id = f"explicit_claim_access_cancellation_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_access_cancellation_id": cancellation_id,
        **identity,
        "cancelled_at_utc": cancelled_at_utc,
    }
    return {**body, "cancellation_sha256": _sha(body)}


def validate_explicit_claim_model_access_cancellation(
    cancellation: Mapping[str, Any],
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    decision_bundle: ExplicitClaimAccessDecisionBundle,
    release_bundle: ExplicitClaimExecutionReleaseBundle,
) -> None:
    value = dict(cancellation)
    _validate_schema(value, "explicit_claim_model_access_cancellation.schema.json")
    rebuilt = build_explicit_claim_model_access_cancellation(
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
        release_bundle=release_bundle,
        researcher_id=str(value.get("researcher_id", "")),
        cancellation_reason=str(value.get("cancellation_reason", "")),
        confirmation=dict(value.get("confirmation", {})),
        cancelled_at_utc=str(value.get("cancelled_at_utc", "")),
    )
    if value != rebuilt:
        raise ExplicitClaimAccessError("Explicit Claim cancellation identity drifted")


class ExplicitClaimAccessStore:
    """Persist exact decisions, two-leg releases, and optional cancellations."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_decision(
        self,
        *,
        entry_bundle: ManagedExplicitClaimEntryBundle,
        decision: Mapping[str, Any],
    ) -> ExplicitClaimAccessDecisionBundle:
        validate_explicit_claim_model_access_decision(decision, entry_bundle=entry_bundle)
        path = self._decision_path(
            str(decision["task_id"]), str(decision["explicit_claim_entry_id"])
        )
        artifact = self._persist(
            path=path,
            payload=decision,
            artifact_type="explicit_claim_model_access_decision",
        )
        return ExplicitClaimAccessDecisionBundle(dict(decision), artifact)

    def load_decision(
        self, *, entry_bundle: ManagedExplicitClaimEntryBundle
    ) -> ExplicitClaimAccessDecisionBundle:
        entry = entry_bundle.entry
        path = self._decision_path(str(entry["task_id"]), str(entry["explicit_claim_entry_id"]))
        payload, content = _read(path)
        validate_explicit_claim_model_access_decision(payload, entry_bundle=entry_bundle)
        return ExplicitClaimAccessDecisionBundle(
            payload,
            artifact_reference(
                artifact_type="explicit_claim_model_access_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_release(
        self,
        *,
        entry_bundle: ManagedExplicitClaimEntryBundle,
        decision_bundle: ExplicitClaimAccessDecisionBundle,
        release: Mapping[str, Any],
    ) -> ExplicitClaimExecutionReleaseBundle:
        validate_explicit_claim_execution_release(
            release,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
        )
        path = self._release_path(
            str(release["task_id"]),
            str(release["explicit_claim_execution_release_id"]),
        )
        artifact = self._persist(
            path=path,
            payload=release,
            artifact_type="explicit_claim_execution_release",
        )
        return ExplicitClaimExecutionReleaseBundle(dict(release), artifact)

    def load_release(
        self,
        *,
        entry_bundle: ManagedExplicitClaimEntryBundle,
        decision_bundle: ExplicitClaimAccessDecisionBundle,
        release_id: str,
    ) -> ExplicitClaimExecutionReleaseBundle:
        path = self._release_path(str(entry_bundle.entry["task_id"]), release_id)
        payload, content = _read(path)
        validate_explicit_claim_execution_release(
            payload,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
        )
        return ExplicitClaimExecutionReleaseBundle(
            payload,
            artifact_reference(
                artifact_type="explicit_claim_execution_release",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_cancellation(
        self,
        *,
        entry_bundle: ManagedExplicitClaimEntryBundle,
        decision_bundle: ExplicitClaimAccessDecisionBundle,
        release_bundle: ExplicitClaimExecutionReleaseBundle,
        cancellation: Mapping[str, Any],
    ) -> ExplicitClaimAccessCancellationBundle:
        validate_explicit_claim_model_access_cancellation(
            cancellation,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
            release_bundle=release_bundle,
        )
        path = self._cancellation_path(
            str(cancellation["task_id"]),
            str(cancellation["explicit_claim_execution_release_id"]),
        )
        artifact = self._persist(
            path=path,
            payload=cancellation,
            artifact_type="explicit_claim_model_access_cancellation",
        )
        return ExplicitClaimAccessCancellationBundle(dict(cancellation), artifact)

    def load_cancellation(
        self,
        *,
        entry_bundle: ManagedExplicitClaimEntryBundle,
        decision_bundle: ExplicitClaimAccessDecisionBundle,
        release_bundle: ExplicitClaimExecutionReleaseBundle,
    ) -> ExplicitClaimAccessCancellationBundle:
        release = release_bundle.release
        path = self._cancellation_path(
            str(release["task_id"]),
            str(release["explicit_claim_execution_release_id"]),
        )
        payload, content = _read(path)
        validate_explicit_claim_model_access_cancellation(
            payload,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
            release_bundle=release_bundle,
        )
        return ExplicitClaimAccessCancellationBundle(
            payload,
            artifact_reference(
                artifact_type="explicit_claim_model_access_cancellation",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _persist(
        self,
        *,
        path: Path,
        payload: Mapping[str, Any],
        artifact_type: str,
    ) -> dict[str, Any]:
        content = _canonical(payload)
        _reject_sensitive(content)
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ExplicitClaimAccessError,
            invalid_directory_message="Explicit Claim access Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=ExplicitClaimAccessError,
            invalid_lock_message="Explicit Claim access Store lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(payload) or stored_content != content:
                    raise ExplicitClaimAccessError("Explicit Claim access ID collided")
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )

    def _decision_path(self, task_id: str, entry_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _ENTRY_ID.fullmatch(entry_id):
            raise ExplicitClaimAccessError("Explicit Claim decision path is invalid")
        return (
            self._root
            / task_id
            / "explicit_claim"
            / "access_decisions"
            / entry_id
            / "explicit_claim_model_access_decision.json"
        )

    def _release_path(self, task_id: str, release_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _RELEASE_ID.fullmatch(release_id):
            raise ExplicitClaimAccessError("Explicit Claim release path is invalid")
        return (
            self._root
            / task_id
            / "explicit_claim"
            / "execution_releases"
            / release_id
            / "explicit_claim_execution_release.json"
        )

    def _cancellation_path(self, task_id: str, release_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _RELEASE_ID.fullmatch(release_id):
            raise ExplicitClaimAccessError("Explicit Claim cancellation path is invalid")
        return (
            self._root
            / task_id
            / "explicit_claim"
            / "access_cancellations"
            / release_id
            / "explicit_claim_model_access_cancellation.json"
        )


def _model_plan(
    value: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    require_executors: bool,
) -> dict[str, list[dict[str, str]]]:
    if set(value) != set(EXPLICIT_CLAIM_MODEL_STAGES):
        raise ExplicitClaimAccessError("Explicit Claim model plan stages drifted")
    result: dict[str, list[dict[str, str]]] = {}
    for stage in EXPLICIT_CLAIM_MODEL_STAGES:
        raw = value[stage]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ExplicitClaimAccessError("Explicit Claim executor allowlist is invalid")
        if require_executors and not 1 <= len(raw) <= 8:
            raise ExplicitClaimAccessError("Explicit Claim stages require 1-8 allowed executors")
        if not require_executors and len(raw) != 0:
            raise ExplicitClaimAccessError("Rejected access cannot retain executors")
        normalized: list[dict[str, str]] = []
        for item in raw:
            if set(item) not in (
                {"model_provider_label", "model_name_label", "host_client_label"},
                {
                    "model_provider_label",
                    "model_name_label",
                    "host_client_label",
                    "executor_identity_sha256",
                },
            ):
                raise ExplicitClaimAccessError("Explicit Claim executor fields drifted")
            labels = {
                key: _text(str(item[key]), key, 160)
                for key in (
                    "model_provider_label",
                    "model_name_label",
                    "host_client_label",
                )
            }
            identity = model_executor_identity(**labels)
            if item.get("executor_identity_sha256", identity) != identity:
                raise ExplicitClaimAccessError("Explicit Claim executor identity drifted")
            normalized.append({**labels, "executor_identity_sha256": identity})
        if len({item["executor_identity_sha256"] for item in normalized}) != len(normalized):
            raise ExplicitClaimAccessError("Explicit Claim allowlist has duplicates")
        result[stage] = normalized
    return result


def _confirmations(value: Mapping[str, bool], *, positive: bool) -> dict[str, bool]:
    if set(value) != set(EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS) or any(
        item is not positive for item in value.values()
    ):
        raise ExplicitClaimAccessError("Explicit Claim access requires every exact confirmation")
    return {key: positive for key in EXPLICIT_CLAIM_MODEL_ACCESS_CONFIRMATIONS}


def _text(value: str, field: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > limit:
        raise ExplicitClaimAccessError(f"{field} must contain 1-{limit} characters")
    return normalized


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ExplicitClaimAccessError("Timestamp must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ExplicitClaimAccessError("Timestamp must include an offset")


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    content = path.read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ExplicitClaimAccessError("Explicit Claim access JSON is invalid") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ExplicitClaimAccessError("Explicit Claim access JSON is not canonical")
    return payload, content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ExplicitClaimAccessError,
        error_message="Explicit Claim access JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    if isinstance(payload, Mapping):
        content = _canonical(payload)
    else:
        content = (
            json.dumps(
                payload,
                allow_nan=False,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
            + b"\n"
        )
    return hashlib.sha256(content).hexdigest()


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ExplicitClaimAccessError,
        invalid_json_message="Explicit Claim access JSON is invalid",
        sensitive_field_message="Explicit Claim access contains a credential",
        nesting_message="Explicit Claim access nesting is unsafe",
    )


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ExplicitClaimAccessError("Explicit Claim access failed schema validation") from error
