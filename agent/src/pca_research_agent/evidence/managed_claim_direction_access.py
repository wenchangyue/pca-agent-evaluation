"""Researcher authority and bounded two-leg release for managed Claim Direction."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_CEILING, Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.model_handoff import model_executor_identity
from pca_research_agent.evidence.managed_claim_direction import (
    ManagedClaimDirectionEntryBundle,
    ManagedClaimDirectionError,
    validate_managed_claim_direction_entry,
)
from pca_research_agent.evidence.managed_claim_direction_batch_contract import (
    OUTPUT_FIXTURE_VERSION,
    PROPOSAL_OUTPUT_SCHEMA_VERSION,
    REVIEW_OUTPUT_SCHEMA_VERSION,
    TOKENIZER_ID,
    TOKENIZER_VERSION,
    build_claim_direction_batch_capacity_projection,
    load_managed_claim_direction_contexts,
    tokenizer_descriptor,
)
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    CLAUDE_CODE_HOST_RUNTIME_PROFILE_ID,
    ClaimDirectionHostRuntimeError,
    validate_claude_code_host_runtime_profile,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.model_budget import calculated_token_cost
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

CLAIM_DIRECTION_MODEL_STAGES = (
    "ClaimDirectionBatchProposal",
    "ClaimDirectionBatchReview",
)
CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS = (
    "reviewed_exact_claims_records_and_pair_count",
    "approves_proposal_claim_title_abstract_pmid_disclosure",
    "approves_review_proposal_and_same_abstract_disclosure",
    "understands_batch_conditioning_differs_from_per_claim_conditioning",
    "understands_cross_claim_anchoring_order_and_tail_degradation_risk",
    "understands_each_stage_allows_at_most_two_strictly_serial_attempts",
    "accepts_version_locked_tokenizer_and_numeric_cost_envelope",
    "understands_attempt_exhaustion_causes_a_hard_block",
    "understands_direction_does_not_assess_truth_quality_causality_or_clinical_meaning",
    "understands_prior_model_permission_does_not_carry_over",
    "understands_executor_and_session_identity_are_self_asserted",
    "accepts_exact_contract_prompt_schema_fixture_and_adapter_versions",
    "understands_no_automatic_appraisal_claim_ledger_or_report_permission",
)
CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS = (
    "accepts_subscription_host_budget_is_not_a_hard_pre_request_cap",
    "accepts_subscription_billing_may_differ_from_reported_api_equivalent",
    "approves_one_underlying_call_and_no_undeclared_auxiliary_models_per_attempt",
)
CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION = "0.1.0"
CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION = (
    "confirms_no_claim_direction_attempt_has_started_and_cancellation_is_final"
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENTRY_ID = re.compile(r"^claim_direction_entry_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^claim_direction_access_decision_[0-9a-f]{16}$")
_RELEASE_ID = re.compile(r"^claim_direction_execution_release_[0-9a-f]{16}$")
_CANCELLATION_ID = re.compile(r"^claim_direction_access_cancellation_[0-9a-f]{16}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_ATTEMPTS = 2


class ClaimDirectionAccessError(ManagedClaimDirectionError):
    """Raised when M4k model authority or its budget cannot be trusted."""


class ClaimDirectionModelAccessAction(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class ClaimDirectionAccessDecisionBundle:
    decision: dict[str, Any]
    decision_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ClaimDirectionExecutionReleaseBundle:
    release: dict[str, Any]
    release_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ClaimDirectionAccessCancellationBundle:
    cancellation: dict[str, Any]
    cancellation_artifact: dict[str, Any]


def build_claim_direction_model_access_decision(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    capacity_projection: Mapping[str, Any],
    action: ClaimDirectionModelAccessAction | str,
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    model_plan: Mapping[str, Sequence[Mapping[str, Any]]],
    decided_at_utc: str,
    host_runtime_contract_version: str | None = None,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Build one exact M4k disclosure and bounded-cost decision."""

    try:
        normalized_action = ClaimDirectionModelAccessAction(action)
    except ValueError as error:
        raise ClaimDirectionAccessError(
            "Unsupported Claim Direction model-access decision"
        ) from error
    entry = entry_bundle.entry
    validate_managed_claim_direction_entry(entry)
    _validate_capacity_projection(capacity_projection, entry=entry)
    if (
        not entry["can_request_claim_direction_model_access"]
        or entry["model_access_authorized"]
        or entry["claim_direction_executed"]
        or entry["can_enter_claim_ledger"]
    ):
        raise ClaimDirectionAccessError("Claim Direction entry is not eligible for access")
    _utc(decided_at_utc)
    positive = normalized_action is ClaimDirectionModelAccessAction.APPROVE
    if host_runtime_contract_version not in {
        None,
        CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION,
    }:
        raise ClaimDirectionAccessError(
            "Claim Direction Host runtime contract version is unsupported"
        )
    require_runtime_profiles = (
        host_runtime_contract_version == CLAIM_DIRECTION_HOST_RUNTIME_CONTRACT_VERSION
    )
    normalized_plan = _model_plan(
        model_plan,
        capacity_projection=capacity_projection,
        require_executors=positive,
        require_runtime_profiles=require_runtime_profiles and positive,
    )
    required_confirmations = CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS + (
        CLAIM_DIRECTION_SUBSCRIPTION_HOST_CONFIRMATIONS if require_runtime_profiles else ()
    )
    normalized_confirmations = _confirmations(
        confirmations,
        positive=positive,
        required_confirmations=required_confirmations,
    )
    plan_payload = {
        stage: [dict(item) for item in normalized_plan[stage]]
        for stage in CLAIM_DIRECTION_MODEL_STAGES
    }
    proposal_ids = {
        item["executor_identity_sha256"] for item in plan_payload["ClaimDirectionBatchProposal"]
    }
    review_ids = {
        item["executor_identity_sha256"] for item in plan_payload["ClaimDirectionBatchReview"]
    }
    total_ceiling = _release_cost_ceiling(plan_payload) if positive else 0.0
    runtime_identity = (
        {
            "host_runtime_contract_version": host_runtime_contract_version,
            "subscription_host_soft_budget_acknowledged": True,
            "hard_pre_request_cost_cap_required": False,
        }
        if require_runtime_profiles
        else {}
    )
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "claim_direction_entry_artifact": entry_bundle.entry_artifact,
        "batch_digest": entry["batch_digest"],
        "inner_direction_workflow_ids": list(entry["inner_direction_workflow_ids"]),
        "ordered_record_sha256": entry["ordered_record_sha256"],
        "claim_count": entry["claim_count"],
        "record_count": entry["record_count"],
        "pair_count": entry["pair_count"],
        "total_abstract_characters": entry["total_abstract_characters"],
        "max_abstract_characters": entry["max_abstract_characters"],
        "claims": [
            {
                "claim_ordinal": item["claim_ordinal"],
                "claim_id": item["claim_id"],
                "target_claim": item["target_claim"],
                "scope_statement": item["scope_statement"],
            }
            for item in entry["claims"]
        ],
        "records": [
            {
                "record_position": item["record_position"],
                "pmid": item["pmid"],
            }
            for item in entry["records"]
        ],
        "managed_contract_sha256": entry["managed_contract_sha256"],
        "proposal_prompt_version": entry["batch_proposal_prompt_version"],
        "review_prompt_version": entry["batch_review_prompt_version"],
        "proposal_output_schema_version": PROPOSAL_OUTPUT_SCHEMA_VERSION,
        "review_output_schema_version": REVIEW_OUTPUT_SCHEMA_VERSION,
        "output_fixture_version": OUTPUT_FIXTURE_VERSION,
        "capacity_projection": dict(capacity_projection),
        "capacity_projection_sha256": capacity_projection["capacity_projection_sha256"],
        "direction_semantics": _direction_semantics(),
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "stage_attempt_envelope": {
            "estimated_attempts_per_stage": 1,
            "maximum_attempts_per_stage": _MAX_ATTEMPTS,
            "strictly_serial": True,
            "automatic_sharding_allowed": False,
            "automatic_claim_reduction_allowed": False,
        },
        "action": normalized_action.value,
        "researcher_id": _text(researcher_id, "researcher_id", 200),
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": _text(decision_reason, "decision_reason", 2000),
        "confirmations": normalized_confirmations,
        **runtime_identity,
        "model_plan": plan_payload,
        "model_plan_sha256": _sha(plan_payload),
        "allowlist_overlap_executor_sha256": sorted(proposal_ids & review_ids),
        "total_release_cost_usd_ceiling": total_ceiling,
        "independent_review_minimum": "DISTINCT_SESSION_SELF_ASSERTED",
        "runtime_verifiable_model_identity": False,
        "direction_is_truth_assessment": False,
        "can_execute_evidence_appraisal": False,
        "can_enter_claim_ledger": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
        "report_conclusion_authorized": False,
    }
    decision_id = f"claim_direction_access_decision_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_access_decision_id": decision_id,
        **identity,
        "decided_at_utc": decided_at_utc,
    }
    decision = {**body, "decision_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_model_access_decision(
            decision,
            entry_bundle=entry_bundle,
            capacity_projection=capacity_projection,
        )
    return decision


def validate_claim_direction_model_access_decision(
    decision: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    capacity_projection: Mapping[str, Any],
) -> None:
    value = dict(decision)
    _validate_schema(value, "claim_direction_model_access_decision.schema.json")
    _validate_capacity_projection(capacity_projection, entry=entry_bundle.entry)
    rebuilt = build_claim_direction_model_access_decision(
        entry_bundle=entry_bundle,
        capacity_projection=capacity_projection,
        action=str(value.get("action", "")),
        researcher_id=str(value.get("researcher_id", "")),
        decision_reason=str(value.get("decision_reason", "")),
        confirmations=dict(value.get("confirmations", {})),
        model_plan=dict(value.get("model_plan", {})),
        host_runtime_contract_version=value.get("host_runtime_contract_version"),
        decided_at_utc=str(value.get("decided_at_utc", "")),
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ClaimDirectionAccessError("Claim Direction access decision identity drifted")


def build_claim_direction_execution_release(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    capacity_projection: Mapping[str, Any],
    decision_bundle: ClaimDirectionAccessDecisionBundle,
    source_control_revision: int,
    source_control_event_sha256: str,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Build two bounded attempt legs after an exact researcher approval."""

    decision = decision_bundle.decision
    validate_claim_direction_model_access_decision(
        decision,
        entry_bundle=entry_bundle,
        capacity_projection=capacity_projection,
    )
    if decision["action"] != "APPROVE":
        raise ClaimDirectionAccessError("Rejected Claim Direction access has no release")
    if source_control_revision < 1 or not _SHA256.fullmatch(source_control_event_sha256):
        raise ClaimDirectionAccessError("Claim Direction release control source is invalid")
    entry = entry_bundle.entry
    stage_legs = {
        "ClaimDirectionBatchProposal": _release_leg(
            decision,
            stage="ClaimDirectionBatchProposal",
            requires_proposal=False,
        ),
        "ClaimDirectionBatchReview": _release_leg(
            decision,
            stage="ClaimDirectionBatchReview",
            requires_proposal=True,
        ),
    }
    runtime_identity = (
        {
            "host_runtime_contract_version": decision["host_runtime_contract_version"],
            "subscription_host_soft_budget_acknowledged": decision[
                "subscription_host_soft_budget_acknowledged"
            ],
            "hard_pre_request_cost_cap_required": decision["hard_pre_request_cost_cap_required"],
        }
        if "host_runtime_contract_version" in decision
        else {}
    )
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "source_control_revision": source_control_revision,
        "source_control_event_sha256": source_control_event_sha256,
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "claim_direction_entry_artifact": entry_bundle.entry_artifact,
        "claim_direction_access_decision_id": decision["claim_direction_access_decision_id"],
        "claim_direction_access_decision_artifact": decision_bundle.decision_artifact,
        "batch_digest": entry["batch_digest"],
        "managed_contract_sha256": entry["managed_contract_sha256"],
        "capacity_projection_sha256": decision["capacity_projection_sha256"],
        "model_plan_sha256": decision["model_plan_sha256"],
        **runtime_identity,
        "stage_sequence": [
            "ClaimDirectionBatchProposal",
            "LocalDeterministicSplit",
            "ClaimDirectionBatchReview",
        ],
        "stage_legs": stage_legs,
        "release_is_two_leg": True,
        "attempt_tokens_are_single_use": True,
        "attempts_strictly_serial": True,
        "maximum_attempts_per_stage": _MAX_ATTEMPTS,
        "successful_receipts_per_stage": 1,
        "review_leg_requires_exact_proposal_artifact": True,
        "total_release_cost_usd_ceiling": decision["total_release_cost_usd_ceiling"],
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "runtime_verifiable_model_identity": False,
        "release_status": "READY_FOR_CLAIM_DIRECTION_BATCH_PROPOSAL",
    }
    release_id = f"claim_direction_execution_release_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_execution_release_id": release_id,
        **identity,
    }
    release = {**body, "claim_direction_execution_release_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_execution_release(
            release,
            entry_bundle=entry_bundle,
            capacity_projection=capacity_projection,
            decision_bundle=decision_bundle,
        )
    return release


def validate_claim_direction_execution_release(
    release: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    capacity_projection: Mapping[str, Any],
    decision_bundle: ClaimDirectionAccessDecisionBundle,
) -> None:
    value = dict(release)
    _validate_schema(value, "claim_direction_execution_release.schema.json")
    expected = build_claim_direction_execution_release(
        entry_bundle=entry_bundle,
        capacity_projection=capacity_projection,
        decision_bundle=decision_bundle,
        source_control_revision=int(value.get("source_control_revision", 0)),
        source_control_event_sha256=str(value.get("source_control_event_sha256", "")),
        _skip_validation=True,
    )
    if value != expected:
        raise ClaimDirectionAccessError("Claim Direction execution release identity drifted")


def build_claim_direction_model_access_cancellation(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    capacity_projection: Mapping[str, Any],
    decision_bundle: ClaimDirectionAccessDecisionBundle,
    release_bundle: ClaimDirectionExecutionReleaseBundle,
    researcher_id: str,
    cancellation_reason: str,
    confirmation: Mapping[str, bool],
    cancelled_at_utc: str,
) -> dict[str, Any]:
    validate_claim_direction_execution_release(
        release_bundle.release,
        entry_bundle=entry_bundle,
        capacity_projection=capacity_projection,
        decision_bundle=decision_bundle,
    )
    if set(confirmation) != {CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION} or (
        confirmation.get(CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION) is not True
    ):
        raise ClaimDirectionAccessError(
            "Claim Direction cancellation requires the exact final confirmation"
        )
    _utc(cancelled_at_utc)
    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "claim_direction_access_decision_id": decision["claim_direction_access_decision_id"],
        "claim_direction_execution_release_id": release["claim_direction_execution_release_id"],
        "claim_direction_execution_release_sha256": release[
            "claim_direction_execution_release_sha256"
        ],
        "claim_direction_execution_release_artifact": release_bundle.release_artifact,
        "batch_digest": entry["batch_digest"],
        "inner_direction_workflow_ids": list(entry["inner_direction_workflow_ids"]),
        "researcher_id": _text(researcher_id, "researcher_id", 200),
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "cancellation_reason": _text(cancellation_reason, "cancellation_reason", 2000),
        "confirmation": {CLAIM_DIRECTION_ACCESS_CANCELLATION_CONFIRMATION: True},
        "no_attempt_has_started": True,
        "cancellation_is_final": True,
    }
    cancellation_id = f"claim_direction_access_cancellation_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_access_cancellation_id": cancellation_id,
        **identity,
        "cancelled_at_utc": cancelled_at_utc,
    }
    return {**body, "cancellation_sha256": _sha(body)}


def validate_claim_direction_model_access_cancellation(
    cancellation: Mapping[str, Any],
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    capacity_projection: Mapping[str, Any],
    decision_bundle: ClaimDirectionAccessDecisionBundle,
    release_bundle: ClaimDirectionExecutionReleaseBundle,
) -> None:
    value = dict(cancellation)
    _validate_schema(value, "claim_direction_model_access_cancellation.schema.json")
    rebuilt = build_claim_direction_model_access_cancellation(
        entry_bundle=entry_bundle,
        capacity_projection=capacity_projection,
        decision_bundle=decision_bundle,
        release_bundle=release_bundle,
        researcher_id=str(value.get("researcher_id", "")),
        cancellation_reason=str(value.get("cancellation_reason", "")),
        confirmation=dict(value.get("confirmation", {})),
        cancelled_at_utc=str(value.get("cancelled_at_utc", "")),
    )
    if value != rebuilt:
        raise ClaimDirectionAccessError("Claim Direction cancellation identity drifted")


class ClaimDirectionAccessStore:
    """Persist exact M4k decisions, releases, and pre-attempt cancellations."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def capacity_projection(
        self, *, entry_bundle: ManagedClaimDirectionEntryBundle
    ) -> dict[str, Any]:
        contexts = load_managed_claim_direction_contexts(
            runs_root=self._root,
            entry_bundle=entry_bundle,
        )
        return build_claim_direction_batch_capacity_projection(
            entry_bundle=entry_bundle,
            contexts=contexts,
        )

    def persist_decision(
        self,
        *,
        entry_bundle: ManagedClaimDirectionEntryBundle,
        decision: Mapping[str, Any],
    ) -> ClaimDirectionAccessDecisionBundle:
        capacity = self.capacity_projection(entry_bundle=entry_bundle)
        validate_claim_direction_model_access_decision(
            decision,
            entry_bundle=entry_bundle,
            capacity_projection=capacity,
        )
        path = self._decision_path(
            str(decision["task_id"]),
            str(decision["claim_direction_entry_id"]),
        )
        artifact = self._persist(
            path=path,
            payload=decision,
            artifact_type="claim_direction_model_access_decision",
        )
        return ClaimDirectionAccessDecisionBundle(dict(decision), artifact)

    def load_decision(
        self, *, entry_bundle: ManagedClaimDirectionEntryBundle
    ) -> ClaimDirectionAccessDecisionBundle:
        entry = entry_bundle.entry
        path = self._decision_path(str(entry["task_id"]), str(entry["claim_direction_entry_id"]))
        payload, content = _read(path)
        capacity = self.capacity_projection(entry_bundle=entry_bundle)
        validate_claim_direction_model_access_decision(
            payload,
            entry_bundle=entry_bundle,
            capacity_projection=capacity,
        )
        return ClaimDirectionAccessDecisionBundle(
            payload,
            artifact_reference(
                artifact_type="claim_direction_model_access_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_release(
        self,
        *,
        entry_bundle: ManagedClaimDirectionEntryBundle,
        decision_bundle: ClaimDirectionAccessDecisionBundle,
        release: Mapping[str, Any],
    ) -> ClaimDirectionExecutionReleaseBundle:
        capacity = self.capacity_projection(entry_bundle=entry_bundle)
        validate_claim_direction_execution_release(
            release,
            entry_bundle=entry_bundle,
            capacity_projection=capacity,
            decision_bundle=decision_bundle,
        )
        path = self._release_path(
            str(release["task_id"]),
            str(release["claim_direction_execution_release_id"]),
        )
        artifact = self._persist(
            path=path,
            payload=release,
            artifact_type="claim_direction_execution_release",
        )
        return ClaimDirectionExecutionReleaseBundle(dict(release), artifact)

    def load_release(
        self,
        *,
        entry_bundle: ManagedClaimDirectionEntryBundle,
        decision_bundle: ClaimDirectionAccessDecisionBundle,
        release_id: str,
    ) -> ClaimDirectionExecutionReleaseBundle:
        path = self._release_path(str(entry_bundle.entry["task_id"]), release_id)
        payload, content = _read(path)
        capacity = self.capacity_projection(entry_bundle=entry_bundle)
        validate_claim_direction_execution_release(
            payload,
            entry_bundle=entry_bundle,
            capacity_projection=capacity,
            decision_bundle=decision_bundle,
        )
        return ClaimDirectionExecutionReleaseBundle(
            payload,
            artifact_reference(
                artifact_type="claim_direction_execution_release",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_cancellation(
        self,
        *,
        entry_bundle: ManagedClaimDirectionEntryBundle,
        decision_bundle: ClaimDirectionAccessDecisionBundle,
        release_bundle: ClaimDirectionExecutionReleaseBundle,
        cancellation: Mapping[str, Any],
    ) -> ClaimDirectionAccessCancellationBundle:
        capacity = self.capacity_projection(entry_bundle=entry_bundle)
        validate_claim_direction_model_access_cancellation(
            cancellation,
            entry_bundle=entry_bundle,
            capacity_projection=capacity,
            decision_bundle=decision_bundle,
            release_bundle=release_bundle,
        )
        path = self._cancellation_path(
            str(cancellation["task_id"]),
            str(cancellation["claim_direction_execution_release_id"]),
        )
        artifact = self._persist(
            path=path,
            payload=cancellation,
            artifact_type="claim_direction_model_access_cancellation",
        )
        return ClaimDirectionAccessCancellationBundle(dict(cancellation), artifact)

    def load_cancellation(
        self,
        *,
        entry_bundle: ManagedClaimDirectionEntryBundle,
        decision_bundle: ClaimDirectionAccessDecisionBundle,
        release_bundle: ClaimDirectionExecutionReleaseBundle,
    ) -> ClaimDirectionAccessCancellationBundle:
        release = release_bundle.release
        path = self._cancellation_path(
            str(release["task_id"]),
            str(release["claim_direction_execution_release_id"]),
        )
        payload, content = _read(path)
        capacity = self.capacity_projection(entry_bundle=entry_bundle)
        validate_claim_direction_model_access_cancellation(
            payload,
            entry_bundle=entry_bundle,
            capacity_projection=capacity,
            decision_bundle=decision_bundle,
            release_bundle=release_bundle,
        )
        return ClaimDirectionAccessCancellationBundle(
            payload,
            artifact_reference(
                artifact_type="claim_direction_model_access_cancellation",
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
            error_type=ClaimDirectionAccessError,
            invalid_directory_message="Claim Direction access Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=ClaimDirectionAccessError,
            invalid_lock_message="Claim Direction access Store lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(payload) or stored_content != content:
                    raise ClaimDirectionAccessError("Claim Direction access ID collided")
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
            raise ClaimDirectionAccessError("Claim Direction decision path is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "access_decisions"
            / entry_id
            / "claim_direction_model_access_decision.json"
        )

    def _release_path(self, task_id: str, release_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _RELEASE_ID.fullmatch(release_id):
            raise ClaimDirectionAccessError("Claim Direction release path is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "execution_releases"
            / release_id
            / "claim_direction_execution_release.json"
        )

    def _cancellation_path(self, task_id: str, release_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _RELEASE_ID.fullmatch(release_id):
            raise ClaimDirectionAccessError("Claim Direction cancellation path is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "access_cancellations"
            / release_id
            / "claim_direction_model_access_cancellation.json"
        )


def _model_plan(
    value: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    capacity_projection: Mapping[str, Any],
    require_executors: bool,
    require_runtime_profiles: bool = False,
) -> dict[str, list[dict[str, Any]]]:
    if set(value) != set(CLAIM_DIRECTION_MODEL_STAGES):
        raise ClaimDirectionAccessError("Claim Direction model plan stages drifted")
    descriptor = tokenizer_descriptor()
    result: dict[str, list[dict[str, Any]]] = {}
    base_fields = {
        "model_provider_label",
        "model_name_label",
        "host_client_label",
        "output_tokenizer_id",
        "output_tokenizer_version",
        "executor_input_token_ceiling",
        "executor_max_output_tokens",
        "requested_max_output_tokens",
        "input_cost_usd_per_million_tokens",
        "output_cost_usd_per_million_tokens",
        "per_attempt_cost_usd_ceiling",
        "pricing_basis",
    }
    computed_fields = {
        "executor_identity_sha256",
        "tokenizer_descriptor",
        "capacity_projection",
        "calculated_max_attempt_cost_usd",
        "maximum_attempts",
    }
    runtime_input_fields = {"host_runtime_profile"}
    runtime_computed_fields = {
        "host_runtime_profile_sha256",
        "cost_control_semantics",
        "hard_pre_request_cost_cap",
    }
    runtime_profile_count = 0
    for stage in CLAIM_DIRECTION_MODEL_STAGES:
        raw = value[stage]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
            raise ClaimDirectionAccessError("Claim Direction executor allowlist is invalid")
        if require_executors and not 1 <= len(raw) <= 8:
            raise ClaimDirectionAccessError("Claim Direction stages require 1-8 executors")
        if not require_executors and len(raw) != 0:
            raise ClaimDirectionAccessError("Rejected access cannot retain executors")
        stage_projection = dict(capacity_projection["stages"][stage])
        normalized: list[dict[str, Any]] = []
        for item in raw:
            item_fields = set(item)
            allowed_field_sets = {
                frozenset(base_fields),
                frozenset(base_fields | computed_fields),
                frozenset(base_fields | runtime_input_fields),
                frozenset(
                    base_fields | computed_fields | runtime_input_fields | runtime_computed_fields
                ),
            }
            if frozenset(item_fields) not in allowed_field_sets:
                raise ClaimDirectionAccessError("Claim Direction executor fields drifted")
            labels = {
                key: _text(str(item[key]), key, 160)
                for key in (
                    "model_provider_label",
                    "model_name_label",
                    "host_client_label",
                )
            }
            identity = model_executor_identity(**labels)
            if (
                item["output_tokenizer_id"] != TOKENIZER_ID
                or item["output_tokenizer_version"] != TOKENIZER_VERSION
            ):
                raise ClaimDirectionAccessError(
                    "Claim Direction executor tokenizer is not version locked"
                )
            input_ceiling = _integer(
                item["executor_input_token_ceiling"],
                "executor_input_token_ceiling",
                minimum=1,
                maximum=2_000_000,
            )
            executor_output = _integer(
                item["executor_max_output_tokens"],
                "executor_max_output_tokens",
                minimum=1,
                maximum=1_000_000,
            )
            requested_output = _integer(
                item["requested_max_output_tokens"],
                "requested_max_output_tokens",
                minimum=1,
                maximum=1_000_000,
            )
            if (
                input_ceiling < stage_projection["required_input_token_ceiling"]
                or requested_output < stage_projection["maximal_valid_output_tokens"]
                or requested_output > executor_output
            ):
                raise ClaimDirectionAccessError(
                    "Claim Direction executor token ceiling cannot contain the fixed fixtures"
                )
            input_price = _number(
                item["input_cost_usd_per_million_tokens"],
                "input_cost_usd_per_million_tokens",
                maximum=10_000,
            )
            output_price = _number(
                item["output_cost_usd_per_million_tokens"],
                "output_cost_usd_per_million_tokens",
                maximum=10_000,
            )
            supplied_ceiling = _number(
                item["per_attempt_cost_usd_ceiling"],
                "per_attempt_cost_usd_ceiling",
                maximum=10_000,
            )
            calculated = _calculated_cost(
                input_tokens=input_ceiling,
                output_tokens=requested_output,
                input_price=input_price,
                output_price=output_price,
            )
            if supplied_ceiling < calculated:
                raise ClaimDirectionAccessError(
                    "Claim Direction per-attempt cost ceiling is below its numeric envelope"
                )
            runtime_profile = item.get("host_runtime_profile")
            runtime_fields: dict[str, Any] = {}
            if runtime_profile is not None:
                if not isinstance(runtime_profile, Mapping):
                    raise ClaimDirectionAccessError(
                        "Claim Direction Host runtime profile is invalid"
                    )
                try:
                    validate_claude_code_host_runtime_profile(runtime_profile)
                except ClaimDirectionHostRuntimeError as error:
                    raise ClaimDirectionAccessError(str(error)) from error
                if (
                    not require_runtime_profiles
                    or labels["host_client_label"] != "Claude Code"
                    or runtime_profile["profile_name"] != CLAUDE_CODE_HOST_RUNTIME_PROFILE_ID
                    or runtime_profile["model_provider_label"] != labels["model_provider_label"]
                    or runtime_profile["model_name_label"] != labels["model_name_label"]
                    or runtime_profile["requested_max_output_tokens"] != requested_output
                    or not math.isclose(
                        float(runtime_profile["host_session_budget_stop_usd"]),
                        supplied_ceiling,
                    )
                ):
                    raise ClaimDirectionAccessError(
                        "Claim Direction Host runtime profile differs from its executor envelope"
                    )
                runtime_profile_count += 1
                runtime_fields = {
                    "host_runtime_profile": dict(runtime_profile),
                    "host_runtime_profile_sha256": runtime_profile["host_runtime_profile_sha256"],
                    "cost_control_semantics": runtime_profile["cost_control_semantics"],
                    "hard_pre_request_cost_cap": False,
                }
            elif require_runtime_profiles and labels["host_client_label"] == "Claude Code":
                raise ClaimDirectionAccessError(
                    "R1 Claude Code executor requires an approved Host runtime profile"
                )
            candidate = {
                **labels,
                "executor_identity_sha256": identity,
                "output_tokenizer_id": TOKENIZER_ID,
                "output_tokenizer_version": TOKENIZER_VERSION,
                "tokenizer_descriptor": descriptor,
                "executor_input_token_ceiling": input_ceiling,
                "executor_max_output_tokens": executor_output,
                "requested_max_output_tokens": requested_output,
                "capacity_projection": stage_projection,
                "input_cost_usd_per_million_tokens": input_price,
                "output_cost_usd_per_million_tokens": output_price,
                "calculated_max_attempt_cost_usd": calculated,
                "per_attempt_cost_usd_ceiling": supplied_ceiling,
                "pricing_basis": _text(str(item["pricing_basis"]), "pricing_basis", 500),
                "maximum_attempts": _MAX_ATTEMPTS,
                **runtime_fields,
            }
            if (
                frozenset(item_fields)
                in {
                    frozenset(base_fields | computed_fields),
                    frozenset(
                        base_fields
                        | computed_fields
                        | runtime_input_fields
                        | runtime_computed_fields
                    ),
                }
                and dict(item) != candidate
            ):
                raise ClaimDirectionAccessError(
                    "Claim Direction computed executor envelope drifted"
                )
            normalized.append(candidate)
        if len({item["executor_identity_sha256"] for item in normalized}) != len(normalized):
            raise ClaimDirectionAccessError("Claim Direction allowlist has duplicates")
        result[stage] = normalized
    if require_runtime_profiles and runtime_profile_count < 1:
        raise ClaimDirectionAccessError(
            "R1 model plan requires at least one subscription Host runtime profile"
        )
    return result


def _release_leg(
    decision: Mapping[str, Any],
    *,
    stage: str,
    requires_proposal: bool,
) -> dict[str, Any]:
    candidates = [dict(item) for item in decision["model_plan"][stage]]
    prompt_field = (
        "proposal_prompt_version"
        if stage == "ClaimDirectionBatchProposal"
        else "review_prompt_version"
    )
    schema_field = (
        "proposal_output_schema_version"
        if stage == "ClaimDirectionBatchProposal"
        else "review_output_schema_version"
    )
    return {
        "prompt_version": decision[prompt_field],
        "output_schema_version": decision[schema_field],
        "allowed_executor_identity_sha256": [
            item["executor_identity_sha256"] for item in candidates
        ],
        "authorized_executor_envelopes": candidates,
        "maximum_attempts": _MAX_ATTEMPTS,
        "attempt_tokens_are_single_use": True,
        "attempts_strictly_serial": True,
        "successful_receipt_limit": 1,
        "proposal_artifact_binding_required": requires_proposal,
        "stage_cost_usd_ceiling": _round_up(
            max(item["per_attempt_cost_usd_ceiling"] for item in candidates) * _MAX_ATTEMPTS
        ),
    }


def _release_cost_ceiling(model_plan: Mapping[str, Sequence[Mapping[str, Any]]]) -> float:
    return _round_up(
        sum(
            max(item["per_attempt_cost_usd_ceiling"] for item in model_plan[stage]) * _MAX_ATTEMPTS
            for stage in CLAIM_DIRECTION_MODEL_STAGES
        )
    )


def _calculated_cost(
    *,
    input_tokens: int,
    output_tokens: int,
    input_price: float,
    output_price: float,
) -> float:
    return calculated_token_cost(
        input_tokens=input_tokens, output_tokens=output_tokens,
        input_price=input_price, output_price=output_price,
    )


def _round_up(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.000001"), rounding=ROUND_CEILING))


def _validate_capacity_projection(
    value: Mapping[str, Any],
    *,
    entry: Mapping[str, Any],
) -> None:
    descriptor = tokenizer_descriptor()
    body = dict(value)
    digest = str(body.pop("capacity_projection_sha256", ""))
    required = {
        "schema_version",
        "claim_direction_entry_id",
        "batch_digest",
        "fixture_version",
        "projection_scope",
        "host_wrapper_input_token_reserve",
        "tokenizer",
        "stages",
    }
    if (
        set(body) != required
        or digest != _sha(body)
        or value.get("schema_version") != "0.1.0"
        or value.get("claim_direction_entry_id") != entry["claim_direction_entry_id"]
        or value.get("batch_digest") != entry["batch_digest"]
        or value.get("fixture_version") != OUTPUT_FIXTURE_VERSION
        or value.get("tokenizer") != descriptor
        or set(value.get("stages", {})) != set(CLAIM_DIRECTION_MODEL_STAGES)
    ):
        raise ClaimDirectionAccessError("Claim Direction capacity projection drifted")


def _direction_semantics() -> dict[str, str]:
    return {
        "SUPPORTS": "ABSTRACT_DIRECTIONALLY_CONSISTENT_WITH_EXACT_CLAIM",
        "REFUTES": "ABSTRACT_DIRECTIONALLY_INCONSISTENT_WITH_EXACT_CLAIM",
        "MIXED": "ONE_ABSTRACT_HAS_INCOMPATIBLE_WITHIN_RECORD_FINDINGS",
        "DOES_NOT_ADDRESS": "ABSTRACT_DOES_NOT_SUBSTANTIVELY_ADDRESS_EXACT_CLAIM",
        "INSUFFICIENT_EVIDENCE": "ABSTRACT_TOUCHES_CLAIM_BUT_CANNOT_RESOLVE_DIRECTION",
    }


def _confirmations(
    value: Mapping[str, bool],
    *,
    positive: bool,
    required_confirmations: Sequence[str] = CLAIM_DIRECTION_MODEL_ACCESS_CONFIRMATIONS,
) -> dict[str, bool]:
    if set(value) != set(required_confirmations) or any(
        item is not positive for item in value.values()
    ):
        raise ClaimDirectionAccessError("Claim Direction access requires every exact confirmation")
    return {key: positive for key in required_confirmations}


def _integer(value: object, field: str, *, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise ClaimDirectionAccessError(f"{field} is outside the supported range")
    return value


def _number(value: object, field: str, *, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ClaimDirectionAccessError(f"{field} must be numeric")
    normalized = float(value)
    if not math.isfinite(normalized) or not 0 <= normalized <= maximum:
        raise ClaimDirectionAccessError(f"{field} is outside the supported range")
    return normalized


def _text(value: str, field: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > limit:
        raise ClaimDirectionAccessError(f"{field} must contain 1-{limit} characters")
    return normalized


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ClaimDirectionAccessError("Timestamp must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ClaimDirectionAccessError("Timestamp must include an offset")


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ClaimDirectionAccessError("Claim Direction access JSON is invalid") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ClaimDirectionAccessError("Claim Direction access JSON is not canonical")
    return payload, content


def _canonical(payload: Mapping[str, Any] | Sequence[Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ClaimDirectionAccessError,
        error_message="Claim Direction access JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any] | Sequence[Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ClaimDirectionAccessError,
        invalid_json_message="Claim Direction access JSON is invalid",
        sensitive_field_message="Claim Direction access contains a credential",
        nesting_message="Claim Direction access nesting is unsafe",
    )


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ClaimDirectionAccessError(
            "Claim Direction access failed schema validation"
        ) from error
