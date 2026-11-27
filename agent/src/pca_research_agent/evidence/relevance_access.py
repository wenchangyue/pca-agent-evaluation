"""Immutable researcher authority and single-use release for managed Relevance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.model_handoff import (
    ModelActionHandoffError,
    model_executor_identity,
)
from pca_research_agent.evidence.relevance_entry_store import (
    RelevanceScreeningEntryBundle,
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

RELEVANCE_MODEL_ACCESS_CONFIRMATIONS = (
    "reviewed_exact_question_node_and_record_count",
    "understands_title_abstract_publication_type_only_scope",
    "approves_stage_executor_data_disclosure",
    "approves_proposal_validation_and_separate_review",
    "understands_executor_identity_is_self_asserted",
    "accepts_experimental_capability_and_exact_versions",
    "understands_relevance_is_not_claim_support_or_quality",
    "understands_no_automatic_downstream_permission",
)
RELEVANCE_MODEL_STAGES = (
    "RelevanceProposal",
    "RelevanceScientificReview",
)
RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION = (
    "confirms_unconsumed_release_cancellation_is_final"
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ENTRY_ID = re.compile(r"^relevance_entry_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^relevance_access_decision_[0-9a-f]{16}$")
_RELEASE_ID = re.compile(r"^relevance_execution_release_[0-9a-f]{16}$")
_CANCELLATION_ID = re.compile(
    r"^relevance_access_cancellation_[0-9a-f]{16}$"
)


class RelevanceAccessError(RuntimeError):
    """Raised when Relevance model authority cannot be trusted."""


class RelevanceModelAccessAction(StrEnum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class RelevanceStageExecutor:
    model_provider_label: str
    model_name_label: str
    host_client_label: str
    executor_identity_sha256: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RelevanceModelAccessDecision:
    schema_version: str
    relevance_access_decision_id: str
    decision_sha256: str
    task_id: str
    control_session_id: str
    relevance_entry_id: str
    relevance_entry_artifact: dict[str, Any]
    relevance_workflow_id: str
    research_question_node_id: str
    research_question_node_sha256: str
    ordered_record_sha256: str
    record_count: int
    relevance_runtime_registry_sha256: str
    capability_descriptor_sha256: str
    proposal_prompt_version: str
    blind_review_prompt_version: str
    review_mapper_name: str
    review_mapper_version: str
    review_mapper_truth_table_sha256: str
    action: RelevanceModelAccessAction
    researcher_id: str
    researcher_assurance: str
    decision_reason: str
    confirmations: dict[str, bool]
    model_plan: dict[str, tuple[RelevanceStageExecutor, ...]]
    model_plan_sha256: str
    independent_review_minimum: str
    runtime_verifiable_model_identity: bool
    decided_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["action"] = self.action.value
        payload["model_plan"] = {
            stage: [executor.to_dict() for executor in self.model_plan[stage]]
            for stage in RELEVANCE_MODEL_STAGES
        }
        return payload


@dataclass(frozen=True, slots=True)
class RelevanceExecutionRelease:
    schema_version: str
    relevance_execution_release_id: str
    relevance_execution_release_sha256: str
    task_id: str
    control_session_id: str
    source_control_revision: int
    source_control_event_sha256: str
    relevance_entry_id: str
    relevance_entry_artifact: dict[str, Any]
    relevance_access_decision_id: str
    relevance_access_decision_artifact: dict[str, Any]
    relevance_workflow_id: str
    research_question_node_id: str
    research_question_node_sha256: str
    ordered_record_sha256: str
    relevance_runtime_registry_sha256: str
    capability_descriptor_sha256: str
    proposal_prompt_version: str
    blind_review_prompt_version: str
    review_mapper_name: str
    review_mapper_version: str
    review_mapper_truth_table_sha256: str
    model_plan: dict[str, tuple[RelevanceStageExecutor, ...]]
    model_plan_sha256: str
    independent_review_minimum: str
    runtime_verifiable_model_identity: bool
    stage_sequence: tuple[str, ...]
    single_use: bool
    no_network: bool
    release_status: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["model_plan"] = {
            stage: [executor.to_dict() for executor in self.model_plan[stage]]
            for stage in RELEVANCE_MODEL_STAGES
        }
        payload["stage_sequence"] = list(self.stage_sequence)
        return payload


@dataclass(frozen=True, slots=True)
class RelevanceModelAccessCancellation:
    schema_version: str
    relevance_access_cancellation_id: str
    cancellation_sha256: str
    task_id: str
    control_session_id: str
    relevance_entry_id: str
    relevance_entry_artifact: dict[str, Any]
    relevance_access_decision_id: str
    relevance_access_decision_artifact: dict[str, Any]
    relevance_execution_release_id: str
    relevance_execution_release_sha256: str
    relevance_execution_release_artifact: dict[str, Any]
    researcher_id: str
    researcher_assurance: str
    cancellation_reason: str
    confirmation: dict[str, bool]
    cancelled_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RelevanceModelAccessDecisionBundle:
    decision: RelevanceModelAccessDecision
    decision_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RelevanceExecutionReleaseBundle:
    release: RelevanceExecutionRelease
    release_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RelevanceModelAccessCancellationBundle:
    cancellation: RelevanceModelAccessCancellation
    cancellation_artifact: dict[str, Any]


def build_relevance_model_access_decision(
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    action: RelevanceModelAccessAction | str,
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    model_plan: Mapping[str, Sequence[Mapping[str, Any]]],
    decided_at_utc: str,
) -> RelevanceModelAccessDecision:
    """Build one closed access decision over the exact immutable entry."""

    try:
        normalized_action = RelevanceModelAccessAction(action)
    except ValueError as error:
        raise RelevanceAccessError("Unsupported Relevance model-access decision") from error
    researcher = _required_text(researcher_id, "researcher_id")
    reason = _required_text(decision_reason, "decision_reason")
    _validate_utc(decided_at_utc)
    normalized_confirmations = _confirmations(confirmations)
    positive = normalized_action is RelevanceModelAccessAction.APPROVE
    if any(value is not positive for value in normalized_confirmations.values()):
        raise RelevanceAccessError(
            "Relevance model-access confirmations conflict with the decision"
        )
    normalized_plan = _model_plan(model_plan, require_executors=positive)
    entry = entry_bundle.entry
    if (
        not entry.can_request_relevance_model_access
        or entry.model_access_authorized
        or entry.screening_executed
        or entry.can_enter_claim_direction
        or entry.can_enter_claim_ledger
    ):
        raise RelevanceAccessError("Relevance entry is not eligible for model access")
    plan_payload = _model_plan_payload(normalized_plan)
    plan_sha256 = _sha256(plan_payload)
    time_free = {
        "task_id": entry.task_id,
        "control_session_id": entry.control_session_id,
        "relevance_entry_id": entry.relevance_entry_id,
        "relevance_entry_artifact": entry_bundle.entry_artifact,
        "relevance_workflow_id": entry.relevance_workflow_id,
        "research_question_node_id": entry.research_question_node_id,
        "research_question_node_sha256": entry.research_question_node_sha256,
        "ordered_record_sha256": entry.ordered_record_sha256,
        "record_count": entry.record_count,
        "relevance_runtime_registry_sha256": (
            entry.relevance_runtime_registry_sha256
        ),
        "capability_descriptor_sha256": entry.capability_descriptor_sha256,
        "proposal_prompt_version": entry.proposal_prompt_version,
        "blind_review_prompt_version": entry.blind_review_prompt_version,
        "review_mapper_name": entry.review_mapper_name,
        "review_mapper_version": entry.review_mapper_version,
        "review_mapper_truth_table_sha256": (
            entry.review_mapper_truth_table_sha256
        ),
        "action": normalized_action.value,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": reason,
        "confirmations": normalized_confirmations,
        "model_plan": plan_payload,
        "model_plan_sha256": plan_sha256,
        "independent_review_minimum": "DISTINCT_SESSION_SELF_ASSERTED",
        "runtime_verifiable_model_identity": False,
    }
    decision_id = f"relevance_access_decision_{_sha256(time_free)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "relevance_access_decision_id": decision_id,
        **time_free,
        "decided_at_utc": decided_at_utc,
    }
    return RelevanceModelAccessDecision(
        schema_version="0.1.0",
        relevance_access_decision_id=decision_id,
        decision_sha256=_sha256(body),
        task_id=entry.task_id,
        control_session_id=entry.control_session_id,
        relevance_entry_id=entry.relevance_entry_id,
        relevance_entry_artifact=dict(entry_bundle.entry_artifact),
        relevance_workflow_id=entry.relevance_workflow_id,
        research_question_node_id=entry.research_question_node_id,
        research_question_node_sha256=entry.research_question_node_sha256,
        ordered_record_sha256=entry.ordered_record_sha256,
        record_count=entry.record_count,
        relevance_runtime_registry_sha256=entry.relevance_runtime_registry_sha256,
        capability_descriptor_sha256=entry.capability_descriptor_sha256,
        proposal_prompt_version=entry.proposal_prompt_version,
        blind_review_prompt_version=entry.blind_review_prompt_version,
        review_mapper_name=entry.review_mapper_name,
        review_mapper_version=entry.review_mapper_version,
        review_mapper_truth_table_sha256=entry.review_mapper_truth_table_sha256,
        action=normalized_action,
        researcher_id=researcher,
        researcher_assurance="SELF_ASSERTED_LOCAL_RESEARCHER",
        decision_reason=reason,
        confirmations=normalized_confirmations,
        model_plan=normalized_plan,
        model_plan_sha256=plan_sha256,
        independent_review_minimum="DISTINCT_SESSION_SELF_ASSERTED",
        runtime_verifiable_model_identity=False,
        decided_at_utc=decided_at_utc,
    )


def build_relevance_execution_release(
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    decision_bundle: RelevanceModelAccessDecisionBundle,
    source_control_revision: int,
    source_control_event_sha256: str,
) -> RelevanceExecutionRelease:
    """Freeze the exact single-use authority before a Proposal intent exists."""

    decision = decision_bundle.decision
    entry = entry_bundle.entry
    validate_relevance_model_access_decision(decision, entry_bundle=entry_bundle)
    if decision.action is not RelevanceModelAccessAction.APPROVE:
        raise RelevanceAccessError("Rejected Relevance access cannot receive a release")
    if source_control_revision < 1:
        raise RelevanceAccessError("source_control_revision must be positive")
    _sha(source_control_event_sha256, "source_control_event_sha256")
    identity = {
        "task_id": entry.task_id,
        "control_session_id": entry.control_session_id,
        "source_control_revision": source_control_revision,
        "source_control_event_sha256": source_control_event_sha256,
        "relevance_entry_id": entry.relevance_entry_id,
        "relevance_entry_artifact": entry_bundle.entry_artifact,
        "relevance_access_decision_id": decision.relevance_access_decision_id,
        "relevance_access_decision_artifact": decision_bundle.decision_artifact,
        "relevance_workflow_id": entry.relevance_workflow_id,
        "research_question_node_id": entry.research_question_node_id,
        "research_question_node_sha256": entry.research_question_node_sha256,
        "ordered_record_sha256": entry.ordered_record_sha256,
        "relevance_runtime_registry_sha256": (
            entry.relevance_runtime_registry_sha256
        ),
        "capability_descriptor_sha256": entry.capability_descriptor_sha256,
        "proposal_prompt_version": entry.proposal_prompt_version,
        "blind_review_prompt_version": entry.blind_review_prompt_version,
        "review_mapper_name": entry.review_mapper_name,
        "review_mapper_version": entry.review_mapper_version,
        "review_mapper_truth_table_sha256": (
            entry.review_mapper_truth_table_sha256
        ),
        "model_plan": _model_plan_payload(decision.model_plan),
        "model_plan_sha256": decision.model_plan_sha256,
        "independent_review_minimum": decision.independent_review_minimum,
        "runtime_verifiable_model_identity": False,
        "stage_sequence": [
            "RelevanceProposal",
            "LocalDeterministicCheck",
            "RelevanceScientificReview",
        ],
        "single_use": True,
        "no_network": True,
        "release_status": "READY_FOR_RELEVANCE_PROPOSAL",
    }
    release_id = f"relevance_execution_release_{_sha256(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "relevance_execution_release_id": release_id,
        **identity,
    }
    return RelevanceExecutionRelease(
        schema_version="0.1.0",
        relevance_execution_release_id=release_id,
        relevance_execution_release_sha256=_sha256(body),
        task_id=entry.task_id,
        control_session_id=entry.control_session_id,
        source_control_revision=source_control_revision,
        source_control_event_sha256=source_control_event_sha256,
        relevance_entry_id=entry.relevance_entry_id,
        relevance_entry_artifact=dict(entry_bundle.entry_artifact),
        relevance_access_decision_id=decision.relevance_access_decision_id,
        relevance_access_decision_artifact=dict(decision_bundle.decision_artifact),
        relevance_workflow_id=entry.relevance_workflow_id,
        research_question_node_id=entry.research_question_node_id,
        research_question_node_sha256=entry.research_question_node_sha256,
        ordered_record_sha256=entry.ordered_record_sha256,
        relevance_runtime_registry_sha256=entry.relevance_runtime_registry_sha256,
        capability_descriptor_sha256=entry.capability_descriptor_sha256,
        proposal_prompt_version=entry.proposal_prompt_version,
        blind_review_prompt_version=entry.blind_review_prompt_version,
        review_mapper_name=entry.review_mapper_name,
        review_mapper_version=entry.review_mapper_version,
        review_mapper_truth_table_sha256=entry.review_mapper_truth_table_sha256,
        model_plan=decision.model_plan,
        model_plan_sha256=decision.model_plan_sha256,
        independent_review_minimum=decision.independent_review_minimum,
        runtime_verifiable_model_identity=False,
        stage_sequence=(
            "RelevanceProposal",
            "LocalDeterministicCheck",
            "RelevanceScientificReview",
        ),
        single_use=True,
        no_network=True,
        release_status="READY_FOR_RELEVANCE_PROPOSAL",
    )


def build_relevance_model_access_cancellation(
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    decision_bundle: RelevanceModelAccessDecisionBundle,
    release_bundle: RelevanceExecutionReleaseBundle,
    researcher_id: str,
    cancellation_reason: str,
    confirmation: Mapping[str, bool],
    cancelled_at_utc: str,
) -> RelevanceModelAccessCancellation:
    """Build an irreversible cancellation for an unconsumed release."""

    validate_relevance_execution_release(
        release_bundle.release,
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
    )
    researcher = _required_text(researcher_id, "researcher_id")
    reason = _required_text(cancellation_reason, "cancellation_reason")
    _validate_utc(cancelled_at_utc)
    expected_confirmation = {RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION}
    if (
        set(confirmation) != expected_confirmation
        or confirmation.get(RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION) is not True
    ):
        raise RelevanceAccessError(
            "Relevance access cancellation requires the exact final confirmation"
        )
    decision = decision_bundle.decision
    release = release_bundle.release
    if decision.action is not RelevanceModelAccessAction.APPROVE:
        raise RelevanceAccessError("Rejected access has no release to cancel")
    time_free = {
        "task_id": entry_bundle.entry.task_id,
        "control_session_id": entry_bundle.entry.control_session_id,
        "relevance_entry_id": entry_bundle.entry.relevance_entry_id,
        "relevance_entry_artifact": entry_bundle.entry_artifact,
        "relevance_access_decision_id": decision.relevance_access_decision_id,
        "relevance_access_decision_artifact": decision_bundle.decision_artifact,
        "relevance_execution_release_id": (
            release.relevance_execution_release_id
        ),
        "relevance_execution_release_sha256": (
            release.relevance_execution_release_sha256
        ),
        "relevance_execution_release_artifact": release_bundle.release_artifact,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "cancellation_reason": reason,
        "confirmation": {
            RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION: True,
        },
    }
    cancellation_id = (
        f"relevance_access_cancellation_{_sha256(time_free)[:16]}"
    )
    body = {
        "schema_version": "0.1.0",
        "relevance_access_cancellation_id": cancellation_id,
        **time_free,
        "cancelled_at_utc": cancelled_at_utc,
    }
    return RelevanceModelAccessCancellation(
        schema_version="0.1.0",
        relevance_access_cancellation_id=cancellation_id,
        cancellation_sha256=_sha256(body),
        task_id=entry_bundle.entry.task_id,
        control_session_id=entry_bundle.entry.control_session_id,
        relevance_entry_id=entry_bundle.entry.relevance_entry_id,
        relevance_entry_artifact=dict(entry_bundle.entry_artifact),
        relevance_access_decision_id=decision.relevance_access_decision_id,
        relevance_access_decision_artifact=dict(decision_bundle.decision_artifact),
        relevance_execution_release_id=release.relevance_execution_release_id,
        relevance_execution_release_sha256=(
            release.relevance_execution_release_sha256
        ),
        relevance_execution_release_artifact=dict(release_bundle.release_artifact),
        researcher_id=researcher,
        researcher_assurance="SELF_ASSERTED_LOCAL_RESEARCHER",
        cancellation_reason=reason,
        confirmation={RELEVANCE_ACCESS_CANCELLATION_CONFIRMATION: True},
        cancelled_at_utc=cancelled_at_utc,
    )


def validate_relevance_model_access_decision(
    decision: RelevanceModelAccessDecision,
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
) -> None:
    rebuilt = build_relevance_model_access_decision(
        entry_bundle=entry_bundle,
        action=decision.action,
        researcher_id=decision.researcher_id,
        decision_reason=decision.decision_reason,
        confirmations=decision.confirmations,
        model_plan=_model_plan_payload(decision.model_plan),
        decided_at_utc=decision.decided_at_utc,
    )
    if rebuilt != decision:
        raise RelevanceAccessError("Relevance model-access decision identity drifted")


def validate_relevance_execution_release(
    release: RelevanceExecutionRelease,
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    decision_bundle: RelevanceModelAccessDecisionBundle,
) -> None:
    rebuilt = build_relevance_execution_release(
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
        source_control_revision=release.source_control_revision,
        source_control_event_sha256=release.source_control_event_sha256,
    )
    if rebuilt != release:
        raise RelevanceAccessError("Relevance execution release identity drifted")


def validate_relevance_model_access_cancellation(
    cancellation: RelevanceModelAccessCancellation,
    *,
    entry_bundle: RelevanceScreeningEntryBundle,
    decision_bundle: RelevanceModelAccessDecisionBundle,
    release_bundle: RelevanceExecutionReleaseBundle,
) -> None:
    rebuilt = build_relevance_model_access_cancellation(
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
        release_bundle=release_bundle,
        researcher_id=cancellation.researcher_id,
        cancellation_reason=cancellation.cancellation_reason,
        confirmation=cancellation.confirmation,
        cancelled_at_utc=cancellation.cancelled_at_utc,
    )
    if rebuilt != cancellation:
        raise RelevanceAccessError("Relevance access cancellation identity drifted")


class RelevanceAccessStore:
    """Persist exact decisions and releases without overwriting prior authority."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()
        self._schemas = resource_root() / "schemas"

    def persist_decision(
        self,
        *,
        entry_bundle: RelevanceScreeningEntryBundle,
        decision: RelevanceModelAccessDecision,
    ) -> RelevanceModelAccessDecisionBundle:
        validate_relevance_model_access_decision(
            decision,
            entry_bundle=entry_bundle,
        )
        path = self._decision_path(decision.task_id, decision.relevance_entry_id)
        artifact = self._persist(
            path=path,
            payload=decision.to_dict(),
            schema="relevance_model_access_decision.schema.json",
            artifact_type="relevance_model_access_decision",
        )
        return RelevanceModelAccessDecisionBundle(decision, artifact)

    def load_decision(
        self,
        *,
        entry_bundle: RelevanceScreeningEntryBundle,
    ) -> RelevanceModelAccessDecisionBundle:
        entry = entry_bundle.entry
        path = self._decision_path(entry.task_id, entry.relevance_entry_id)
        payload, content = self._load(
            path=path,
            schema="relevance_model_access_decision.schema.json",
        )
        decision = _decision_from_dict(payload)
        validate_relevance_model_access_decision(
            decision,
            entry_bundle=entry_bundle,
        )
        return RelevanceModelAccessDecisionBundle(
            decision,
            artifact_reference(
                artifact_type="relevance_model_access_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_release(
        self,
        *,
        entry_bundle: RelevanceScreeningEntryBundle,
        decision_bundle: RelevanceModelAccessDecisionBundle,
        release: RelevanceExecutionRelease,
    ) -> RelevanceExecutionReleaseBundle:
        validate_relevance_execution_release(
            release,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
        )
        path = self._release_path(release.task_id, release.relevance_execution_release_id)
        artifact = self._persist(
            path=path,
            payload=release.to_dict(),
            schema="relevance_execution_release.schema.json",
            artifact_type="relevance_execution_release",
        )
        return RelevanceExecutionReleaseBundle(release, artifact)

    def load_release(
        self,
        *,
        entry_bundle: RelevanceScreeningEntryBundle,
        decision_bundle: RelevanceModelAccessDecisionBundle,
        release_id: str,
    ) -> RelevanceExecutionReleaseBundle:
        path = self._release_path(entry_bundle.entry.task_id, release_id)
        payload, content = self._load(
            path=path,
            schema="relevance_execution_release.schema.json",
        )
        release = _release_from_dict(payload)
        validate_relevance_execution_release(
            release,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
        )
        return RelevanceExecutionReleaseBundle(
            release,
            artifact_reference(
                artifact_type="relevance_execution_release",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def persist_cancellation(
        self,
        *,
        entry_bundle: RelevanceScreeningEntryBundle,
        decision_bundle: RelevanceModelAccessDecisionBundle,
        release_bundle: RelevanceExecutionReleaseBundle,
        cancellation: RelevanceModelAccessCancellation,
    ) -> RelevanceModelAccessCancellationBundle:
        validate_relevance_model_access_cancellation(
            cancellation,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
            release_bundle=release_bundle,
        )
        path = self._cancellation_path(
            cancellation.task_id,
            cancellation.relevance_execution_release_id,
        )
        artifact = self._persist(
            path=path,
            payload=cancellation.to_dict(),
            schema="relevance_model_access_cancellation.schema.json",
            artifact_type="relevance_model_access_cancellation",
        )
        return RelevanceModelAccessCancellationBundle(cancellation, artifact)

    def load_cancellation(
        self,
        *,
        entry_bundle: RelevanceScreeningEntryBundle,
        decision_bundle: RelevanceModelAccessDecisionBundle,
        release_bundle: RelevanceExecutionReleaseBundle,
    ) -> RelevanceModelAccessCancellationBundle:
        release = release_bundle.release
        path = self._cancellation_path(
            release.task_id,
            release.relevance_execution_release_id,
        )
        payload, content = self._load(
            path=path,
            schema="relevance_model_access_cancellation.schema.json",
        )
        cancellation = _cancellation_from_dict(payload)
        validate_relevance_model_access_cancellation(
            cancellation,
            entry_bundle=entry_bundle,
            decision_bundle=decision_bundle,
            release_bundle=release_bundle,
        )
        return RelevanceModelAccessCancellationBundle(
            cancellation,
            artifact_reference(
                artifact_type="relevance_model_access_cancellation",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _persist(
        self,
        *,
        path: Path,
        payload: Mapping[str, Any],
        schema: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        directory = path.parent
        self._root.mkdir(mode=0o700, parents=True, exist_ok=True)
        ensure_private_directory_chain(
            self._root,
            directory,
            error_type=RelevanceAccessError,
            invalid_directory_message="Relevance access Store directory is unsafe",
            create=True,
        )
        content = _canonical(payload)
        _validate_schema(payload, self._schemas / schema)
        _reject_sensitive(content)
        with FileLock(
            directory / ".store.lock",
            error_type=RelevanceAccessError,
            invalid_lock_message="Relevance access Store lock is unsafe",
        ):
            if path.exists():
                existing_payload, existing_content = _read_private(path)
                if existing_payload != dict(payload) or existing_content != content:
                    raise RelevanceAccessError(
                        "Relevance access identity collided with different content"
                    )
            else:
                write_private(path, content)
                fsync_directory(directory)
        return artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )

    def _load(self, *, path: Path, schema: str) -> tuple[dict[str, Any], bytes]:
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=RelevanceAccessError,
            invalid_directory_message="Relevance access Store directory is unsafe",
            create=False,
        )
        payload, content = _read_private(path)
        _validate_schema(payload, self._schemas / schema)
        _reject_sensitive(content)
        return payload, content

    def _decision_path(self, task_id: str, entry_id: str) -> Path:
        _path_identity(task_id, entry_id=entry_id)
        return (
            self._root
            / task_id
            / "relevance"
            / "access_decisions"
            / entry_id
            / "relevance_model_access_decision.json"
        )

    def _release_path(self, task_id: str, release_id: str) -> Path:
        _path_identity(task_id, release_id=release_id)
        return (
            self._root
            / task_id
            / "relevance"
            / "execution_releases"
            / release_id
            / "relevance_execution_release.json"
        )

    def _cancellation_path(self, task_id: str, release_id: str) -> Path:
        _path_identity(task_id, release_id=release_id)
        return (
            self._root
            / task_id
            / "relevance"
            / "access_cancellations"
            / release_id
            / "relevance_model_access_cancellation.json"
        )


def _decision_from_dict(payload: Mapping[str, Any]) -> RelevanceModelAccessDecision:
    try:
        return RelevanceModelAccessDecision(
            schema_version=str(payload["schema_version"]),
            relevance_access_decision_id=str(payload["relevance_access_decision_id"]),
            decision_sha256=str(payload["decision_sha256"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            relevance_entry_id=str(payload["relevance_entry_id"]),
            relevance_entry_artifact=dict(payload["relevance_entry_artifact"]),
            relevance_workflow_id=str(payload["relevance_workflow_id"]),
            research_question_node_id=str(payload["research_question_node_id"]),
            research_question_node_sha256=str(payload["research_question_node_sha256"]),
            ordered_record_sha256=str(payload["ordered_record_sha256"]),
            record_count=int(payload["record_count"]),
            relevance_runtime_registry_sha256=str(
                payload["relevance_runtime_registry_sha256"]
            ),
            capability_descriptor_sha256=str(payload["capability_descriptor_sha256"]),
            proposal_prompt_version=str(payload["proposal_prompt_version"]),
            blind_review_prompt_version=str(payload["blind_review_prompt_version"]),
            review_mapper_name=str(payload["review_mapper_name"]),
            review_mapper_version=str(payload["review_mapper_version"]),
            review_mapper_truth_table_sha256=str(
                payload["review_mapper_truth_table_sha256"]
            ),
            action=RelevanceModelAccessAction(str(payload["action"])),
            researcher_id=str(payload["researcher_id"]),
            researcher_assurance=str(payload["researcher_assurance"]),
            decision_reason=str(payload["decision_reason"]),
            confirmations={
                str(key): value
                for key, value in dict(payload["confirmations"]).items()
            },
            model_plan=_model_plan_from_payload(payload["model_plan"]),
            model_plan_sha256=str(payload["model_plan_sha256"]),
            independent_review_minimum=str(payload["independent_review_minimum"]),
            runtime_verifiable_model_identity=bool(
                payload["runtime_verifiable_model_identity"]
            ),
            decided_at_utc=str(payload["decided_at_utc"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RelevanceAccessError("Malformed Relevance access decision") from error


def _release_from_dict(payload: Mapping[str, Any]) -> RelevanceExecutionRelease:
    try:
        return RelevanceExecutionRelease(
            schema_version=str(payload["schema_version"]),
            relevance_execution_release_id=str(
                payload["relevance_execution_release_id"]
            ),
            relevance_execution_release_sha256=str(
                payload["relevance_execution_release_sha256"]
            ),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            source_control_revision=int(payload["source_control_revision"]),
            source_control_event_sha256=str(payload["source_control_event_sha256"]),
            relevance_entry_id=str(payload["relevance_entry_id"]),
            relevance_entry_artifact=dict(payload["relevance_entry_artifact"]),
            relevance_access_decision_id=str(payload["relevance_access_decision_id"]),
            relevance_access_decision_artifact=dict(
                payload["relevance_access_decision_artifact"]
            ),
            relevance_workflow_id=str(payload["relevance_workflow_id"]),
            research_question_node_id=str(payload["research_question_node_id"]),
            research_question_node_sha256=str(payload["research_question_node_sha256"]),
            ordered_record_sha256=str(payload["ordered_record_sha256"]),
            relevance_runtime_registry_sha256=str(
                payload["relevance_runtime_registry_sha256"]
            ),
            capability_descriptor_sha256=str(payload["capability_descriptor_sha256"]),
            proposal_prompt_version=str(payload["proposal_prompt_version"]),
            blind_review_prompt_version=str(payload["blind_review_prompt_version"]),
            review_mapper_name=str(payload["review_mapper_name"]),
            review_mapper_version=str(payload["review_mapper_version"]),
            review_mapper_truth_table_sha256=str(
                payload["review_mapper_truth_table_sha256"]
            ),
            model_plan=_model_plan_from_payload(payload["model_plan"]),
            model_plan_sha256=str(payload["model_plan_sha256"]),
            independent_review_minimum=str(payload["independent_review_minimum"]),
            runtime_verifiable_model_identity=bool(
                payload["runtime_verifiable_model_identity"]
            ),
            stage_sequence=tuple(str(item) for item in payload["stage_sequence"]),
            single_use=bool(payload["single_use"]),
            no_network=bool(payload["no_network"]),
            release_status=str(payload["release_status"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RelevanceAccessError("Malformed Relevance execution release") from error


def _cancellation_from_dict(
    payload: Mapping[str, Any],
) -> RelevanceModelAccessCancellation:
    try:
        cancellation = RelevanceModelAccessCancellation(
            schema_version=str(payload["schema_version"]),
            relevance_access_cancellation_id=str(
                payload["relevance_access_cancellation_id"]
            ),
            cancellation_sha256=str(payload["cancellation_sha256"]),
            task_id=str(payload["task_id"]),
            control_session_id=str(payload["control_session_id"]),
            relevance_entry_id=str(payload["relevance_entry_id"]),
            relevance_entry_artifact=dict(payload["relevance_entry_artifact"]),
            relevance_access_decision_id=str(payload["relevance_access_decision_id"]),
            relevance_access_decision_artifact=dict(
                payload["relevance_access_decision_artifact"]
            ),
            relevance_execution_release_id=str(
                payload["relevance_execution_release_id"]
            ),
            relevance_execution_release_sha256=str(
                payload["relevance_execution_release_sha256"]
            ),
            relevance_execution_release_artifact=dict(
                payload["relevance_execution_release_artifact"]
            ),
            researcher_id=str(payload["researcher_id"]),
            researcher_assurance=str(payload["researcher_assurance"]),
            cancellation_reason=str(payload["cancellation_reason"]),
            confirmation={
                str(key): value
                for key, value in dict(payload["confirmation"]).items()
            },
            cancelled_at_utc=str(payload["cancelled_at_utc"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RelevanceAccessError("Malformed Relevance access cancellation") from error
    if not _CANCELLATION_ID.fullmatch(
        cancellation.relevance_access_cancellation_id
    ):
        raise RelevanceAccessError("Invalid Relevance access cancellation identity")
    return cancellation


def _model_plan(
    value: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    require_executors: bool,
) -> dict[str, tuple[RelevanceStageExecutor, ...]]:
    if set(value) != set(RELEVANCE_MODEL_STAGES):
        raise RelevanceAccessError("Relevance model plan requires two exact stages")
    output: dict[str, tuple[RelevanceStageExecutor, ...]] = {}
    for stage in RELEVANCE_MODEL_STAGES:
        raw_executors = value[stage]
        if isinstance(raw_executors, (str, bytes)) or not isinstance(
            raw_executors, Sequence
        ):
            raise RelevanceAccessError("Relevance stage executor list is invalid")
        if (require_executors and not raw_executors) or len(raw_executors) > 8:
            raise RelevanceAccessError(
                "Approved Relevance stages require 1-8 allowed executors"
            )
        if not require_executors and raw_executors:
            raise RelevanceAccessError("Rejected Relevance access cannot retain executors")
        executors: list[RelevanceStageExecutor] = []
        for raw in raw_executors:
            if not isinstance(raw, Mapping):
                raise RelevanceAccessError("Relevance executor must be an object")
            expected = {
                "model_provider_label",
                "model_name_label",
                "host_client_label",
            }
            observed_fields = set(raw)
            if observed_fields != expected and observed_fields != expected | {
                "executor_identity_sha256"
            }:
                raise RelevanceAccessError("Relevance executor fields are invalid")
            provider = _required_text(str(raw["model_provider_label"]), "provider")
            model = _required_text(str(raw["model_name_label"]), "model")
            client = _required_text(str(raw["host_client_label"]), "client")
            try:
                identity = model_executor_identity(
                    model_provider_label=provider,
                    model_name_label=model,
                    host_client_label=client,
                )
            except ModelActionHandoffError as error:
                raise RelevanceAccessError(str(error)) from error
            if raw.get("executor_identity_sha256", identity) != identity:
                raise RelevanceAccessError("Relevance executor identity drifted")
            executors.append(RelevanceStageExecutor(provider, model, client, identity))
        if len({item.executor_identity_sha256 for item in executors}) != len(executors):
            raise RelevanceAccessError("Relevance executor allowlist contains duplicates")
        output[stage] = tuple(executors)
    return output


def _model_plan_from_payload(value: object) -> dict[str, tuple[RelevanceStageExecutor, ...]]:
    if not isinstance(value, Mapping):
        raise RelevanceAccessError("Relevance model plan is invalid")
    require_executors = any(bool(value.get(stage)) for stage in RELEVANCE_MODEL_STAGES)
    return _model_plan(value, require_executors=require_executors)


def _model_plan_payload(
    value: Mapping[str, Sequence[RelevanceStageExecutor]],
) -> dict[str, list[dict[str, str]]]:
    return {
        stage: [executor.to_dict() for executor in value[stage]]
        for stage in RELEVANCE_MODEL_STAGES
    }


def _confirmations(value: Mapping[str, bool]) -> dict[str, bool]:
    if set(value) != set(RELEVANCE_MODEL_ACCESS_CONFIRMATIONS):
        raise RelevanceAccessError(
            "Relevance model access requires every exact confirmation"
        )
    if any(type(item) is not bool for item in value.values()):
        raise RelevanceAccessError("Relevance access confirmations must be boolean")
    return {key: value[key] for key in RELEVANCE_MODEL_ACCESS_CONFIRMATIONS}


def _required_text(value: str, label: str) -> str:
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > 500:
        raise RelevanceAccessError(f"{label} must contain 1-500 characters")
    return normalized


def _validate_utc(value: str) -> None:
    from datetime import datetime

    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise RelevanceAccessError("decided_at_utc must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RelevanceAccessError("decided_at_utc must include a UTC offset")


def _path_identity(
    task_id: str,
    *,
    entry_id: str | None = None,
    release_id: str | None = None,
) -> None:
    if not _TASK_ID.fullmatch(task_id):
        raise RelevanceAccessError("Invalid Relevance access task identity")
    if entry_id is not None and not _ENTRY_ID.fullmatch(entry_id):
        raise RelevanceAccessError("Invalid Relevance entry identity")
    if release_id is not None and not _RELEASE_ID.fullmatch(release_id):
        raise RelevanceAccessError("Invalid Relevance release identity")


def _sha(value: str, label: str) -> None:
    if len(value) != 64 or any(item not in "0123456789abcdef" for item in value):
        raise RelevanceAccessError(f"{label} must be lowercase SHA-256")


def _sha256(payload: Mapping[str, Any] | list[Any]) -> str:
    return hashlib.sha256(
        canonical_json_bytes(
            payload,
            error_type=RelevanceAccessError,
            error_message="Relevance access JSON cannot be canonicalized",
        )
    ).hexdigest()


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=RelevanceAccessError,
        error_message="Relevance access JSON cannot be canonicalized",
    )


def _read_private(path: Path) -> tuple[dict[str, Any], bytes]:
    descriptor: int | None = None
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise OSError
        with os.fdopen(descriptor, "rb", closefd=True) as handle:
            descriptor = None
            content = handle.read()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RelevanceAccessError("Relevance access Artifact is unsafe") from error
    finally:
        if descriptor is not None:
            os.close(descriptor)
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise RelevanceAccessError("Relevance access Artifact is not canonical JSON")
    return payload, content


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=RelevanceAccessError,
        invalid_json_message="Relevance access Artifact is invalid JSON",
        sensitive_field_message="Relevance access Artifact contains a credential field",
        nesting_message="Relevance access Artifact nesting is unsafe",
    )


def _validate_schema(payload: Mapping[str, Any], path: Path) -> None:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(
            dict(payload)
        )
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise RelevanceAccessError(
            f"Relevance access failed Schema validation: {path.name}"
        ) from error
