"""Deterministic request and receipt Artifacts for Codex Host model handoff."""

from __future__ import annotations

import hashlib
import json
import math
import re
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.models import ControlAction, ControlEvent
from pca_research_agent.dispatcher.binding import (
    SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR,
)
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    ClaimDirectionHostRuntimeError,
    validate_claim_direction_host_runtime_preflight,
    validate_claude_code_host_runtime_profile,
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
_REQUEST_ID_PATTERN = re.compile(r"^model_action_request_[0-9a-f]{16}$")
_RECEIPT_ID_PATTERN = re.compile(r"^model_action_receipt_[0-9a-f]{16}$")
_EXPECTED_STAGES = {
    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: ("EvidenceDeliveryScopeProposal",),
    ControlAction.CLASSIFY_REQUEST: ("SemanticDispatchClassification",),
    ControlAction.DECOMPOSE: ("Intent", "QuestionGraph", "ScientificReview"),
    ControlAction.FOCUS_SELECT: (
        "FocusedSelection",
        "FocusedScientificReview",
    ),
    ControlAction.AUTHOR_EVIDENCE_ENTRY: (
        "EvidenceEntryCandidate",
        "EvidenceEntryScientificReview",
    ),
    ControlAction.EXECUTE_RELEVANCE_PROPOSAL: ("RelevanceProposal",),
    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: ("RelevanceScientificReview",),
    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: ("ExplicitClaimProposal",),
    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: ("ExplicitClaimFormulationReview",),
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: ("ClaimDirectionBatchProposal",),
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: ("ClaimDirectionBatchReview",),
    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: ("FocusedDeliveryScopeProposal",),
    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: ("DeliveryScopeIndependentReview",),
    ControlAction.SUBMIT_REPORT_PROPOSAL: ("ResearchTaskReportProposal",),
    ControlAction.FINALIZE_REPORT_REVIEW: ("ResearchTaskReportIndependentReview",),
}
_REQUEST_VERSION_BY_ACTION = {
    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: "0.7.0",
    ControlAction.CLASSIFY_REQUEST: "0.8.0",
    ControlAction.DECOMPOSE: "0.1.0",
    ControlAction.FOCUS_SELECT: "0.1.0",
    ControlAction.AUTHOR_EVIDENCE_ENTRY: "0.2.0",
    ControlAction.EXECUTE_RELEVANCE_PROPOSAL: "0.3.0",
    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: "0.3.0",
    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: "0.4.0",
    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: "0.4.0",
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: "0.5.0",
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: "0.5.0",
    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: "0.7.0",
    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: "0.7.0",
    ControlAction.SUBMIT_REPORT_PROPOSAL: "0.7.0",
    ControlAction.FINALIZE_REPORT_REVIEW: "0.7.0",
}
_CONTROL_VERSION_BY_ACTION = {
    ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: "10.0.0",
    ControlAction.CLASSIFY_REQUEST: "11.0.0",
    ControlAction.DECOMPOSE: "4.0.0",
    ControlAction.FOCUS_SELECT: "4.0.0",
    ControlAction.AUTHOR_EVIDENCE_ENTRY: "5.0.0",
    ControlAction.EXECUTE_RELEVANCE_PROPOSAL: "7.0.0",
    ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: "7.0.0",
    ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: "8.0.0",
    ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: "8.0.0",
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL: "9.0.0",
    ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW: "9.0.0",
    ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: "10.0.0",
    ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: "10.0.0",
    ControlAction.SUBMIT_REPORT_PROPOSAL: "10.0.0",
    ControlAction.FINALIZE_REPORT_REVIEW: "10.0.0",
}
_ATTEMPT_PREFIX_BY_REQUEST_VERSION = {
    "0.1.0": "m4e",
    "0.2.0": "m4f",
    "0.3.0": "m4i",
    "0.4.0": "m4j",
    "0.5.0": "m4k",
    "0.6.0": "m4k",
    "0.7.0": "m5",
    "0.8.0": "m5",
}
_LEGACY_HOST_ACTIONS = frozenset(
    {
        ControlAction.DECOMPOSE,
        ControlAction.FOCUS_SELECT,
        ControlAction.AUTHOR_EVIDENCE_ENTRY,
    }
)
_RELEVANCE_HOST_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_RELEVANCE_PROPOSAL,
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
    }
)
_EXPLICIT_CLAIM_HOST_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL,
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
    }
)
_CLAIM_DIRECTION_HOST_ACTIONS = frozenset(
    {
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL,
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
    }
)
_TASK_COMPLETION_HOST_ACTIONS = frozenset(
    {
        ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL,
        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL,
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        ControlAction.SUBMIT_REPORT_PROPOSAL,
        ControlAction.FINALIZE_REPORT_REVIEW,
    }
)
_SEMANTIC_DISPATCH_HOST_ACTIONS = frozenset({ControlAction.CLASSIFY_REQUEST})
_INDEPENDENCE_RANK = {
    "SAME_SESSION_NOT_INDEPENDENT": 1,
    "SEPARATE_CALL_SELF_ASSERTED": 2,
    "DISTINCT_SESSION_SELF_ASSERTED": 3,
    "SAME_EXECUTOR_DIFFERENT_ASSERTED_SESSION": 3,
    "DISTINCT_MODEL_FAMILY_SELF_ASSERTED": 4,
}


class ModelActionHandoffError(RuntimeError):
    """Raised when a Host model-action Artifact cannot be trusted."""


def model_executor_identity(
    *,
    model_provider_label: str,
    model_name_label: str,
    host_client_label: str,
) -> str:
    """Hash the stable, self-asserted Host executor labels."""

    payload = {
        "host_client_label": _label(host_client_label, "host_client_label"),
        "model_name_label": _label(model_name_label, "model_name_label"),
        "model_provider_label": _label(
            model_provider_label,
            "model_provider_label",
        ),
    }
    return hashlib.sha256(_canonical(payload)).hexdigest()


def build_model_action_request(
    *,
    task_id: str,
    control_session_id: str,
    action_type: ControlAction,
    action_key_sha256: str,
    child_attempt_label: str,
    context_payload_sha256: str,
    control_session_artifact: Mapping[str, Any],
    control_session_request_sha256: str,
    action_predecessor_artifact: Mapping[str, Any] | None,
    registry_identities: Mapping[str, str],
    preexisting_result_ids: Sequence[str],
    model_executor_identity_sha256: str,
) -> dict[str, Any]:
    """Build one timestamp-free Host model-action request."""

    if action_type not in _LEGACY_HOST_ACTIONS:
        raise ModelActionHandoffError("Host model-action request action is unsupported")
    normalized_ids = sorted(
        {_identity(value, "preexisting_result_id") for value in preexisting_result_ids}
    )
    normalized_registries = {
        _registry_name(name): _sha256(value, f"registry_identities.{name}")
        for name, value in sorted(registry_identities.items())
    }
    if not normalized_registries:
        raise ModelActionHandoffError("Host model-action request requires Registry identities")
    payload: dict[str, Any] = {
        "schema_version": _REQUEST_VERSION_BY_ACTION[action_type],
        "model_action_request_id": "",
        "task_id": _task_id(task_id),
        "control_session_id": _control_session_id(control_session_id),
        "action_type": action_type.value,
        "action_key_sha256": _sha256(action_key_sha256, "action_key_sha256"),
        "child_attempt_label": child_attempt_label,
        "context_payload_sha256": _sha256(
            context_payload_sha256,
            "context_payload_sha256",
        ),
        "control_session_artifact": dict(control_session_artifact),
        "control_session_request_sha256": _sha256(
            control_session_request_sha256,
            "control_session_request_sha256",
        ),
        "action_predecessor_artifact": (
            dict(action_predecessor_artifact) if action_predecessor_artifact is not None else None
        ),
        "registry_identities": normalized_registries,
        "preexisting_result_ids": normalized_ids,
        "preexisting_result_ids_sha256": hashlib.sha256(
            _canonical({"preexisting_result_ids": normalized_ids})
        ).hexdigest(),
        "expected_stage_names": list(_EXPECTED_STAGES[action_type]),
        "model_executor_identity_sha256": _sha256(
            model_executor_identity_sha256,
            "model_executor_identity_sha256",
        ),
    }
    payload["model_action_request_id"] = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    return payload


def build_semantic_dispatch_model_action_request(
    *,
    task_id: str,
    control_session_id: str,
    action_key_sha256: str,
    child_attempt_label: str,
    context_payload_sha256: str,
    control_session_artifact: Mapping[str, Any],
    control_session_request_sha256: str,
    semantic_dispatcher_identity_sha256: str,
    semantic_classification_contract_sha256: str,
    minimum_automatic_decomposition_confidence: float,
    model_executor_identity_sha256: str,
) -> dict[str, Any]:
    """Build one offline-only M5 semantic classification request."""

    if (
        isinstance(minimum_automatic_decomposition_confidence, bool)
        or not math.isfinite(minimum_automatic_decomposition_confidence)
        or not 0.0 <= minimum_automatic_decomposition_confidence <= 1.0
    ):
        raise ModelActionHandoffError("Semantic dispatch confidence floor is invalid")
    registries = {
        "semantic_classification_contract": _sha256(
            semantic_classification_contract_sha256,
            "semantic_classification_contract_sha256",
        ),
        "semantic_dispatcher_identity": _sha256(
            semantic_dispatcher_identity_sha256,
            "semantic_dispatcher_identity_sha256",
        ),
    }
    payload: dict[str, Any] = {
        "schema_version": "0.8.0",
        "model_action_request_id": "",
        "task_id": _task_id(task_id),
        "control_session_id": _control_session_id(control_session_id),
        "action_type": ControlAction.CLASSIFY_REQUEST.value,
        "action_key_sha256": _sha256(action_key_sha256, "action_key_sha256"),
        "child_attempt_label": child_attempt_label,
        "context_payload_sha256": _sha256(
            context_payload_sha256,
            "context_payload_sha256",
        ),
        "control_session_artifact": dict(control_session_artifact),
        "control_session_request_sha256": _sha256(
            control_session_request_sha256,
            "control_session_request_sha256",
        ),
        "action_predecessor_artifact": None,
        "registry_identities": registries,
        "preexisting_result_ids": [],
        "preexisting_result_ids_sha256": hashlib.sha256(
            _canonical({"preexisting_result_ids": []})
        ).hexdigest(),
        "expected_stage_names": list(_EXPECTED_STAGES[ControlAction.CLASSIFY_REQUEST]),
        "model_executor_identity_sha256": _sha256(
            model_executor_identity_sha256,
            "model_executor_identity_sha256",
        ),
        "semantic_dispatcher_identity_sha256": registries["semantic_dispatcher_identity"],
        "semantic_classification_contract_sha256": registries["semantic_classification_contract"],
        "minimum_automatic_decomposition_confidence": float(
            minimum_automatic_decomposition_confidence
        ),
        "automatic_decomposition_request_kinds": [
            "BROAD_RESEARCH",
            "ANALYSIS_TASK",
        ],
        "semantic_classification_attempt_limit": 1,
        "operator_identity_assurance": "OPERATOR_ATTESTED_NO_PROFILE_VALIDATOR",
        "no_network": True,
        "live_model_access_authorized": False,
    }
    payload["model_action_request_id"] = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    return payload


def build_task_completion_model_action_request(
    *,
    task_id: str,
    control_session_id: str,
    action_type: ControlAction,
    action_key_sha256: str,
    child_attempt_label: str,
    context_payload_sha256: str,
    control_session_artifact: Mapping[str, Any],
    control_session_request_sha256: str,
    context_id: str,
    context_artifact: Mapping[str, Any],
    registry_identities: Mapping[str, str],
    model_executor_identity_sha256: str,
    independence_predecessor: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an M5 request without granting live model execution authority."""

    if action_type not in _TASK_COMPLETION_HOST_ACTIONS:
        raise ModelActionHandoffError(
            "Task-completion Host model-action request action is unsupported"
        )
    normalized_registries = {
        _registry_name(name): _sha256(value, f"registry_identities.{name}")
        for name, value in sorted(registry_identities.items())
    }
    if not normalized_registries:
        raise ModelActionHandoffError("Task-completion Host request requires Registry identities")
    is_review = action_type in {
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        ControlAction.FINALIZE_REPORT_REVIEW,
    }
    predecessor = (
        _normalize_independence_predecessor(independence_predecessor) if is_review else None
    )
    if not is_review and independence_predecessor is not None:
        raise ModelActionHandoffError(
            "Task-completion proposal cannot bind an independence predecessor"
        )
    payload: dict[str, Any] = {
        "schema_version": "0.7.0",
        "model_action_request_id": "",
        "task_id": _task_id(task_id),
        "control_session_id": _control_session_id(control_session_id),
        "action_type": action_type.value,
        "action_key_sha256": _sha256(action_key_sha256, "action_key_sha256"),
        "child_attempt_label": child_attempt_label,
        "context_payload_sha256": _sha256(
            context_payload_sha256,
            "context_payload_sha256",
        ),
        "control_session_artifact": dict(control_session_artifact),
        "control_session_request_sha256": _sha256(
            control_session_request_sha256,
            "control_session_request_sha256",
        ),
        "action_predecessor_artifact": dict(context_artifact),
        "registry_identities": normalized_registries,
        "preexisting_result_ids": [],
        "preexisting_result_ids_sha256": hashlib.sha256(
            _canonical({"preexisting_result_ids": []})
        ).hexdigest(),
        "expected_stage_names": list(_EXPECTED_STAGES[action_type]),
        "model_executor_identity_sha256": _sha256(
            model_executor_identity_sha256,
            "model_executor_identity_sha256",
        ),
        "task_completion_context_id": _identity(
            context_id,
            "task_completion_context_id",
        ),
        "task_completion_context_artifact": dict(context_artifact),
        "task_completion_independence_predecessor": predecessor,
        "independent_review_minimum": ("DISTINCT_SESSION_SELF_ASSERTED" if is_review else None),
        "no_network": True,
        "live_model_access_authorized": False,
    }
    payload["model_action_request_id"] = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    return payload


def build_relevance_model_action_request(
    *,
    task_id: str,
    control_session_id: str,
    action_type: ControlAction,
    action_key_sha256: str,
    child_attempt_label: str,
    context_payload_sha256: str,
    control_session_artifact: Mapping[str, Any],
    control_session_request_sha256: str,
    action_predecessor_artifact: Mapping[str, Any],
    registry_identities: Mapping[str, str],
    preexisting_result_ids: Sequence[str],
    model_executor_identity_sha256: str,
    relevance_entry_id: str,
    relevance_entry_artifact: Mapping[str, Any],
    relevance_access_decision_id: str,
    relevance_access_decision_artifact: Mapping[str, Any],
    relevance_execution_release_sha256: str,
    relevance_execution_release_artifact: Mapping[str, Any],
    relevance_workflow_id: str,
    approved_stage_executor_identities: Sequence[str],
    model_plan_sha256: str,
    independent_review_minimum: str,
    external_data_artifact: Mapping[str, Any],
    review_mapper_name: str,
    review_mapper_version: str,
    review_mapper_truth_table_sha256: str,
) -> dict[str, Any]:
    """Build one stage-specific M4i request before exposing abstract data."""

    if action_type not in _RELEVANCE_HOST_ACTIONS:
        raise ModelActionHandoffError("Relevance Host model-action request action is unsupported")
    normalized_ids = sorted(
        {_identity(value, "preexisting_result_id") for value in preexisting_result_ids}
    )
    normalized_registries = {
        _registry_name(name): _sha256(value, f"registry_identities.{name}")
        for name, value in sorted(registry_identities.items())
    }
    required_registries = {
        "capability_descriptor",
        "relevance_runtime_registry",
        "review_mapper_truth_table",
    }
    if not required_registries <= set(normalized_registries):
        raise ModelActionHandoffError("Relevance Host request lacks exact Registry identities")
    allowlist = sorted(
        {
            _sha256(value, "approved_stage_executor_identity")
            for value in approved_stage_executor_identities
        }
    )
    executor_identity = _sha256(
        model_executor_identity_sha256,
        "model_executor_identity_sha256",
    )
    if not allowlist or executor_identity not in allowlist:
        raise ModelActionHandoffError(
            "Prepared Relevance executor is not in the approved stage allowlist"
        )
    payload: dict[str, Any] = {
        "schema_version": "0.3.0",
        "model_action_request_id": "",
        "task_id": _task_id(task_id),
        "control_session_id": _control_session_id(control_session_id),
        "action_type": action_type.value,
        "action_key_sha256": _sha256(action_key_sha256, "action_key_sha256"),
        "child_attempt_label": child_attempt_label,
        "context_payload_sha256": _sha256(
            context_payload_sha256,
            "context_payload_sha256",
        ),
        "control_session_artifact": dict(control_session_artifact),
        "control_session_request_sha256": _sha256(
            control_session_request_sha256,
            "control_session_request_sha256",
        ),
        "action_predecessor_artifact": dict(action_predecessor_artifact),
        "registry_identities": normalized_registries,
        "preexisting_result_ids": normalized_ids,
        "preexisting_result_ids_sha256": hashlib.sha256(
            _canonical({"preexisting_result_ids": normalized_ids})
        ).hexdigest(),
        "expected_stage_names": list(_EXPECTED_STAGES[action_type]),
        "model_executor_identity_sha256": executor_identity,
        "relevance_entry_id": _identity(relevance_entry_id, "relevance_entry_id"),
        "relevance_entry_artifact": dict(relevance_entry_artifact),
        "relevance_access_decision_id": _identity(
            relevance_access_decision_id,
            "relevance_access_decision_id",
        ),
        "relevance_access_decision_artifact": dict(relevance_access_decision_artifact),
        "relevance_execution_release_sha256": _sha256(
            relevance_execution_release_sha256,
            "relevance_execution_release_sha256",
        ),
        "relevance_execution_release_artifact": dict(relevance_execution_release_artifact),
        "relevance_workflow_id": _identity(
            relevance_workflow_id,
            "relevance_workflow_id",
        ),
        "approved_stage_executor_identities": allowlist,
        "approved_stage_executor_identities_sha256": hashlib.sha256(
            _canonical({"approved_stage_executor_identities": allowlist})
        ).hexdigest(),
        "model_plan_sha256": _sha256(model_plan_sha256, "model_plan_sha256"),
        "independent_review_minimum": _identity(
            independent_review_minimum,
            "independent_review_minimum",
        ),
        "external_data_artifact": dict(external_data_artifact),
        "no_network": True,
        "review_mapper_name": _identity(review_mapper_name, "review_mapper_name"),
        "review_mapper_version": _identity(
            review_mapper_version,
            "review_mapper_version",
        ),
        "review_mapper_truth_table_sha256": _sha256(
            review_mapper_truth_table_sha256,
            "review_mapper_truth_table_sha256",
        ),
    }
    payload["model_action_request_id"] = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    return payload


def build_explicit_claim_model_action_request(
    *,
    task_id: str,
    control_session_id: str,
    action_type: ControlAction,
    action_key_sha256: str,
    child_attempt_label: str,
    context_payload_sha256: str,
    control_session_artifact: Mapping[str, Any],
    control_session_request_sha256: str,
    action_predecessor_artifact: Mapping[str, Any],
    registry_identities: Mapping[str, str],
    preexisting_result_ids: Sequence[str],
    model_executor_identity_sha256: str,
    explicit_claim_entry_id: str,
    explicit_claim_entry_artifact: Mapping[str, Any],
    explicit_claim_access_decision_id: str,
    explicit_claim_access_decision_artifact: Mapping[str, Any],
    explicit_claim_execution_release_sha256: str,
    explicit_claim_execution_release_artifact: Mapping[str, Any],
    inner_explicit_claim_workflow_id: str,
    managed_contract_sha256: str,
    release_stage_leg_sha256: str,
    approved_stage_executor_identities: Sequence[str],
    model_plan_sha256: str,
    independent_review_minimum: str,
    external_data_artifact: Mapping[str, Any],
    explicit_claim_proposal_artifact: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build one M4j Host request before exposing abstracts or proposals."""

    if action_type not in _EXPLICIT_CLAIM_HOST_ACTIONS:
        raise ModelActionHandoffError(
            "Explicit Claim Host model-action request action is unsupported"
        )
    normalized_ids = sorted(
        {_identity(value, "preexisting_result_id") for value in preexisting_result_ids}
    )
    normalized_registries = {
        _registry_name(name): _sha256(value, f"registry_identities.{name}")
        for name, value in sorted(registry_identities.items())
    }
    if "managed_explicit_claim_contract" not in normalized_registries:
        raise ModelActionHandoffError(
            "Explicit Claim Host request lacks its managed contract identity"
        )
    allowlist = sorted(
        {
            _sha256(value, "approved_stage_executor_identity")
            for value in approved_stage_executor_identities
        }
    )
    executor_identity = _sha256(
        model_executor_identity_sha256,
        "model_executor_identity_sha256",
    )
    if not allowlist or executor_identity not in allowlist:
        raise ModelActionHandoffError(
            "Prepared Explicit Claim executor is not in the approved allowlist"
        )
    is_review = action_type is (ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW)
    proposal_artifact = (
        dict(explicit_claim_proposal_artifact)
        if explicit_claim_proposal_artifact is not None
        else None
    )
    if is_review != (proposal_artifact is not None):
        raise ModelActionHandoffError(
            "Explicit Claim review alone must bind the exact Proposal Artifact"
        )
    payload: dict[str, Any] = {
        "schema_version": "0.4.0",
        "model_action_request_id": "",
        "task_id": _task_id(task_id),
        "control_session_id": _control_session_id(control_session_id),
        "action_type": action_type.value,
        "action_key_sha256": _sha256(action_key_sha256, "action_key_sha256"),
        "child_attempt_label": child_attempt_label,
        "context_payload_sha256": _sha256(context_payload_sha256, "context_payload_sha256"),
        "control_session_artifact": dict(control_session_artifact),
        "control_session_request_sha256": _sha256(
            control_session_request_sha256,
            "control_session_request_sha256",
        ),
        "action_predecessor_artifact": dict(action_predecessor_artifact),
        "registry_identities": normalized_registries,
        "preexisting_result_ids": normalized_ids,
        "preexisting_result_ids_sha256": hashlib.sha256(
            _canonical({"preexisting_result_ids": normalized_ids})
        ).hexdigest(),
        "expected_stage_names": list(_EXPECTED_STAGES[action_type]),
        "model_executor_identity_sha256": executor_identity,
        "explicit_claim_entry_id": _identity(explicit_claim_entry_id, "explicit_claim_entry_id"),
        "explicit_claim_entry_artifact": dict(explicit_claim_entry_artifact),
        "explicit_claim_access_decision_id": _identity(
            explicit_claim_access_decision_id,
            "explicit_claim_access_decision_id",
        ),
        "explicit_claim_access_decision_artifact": dict(explicit_claim_access_decision_artifact),
        "explicit_claim_execution_release_sha256": _sha256(
            explicit_claim_execution_release_sha256,
            "explicit_claim_execution_release_sha256",
        ),
        "explicit_claim_execution_release_artifact": dict(
            explicit_claim_execution_release_artifact
        ),
        "inner_explicit_claim_workflow_id": _identity(
            inner_explicit_claim_workflow_id,
            "inner_explicit_claim_workflow_id",
        ),
        "managed_contract_sha256": _sha256(managed_contract_sha256, "managed_contract_sha256"),
        "release_stage_leg_sha256": _sha256(release_stage_leg_sha256, "release_stage_leg_sha256"),
        "approved_stage_executor_identities": allowlist,
        "approved_stage_executor_identities_sha256": hashlib.sha256(
            _canonical({"approved_stage_executor_identities": allowlist})
        ).hexdigest(),
        "model_plan_sha256": _sha256(model_plan_sha256, "model_plan_sha256"),
        "independent_review_minimum": _identity(
            independent_review_minimum,
            "independent_review_minimum",
        ),
        "external_data_artifact": dict(external_data_artifact),
        "explicit_claim_proposal_artifact": proposal_artifact,
        "no_network": True,
    }
    payload["model_action_request_id"] = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    return payload


def build_claim_direction_model_action_request(
    *,
    task_id: str,
    control_session_id: str,
    action_type: ControlAction,
    action_key_sha256: str,
    child_attempt_label: str,
    context_payload_sha256: str,
    context_payload_byte_size: int,
    context_payload_input_tokens: int,
    control_session_artifact: Mapping[str, Any],
    control_session_request_sha256: str,
    action_predecessor_artifact: Mapping[str, Any],
    registry_identities: Mapping[str, str],
    preexisting_result_ids: Sequence[str],
    model_executor_identity_sha256: str,
    claim_direction_entry_id: str,
    claim_direction_entry_artifact: Mapping[str, Any],
    claim_direction_access_decision_id: str,
    claim_direction_access_decision_artifact: Mapping[str, Any],
    claim_direction_execution_release_sha256: str,
    claim_direction_execution_release_artifact: Mapping[str, Any],
    claim_direction_attempt_id: str,
    batch_digest: str,
    managed_contract_sha256: str,
    capacity_projection_sha256: str,
    release_stage_leg_sha256: str,
    approved_stage_executor_identities: Sequence[str],
    model_plan_sha256: str,
    independent_review_minimum: str,
    external_data_artifact: Mapping[str, Any],
    claim_direction_proposal_artifact: Mapping[str, Any] | None,
    executor_input_token_ceiling: int,
    executor_max_output_tokens: int,
    requested_max_output_tokens: int,
    output_tokenizer_id: str,
    output_tokenizer_version: str,
    tokenizer_descriptor_sha256: str,
    per_attempt_cost_usd_ceiling: float,
    host_runtime_profile: Mapping[str, Any] | None = None,
    host_runtime_preflight: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one exact M4k stage-root Host request before an attempt is authorized."""

    if action_type not in _CLAIM_DIRECTION_HOST_ACTIONS:
        raise ModelActionHandoffError(
            "Claim Direction Host model-action request action is unsupported"
        )
    normalized_ids = sorted(
        {_identity(value, "preexisting_result_id") for value in preexisting_result_ids}
    )
    normalized_registries = {
        _registry_name(name): _sha256(value, f"registry_identities.{name}")
        for name, value in sorted(registry_identities.items())
    }
    if "managed_claim_direction_contract" not in normalized_registries:
        raise ModelActionHandoffError(
            "Claim Direction Host request lacks its managed contract identity"
        )
    allowlist = sorted(
        {
            _sha256(value, "approved_stage_executor_identity")
            for value in approved_stage_executor_identities
        }
    )
    executor_identity = _sha256(
        model_executor_identity_sha256,
        "model_executor_identity_sha256",
    )
    if not allowlist or executor_identity not in allowlist:
        raise ModelActionHandoffError(
            "Prepared Claim Direction executor is not in the approved allowlist"
        )
    is_review = action_type is ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
    proposal_artifact = (
        dict(claim_direction_proposal_artifact)
        if claim_direction_proposal_artifact is not None
        else None
    )
    if is_review != (proposal_artifact is not None):
        raise ModelActionHandoffError(
            "Claim Direction Review alone must bind the exact Proposal Artifact"
        )
    integer_fields = {
        "context_payload_byte_size": context_payload_byte_size,
        "context_payload_input_tokens": context_payload_input_tokens,
        "executor_input_token_ceiling": executor_input_token_ceiling,
        "executor_max_output_tokens": executor_max_output_tokens,
        "requested_max_output_tokens": requested_max_output_tokens,
    }
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in integer_fields.values()
    ):
        raise ModelActionHandoffError("Claim Direction Host request size or token field is invalid")
    if (
        context_payload_input_tokens > executor_input_token_ceiling
        or requested_max_output_tokens > executor_max_output_tokens
    ):
        raise ModelActionHandoffError(
            "Claim Direction Host request exceeds its approved executor envelope"
        )
    cost_ceiling = float(per_attempt_cost_usd_ceiling)
    if not math.isfinite(cost_ceiling) or not 0 <= cost_ceiling <= 10_000:
        raise ModelActionHandoffError("Claim Direction Host request cost ceiling is invalid")
    if (host_runtime_profile is None) != (host_runtime_preflight is None):
        raise ModelActionHandoffError(
            "Claim Direction R1 request requires both Host profile and preflight"
        )
    request_version = "0.5.0"
    runtime_payload: dict[str, Any] = {}
    if host_runtime_profile is not None and host_runtime_preflight is not None:
        profile = dict(host_runtime_profile)
        preflight = dict(host_runtime_preflight)
        try:
            validate_claude_code_host_runtime_profile(profile)
            validate_claim_direction_host_runtime_preflight(
                preflight,
                profile=profile,
            )
        except ClaimDirectionHostRuntimeError as error:
            raise ModelActionHandoffError(str(error)) from error
        expected_stage = _EXPECTED_STAGES[action_type][0]
        if (
            preflight["task_id"] != task_id
            or preflight["stage_name"] != expected_stage
            or preflight["action_type"] != action_type.value
            or preflight["context_payload_sha256"] != context_payload_sha256
            or preflight["model_executor_identity_sha256"] != executor_identity
            or profile["requested_max_output_tokens"] != requested_max_output_tokens
            or not math.isclose(
                float(profile["host_session_budget_stop_usd"]),
                cost_ceiling,
            )
        ):
            raise ModelActionHandoffError(
                "Claim Direction R1 preflight does not bind the exact Host request"
            )
        request_version = "0.6.0"
        runtime_payload = {
            "host_runtime_profile": profile,
            "host_runtime_profile_sha256": profile["host_runtime_profile_sha256"],
            "host_runtime_preflight": preflight,
            "host_runtime_preflight_sha256": preflight["host_runtime_preflight_sha256"],
            "cost_control_semantics": profile["cost_control_semantics"],
            "host_session_budget_stop_usd": profile["host_session_budget_stop_usd"],
            "hard_pre_request_cost_cap": False,
        }
    payload: dict[str, Any] = {
        "schema_version": request_version,
        "model_action_request_id": "",
        "task_id": _task_id(task_id),
        "control_session_id": _control_session_id(control_session_id),
        "action_type": action_type.value,
        "action_key_sha256": _sha256(action_key_sha256, "action_key_sha256"),
        "child_attempt_label": child_attempt_label,
        "context_payload_sha256": _sha256(context_payload_sha256, "context_payload_sha256"),
        "context_payload_byte_size": context_payload_byte_size,
        "context_payload_input_tokens": context_payload_input_tokens,
        "control_session_artifact": dict(control_session_artifact),
        "control_session_request_sha256": _sha256(
            control_session_request_sha256,
            "control_session_request_sha256",
        ),
        "action_predecessor_artifact": dict(action_predecessor_artifact),
        "registry_identities": normalized_registries,
        "preexisting_result_ids": normalized_ids,
        "preexisting_result_ids_sha256": hashlib.sha256(
            _canonical({"preexisting_result_ids": normalized_ids})
        ).hexdigest(),
        "expected_stage_names": list(_EXPECTED_STAGES[action_type]),
        "model_executor_identity_sha256": executor_identity,
        "claim_direction_entry_id": _identity(
            claim_direction_entry_id,
            "claim_direction_entry_id",
        ),
        "claim_direction_entry_artifact": dict(claim_direction_entry_artifact),
        "claim_direction_access_decision_id": _identity(
            claim_direction_access_decision_id,
            "claim_direction_access_decision_id",
        ),
        "claim_direction_access_decision_artifact": dict(claim_direction_access_decision_artifact),
        "claim_direction_execution_release_sha256": _sha256(
            claim_direction_execution_release_sha256,
            "claim_direction_execution_release_sha256",
        ),
        "claim_direction_execution_release_artifact": dict(
            claim_direction_execution_release_artifact
        ),
        "claim_direction_attempt_id": _identity(
            claim_direction_attempt_id,
            "claim_direction_attempt_id",
        ),
        "batch_digest": _sha256(batch_digest, "batch_digest"),
        "managed_contract_sha256": _sha256(
            managed_contract_sha256,
            "managed_contract_sha256",
        ),
        "capacity_projection_sha256": _sha256(
            capacity_projection_sha256,
            "capacity_projection_sha256",
        ),
        "release_stage_leg_sha256": _sha256(
            release_stage_leg_sha256,
            "release_stage_leg_sha256",
        ),
        "approved_stage_executor_identities": allowlist,
        "approved_stage_executor_identities_sha256": hashlib.sha256(
            _canonical({"approved_stage_executor_identities": allowlist})
        ).hexdigest(),
        "model_plan_sha256": _sha256(model_plan_sha256, "model_plan_sha256"),
        "independent_review_minimum": _identity(
            independent_review_minimum,
            "independent_review_minimum",
        ),
        "external_data_artifact": dict(external_data_artifact),
        "claim_direction_proposal_artifact": proposal_artifact,
        "executor_input_token_ceiling": executor_input_token_ceiling,
        "executor_max_output_tokens": executor_max_output_tokens,
        "requested_max_output_tokens": requested_max_output_tokens,
        "output_tokenizer_id": _label(output_tokenizer_id, "output_tokenizer_id"),
        "output_tokenizer_version": _label(
            output_tokenizer_version,
            "output_tokenizer_version",
        ),
        "tokenizer_descriptor_sha256": _sha256(
            tokenizer_descriptor_sha256,
            "tokenizer_descriptor_sha256",
        ),
        "per_attempt_cost_usd_ceiling": cost_ceiling,
        **runtime_payload,
        "maximum_attempts": 2,
        "attempts_strictly_serial": True,
        "attempt_tokens_are_single_use": True,
        "no_network": True,
    }
    payload["model_action_request_id"] = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    return payload


def build_model_action_receipt(
    *,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    source_action_intent: ControlEvent,
    child_result_type: str,
    child_result_id: str,
    child_artifact: Mapping[str, Any],
    stage_receipts: Sequence[Mapping[str, Any]],
    independence_predecessor: Mapping[str, Any] | None = None,
    structured_result_sha256: str | None = None,
) -> dict[str, Any]:
    """Build one timestamp-free receipt after exact Host child verification."""

    request_payload = dict(request)
    _validate_payload(
        request_payload,
        "research_task_model_action_request.schema.json",
    )
    _validate_request_invariants(request_payload)
    _validate_request_identity(request_payload)
    _validate_intent_request_binding(
        source_action_intent,
        request_payload,
        request_artifact,
    )
    normalized_stages = _normalize_stage_receipts(
        stage_receipts,
        request=request_payload,
        child_artifact=child_artifact,
        independence_predecessor=independence_predecessor,
        expected_final_result_sha256=structured_result_sha256,
    )
    intent_sha256 = hashlib.sha256(_canonical(source_action_intent.to_dict())).hexdigest()
    payload: dict[str, Any] = {
        "schema_version": request_payload["schema_version"],
        "model_action_receipt_id": "",
        "task_id": request_payload["task_id"],
        "control_session_id": request_payload["control_session_id"],
        "action_type": request_payload["action_type"],
        "action_key_sha256": request_payload["action_key_sha256"],
        "child_attempt_label": request_payload["child_attempt_label"],
        "model_executor_identity_sha256": request_payload["model_executor_identity_sha256"],
        "model_action_request_id": request_payload["model_action_request_id"],
        "model_action_request_artifact": dict(request_artifact),
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_intent_sha256": intent_sha256,
        "child_result_type": _identity(child_result_type, "child_result_type"),
        "child_result_id": _identity(child_result_id, "child_result_id"),
        "child_artifact": dict(child_artifact),
        "stage_receipts": normalized_stages,
        "identity_assurance": "SELF_ASSERTED_HOST",
        "runtime_verifiable_model_identity": False,
        "terminal_disposition": "ADOPTED",
    }
    if request_payload["schema_version"] in {
        "0.3.0",
        "0.4.0",
        "0.5.0",
        "0.6.0",
        "0.7.0",
    }:
        is_review = request_payload["action_type"] in {
            ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW.value,
            ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW.value,
            ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value,
            ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW.value,
            ControlAction.FINALIZE_REPORT_REVIEW.value,
        }
        payload["independence_predecessor"] = (
            _normalize_independence_predecessor(independence_predecessor) if is_review else None
        )
        payload["required_independence_minimum"] = (
            request_payload["independent_review_minimum"] if is_review else None
        )
    if request_payload["schema_version"] in {"0.7.0", "0.8.0"}:
        payload["adopted_structured_result_sha256"] = _sha256(
            structured_result_sha256,
            "structured_result_sha256",
        )
    payload["model_action_receipt_id"] = _content_id(
        payload,
        identity_field="model_action_receipt_id",
        prefix="model_action_receipt_",
    )
    _validate_payload(payload, "research_task_model_action_receipt.schema.json")
    _validate_receipt_invariants(payload)
    return payload


def verify_model_action_request_binding(
    *,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    source_action_intent: ControlEvent,
) -> None:
    """Verify one persisted Host request against its exact control intent."""

    payload = dict(request)
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    _validate_request_identity(payload)
    _validate_intent_request_binding(
        source_action_intent,
        payload,
        request_artifact,
    )


def validate_task_completion_model_stage_receipts(
    *,
    request: Mapping[str, Any],
    stage_receipts: Sequence[Mapping[str, Any]],
    structured_result_sha256: str,
) -> list[dict[str, Any]]:
    """Validate M5 Host receipts before any task-completion child mutation."""

    payload = dict(request)
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    if ControlAction(str(payload["action_type"])) not in _TASK_COMPLETION_HOST_ACTIONS:
        raise ModelActionHandoffError(
            "Receipt preflight permits only M5 task-completion model actions"
        )
    return _normalize_stage_receipts(
        stage_receipts,
        request=payload,
        child_artifact={"sha256": structured_result_sha256},
        independence_predecessor=payload.get("task_completion_independence_predecessor"),
        expected_final_result_sha256=structured_result_sha256,
    )


def validate_semantic_dispatch_model_stage_receipts(
    *,
    request: Mapping[str, Any],
    stage_receipts: Sequence[Mapping[str, Any]],
    structured_result_sha256: str,
) -> list[dict[str, Any]]:
    """Validate the sole M5 semantic-classification Host stage before persistence."""

    payload = dict(request)
    _validate_payload(payload, "research_task_model_action_request.schema.json")
    _validate_request_invariants(payload)
    if ControlAction(str(payload["action_type"])) not in _SEMANTIC_DISPATCH_HOST_ACTIONS:
        raise ModelActionHandoffError(
            "Receipt preflight permits only semantic dispatch classification"
        )
    return _normalize_stage_receipts(
        stage_receipts,
        request=payload,
        child_artifact={"sha256": structured_result_sha256},
        independence_predecessor=None,
        expected_final_result_sha256=structured_result_sha256,
    )


def build_host_model_action_source_binding(
    *,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    source_action_intent: ControlEvent,
) -> dict[str, Any]:
    """Build the exact attribution fields propagated through Host child Stores."""

    request_payload = dict(request)
    _validate_payload(
        request_payload,
        "research_task_model_action_request.schema.json",
    )
    _validate_request_invariants(request_payload)
    _validate_request_identity(request_payload)
    _validate_intent_request_binding(
        source_action_intent,
        request_payload,
        request_artifact,
    )
    payload = {
        "schema_version": request_payload["schema_version"],
        "source_type": "CODEX_HOST_HANDOFF",
        "task_id": request_payload["task_id"],
        "action_type": request_payload["action_type"],
        "source_action_intent_event_id": source_action_intent.event_id,
        "expected_action_key_sha256": request_payload["action_key_sha256"],
        "child_attempt_label": request_payload["child_attempt_label"],
        "model_action_request_id": request_payload["model_action_request_id"],
        "model_action_request_artifact": dict(request_artifact),
    }
    _validate_payload(
        payload,
        "host_model_action_source_binding.schema.json",
    )
    return payload


class ResearchTaskModelActionStore:
    """Persist and reload immutable Host handoff requests and receipts."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        value = dict(payload)
        _validate_payload(value, "research_task_model_action_request.schema.json")
        _validate_request_invariants(value)
        _validate_request_identity(value)
        return self._persist(
            value,
            collection_name="requests",
            identity_field="model_action_request_id",
            artifact_type="research_task_model_action_request",
        )

    def load_request(
        self,
        *,
        task_id: str,
        model_action_request_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        payload, artifact = self._load(
            task_id=task_id,
            identity=model_action_request_id,
            identity_pattern=_REQUEST_ID_PATTERN,
            collection_name="requests",
            artifact_type="research_task_model_action_request",
        )
        _validate_payload(payload, "research_task_model_action_request.schema.json")
        _validate_request_invariants(payload)
        _validate_request_identity(payload)
        return payload, artifact

    def persist_receipt(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        value = dict(payload)
        _validate_payload(value, "research_task_model_action_receipt.schema.json")
        _validate_receipt_invariants(value)
        _validate_receipt_identity(value)
        return self._persist(
            value,
            collection_name="receipts",
            identity_field="model_action_receipt_id",
            artifact_type="research_task_model_action_receipt",
        )

    def load_receipt(
        self,
        *,
        task_id: str,
        model_action_receipt_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        payload, artifact = self._load(
            task_id=task_id,
            identity=model_action_receipt_id,
            identity_pattern=_RECEIPT_ID_PATTERN,
            collection_name="receipts",
            artifact_type="research_task_model_action_receipt",
        )
        _validate_payload(payload, "research_task_model_action_receipt.schema.json")
        _validate_receipt_invariants(payload)
        _validate_receipt_identity(payload)
        return payload, artifact

    def _persist(
        self,
        payload: dict[str, Any],
        *,
        collection_name: str,
        identity_field: str,
        artifact_type: str,
    ) -> dict[str, Any]:
        task_id = _task_id(str(payload["task_id"]))
        identity = str(payload[identity_field])
        collection = self._root / task_id / "model_actions" / collection_name
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ModelActionHandoffError,
            invalid_directory_message="Model action Artifact directory is unsafe",
            create=True,
        )
        content = _canonical(payload)
        _reject_sensitive(content)
        target = collection / f"{identity}.json"
        with FileLock(
            collection / f".{collection_name}.lock",
            error_type=ModelActionHandoffError,
            invalid_lock_message="Model action Artifact lock is unsafe",
        ):
            if target.exists():
                stored, reference = self._load(
                    task_id=task_id,
                    identity=identity,
                    identity_pattern=(
                        _REQUEST_ID_PATTERN
                        if collection_name == "requests"
                        else _RECEIPT_ID_PATTERN
                    ),
                    collection_name=collection_name,
                    artifact_type=artifact_type,
                )
                if stored != payload:
                    raise ModelActionHandoffError(
                        "Model action Artifact ID binds different content"
                    )
                return reference
            write_private(target, content)
            fsync_directory(collection)
        return artifact_reference(
            artifact_type=artifact_type,
            relative_path=target.relative_to(self._root).as_posix(),
            content=content,
        )

    def _load(
        self,
        *,
        task_id: str,
        identity: str,
        identity_pattern: re.Pattern[str],
        collection_name: str,
        artifact_type: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        task_id = _task_id(task_id)
        if not identity_pattern.fullmatch(identity):
            raise ModelActionHandoffError("Model action Artifact ID is invalid")
        collection = self._root / task_id / "model_actions" / collection_name
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ModelActionHandoffError,
            invalid_directory_message="Model action Artifact directory is unsafe",
            create=False,
        )
        path = collection / f"{identity}.json"
        try:
            metadata = path.lstat()
        except OSError as error:
            raise ModelActionHandoffError("Model action Artifact is unavailable") from error
        if (
            stat.S_ISLNK(metadata.st_mode)
            or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_nlink != 1
            or stat.S_IMODE(metadata.st_mode) & 0o077
        ):
            raise ModelActionHandoffError("Model action Artifact file is unsafe")
        try:
            content = path.read_bytes()
            payload = json.loads(content)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ModelActionHandoffError("Cannot read model action Artifact") from error
        if not isinstance(payload, dict) or content != _canonical(payload):
            raise ModelActionHandoffError("Model action Artifact is not canonical JSON")
        if (
            payload.get("task_id") != task_id
            or payload.get(
                "model_action_request_id"
                if collection_name == "requests"
                else "model_action_receipt_id"
            )
            != identity
        ):
            raise ModelActionHandoffError("Model action Artifact identity does not match its path")
        _reject_sensitive(content)
        return payload, artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )


def _normalize_stage_receipts(
    receipts: Sequence[Mapping[str, Any]],
    *,
    request: Mapping[str, Any],
    child_artifact: Mapping[str, Any],
    independence_predecessor: Mapping[str, Any] | None,
    expected_final_result_sha256: str | None = None,
) -> list[dict[str, Any]]:
    expected = list(request["expected_stage_names"])
    if len(receipts) != len(expected):
        raise ModelActionHandoffError("Host stage receipt count is invalid")
    normalized: list[dict[str, Any]] = []
    author: dict[str, Any] | None = None
    is_independent_review = request["action_type"] in {
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW.value,
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW.value,
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value,
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW.value,
        ControlAction.FINALIZE_REPORT_REVIEW.value,
    }
    external_author = (
        _normalize_independence_predecessor(independence_predecessor)
        if is_independent_review
        else None
    )
    if not is_independent_review and independence_predecessor is not None:
        raise ModelActionHandoffError(
            "Only an independent review may bind an independence predecessor"
        )
    previous_result: str | None = None
    for index, (source, expected_name) in enumerate(zip(receipts, expected, strict=True)):
        item = dict(source)
        if item.get("stage_name") != expected_name:
            raise ModelActionHandoffError("Host stage receipt order is invalid")
        current_source_sha = _sha256(
            str(item.get("source_payload_sha256")),
            "source_payload_sha256",
        )
        if index == 0 and current_source_sha != request["context_payload_sha256"]:
            raise ModelActionHandoffError(
                "First Host stage does not bind the request Context Packet"
            )
        predecessor = item.get("predecessor_result_sha256")
        if predecessor != previous_result:
            raise ModelActionHandoffError("Host stage predecessor chain is invalid")
        result_sha = _sha256(
            str(item.get("structured_result_sha256")),
            "structured_result_sha256",
        )
        provider = _label(str(item.get("model_provider_label", "")), "model_provider_label")
        model = _label(str(item.get("model_name_label", "")), "model_name_label")
        client = _label(str(item.get("host_client_label", "")), "host_client_label")
        session_sha = _sha256(
            str(item.get("host_session_label_sha256")),
            "host_session_label_sha256",
        )
        if index == 0:
            if (
                model_executor_identity(
                    model_provider_label=provider,
                    model_name_label=model,
                    host_client_label=client,
                )
                != request["model_executor_identity_sha256"]
            ):
                raise ModelActionHandoffError(
                    "First Host stage does not match the prepared executor identity"
                )
            if external_author is None:
                independence = "NOT_APPLICABLE"
            else:
                runtime_independence = _runtime_independence_assurance(
                    author={
                        "provider": external_author["model_provider_label"],
                        "model": external_author["model_name_label"],
                        "client": external_author["host_client_label"],
                        "session": external_author["host_session_label_sha256"],
                    },
                    provider=provider,
                    model=model,
                    client=client,
                    session_sha=session_sha,
                    cross_client_session_is_distinct=True,
                )
                declared_independence = str(item.get("independence_assurance", ""))
                if declared_independence not in _INDEPENDENCE_RANK:
                    raise ModelActionHandoffError(
                        "Host review-stage independence assurance is invalid"
                    )
                independence = min(
                    (declared_independence, runtime_independence),
                    key=_INDEPENDENCE_RANK.__getitem__,
                )
                required = str(request["independent_review_minimum"])
                if (
                    required not in _INDEPENDENCE_RANK
                    or _INDEPENDENCE_RANK[independence] < _INDEPENDENCE_RANK[required]
                ):
                    raise ModelActionHandoffError(
                        "Independent review does not meet its approved minimum"
                    )
            author = {
                "provider": provider,
                "model": model,
                "client": client,
                "session": session_sha,
            }
        else:
            assert author is not None
            runtime_independence = _runtime_independence_assurance(
                author=author,
                provider=provider,
                model=model,
                client=client,
                session_sha=session_sha,
            )
            declared_independence = str(item.get("independence_assurance", ""))
            if declared_independence not in _INDEPENDENCE_RANK:
                raise ModelActionHandoffError("Host review-stage independence assurance is invalid")
            independence = min(
                (declared_independence, runtime_independence),
                key=_INDEPENDENCE_RANK.__getitem__,
            )
        usage_disposition = str(item.get("usage_disposition", "UNAVAILABLE"))
        normalized_item = {
            "stage_name": expected_name,
            "host_tool_name": _identity(
                str(item.get("host_tool_name", "")),
                "host_tool_name",
            ),
            "host_bridge_contract_version": _identity(
                str(item.get("host_bridge_contract_version", "")),
                "host_bridge_contract_version",
            ),
            "source_payload_sha256": current_source_sha,
            "predecessor_result_sha256": predecessor,
            "structured_result_sha256": result_sha,
            "model_provider_label": provider,
            "model_name_label": model,
            "host_client_label": client,
            "host_session_label_sha256": session_sha,
            "identity_assurance": "SELF_ASSERTED_HOST",
            "independence_assurance": independence,
            "runtime_verifiable_model_identity": False,
            "usage_disposition": usage_disposition,
            "input_tokens": item.get("input_tokens"),
            "output_tokens": item.get("output_tokens"),
            "cost_usd": item.get("cost_usd"),
        }
        normalized.append(normalized_item)
        previous_result = result_sha
    final_result_sha256 = (
        _sha256(expected_final_result_sha256, "structured_result_sha256")
        if expected_final_result_sha256 is not None
        else child_artifact.get("sha256")
    )
    if not normalized or normalized[-1]["structured_result_sha256"] != final_result_sha256:
        raise ModelActionHandoffError("Final Host stage does not bind the adopted child Artifact")
    return normalized


def _validate_intent_request_binding(
    intent: ControlEvent,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
) -> None:
    try:
        action = ControlAction(str(request["action_type"]))
        expected_control_version = _CONTROL_VERSION_BY_ACTION[action]
    except (KeyError, ValueError) as error:
        raise ModelActionHandoffError(
            "Host request action has no control-version contract"
        ) from error
    if (
        intent.schema_version != expected_control_version
        or intent.task_id != request["task_id"]
        or intent.action_type is None
        or intent.action_type.value != request["action_type"]
        or intent.action_key_sha256 != request["action_key_sha256"]
        or intent.child_attempt_label != request["child_attempt_label"]
        or intent.payload_sha256 != request["context_payload_sha256"]
        or intent.model_executor_identity_sha256 != request["model_executor_identity_sha256"]
        or intent.model_action_request_artifact != dict(request_artifact)
    ):
        raise ModelActionHandoffError("Host request does not match the pending control intent")


def _validate_request_invariants(payload: Mapping[str, Any]) -> None:
    try:
        action = ControlAction(str(payload["action_type"]))
        schema_version = str(payload["schema_version"])
        expected_schema = _REQUEST_VERSION_BY_ACTION[action]
        prefix = _ATTEMPT_PREFIX_BY_REQUEST_VERSION[schema_version]
    except (KeyError, ValueError) as error:
        raise ModelActionHandoffError(
            "Model action request version or action is unsupported"
        ) from error
    if schema_version != expected_schema and not (
        action in _CLAIM_DIRECTION_HOST_ACTIONS and schema_version == "0.6.0"
    ):
        raise ModelActionHandoffError("Model action request version does not match its action")
    expected_attempt = (
        f"{prefix}-{str(payload['action_type']).lower().replace('_', '-')}-"
        f"{str(payload['action_key_sha256'])[:16]}"
    )
    if payload["child_attempt_label"] != expected_attempt:
        raise ModelActionHandoffError("Model action attempt label does not match its action key")
    ids = list(payload["preexisting_result_ids"])
    if ids != sorted(set(ids)):
        raise ModelActionHandoffError("Pre-existing model result IDs must be sorted and unique")
    expected_hash = hashlib.sha256(_canonical({"preexisting_result_ids": ids})).hexdigest()
    if payload["preexisting_result_ids_sha256"] != expected_hash:
        raise ModelActionHandoffError("Pre-existing model result set hash is invalid")
    registry_names = set(payload["registry_identities"])
    if action is ControlAction.DECOMPOSE:
        predecessor = payload.get("action_predecessor_artifact")
        if predecessor is not None and (
            not isinstance(predecessor, Mapping)
            or predecessor.get("artifact_type") != "semantic_dispatch_artifact_index"
        ):
            raise ModelActionHandoffError(
                "DECOMPOSE predecessor must be one semantic dispatch Artifact Index"
            )
    if action in _SEMANTIC_DISPATCH_HOST_ACTIONS:
        if (
            schema_version != "0.8.0"
            or payload.get("action_predecessor_artifact") is not None
            or payload.get("preexisting_result_ids") != []
            or payload.get("no_network") is not True
            or payload.get("live_model_access_authorized") is not False
            or payload.get("semantic_classification_attempt_limit") != 1
            or payload.get("operator_identity_assurance")
            != "OPERATOR_ATTESTED_NO_PROFILE_VALIDATOR"
            or payload.get("automatic_decomposition_request_kinds")
            != ["BROAD_RESEARCH", "ANALYSIS_TASK"]
            or payload.get("minimum_automatic_decomposition_confidence")
            != SEMANTIC_CLASSIFICATION_CONFIDENCE_FLOOR
            or registry_names
            != {"semantic_classification_contract", "semantic_dispatcher_identity"}
            or payload.get("semantic_dispatcher_identity_sha256")
            != payload["registry_identities"].get("semantic_dispatcher_identity")
            or payload.get("semantic_classification_contract_sha256")
            != payload["registry_identities"].get("semantic_classification_contract")
        ):
            raise ModelActionHandoffError(
                "Semantic dispatch Host request authority is inconsistent"
            )
        return
    if action in _TASK_COMPLETION_HOST_ACTIONS:
        if schema_version != "0.7.0":
            raise ModelActionHandoffError("Task-completion request must use its M5 discriminator")
        context_artifact = payload.get("task_completion_context_artifact")
        if (
            not isinstance(context_artifact, Mapping)
            or payload.get("action_predecessor_artifact") != context_artifact
            or payload.get("no_network") is not True
            or payload.get("live_model_access_authorized") is not False
        ):
            raise ModelActionHandoffError("Task-completion Host request authority is inconsistent")
        predecessor = payload.get("task_completion_independence_predecessor")
        minimum = payload.get("independent_review_minimum")
        if action in {
            ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
            ControlAction.FINALIZE_REPORT_REVIEW,
        }:
            if (
                _normalize_independence_predecessor(predecessor) != predecessor
                or minimum != "DISTINCT_SESSION_SELF_ASSERTED"
            ):
                raise ModelActionHandoffError(
                    "Task-completion review request lacks exact independence"
                )
        elif predecessor is not None or minimum is not None:
            raise ModelActionHandoffError(
                "Task-completion proposal cannot claim review independence"
            )
        return
    if schema_version == "0.1.0" and "evidence_runtime_registry" in registry_names:
        raise ModelActionHandoffError(
            "Legacy model action request cannot add Evidence Runtime identity"
        )
    if schema_version == "0.2.0" and "evidence_runtime_registry" not in registry_names:
        raise ModelActionHandoffError(
            "Evidence-entry request requires Evidence Runtime Registry identity"
        )
    if schema_version == "0.3.0":
        required = {
            "capability_descriptor",
            "relevance_runtime_registry",
            "review_mapper_truth_table",
        }
        if not required <= registry_names:
            raise ModelActionHandoffError("Relevance request lacks exact Registry identities")
        allowlist = list(payload["approved_stage_executor_identities"])
        if allowlist != sorted(set(allowlist)) or not allowlist:
            raise ModelActionHandoffError(
                "Relevance executor allowlist must be non-empty, sorted and unique"
            )
        expected_allowlist_hash = hashlib.sha256(
            _canonical({"approved_stage_executor_identities": allowlist})
        ).hexdigest()
        if (
            payload["approved_stage_executor_identities_sha256"] != expected_allowlist_hash
            or payload["model_executor_identity_sha256"] not in allowlist
            or payload["no_network"] is not True
            or payload["external_data_artifact"].get("artifact_type") != "abstract_snapshot"
        ):
            raise ModelActionHandoffError("Relevance Host request authority is inconsistent")
    if schema_version == "0.4.0":
        if "managed_explicit_claim_contract" not in registry_names:
            raise ModelActionHandoffError(
                "Explicit Claim request lacks its managed contract identity"
            )
        allowlist = list(payload["approved_stage_executor_identities"])
        if allowlist != sorted(set(allowlist)) or not allowlist:
            raise ModelActionHandoffError(
                "Explicit Claim executor allowlist must be non-empty and unique"
            )
        expected_allowlist_hash = hashlib.sha256(
            _canonical({"approved_stage_executor_identities": allowlist})
        ).hexdigest()
        is_review = action is (ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW)
        proposal_artifact = payload["explicit_claim_proposal_artifact"]
        if (
            payload["approved_stage_executor_identities_sha256"] != expected_allowlist_hash
            or payload["model_executor_identity_sha256"] not in allowlist
            or payload["no_network"] is not True
            or payload["external_data_artifact"].get("artifact_type") != "abstract_snapshot"
            or is_review != isinstance(proposal_artifact, Mapping)
            or (
                is_review
                and proposal_artifact.get("artifact_type")
                != "managed_explicit_claim_proposal_bundle_artifact_index"
            )
        ):
            raise ModelActionHandoffError("Explicit Claim Host request authority is inconsistent")
    if schema_version in {"0.5.0", "0.6.0"}:
        if "managed_claim_direction_contract" not in registry_names:
            raise ModelActionHandoffError(
                "Claim Direction request lacks its managed contract identity"
            )
        allowlist = list(payload["approved_stage_executor_identities"])
        if allowlist != sorted(set(allowlist)) or not allowlist:
            raise ModelActionHandoffError(
                "Claim Direction executor allowlist must be non-empty and unique"
            )
        expected_allowlist_hash = hashlib.sha256(
            _canonical({"approved_stage_executor_identities": allowlist})
        ).hexdigest()
        is_review = action is ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
        proposal_artifact = payload["claim_direction_proposal_artifact"]
        if (
            payload["approved_stage_executor_identities_sha256"] != expected_allowlist_hash
            or payload["model_executor_identity_sha256"] not in allowlist
            or payload["no_network"] is not True
            or payload["external_data_artifact"].get("artifact_type") != "abstract_snapshot"
            or is_review != isinstance(proposal_artifact, Mapping)
            or (
                is_review
                and proposal_artifact.get("artifact_type")
                != "managed_claim_direction_proposal_bundle_artifact_index"
            )
            or payload["maximum_attempts"] != 2
            or payload["attempts_strictly_serial"] is not True
            or payload["attempt_tokens_are_single_use"] is not True
            or payload["context_payload_input_tokens"] > payload["executor_input_token_ceiling"]
            or payload["requested_max_output_tokens"] > payload["executor_max_output_tokens"]
            or not 0 <= payload["per_attempt_cost_usd_ceiling"] <= 10_000
        ):
            raise ModelActionHandoffError("Claim Direction Host request authority is inconsistent")
        if schema_version == "0.6.0":
            try:
                validate_claude_code_host_runtime_profile(payload["host_runtime_profile"])
                validate_claim_direction_host_runtime_preflight(
                    payload["host_runtime_preflight"],
                    profile=payload["host_runtime_profile"],
                )
            except (KeyError, ClaimDirectionHostRuntimeError) as error:
                raise ModelActionHandoffError(
                    "Claim Direction R1 Host controls are invalid"
                ) from error
            profile = payload["host_runtime_profile"]
            preflight = payload["host_runtime_preflight"]
            if (
                payload["host_runtime_profile_sha256"] != profile["host_runtime_profile_sha256"]
                or payload["host_runtime_preflight_sha256"]
                != preflight["host_runtime_preflight_sha256"]
                or preflight["task_id"] != payload["task_id"]
                or preflight["stage_name"] != payload["expected_stage_names"][0]
                or preflight["action_type"] != payload["action_type"]
                or preflight["context_payload_sha256"] != payload["context_payload_sha256"]
                or preflight["model_executor_identity_sha256"]
                != payload["model_executor_identity_sha256"]
                or profile["requested_max_output_tokens"] != payload["requested_max_output_tokens"]
                or payload["cost_control_semantics"] != "HOST_REPORTED_API_EQUIVALENT_SOFT_STOP"
                or payload["host_session_budget_stop_usd"]
                != profile["host_session_budget_stop_usd"]
                or payload["hard_pre_request_cost_cap"] is not False
            ):
                raise ModelActionHandoffError("Claim Direction R1 Host authority is inconsistent")


def _validate_receipt_invariants(payload: Mapping[str, Any]) -> None:
    try:
        action = ControlAction(str(payload["action_type"]))
        expected_version = _REQUEST_VERSION_BY_ACTION[action]
    except (KeyError, ValueError) as error:
        raise ModelActionHandoffError(
            "Model action receipt version or action is unsupported"
        ) from error
    if payload["schema_version"] != expected_version and not (
        action in _CLAIM_DIRECTION_HOST_ACTIONS and payload["schema_version"] == "0.6.0"
    ):
        raise ModelActionHandoffError("Model action receipt version does not match its action")
    receipts = list(payload["stage_receipts"])
    expected_names = list(_EXPECTED_STAGES[action])
    if [item["stage_name"] for item in receipts] != expected_names:
        raise ModelActionHandoffError("Host stage receipt order is invalid")
    previous: str | None = None
    author: Mapping[str, Any] | None = None
    is_independent_review = action in {
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW,
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW,
        ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW,
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW,
        ControlAction.FINALIZE_REPORT_REVIEW,
    }
    external_author = payload.get("independence_predecessor")
    required_independence = payload.get("required_independence_minimum")
    for index, receipt in enumerate(receipts):
        if receipt["predecessor_result_sha256"] != previous:
            raise ModelActionHandoffError("Host stage predecessor chain is invalid")
        if index == 0:
            if is_independent_review:
                if not isinstance(external_author, Mapping):
                    raise ModelActionHandoffError(
                        "Relevance review receipt lacks its independence predecessor"
                    )
                expected_independence = _runtime_independence_assurance(
                    author={
                        "provider": external_author["model_provider_label"],
                        "model": external_author["model_name_label"],
                        "client": external_author["host_client_label"],
                        "session": external_author["host_session_label_sha256"],
                    },
                    provider=str(receipt["model_provider_label"]),
                    model=str(receipt["model_name_label"]),
                    client=str(receipt["host_client_label"]),
                    session_sha=str(receipt["host_session_label_sha256"]),
                    cross_client_session_is_distinct=True,
                )
            else:
                expected_independence = "NOT_APPLICABLE"
            author = receipt
            if (
                model_executor_identity(
                    model_provider_label=str(receipt["model_provider_label"]),
                    model_name_label=str(receipt["model_name_label"]),
                    host_client_label=str(receipt["host_client_label"]),
                )
                != payload["model_executor_identity_sha256"]
            ):
                raise ModelActionHandoffError(
                    "Receipt author does not match the prepared executor identity"
                )
        else:
            assert author is not None
            expected_independence = _runtime_independence_assurance(
                author={
                    "provider": author["model_provider_label"],
                    "model": author["model_name_label"],
                    "client": author["host_client_label"],
                    "session": author["host_session_label_sha256"],
                },
                provider=str(receipt["model_provider_label"]),
                model=str(receipt["model_name_label"]),
                client=str(receipt["host_client_label"]),
                session_sha=str(receipt["host_session_label_sha256"]),
            )
        recorded_independence = str(receipt["independence_assurance"])
        if index == 0 and not is_independent_review:
            invalid_independence = recorded_independence != expected_independence
        else:
            invalid_independence = (
                recorded_independence not in _INDEPENDENCE_RANK
                or _INDEPENDENCE_RANK[recorded_independence]
                > _INDEPENDENCE_RANK[expected_independence]
            )
        if invalid_independence:
            raise ModelActionHandoffError(
                "Host stage independence assurance exceeds the runtime-derived limit"
            )
        if (
            index == 0
            and is_independent_review
            and (
                required_independence not in _INDEPENDENCE_RANK
                or _INDEPENDENCE_RANK[recorded_independence]
                < _INDEPENDENCE_RANK[str(required_independence)]
            )
        ):
            raise ModelActionHandoffError("Independent review receipt fails its minimum")
        if receipt["usage_disposition"] == "HOST_REPORTED" and all(
            receipt[field_name] is None
            for field_name in ("input_tokens", "output_tokens", "cost_usd")
        ):
            raise ModelActionHandoffError(
                "HOST_REPORTED usage must include at least one measurement"
            )
        previous = str(receipt["structured_result_sha256"])
    expected_final_sha256 = (
        payload.get("adopted_structured_result_sha256")
        if action in _TASK_COMPLETION_HOST_ACTIONS | _SEMANTIC_DISPATCH_HOST_ACTIONS
        else payload["child_artifact"]["sha256"]
    )
    if not receipts or previous != expected_final_sha256:
        raise ModelActionHandoffError("Final Host stage does not bind the adopted child Artifact")
    if action is ControlAction.CLASSIFY_REQUEST and (
        payload["child_result_type"] != "semantic_dispatch_classification"
        or not re.fullmatch(
            r"semantic_dispatch_classification_[0-9a-f]{16}",
            str(payload["child_result_id"]),
        )
        or payload["child_artifact"].get("artifact_type") != "semantic_dispatch_artifact_index"
    ):
        raise ModelActionHandoffError(
            "Semantic dispatch receipt does not bind one classification Artifact Index"
        )
    if action is ControlAction.AUTHOR_EVIDENCE_ENTRY and (
        payload["child_result_type"] != "evidence_entry_bundle"
        or not re.fullmatch(
            r"evidence_entry_[0-9a-f]{16}",
            str(payload["child_result_id"]),
        )
        or payload["child_artifact"].get("artifact_type") != "evidence_entry_artifact_index"
    ):
        raise ModelActionHandoffError(
            "Evidence-entry receipt does not bind an EvidenceEntry bundle"
        )
    expected_relevance_child = {
        ControlAction.EXECUTE_RELEVANCE_PROPOSAL: (
            "relevance_proposal_bundle",
            r"relevance_proposal_bundle_[0-9a-f]{16}",
            "relevance_proposal_bundle_artifact_index",
        ),
        ControlAction.EXECUTE_RELEVANCE_SCIENTIFIC_REVIEW: (
            "relevance_result_bundle",
            r"relevance_result_bundle_[0-9a-f]{16}",
            "relevance_result_bundle_artifact_index",
        ),
    }.get(action)
    if expected_relevance_child is not None:
        child_type, child_pattern, artifact_type = expected_relevance_child
        if (
            payload["child_result_type"] != child_type
            or not re.fullmatch(child_pattern, str(payload["child_result_id"]))
            or payload["child_artifact"].get("artifact_type") != artifact_type
        ):
            raise ModelActionHandoffError("Relevance receipt child does not match its stage")
    expected_explicit_claim_child = {
        ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL: (
            "managed_explicit_claim_proposal_bundle",
            r"explicit_claim_proposal_bundle_[0-9a-f]{16}",
            "managed_explicit_claim_proposal_bundle_artifact_index",
        ),
        ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW: (
            "managed_explicit_claim_result_bundle",
            r"explicit_claim_result_bundle_[0-9a-f]{16}",
            "managed_explicit_claim_result_bundle_artifact_index",
        ),
    }.get(action)
    if expected_explicit_claim_child is not None:
        child_type, child_pattern, artifact_type = expected_explicit_claim_child
        if (
            payload["child_result_type"] != child_type
            or not re.fullmatch(child_pattern, str(payload["child_result_id"]))
            or payload["child_artifact"].get("artifact_type") != artifact_type
        ):
            raise ModelActionHandoffError("Explicit Claim receipt child does not match its stage")
    expected_task_completion_child = {
        ControlAction.SUBMIT_EVIDENCE_DELIVERY_SCOPE_PROPOSAL: (
            "delivery_scope_contract",
            r"delivery_scope_contract_[0-9a-f]{16}",
            "research_task_delivery_scope_artifact_index",
        ),
        ControlAction.SUBMIT_FOCUSED_DELIVERY_SCOPE_PROPOSAL: (
            "delivery_scope_contract",
            r"delivery_scope_contract_[0-9a-f]{16}",
            "research_task_delivery_scope_artifact_index",
        ),
        ControlAction.FINALIZE_DELIVERY_SCOPE_REVIEW: (
            "delivery_scope_independent_review",
            r"delivery_scope_review_[0-9a-f]{16}",
            "research_task_delivery_scope_independent_review",
        ),
        ControlAction.SUBMIT_REPORT_PROPOSAL: (
            "research_task_report_proposal",
            r"research_task_report_workflow_[0-9a-f]{16}",
            "research_task_report_proposal",
        ),
        ControlAction.FINALIZE_REPORT_REVIEW: (
            "research_task_report_independent_review",
            r"research_task_report_review_[0-9a-f]{16}",
            "research_task_report_independent_review",
        ),
    }.get(action)
    if expected_task_completion_child is not None:
        child_type, child_pattern, artifact_type = expected_task_completion_child
        if (
            payload["child_result_type"] != child_type
            or not re.fullmatch(child_pattern, str(payload["child_result_id"]))
            or payload["child_artifact"].get("artifact_type") != artifact_type
        ):
            raise ModelActionHandoffError("Task-completion receipt child does not match its stage")


def _validate_request_identity(payload: Mapping[str, Any]) -> None:
    expected = _content_id(
        payload,
        identity_field="model_action_request_id",
        prefix="model_action_request_",
    )
    if payload["model_action_request_id"] != expected:
        raise ModelActionHandoffError("Model action request ID is invalid")


def _runtime_independence_assurance(
    *,
    author: Mapping[str, Any],
    provider: str,
    model: str,
    client: str,
    session_sha: str,
    cross_client_session_is_distinct: bool = False,
) -> str:
    if session_sha == author["session"]:
        return "SAME_SESSION_NOT_INDEPENDENT"
    if (provider, model) != (author["provider"], author["model"]):
        return "DISTINCT_MODEL_FAMILY_SELF_ASSERTED"
    if client == author["client"] or cross_client_session_is_distinct:
        return "DISTINCT_SESSION_SELF_ASSERTED"
    return "SEPARATE_CALL_SELF_ASSERTED"


def derive_model_independence_assurance(
    *,
    predecessor: Mapping[str, Any],
    reviewer: Mapping[str, Any],
) -> str:
    """Derive the maximum self-asserted assurance between two Host stages."""

    prior = _normalize_independence_predecessor(predecessor)
    provider = _label(
        str(reviewer.get("model_provider_label", "")),
        "model_provider_label",
    )
    model = _label(
        str(reviewer.get("model_name_label", "")),
        "model_name_label",
    )
    client = _label(
        str(reviewer.get("host_client_label", "")),
        "host_client_label",
    )
    session = _sha256(
        str(reviewer.get("host_session_label_sha256", "")),
        "host_session_label_sha256",
    )
    return _runtime_independence_assurance(
        author={
            "provider": prior["model_provider_label"],
            "model": prior["model_name_label"],
            "client": prior["host_client_label"],
            "session": prior["host_session_label_sha256"],
        },
        provider=provider,
        model=model,
        client=client,
        session_sha=session,
        cross_client_session_is_distinct=True,
    )


def _normalize_independence_predecessor(
    predecessor: Mapping[str, Any] | None,
) -> dict[str, str]:
    if predecessor is None:
        raise ModelActionHandoffError("Relevance review requires an independence predecessor")
    required = {
        "model_provider_label",
        "model_name_label",
        "host_client_label",
        "host_session_label_sha256",
    }
    if not required <= set(predecessor):
        raise ModelActionHandoffError("Independence predecessor identity is incomplete")
    return {
        "model_provider_label": _label(
            str(predecessor["model_provider_label"]),
            "model_provider_label",
        ),
        "model_name_label": _label(
            str(predecessor["model_name_label"]),
            "model_name_label",
        ),
        "host_client_label": _label(
            str(predecessor["host_client_label"]),
            "host_client_label",
        ),
        "host_session_label_sha256": _sha256(
            str(predecessor["host_session_label_sha256"]),
            "host_session_label_sha256",
        ),
    }


def _validate_receipt_identity(payload: Mapping[str, Any]) -> None:
    expected = _content_id(
        payload,
        identity_field="model_action_receipt_id",
        prefix="model_action_receipt_",
    )
    if payload["model_action_receipt_id"] != expected:
        raise ModelActionHandoffError("Model action receipt ID is invalid")


def _content_id(
    payload: Mapping[str, Any],
    *,
    identity_field: str,
    prefix: str,
) -> str:
    identity_payload = dict(payload)
    identity_payload[identity_field] = ""
    return prefix + hashlib.sha256(_canonical(identity_payload)).hexdigest()[:16]


def _validate_payload(payload: Mapping[str, Any], schema_name: str) -> None:
    schema_path = resource_root() / "schemas" / schema_name
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(
            schema,
            format_checker=FormatChecker(),
        ).validate(dict(payload))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, SchemaError) as error:
        raise ModelActionHandoffError("Model action Artifact schema is unavailable") from error
    except ValidationError as error:
        raise ModelActionHandoffError(
            f"Model action Artifact is invalid: {error.message}"
        ) from error


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ModelActionHandoffError,
        error_message="Cannot canonicalize model action Artifact",
    )


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ModelActionHandoffError,
        invalid_json_message="Model action Artifact is invalid JSON",
        sensitive_field_message="Model action Artifact contains a credential field",
        nesting_message="Model action Artifact nesting is too deep",
    )


def _task_id(value: str) -> str:
    if not _TASK_ID_PATTERN.fullmatch(value) or ".." in value:
        raise ModelActionHandoffError("task_id is unsafe")
    return value


def _control_session_id(value: str) -> str:
    if not re.fullmatch(r"control_session_[0-9a-f]{16}", value):
        raise ModelActionHandoffError("control_session_id is invalid")
    return value


def _sha256(value: str, field_name: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ModelActionHandoffError(f"{field_name} must be a SHA-256 digest")
    return value


def _identity(value: str, field_name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise ModelActionHandoffError(f"{field_name} is invalid")
    return value


def _label(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized or len(normalized) > 120:
        raise ModelActionHandoffError(f"{field_name} is invalid")
    return normalized


def _registry_name(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,79}", value):
        raise ModelActionHandoffError("Registry identity name is invalid")
    return value
