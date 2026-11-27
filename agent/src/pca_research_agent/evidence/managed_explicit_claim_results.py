"""Managed Proposal, reviewed result, and researcher decision for M4j."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.coordinator.model_handoff import (
    derive_model_independence_assurance,
    model_executor_identity,
)
from pca_research_agent.coordinator.models import ControlAction, ControlEvent
from pca_research_agent.coordinator.store import control_event_sha256
from pca_research_agent.evidence.managed_explicit_claim import (
    ManagedExplicitClaimEntryBundle,
    ManagedExplicitClaimError,
    validate_managed_explicit_claim_entry,
)
from pca_research_agent.evidence.managed_explicit_claim_access import (
    ExplicitClaimAccessDecisionBundle,
    ExplicitClaimExecutionReleaseBundle,
    validate_explicit_claim_execution_release,
    validate_explicit_claim_model_access_decision,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    normalize_relevance_host_assertion,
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

EXPLICIT_CLAIM_RESULT_CONFIRMATIONS = (
    "reviewed_exact_final_claims_scope_and_source_pmids",
    "reviewed_rewrites_and_blocks",
    "understands_abstract_only_formulation_scope",
    "understands_claim_truth_remains_unassessed",
    "understands_inner_direction_fit_is_not_task_authorization",
    "understands_no_automatic_claim_direction_execution",
    "understands_no_claim_ledger_causal_or_clinical_permission",
)

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_PROPOSAL_ID = re.compile(r"^explicit_claim_proposal_bundle_[0-9a-f]{16}$")
_RESULT_ID = re.compile(r"^explicit_claim_result_bundle_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^explicit_claim_result_decision_[0-9a-f]{16}$")
_CLAIM_ID = re.compile(r"^claim_[0-9a-f]{16}$")


class ManagedExplicitClaimResultError(ManagedExplicitClaimError):
    """Raised when a managed claim result cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ManagedExplicitClaimProposalBundleStored:
    bundle: dict[str, Any]
    bundle_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ManagedExplicitClaimResultBundleStored:
    bundle: dict[str, Any]
    bundle_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ExplicitClaimResultDecisionBundle:
    decision: dict[str, Any]
    decision_artifact: dict[str, Any]


def build_managed_explicit_claim_proposal_bundle(
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    decision_bundle: ExplicitClaimAccessDecisionBundle,
    release_bundle: ExplicitClaimExecutionReleaseBundle,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    source_action_intent: ControlEvent,
    proposal: Mapping[str, Any],
    proposal_artifact: Mapping[str, Any],
    deterministic_check: Mapping[str, Any],
    deterministic_check_artifact: Mapping[str, Any],
    host_assertion: Mapping[str, Any],
) -> dict[str, Any]:
    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    validate_managed_explicit_claim_entry(entry)
    validate_explicit_claim_model_access_decision(decision, entry_bundle=entry_bundle)
    validate_explicit_claim_execution_release(
        release,
        entry_bundle=entry_bundle,
        decision_bundle=decision_bundle,
    )
    assertion = normalize_relevance_host_assertion(
        host_assertion,
        expected_stage_name="ExplicitClaimProposal",
    )
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    allowed = {
        item["executor_identity_sha256"] for item in decision["model_plan"]["ExplicitClaimProposal"]
    }
    provenance = dict(proposal.get("model_provenance", {}))
    if (
        source_action_intent.schema_version != "8.0.0"
        or source_action_intent.action_type is not ControlAction.EXECUTE_EXPLICIT_CLAIM_PROPOSAL
        or source_action_intent.task_id != entry["task_id"]
        or source_action_intent.explicit_claim_attempt_id is None
        or source_action_intent.action_key_sha256 is None
        or request.get("schema_version") != "0.4.0"
        or request.get("action_type") != "EXECUTE_EXPLICIT_CLAIM_PROPOSAL"
        or request.get("explicit_claim_entry_id") != entry["explicit_claim_entry_id"]
        or request.get("explicit_claim_access_decision_id")
        != decision["explicit_claim_access_decision_id"]
        or request.get("explicit_claim_execution_release_sha256")
        != release["explicit_claim_execution_release_sha256"]
        or request.get("inner_explicit_claim_workflow_id")
        != entry["inner_explicit_claim_workflow_id"]
        or request.get("managed_contract_sha256") != entry["managed_contract_sha256"]
        or request.get("explicit_claim_proposal_artifact") is not None
        or executor != request.get("model_executor_identity_sha256")
        or executor not in allowed
        or proposal.get("schema_version") != "1.0.0"
        or proposal.get("workflow_id") != entry["inner_explicit_claim_workflow_id"]
        or not isinstance(proposal.get("claims"), list)
        or not 1 <= len(proposal["claims"]) <= 10
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim Proposal differs from its exact authority"
        )
    expected_mode = {
        "Codex": "CODEX_HOST",
        "Claude Code": "CLAUDE_CODE_HOST",
    }.get(assertion["host_client_label"], "OTHER_HOST")
    if (
        provenance.get("provider") != assertion["model_provider_label"]
        or provenance.get("model") != assertion["model_name_label"]
        or provenance.get("mode") != expected_mode
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim Proposal provenance differs from Host assertion"
        )
    if (
        deterministic_check.get("schema_version") != "1.0.0"
        or deterministic_check.get("workflow_id") != entry["inner_explicit_claim_workflow_id"]
        or deterministic_check.get("status") != "PASS"
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim local deterministic check did not pass"
        )
    base = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "explicit_claim_attempt_id": (source_action_intent.explicit_claim_attempt_id),
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_intent_sha256": control_event_sha256(source_action_intent),
        "action_key_sha256": source_action_intent.action_key_sha256,
        "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
        "explicit_claim_entry_artifact": entry_bundle.entry_artifact,
        "explicit_claim_access_decision_id": decision["explicit_claim_access_decision_id"],
        "explicit_claim_access_decision_artifact": (decision_bundle.decision_artifact),
        "explicit_claim_execution_release_id": release["explicit_claim_execution_release_id"],
        "explicit_claim_execution_release_sha256": release[
            "explicit_claim_execution_release_sha256"
        ],
        "explicit_claim_execution_release_artifact": (release_bundle.release_artifact),
        "model_action_request_id": request["model_action_request_id"],
        "model_action_request_artifact": dict(request_artifact),
        "inner_explicit_claim_workflow_id": entry["inner_explicit_claim_workflow_id"],
        "ordered_record_sha256": entry["ordered_record_sha256"],
        "record_count": entry["record_count"],
        "managed_contract_sha256": entry["managed_contract_sha256"],
        "model_plan_sha256": decision["model_plan_sha256"],
        "independent_review_minimum": decision["independent_review_minimum"],
        "proposal_executor_identity_sha256": executor,
        "proposal_host_assertion": assertion,
        "proposal_model_provenance": provenance,
        "proposal_artifact": dict(proposal_artifact),
        "deterministic_check_artifact": dict(deterministic_check_artifact),
        "candidate_count": len(proposal["claims"]),
        "candidate_index": [
            {
                "candidate_id": item["candidate_id"],
                "target_claim_sha256": hashlib.sha256(
                    str(item["target_claim"]).encode()
                ).hexdigest(),
                "source_pmids": list(item["source_pmids"]),
                "truth_status": "UNASSESSED",
            }
            for item in proposal["claims"]
        ],
        "stage_completion": {
            "ExplicitClaimProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "ExplicitClaimFormulationReview": "PENDING",
        },
        "model_access_authorized": True,
        "proposal_release_leg_consumed": True,
        "review_release_leg_consumed": False,
        "claims_formulated": False,
        "can_prepare_claim_direction_entry": False,
        "can_execute_claim_direction": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
    }
    bundle_id = f"explicit_claim_proposal_bundle_{_sha(base)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_proposal_bundle_id": bundle_id,
        **base,
    }
    bundle = {**body, "bundle_sha256": _sha(body)}
    validate_managed_explicit_claim_proposal_bundle(bundle)
    return bundle


def validate_managed_explicit_claim_proposal_bundle(
    payload: Mapping[str, Any],
) -> None:
    value = dict(payload)
    _validate_schema(value, "managed_explicit_claim_proposal_bundle.schema.json")
    required = {
        "schema_version",
        "explicit_claim_proposal_bundle_id",
        "bundle_sha256",
        "task_id",
        "control_session_id",
        "explicit_claim_attempt_id",
        "source_action_intent_event_id",
        "source_action_intent_sha256",
        "action_key_sha256",
        "explicit_claim_entry_id",
        "explicit_claim_entry_artifact",
        "explicit_claim_access_decision_id",
        "explicit_claim_access_decision_artifact",
        "explicit_claim_execution_release_id",
        "explicit_claim_execution_release_sha256",
        "explicit_claim_execution_release_artifact",
        "model_action_request_id",
        "model_action_request_artifact",
        "inner_explicit_claim_workflow_id",
        "ordered_record_sha256",
        "record_count",
        "managed_contract_sha256",
        "model_plan_sha256",
        "independent_review_minimum",
        "proposal_executor_identity_sha256",
        "proposal_host_assertion",
        "proposal_model_provenance",
        "proposal_artifact",
        "deterministic_check_artifact",
        "candidate_count",
        "candidate_index",
        "stage_completion",
        "model_access_authorized",
        "proposal_release_leg_consumed",
        "review_release_leg_consumed",
        "claims_formulated",
        "can_prepare_claim_direction_entry",
        "can_execute_claim_direction",
        "can_enter_claim_ledger",
        "truth_assessed",
    }
    if set(value) != required:
        raise ManagedExplicitClaimResultError("Explicit Claim Proposal fields drifted")
    body = dict(value)
    digest = str(body.pop("bundle_sha256"))
    base = dict(body)
    base.pop("schema_version")
    bundle_id = str(base.pop("explicit_claim_proposal_bundle_id"))
    if (
        value["schema_version"] != "0.1.0"
        or not _PROPOSAL_ID.fullmatch(bundle_id)
        or bundle_id != f"explicit_claim_proposal_bundle_{_sha(base)[:16]}"
        or digest != _sha(body)
        or value["candidate_count"] != len(value["candidate_index"])
        or value["stage_completion"]
        != {
            "ExplicitClaimProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "ExplicitClaimFormulationReview": "PENDING",
        }
        or any(
            value[key] is not expected
            for key, expected in {
                "model_access_authorized": True,
                "proposal_release_leg_consumed": True,
                "review_release_leg_consumed": False,
                "claims_formulated": False,
                "can_prepare_claim_direction_entry": False,
                "can_execute_claim_direction": False,
                "can_enter_claim_ledger": False,
                "truth_assessed": False,
            }.items()
        )
    ):
        raise ManagedExplicitClaimResultError("Explicit Claim Proposal hash or permissions drifted")


def build_managed_explicit_claim_result_bundle(
    *,
    entry_bundle: ManagedExplicitClaimEntryBundle,
    decision_bundle: ExplicitClaimAccessDecisionBundle,
    release_bundle: ExplicitClaimExecutionReleaseBundle,
    proposal_bundle: ManagedExplicitClaimProposalBundleStored,
    proposal_request_artifact: Mapping[str, Any],
    proposal_receipt_artifact: Mapping[str, Any],
    review_request: Mapping[str, Any],
    review_request_artifact: Mapping[str, Any],
    review_intent: ControlEvent,
    review: Mapping[str, Any],
    review_artifact: Mapping[str, Any],
    inner_manifest: Mapping[str, Any],
    inner_manifest_artifact: Mapping[str, Any],
    inner_manifest_index_artifact: Mapping[str, Any],
    review_host_assertion: Mapping[str, Any],
    actual_independence_assurance: str,
) -> dict[str, Any]:
    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    proposal = proposal_bundle.bundle
    validate_managed_explicit_claim_proposal_bundle(proposal)
    assertion = normalize_relevance_host_assertion(
        review_host_assertion,
        expected_stage_name="ExplicitClaimFormulationReview",
    )
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    allowed = {
        item["executor_identity_sha256"]
        for item in decision["model_plan"]["ExplicitClaimFormulationReview"]
    }
    derived = derive_model_independence_assurance(
        predecessor=proposal["proposal_host_assertion"],
        reviewer=assertion,
    )
    reported_independence = (
        "SAME_EXECUTOR_DIFFERENT_ASSERTED_SESSION"
        if executor == proposal["proposal_executor_identity_sha256"]
        else derived
    )
    review_provenance = dict(review.get("model_provenance", {}))
    expected_review_mode = {
        "Codex": "CODEX_HOST",
        "Claude Code": "CLAUDE_CODE_HOST",
    }.get(assertion["host_client_label"], "OTHER_HOST")
    if (
        review_intent.schema_version != "8.0.0"
        or review_intent.action_type is not ControlAction.EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW
        or review_intent.explicit_claim_proposal_bundle_id
        != proposal["explicit_claim_proposal_bundle_id"]
        or review_request.get("schema_version") != "0.4.0"
        or review_request.get("action_type") != "EXECUTE_EXPLICIT_CLAIM_FORMULATION_REVIEW"
        or review_request.get("explicit_claim_proposal_artifact")
        != proposal_bundle.artifact_index_artifact
        or review_request.get("model_executor_identity_sha256") != executor
        or executor not in allowed
        or assertion["host_session_label_sha256"]
        == proposal["proposal_host_assertion"]["host_session_label_sha256"]
        or actual_independence_assurance != reported_independence
        or review_provenance.get("provider") != assertion["model_provider_label"]
        or review_provenance.get("model") != assertion["model_name_label"]
        or review_provenance.get("mode") != expected_review_mode
        or review.get("workflow_id") != entry["inner_explicit_claim_workflow_id"]
        or inner_manifest.get("workflow_id") != entry["inner_explicit_claim_workflow_id"]
        or inner_manifest.get("status") not in {"APPROVED", "BLOCKED"}
        or inner_manifest.get("claim_truth_assessed") is not False
        or inner_manifest.get("can_enter_claim_ledger") is not False
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim review differs from its exact authority"
        )
    claims = [dict(item) for item in inner_manifest.get("claims", [])]
    approved_claims = [item for item in claims if item.get("claim_id") is not None]
    rewritten_count = sum(item.get("review_action") == "REWRITE" for item in claims)
    base = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "explicit_claim_attempt_id": proposal["explicit_claim_attempt_id"],
        "source_action_intent_event_id": review_intent.event_id,
        "source_action_intent_sha256": control_event_sha256(review_intent),
        "action_key_sha256": review_intent.action_key_sha256,
        "explicit_claim_entry_id": entry["explicit_claim_entry_id"],
        "explicit_claim_entry_artifact": entry_bundle.entry_artifact,
        "explicit_claim_access_decision_id": decision["explicit_claim_access_decision_id"],
        "explicit_claim_access_decision_artifact": (decision_bundle.decision_artifact),
        "explicit_claim_execution_release_id": release["explicit_claim_execution_release_id"],
        "explicit_claim_execution_release_sha256": release[
            "explicit_claim_execution_release_sha256"
        ],
        "explicit_claim_execution_release_artifact": release_bundle.release_artifact,
        "explicit_claim_proposal_bundle_id": proposal["explicit_claim_proposal_bundle_id"],
        "explicit_claim_proposal_bundle_artifact": (proposal_bundle.artifact_index_artifact),
        "proposal_model_action_request_artifact": dict(proposal_request_artifact),
        "proposal_model_action_receipt_artifact": dict(proposal_receipt_artifact),
        "review_model_action_request_id": review_request["model_action_request_id"],
        "review_model_action_request_artifact": dict(review_request_artifact),
        "inner_explicit_claim_workflow_id": entry["inner_explicit_claim_workflow_id"],
        "managed_contract_sha256": entry["managed_contract_sha256"],
        "model_plan_sha256": decision["model_plan_sha256"],
        "independent_review_minimum": decision["independent_review_minimum"],
        "actual_independence_assurance": actual_independence_assurance,
        "runtime_verifiable_model_identity": False,
        "review_executor_identity_sha256": executor,
        "review_host_assertion": assertion,
        "review_model_provenance": review_provenance,
        "review_artifact": dict(review_artifact),
        "inner_manifest_artifact": dict(inner_manifest_artifact),
        "inner_manifest_index_artifact": dict(inner_manifest_index_artifact),
        "inner_claim_binding_id": inner_manifest["claim_binding_id"],
        "inner_status": inner_manifest["status"],
        "claims": claims,
        "approved_claim_index": [
            {
                "claim_id": item["claim_id"],
                "target_claim": item["target_claim"],
                "scope_statement": item["scope_statement"],
                "source_pmids": list(item["source_pmids"]),
                "truth_status": item["truth_status"],
            }
            for item in approved_claims
        ],
        "counts": {
            "candidate": len(claims),
            "approved": len(approved_claims),
            "blocked": len(claims) - len(approved_claims),
            "rewritten": rewritten_count,
        },
        "stage_completion": {
            "ExplicitClaimProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "ExplicitClaimFormulationReview": "PASS",
            "InnerTerminalManifest": "PASS",
        },
        "model_access_authorized": True,
        "proposal_release_leg_consumed": True,
        "review_release_leg_consumed": True,
        "claims_formulated": True,
        "inner_manifest_direction_screening_fit_is_not_task_authorization": True,
        "can_prepare_claim_direction_entry": False,
        "can_execute_claim_direction": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    result_id = f"explicit_claim_result_bundle_{_sha(base)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_result_bundle_id": result_id,
        **base,
    }
    result = {**body, "bundle_sha256": _sha(body)}
    validate_managed_explicit_claim_result_bundle(result)
    return result


def validate_managed_explicit_claim_result_bundle(
    payload: Mapping[str, Any],
) -> None:
    value = dict(payload)
    _validate_schema(value, "managed_explicit_claim_result_bundle.schema.json")
    required = {
        "schema_version",
        "explicit_claim_result_bundle_id",
        "bundle_sha256",
        "task_id",
        "control_session_id",
        "explicit_claim_attempt_id",
        "source_action_intent_event_id",
        "source_action_intent_sha256",
        "action_key_sha256",
        "explicit_claim_entry_id",
        "explicit_claim_entry_artifact",
        "explicit_claim_access_decision_id",
        "explicit_claim_access_decision_artifact",
        "explicit_claim_execution_release_id",
        "explicit_claim_execution_release_sha256",
        "explicit_claim_execution_release_artifact",
        "explicit_claim_proposal_bundle_id",
        "explicit_claim_proposal_bundle_artifact",
        "proposal_model_action_request_artifact",
        "proposal_model_action_receipt_artifact",
        "review_model_action_request_id",
        "review_model_action_request_artifact",
        "inner_explicit_claim_workflow_id",
        "managed_contract_sha256",
        "model_plan_sha256",
        "independent_review_minimum",
        "actual_independence_assurance",
        "runtime_verifiable_model_identity",
        "review_executor_identity_sha256",
        "review_host_assertion",
        "review_model_provenance",
        "review_artifact",
        "inner_manifest_artifact",
        "inner_manifest_index_artifact",
        "inner_claim_binding_id",
        "inner_status",
        "claims",
        "approved_claim_index",
        "counts",
        "stage_completion",
        "model_access_authorized",
        "proposal_release_leg_consumed",
        "review_release_leg_consumed",
        "claims_formulated",
        "inner_manifest_direction_screening_fit_is_not_task_authorization",
        "can_prepare_claim_direction_entry",
        "can_execute_claim_direction",
        "can_enter_claim_ledger",
        "truth_assessed",
        "causal_conclusion_authorized",
        "clinical_recommendation_authorized",
    }
    if set(value) != required:
        raise ManagedExplicitClaimResultError("Explicit Claim result fields drifted")
    body = dict(value)
    try:
        digest = str(body.pop("bundle_sha256"))
        base = dict(body)
        base.pop("schema_version")
        result_id = str(base.pop("explicit_claim_result_bundle_id"))
    except KeyError as error:
        raise ManagedExplicitClaimResultError("Explicit Claim result fields drifted") from error
    counts = value.get("counts")
    approved_index = value.get("approved_claim_index")
    claims = value.get("claims")
    if (
        value.get("schema_version") != "0.1.0"
        or not _RESULT_ID.fullmatch(result_id)
        or result_id != f"explicit_claim_result_bundle_{_sha(base)[:16]}"
        or digest != _sha(body)
        or not isinstance(counts, Mapping)
        or not isinstance(approved_index, list)
        or not isinstance(claims, list)
        or counts.get("candidate") != len(claims)
        or counts.get("approved") != len(approved_index)
        or counts.get("blocked") != len(claims) - len(approved_index)
        or value.get("stage_completion")
        != {
            "ExplicitClaimProposal": "PASS",
            "LocalDeterministicCheck": "PASS",
            "ExplicitClaimFormulationReview": "PASS",
            "InnerTerminalManifest": "PASS",
        }
        or value.get("actual_independence_assurance")
        not in {
            "SAME_EXECUTOR_DIFFERENT_ASSERTED_SESSION",
            "DISTINCT_SESSION_SELF_ASSERTED",
            "DISTINCT_MODEL_FAMILY_SELF_ASSERTED",
        }
        or value.get("runtime_verifiable_model_identity") is not False
        or value.get("model_access_authorized") is not True
        or value.get("proposal_release_leg_consumed") is not True
        or value.get("review_release_leg_consumed") is not True
        or value.get("claims_formulated") is not True
        or value.get("inner_manifest_direction_screening_fit_is_not_task_authorization") is not True
        or value.get("can_prepare_claim_direction_entry") is not False
        or value.get("can_execute_claim_direction") is not False
        or value.get("can_enter_claim_ledger") is not False
        or value.get("truth_assessed") is not False
        or value.get("causal_conclusion_authorized") is not False
        or value.get("clinical_recommendation_authorized") is not False
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim result hash, counts, or permissions drifted"
        )


def build_explicit_claim_result_researcher_decision(
    *,
    result_bundle: ManagedExplicitClaimResultBundleStored,
    action: str,
    accepted_for_direction_preparation: Sequence[str],
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    decided_at_utc: str,
) -> dict[str, Any]:
    result = result_bundle.bundle
    validate_managed_explicit_claim_result_bundle(result)
    if action not in {"ACCEPT", "REJECT"}:
        raise ManagedExplicitClaimResultError("Explicit Claim result action is invalid")
    _utc(decided_at_utc)
    researcher = _text(researcher_id, "researcher_id", 200)
    reason = _text(decision_reason, "decision_reason", 2000)
    if set(confirmations) != set(EXPLICIT_CLAIM_RESULT_CONFIRMATIONS) or any(
        item is not True for item in confirmations.values()
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim result decision requires every confirmation"
        )
    approved_order = [item["claim_id"] for item in result["approved_claim_index"]]
    accepted = [str(item) for item in accepted_for_direction_preparation]
    if action == "ACCEPT":
        expected_subsequence = [item for item in approved_order if item in set(accepted)]
        if (
            result["inner_status"] != "APPROVED"
            or not approved_order
            or not accepted
            or len(accepted) != len(set(accepted))
            or accepted != expected_subsequence
            or not set(accepted).issubset(approved_order)
        ):
            raise ManagedExplicitClaimResultError(
                "ACCEPT requires an ordered nonempty subset of approved claims"
            )
    elif accepted:
        raise ManagedExplicitClaimResultError(
            "REJECT cannot retain claims for direction preparation"
        )
    identity = {
        "task_id": result["task_id"],
        "control_session_id": result["control_session_id"],
        "explicit_claim_entry_id": result["explicit_claim_entry_id"],
        "explicit_claim_access_decision_id": result["explicit_claim_access_decision_id"],
        "explicit_claim_attempt_id": result["explicit_claim_attempt_id"],
        "explicit_claim_execution_release_sha256": result[
            "explicit_claim_execution_release_sha256"
        ],
        "inner_explicit_claim_workflow_id": result["inner_explicit_claim_workflow_id"],
        "explicit_claim_proposal_bundle_id": result["explicit_claim_proposal_bundle_id"],
        "explicit_claim_result_bundle_id": result["explicit_claim_result_bundle_id"],
        "explicit_claim_result_bundle_artifact": (result_bundle.artifact_index_artifact),
        "approved_claim_ids": approved_order,
        "accepted_for_direction_preparation": accepted,
        "action": action,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": reason,
        "confirmations": {key: True for key in EXPLICIT_CLAIM_RESULT_CONFIRMATIONS},
        "managed_contract_sha256": result["managed_contract_sha256"],
        "can_prepare_claim_direction_entry": action == "ACCEPT",
        "can_execute_claim_direction": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    decision_id = f"explicit_claim_result_decision_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "explicit_claim_result_decision_id": decision_id,
        **identity,
        "decided_at_utc": decided_at_utc,
    }
    decision = {**body, "decision_sha256": _sha(body)}
    validate_explicit_claim_result_researcher_decision(
        decision,
        result_bundle=result_bundle,
    )
    return decision


def validate_explicit_claim_result_researcher_decision(
    payload: Mapping[str, Any],
    *,
    result_bundle: ManagedExplicitClaimResultBundleStored,
) -> None:
    value = dict(payload)
    _validate_schema(value, "explicit_claim_result_researcher_decision.schema.json")
    required = {
        "schema_version",
        "explicit_claim_result_decision_id",
        "decision_sha256",
        "task_id",
        "control_session_id",
        "explicit_claim_entry_id",
        "explicit_claim_access_decision_id",
        "explicit_claim_attempt_id",
        "explicit_claim_execution_release_sha256",
        "inner_explicit_claim_workflow_id",
        "explicit_claim_proposal_bundle_id",
        "explicit_claim_result_bundle_id",
        "explicit_claim_result_bundle_artifact",
        "approved_claim_ids",
        "accepted_for_direction_preparation",
        "action",
        "researcher_id",
        "researcher_assurance",
        "decision_reason",
        "confirmations",
        "managed_contract_sha256",
        "can_prepare_claim_direction_entry",
        "can_execute_claim_direction",
        "can_enter_claim_ledger",
        "truth_assessed",
        "causal_conclusion_authorized",
        "clinical_recommendation_authorized",
        "decided_at_utc",
    }
    if set(value) != required:
        raise ManagedExplicitClaimResultError("Explicit Claim result decision fields drifted")
    result = result_bundle.bundle
    validate_managed_explicit_claim_result_bundle(result)
    body = dict(value)
    try:
        digest = str(body.pop("decision_sha256"))
        identity = dict(body)
        identity.pop("schema_version")
        decision_id = str(identity.pop("explicit_claim_result_decision_id"))
        identity.pop("decided_at_utc")
    except KeyError as error:
        raise ManagedExplicitClaimResultError(
            "Explicit Claim result decision fields drifted"
        ) from error
    expected_subset = [str(item) for item in value.get("accepted_for_direction_preparation", [])]
    approved = [item["claim_id"] for item in result["approved_claim_index"]]
    action = value.get("action")
    if (
        value.get("schema_version") != "0.1.0"
        or not _DECISION_ID.fullmatch(decision_id)
        or decision_id != f"explicit_claim_result_decision_{_sha(identity)[:16]}"
        or digest != _sha(body)
        or value.get("task_id") != result["task_id"]
        or value.get("control_session_id") != result["control_session_id"]
        or value.get("explicit_claim_result_bundle_id") != result["explicit_claim_result_bundle_id"]
        or value.get("explicit_claim_result_bundle_artifact")
        != result_bundle.artifact_index_artifact
        or value.get("approved_claim_ids") != approved
        or action not in {"ACCEPT", "REJECT"}
        or len(expected_subset) != len(set(expected_subset))
        or not set(expected_subset).issubset(approved)
        or (action == "ACCEPT" and not expected_subset)
        or (action == "REJECT" and bool(expected_subset))
        or value.get("can_prepare_claim_direction_entry") is not (action == "ACCEPT")
        or value.get("can_execute_claim_direction") is not False
        or value.get("can_enter_claim_ledger") is not False
        or value.get("truth_assessed") is not False
        or value.get("causal_conclusion_authorized") is not False
        or value.get("clinical_recommendation_authorized") is not False
    ):
        raise ManagedExplicitClaimResultError(
            "Explicit Claim result decision identity or permissions drifted"
        )
    expected_order = [item for item in approved if item in set(expected_subset)]
    if expected_subset != expected_order:
        raise ManagedExplicitClaimResultError("Explicit Claim accepted subset order drifted")
    confirmations = value.get("confirmations")
    if (
        not isinstance(confirmations, Mapping)
        or set(confirmations) != set(EXPLICIT_CLAIM_RESULT_CONFIRMATIONS)
        or any(item is not True for item in confirmations.values())
    ):
        raise ManagedExplicitClaimResultError("Explicit Claim result confirmations drifted")
    _utc(str(value.get("decided_at_utc", "")))


class ManagedExplicitClaimBundleStore:
    """Private immutable Store for Proposal and reviewed Result bundles."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_proposal(
        self, bundle: Mapping[str, Any]
    ) -> ManagedExplicitClaimProposalBundleStored:
        validate_managed_explicit_claim_proposal_bundle(bundle)
        return self._persist_bundle(
            bundle=dict(bundle),
            identity_field="explicit_claim_proposal_bundle_id",
            collection_name="proposal_bundles",
            bundle_filename="managed_explicit_claim_proposal_bundle.json",
            bundle_artifact_type="managed_explicit_claim_proposal_bundle",
            index_artifact_type=("managed_explicit_claim_proposal_bundle_artifact_index"),
            stored_type=ManagedExplicitClaimProposalBundleStored,
        )

    def load_proposal(
        self, *, task_id: str, bundle_id: str
    ) -> ManagedExplicitClaimProposalBundleStored:
        if not _PROPOSAL_ID.fullmatch(bundle_id):
            raise ManagedExplicitClaimResultError("Explicit Claim Proposal ID is invalid")
        stored = self._load_bundle(
            task_id=task_id,
            bundle_id=bundle_id,
            collection_name="proposal_bundles",
            bundle_filename="managed_explicit_claim_proposal_bundle.json",
            bundle_artifact_type="managed_explicit_claim_proposal_bundle",
            index_artifact_type=("managed_explicit_claim_proposal_bundle_artifact_index"),
            stored_type=ManagedExplicitClaimProposalBundleStored,
        )
        validate_managed_explicit_claim_proposal_bundle(stored.bundle)
        return stored

    def persist_result(self, bundle: Mapping[str, Any]) -> ManagedExplicitClaimResultBundleStored:
        validate_managed_explicit_claim_result_bundle(bundle)
        return self._persist_bundle(
            bundle=dict(bundle),
            identity_field="explicit_claim_result_bundle_id",
            collection_name="result_bundles",
            bundle_filename="managed_explicit_claim_result_bundle.json",
            bundle_artifact_type="managed_explicit_claim_result_bundle",
            index_artifact_type=("managed_explicit_claim_result_bundle_artifact_index"),
            stored_type=ManagedExplicitClaimResultBundleStored,
        )

    def load_result(
        self, *, task_id: str, bundle_id: str
    ) -> ManagedExplicitClaimResultBundleStored:
        if not _RESULT_ID.fullmatch(bundle_id):
            raise ManagedExplicitClaimResultError("Explicit Claim result ID is invalid")
        stored = self._load_bundle(
            task_id=task_id,
            bundle_id=bundle_id,
            collection_name="result_bundles",
            bundle_filename="managed_explicit_claim_result_bundle.json",
            bundle_artifact_type="managed_explicit_claim_result_bundle",
            index_artifact_type=("managed_explicit_claim_result_bundle_artifact_index"),
            stored_type=ManagedExplicitClaimResultBundleStored,
        )
        validate_managed_explicit_claim_result_bundle(stored.bundle)
        return stored

    def persist_decision(
        self,
        *,
        result_bundle: ManagedExplicitClaimResultBundleStored,
        decision: Mapping[str, Any],
    ) -> ExplicitClaimResultDecisionBundle:
        validate_explicit_claim_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
        result = result_bundle.bundle
        decision_id = str(decision["explicit_claim_result_decision_id"])
        path = (
            self._root
            / str(result["task_id"])
            / "explicit_claim"
            / "result_decisions"
            / str(result["explicit_claim_result_bundle_id"])
            / f"{decision_id}.json"
        )
        content = _canonical(decision)
        _reject_sensitive(content)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ManagedExplicitClaimResultError,
            invalid_directory_message="Explicit Claim decision Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".store.lock",
            error_type=ManagedExplicitClaimResultError,
            invalid_lock_message="Explicit Claim decision lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(decision) or stored_content != content:
                    raise ManagedExplicitClaimResultError(
                        "Explicit Claim decision identity collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        artifact = artifact_reference(
            artifact_type="explicit_claim_result_researcher_decision",
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )
        return ExplicitClaimResultDecisionBundle(dict(decision), artifact)

    def load_decision(
        self,
        *,
        result_bundle: ManagedExplicitClaimResultBundleStored,
        decision_id: str,
    ) -> ExplicitClaimResultDecisionBundle:
        if not _DECISION_ID.fullmatch(decision_id):
            raise ManagedExplicitClaimResultError("Explicit Claim result decision ID is invalid")
        result = result_bundle.bundle
        path = (
            self._root
            / str(result["task_id"])
            / "explicit_claim"
            / "result_decisions"
            / str(result["explicit_claim_result_bundle_id"])
            / f"{decision_id}.json"
        )
        decision, content = _read(path)
        validate_explicit_claim_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
        return ExplicitClaimResultDecisionBundle(
            decision,
            artifact_reference(
                artifact_type="explicit_claim_result_researcher_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _persist_bundle(self, **kwargs: Any):
        bundle = kwargs["bundle"]
        identity_field = kwargs["identity_field"]
        task_id = str(bundle["task_id"])
        bundle_id = str(bundle[identity_field])
        collection = self._root / task_id / "explicit_claim" / kwargs["collection_name"]
        ensure_private_directory_chain(
            self._root,
            collection,
            error_type=ManagedExplicitClaimResultError,
            invalid_directory_message="Explicit Claim bundle Store is unsafe",
            create=True,
        )
        with FileLock(
            collection / ".store.lock",
            error_type=ManagedExplicitClaimResultError,
            invalid_lock_message="Explicit Claim bundle lock is unsafe",
        ):
            target = collection / bundle_id
            if target.exists():
                existing = self._load_bundle(
                    task_id=task_id,
                    bundle_id=bundle_id,
                    collection_name=kwargs["collection_name"],
                    bundle_filename=kwargs["bundle_filename"],
                    bundle_artifact_type=kwargs["bundle_artifact_type"],
                    index_artifact_type=kwargs["index_artifact_type"],
                    stored_type=kwargs["stored_type"],
                )
                if existing.bundle != bundle:
                    raise ManagedExplicitClaimResultError("Explicit Claim bundle identity collided")
                return existing
            content = _canonical(bundle)
            _reject_sensitive(content)
            bundle_artifact = artifact_reference(
                artifact_type=kwargs["bundle_artifact_type"],
                relative_path=(
                    Path(task_id)
                    / "explicit_claim"
                    / kwargs["collection_name"]
                    / bundle_id
                    / kwargs["bundle_filename"]
                ).as_posix(),
                content=content,
            )
            index = {
                "schema_version": "0.1.0",
                "task_id": task_id,
                identity_field: bundle_id,
                **{
                    field_name: bundle[field_name]
                    for field_name in (
                        "explicit_claim_entry_id",
                        "explicit_claim_access_decision_id",
                        "explicit_claim_attempt_id",
                        "explicit_claim_execution_release_sha256",
                        "inner_explicit_claim_workflow_id",
                        "explicit_claim_proposal_bundle_id",
                        "explicit_claim_result_bundle_id",
                    )
                    if field_name in bundle
                },
                "bundle_artifact": bundle_artifact,
                "files": _bundle_files(bundle),
                "credential_scan": "PASS",
            }
            index_content = _canonical(index)
            staging = Path(tempfile.mkdtemp(prefix=".pending-explicit-claim-", dir=collection))
            staging.chmod(0o700)
            try:
                write_private(staging / kwargs["bundle_filename"], content)
                write_private(staging / "artifact_index.json", index_content)
                fsync_directory(staging)
                os.rename(staging, target)
                fsync_directory(collection)
            except BaseException:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
            return self._load_bundle(
                task_id=task_id,
                bundle_id=bundle_id,
                collection_name=kwargs["collection_name"],
                bundle_filename=kwargs["bundle_filename"],
                bundle_artifact_type=kwargs["bundle_artifact_type"],
                index_artifact_type=kwargs["index_artifact_type"],
                stored_type=kwargs["stored_type"],
            )

    def _load_bundle(self, **kwargs: Any):
        task_id = kwargs["task_id"]
        bundle_id = kwargs["bundle_id"]
        if not _TASK_ID.fullmatch(task_id):
            raise ManagedExplicitClaimResultError("Explicit Claim bundle path is invalid")
        target = self._root / task_id / "explicit_claim" / kwargs["collection_name"] / bundle_id
        bundle, content = _read(target / kwargs["bundle_filename"])
        index, index_content = _read(target / "artifact_index.json")
        for reference in _bundle_files(bundle):
            _verify_reference(self._root, reference)
        expected_artifact = artifact_reference(
            artifact_type=kwargs["bundle_artifact_type"],
            relative_path=(
                Path(task_id)
                / "explicit_claim"
                / kwargs["collection_name"]
                / bundle_id
                / kwargs["bundle_filename"]
            ).as_posix(),
            content=content,
        )
        if index.get("bundle_artifact") != expected_artifact:
            raise ManagedExplicitClaimResultError("Explicit Claim bundle index drifted")
        index_artifact = artifact_reference(
            artifact_type=kwargs["index_artifact_type"],
            relative_path=(
                Path(task_id)
                / "explicit_claim"
                / kwargs["collection_name"]
                / bundle_id
                / "artifact_index.json"
            ).as_posix(),
            content=index_content,
        )
        return kwargs["stored_type"](bundle, expected_artifact, index, index_artifact)


def _bundle_files(bundle: Mapping[str, Any]) -> list[dict[str, Any]]:
    suffixes = ("_artifact",)
    return [
        dict(value)
        for key, value in bundle.items()
        if key.endswith(suffixes)
        and isinstance(value, Mapping)
        and set(value) == {"artifact_type", "relative_path", "sha256", "byte_size", "media_type"}
    ]


def _verify_reference(root: Path, reference: Mapping[str, Any]) -> None:
    relative = Path(str(reference["relative_path"]))
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file() or path.is_symlink():
        raise ManagedExplicitClaimResultError("Explicit Claim Artifact is unsafe")
    content = path.read_bytes()
    if (
        len(content) != reference["byte_size"]
        or hashlib.sha256(content).hexdigest() != reference["sha256"]
    ):
        raise ManagedExplicitClaimResultError("Explicit Claim Artifact drifted")


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    content = path.read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManagedExplicitClaimResultError("Explicit Claim JSON is invalid") from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ManagedExplicitClaimResultError("Explicit Claim JSON is not canonical")
    return payload, content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ManagedExplicitClaimResultError,
        error_message="Explicit Claim JSON cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ManagedExplicitClaimResultError("Timestamp must be ISO-8601") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ManagedExplicitClaimResultError("Timestamp must include an offset")


def _text(value: str, field: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > limit:
        raise ManagedExplicitClaimResultError(f"{field} is invalid")
    return normalized


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ManagedExplicitClaimResultError,
        invalid_json_message="Explicit Claim JSON is invalid",
        sensitive_field_message="Explicit Claim JSON contains a credential",
        nesting_message="Explicit Claim JSON nesting is unsafe",
    )


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ManagedExplicitClaimResultError(
            "Explicit Claim result failed schema validation"
        ) from error
