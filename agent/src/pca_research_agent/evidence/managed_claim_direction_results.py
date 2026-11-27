"""Managed M4k Proposal bundle and immutable Artifact index."""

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
from pca_research_agent.coordinator.models import ControlAction, ControlEvent, ControlEventKind
from pca_research_agent.coordinator.store import control_event_sha256
from pca_research_agent.evidence.claim_direction_models import ClaimDirectionManifest
from pca_research_agent.evidence.managed_claim_direction import (
    ManagedClaimDirectionEntryBundle,
    validate_managed_claim_direction_entry,
)
from pca_research_agent.evidence.managed_claim_direction_access import (
    ClaimDirectionAccessDecisionBundle,
    ClaimDirectionExecutionReleaseBundle,
)
from pca_research_agent.evidence.managed_claim_direction_attempts import (
    ClaimDirectionAttemptAuthorizationBundle,
    ClaimDirectionRejectedAttemptBundle,
)
from pca_research_agent.evidence.managed_claim_direction_batch_contract import (
    validate_claim_direction_batch_proposal,
    validate_claim_direction_batch_review,
)
from pca_research_agent.evidence.managed_claim_direction_host_runtime import (
    ClaimDirectionHostRuntimeError,
    validate_claim_direction_host_usage_report,
)
from pca_research_agent.evidence.relevance_proposal_bundle import (
    RelevanceProposalBundleError,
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

_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_ATTEMPT_ID = re.compile(r"^claim_direction_attempt_[0-9a-f]{16}$")
_AUTH_ID = re.compile(r"^claim_direction_attempt_authorization_[0-9a-f]{16}$")
_BUNDLE_ID = re.compile(r"^claim_direction_proposal_bundle_[0-9a-f]{16}$")
_RESULT_ID = re.compile(r"^claim_direction_result_bundle_[0-9a-f]{16}$")
_DECISION_ID = re.compile(r"^claim_direction_result_decision_[0-9a-f]{16}$")

CLAIM_DIRECTION_RESULT_CONFIRMATIONS = (
    "REVIEWED_EXACT_PAIR_ORDINAL_INDEX",
    "REVIEWED_PER_CLAIM_COUNTS",
    "REVIEWED_OVERRIDE_AND_BLOCKED_PAIR_INDEX",
    "REVIEWED_POSITION_AND_TAIL_DISTRIBUTIONS",
    "REVIEWED_VERBATIM_EVIDENCE_SPANS",
    "ACCEPTS_ABSTRACT_ONLY_BOUNDARY",
    "ACKNOWLEDGES_BATCH_CONDITIONING_DIFFERENCE",
    "ACKNOWLEDGES_BLOCK_EXCLUDES_WHOLE_CLAIM",
    "ACKNOWLEDGES_DIRECTION_NOT_TRUTH_OR_QUALITY",
    "ACKNOWLEDGES_NO_AUTOMATIC_APPRAISAL_OR_CLAIM_LEDGER",
)


class ManagedClaimDirectionResultError(RuntimeError):
    """Raised when an M4k managed result Artifact cannot be trusted."""


@dataclass(frozen=True, slots=True)
class ManagedClaimDirectionProposalBundleStored:
    bundle: dict[str, Any]
    bundle_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ManagedClaimDirectionResultBundleStored:
    bundle: dict[str, Any]
    bundle_artifact: dict[str, Any]
    artifact_index: dict[str, Any]
    artifact_index_artifact: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ClaimDirectionResultDecisionBundle:
    decision: dict[str, Any]
    decision_artifact: dict[str, Any]


def build_managed_claim_direction_proposal_bundle(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    decision_bundle: ClaimDirectionAccessDecisionBundle,
    release_bundle: ClaimDirectionExecutionReleaseBundle,
    request: Mapping[str, Any],
    request_artifact: Mapping[str, Any],
    source_action_intent: ControlEvent,
    authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    prior_rejections: Sequence[ClaimDirectionRejectedAttemptBundle],
    proposal: Mapping[str, Any],
    proposal_artifact: Mapping[str, Any],
    host_assertion: Mapping[str, Any],
    inner_stage_index: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Bind a whole validated batch and every deterministic inner Proposal/check."""

    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    authorization = authorization_bundle.authorization
    validate_managed_claim_direction_entry(entry)
    validate_claim_direction_batch_proposal(proposal, entry_bundle=entry_bundle)
    if (
        source_action_intent.schema_version != "9.0.0"
        or source_action_intent.event_kind is not ControlEventKind.ACTION_INTENT
        or source_action_intent.action_type
        is not ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL
        or request.get("schema_version") != "0.5.0"
        or request.get("action_type") != ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_PROPOSAL.value
        or source_action_intent.model_action_request_artifact != dict(request_artifact)
        or source_action_intent.claim_direction_attempt_id
        != request.get("claim_direction_attempt_id")
        or request.get("claim_direction_entry_id") != entry["claim_direction_entry_id"]
        or request.get("claim_direction_access_decision_id")
        != decision["claim_direction_access_decision_id"]
        or request.get("claim_direction_execution_release_sha256")
        != release["claim_direction_execution_release_sha256"]
        or request.get("batch_digest") != entry["batch_digest"]
        or authorization.get("model_action_request_id") != request.get("model_action_request_id")
        or authorization.get("claim_direction_attempt_id")
        != request.get("claim_direction_attempt_id")
        or authorization.get("action_type") != request.get("action_type")
    ):
        raise ManagedClaimDirectionResultError(
            "Claim Direction Proposal differs from its exact authority"
        )
    try:
        assertion = normalize_relevance_host_assertion(
            host_assertion,
            expected_stage_name="ClaimDirectionBatchProposal",
        )
    except RelevanceProposalBundleError as error:
        raise ManagedClaimDirectionResultError(str(error)) from error
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    provenance = dict(proposal.get("model_provenance", {}))
    expected_mode = {
        "Codex": "CODEX_HOST",
        "Claude Code": "CLAUDE_CODE_HOST",
    }.get(assertion["host_client_label"], "OTHER_HOST")
    if (
        executor != request["model_executor_identity_sha256"]
        or executor != authorization["model_executor_identity_sha256"]
        or provenance.get("provider") != assertion["model_provider_label"]
        or provenance.get("model") != assertion["model_name_label"]
        or provenance.get("mode") != expected_mode
        or proposal_artifact.get("artifact_type") != "claim_direction_batch_proposal"
    ):
        raise ManagedClaimDirectionResultError(
            "Claim Direction Proposal Host provenance differs from authorization"
        )
    rejected_index = [
        {
            "attempt_index": item.rejection["attempt_index"],
            "claim_direction_rejected_attempt_id": item.rejection[
                "claim_direction_rejected_attempt_id"
            ],
            "rejection_artifact": item.rejection_artifact,
            "failure_code": item.rejection["failure_code"],
        }
        for item in prior_rejections
    ]
    success_index = int(authorization["attempt_index"])
    if [item["attempt_index"] for item in rejected_index] != list(range(1, success_index)):
        raise ManagedClaimDirectionResultError(
            "Claim Direction Proposal prior attempt chain is incomplete"
        )
    normalized_inner = [dict(item) for item in inner_stage_index]
    if len(normalized_inner) != entry["claim_count"]:
        raise ManagedClaimDirectionResultError(
            "Claim Direction Proposal inner stage count differs from entry"
        )
    for ordinal, (claim, item) in enumerate(
        zip(entry["claims"], normalized_inner, strict=True),
        start=1,
    ):
        if (
            item.get("claim_ordinal") != ordinal
            or item.get("claim_id") != claim["claim_id"]
            or item.get("inner_direction_workflow_id") != claim["inner_direction_workflow_id"]
            or item.get("proposal_artifact", {}).get("artifact_type") != "claim_direction_proposal"
            or item.get("deterministic_check_artifact", {}).get("artifact_type")
            != "claim_direction_check"
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction Proposal inner stage index drifted"
            )
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "source_action_intent_event_id": source_action_intent.event_id,
        "source_action_intent_sha256": control_event_sha256(source_action_intent),
        "action_key_sha256": source_action_intent.action_key_sha256,
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "claim_direction_entry_artifact": entry_bundle.entry_artifact,
        "claim_direction_access_decision_id": decision["claim_direction_access_decision_id"],
        "claim_direction_access_decision_artifact": decision_bundle.decision_artifact,
        "claim_direction_execution_release_id": release["claim_direction_execution_release_id"],
        "claim_direction_execution_release_sha256": release[
            "claim_direction_execution_release_sha256"
        ],
        "claim_direction_execution_release_artifact": release_bundle.release_artifact,
        "claim_direction_attempt_id": request["claim_direction_attempt_id"],
        "batch_digest": entry["batch_digest"],
        "inner_direction_workflow_ids": list(entry["inner_direction_workflow_ids"]),
        "model_action_request_id": request["model_action_request_id"],
        "model_action_request_artifact": dict(request_artifact),
        "successful_authorization_id": authorization["claim_direction_attempt_authorization_id"],
        "successful_authorization_artifact": authorization_bundle.authorization_artifact,
        "successful_attempt_index": success_index,
        "rejected_attempt_index": rejected_index,
        "proposal_executor_identity_sha256": executor,
        "proposal_host_assertion": assertion,
        "proposal_model_provenance": provenance,
        "outer_proposal_artifact": dict(proposal_artifact),
        "outer_proposal_sha256": proposal_artifact["sha256"],
        "pair_count": entry["pair_count"],
        "inner_stage_index": normalized_inner,
        "stage_completion": {
            "ClaimDirectionBatchProposal": "PASS",
            "LocalDeterministicSplit": "PASS",
            "ClaimDirectionBatchReview": "PENDING",
        },
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "proposal_release_leg_consumed": True,
        "review_release_leg_consumed": False,
        "claim_direction_executed": False,
        "can_prepare_evidence_appraisal_entry": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
    }
    bundle_id = f"claim_direction_proposal_bundle_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_proposal_bundle_id": bundle_id,
        **identity,
        "artifact_index_relative_path": (
            f"{entry['task_id']}/claim_direction/proposal_bundles/{bundle_id}/artifact_index.json"
        ),
    }
    bundle = {**body, "bundle_sha256": _sha(body)}
    validate_managed_claim_direction_proposal_bundle(bundle)
    return bundle


def validate_managed_claim_direction_proposal_bundle(payload: Mapping[str, Any]) -> None:
    value = dict(payload)
    _validate_schema(value, "managed_claim_direction_proposal_bundle.schema.json")
    body = dict(value)
    digest = str(body.pop("bundle_sha256"))
    if digest != _sha(body):
        raise ManagedClaimDirectionResultError("Claim Direction Proposal bundle digest drifted")
    identity = dict(body)
    identity.pop("schema_version")
    bundle_id = str(identity.pop("claim_direction_proposal_bundle_id"))
    identity.pop("artifact_index_relative_path")
    if (
        not _BUNDLE_ID.fullmatch(bundle_id)
        or bundle_id != f"claim_direction_proposal_bundle_{_sha(identity)[:16]}"
        or value["pair_count"] < 1
        or len(value["inner_stage_index"]) != len(value["inner_direction_workflow_ids"])
        or value["stage_completion"]
        != {
            "ClaimDirectionBatchProposal": "PASS",
            "LocalDeterministicSplit": "PASS",
            "ClaimDirectionBatchReview": "PENDING",
        }
    ):
        raise ManagedClaimDirectionResultError("Claim Direction Proposal bundle identity drifted")


def build_managed_claim_direction_result_bundle(
    *,
    entry_bundle: ManagedClaimDirectionEntryBundle,
    decision_bundle: ClaimDirectionAccessDecisionBundle,
    release_bundle: ClaimDirectionExecutionReleaseBundle,
    proposal_bundle: ManagedClaimDirectionProposalBundleStored,
    proposal_payload: Mapping[str, Any],
    review_request: Mapping[str, Any],
    review_request_artifact: Mapping[str, Any],
    review_intent: ControlEvent,
    authorization_bundle: ClaimDirectionAttemptAuthorizationBundle,
    prior_rejections: Sequence[ClaimDirectionRejectedAttemptBundle],
    review: Mapping[str, Any],
    review_artifact: Mapping[str, Any],
    review_host_assertion: Mapping[str, Any],
    inner_terminal_index: Sequence[Mapping[str, Any]],
    host_usage_report: Mapping[str, Any] | None = None,
    host_usage_report_artifact: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind one independently reviewed batch to all exact inner terminal manifests."""

    entry = entry_bundle.entry
    decision = decision_bundle.decision
    release = release_bundle.release
    proposal = proposal_bundle.bundle
    authorization = authorization_bundle.authorization
    validate_managed_claim_direction_entry(entry)
    validate_managed_claim_direction_proposal_bundle(proposal)
    validate_claim_direction_batch_proposal(proposal_payload, entry_bundle=entry_bundle)
    validate_claim_direction_batch_review(review, entry_bundle=entry_bundle)
    try:
        assertion = normalize_relevance_host_assertion(
            review_host_assertion,
            expected_stage_name="ClaimDirectionBatchReview",
        )
    except RelevanceProposalBundleError as error:
        raise ManagedClaimDirectionResultError(str(error)) from error
    executor = model_executor_identity(
        model_provider_label=assertion["model_provider_label"],
        model_name_label=assertion["model_name_label"],
        host_client_label=assertion["host_client_label"],
    )
    actual_independence = derive_model_independence_assurance(
        predecessor=proposal["proposal_host_assertion"],
        reviewer=assertion,
    )
    review_provenance = dict(review.get("model_provenance", {}))
    expected_mode = {
        "Codex": "CODEX_HOST",
        "Claude Code": "CLAUDE_CODE_HOST",
    }.get(assertion["host_client_label"], "OTHER_HOST")
    if (
        review_intent.schema_version != "9.0.0"
        or review_intent.event_kind is not ControlEventKind.ACTION_INTENT
        or review_intent.action_type is not ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW
        or review_intent.claim_direction_proposal_bundle_id
        != proposal["claim_direction_proposal_bundle_id"]
        or review_request.get("schema_version") not in {"0.5.0", "0.6.0"}
        or review_request.get("action_type")
        != ControlAction.EXECUTE_CLAIM_DIRECTION_BATCH_REVIEW.value
        or review_request.get("claim_direction_proposal_artifact")
        != proposal_bundle.artifact_index_artifact
        or review_request.get("claim_direction_entry_id") != entry["claim_direction_entry_id"]
        or review_request.get("claim_direction_access_decision_id")
        != decision["claim_direction_access_decision_id"]
        or review_request.get("claim_direction_execution_release_sha256")
        != release["claim_direction_execution_release_sha256"]
        or review_request.get("batch_digest") != entry["batch_digest"]
        or authorization.get("model_action_request_id")
        != review_request.get("model_action_request_id")
        or authorization.get("claim_direction_attempt_id")
        != review_request.get("claim_direction_attempt_id")
        or executor != review_request.get("model_executor_identity_sha256")
        or executor != authorization.get("model_executor_identity_sha256")
        or assertion["host_session_label_sha256"]
        == proposal["proposal_host_assertion"]["host_session_label_sha256"]
        or actual_independence
        not in {"DISTINCT_SESSION_SELF_ASSERTED", "DISTINCT_MODEL_FAMILY_SELF_ASSERTED"}
        or review_provenance.get("provider") != assertion["model_provider_label"]
        or review_provenance.get("model") != assertion["model_name_label"]
        or review_provenance.get("mode") != expected_mode
        or review_artifact.get("artifact_type") != "claim_direction_batch_review"
    ):
        raise ManagedClaimDirectionResultError(
            "Claim Direction Review differs from its exact authority"
        )
    runtime_identity: dict[str, Any] = {}
    is_r1 = review_request.get("schema_version") == "0.6.0"
    if is_r1:
        if host_usage_report is None or host_usage_report_artifact is None:
            raise ManagedClaimDirectionResultError(
                "Claim Direction R1 result requires its Host usage report"
            )
        try:
            validate_claim_direction_host_usage_report(
                host_usage_report,
                profile=review_request["host_runtime_profile"],
                preflight=review_request["host_runtime_preflight"],
            )
        except (KeyError, ClaimDirectionHostRuntimeError) as error:
            raise ManagedClaimDirectionResultError(str(error)) from error
        if (
            host_usage_report.get("adoption_eligible") is not True
            or host_usage_report.get("claim_direction_attempt_authorization_id")
            != authorization["claim_direction_attempt_authorization_id"]
            or host_usage_report.get("authorization_sha256")
            != authorization["authorization_sha256"]
            or host_usage_report.get("attempt_token_sha256")
            != authorization["attempt_token_sha256"]
            or host_usage_report_artifact.get("artifact_type")
            != "claim_direction_host_usage_report"
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction R1 Host usage differs from its result authority"
            )
        runtime_identity = {
            "claim_direction_host_usage_report_id": host_usage_report[
                "claim_direction_host_usage_report_id"
            ],
            "host_usage_report_sha256": host_usage_report["host_usage_report_sha256"],
            "host_usage_report_artifact": dict(host_usage_report_artifact),
            "host_runtime_controls_verified": True,
        }
    elif host_usage_report is not None or host_usage_report_artifact is not None:
        raise ManagedClaimDirectionResultError(
            "Legacy Claim Direction result cannot claim R1 Host usage"
        )
    rejected_index = [
        {
            "attempt_index": item.rejection["attempt_index"],
            "claim_direction_rejected_attempt_id": item.rejection[
                "claim_direction_rejected_attempt_id"
            ],
            "rejection_artifact": item.rejection_artifact,
            "failure_code": item.rejection["failure_code"],
        }
        for item in prior_rejections
    ]
    success_index = int(authorization["attempt_index"])
    if [item["attempt_index"] for item in rejected_index] != list(range(1, success_index)):
        raise ManagedClaimDirectionResultError(
            "Claim Direction Review prior attempt chain is incomplete"
        )
    terminals = [dict(item) for item in inner_terminal_index]
    if len(terminals) != entry["claim_count"]:
        raise ManagedClaimDirectionResultError(
            "Claim Direction Review inner terminal count differs from entry"
        )
    proposal_pairs = list(proposal_payload["pairs"])
    review_pairs = list(review["pairs"])
    directions = (
        "SUPPORTS",
        "REFUTES",
        "MIXED",
        "DOES_NOT_ADDRESS",
        "INSUFFICIENT_EVIDENCE",
    )
    pair_index: list[dict[str, Any]] = []
    per_claim: list[dict[str, Any]] = []
    override_pairs: list[dict[str, Any]] = []
    blocked_pairs: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for claim_position, (claim, terminal) in enumerate(
        zip(entry["claims"], terminals, strict=True),
        start=1,
    ):
        manifest_payload = terminal.get("manifest")
        if not isinstance(manifest_payload, Mapping):
            raise ManagedClaimDirectionResultError(
                "Claim Direction inner terminal omitted its manifest"
            )
        try:
            manifest = ClaimDirectionManifest.from_dict(dict(manifest_payload))
        except ValueError as error:
            raise ManagedClaimDirectionResultError(
                "Claim Direction inner terminal manifest is invalid"
            ) from error
        if (
            terminal.get("claim_ordinal") != claim_position
            or terminal.get("claim_id") != claim["claim_id"]
            or terminal.get("inner_direction_workflow_id") != claim["inner_direction_workflow_id"]
            or manifest.claim_id != claim["claim_id"]
            or manifest.workflow_id != claim["inner_direction_workflow_id"]
            or manifest.task_id != entry["task_id"]
            or terminal.get("manifest_artifact", {}).get("artifact_type")
            != "claim_direction_manifest"
            or terminal.get("manifest_index_artifact", {}).get("artifact_type")
            != "claim_direction_manifest_artifact_index"
            or terminal.get("review_artifact", {}).get("artifact_type")
            != "claim_direction_scientific_review"
            or manifest.can_enter_claim_ledger is not False
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction inner terminal identity drifted"
            )
        start = (claim_position - 1) * entry["record_count"]
        stop = claim_position * entry["record_count"]
        claim_proposals = proposal_pairs[start:stop]
        claim_reviews = review_pairs[start:stop]
        manifest_records = [record for record in manifest.to_dict()["records"]]
        if len(manifest_records) != entry["record_count"]:
            raise ManagedClaimDirectionResultError(
                "Claim Direction inner terminal record count drifted"
            )
        counts = {direction: 0 for direction in directions}
        blocked_count = 0
        for record_position, (proposed, reviewed, final_record) in enumerate(
            zip(claim_proposals, claim_reviews, manifest_records, strict=True),
            start=1,
        ):
            final_direction = reviewed["final_direction"]
            expected_spans = (
                proposed["evidence_spans"]
                if reviewed["action"] == "AGREE"
                else reviewed["evidence_spans"]
            )
            if (
                final_record["pmid"] != proposed["pmid"]
                or reviewed["pmid"] != proposed["pmid"]
                or reviewed["claim_id"] != claim["claim_id"]
                or proposed["claim_id"] != claim["claim_id"]
                or final_record["proposed_direction"] != proposed["direction"]
                or final_record["review_action"] != reviewed["action"]
                or final_record["final_direction"] != final_direction
                or final_record["evidence_spans"] != expected_spans
            ):
                raise ManagedClaimDirectionResultError(
                    "Claim Direction inner terminal record differs from batch output"
                )
            ordinal = int(proposed["pair_ordinal"])
            row = {
                "pair_ordinal": ordinal,
                "claim_ordinal": claim_position,
                "record_position": record_position,
                "claim_id": claim["claim_id"],
                "pmid": proposed["pmid"],
                "proposed_direction": proposed["direction"],
                "review_action": reviewed["action"],
                "final_direction": final_direction,
                "evidence_spans": list(expected_spans),
                "limitations": list(proposed["limitations"]),
            }
            if "quantity_audit" in final_record:
                row["quantity_audit"] = dict(final_record["quantity_audit"])
            pair_index.append(row)
            if reviewed["action"] == "OVERRIDE":
                override_pairs.append(
                    {
                        "pair_ordinal": ordinal,
                        "claim_id": claim["claim_id"],
                        "pmid": proposed["pmid"],
                        "proposed_direction": proposed["direction"],
                        "final_direction": final_direction,
                    }
                )
            if final_direction is None:
                blocked_count += 1
                blocked_pairs.append(
                    {
                        "pair_ordinal": ordinal,
                        "claim_id": claim["claim_id"],
                        "pmid": proposed["pmid"],
                    }
                )
            else:
                counts[str(final_direction)] += 1
        directional_count = counts["SUPPORTS"] + counts["REFUTES"] + counts["MIXED"]
        status = manifest.status.value
        claim_result = {
            "claim_ordinal": claim_position,
            "claim_id": claim["claim_id"],
            "target_claim": claim["target_claim"],
            "inner_direction_workflow_id": claim["inner_direction_workflow_id"],
            "direction_screening_id": manifest.direction_screening_id,
            "inner_status": status,
            "direction_counts": counts,
            "blocked_count": blocked_count,
            "directional_count": directional_count,
            "can_proceed_to_evidence_strength_assessment": (
                manifest.can_proceed_to_evidence_strength_assessment
            ),
        }
        if manifest.schema_version == "1.2.0":
            claim_result.update(
                {
                    "quantity_audited_count": manifest.quantity_audited_count,
                    "quantity_complete_count": manifest.quantity_complete_count,
                    "quantity_limited_count": manifest.quantity_limited_count,
                }
            )
        per_claim.append(claim_result)
        if (
            status == "APPROVED"
            and blocked_count == 0
            and directional_count > 0
            and manifest.can_proceed_to_evidence_strength_assessment
        ):
            eligible.append(
                {
                    "claim_ordinal": claim_position,
                    "claim_id": claim["claim_id"],
                    "target_claim": claim["target_claim"],
                    "inner_direction_workflow_id": claim["inner_direction_workflow_id"],
                    "direction_screening_id": manifest.direction_screening_id,
                }
            )
    if [item["pair_ordinal"] for item in pair_index] != list(range(1, entry["pair_count"] + 1)):
        raise ManagedClaimDirectionResultError("Claim Direction pair ordinal index is incomplete")
    position_distribution = _direction_distribution(
        pair_index,
        grouping_key="record_position",
        groups=entry["record_count"],
        directions=directions,
    )
    quartile_groups = min(4, entry["pair_count"])
    quartile_rows = [
        {
            **item,
            "ordinal_quartile": _ordinal_quartile(
                int(item["pair_ordinal"]),
                entry["pair_count"],
            ),
        }
        for item in pair_index
    ]
    quartile_distribution = _direction_distribution(
        quartile_rows,
        grouping_key="ordinal_quartile",
        groups=quartile_groups,
        directions=directions,
    )
    identity = {
        "task_id": entry["task_id"],
        "control_session_id": entry["control_session_id"],
        "source_action_intent_event_id": review_intent.event_id,
        "source_action_intent_sha256": control_event_sha256(review_intent),
        "action_key_sha256": review_intent.action_key_sha256,
        "claim_direction_entry_id": entry["claim_direction_entry_id"],
        "claim_direction_entry_artifact": entry_bundle.entry_artifact,
        "claim_direction_access_decision_id": decision["claim_direction_access_decision_id"],
        "claim_direction_access_decision_artifact": decision_bundle.decision_artifact,
        "claim_direction_execution_release_id": release["claim_direction_execution_release_id"],
        "claim_direction_execution_release_sha256": release[
            "claim_direction_execution_release_sha256"
        ],
        "claim_direction_execution_release_artifact": release_bundle.release_artifact,
        "claim_direction_proposal_bundle_id": proposal["claim_direction_proposal_bundle_id"],
        "claim_direction_proposal_bundle_artifact": (proposal_bundle.artifact_index_artifact),
        "claim_direction_attempt_id": review_request["claim_direction_attempt_id"],
        "batch_digest": entry["batch_digest"],
        "inner_direction_workflow_ids": list(entry["inner_direction_workflow_ids"]),
        "review_model_action_request_id": review_request["model_action_request_id"],
        "review_model_action_request_artifact": dict(review_request_artifact),
        "successful_authorization_id": authorization["claim_direction_attempt_authorization_id"],
        "successful_authorization_artifact": authorization_bundle.authorization_artifact,
        "successful_attempt_index": success_index,
        "rejected_attempt_index": rejected_index,
        "review_executor_identity_sha256": executor,
        "review_host_assertion": assertion,
        "review_model_provenance": review_provenance,
        **runtime_identity,
        "actual_independence_assurance": actual_independence,
        "runtime_verifiable_model_identity": False,
        "outer_review_artifact": dict(review_artifact),
        "outer_review_sha256": review_artifact["sha256"],
        "claim_count": entry["claim_count"],
        "record_count": entry["record_count"],
        "pair_count": entry["pair_count"],
        "inner_terminal_index": terminals,
        "pair_ordinal_index": pair_index,
        "per_claim_results": per_claim,
        "record_position_distribution": position_distribution,
        "ordinal_quartile_distribution": quartile_distribution,
        "override_pair_index": override_pairs,
        "blocked_pair_index": blocked_pairs,
        "appraisal_eligible_claim_index": eligible,
        "stage_completion": {
            "ClaimDirectionBatchProposal": "PASS",
            "LocalDeterministicSplit": "PASS",
            "ClaimDirectionBatchReview": "PASS",
            "InnerTerminalManifests": "PASS",
        },
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "mixed_min_two_spans_checked": True,
        "mixed_two_sided_semantics_machine_checked": False,
        "inner_appraisal_fit_is_not_task_authorization": True,
        "proposal_release_leg_consumed": True,
        "review_release_leg_consumed": True,
        "claim_direction_executed": True,
        "can_prepare_evidence_appraisal_entry": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    result_id = f"claim_direction_result_bundle_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.2.0" if is_r1 else "0.1.0",
        "claim_direction_result_bundle_id": result_id,
        **identity,
        "artifact_index_relative_path": (
            f"{entry['task_id']}/claim_direction/result_bundles/{result_id}/artifact_index.json"
        ),
    }
    result = {**body, "bundle_sha256": _sha(body)}
    validate_managed_claim_direction_result_bundle(result)
    return result


def validate_managed_claim_direction_result_bundle(payload: Mapping[str, Any]) -> None:
    value = dict(payload)
    _validate_schema(value, "managed_claim_direction_result_bundle.schema.json")
    body = dict(value)
    digest = str(body.pop("bundle_sha256"))
    if digest != _sha(body):
        raise ManagedClaimDirectionResultError("Claim Direction result bundle digest drifted")
    identity = dict(body)
    identity.pop("schema_version")
    result_id = str(identity.pop("claim_direction_result_bundle_id"))
    identity.pop("artifact_index_relative_path")
    pair_index = value["pair_ordinal_index"]
    per_claim = value["per_claim_results"]
    expected_overrides = [
        {
            "pair_ordinal": item["pair_ordinal"],
            "claim_id": item["claim_id"],
            "pmid": item["pmid"],
            "proposed_direction": item["proposed_direction"],
            "final_direction": item["final_direction"],
        }
        for item in pair_index
        if item.get("review_action") == "OVERRIDE"
    ]
    expected_blocked = [
        {
            "pair_ordinal": item["pair_ordinal"],
            "claim_id": item["claim_id"],
            "pmid": item["pmid"],
        }
        for item in pair_index
        if item.get("review_action") == "BLOCK"
    ]
    distributions = (
        value["record_position_distribution"],
        value["ordinal_quartile_distribution"],
    )
    _validate_optional_quantity_audits(pair_index, per_claim)
    if (
        not _RESULT_ID.fullmatch(result_id)
        or result_id != f"claim_direction_result_bundle_{_sha(identity)[:16]}"
        or len(value["inner_direction_workflow_ids"]) != value["claim_count"]
        or len(value["inner_terminal_index"]) != value["claim_count"]
        or len(per_claim) != value["claim_count"]
        or len(pair_index) != value["pair_count"]
        or [item.get("pair_ordinal") for item in pair_index]
        != list(range(1, value["pair_count"] + 1))
        or len(value["record_position_distribution"]) != value["record_count"]
        or len(value["ordinal_quartile_distribution"]) != min(4, value["pair_count"])
        or any(
            sum(int(row.get("pair_count", -1)) for row in distribution) != value["pair_count"]
            for distribution in distributions
        )
        or value["override_pair_index"] != expected_overrides
        or value["blocked_pair_index"] != expected_blocked
        or any(
            sum(int(count) for count in item.get("direction_counts", {}).values())
            + int(item.get("blocked_count", -1))
            != value["record_count"]
            for item in per_claim
        )
        or value["stage_completion"]
        != {
            "ClaimDirectionBatchProposal": "PASS",
            "LocalDeterministicSplit": "PASS",
            "ClaimDirectionBatchReview": "PASS",
            "InnerTerminalManifests": "PASS",
        }
    ):
        raise ManagedClaimDirectionResultError(
            "Claim Direction result identity, counts, or stages drifted"
        )


def _validate_optional_quantity_audits(
    pair_index: Sequence[Mapping[str, Any]],
    per_claim: Sequence[Mapping[str, Any]],
) -> None:
    """Validate new audits when present without invalidating historical bundles."""

    present = ["quantity_audit" in item for item in pair_index]
    if not any(present):
        if any(
            any(
                key in item
                for key in (
                    "quantity_audited_count",
                    "quantity_complete_count",
                    "quantity_limited_count",
                )
            )
            for item in per_claim
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction quantity summary lacks pair audits"
            )
        return
    if not all(present):
        raise ManagedClaimDirectionResultError(
            "Claim Direction quantity audits are only partially present"
        )

    required = {
        "status",
        "abstract_cohort_quantity_matches",
        "abstract_cooccurrence_quantity_matches",
        "abstract_test_statistic_matches",
        "span_cohort_quantity_matches",
        "span_cooccurrence_quantity_matches",
        "span_test_statistic_matches",
        "can_state_magnitude",
    }
    statuses = {
        "COMPLETE_IN_EVIDENCE_SPANS",
        "INCOMPLETE_IN_EVIDENCE_SPANS",
        "QUANTITY_NOT_IN_ABSTRACT",
        "NOT_APPLICABLE",
    }
    match_keys = required - {"status", "can_state_magnitude"}
    for item in pair_index:
        audit = item["quantity_audit"]
        if (
            not isinstance(audit, Mapping)
            or set(audit) != required
            or audit.get("status") not in statuses
            or type(audit.get("can_state_magnitude")) is not bool
            or audit.get("can_state_magnitude")
            is not (audit.get("status") == "COMPLETE_IN_EVIDENCE_SPANS")
            or any(
                not isinstance(audit.get(key), list)
                or any(not isinstance(value, str) or not value for value in audit[key])
                for key in match_keys
            )
        ):
            raise ManagedClaimDirectionResultError("Claim Direction quantity audit is invalid")

    for claim in per_claim:
        rows = [
            item for item in pair_index if item.get("claim_ordinal") == claim.get("claim_ordinal")
        ]
        audited = sum(item["quantity_audit"]["status"] != "NOT_APPLICABLE" for item in rows)
        complete = sum(
            item["quantity_audit"]["status"] == "COMPLETE_IN_EVIDENCE_SPANS" for item in rows
        )
        limited = audited - complete
        if (
            claim.get("quantity_audited_count") != audited
            or claim.get("quantity_complete_count") != complete
            or claim.get("quantity_limited_count") != limited
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction quantity summary differs from pair audits"
            )


def build_claim_direction_result_researcher_decision(
    *,
    result_bundle: ManagedClaimDirectionResultBundleStored,
    action: str,
    accepted_for_appraisal_entry_preparation: Sequence[str],
    researcher_id: str,
    decision_reason: str,
    confirmations: Mapping[str, bool],
    decided_at_utc: str,
    _skip_validation: bool = False,
) -> dict[str, Any]:
    """Build the only researcher gate after a complete managed Direction result."""

    result = result_bundle.bundle
    validate_managed_claim_direction_result_bundle(result)
    if action not in {"ACCEPT", "ACCEPT_NO_ELIGIBLE_OUTPUT", "REJECT"}:
        raise ManagedClaimDirectionResultError("Claim Direction result decision action is invalid")
    _utc(decided_at_utc)
    researcher = _text(researcher_id, "researcher_id", 200)
    reason = _text(decision_reason, "decision_reason", 2_000)
    if set(confirmations) != set(CLAIM_DIRECTION_RESULT_CONFIRMATIONS) or any(
        value is not True for value in confirmations.values()
    ):
        raise ManagedClaimDirectionResultError(
            "Claim Direction result decision requires every confirmation"
        )
    eligible = [item["claim_id"] for item in result["appraisal_eligible_claim_index"]]
    accepted = [str(item) for item in accepted_for_appraisal_entry_preparation]
    if action == "ACCEPT":
        expected_subsequence = [item for item in eligible if item in set(accepted)]
        if (
            not eligible
            or not accepted
            or len(accepted) != len(set(accepted))
            or accepted != expected_subsequence
            or not set(accepted).issubset(eligible)
        ):
            raise ManagedClaimDirectionResultError(
                "ACCEPT requires an ordered nonempty subset of eligible claims"
            )
    elif action == "ACCEPT_NO_ELIGIBLE_OUTPUT":
        if eligible or accepted:
            raise ManagedClaimDirectionResultError(
                "ACCEPT_NO_ELIGIBLE_OUTPUT requires an empty eligible index"
            )
    elif accepted:
        raise ManagedClaimDirectionResultError(
            "REJECT cannot retain claims for Appraisal preparation"
        )
    identity = {
        "task_id": result["task_id"],
        "control_session_id": result["control_session_id"],
        "claim_direction_entry_id": result["claim_direction_entry_id"],
        "claim_direction_access_decision_id": result["claim_direction_access_decision_id"],
        "claim_direction_attempt_id": result["claim_direction_attempt_id"],
        "claim_direction_execution_release_sha256": result[
            "claim_direction_execution_release_sha256"
        ],
        "claim_direction_proposal_bundle_id": result["claim_direction_proposal_bundle_id"],
        "claim_direction_result_bundle_id": result["claim_direction_result_bundle_id"],
        "claim_direction_result_bundle_artifact": result_bundle.artifact_index_artifact,
        "batch_digest": result["batch_digest"],
        "inner_direction_workflow_ids": list(result["inner_direction_workflow_ids"]),
        "eligible_claim_ids": eligible,
        "accepted_for_appraisal_entry_preparation": accepted,
        "action": action,
        "researcher_id": researcher,
        "researcher_assurance": "SELF_ASSERTED_LOCAL_RESEARCHER",
        "decision_reason": reason,
        "confirmations": {key: True for key in CLAIM_DIRECTION_RESULT_CONFIRMATIONS},
        "batch_conditioning_not_equivalent_to_per_claim": True,
        "claim_direction_executed": True,
        "can_prepare_evidence_appraisal_entry": action == "ACCEPT",
        "can_execute_evidence_appraisal": False,
        "can_enter_claim_ledger": False,
        "truth_assessed": False,
        "causal_conclusion_authorized": False,
        "clinical_recommendation_authorized": False,
    }
    decision_id = f"claim_direction_result_decision_{_sha(identity)[:16]}"
    body = {
        "schema_version": "0.1.0",
        "claim_direction_result_decision_id": decision_id,
        **identity,
        "decided_at_utc": decided_at_utc,
    }
    decision = {**body, "decision_sha256": _sha(body)}
    if not _skip_validation:
        validate_claim_direction_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
    return decision


def validate_claim_direction_result_researcher_decision(
    payload: Mapping[str, Any],
    *,
    result_bundle: ManagedClaimDirectionResultBundleStored,
) -> None:
    value = dict(payload)
    _validate_schema(value, "claim_direction_result_researcher_decision.schema.json")
    rebuilt = build_claim_direction_result_researcher_decision(
        result_bundle=result_bundle,
        action=str(value.get("action", "")),
        accepted_for_appraisal_entry_preparation=list(
            value.get("accepted_for_appraisal_entry_preparation", [])
        ),
        researcher_id=str(value.get("researcher_id", "")),
        decision_reason=str(value.get("decision_reason", "")),
        confirmations=dict(value.get("confirmations", {})),
        decided_at_utc=str(value.get("decided_at_utc", "")),
        _skip_validation=True,
    )
    if value != rebuilt:
        raise ManagedClaimDirectionResultError("Claim Direction result researcher decision drifted")


def _direction_distribution(
    rows: Sequence[Mapping[str, Any]],
    *,
    grouping_key: str,
    groups: int,
    directions: Sequence[str],
) -> list[dict[str, Any]]:
    result = []
    for group in range(1, groups + 1):
        selected = [item for item in rows if item[grouping_key] == group]
        result.append(
            {
                grouping_key: group,
                "pair_count": len(selected),
                "direction_counts": {
                    direction: sum(item["final_direction"] == direction for item in selected)
                    for direction in directions
                },
                "blocked_count": sum(item["final_direction"] is None for item in selected),
            }
        )
    return result


def _ordinal_quartile(pair_ordinal: int, pair_count: int) -> int:
    """Map every 1-based pair ordinal into the available quartile groups."""

    if pair_count < 1 or pair_ordinal < 1 or pair_ordinal > pair_count:
        raise ManagedClaimDirectionResultError(
            "Claim Direction pair ordinal cannot be assigned to a quartile"
        )
    groups = min(4, pair_count)
    return min(groups, ((pair_ordinal - 1) * groups) // pair_count + 1)


class ManagedClaimDirectionProposalBundleStore:
    """Persist the accepted outer Proposal and its managed bundle atomically."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_outer_proposal(
        self,
        *,
        task_id: str,
        attempt_id: str,
        authorization_id: str,
        proposal: Mapping[str, Any],
    ) -> dict[str, Any]:
        path = self._outer_path(task_id, attempt_id, authorization_id)
        return self._persist_file(
            path=path,
            payload=proposal,
            artifact_type="claim_direction_batch_proposal",
        )

    def persist_bundle(
        self,
        bundle: Mapping[str, Any],
    ) -> ManagedClaimDirectionProposalBundleStored:
        value = dict(bundle)
        validate_managed_claim_direction_proposal_bundle(value)
        task_id = str(value["task_id"])
        bundle_id = str(value["claim_direction_proposal_bundle_id"])
        directory = self._bundle_directory(task_id, bundle_id)
        bundle_content = _canonical(value)
        _reject_sensitive(bundle_content)
        bundle_artifact = artifact_reference(
            artifact_type="managed_claim_direction_proposal_bundle",
            relative_path=(directory / "managed_claim_direction_proposal_bundle.json")
            .relative_to(self._root)
            .as_posix(),
            content=bundle_content,
        )
        files = [
            value["outer_proposal_artifact"],
            *(
                artifact
                for item in value["inner_stage_index"]
                for artifact in (
                    item["proposal_artifact"],
                    item["deterministic_check_artifact"],
                )
            ),
            bundle_artifact,
        ]
        index = {
            "schema_version": "0.1.0",
            "artifact_index_id": f"index_{bundle_id}",
            "task_id": task_id,
            "claim_direction_proposal_bundle_id": bundle_id,
            "claim_direction_entry_id": value["claim_direction_entry_id"],
            "claim_direction_access_decision_id": value["claim_direction_access_decision_id"],
            "claim_direction_attempt_id": value["claim_direction_attempt_id"],
            "claim_direction_execution_release_sha256": value[
                "claim_direction_execution_release_sha256"
            ],
            "batch_digest": value["batch_digest"],
            "inner_direction_workflow_ids": value["inner_direction_workflow_ids"],
            "bundle_sha256": value["bundle_sha256"],
            "credential_scan": {"status": "PASS"},
            "files": files,
        }
        index_content = _canonical(index)
        _reject_sensitive(index_content)
        ensure_private_directory_chain(
            self._root,
            directory.parent,
            error_type=ManagedClaimDirectionResultError,
            invalid_directory_message="Claim Direction Proposal bundle Store is unsafe",
            create=True,
        )
        with FileLock(
            directory.parent / ".proposal-bundles.lock",
            error_type=ManagedClaimDirectionResultError,
            invalid_lock_message="Claim Direction Proposal bundle lock is unsafe",
        ):
            if directory.exists():
                return self.load(task_id=task_id, bundle_id=bundle_id)
            staging = Path(tempfile.mkdtemp(prefix=f".{bundle_id}.", dir=directory.parent))
            os.chmod(staging, 0o700)
            try:
                write_private(
                    staging / "managed_claim_direction_proposal_bundle.json",
                    bundle_content,
                )
                write_private(staging / "artifact_index.json", index_content)
                os.replace(staging, directory)
                fsync_directory(directory.parent)
            except Exception:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
        return self.load(task_id=task_id, bundle_id=bundle_id)

    def load(
        self,
        *,
        task_id: str,
        bundle_id: str,
    ) -> ManagedClaimDirectionProposalBundleStored:
        directory = self._bundle_directory(task_id, bundle_id)
        bundle, bundle_content = _read(directory / "managed_claim_direction_proposal_bundle.json")
        index, index_content = _read(directory / "artifact_index.json")
        validate_managed_claim_direction_proposal_bundle(bundle)
        bundle_artifact = artifact_reference(
            artifact_type="managed_claim_direction_proposal_bundle",
            relative_path=(directory / "managed_claim_direction_proposal_bundle.json")
            .relative_to(self._root)
            .as_posix(),
            content=bundle_content,
        )
        index_artifact = artifact_reference(
            artifact_type="managed_claim_direction_proposal_bundle_artifact_index",
            relative_path=(directory / "artifact_index.json").relative_to(self._root).as_posix(),
            content=index_content,
        )
        expected_files = [
            bundle["outer_proposal_artifact"],
            *(
                artifact
                for item in bundle["inner_stage_index"]
                for artifact in (
                    item["proposal_artifact"],
                    item["deterministic_check_artifact"],
                )
            ),
            bundle_artifact,
        ]
        if (
            index.get("task_id") != task_id
            or index.get("claim_direction_proposal_bundle_id") != bundle_id
            or index.get("claim_direction_entry_id") != bundle["claim_direction_entry_id"]
            or index.get("claim_direction_access_decision_id")
            != bundle["claim_direction_access_decision_id"]
            or index.get("claim_direction_attempt_id") != bundle["claim_direction_attempt_id"]
            or index.get("claim_direction_execution_release_sha256")
            != bundle["claim_direction_execution_release_sha256"]
            or index.get("batch_digest") != bundle["batch_digest"]
            or index.get("inner_direction_workflow_ids") != bundle["inner_direction_workflow_ids"]
            or index.get("bundle_sha256") != bundle["bundle_sha256"]
            or index.get("credential_scan") != {"status": "PASS"}
            or index.get("files") != expected_files
            or bundle.get("artifact_index_relative_path") != index_artifact["relative_path"]
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction Proposal Artifact index drifted"
            )
        return ManagedClaimDirectionProposalBundleStored(
            bundle,
            bundle_artifact,
            index,
            index_artifact,
        )

    def _outer_path(self, task_id: str, attempt_id: str, authorization_id: str) -> Path:
        if (
            not _TASK_ID.fullmatch(task_id)
            or not _ATTEMPT_ID.fullmatch(attempt_id)
            or not _AUTH_ID.fullmatch(authorization_id)
        ):
            raise ManagedClaimDirectionResultError("Claim Direction outer Proposal path is invalid")
        return (
            self._root
            / task_id
            / "claim_direction"
            / "batch_outputs"
            / attempt_id
            / "proposal"
            / authorization_id
            / "managed_claim_direction_batch_proposal.json"
        )

    def _bundle_directory(self, task_id: str, bundle_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _BUNDLE_ID.fullmatch(bundle_id):
            raise ManagedClaimDirectionResultError(
                "Claim Direction Proposal bundle path is invalid"
            )
        return self._root / task_id / "claim_direction" / "proposal_bundles" / bundle_id

    def _persist_file(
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
            error_type=ManagedClaimDirectionResultError,
            invalid_directory_message="Claim Direction Proposal output Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".outer-output.lock",
            error_type=ManagedClaimDirectionResultError,
            invalid_lock_message="Claim Direction Proposal output lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(payload) or stored_content != content:
                    raise ManagedClaimDirectionResultError(
                        "Claim Direction outer Proposal bytes collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )


class ManagedClaimDirectionResultBundleStore:
    """Persist an accepted outer Review and its fully indexed inner terminals."""

    def __init__(self, runs_root: Path) -> None:
        self._root = runs_root.expanduser().resolve()

    def persist_outer_review(
        self,
        *,
        task_id: str,
        attempt_id: str,
        authorization_id: str,
        review: Mapping[str, Any],
    ) -> dict[str, Any]:
        if (
            not _TASK_ID.fullmatch(task_id)
            or not _ATTEMPT_ID.fullmatch(attempt_id)
            or not _AUTH_ID.fullmatch(authorization_id)
        ):
            raise ManagedClaimDirectionResultError("Claim Direction outer Review path is invalid")
        path = (
            self._root
            / task_id
            / "claim_direction"
            / "batch_outputs"
            / attempt_id
            / "review"
            / authorization_id
            / "managed_claim_direction_batch_review.json"
        )
        return self._persist_file(
            path=path,
            payload=review,
            artifact_type="claim_direction_batch_review",
        )

    def persist_bundle(
        self,
        bundle: Mapping[str, Any],
    ) -> ManagedClaimDirectionResultBundleStored:
        value = dict(bundle)
        validate_managed_claim_direction_result_bundle(value)
        task_id = str(value["task_id"])
        bundle_id = str(value["claim_direction_result_bundle_id"])
        directory = self._bundle_directory(task_id, bundle_id)
        bundle_content = _canonical(value)
        _reject_sensitive(bundle_content)
        bundle_artifact = artifact_reference(
            artifact_type="managed_claim_direction_result_bundle",
            relative_path=(directory / "managed_claim_direction_result_bundle.json")
            .relative_to(self._root)
            .as_posix(),
            content=bundle_content,
        )
        files = [
            value["outer_review_artifact"],
            *(
                [value["host_usage_report_artifact"]]
                if "host_usage_report_artifact" in value
                else []
            ),
            *(
                artifact
                for item in value["inner_terminal_index"]
                for artifact in (
                    item["review_artifact"],
                    item["manifest_artifact"],
                    item["manifest_index_artifact"],
                )
            ),
            bundle_artifact,
        ]
        index = {
            "schema_version": "0.1.0",
            "artifact_index_id": f"index_{bundle_id}",
            "task_id": task_id,
            "claim_direction_result_bundle_id": bundle_id,
            "claim_direction_entry_id": value["claim_direction_entry_id"],
            "claim_direction_access_decision_id": value["claim_direction_access_decision_id"],
            "claim_direction_attempt_id": value["claim_direction_attempt_id"],
            "claim_direction_execution_release_sha256": value[
                "claim_direction_execution_release_sha256"
            ],
            "claim_direction_proposal_bundle_id": value["claim_direction_proposal_bundle_id"],
            "batch_digest": value["batch_digest"],
            "inner_direction_workflow_ids": value["inner_direction_workflow_ids"],
            "bundle_sha256": value["bundle_sha256"],
            "credential_scan": {"status": "PASS"},
            "files": files,
        }
        index_content = _canonical(index)
        _reject_sensitive(index_content)
        ensure_private_directory_chain(
            self._root,
            directory.parent,
            error_type=ManagedClaimDirectionResultError,
            invalid_directory_message="Claim Direction result bundle Store is unsafe",
            create=True,
        )
        with FileLock(
            directory.parent / ".result-bundles.lock",
            error_type=ManagedClaimDirectionResultError,
            invalid_lock_message="Claim Direction result bundle lock is unsafe",
        ):
            if directory.exists():
                stored = self.load(task_id=task_id, bundle_id=bundle_id)
                if stored.bundle != value:
                    raise ManagedClaimDirectionResultError(
                        "Claim Direction result bundle identity collided"
                    )
                return stored
            staging = Path(tempfile.mkdtemp(prefix=f".{bundle_id}.", dir=directory.parent))
            os.chmod(staging, 0o700)
            try:
                write_private(
                    staging / "managed_claim_direction_result_bundle.json",
                    bundle_content,
                )
                write_private(staging / "artifact_index.json", index_content)
                os.replace(staging, directory)
                fsync_directory(directory.parent)
            except Exception:
                if staging.exists():
                    shutil.rmtree(staging)
                raise
        return self.load(task_id=task_id, bundle_id=bundle_id)

    def load(
        self,
        *,
        task_id: str,
        bundle_id: str,
    ) -> ManagedClaimDirectionResultBundleStored:
        directory = self._bundle_directory(task_id, bundle_id)
        bundle, bundle_content = _read(directory / "managed_claim_direction_result_bundle.json")
        index, index_content = _read(directory / "artifact_index.json")
        validate_managed_claim_direction_result_bundle(bundle)
        bundle_artifact = artifact_reference(
            artifact_type="managed_claim_direction_result_bundle",
            relative_path=(directory / "managed_claim_direction_result_bundle.json")
            .relative_to(self._root)
            .as_posix(),
            content=bundle_content,
        )
        index_artifact = artifact_reference(
            artifact_type="managed_claim_direction_result_bundle_artifact_index",
            relative_path=(directory / "artifact_index.json").relative_to(self._root).as_posix(),
            content=index_content,
        )
        expected_files = [
            bundle["outer_review_artifact"],
            *(
                [bundle["host_usage_report_artifact"]]
                if "host_usage_report_artifact" in bundle
                else []
            ),
            *(
                artifact
                for item in bundle["inner_terminal_index"]
                for artifact in (
                    item["review_artifact"],
                    item["manifest_artifact"],
                    item["manifest_index_artifact"],
                )
            ),
            bundle_artifact,
        ]
        expected_index = {
            "schema_version": "0.1.0",
            "artifact_index_id": f"index_{bundle_id}",
            "task_id": task_id,
            "claim_direction_result_bundle_id": bundle_id,
            "claim_direction_entry_id": bundle["claim_direction_entry_id"],
            "claim_direction_access_decision_id": bundle["claim_direction_access_decision_id"],
            "claim_direction_attempt_id": bundle["claim_direction_attempt_id"],
            "claim_direction_execution_release_sha256": bundle[
                "claim_direction_execution_release_sha256"
            ],
            "claim_direction_proposal_bundle_id": bundle["claim_direction_proposal_bundle_id"],
            "batch_digest": bundle["batch_digest"],
            "inner_direction_workflow_ids": bundle["inner_direction_workflow_ids"],
            "bundle_sha256": bundle["bundle_sha256"],
            "credential_scan": {"status": "PASS"},
            "files": expected_files,
        }
        if (
            index != expected_index
            or bundle["artifact_index_relative_path"] != index_artifact["relative_path"]
        ):
            raise ManagedClaimDirectionResultError("Claim Direction result Artifact index drifted")
        for reference in expected_files:
            _verify_artifact_reference(self._root, reference)
        return ManagedClaimDirectionResultBundleStored(
            bundle,
            bundle_artifact,
            index,
            index_artifact,
        )

    def persist_decision(
        self,
        *,
        result_bundle: ManagedClaimDirectionResultBundleStored,
        decision: Mapping[str, Any],
    ) -> ClaimDirectionResultDecisionBundle:
        validate_claim_direction_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
        result = result_bundle.bundle
        decision_id = str(decision["claim_direction_result_decision_id"])
        path = self._decision_path(
            task_id=str(result["task_id"]),
            result_id=str(result["claim_direction_result_bundle_id"]),
            decision_id=decision_id,
        )
        content = _canonical(decision)
        _reject_sensitive(content)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ManagedClaimDirectionResultError,
            invalid_directory_message="Claim Direction result decision Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".decision.lock",
            error_type=ManagedClaimDirectionResultError,
            invalid_lock_message="Claim Direction result decision lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(decision) or stored_content != content:
                    raise ManagedClaimDirectionResultError(
                        "Claim Direction result decision identity collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        artifact = artifact_reference(
            artifact_type="claim_direction_result_researcher_decision",
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )
        return ClaimDirectionResultDecisionBundle(dict(decision), artifact)

    def load_decision(
        self,
        *,
        result_bundle: ManagedClaimDirectionResultBundleStored,
        decision_id: str,
    ) -> ClaimDirectionResultDecisionBundle:
        result = result_bundle.bundle
        path = self._decision_path(
            task_id=str(result["task_id"]),
            result_id=str(result["claim_direction_result_bundle_id"]),
            decision_id=decision_id,
        )
        decision, content = _read(path)
        validate_claim_direction_result_researcher_decision(
            decision,
            result_bundle=result_bundle,
        )
        return ClaimDirectionResultDecisionBundle(
            decision,
            artifact_reference(
                artifact_type="claim_direction_result_researcher_decision",
                relative_path=path.relative_to(self._root).as_posix(),
                content=content,
            ),
        )

    def _bundle_directory(self, task_id: str, bundle_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _RESULT_ID.fullmatch(bundle_id):
            raise ManagedClaimDirectionResultError("Claim Direction result bundle path is invalid")
        return self._root / task_id / "claim_direction" / "result_bundles" / bundle_id

    def _decision_path(self, *, task_id: str, result_id: str, decision_id: str) -> Path:
        if (
            not _TASK_ID.fullmatch(task_id)
            or not _RESULT_ID.fullmatch(result_id)
            or not _DECISION_ID.fullmatch(decision_id)
        ):
            raise ManagedClaimDirectionResultError(
                "Claim Direction result decision path is invalid"
            )
        return (
            self._root
            / task_id
            / "claim_direction"
            / "result_decisions"
            / result_id
            / f"{decision_id}.json"
        )

    def _persist_file(
        self,
        *,
        path: Path,
        payload: Mapping[str, Any],
        artifact_type: str,
    ) -> dict[str, Any]:
        content = _canonical(payload)
        _reject_sensitive(content)
        ensure_private_directory_chain(
            self._root,
            path.parent,
            error_type=ManagedClaimDirectionResultError,
            invalid_directory_message="Claim Direction Review output Store is unsafe",
            create=True,
        )
        with FileLock(
            path.parent / ".outer-output.lock",
            error_type=ManagedClaimDirectionResultError,
            invalid_lock_message="Claim Direction Review output lock is unsafe",
        ):
            if path.exists():
                stored, stored_content = _read(path)
                if stored != dict(payload) or stored_content != content:
                    raise ManagedClaimDirectionResultError(
                        "Claim Direction outer Review bytes collided"
                    )
            else:
                write_private(path, content)
                fsync_directory(path.parent)
        return artifact_reference(
            artifact_type=artifact_type,
            relative_path=path.relative_to(self._root).as_posix(),
            content=content,
        )


def _verify_artifact_reference(root: Path, reference: Mapping[str, Any]) -> None:
    relative = Path(str(reference.get("relative_path", "")))
    target = (root / relative).resolve()
    if (
        relative.is_absolute()
        or not target.is_relative_to(root)
        or not target.is_file()
        or target.is_symlink()
    ):
        raise ManagedClaimDirectionResultError("Claim Direction result Artifact is unsafe")
    content = target.read_bytes()
    if (
        len(content) != reference.get("byte_size")
        or hashlib.sha256(content).hexdigest() != reference.get("sha256")
        or reference.get("media_type") != "application/json"
    ):
        raise ManagedClaimDirectionResultError("Claim Direction result Artifact drifted")


def _validate_schema(payload: Mapping[str, Any], filename: str) -> None:
    path = resource_root() / "schemas" / filename
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        Draft202012Validator(schema, format_checker=FormatChecker()).validate(dict(payload))
    except (OSError, json.JSONDecodeError, SchemaError, ValidationError) as error:
        raise ManagedClaimDirectionResultError(
            "Claim Direction managed result failed schema validation"
        ) from error


def _read(path: Path) -> tuple[dict[str, Any], bytes]:
    try:
        content = path.read_bytes()
        payload = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ManagedClaimDirectionResultError(
            "Claim Direction managed result JSON is invalid"
        ) from error
    if not isinstance(payload, dict) or content != _canonical(payload):
        raise ManagedClaimDirectionResultError(
            "Claim Direction managed result JSON is not canonical"
        )
    return payload, content


def _canonical(payload: Mapping[str, Any]) -> bytes:
    return canonical_json_bytes(
        payload,
        error_type=ManagedClaimDirectionResultError,
        error_message="Claim Direction managed result cannot be canonicalized",
    )


def _sha(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _utc(value: str) -> None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ManagedClaimDirectionResultError(
            "Claim Direction timestamp must be ISO-8601"
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ManagedClaimDirectionResultError("Claim Direction timestamp must include an offset")


def _text(value: str, field: str, limit: int) -> str:
    normalized = " ".join(value.split())
    if not normalized or len(normalized) > limit:
        raise ManagedClaimDirectionResultError(f"{field} is invalid")
    return normalized


def _reject_sensitive(content: bytes) -> None:
    reject_sensitive_json_fields(
        content,
        error_type=ManagedClaimDirectionResultError,
        invalid_json_message="Claim Direction managed result is invalid JSON",
        sensitive_field_message="Claim Direction managed result contains a credential field",
        nesting_message="Claim Direction managed result nesting is too deep",
    )
