"""Explicit researcher approval gate for one exact Evidence-aware Plan candidate.

The gate admits only an exact, current, APPROVE scientific-review bundle.  The
persisted v0.1 review correctly recorded that this gate did not yet exist.  This
module therefore records that historical transition explicitly, replays the
review and candidate, and creates a new deterministic approval check.  It never
rewrites the source review and never persists or executes a ResearchPlanGraph.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import SENSITIVE_FIELD_NAMES
from pca_research_agent.planning.evidence_completion_import import (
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
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateRequest,
)
from pca_research_agent.planning.evidence_plan_review import (
    REVIEW_DIMENSIONS,
    EvidencePlanScientificReviewError,
    EvidencePlanScientificReviewWorkflow,
    evidence_plan_review_final_authority,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.schema_validation import check_schema

APPROVAL_CHECKS = (
    "CURRENT_SCIENTIFIC_REVIEW_REPLAYED",
    "REVIEW_IDENTITY_AND_ARTIFACT_MATCH",
    "REVIEW_APPROVED_ALL_DIMENSIONS_PASS",
    "CANDIDATE_IDENTITY_CURRENT",
    "ALL_FIVE_WORK_NODES_BOUND",
    "EXACT_COMPLETION_DECISIONS_CURRENT",
    "EXPERIMENTAL_CAPABILITIES_EXPOSED",
    "CLAIM_TRUTH_AND_RISK_OF_BIAS_LIMITS_VISIBLE",
    "LEGACY_GATE_TRANSITION_EXPLICIT",
    "DOWNSTREAM_AUTHORITY_REMAINS_CLOSED",
)

_ACTIONS = {
    "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION": (
        "APPROVED",
        "RESEARCHER_APPROVED_FOR_PLAN_PERSISTENCE_VALIDATION",
        "IMPLEMENT_RESEARCH_PLAN_GRAPH_V5_PERSISTENCE",
    ),
    "REQUEST_PLAN_CANDIDATE_REVISION": (
        "REVISION_REQUESTED",
        "RESEARCHER_REQUESTED_PLAN_CANDIDATE_REVISION",
        "REBUILD_EVIDENCE_PLAN_CANDIDATE",
    ),
    "REJECT_PLAN_CANDIDATE": (
        "REJECTED",
        "RESEARCHER_REJECTED_PLAN_CANDIDATE",
        "STOP_EXACT_PLAN_CANDIDATE",
    ),
}
_RESERVED_AUTOMATION_IDENTITIES = frozenset(
    {"agent", "ai", "automation", "chatgpt", "claude", "codex", "gpt", "llm", "system"}
)
_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_CANDIDATE_ID = re.compile(r"^evidence_plan_candidate_[0-9a-f]{16}$")
_REVIEW_ID = re.compile(r"^evidence_plan_scientific_review_[0-9a-f]{20}$")
_CHECK_ID = re.compile(r"^evidence_plan_researcher_approval_check_[0-9a-f]{20}$")
_DECISION_ID = re.compile(r"^evidence_plan_researcher_decision_[0-9a-f]{20}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CHECK_FILES = {
    "packet": "evidence_plan_researcher_approval_packet.json",
    "check": "evidence_plan_researcher_approval_check.json",
    "index": "artifact_index.json",
}
_DECISION_FILES = {
    "decision": "evidence_plan_researcher_decision.json",
    "index": "artifact_index.json",
}
_CHECK_ARTIFACT_TYPES = {
    "packet": "evidence_plan_researcher_approval_packet",
    "check": "evidence_plan_researcher_approval_check",
}
_CREDENTIAL_VALUE_VARIABLES = {
    "NCBI_EMAIL",
    "NCBI_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
}


class EvidencePlanResearcherApprovalError(RuntimeError):
    """Raised when an approval check or researcher decision cannot be trusted."""


def evidence_plan_researcher_closed_authority() -> dict[str, bool]:
    """Return the downstream authority that stays closed throughout this gate."""

    return {
        "can_persist_plan": False,
        "can_execute": False,
        "can_create_analysis_attempt": False,
        "can_materialize_work_node_completion": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "can_write_research_task_completion": False,
        "can_start_coordinator": False,
        "scientific_claim_truth_assessed": False,
    }


def evidence_plan_researcher_check_authority() -> dict[str, bool]:
    """Allow only an explicit researcher decision, not any Plan operation."""

    return {
        "can_request_explicit_researcher_decision": True,
        **evidence_plan_researcher_closed_authority(),
    }


def evidence_plan_researcher_decision_authority(*, action: str) -> dict[str, bool]:
    """Approval may request future validation; it cannot persist a Plan."""

    return {
        "can_request_plan_persistence_validation": (
            action == "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION"
        ),
        **evidence_plan_researcher_closed_authority(),
    }


class EvidencePlanResearcherApprovalGate:
    """Persist one exact approval check and at most one explicit final decision."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
        now: Any | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._review_workflow = EvidencePlanScientificReviewWorkflow(
            self._root,
            capability_registry=capability_registry,
        )
        self._schema_root = resource_root() / "schemas"
        self._validators = {
            name: _load_validator(self._schema_root / filename)
            for name, filename in {
                "packet": "evidence_plan_researcher_approval_packet.schema.json",
                "check": "evidence_plan_researcher_approval_check.schema.json",
                "check_index": (
                    "evidence_plan_researcher_approval_check_artifact_index.schema.json"
                ),
                "decision": "evidence_plan_researcher_decision.schema.json",
                "decision_index": ("evidence_plan_researcher_decision_artifact_index.schema.json"),
            }.items()
        }
        self._now = now or (lambda: datetime.now(UTC))

    def prepare(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
    ) -> dict[str, Any]:
        """Persist and return a deterministic check for an explicit human decision."""

        packet, check = self._build_current_check(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
        )
        task_id = request.evidence_lane.task_id
        with _CheckFileLock(self._check_lock_path(task_id)):
            packet, check = self._build_current_check(
                request=request,
                evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
                candidate_sha256=candidate_sha256,
                evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
            )
            target = self._check_bundle(task_id, evidence_aware_plan_candidate_id)
            if target.exists():
                existing = self.load_current_check(
                    request=request,
                    evidence_aware_plan_candidate_id=(evidence_aware_plan_candidate_id),
                    candidate_sha256=candidate_sha256,
                    evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
                    evidence_plan_researcher_approval_check_id=str(
                        check["evidence_plan_researcher_approval_check_id"]
                    ),
                )
                if existing["approval_packet"] != packet or existing["check"] != check:
                    raise EvidencePlanResearcherApprovalError(
                        "Exact Plan candidate already has a different approval check"
                    )
                return existing
            self._persist_check_bundle(target, packet, check)
        return self.load_current_check(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=str(
                check["evidence_plan_researcher_approval_check_id"]
            ),
        )

    def decide(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        approved_experimental_capabilities: Sequence[str],
        reviewed_exact_candidate_and_scientific_review: bool,
        reviewed_all_five_work_nodes: bool,
        reviewed_all_experimental_capabilities: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_claim_truth_and_full_text_risk_of_bias_not_assessed: bool,
        confirms_no_plan_persistence_or_execution_authority: bool,
        decision_source: str = "EXPLICIT_RESEARCHER_INPUT",
    ) -> dict[str, Any]:
        """Persist one immutable, exact-source researcher decision."""

        inputs = {
            "action": action,
            "researcher_id": researcher_id,
            "decision_reason": decision_reason,
            "approved_experimental_capabilities": (approved_experimental_capabilities),
            "reviewed_exact_candidate_and_scientific_review": (
                reviewed_exact_candidate_and_scientific_review
            ),
            "reviewed_all_five_work_nodes": reviewed_all_five_work_nodes,
            "reviewed_all_experimental_capabilities": (reviewed_all_experimental_capabilities),
            "confirms_current_state_revalidation_required": (
                confirms_current_state_revalidation_required
            ),
            "confirms_claim_truth_and_full_text_risk_of_bias_not_assessed": (
                confirms_claim_truth_and_full_text_risk_of_bias_not_assessed
            ),
            "confirms_no_plan_persistence_or_execution_authority": (
                confirms_no_plan_persistence_or_execution_authority
            ),
            "decision_source": decision_source,
        }
        decision = self._build_current_decision(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
            **inputs,
        )
        task_id = request.evidence_lane.task_id
        with _CheckFileLock(self._decision_lock_path(task_id)):
            decision = self._build_current_decision(
                request=request,
                evidence_aware_plan_candidate_id=(evidence_aware_plan_candidate_id),
                candidate_sha256=candidate_sha256,
                evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
                evidence_plan_researcher_approval_check_id=(
                    evidence_plan_researcher_approval_check_id
                ),
                **inputs,
            )
            target = self._decision_bundle(
                task_id,
                evidence_plan_researcher_approval_check_id,
            )
            if target.exists():
                existing_decision_id = self._existing_decision_id(target)
                existing = self.load_current_decision(
                    request=request,
                    evidence_aware_plan_candidate_id=(evidence_aware_plan_candidate_id),
                    candidate_sha256=candidate_sha256,
                    evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
                    evidence_plan_researcher_approval_check_id=(
                        evidence_plan_researcher_approval_check_id
                    ),
                    evidence_plan_researcher_decision_id=str(existing_decision_id),
                )
                if existing["researcher_decision"] != decision:
                    raise EvidencePlanResearcherApprovalError(
                        "Exact approval check already has a different final decision"
                    )
                return existing
            self._persist_decision_bundle(target, decision)
        return self.load_current_decision(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
            evidence_plan_researcher_decision_id=str(
                decision["evidence_plan_researcher_decision_id"]
            ),
        )

    def load_current_check(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
    ) -> dict[str, Any]:
        """Load and replay a persisted approval check against current sources."""

        if not _CHECK_ID.fullmatch(evidence_plan_researcher_approval_check_id):
            raise EvidencePlanResearcherApprovalError("Invalid approval check identity")
        task_id = request.evidence_lane.task_id
        target = self._check_bundle(task_id, evidence_aware_plan_candidate_id)
        payloads, contents = self._read_bundle(
            target,
            _CHECK_FILES,
            expected_names=frozenset(_CHECK_FILES.values()),
            validator_names={"packet": "packet", "check": "check", "index": "check_index"},
        )
        packet, check = self._build_current_check(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
        )
        if payloads["packet"] != packet or payloads["check"] != check:
            raise EvidencePlanResearcherApprovalError(
                "Persisted researcher approval check differs from current replay"
            )
        if check["evidence_plan_researcher_approval_check_id"] != (
            evidence_plan_researcher_approval_check_id
        ):
            raise EvidencePlanResearcherApprovalError(
                "Approval check identity differs from requested identity"
            )
        references = [
            _artifact_reference(
                root=self._root,
                path=target / _CHECK_FILES[name],
                artifact_type=_CHECK_ARTIFACT_TYPES[name],
                content=contents[name],
            )
            for name in ("packet", "check")
        ]
        index = payloads["index"]
        if (
            index["artifact_index_id"] != f"index_{evidence_plan_researcher_approval_check_id}"
            or index["task_id"] != task_id
            or index["evidence_aware_plan_candidate_id"] != evidence_aware_plan_candidate_id
            or index["evidence_plan_researcher_approval_packet_id"]
            != packet["evidence_plan_researcher_approval_packet_id"]
            or index["evidence_plan_researcher_approval_check_id"]
            != evidence_plan_researcher_approval_check_id
            or index["files"] != references
            or not _valid_credential_scan(index["credential_scan"])
        ):
            raise EvidencePlanResearcherApprovalError(
                "Researcher approval check Artifact index failed integrity replay"
            )
        return {
            "status": check["status"],
            "approval_packet": packet,
            "check": check,
            "artifact_index": index,
            "artifacts": {
                name: reference
                for name, reference in zip(("packet", "check"), references, strict=True)
            },
            "required_explicit_decision": {
                "allowed_actions": list(_ACTIONS),
                "experimental_capabilities": packet["experimental_capabilities"],
                "researcher_identity_assurance": "SELF_DECLARED_UNVERIFIED",
            },
        }

    def load_current_decision(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        evidence_plan_researcher_decision_id: str,
    ) -> dict[str, Any]:
        """Load one final decision and replay its exact current approval check."""

        if not _DECISION_ID.fullmatch(evidence_plan_researcher_decision_id):
            raise EvidencePlanResearcherApprovalError("Invalid decision identity")
        check_bundle = self.load_current_check(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
        )
        task_id = request.evidence_lane.task_id
        target = self._decision_bundle(
            task_id,
            evidence_plan_researcher_approval_check_id,
        )
        payloads, contents = self._read_bundle(
            target,
            _DECISION_FILES,
            expected_names=frozenset(_DECISION_FILES.values()),
            validator_names={"decision": "decision", "index": "decision_index"},
        )
        decision = payloads["decision"]
        self._validate_decision_semantics(decision)
        check = check_bundle["check"]
        check_artifact = check_bundle["artifacts"]["check"]
        if (
            decision["evidence_plan_researcher_decision_id"] != evidence_plan_researcher_decision_id
            or decision["task_id"] != task_id
            or decision["evidence_aware_plan_candidate_id"] != evidence_aware_plan_candidate_id
            or decision["candidate_sha256"] != candidate_sha256
            or decision["evidence_plan_scientific_review_id"] != evidence_plan_scientific_review_id
            or decision["scientific_review_artifact_sha256"]
            != check["scientific_review_artifact_sha256"]
            or decision["evidence_plan_researcher_approval_check_id"]
            != evidence_plan_researcher_approval_check_id
            or decision["approval_check_artifact_sha256"] != check_artifact["sha256"]
        ):
            raise EvidencePlanResearcherApprovalError(
                "Researcher decision differs from its exact current approval check"
            )
        if decision["action"] == "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION":
            if (
                decision["approved_experimental_capabilities"]
                != check_bundle["approval_packet"]["experimental_capabilities"]
            ):
                raise EvidencePlanResearcherApprovalError(
                    "Approved experimental capabilities differ from current packet"
                )
        elif decision["approved_experimental_capabilities"]:
            raise EvidencePlanResearcherApprovalError(
                "Non-approval decision cannot approve experimental capabilities"
            )
        decision_reference = _artifact_reference(
            root=self._root,
            path=target / _DECISION_FILES["decision"],
            artifact_type="evidence_plan_researcher_decision",
            content=contents["decision"],
        )
        index = payloads["index"]
        if (
            index["artifact_index_id"] != f"index_{evidence_plan_researcher_decision_id}"
            or index["task_id"] != task_id
            or index["evidence_aware_plan_candidate_id"] != evidence_aware_plan_candidate_id
            or index["evidence_plan_researcher_approval_check_id"]
            != evidence_plan_researcher_approval_check_id
            or index["evidence_plan_researcher_decision_id"] != evidence_plan_researcher_decision_id
            or index["files"] != [decision_reference]
            or not _valid_credential_scan(index["credential_scan"])
        ):
            raise EvidencePlanResearcherApprovalError(
                "Researcher decision Artifact index failed integrity replay"
            )
        return {
            "status": decision["status"],
            "researcher_decision": decision,
            "artifact": decision_reference,
            "artifact_index": index,
            "approval_check": check,
            "next_action": decision["next_stage"],
            "authority": decision["authority"],
        }

    def _build_current_check(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        _validate_source_identity(
            request.evidence_lane.task_id,
            evidence_aware_plan_candidate_id,
            candidate_sha256,
            evidence_plan_scientific_review_id,
        )
        try:
            review_bundle = self._review_workflow.load_current(
                request=request,
                evidence_aware_plan_candidate_id=(evidence_aware_plan_candidate_id),
                candidate_sha256=candidate_sha256,
                evidence_plan_scientific_review_id=(evidence_plan_scientific_review_id),
            )
        except EvidencePlanScientificReviewError as error:
            raise EvidencePlanResearcherApprovalError(
                "Cannot replay exact current scientific review"
            ) from error
        review = _object(review_bundle["scientific_review"], "scientific_review")
        review_artifact = _object(
            review_bundle["artifacts"]["review"], "scientific_review_artifact"
        )
        packet_source = _object(review_bundle["review_packet"], "review_packet")
        candidate = _object(packet_source["candidate_snapshot"], "candidate_snapshot")
        nodes_value = candidate.get("nodes")
        if not isinstance(nodes_value, list) or len(nodes_value) != 5:
            raise EvidencePlanResearcherApprovalError(
                "Researcher approval requires exactly five current candidate nodes"
            )
        dimensions = review.get("dimension_reviews")
        if (
            review.get("overall_verdict") != "APPROVE"
            or review.get("proposal_disposition") not in {"AGREE", "OVERRIDE"}
            or review.get("status") != "RESEARCHER_PLAN_APPROVAL_GATE_NOT_IMPLEMENTED"
            or review.get("next_stage") != "IMPLEMENT_RESEARCHER_PLAN_APPROVAL_GATE"
            or review.get("authority") != evidence_plan_review_final_authority()
            or not isinstance(dimensions, list)
            or len(dimensions) != len(REVIEW_DIMENSIONS)
            or {item.get("dimension") for item in dimensions} != set(REVIEW_DIMENSIONS)
            or any(item.get("verdict") != "PASS" for item in dimensions)
        ):
            raise EvidencePlanResearcherApprovalError(
                "Scientific review is not eligible for explicit researcher approval"
            )
        node_summaries: list[dict[str, Any]] = []
        work_node_ids: set[str] = set()
        experimental_capabilities: list[str] = []
        for wrapped in nodes_value:
            wrapped = _object(wrapped, "candidate_node")
            node = _object(wrapped.get("work_node_candidate"), "work_node_candidate")
            decision = _object(wrapped.get("decision_binding"), "decision_binding")
            if (
                wrapped.get("candidate_status") != "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
                or wrapped.get("completion_source_chain_ready") is not True
                or decision.get("action") != "APPROVE"
                or decision.get("current_state_revalidated") is not True
                or decision.get("researcher_decision_status") != "APPROVED"
                or decision.get("scientific_claim_truth_assessed") is not False
                or node.get("maturity") != "EXPERIMENTAL"
                or node.get("requires_experimental_approval") is not True
            ):
                raise EvidencePlanResearcherApprovalError(
                    "Candidate node is not eligible for researcher Plan approval"
                )
            work_node_id = str(node.get("work_node_id", ""))
            capability_id = str(node.get("capability_id", ""))
            capability_version = str(node.get("capability_version", ""))
            if not re.fullmatch(r"work_[0-9a-f]{16}", work_node_id):
                raise EvidencePlanResearcherApprovalError("Invalid candidate WorkNode")
            work_node_ids.add(work_node_id)
            experimental_capabilities.append(f"{capability_id}@{capability_version}")
            node_summaries.append(
                {
                    "work_node_id": work_node_id,
                    "stage": wrapped["stage"],
                    "capability_id": capability_id,
                    "capability_version": capability_version,
                    "maturity": "EXPERIMENTAL",
                    "requires_experimental_approval": True,
                    "completion_import_researcher_decision_id": decision[
                        "completion_import_researcher_decision_id"
                    ],
                }
            )
        affected = {
            work_node_id
            for dimension in dimensions
            for work_node_id in dimension.get("affected_work_node_ids", [])
        }
        if (
            len(work_node_ids) != 5
            or affected != work_node_ids
            or len(set(experimental_capabilities)) != 5
        ):
            raise EvidencePlanResearcherApprovalError(
                "Review or capability coverage does not match all five WorkNodes"
            )
        experimental_capabilities.sort()
        base_packet = {
            "schema_version": "0.1.0",
            "task_id": request.evidence_lane.task_id,
            "evidence_aware_plan_candidate_id": evidence_aware_plan_candidate_id,
            "candidate_sha256": candidate_sha256,
            "evidence_plan_scientific_review_id": (evidence_plan_scientific_review_id),
            "scientific_review_artifact": review_artifact,
            "source_review_admission": {
                "source_schema_version": "0.1.0",
                "recorded_status": ("RESEARCHER_PLAN_APPROVAL_GATE_NOT_IMPLEMENTED"),
                "recorded_next_stage": "IMPLEMENT_RESEARCHER_PLAN_APPROVAL_GATE",
                "recorded_can_request_researcher_plan_approval": False,
                "admission_rule": "EXACT_V0_1_APPROVED_REVIEW_TRANSITION_REPLAY",
            },
            "work_nodes": node_summaries,
            "experimental_capabilities": experimental_capabilities,
            "review_limitations": {
                "scientific_claim_truth_assessed": False,
                "full_text_risk_of_bias_assessed": False,
                "researcher_identity_assurance": "SELF_DECLARED_UNVERIFIED",
                "approval_scope": "EXACT_READ_ONLY_PLAN_CANDIDATE_ONLY",
            },
            "authority_constraints": evidence_plan_researcher_closed_authority(),
            "status": "RESEARCHER_PLAN_APPROVAL_CHECK_REQUIRED",
            "next_stage": ("EVIDENCE_PLAN_RESEARCHER_APPROVAL_DETERMINISTIC_CHECK"),
        }
        packet_id = (
            "evidence_plan_researcher_approval_packet_"
            + _sha256(_canonical_json_bytes(base_packet))[:20]
        )
        packet = {
            "evidence_plan_researcher_approval_packet_id": packet_id,
            **base_packet,
        }
        self._validate("packet", packet)
        base_check = {
            "schema_version": "0.1.0",
            "evidence_plan_researcher_approval_packet_id": packet_id,
            "approval_packet_sha256": _sha256(_canonical_json_bytes(packet)),
            "task_id": request.evidence_lane.task_id,
            "evidence_aware_plan_candidate_id": evidence_aware_plan_candidate_id,
            "candidate_sha256": candidate_sha256,
            "evidence_plan_scientific_review_id": (evidence_plan_scientific_review_id),
            "scientific_review_artifact_sha256": review_artifact["sha256"],
            "checks": [{"check": check_name, "status": "PASS"} for check_name in APPROVAL_CHECKS],
            "eligible_for_explicit_researcher_decision": True,
            "authority": evidence_plan_researcher_check_authority(),
            "status": "RESEARCHER_PLAN_DECISION_REQUIRED",
            "next_stage": "EXPLICIT_RESEARCHER_PLAN_DECISION",
        }
        check_id = (
            "evidence_plan_researcher_approval_check_"
            + _sha256(_canonical_json_bytes(base_check))[:20]
        )
        check = {
            "evidence_plan_researcher_approval_check_id": check_id,
            **base_check,
        }
        self._validate("check", check)
        return packet, check

    def _build_current_decision(
        self,
        *,
        request: EvidenceAwarePlanCandidateRequest,
        evidence_aware_plan_candidate_id: str,
        candidate_sha256: str,
        evidence_plan_scientific_review_id: str,
        evidence_plan_researcher_approval_check_id: str,
        action: str,
        researcher_id: str,
        decision_reason: str,
        approved_experimental_capabilities: Sequence[str],
        reviewed_exact_candidate_and_scientific_review: bool,
        reviewed_all_five_work_nodes: bool,
        reviewed_all_experimental_capabilities: bool,
        confirms_current_state_revalidation_required: bool,
        confirms_claim_truth_and_full_text_risk_of_bias_not_assessed: bool,
        confirms_no_plan_persistence_or_execution_authority: bool,
        decision_source: str,
    ) -> dict[str, Any]:
        normalized_action, normalized_capabilities = _normalize_human_inputs(
            action=action,
            researcher_id=researcher_id,
            decision_reason=decision_reason,
            approved_experimental_capabilities=approved_experimental_capabilities,
            reviewed_exact_candidate_and_scientific_review=(
                reviewed_exact_candidate_and_scientific_review
            ),
            reviewed_all_five_work_nodes=reviewed_all_five_work_nodes,
            reviewed_all_experimental_capabilities=(reviewed_all_experimental_capabilities),
            confirms_current_state_revalidation_required=(
                confirms_current_state_revalidation_required
            ),
            confirms_claim_truth_and_full_text_risk_of_bias_not_assessed=(
                confirms_claim_truth_and_full_text_risk_of_bias_not_assessed
            ),
            confirms_no_plan_persistence_or_execution_authority=(
                confirms_no_plan_persistence_or_execution_authority
            ),
            decision_source=decision_source,
        )
        check_bundle = self.load_current_check(
            request=request,
            evidence_aware_plan_candidate_id=evidence_aware_plan_candidate_id,
            candidate_sha256=candidate_sha256,
            evidence_plan_scientific_review_id=evidence_plan_scientific_review_id,
            evidence_plan_researcher_approval_check_id=(evidence_plan_researcher_approval_check_id),
        )
        packet = check_bundle["approval_packet"]
        if normalized_action == "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION":
            if normalized_capabilities != packet["experimental_capabilities"]:
                raise EvidencePlanResearcherApprovalError(
                    "Approval must name every exact current EXPERIMENTAL capability"
                )
        elif normalized_capabilities:
            raise EvidencePlanResearcherApprovalError(
                "Revision or rejection cannot approve experimental capabilities"
            )
        check = check_bundle["check"]
        check_artifact = check_bundle["artifacts"]["check"]
        researcher_status, status, next_stage = _ACTIONS[normalized_action]
        identity = {
            "schema_version": "0.1.0",
            "task_id": request.evidence_lane.task_id,
            "evidence_aware_plan_candidate_id": evidence_aware_plan_candidate_id,
            "candidate_sha256": candidate_sha256,
            "evidence_plan_scientific_review_id": (evidence_plan_scientific_review_id),
            "scientific_review_artifact_sha256": check["scientific_review_artifact_sha256"],
            "evidence_plan_researcher_approval_check_id": (
                evidence_plan_researcher_approval_check_id
            ),
            "approval_check_artifact_sha256": check_artifact["sha256"],
            "action": normalized_action,
            "researcher_id": researcher_id.strip(),
            "researcher_role": "RESEARCHER_DECISION_MAKER",
            "researcher_identity_assurance": "SELF_DECLARED_UNVERIFIED",
            "decision_source": decision_source,
            "automated_decision": False,
            "decision_reason": decision_reason.strip(),
            "approved_experimental_capabilities": normalized_capabilities,
            "reviewed_exact_candidate_and_scientific_review": (
                reviewed_exact_candidate_and_scientific_review
            ),
            "reviewed_all_five_work_nodes": reviewed_all_five_work_nodes,
            "reviewed_all_experimental_capabilities": (reviewed_all_experimental_capabilities),
            "confirms_current_state_revalidation_required": (
                confirms_current_state_revalidation_required
            ),
            "confirms_claim_truth_and_full_text_risk_of_bias_not_assessed": (
                confirms_claim_truth_and_full_text_risk_of_bias_not_assessed
            ),
            "confirms_no_plan_persistence_or_execution_authority": (
                confirms_no_plan_persistence_or_execution_authority
            ),
            "current_state_revalidated": True,
            "researcher_decision_status": researcher_status,
            "status": status,
            "next_stage": next_stage,
            "authority": evidence_plan_researcher_decision_authority(action=normalized_action),
        }
        decision_sha = _sha256(_canonical_json_bytes(identity))
        decision = {
            "evidence_plan_researcher_decision_id": (
                f"evidence_plan_researcher_decision_{decision_sha[:20]}"
            ),
            "decision_identity_sha256": decision_sha,
            **identity,
        }
        self._validate("decision", decision)
        self._validate_decision_semantics(decision)
        return decision

    def _validate_decision_semantics(self, decision: Mapping[str, Any]) -> None:
        identity = dict(decision)
        decision_id = str(identity.pop("evidence_plan_researcher_decision_id"))
        decision_sha = str(identity.pop("decision_identity_sha256"))
        recalculated = _sha256(_canonical_json_bytes(identity))
        action = str(decision["action"])
        researcher_status, status, next_stage = _ACTIONS[action]
        if (
            recalculated != decision_sha
            or decision_id != f"evidence_plan_researcher_decision_{recalculated[:20]}"
            or not _DECISION_ID.fullmatch(decision_id)
            or decision["researcher_decision_status"] != researcher_status
            or decision["status"] != status
            or decision["next_stage"] != next_stage
            or decision["authority"] != evidence_plan_researcher_decision_authority(action=action)
        ):
            raise EvidencePlanResearcherApprovalError(
                "Researcher Plan decision identity or semantics do not recalculate"
            )

    def _persist_check_bundle(
        self,
        target: Path,
        packet: Mapping[str, Any],
        check: Mapping[str, Any],
    ) -> None:
        payloads = {"packet": dict(packet), "check": dict(check)}
        contents = {name: _canonical_json_bytes(payload) for name, payload in payloads.items()}
        scanned = _scan_payloads(payloads, contents)
        references = [
            _artifact_reference(
                root=self._root,
                path=target / _CHECK_FILES[name],
                artifact_type=_CHECK_ARTIFACT_TYPES[name],
                content=contents[name],
            )
            for name in ("packet", "check")
        ]
        check_id = str(check["evidence_plan_researcher_approval_check_id"])
        index = {
            "schema_version": "0.1.0",
            "artifact_index_id": f"index_{check_id}",
            "task_id": check["task_id"],
            "evidence_aware_plan_candidate_id": check["evidence_aware_plan_candidate_id"],
            "evidence_plan_researcher_approval_packet_id": packet[
                "evidence_plan_researcher_approval_packet_id"
            ],
            "evidence_plan_researcher_approval_check_id": check_id,
            "created_at_utc": _canonical_utc(self._now()),
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
                "configured_value_variables_scanned": sorted(scanned),
            },
            "files": references,
        }
        index_content = self._finish_index("check_index", index, scanned)
        self._atomic_publish(
            target,
            {
                _CHECK_FILES["packet"]: contents["packet"],
                _CHECK_FILES["check"]: contents["check"],
                _CHECK_FILES["index"]: index_content,
            },
            label="researcher approval check",
        )

    def _persist_decision_bundle(
        self,
        target: Path,
        decision: Mapping[str, Any],
    ) -> None:
        decision_content = _canonical_json_bytes(decision)
        try:
            scanned = set(_scan_sensitive_content_for_write(decision, decision_content))
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanResearcherApprovalError(
                "Researcher decision contains sensitive content"
            ) from error
        reference = _artifact_reference(
            root=self._root,
            path=target / _DECISION_FILES["decision"],
            artifact_type="evidence_plan_researcher_decision",
            content=decision_content,
        )
        decision_id = str(decision["evidence_plan_researcher_decision_id"])
        index = {
            "schema_version": "0.1.0",
            "artifact_index_id": f"index_{decision_id}",
            "task_id": decision["task_id"],
            "evidence_aware_plan_candidate_id": decision["evidence_aware_plan_candidate_id"],
            "evidence_plan_researcher_approval_check_id": decision[
                "evidence_plan_researcher_approval_check_id"
            ],
            "evidence_plan_researcher_decision_id": decision_id,
            "created_at_utc": _canonical_utc(self._now()),
            "credential_scan": {
                "status": "PASS",
                "rejected_field_names": sorted(SENSITIVE_FIELD_NAMES),
                "configured_value_variables_scanned": sorted(scanned),
            },
            "files": [reference],
        }
        index_content = self._finish_index("decision_index", index, scanned)
        self._atomic_publish(
            target,
            {
                _DECISION_FILES["decision"]: decision_content,
                _DECISION_FILES["index"]: index_content,
            },
            label="researcher Plan decision",
        )

    def _finish_index(
        self,
        validator_name: str,
        index: dict[str, Any],
        scanned: set[str],
    ) -> bytes:
        self._validate(validator_name, index)
        content = _canonical_json_bytes(index)
        try:
            scanned.update(_scan_sensitive_content_for_write(index, content))
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanResearcherApprovalError(
                "Researcher approval Artifact index contains sensitive content"
            ) from error
        if index["credential_scan"]["configured_value_variables_scanned"] != sorted(scanned):
            index["credential_scan"]["configured_value_variables_scanned"] = sorted(scanned)
            self._validate(validator_name, index)
            content = _canonical_json_bytes(index)
            try:
                _scan_sensitive_content_for_write(index, content)
            except EvidenceCompletionImportCheckError as error:
                raise EvidencePlanResearcherApprovalError(
                    "Researcher approval Artifact index contains sensitive content"
                ) from error
        return content

    def _atomic_publish(
        self,
        target: Path,
        files: Mapping[str, bytes],
        *,
        label: str,
    ) -> None:
        parent = target.parent
        try:
            _assert_no_symlink_components(parent, root=self._root)
            _mkdir_private_if_missing(parent)
            staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=parent))
            os.chmod(staging, 0o700)
            try:
                for filename, content in files.items():
                    _write_private(staging / filename, content)
                _fsync_directory(staging)
                os.rename(staging, target)
                _fsync_directory(parent)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidencePlanResearcherApprovalError(
                f"Cannot atomically persist {label}"
            ) from error

    def _read_bundle(
        self,
        target: Path,
        filenames: Mapping[str, str],
        *,
        expected_names: frozenset[str],
        validator_names: Mapping[str, str],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, bytes]]:
        try:
            _assert_no_symlink_components(target, root=self._root)
            actual_names = frozenset(path.name for path in target.iterdir())
        except (EvidenceCompletionImportCheckError, OSError) as error:
            raise EvidencePlanResearcherApprovalError(
                "Cannot enumerate researcher approval bundle"
            ) from error
        if actual_names != expected_names:
            raise EvidencePlanResearcherApprovalError(
                "Researcher approval bundle has an unexpected file set"
            )
        payloads: dict[str, dict[str, Any]] = {}
        contents: dict[str, bytes] = {}
        try:
            for name, filename in filenames.items():
                payloads[name], contents[name] = _read_canonical_private_json(target / filename)
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanResearcherApprovalError(
                "Researcher approval bundle is missing, unsafe, or non-canonical"
            ) from error
        for name, validator_name in validator_names.items():
            self._validate(validator_name, payloads[name])
        try:
            for name in filenames:
                _scan_sensitive_content_for_write(payloads[name], contents[name])
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanResearcherApprovalError(
                "Researcher approval bundle failed sensitive-content replay"
            ) from error
        return payloads, contents

    def _validate(self, name: str, payload: Mapping[str, Any]) -> None:
        try:
            self._validators[name].validate(dict(payload))
        except (KeyError, ValidationError) as error:
            raise EvidencePlanResearcherApprovalError(
                f"Researcher Plan {name} failed schema validation"
            ) from error

    def _check_bundle(self, task_id: str, candidate_id: str) -> Path:
        _validate_path_identity(task_id, candidate_id)
        target = self._root / task_id / "evidence_plan_researcher_approval_checks" / candidate_id
        _assert_no_symlink_components(target, root=self._root)
        return target

    def _decision_bundle(self, task_id: str, check_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id) or not _CHECK_ID.fullmatch(check_id):
            raise EvidencePlanResearcherApprovalError("Invalid researcher decision path identity")
        target = self._root / task_id / "evidence_plan_researcher_decisions" / check_id
        _assert_no_symlink_components(target, root=self._root)
        return target

    def _existing_decision_id(self, target: Path) -> str:
        try:
            _assert_no_symlink_components(target, root=self._root)
            decision, _ = _read_canonical_private_json(target / _DECISION_FILES["decision"])
        except EvidenceCompletionImportCheckError as error:
            raise EvidencePlanResearcherApprovalError(
                "Existing researcher decision bundle is unsafe"
            ) from error
        self._validate("decision", decision)
        decision_id = decision.get("evidence_plan_researcher_decision_id")
        if not isinstance(decision_id, str) or not _DECISION_ID.fullmatch(decision_id):
            raise EvidencePlanResearcherApprovalError(
                "Existing researcher decision identity is invalid"
            )
        return decision_id

    def _check_lock_path(self, task_id: str) -> Path:
        _validate_task_id(task_id)
        return self._root / task_id / ".evidence_plan_researcher_approval_checks.lock"

    def _decision_lock_path(self, task_id: str) -> Path:
        _validate_task_id(task_id)
        return self._root / task_id / ".evidence_plan_researcher_decisions.lock"


def _normalize_human_inputs(
    *,
    action: str,
    researcher_id: str,
    decision_reason: str,
    approved_experimental_capabilities: Sequence[str],
    reviewed_exact_candidate_and_scientific_review: bool,
    reviewed_all_five_work_nodes: bool,
    reviewed_all_experimental_capabilities: bool,
    confirms_current_state_revalidation_required: bool,
    confirms_claim_truth_and_full_text_risk_of_bias_not_assessed: bool,
    confirms_no_plan_persistence_or_execution_authority: bool,
    decision_source: str,
) -> tuple[str, list[str]]:
    normalized_action = str(action).strip().upper()
    if normalized_action not in _ACTIONS:
        raise EvidencePlanResearcherApprovalError("Invalid researcher Plan decision action")
    if not isinstance(researcher_id, str) or not researcher_id.strip():
        raise EvidencePlanResearcherApprovalError("Researcher identity is required")
    normalized_identity = unicodedata.normalize("NFKC", researcher_id).casefold()
    tokens = {token for token in re.split(r"[^a-z0-9]+", normalized_identity) if token}
    if tokens & _RESERVED_AUTOMATION_IDENTITIES:
        raise EvidencePlanResearcherApprovalError(
            "Automated actor cannot be the researcher decision maker"
        )
    if not isinstance(decision_reason, str) or not decision_reason.strip():
        raise EvidencePlanResearcherApprovalError("Decision reason is required")
    if decision_source != "EXPLICIT_RESEARCHER_INPUT":
        raise EvidencePlanResearcherApprovalError(
            "v0 gate only accepts explicit researcher input provenance"
        )
    attestations = (
        reviewed_exact_candidate_and_scientific_review,
        reviewed_all_five_work_nodes,
        reviewed_all_experimental_capabilities,
        confirms_current_state_revalidation_required,
        confirms_claim_truth_and_full_text_risk_of_bias_not_assessed,
        confirms_no_plan_persistence_or_execution_authority,
    )
    if not all(value is True for value in attestations):
        raise EvidencePlanResearcherApprovalError(
            "Researcher decision requires every exact-source and authority attestation"
        )
    if not isinstance(approved_experimental_capabilities, Sequence) or isinstance(
        approved_experimental_capabilities, (str, bytes)
    ):
        raise EvidencePlanResearcherApprovalError(
            "approved_experimental_capabilities must be an array"
        )
    normalized_capabilities: list[str] = []
    for value in approved_experimental_capabilities:
        if not isinstance(value, str) or not value.strip():
            raise EvidencePlanResearcherApprovalError(
                "Every approved experimental capability must be a non-empty string"
            )
        normalized_capabilities.append(value.strip())
    if len(normalized_capabilities) != len(set(normalized_capabilities)):
        raise EvidencePlanResearcherApprovalError(
            "Approved experimental capabilities must be unique"
        )
    normalized_capabilities.sort()
    return normalized_action, normalized_capabilities


def _load_validator(path: Path) -> Draft202012Validator:
    try:
        schema = json.loads(path.read_text(encoding="utf-8"))
        check_schema(schema)
        return Draft202012Validator(schema, format_checker=FormatChecker())
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise EvidencePlanResearcherApprovalError(
            f"Cannot load researcher approval schema: {path.name}"
        ) from error


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidencePlanResearcherApprovalError(f"{name} must be an object")
    return dict(value)


def _scan_payloads(
    payloads: Mapping[str, Mapping[str, Any]],
    contents: Mapping[str, bytes],
) -> set[str]:
    scanned: set[str] = set()
    try:
        for name, payload in payloads.items():
            scanned.update(_scan_sensitive_content_for_write(payload, contents[name]))
    except EvidenceCompletionImportCheckError as error:
        raise EvidencePlanResearcherApprovalError(
            "Researcher approval check contains sensitive content"
        ) from error
    return scanned


def _valid_credential_scan(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    variables = value.get("configured_value_variables_scanned")
    return (
        value.get("status") == "PASS"
        and value.get("rejected_field_names") == sorted(SENSITIVE_FIELD_NAMES)
        and isinstance(variables, list)
        and variables == sorted(variables)
        and len(variables) == len(set(variables))
        and set(variables).issubset(_CREDENTIAL_VALUE_VARIABLES)
    )


def _canonical_utc(value: datetime) -> str:
    if value.tzinfo is None or value.utcoffset() is None:
        raise EvidencePlanResearcherApprovalError("Timestamp must be timezone-aware")
    return value.astimezone(UTC).isoformat()


def _validate_task_id(task_id: str) -> None:
    if not _TASK_ID.fullmatch(task_id) or task_id in {".", ".."} or ".." in task_id:
        raise EvidencePlanResearcherApprovalError("Invalid task identity")


def _validate_path_identity(task_id: str, candidate_id: str) -> None:
    _validate_task_id(task_id)
    if not _CANDIDATE_ID.fullmatch(candidate_id):
        raise EvidencePlanResearcherApprovalError("Invalid Plan candidate identity")


def _validate_source_identity(
    task_id: str,
    candidate_id: str,
    candidate_sha256: str,
    review_id: str,
) -> None:
    _validate_path_identity(task_id, candidate_id)
    if not _SHA256.fullmatch(candidate_sha256):
        raise EvidencePlanResearcherApprovalError("Invalid candidate SHA-256")
    if not _REVIEW_ID.fullmatch(review_id):
        raise EvidencePlanResearcherApprovalError("Invalid scientific review identity")
