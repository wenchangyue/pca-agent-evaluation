"""Current-state validation and immutable persistence for approved v5 Evidence Plans.

This module only admits a ResearchPlanGraph whose five Evidence-import nodes are
the exact current candidate reviewed by science and explicitly approved by the
researcher.  It never executes a node, creates an AnalysisAttempt, materializes
a completion, appends a WorkNode event, or releases a dependency.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.planning.evidence_plan_candidate import (
    EvidenceAwarePlanCandidateCompiler,
    EvidenceAwarePlanCandidateError,
    EvidenceAwarePlanCandidateRequest,
    EvidenceCompletionDecisionReference,
)
from pca_research_agent.planning.evidence_plan_researcher_approval import (
    EvidencePlanResearcherApprovalError,
    EvidencePlanResearcherApprovalGate,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceLaneProjectionRequest,
    EvidencePlanStage,
)
from pca_research_agent.planning.models import (
    CoverageBudget,
    PlanEdge,
    PlanStatus,
    ResearchPlanGraph,
    WorkNode,
    derive_evidence_plan_v5_id,
    derive_root_plan_series_id,
)
from pca_research_agent.planning.store import ResearchPlanStore, ResearchPlanStoreError


class EvidencePlanV5Error(RuntimeError):
    """Raised when an approved Evidence Plan is not current or not admissible."""


@dataclass(frozen=True, slots=True)
class EvidencePlanV5Request:
    """Exact identities required to replay one approved v5 Plan."""

    candidate_request: EvidenceAwarePlanCandidateRequest
    evidence_aware_plan_candidate_id: str
    candidate_sha256: str
    evidence_plan_scientific_review_id: str
    evidence_plan_researcher_approval_check_id: str
    evidence_plan_researcher_decision_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_request": candidate_request_to_dict(self.candidate_request),
            "evidence_aware_plan_candidate_id": self.evidence_aware_plan_candidate_id,
            "candidate_sha256": self.candidate_sha256,
            "evidence_plan_scientific_review_id": self.evidence_plan_scientific_review_id,
            "evidence_plan_researcher_approval_check_id": (
                self.evidence_plan_researcher_approval_check_id
            ),
            "evidence_plan_researcher_decision_id": (self.evidence_plan_researcher_decision_id),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EvidencePlanV5Request:
        try:
            candidate_request = payload.get("candidate_request")
            if not isinstance(candidate_request, Mapping):
                raise EvidencePlanV5Error("Evidence Plan authorization lacks its request")
            return cls(
                candidate_request=candidate_request_from_dict(candidate_request),
                evidence_aware_plan_candidate_id=str(payload["evidence_aware_plan_candidate_id"]),
                candidate_sha256=str(payload["candidate_sha256"]),
                evidence_plan_scientific_review_id=str(
                    payload["evidence_plan_scientific_review_id"]
                ),
                evidence_plan_researcher_approval_check_id=str(
                    payload["evidence_plan_researcher_approval_check_id"]
                ),
                evidence_plan_researcher_decision_id=str(
                    payload["evidence_plan_researcher_decision_id"]
                ),
            )
        except EvidencePlanV5Error:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise EvidencePlanV5Error("Evidence Plan authorization request is invalid") from error


class EvidencePlanV5Compiler:
    """Compile the one deterministic Plan admitted by current approved sources."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._registry = capability_registry or CapabilityRegistry()
        self._candidate_compiler = EvidenceAwarePlanCandidateCompiler(
            self._root,
            capability_registry=self._registry,
        )
        self._approval_gate = EvidencePlanResearcherApprovalGate(
            self._root,
            capability_registry=self._registry,
        )

    def compile(self, request: EvidencePlanV5Request) -> ResearchPlanGraph:
        """Rebuild all sources and return an in-memory, non-executable v5 Plan."""

        try:
            candidate = self._candidate_compiler.compile(request.candidate_request)
            decision_bundle = self._approval_gate.load_current_decision(
                request=request.candidate_request,
                evidence_aware_plan_candidate_id=(request.evidence_aware_plan_candidate_id),
                candidate_sha256=request.candidate_sha256,
                evidence_plan_scientific_review_id=(request.evidence_plan_scientific_review_id),
                evidence_plan_researcher_approval_check_id=(
                    request.evidence_plan_researcher_approval_check_id
                ),
                evidence_plan_researcher_decision_id=(request.evidence_plan_researcher_decision_id),
            )
        except (EvidenceAwarePlanCandidateError, EvidencePlanResearcherApprovalError) as error:
            raise EvidencePlanV5Error(
                "CURRENT_APPROVAL_REPLAY_FAILED: exact v5 sources are not current"
            ) from error

        _validate_candidate_identity(candidate, request)
        decision = _object(decision_bundle.get("researcher_decision"), "decision")
        authority = _object(decision.get("authority"), "decision authority")
        _validate_researcher_authority(decision, authority)
        nodes = _compile_nodes(candidate)
        edges = _compile_edges(candidate)
        authorization = _build_authorization(
            request=request,
            candidate=candidate,
            decision=decision,
            decision_bundle=decision_bundle,
        )
        plan = ResearchPlanGraph(
            schema_version="5.0.0",
            task_id=request.candidate_request.evidence_lane.task_id,
            plan_id="plan_0000000000000000",
            plan_version=1,
            graph_id=str(candidate["source_question"]["research_question_graph_id"]),
            review_id=request.evidence_plan_scientific_review_id,
            retrieval_id=request.evidence_aware_plan_candidate_id,
            registry_version=str(candidate["registry_binding"]["registry_version"]),
            status=PlanStatus.READY,
            next_stage="EVIDENCE_COMPLETION_MATERIALIZATION_VALIDATION",
            nodes=nodes,
            edges=edges,
            global_stop_conditions=(
                "STOP_IF_CURRENT_APPROVAL_REPLAY_FAILS",
                "STOP_BEFORE_EVIDENCE_COMPLETION_MATERIALIZATION_VALIDATION",
                "STOP_BEFORE_ANY_ANALYSIS_ATTEMPT_OR_PLAN_EXECUTION",
                "STOP_BEFORE_WORK_NODE_EVENT_OR_DEPENDENCY_RELEASE",
            ),
            coverage_budget=CoverageBudget(
                question_node_count=1,
                covered_question_node_count=1,
                requested_capability_class_count=len(nodes),
                covered_capability_class_count=len(nodes),
            ),
            warnings=(
                "PLAN_PERSISTENCE_ONLY; EXECUTION_AND_MATERIALIZATION_UNAUTHORIZED",
                "SCIENTIFIC_CLAIM_TRUTH_AND_FULL_TEXT_RISK_OF_BIAS_NOT_ASSESSED",
                "RESEARCHER_IDENTITY_SELF_DECLARED_UNVERIFIED",
            ),
            can_execute=False,
            plan_series_id="series_0000000000000000",
            evidence_plan_authorization=authorization,
        )
        plan_id = derive_evidence_plan_v5_id(plan)
        return ResearchPlanGraph.from_dict(
            {
                **plan.to_dict(),
                "plan_id": plan_id,
                "plan_series_id": derive_root_plan_series_id(
                    task_id=plan.task_id,
                    root_plan_id=plan_id,
                ),
            }
        )


class EvidencePlanV5Workflow:
    """Public preview/persist/load boundary for approved v5 Plans."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._compiler = EvidencePlanV5Compiler(
            runs_root,
            capability_registry=capability_registry,
        )
        self._store = ResearchPlanStore(runs_root)

    def prepare(self, request: EvidencePlanV5Request) -> dict[str, Any]:
        plan = self._compiler.compile(request)
        try:
            self._store.validate_in_memory(plan)
        except ResearchPlanStoreError as error:
            raise EvidencePlanV5Error(str(error)) from error
        return {
            "status": "READY_FOR_IMMUTABLE_PLAN_PERSISTENCE",
            "plan": plan.to_dict(),
            "authority": evidence_plan_v5_closed_authority(can_persist_plan=True),
        }

    def persist(self, request: EvidencePlanV5Request) -> dict[str, Any]:
        plan = self._compiler.compile(request)
        try:
            persisted = self._store.persist(plan)
        except ResearchPlanStoreError as error:
            raise EvidencePlanV5Error(str(error)) from error
        if persisted["plan"] != plan.to_dict():
            raise EvidencePlanV5Error("Persisted v5 Plan differs after current replay")
        return {
            "status": "EVIDENCE_PLAN_V5_PERSISTED",
            **persisted,
            "authority": evidence_plan_v5_closed_authority(can_persist_plan=False),
        }

    def load_current(self, *, task_id: str, plan_id: str) -> dict[str, Any]:
        try:
            plan, artifact = self._store.load_with_artifact(
                task_id=task_id,
                plan_id=plan_id,
            )
        except ResearchPlanStoreError as error:
            raise EvidencePlanV5Error(str(error)) from error
        if plan.schema_version != "5.0.0":
            raise EvidencePlanV5Error("Requested Plan is not an Evidence Plan v5")
        return {
            "status": "EVIDENCE_PLAN_V5_CURRENT",
            "plan": plan.to_dict(),
            "artifact": artifact,
            "authority": evidence_plan_v5_closed_authority(can_persist_plan=False),
        }


def evidence_plan_v5_closed_authority(*, can_persist_plan: bool) -> dict[str, bool]:
    return {
        "can_persist_plan": can_persist_plan,
        "can_execute": False,
        "can_create_analysis_attempt": False,
        "can_materialize_work_node_completion": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "can_write_research_task_completion": False,
        "can_start_coordinator": False,
        "scientific_claim_truth_assessed": False,
    }


def candidate_request_to_dict(
    request: EvidenceAwarePlanCandidateRequest,
) -> dict[str, Any]:
    lane = asdict(request.evidence_lane)
    lane["target_claim"] = " ".join((request.evidence_lane.target_claim or "").split()) or None
    return {
        "decomposition_bundle_id": request.decomposition_bundle_id,
        "evidence_lane": lane,
        "decision_references": [
            {
                "stage": reference.stage.value,
                "completion_import_check_id": reference.completion_import_check_id,
                "completion_import_researcher_decision_id": (
                    reference.completion_import_researcher_decision_id
                ),
            }
            for reference in request.decision_references
        ],
    }


def candidate_request_from_dict(
    payload: Mapping[str, Any],
) -> EvidenceAwarePlanCandidateRequest:
    lane = payload.get("evidence_lane")
    references = payload.get("decision_references")
    if not isinstance(lane, Mapping) or not isinstance(references, list):
        raise EvidencePlanV5Error("Invalid embedded candidate request")
    try:
        return EvidenceAwarePlanCandidateRequest(
            decomposition_bundle_id=str(payload["decomposition_bundle_id"]),
            evidence_lane=EvidenceLaneProjectionRequest(**dict(lane)),
            decision_references=tuple(
                EvidenceCompletionDecisionReference(
                    stage=EvidencePlanStage(str(reference["stage"])),
                    completion_import_check_id=str(reference["completion_import_check_id"]),
                    completion_import_researcher_decision_id=str(
                        reference["completion_import_researcher_decision_id"]
                    ),
                )
                for reference in references
                if isinstance(reference, Mapping)
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise EvidencePlanV5Error("Invalid embedded candidate request") from error


def validate_current_evidence_plan_v5(
    runs_root: Path,
    plan: ResearchPlanGraph,
) -> None:
    """Recompile a v5 Plan from current stores and require exact equality."""

    authorization = plan.evidence_plan_authorization
    if not isinstance(authorization, Mapping):
        raise EvidencePlanV5Error("Evidence Plan v5 lacks its authorization")
    request_payload = authorization.get("persistence_request")
    if not isinstance(request_payload, Mapping):
        raise EvidencePlanV5Error("Evidence Plan v5 lacks its persistence request")
    request = EvidencePlanV5Request.from_dict(request_payload)
    expected = EvidencePlanV5Compiler(runs_root).compile(request)
    if expected.to_dict() != plan.to_dict():
        raise EvidencePlanV5Error("Evidence Plan v5 differs from exact current approved sources")


def _compile_nodes(candidate: Mapping[str, Any]) -> tuple[WorkNode, ...]:
    wrapped_nodes = candidate.get("nodes")
    if not isinstance(wrapped_nodes, list) or len(wrapped_nodes) != 5:
        raise EvidencePlanV5Error("Approved candidate must contain exactly five nodes")
    nodes: list[WorkNode] = []
    for wrapped in wrapped_nodes:
        if not isinstance(wrapped, Mapping):
            raise EvidencePlanV5Error("Approved candidate node is invalid")
        node = _object(wrapped.get("work_node_candidate"), "WorkNode candidate")
        if wrapped.get("candidate_status") != "READY_FOR_PLAN_SCIENTIFIC_REVIEW":
            raise EvidencePlanV5Error("Candidate WorkNode is not ready")
        invariants = {
            "work_node_kind": "EVIDENCE_TERMINAL_IMPORT",
            "analysis_attempt_allowed": False,
            "runtime_status": "NOT_MATERIALIZED",
            "runtime_action": "IMPORT_VERIFIED_EVIDENCE_COMPLETION",
            "completion_source_kind": "EVIDENCE_TERMINAL_IMPORT",
            "on_success": "RELEASE_DEPENDENTS_AFTER_IMPORT_EVENT_ONLY",
        }
        if any(node.get(key) != value for key, value in invariants.items()):
            raise EvidencePlanV5Error("Candidate WorkNode violates the Evidence-import boundary")
        nodes.append(
            WorkNode.from_dict(
                {
                    **node,
                    "approval_status": "APPROVED_FOR_PLAN_PERSISTENCE_VALIDATION",
                    "status": "READY",
                }
            )
        )
    return tuple(nodes)


def _compile_edges(candidate: Mapping[str, Any]) -> tuple[PlanEdge, ...]:
    wrapped_edges = candidate.get("edges")
    if not isinstance(wrapped_edges, list) or len(wrapped_edges) != 4:
        raise EvidencePlanV5Error("Approved candidate must contain exactly four edges")
    edges: list[PlanEdge] = []
    for edge in wrapped_edges:
        if not isinstance(edge, Mapping):
            raise EvidencePlanV5Error("Approved candidate edge is invalid")
        if (
            edge.get("identity_status") != "RESOLVED"
            or edge.get("relation") != "DEPENDS_ON"
            or edge.get("source_chain_status") != "SOURCE_CHAIN_READY"
        ):
            raise EvidencePlanV5Error("Approved candidate edge is unresolved")
        source = edge.get("source_work_node_id")
        target = edge.get("target_work_node_id")
        if not isinstance(source, str) or not isinstance(target, str):
            raise EvidencePlanV5Error("Approved candidate edge identity is invalid")
        edges.append(PlanEdge(source=source, target=target, relation="DEPENDS_ON"))
    if len(edges) != 4:
        raise EvidencePlanV5Error("Approved candidate must resolve exactly four edges")
    return tuple(edges)


def _build_authorization(
    *,
    request: EvidencePlanV5Request,
    candidate: Mapping[str, Any],
    decision: Mapping[str, Any],
    decision_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    try:
        artifact = _object(decision_bundle.get("artifact"), "decision artifact")
        payload = {
            "schema_version": "0.1.0",
            "task_id": decision["task_id"],
            "persistence_request": request.to_dict(),
            "candidate_sha256": candidate["candidate_sha256"],
            "approval_check_artifact_sha256": decision["approval_check_artifact_sha256"],
            "researcher_decision_artifact": artifact,
            "researcher_id": decision["researcher_id"],
            "researcher_identity_assurance": decision["researcher_identity_assurance"],
            "approved_experimental_capabilities": decision["approved_experimental_capabilities"],
            "current_state_revalidation_required": True,
            "authority": evidence_plan_v5_closed_authority(can_persist_plan=True),
        }
    except EvidencePlanV5Error:
        raise
    except (KeyError, TypeError, ValueError) as error:
        raise EvidencePlanV5Error(
            "Current approval bundle cannot authorize Plan persistence"
        ) from error
    payload["authorization_sha256"] = hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()
    return payload


def _validate_candidate_identity(
    candidate: Mapping[str, Any],
    request: EvidencePlanV5Request,
) -> None:
    if (
        candidate.get("evidence_aware_plan_candidate_id")
        != request.evidence_aware_plan_candidate_id
        or candidate.get("candidate_sha256") != request.candidate_sha256
        or candidate.get("status") != "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
        or candidate.get("target_plan_schema_version") != "5.0.0"
    ):
        raise EvidencePlanV5Error("Current candidate differs from the approved identity")


def _validate_researcher_authority(
    decision: Mapping[str, Any],
    authority: Mapping[str, Any],
) -> None:
    false_permissions = (
        "can_persist_plan",
        "can_execute",
        "can_create_analysis_attempt",
        "can_materialize_work_node_completion",
        "can_append_work_node_event",
        "can_release_dependents",
        "can_write_research_task_completion",
        "can_start_coordinator",
        "scientific_claim_truth_assessed",
    )
    if (
        decision.get("action") != "APPROVE_FOR_PLAN_PERSISTENCE_VALIDATION"
        or decision.get("status") != "RESEARCHER_APPROVED_FOR_PLAN_PERSISTENCE_VALIDATION"
        or decision.get("current_state_revalidated") is not True
        or authority.get("can_request_plan_persistence_validation") is not True
        or any(authority.get(permission) is not False for permission in false_permissions)
    ):
        raise EvidencePlanV5Error("Researcher decision does not authorize v5 validation")


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidencePlanV5Error(f"Invalid {label}")
    return dict(value)


def _canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
