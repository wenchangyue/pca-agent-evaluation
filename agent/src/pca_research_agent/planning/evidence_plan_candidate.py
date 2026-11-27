"""Compile a read-only ResearchPlanGraph v5 candidate for one Evidence lane.

The compiler rebuilds every input from immutable project stores. It never
persists a plan, creates a WorkNode completion, appends a WorkNode event, or
releases a dependency.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.exceptions import SchemaError, ValidationError

from pca_research_agent.capabilities.models import (
    CapabilityDescriptor,
    CapabilityMaturity,
)
from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.decomposition.store import (
    TaskDecompositionBundle,
    TaskDecompositionBundleStore,
    TaskDecompositionBundleStoreError,
)
from pca_research_agent.evidence.artifacts import EvidenceArtifactError
from pca_research_agent.evidence.citations import CitationVerificationError
from pca_research_agent.evidence.claim_direction import ClaimDirectionScreeningError
from pca_research_agent.evidence.evidence_appraisal import EvidenceAppraisalError
from pca_research_agent.evidence.explicit_claim import ExplicitClaimBindingError
from pca_research_agent.evidence.relevance import RelevanceScreeningError
from pca_research_agent.planning.evidence_completion_import_decision import (
    EvidenceCompletionImportDecisionError,
    EvidenceCompletionImportDecisionStore,
)
from pca_research_agent.planning.evidence_projection import (
    EvidenceCompletionImportCandidateStatus,
    EvidenceLaneProjectionRequest,
    EvidenceLaneProjector,
    EvidencePlanProjectionError,
    EvidencePlanStage,
)
from pca_research_agent.resources import resource_root
from pca_research_agent.runtime.events import RunEventError

_DECOMPOSITION_BUNDLE_ID_PATTERN = re.compile(r"^decomposition_[0-9a-f]{16}$")
_CHECK_ID_PATTERN = re.compile(r"^completion_import_check_[0-9a-f]{16}$")
_DECISION_ID_PATTERN = re.compile(r"^completion_import_decision_[0-9a-f]{16}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_WORK_NODE_CONTRACT_VERSION = "0.1.0"
_TARGET_PLAN_SCHEMA_VERSION = "5.0.0"


class EvidenceAwarePlanCandidateError(RuntimeError):
    """Raised when a v5 candidate cannot be compiled without guessing."""


class EvidenceAwareNodeCandidateStatus(StrEnum):
    READY_FOR_PLAN_SCIENTIFIC_REVIEW = "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
    WORK_UNIT_IDENTITY_NOT_READY = "WORK_UNIT_IDENTITY_NOT_READY"
    DEPENDENCY_COMPLETION_SOURCE_NOT_READY = (
        "DEPENDENCY_COMPLETION_SOURCE_NOT_READY"
    )
    COMPLETION_SOURCE_NOT_READY = "COMPLETION_SOURCE_NOT_READY"
    RESEARCHER_DECISION_REQUIRED = "RESEARCHER_DECISION_REQUIRED"
    RESEARCHER_DECISION_REJECTED = "RESEARCHER_DECISION_REJECTED"
    CAPABILITY_NOT_PLAN_ELIGIBLE = "CAPABILITY_NOT_PLAN_ELIGIBLE"


@dataclass(frozen=True, slots=True)
class EvidenceCompletionDecisionReference:
    """Caller-selected identities; the decision body is always Store-loaded."""

    stage: EvidencePlanStage
    completion_import_check_id: str
    completion_import_researcher_decision_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.stage, EvidencePlanStage):
            raise TypeError("Decision reference stage must be an EvidencePlanStage")
        if not _CHECK_ID_PATTERN.fullmatch(self.completion_import_check_id):
            raise ValueError("Invalid completion-import check identity")
        if not _DECISION_ID_PATTERN.fullmatch(
            self.completion_import_researcher_decision_id
        ):
            raise ValueError("Invalid completion-import researcher decision identity")


@dataclass(frozen=True, slots=True)
class EvidenceAwarePlanCandidateRequest:
    """Exact source identities for one read-only v5 Plan candidate."""

    decomposition_bundle_id: str
    evidence_lane: EvidenceLaneProjectionRequest
    decision_references: tuple[EvidenceCompletionDecisionReference, ...] = ()

    def __post_init__(self) -> None:
        if not _DECOMPOSITION_BUNDLE_ID_PATTERN.fullmatch(
            self.decomposition_bundle_id
        ):
            raise ValueError("Invalid decomposition bundle identity")
        if not all(
            isinstance(reference, EvidenceCompletionDecisionReference)
            for reference in self.decision_references
        ):
            raise TypeError(
                "decision_references must contain EvidenceCompletionDecisionReference"
            )
        stages = tuple(reference.stage for reference in self.decision_references)
        if len(stages) != len(set(stages)):
            raise ValueError("Only one decision reference is allowed per Evidence stage")


class EvidenceAwarePlanCandidateCompiler:
    """Build a closed-authority, in-memory candidate from current verified state."""

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._registry = capability_registry or CapabilityRegistry()
        self._schema_path = (
            resource_root()
            / "schemas"
            / "evidence_aware_plan_candidate.schema.json"
        )
        self._output_validator = _load_output_validator(self._schema_path)
        self._decomposition = TaskDecompositionBundleStore(self._root)
        self._projector = EvidenceLaneProjector(
            self._root,
            capability_registry=self._registry,
        )
        self._decisions = EvidenceCompletionImportDecisionStore(
            self._root,
            capability_registry=self._registry,
        )

    def compile(self, request: EvidenceAwarePlanCandidateRequest) -> dict[str, Any]:
        """Compile one candidate without writing to the run tree."""

        lane = request.evidence_lane
        try:
            bundle = self._decomposition.load(
                task_id=lane.task_id,
                decomposition_bundle_id=request.decomposition_bundle_id,
            )
        except TaskDecompositionBundleStoreError as error:
            raise EvidenceAwarePlanCandidateError(
                "QUESTION_SOURCE_NOT_READY: exact approved decomposition bundle "
                "could not be loaded"
            ) from error

        question_node = _verified_question_node(bundle, lane)
        try:
            projection = self._projector.project(lane)
        except (
            CitationVerificationError,
            ClaimDirectionScreeningError,
            EvidenceAppraisalError,
            EvidenceArtifactError,
            EvidencePlanProjectionError,
            ExplicitClaimBindingError,
            RelevanceScreeningError,
            RunEventError,
        ) as error:
            raise EvidenceAwarePlanCandidateError(
                "CURRENT_EVIDENCE_PROJECTION_INVALID: Evidence lane could not be "
                "rebuilt from current stores"
            ) from error

        projected_nodes = projection.get("nodes")
        _verify_projection_envelope(projection, lane)
        if not isinstance(projected_nodes, list) or len(projected_nodes) != len(
            EvidencePlanStage
        ):
            raise EvidenceAwarePlanCandidateError(
                "CURRENT_EVIDENCE_PROJECTION_INVALID: expected exactly five stages"
            )

        stage_nodes = _stage_nodes(projected_nodes)
        descriptors = {
            stage: _exact_descriptor(
                self._registry,
                capability_id=str(node["capability_id"]),
                capability_version=str(node["capability_version"]),
            )
            for stage, node in stage_nodes.items()
        }
        work_node_identities = {
            stage: _derive_work_node_identity(node["work_unit_binding"])
            for stage, node in stage_nodes.items()
            if node["work_unit_binding"]["identity_ready"] is True
        }
        _validate_work_node_identity_collisions(work_node_identities)
        decision_references = {
            reference.stage: reference for reference in request.decision_references
        }

        candidate_nodes: list[dict[str, Any]] = []
        reason_codes: list[str] = []
        upstream_completion_source_ready = True
        for stage in EvidencePlanStage:
            projected = stage_nodes[stage]
            node = self._candidate_node(
                lane=lane,
                question_node=question_node,
                stage=stage,
                projected=projected,
                descriptor=descriptors[stage],
                work_node_identities=work_node_identities,
                decision_reference=decision_references.get(stage),
                upstream_completion_source_ready=upstream_completion_source_ready,
            )
            candidate_nodes.append(node)
            upstream_completion_source_ready = (
                node["candidate_status"]
                == EvidenceAwareNodeCandidateStatus.READY_FOR_PLAN_SCIENTIFIC_REVIEW.value
            )
            if node["candidate_status"] != (
                EvidenceAwareNodeCandidateStatus.READY_FOR_PLAN_SCIENTIFIC_REVIEW
            ).value:
                reason_codes.append(str(node["reason_code"]))

        edges = _candidate_edges(candidate_nodes)
        ready_count = sum(
            node["candidate_status"]
            == EvidenceAwareNodeCandidateStatus.READY_FOR_PLAN_SCIENTIFIC_REVIEW.value
            for node in candidate_nodes
        )
        status = (
            "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
            if ready_count == len(candidate_nodes)
            else "BLOCKED"
        )
        identity = {
            "candidate_contract_version": "0.1.0",
            "target_plan_schema_version": _TARGET_PLAN_SCHEMA_VERSION,
            "task_id": lane.task_id,
            "evidence_lane_binding": {
                "projection_schema_version": str(projection["schema_version"]),
                "request": _canonical_lane_request(lane),
            },
            "source_question": _source_question_binding(bundle, question_node),
            "registry_binding": _registry_binding(self._registry, descriptors),
            "nodes": candidate_nodes,
            "edges": edges,
        }
        candidate_sha256 = _sha256(_canonical_json_bytes(identity))
        result = {
            "schema_version": "0.1.0",
            "evidence_aware_plan_candidate_id": (
                f"evidence_plan_candidate_{candidate_sha256[:16]}"
            ),
            "candidate_sha256": candidate_sha256,
            **identity,
            "status": status,
            "reason_codes": _ordered_unique(reason_codes),
            "next_stage": (
                "PLAN_SCIENTIFIC_REVIEW_PROPOSAL"
                if status == "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
                else _next_stage(candidate_nodes)
            ),
            "readiness": {
                "node_count": len(candidate_nodes),
                "ready_for_plan_scientific_review_count": ready_count,
                "blocked_node_count": len(candidate_nodes) - ready_count,
                "all_work_node_identities_ready": (
                    len(work_node_identities) == len(candidate_nodes)
                ),
                "all_exact_researcher_decisions_approved": all(
                    node["decision_binding"] is not None
                    and node["decision_binding"]["action"] == "APPROVE"
                    for node in candidate_nodes
                ),
            },
            "authority": _candidate_authority(status),
        }
        try:
            self._output_validator.validate(result)
        except ValidationError as error:
            raise EvidenceAwarePlanCandidateError(
                "CANDIDATE_SCHEMA_INVALID: compiled candidate violates its contract"
            ) from error
        return result

    def _candidate_node(
        self,
        *,
        lane: EvidenceLaneProjectionRequest,
        question_node: Mapping[str, Any],
        stage: EvidencePlanStage,
        projected: Mapping[str, Any],
        descriptor: CapabilityDescriptor,
        work_node_identities: Mapping[EvidencePlanStage, Mapping[str, str]],
        decision_reference: EvidenceCompletionDecisionReference | None,
        upstream_completion_source_ready: bool,
    ) -> dict[str, Any]:
        _verify_projected_descriptor(projected, descriptor)
        work_identity = work_node_identities.get(stage)
        previous = _previous_stage(stage)
        completion_candidate = _object(
            projected.get("completion_import_candidate"),
            "completion-import candidate",
        )
        candidate_status = str(completion_candidate["candidate_status"])
        candidate_ready = (
            candidate_status
            == EvidenceCompletionImportCandidateStatus.READY_FOR_DETERMINISTIC_CHECK.value
            and completion_candidate["candidate_ready"] is True
        )

        if decision_reference is not None and not candidate_ready:
            raise EvidenceAwarePlanCandidateError(
                "DECISION_WITHOUT_CURRENT_IMPORT_CANDIDATE: exact stage is not ready "
                "for a current decision"
            )

        decision_binding: dict[str, Any] | None = None
        if decision_reference is not None:
            decision_binding = self._load_decision_binding(
                lane=lane,
                stage=stage,
                projected=projected,
                reference=decision_reference,
            )

        if work_identity is None or (
            previous is not None and previous not in work_node_identities
        ):
            node_status = EvidenceAwareNodeCandidateStatus.WORK_UNIT_IDENTITY_NOT_READY
            reason_code = (
                "UPSTREAM_WORK_NODE_IDENTITY_NOT_READY"
                if work_identity is not None
                else str(projected["work_unit_binding"]["binding_status"])
            )
        elif descriptor.maturity not in {
            CapabilityMaturity.AVAILABLE,
            CapabilityMaturity.EXPERIMENTAL,
        }:
            node_status = EvidenceAwareNodeCandidateStatus.CAPABILITY_NOT_PLAN_ELIGIBLE
            reason_code = f"CAPABILITY_{descriptor.maturity.value}"
        elif not candidate_ready:
            node_status = EvidenceAwareNodeCandidateStatus.COMPLETION_SOURCE_NOT_READY
            reason_code = str(completion_candidate["reason_code"])
        elif decision_binding is None:
            node_status = EvidenceAwareNodeCandidateStatus.RESEARCHER_DECISION_REQUIRED
            reason_code = "EXACT_RESEARCHER_DECISION_REQUIRED"
        elif decision_binding["action"] == "REJECT":
            node_status = EvidenceAwareNodeCandidateStatus.RESEARCHER_DECISION_REJECTED
            reason_code = "EXACT_RESEARCHER_DECISION_REJECTED"
        elif not upstream_completion_source_ready:
            node_status = (
                EvidenceAwareNodeCandidateStatus.DEPENDENCY_COMPLETION_SOURCE_NOT_READY
            )
            reason_code = "UPSTREAM_COMPLETION_IMPORT_SOURCE_NOT_READY"
        else:
            node_status = (
                EvidenceAwareNodeCandidateStatus.READY_FOR_PLAN_SCIENTIFIC_REVIEW
            )
            reason_code = "EXACT_SOURCE_CHAIN_READY"

        dependency_stages = [previous.value] if previous is not None else []
        dependency_work_node_ids = (
            [work_node_identities[previous]["work_node_id"]]
            if previous is not None and previous in work_node_identities
            else []
        )
        work_node_candidate = (
            _work_node_candidate(
                question_node=question_node,
                projected=projected,
                descriptor=descriptor,
                work_identity=work_identity,
                dependency_work_node_ids=dependency_work_node_ids,
            )
            if work_identity is not None
            and (previous is None or previous in work_node_identities)
            and descriptor.maturity
            in {CapabilityMaturity.AVAILABLE, CapabilityMaturity.EXPERIMENTAL}
            else None
        )
        return {
            "stage": stage.value,
            "projection_node_id": str(projected["projection_node_id"]),
            "candidate_status": node_status.value,
            "reason_code": reason_code,
            "dependency_stages": dependency_stages,
            "dependency_work_node_ids": dependency_work_node_ids,
            "capability_class_alignment": {
                "declared_in_question_node": (
                    descriptor.capability_class
                    in set(question_node.get("candidate_capability_classes", ()))
                ),
                "semantics": "ADVISORY_CROSS_CUTTING_EVIDENCE_INFRASTRUCTURE",
                "requires_plan_scientific_review": True,
            },
            "work_node_candidate": work_node_candidate,
            "completion_import_candidate_binding": {
                "candidate_status": candidate_status,
                "reason_code": str(completion_candidate["reason_code"]),
                "completion_import_candidate_id": completion_candidate.get(
                    "completion_import_candidate_id"
                ),
                "candidate_sha256": completion_candidate.get("candidate_sha256"),
                "candidate_ready": candidate_ready,
            },
            "decision_binding": decision_binding,
            "upstream_completion_source_ready": upstream_completion_source_ready,
            "completion_source_chain_ready": (
                node_status
                is EvidenceAwareNodeCandidateStatus.READY_FOR_PLAN_SCIENTIFIC_REVIEW
            ),
            "plan_scientific_review_input_complete": (
                node_status
                is EvidenceAwareNodeCandidateStatus.READY_FOR_PLAN_SCIENTIFIC_REVIEW
            ),
            "can_persist_plan": False,
            "can_materialize_work_node_completion": False,
            "releases_dependents": False,
        }

    def _load_decision_binding(
        self,
        *,
        lane: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        projected: Mapping[str, Any],
        reference: EvidenceCompletionDecisionReference,
    ) -> dict[str, Any]:
        try:
            bundle = self._decisions.load_current(
                request=lane,
                stage=stage,
                completion_import_check_id=reference.completion_import_check_id,
            )
        except EvidenceCompletionImportDecisionError as error:
            raise EvidenceAwarePlanCandidateError(
                "EXACT_DECISION_NOT_CURRENT: researcher decision could not be "
                "verified against current Evidence"
            ) from error
        decision = _object(bundle.get("decision"), "researcher decision")
        artifact = _object(bundle.get("artifact"), "researcher decision artifact")
        check = _object(bundle.get("completion_import_check"), "deterministic check")
        check_artifact = _object(
            bundle.get("check_artifact"),
            "deterministic check artifact",
        )
        completion_candidate = _object(
            projected.get("completion_import_candidate"),
            "completion-import candidate",
        )
        work_unit = _object(projected.get("work_unit_binding"), "work-unit binding")
        if (
            decision.get("completion_import_researcher_decision_id")
            != reference.completion_import_researcher_decision_id
            or decision.get("completion_import_check_id")
            != reference.completion_import_check_id
            or decision.get("task_id") != lane.task_id
            or decision.get("research_question_graph_id")
            != lane.research_question_graph_id
            or decision.get("research_question_node_id")
            != lane.research_question_node_id
            or decision.get("stage") != stage.value
            or decision.get("capability_id") != projected.get("capability_id")
            or decision.get("capability_version") != projected.get("capability_version")
            or decision.get("completion_import_candidate_id")
            != completion_candidate.get("completion_import_candidate_id")
            or decision.get("candidate_sha256")
            != completion_candidate.get("candidate_sha256")
            or decision.get("work_unit_binding_id")
            != work_unit.get("work_unit_binding_id")
            or decision.get("work_unit_identity_sha256")
            != work_unit.get("identity_sha256")
            or decision.get("check_identity_sha256")
            != check.get("check_identity_sha256")
            or decision.get("check_artifact_sha256")
            != check_artifact.get("sha256")
            or not _SHA256_PATTERN.fullmatch(
                str(decision.get("decision_identity_sha256"))
            )
        ):
            raise EvidenceAwarePlanCandidateError(
                "EXACT_DECISION_BINDING_MISMATCH: decision differs from the current "
                "question, Capability, candidate, or Work Unit"
            )
        return {
            "completion_import_check_id": str(decision["completion_import_check_id"]),
            "check_identity_sha256": str(decision["check_identity_sha256"]),
            "check_artifact_sha256": str(decision["check_artifact_sha256"]),
            "check_artifact": dict(check_artifact),
            "completion_import_researcher_decision_id": str(
                decision["completion_import_researcher_decision_id"]
            ),
            "decision_identity_sha256": str(decision["decision_identity_sha256"]),
            "decision_artifact": dict(artifact),
            "action": str(decision["action"]),
            "researcher_decision_status": str(
                decision["researcher_decision_status"]
            ),
            "researcher_identity_assurance": str(
                decision["researcher_identity_assurance"]
            ),
            "current_state_revalidated": bool(decision["current_state_revalidated"]),
            "scientific_claim_truth_assessed": False,
        }


def evidence_aware_plan_candidate_request_from_payload(
    payload: Mapping[str, Any],
) -> EvidenceAwarePlanCandidateRequest:
    """Parse the strict host/MCP representation of one candidate request."""

    if set(payload) != {
        "decomposition_bundle_id",
        "evidence_lane",
        "decision_references",
    }:
        raise ValueError(
            "Evidence-aware Plan request has missing or unknown fields"
        )
    decomposition_bundle_id = payload.get("decomposition_bundle_id")
    if not isinstance(decomposition_bundle_id, str):
        raise TypeError("decomposition_bundle_id must be a string")
    lane = payload.get("evidence_lane")
    if not isinstance(lane, Mapping):
        raise TypeError("evidence_lane must be an object")
    lane_fields = {
        "task_id",
        "research_question_graph_id",
        "research_question_node_id",
        "evidence_manifest_id",
        "citation_verification_id",
        "relevance_workflow_id",
        "relevance_screening_id",
        "claim_binding_workflow_id",
        "claim_binding_id",
        "claim_id",
        "target_claim",
        "direction_workflow_id",
        "direction_screening_id",
        "appraisal_workflow_id",
        "appraisal_id",
    }
    if set(lane) != lane_fields:
        raise ValueError("Evidence lane has missing or unknown fields")
    required_lane_fields = {
        "task_id",
        "research_question_graph_id",
        "research_question_node_id",
    }
    for field, value in lane.items():
        if field in required_lane_fields:
            if not isinstance(value, str):
                raise TypeError(f"{field} must be a string")
        elif value is not None and not isinstance(value, str):
            raise TypeError(f"{field} must be a string or null")
    references = payload.get("decision_references")
    if not isinstance(references, Sequence) or isinstance(
        references,
        (str, bytes),
    ):
        raise TypeError("decision_references must be an array")
    parsed_references: list[EvidenceCompletionDecisionReference] = []
    for item in references:
        if not isinstance(item, Mapping) or set(item) != {
            "stage",
            "completion_import_check_id",
            "completion_import_researcher_decision_id",
        }:
            raise ValueError(
                "Decision reference has missing or unknown fields"
            )
        try:
            stage = EvidencePlanStage(str(item["stage"]))
        except ValueError as error:
            raise ValueError("Unknown Evidence Plan stage") from error
        parsed_references.append(
            EvidenceCompletionDecisionReference(
                stage=stage,
                completion_import_check_id=_required_payload_string(
                    item["completion_import_check_id"],
                    "completion_import_check_id",
                ),
                completion_import_researcher_decision_id=(
                    _required_payload_string(
                        item["completion_import_researcher_decision_id"],
                        "completion_import_researcher_decision_id",
                    )
                ),
            )
        )
    return EvidenceAwarePlanCandidateRequest(
        decomposition_bundle_id=decomposition_bundle_id,
        evidence_lane=EvidenceLaneProjectionRequest(**dict(lane)),
        decision_references=tuple(parsed_references),
    )


def _required_payload_string(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    return value


def _verified_question_node(
    bundle: TaskDecompositionBundle,
    lane: EvidenceLaneProjectionRequest,
) -> dict[str, Any]:
    graph = bundle.question_graph
    if graph.get("graph_id") != lane.research_question_graph_id:
        raise EvidenceAwarePlanCandidateError(
            "QUESTION_SOURCE_MISMATCH: Evidence lane graph differs from the approved "
            "decomposition bundle"
        )
    matches = [
        _object(node, "question node")
        for node in graph.get("nodes", ())
        if isinstance(node, Mapping)
        and node.get("node_id") == lane.research_question_node_id
    ]
    if len(matches) != 1:
        raise EvidenceAwarePlanCandidateError(
            "QUESTION_SOURCE_MISMATCH: exact Evidence question node is absent or duplicated"
        )
    return matches[0]


def _stage_nodes(nodes: list[Any]) -> dict[EvidencePlanStage, dict[str, Any]]:
    result: dict[EvidencePlanStage, dict[str, Any]] = {}
    for item in nodes:
        node = _object(item, "projected Evidence node")
        try:
            stage = EvidencePlanStage(str(node["stage"]))
        except (KeyError, ValueError) as error:
            raise EvidenceAwarePlanCandidateError(
                "CURRENT_EVIDENCE_PROJECTION_INVALID: invalid stage"
            ) from error
        if stage in result:
            raise EvidenceAwarePlanCandidateError(
                "CURRENT_EVIDENCE_PROJECTION_INVALID: duplicate stage"
            )
        result[stage] = node
    if set(result) != set(EvidencePlanStage):
        raise EvidenceAwarePlanCandidateError(
            "CURRENT_EVIDENCE_PROJECTION_INVALID: stage set differs"
        )
    return result


def _verify_projection_envelope(
    projection: Mapping[str, Any],
    lane: EvidenceLaneProjectionRequest,
) -> None:
    authority = _object(projection.get("authority"), "projection authority")
    if (
        projection.get("schema_version") != "0.3.0"
        or projection.get("projection_type") != "READ_ONLY_EVIDENCE_LANE"
        or projection.get("task_id") != lane.task_id
        or projection.get("research_question_graph_id")
        != lane.research_question_graph_id
        or projection.get("research_question_node_id")
        != lane.research_question_node_id
        or projection.get("claim_binding_workflow_id")
        != lane.claim_binding_workflow_id
        or projection.get("claim_binding_id") != lane.claim_binding_id
        or projection.get("claim_id") != lane.claim_id
        or authority.get("projection_persisted") is not False
        or authority.get("can_execute_via_analysis_plan_runtime") is not False
        or authority.get("can_materialize_work_node_completion") is not False
    ):
        raise EvidenceAwarePlanCandidateError(
            "CURRENT_EVIDENCE_PROJECTION_INVALID: projection envelope or authority differs"
        )


def _validate_work_node_identity_collisions(
    identities: Mapping[EvidencePlanStage, Mapping[str, str]],
) -> None:
    short_ids: dict[str, str] = {}
    full_hashes: set[str] = set()
    for identity in identities.values():
        short_id = identity["work_node_id"]
        full_hash = identity["work_node_identity_sha256"]
        previous = short_ids.get(short_id)
        if previous is not None and previous != full_hash:
            raise EvidenceAwarePlanCandidateError(
                "WORK_NODE_ID_COLLISION: one short ID maps to different full identities"
            )
        if full_hash in full_hashes:
            raise EvidenceAwarePlanCandidateError(
                "DUPLICATE_WORK_NODE_IDENTITY: one Plan candidate repeats a WorkNode identity"
            )
        short_ids[short_id] = full_hash
        full_hashes.add(full_hash)


def _derive_work_node_identity(binding: Any) -> dict[str, str]:
    work_unit = _object(binding, "work-unit binding")
    binding_id = work_unit.get("work_unit_binding_id")
    identity_sha256 = work_unit.get("identity_sha256")
    if (
        work_unit.get("identity_ready") is not True
        or not isinstance(binding_id, str)
        or not binding_id
        or not isinstance(identity_sha256, str)
        or not _SHA256_PATTERN.fullmatch(identity_sha256)
    ):
        raise EvidenceAwarePlanCandidateError(
            "WORK_UNIT_IDENTITY_INVALID: ready binding lacks its exact full identity"
        )
    identity = {
        "contract_version": _WORK_NODE_CONTRACT_VERSION,
        "work_node_kind": "EVIDENCE_TERMINAL_IMPORT",
        "work_unit_binding_id": binding_id,
        "work_unit_identity_sha256": identity_sha256,
    }
    work_node_identity_sha256 = _sha256(_canonical_json_bytes(identity))
    return {
        "work_node_id": f"work_{work_node_identity_sha256[:16]}",
        "work_node_identity_sha256": work_node_identity_sha256,
        **identity,
    }


def _work_node_candidate(
    *,
    question_node: Mapping[str, Any],
    projected: Mapping[str, Any],
    descriptor: CapabilityDescriptor,
    work_identity: Mapping[str, str],
    dependency_work_node_ids: list[str],
) -> dict[str, Any]:
    binding = _object(projected.get("work_unit_binding"), "work-unit binding")
    payload = {
        "target_schema_version": _TARGET_PLAN_SCHEMA_VERSION,
        **dict(work_identity),
        "question_node_id": str(question_node["node_id"]),
        "question": str(question_node["question"]),
        "capability_class": descriptor.capability_class,
        "capability_id": descriptor.capability_id,
        "capability_version": descriptor.version,
        "maturity": descriptor.maturity.value,
        "execution_mode": descriptor.execution_mode.value,
        "adapter": descriptor.adapter,
        "workflow": descriptor.workflow,
        "dependencies": dependency_work_node_ids,
        "input_types": list(descriptor.input_types),
        "output_types": list(descriptor.output_types),
        "prerequisites": list(descriptor.prerequisites),
        "validator_ids": list(descriptor.validator_ids),
        "guardrail_ids": list(descriptor.guardrail_ids),
        "network_required": descriptor.network_required,
        "approval_status": "NOT_REVIEWED_V5_CANDIDATE",
        "runtime_status": "NOT_MATERIALIZED",
        "runtime_action": "IMPORT_VERIFIED_EVIDENCE_COMPLETION",
        "analysis_attempt_allowed": False,
        "completion_source_kind": "EVIDENCE_TERMINAL_IMPORT",
        "requires_experimental_approval": (
            descriptor.maturity is CapabilityMaturity.EXPERIMENTAL
        ),
        "source_work_unit_binding": dict(binding),
        "on_success": "RELEASE_DEPENDENTS_AFTER_IMPORT_EVENT_ONLY",
        "on_failure": "STOP_DEPENDENTS",
    }
    payload["work_node_candidate_sha256"] = _sha256(_canonical_json_bytes(payload))
    return payload


def _candidate_edges(nodes: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_stage = {str(node["stage"]): node for node in nodes}
    edges: list[dict[str, Any]] = []
    for stage in EvidencePlanStage:
        previous = _previous_stage(stage)
        if previous is None:
            continue
        source = by_stage[previous.value]
        target = by_stage[stage.value]
        source_candidate = source.get("work_node_candidate")
        target_candidate = target.get("work_node_candidate")
        edges.append(
            {
                "source_stage": previous.value,
                "target_stage": stage.value,
                "source_work_node_id": (
                    source_candidate["work_node_id"]
                    if isinstance(source_candidate, Mapping)
                    else None
                ),
                "target_work_node_id": (
                    target_candidate["work_node_id"]
                    if isinstance(target_candidate, Mapping)
                    else None
                ),
                "relation": "DEPENDS_ON",
                "identity_status": (
                    "RESOLVED"
                    if isinstance(source_candidate, Mapping)
                    and isinstance(target_candidate, Mapping)
                        else "UNRESOLVED"
                ),
                "source_chain_status": (
                    "SOURCE_CHAIN_READY"
                    if source["completion_source_chain_ready"] is True
                    else "UPSTREAM_SOURCE_NOT_READY"
                ),
            }
        )
    return edges


def _source_question_binding(
    bundle: TaskDecompositionBundle,
    question_node: Mapping[str, Any],
) -> dict[str, Any]:
    graph_binding = _object(
        bundle.manifest.get("research_question_graph"),
        "decomposition graph binding",
    )
    review_binding = _object(
        bundle.manifest.get("scientific_review"),
        "decomposition review binding",
    )
    review_status = str(bundle.scientific_review.get("status"))
    if review_status != "APPROVED":
        raise EvidenceAwarePlanCandidateError(
            "QUESTION_SOURCE_NOT_APPROVED: decomposition review is not current-approved"
        )
    return {
        "decomposition_bundle_id": bundle.decomposition_bundle_id,
        "decomposition_bundle_manifest_artifact": dict(bundle.manifest_artifact),
        "research_question_graph_id": str(bundle.question_graph["graph_id"]),
        "research_question_graph_artifact": dict(
            _object(graph_binding.get("artifact"), "question graph artifact")
        ),
        "research_question_node_id": str(question_node["node_id"]),
        "research_question_node_sha256": _sha256(
            _canonical_json_bytes(dict(question_node))
        ),
        "scientific_review_id": str(bundle.scientific_review["review_id"]),
        "scientific_review_artifact": dict(
            _object(review_binding.get("artifact"), "scientific review artifact")
        ),
        "scientific_review_status": review_status,
        "question_source_verified": True,
    }


def _registry_binding(
    registry: CapabilityRegistry,
    descriptors: Mapping[EvidencePlanStage, CapabilityDescriptor],
) -> dict[str, Any]:
    snapshots = [
        _descriptor_snapshot(descriptors[stage]) for stage in EvidencePlanStage
    ]
    return {
        "registry_version": registry.registry_version,
        "capability_registry_sha256": registry.registry_sha256,
        "selection_policy_registry_sha256": (
            registry.selection_policy_registry_sha256
        ),
        "playbook_registry_sha256": registry.playbook_registry_sha256,
        "selected_capability_descriptors_sha256": _sha256(
            _canonical_json_bytes(snapshots)
        ),
        "selected_capabilities": snapshots,
    }


def _descriptor_snapshot(descriptor: CapabilityDescriptor) -> dict[str, Any]:
    payload = asdict(descriptor)
    for key in ("maturity", "distribution_mode", "execution_mode"):
        payload[key] = payload[key].value
    for key, value in tuple(payload.items()):
        if isinstance(value, tuple):
            payload[key] = list(value)
    return payload


def _exact_descriptor(
    registry: CapabilityRegistry,
    *,
    capability_id: str,
    capability_version: str,
) -> CapabilityDescriptor:
    matches = tuple(
        descriptor
        for descriptor in registry.capabilities()
        if descriptor.capability_id == capability_id
        and descriptor.version == capability_version
    )
    if len(matches) != 1:
        raise EvidenceAwarePlanCandidateError(
            "CURRENT_REGISTRY_MISMATCH: exact Evidence Capability is absent or duplicated"
        )
    return matches[0]


def _verify_projected_descriptor(
    projected: Mapping[str, Any],
    descriptor: CapabilityDescriptor,
) -> None:
    if (
        projected.get("capability_id") != descriptor.capability_id
        or projected.get("capability_version") != descriptor.version
        or projected.get("maturity") != descriptor.maturity.value
        or projected.get("adapter") != descriptor.adapter
        or list(projected.get("validator_ids", ())) != list(descriptor.validator_ids)
        or list(projected.get("guardrail_ids", ())) != list(descriptor.guardrail_ids)
    ):
        raise EvidenceAwarePlanCandidateError(
            "CURRENT_REGISTRY_MISMATCH: projection descriptor differs from Registry"
        )


def _candidate_authority(status: str) -> dict[str, bool]:
    return {
        "candidate_persisted": False,
        "plan_scientific_review_gate_implemented": True,
        "can_request_plan_scientific_review": (
            status == "READY_FOR_PLAN_SCIENTIFIC_REVIEW"
        ),
        "can_persist_plan": False,
        "can_execute": False,
        "can_create_analysis_attempt": False,
        "can_materialize_work_node_completion": False,
        "can_append_work_node_event": False,
        "can_release_dependents": False,
        "releases_dependents": False,
        "can_write_research_task_completion": False,
        "can_start_coordinator": False,
        "scientific_claim_truth_assessed": False,
    }


def _next_stage(nodes: list[Mapping[str, Any]]) -> str:
    for node in nodes:
        status = str(node["candidate_status"])
        if status == EvidenceAwareNodeCandidateStatus.WORK_UNIT_IDENTITY_NOT_READY:
            return "ESTABLISH_EXACT_WORK_UNIT_IDENTITY"
        if (
            status
            == EvidenceAwareNodeCandidateStatus.DEPENDENCY_COMPLETION_SOURCE_NOT_READY
        ):
            return "ESTABLISH_CURRENT_EVIDENCE_SOURCE_PROVENANCE"
        if status == EvidenceAwareNodeCandidateStatus.COMPLETION_SOURCE_NOT_READY:
            return "ESTABLISH_CURRENT_EVIDENCE_SOURCE_PROVENANCE"
        if status == EvidenceAwareNodeCandidateStatus.RESEARCHER_DECISION_REQUIRED:
            return "REQUEST_EXACT_RESEARCHER_DECISION"
        if status == EvidenceAwareNodeCandidateStatus.RESEARCHER_DECISION_REJECTED:
            return "REBUILD_CURRENT_CHECK_AND_REQUEST_NEW_DECISION"
        if status == EvidenceAwareNodeCandidateStatus.CAPABILITY_NOT_PLAN_ELIGIBLE:
            return "REVIEW_CURRENT_CAPABILITY_REGISTRY"
    return "BLOCKED"


def _previous_stage(stage: EvidencePlanStage) -> EvidencePlanStage | None:
    stages = tuple(EvidencePlanStage)
    index = stages.index(stage)
    return stages[index - 1] if index else None


def _object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise EvidenceAwarePlanCandidateError(f"Invalid {label} object")
    return dict(value)


def _canonical_lane_request(
    lane: EvidenceLaneProjectionRequest,
) -> dict[str, Any]:
    payload = asdict(lane)
    normalized_claim = " ".join((lane.target_claim or "").split())
    payload["target_claim"] = normalized_claim or None
    return payload


def _load_output_validator(path: Path) -> Draft202012Validator:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(payload)
        return Draft202012Validator(payload, format_checker=FormatChecker())
    except (OSError, json.JSONDecodeError, SchemaError) as error:
        raise EvidenceAwarePlanCandidateError(
            "CANDIDATE_SCHEMA_NOT_READY: output Schema is missing or invalid"
        ) from error


def _ordered_unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()
