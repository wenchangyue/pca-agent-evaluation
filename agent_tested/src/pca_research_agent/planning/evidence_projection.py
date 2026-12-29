"""Read-only projection of one verified PubMed evidence lane into five plan stages.

The Evidence stores and their append-only RunEvents remain authoritative.  This
module does not persist a ResearchPlanGraph, create WorkNode events, or authorize
execution.  It only exposes a dependency-shaped view for the planning layer.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from pca_research_agent.capabilities.registry import CapabilityRegistry
from pca_research_agent.evidence.artifacts import EvidenceArtifactStore
from pca_research_agent.evidence.citation_models import CitationVerificationStatus
from pca_research_agent.evidence.claim_direction import ClaimDirectionWorkflowStore
from pca_research_agent.evidence.claim_direction_models import (
    ClaimDirectionContext,
    ClaimDirectionManifest,
    ClaimDirectionStatus,
)
from pca_research_agent.evidence.evidence_appraisal import EvidenceAppraisalWorkflowStore
from pca_research_agent.evidence.evidence_appraisal_models import (
    EvidenceAppraisalManifest,
    EvidenceAppraisalStatus,
)
from pca_research_agent.evidence.explicit_claim import (
    ExplicitClaimBindingStore,
    load_approved_explicit_claim,
)
from pca_research_agent.evidence.models import (
    EvidenceExecutionProvenance,
    EvidenceManifestStatus,
)
from pca_research_agent.evidence.provenance import (
    current_capability_matches_provenance,
)
from pca_research_agent.evidence.query_semantics import (
    QuerySemanticValidationError,
    query_semantic_failure_code,
    require_prospective_query_semantic_pass,
)
from pca_research_agent.evidence.relevance import RelevanceWorkflowStore
from pca_research_agent.evidence.relevance_models import (
    RelevanceScreeningManifest,
    RelevanceWorkflowStatus,
)
from pca_research_agent.runtime.events import (
    RunEvent,
    RunEventOutcome,
    RunEventStore,
    RunStage,
)

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_EVIDENCE_ID_PATTERN = re.compile(r"^evidence_[0-9a-f]{16}$")
_CITATION_ID_PATTERN = re.compile(r"^citation_[0-9a-f]{16}$")
_RELEVANCE_WORKFLOW_PATTERN = re.compile(r"^relevance_[0-9a-f]{16}$")
_RELEVANCE_RESULT_PATTERN = re.compile(r"^screening_[0-9a-f]{16}$")
_CLAIM_BINDING_WORKFLOW_PATTERN = re.compile(r"^claim_binding_[0-9a-f]{16}$")
_CLAIM_BINDING_RESULT_PATTERN = re.compile(r"^claim_binding_result_[0-9a-f]{16}$")
_DIRECTION_WORKFLOW_PATTERN = re.compile(r"^direction_[0-9a-f]{16}$")
_DIRECTION_RESULT_PATTERN = re.compile(r"^direction_screening_[0-9a-f]{16}$")
_APPRAISAL_WORKFLOW_PATTERN = re.compile(r"^appraisal_[0-9a-f]{16}$")
_APPRAISAL_RESULT_PATTERN = re.compile(r"^appraisal_result_[0-9a-f]{16}$")
_CLAIM_ID_PATTERN = re.compile(r"^claim_[0-9a-f]{16}$")


class EvidencePlanProjectionError(RuntimeError):
    """Raised when an evidence lane cannot be projected without guessing."""


class EvidencePlanStage(StrEnum):
    SEARCH = "EVIDENCE_SEARCH"
    CITATION = "CITATION_VERIFICATION"
    RELEVANCE = "RELEVANCE_SCREENING"
    CLAIM_DIRECTION = "CLAIM_DIRECTION_SCREENING"
    APPRAISAL_READINESS = "APPRAISAL_READINESS"


class EvidencePlanNodeStatus(StrEnum):
    WAITING_FOR_UPSTREAM = "WAITING_FOR_UPSTREAM"
    READY = "READY"
    WAITING_FOR_MODEL_PROPOSAL = "WAITING_FOR_MODEL_PROPOSAL"
    WAITING_FOR_INDEPENDENT_REVIEW = "WAITING_FOR_INDEPENDENT_REVIEW"
    WAITING_FOR_EXPLICIT_CLAIM = "WAITING_FOR_EXPLICIT_CLAIM"
    RECOVERY_REQUIRED = "RECOVERY_REQUIRED"
    COMPLETED = "COMPLETED"
    COMPLETED_NO_ELIGIBLE_OUTPUT = "COMPLETED_NO_ELIGIBLE_OUTPUT"
    BLOCKED = "BLOCKED"


class EvidenceWorkUnitScope(StrEnum):
    QUESTION_SHARED = "QUESTION_SHARED"
    EXPLICIT_CLAIM = "EXPLICIT_CLAIM"


class EvidenceWorkUnitBindingStatus(StrEnum):
    READY = "READY"
    WAITING_FOR_EXPLICIT_CLAIM = "WAITING_FOR_EXPLICIT_CLAIM"
    LEGACY_UNBOUND = "LEGACY_UNBOUND"


class EvidenceCompletionImportCandidateStatus(StrEnum):
    READY_FOR_DETERMINISTIC_CHECK = "READY_FOR_DETERMINISTIC_CHECK"
    NOT_TERMINAL = "NOT_TERMINAL"
    TERMINAL_NOT_IMPORTABLE = "TERMINAL_NOT_IMPORTABLE"
    IDENTITY_NOT_READY = "IDENTITY_NOT_READY"
    SOURCE_PROVENANCE_NOT_READY = "SOURCE_PROVENANCE_NOT_READY"


class EvidenceTerminalSourceKind(StrEnum):
    IMMUTABLE_ARTIFACT_BUNDLE = "IMMUTABLE_ARTIFACT_BUNDLE"
    HASH_CHAINED_WORKFLOW_TERMINAL = "HASH_CHAINED_WORKFLOW_TERMINAL"


class EvidenceTerminalDisposition(StrEnum):
    IMPORTABLE_SUCCESS = "IMPORTABLE_SUCCESS"
    COMPLETED_NO_ELIGIBLE_OUTPUT = "COMPLETED_NO_ELIGIBLE_OUTPUT"
    BLOCKED = "BLOCKED"


@dataclass(frozen=True, slots=True)
class EvidenceLaneProjectionRequest:
    """Exact existing identities for one search-to-claim evidence branch."""

    task_id: str
    research_question_graph_id: str
    research_question_node_id: str
    evidence_manifest_id: str | None = None
    citation_verification_id: str | None = None
    relevance_workflow_id: str | None = None
    relevance_screening_id: str | None = None
    claim_binding_workflow_id: str | None = None
    claim_binding_id: str | None = None
    claim_id: str | None = None
    target_claim: str | None = None
    direction_workflow_id: str | None = None
    direction_screening_id: str | None = None
    appraisal_workflow_id: str | None = None
    appraisal_id: str | None = None

    def __post_init__(self) -> None:
        if (
            not _TASK_ID_PATTERN.fullmatch(self.task_id)
            or self.task_id in {".", ".."}
            or ".." in self.task_id
        ):
            raise ValueError("Invalid evidence-lane task_id")
        if not self.research_question_graph_id.strip():
            raise ValueError("research_question_graph_id must not be empty")
        if not self.research_question_node_id.strip():
            raise ValueError("research_question_node_id must not be empty")
        identity_patterns = (
            (self.evidence_manifest_id, _EVIDENCE_ID_PATTERN, "evidence_manifest_id"),
            (
                self.citation_verification_id,
                _CITATION_ID_PATTERN,
                "citation_verification_id",
            ),
            (
                self.relevance_workflow_id,
                _RELEVANCE_WORKFLOW_PATTERN,
                "relevance_workflow_id",
            ),
            (
                self.relevance_screening_id,
                _RELEVANCE_RESULT_PATTERN,
                "relevance_screening_id",
            ),
            (
                self.claim_binding_workflow_id,
                _CLAIM_BINDING_WORKFLOW_PATTERN,
                "claim_binding_workflow_id",
            ),
            (
                self.claim_binding_id,
                _CLAIM_BINDING_RESULT_PATTERN,
                "claim_binding_id",
            ),
            (self.claim_id, _CLAIM_ID_PATTERN, "claim_id"),
            (
                self.direction_workflow_id,
                _DIRECTION_WORKFLOW_PATTERN,
                "direction_workflow_id",
            ),
            (
                self.direction_screening_id,
                _DIRECTION_RESULT_PATTERN,
                "direction_screening_id",
            ),
            (
                self.appraisal_workflow_id,
                _APPRAISAL_WORKFLOW_PATTERN,
                "appraisal_workflow_id",
            ),
            (self.appraisal_id, _APPRAISAL_RESULT_PATTERN, "appraisal_id"),
        )
        for identity, pattern, label in identity_patterns:
            if identity is not None and not pattern.fullmatch(identity):
                raise ValueError(f"Invalid {label}")
        for workflow_id, result_id, label in (
            (
                self.relevance_workflow_id,
                self.relevance_screening_id,
                "relevance",
            ),
            (
                self.direction_workflow_id,
                self.direction_screening_id,
                "claim-direction",
            ),
            (self.appraisal_workflow_id, self.appraisal_id, "appraisal"),
        ):
            if result_id is not None and workflow_id is None:
                raise ValueError(f"{label} result requires its workflow identity")
        if self.claim_binding_id is not None and self.claim_binding_workflow_id is None:
            raise ValueError("claim-binding result requires its workflow identity")
        supplied = (
            self.evidence_manifest_id,
            self.citation_verification_id,
            self.relevance_workflow_id,
            self.direction_workflow_id,
            self.appraisal_workflow_id,
        )
        seen_gap = False
        for identity in supplied:
            if identity is None:
                seen_gap = True
            elif seen_gap:
                raise ValueError("Evidence-lane identities must form a contiguous prefix")
        normalized_claim = _normalized_claim(self.target_claim)
        if bool(self.claim_id) != bool(normalized_claim):
            raise ValueError("claim_id and target_claim must be supplied together")
        if len(normalized_claim) > 2_000:
            raise ValueError("target_claim exceeds 2,000 characters")
        if self.direction_workflow_id is not None and self.claim_id is None:
            raise ValueError("Claim-direction identity requires an explicit claim binding")
        if (
            self.direction_workflow_id is not None
            and self.claim_binding_workflow_id is not None
            and self.claim_binding_id is None
        ):
            raise ValueError("Bound claim-direction identity requires the claim-binding terminal")
        if (
            self.claim_id is not None
            and self.claim_binding_id is None
            and self.direction_workflow_id is None
        ):
            raise ValueError("A new explicit claim requires an exact reviewed claim binding")
        if self.relevance_workflow_id is not None and self.citation_verification_id is None:
            raise ValueError("Relevance workflow requires exact citation verification")
        if self.direction_workflow_id is not None and self.relevance_screening_id is None:
            raise ValueError("Claim-direction workflow requires relevance terminal identity")
        if self.appraisal_workflow_id is not None and self.direction_screening_id is None:
            raise ValueError("Appraisal workflow requires claim-direction terminal identity")
        if self.claim_binding_workflow_id is not None and self.relevance_screening_id is None:
            raise ValueError("Claim-binding workflow requires relevance terminal identity")


@dataclass(frozen=True, slots=True)
class EvidenceWorkUnitBinding:
    """Deterministic, non-authoritative identity input for one future WorkNode."""

    schema_version: str
    work_unit_binding_id: str | None
    identity_sha256: str | None
    binding_status: EvidenceWorkUnitBindingStatus
    scope_kind: EvidenceWorkUnitScope
    task_id: str
    research_question_graph_id: str
    research_question_node_id: str
    stage: EvidencePlanStage
    capability_id: str
    capability_version: str
    claim_binding_workflow_id: str | None
    claim_binding_id: str | None
    claim_id: str | None
    identity_ready: bool
    can_materialize_work_node: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["binding_status"] = self.binding_status.value
        payload["scope_kind"] = self.scope_kind.value
        payload["stage"] = self.stage.value
        return payload


@dataclass(frozen=True, slots=True)
class EvidenceTerminalSource:
    """Exact, independently verified Evidence terminal proposed for import."""

    source_kind: EvidenceTerminalSourceKind
    stage: EvidencePlanStage
    source_workflow_id: str | None
    source_result_id: str
    terminal_manifest: dict[str, Any]
    terminal_event_id: str | None
    terminal_event_payload_sha256: str | None
    terminal_status: str
    eligible_output_count: int
    disposition: EvidenceTerminalDisposition
    question_binding_verified: bool
    capability_provenance_verified: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["source_kind"] = self.source_kind.value
        payload["stage"] = self.stage.value
        payload["disposition"] = self.disposition.value
        return payload


@dataclass(frozen=True, slots=True)
class EvidenceCompletionImportCandidate:
    """Read-only proposal to map one Evidence terminal to a future completion."""

    schema_version: str
    completion_import_candidate_id: str | None
    candidate_sha256: str | None
    candidate_status: EvidenceCompletionImportCandidateStatus
    reason_code: str
    task_id: str
    research_question_graph_id: str
    research_question_node_id: str
    stage: EvidencePlanStage
    capability_id: str
    capability_version: str
    work_unit_binding_id: str | None
    work_unit_identity_sha256: str | None
    identity_ready: bool
    evidence_node_status: EvidencePlanNodeStatus
    source_terminal: EvidenceTerminalSource | None
    candidate_ready: bool
    can_run_deterministic_check: bool
    deterministic_check_completed: bool = False
    can_request_researcher_decision: bool = False
    researcher_decision_status: str = "NOT_REQUESTED"
    can_materialize_work_node_completion: bool = False
    work_node_completion_materialized: bool = False
    releases_dependents: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["candidate_status"] = self.candidate_status.value
        payload["stage"] = self.stage.value
        payload["evidence_node_status"] = self.evidence_node_status.value
        payload["source_terminal"] = (
            self.source_terminal.to_dict() if self.source_terminal is not None else None
        )
        return payload


@dataclass(frozen=True, slots=True)
class EvidencePlanProjectedNode:
    projection_node_id: str
    stage: EvidencePlanStage
    capability_id: str
    capability_version: str
    maturity: str
    adapter: str | None
    approval_status: str
    validator_ids: tuple[str, ...]
    guardrail_ids: tuple[str, ...]
    dependencies: tuple[str, ...]
    status: EvidencePlanNodeStatus
    next_action: str
    authoritative_source: dict[str, Any] | None
    work_unit_binding: EvidenceWorkUnitBinding
    completion_import_candidate: EvidenceCompletionImportCandidate
    last_event_id: str | None = None
    last_error_code: str | None = None
    can_execute_via_analysis_plan_runtime: bool = False
    work_node_completion_materialized: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["stage"] = self.stage.value
        payload["status"] = self.status.value
        payload["work_unit_binding"] = self.work_unit_binding.to_dict()
        payload["completion_import_candidate"] = self.completion_import_candidate.to_dict()
        return payload


class EvidenceLaneProjector:
    """Deep-verify existing Evidence state and expose a non-authoritative DAG view."""

    _STAGES = (
        (
            EvidencePlanStage.SEARCH,
            "pca.evidence.pubmed_search",
            "0.2.0",
        ),
        (
            EvidencePlanStage.CITATION,
            "pca.evidence.pubmed_citation_verification",
            "0.1.0",
        ),
        (
            EvidencePlanStage.RELEVANCE,
            "pca.evidence.pubmed_relevance_screening",
            "0.1.0",
        ),
        (
            EvidencePlanStage.CLAIM_DIRECTION,
            "pca.evidence.pubmed_claim_direction_screening",
            "0.1.0",
        ),
        (
            EvidencePlanStage.APPRAISAL_READINESS,
            "pca.evidence.pubmed_evidence_appraisal_readiness",
            "0.1.0",
        ),
    )

    def __init__(
        self,
        runs_root: Path,
        *,
        capability_registry: CapabilityRegistry | None = None,
    ) -> None:
        self._root = runs_root.expanduser().resolve()
        self._capability_registry = capability_registry or CapabilityRegistry()
        self._descriptors = {
            stage: self._exact_descriptor(capability_id, capability_version)
            for stage, capability_id, capability_version in self._STAGES
        }
        self._evidence = EvidenceArtifactStore(
            self._root,
            capability_registry=self._capability_registry,
        )
        self._relevance = RelevanceWorkflowStore(self._root)
        self._claim_binding = ExplicitClaimBindingStore(self._root)
        self._direction = ClaimDirectionWorkflowStore(self._root)
        self._appraisal = EvidenceAppraisalWorkflowStore(self._root)
        self._events = RunEventStore(self._root)

    def project(self, request: EvidenceLaneProjectionRequest) -> dict[str, Any]:
        node_ids = {stage: _projection_node_id(request, stage) for stage, _, _ in self._STAGES}
        nodes: list[EvidencePlanProjectedNode] = []

        search_status, search_action, search_source = self._search(request)
        nodes.append(
            self._node(
                request,
                node_ids,
                EvidencePlanStage.SEARCH,
                search_status,
                search_action,
                search_source,
            )
        )

        citation_status, citation_action, citation_source = self._citation(
            request,
            upstream_status=search_status,
        )
        nodes.append(
            self._node(
                request,
                node_ids,
                EvidencePlanStage.CITATION,
                citation_status,
                citation_action,
                citation_source,
            )
        )

        relevance = self._screening_stage(
            request=request,
            stage=EvidencePlanStage.RELEVANCE,
            upstream_status=citation_status,
            workflow_id=request.relevance_workflow_id,
            result_id=request.relevance_screening_id,
        )
        nodes.append(self._node(request, node_ids, EvidencePlanStage.RELEVANCE, *relevance))

        direction = self._claim_direction_stage(
            request=request,
            upstream_status=relevance[0],
        )
        nodes.append(self._node(request, node_ids, EvidencePlanStage.CLAIM_DIRECTION, *direction))

        appraisal = self._screening_stage(
            request=request,
            stage=EvidencePlanStage.APPRAISAL_READINESS,
            upstream_status=direction[0],
            workflow_id=request.appraisal_workflow_id,
            result_id=request.appraisal_id,
        )
        nodes.append(
            self._node(request, node_ids, EvidencePlanStage.APPRAISAL_READINESS, *appraisal)
        )

        _validate_work_unit_binding_collisions(nodes)
        _validate_completion_import_candidate_collisions(nodes)
        overall_status, next_action = _overall_status(nodes)
        ready_binding_count = sum(node.work_unit_binding.identity_ready for node in nodes)
        ready_candidate_count = sum(
            node.completion_import_candidate.candidate_ready for node in nodes
        )
        return {
            "schema_version": "0.3.0",
            "projection_type": "READ_ONLY_EVIDENCE_LANE",
            "task_id": request.task_id,
            "research_question_graph_id": request.research_question_graph_id,
            "research_question_node_id": request.research_question_node_id,
            "claim_binding_workflow_id": request.claim_binding_workflow_id,
            "claim_binding_id": request.claim_binding_id,
            "claim_id": request.claim_id,
            "target_claim": _normalized_claim(request.target_claim) or None,
            "status": overall_status,
            "next_action": next_action,
            "nodes": [node.to_dict() for node in nodes],
            "edges": [
                {
                    "source": node.dependencies[0],
                    "target": node.projection_node_id,
                    "relation": "DEPENDS_ON",
                }
                for node in nodes
                if node.dependencies
            ],
            "work_unit_identity_contract": {
                "schema_version": "0.1.0",
                "status": "READY" if ready_binding_count == len(nodes) else "PARTIAL",
                "status_semantics": "IDENTITY_INPUT_COMPLETENESS_ONLY",
                "ready_binding_count": ready_binding_count,
                "unresolved_binding_count": len(nodes) - ready_binding_count,
                "can_materialize_work_nodes": False,
                "does_not_authorize": [
                    "CAPABILITY_APPROVAL",
                    "WORK_NODE_EXECUTION",
                    "EVIDENCE_TERMINAL_COMPLETION",
                    "WORK_NODE_COMPLETION_IMPORT",
                    "SCIENTIFIC_CLAIM_TRUTH",
                ],
            },
            "completion_import_contract": {
                "schema_version": "0.1.0",
                "status": "READY" if ready_candidate_count == len(nodes) else "PARTIAL",
                "status_semantics": "READ_ONLY_IMPORT_CANDIDACY_ONLY",
                "ready_candidate_count": ready_candidate_count,
                "unresolved_candidate_count": len(nodes) - ready_candidate_count,
                "deterministic_check_completed": False,
                "researcher_decision_status": "NOT_REQUESTED",
                "can_materialize_work_node_completions": False,
                "does_not_authorize": [
                    "WORK_NODE_CREATION",
                    "WORK_NODE_EXECUTION",
                    "WORK_NODE_COMPLETION_WRITE",
                    "DEPENDENT_RELEASE",
                    "SCIENTIFIC_CLAIM_TRUTH",
                ],
            },
            "authority": {
                "source_of_truth": "EXISTING_EVIDENCE_STORES_AND_RUN_EVENTS",
                "projection_persisted": False,
                "can_execute_via_analysis_plan_runtime": False,
                "can_materialize_work_node_completion": False,
                "can_enter_claim_ledger": False,
            },
            "instructions": (
                "Use next_action to resume the exact Evidence workflow. Identity READY "
                "means only that future WorkNode identity inputs are complete; it does "
                "not approve execution. A READY_FOR_DETERMINISTIC_CHECK completion-import "
                "candidate only binds an independently verified Evidence terminal; it is "
                "not a WorkNode completion. Do not write completion or release dependents "
                "until deterministic and researcher gates exist."
            ),
        }

    def _search(
        self,
        request: EvidenceLaneProjectionRequest,
    ) -> tuple[EvidencePlanNodeStatus, str, dict[str, Any] | None]:
        if request.evidence_manifest_id is None:
            return (
                EvidencePlanNodeStatus.READY,
                "COMPILE_AND_RUN_EVIDENCE_SEARCH",
                None,
            )
        manifest = self._evidence.load_evidence_manifest(
            task_id=request.task_id,
            manifest_id=request.evidence_manifest_id,
        )
        source = {
            "manifest_id": manifest.manifest_id,
            "status": manifest.status.value,
            "returned_count": manifest.returned_count,
            "artifact_index_relative_path": manifest.artifact_index_relative_path,
        }
        if manifest.status is not EvidenceManifestStatus.COMPLETE:
            return EvidencePlanNodeStatus.BLOCKED, "REPAIR_EVIDENCE_SEARCH", source
        if not manifest.records:
            return (
                EvidencePlanNodeStatus.COMPLETED_NO_ELIGIBLE_OUTPUT,
                "REVIEW_EMPTY_EVIDENCE_SEARCH",
                source,
            )
        return EvidencePlanNodeStatus.COMPLETED, "NONE", source

    def _claim_direction_stage(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        upstream_status: EvidencePlanNodeStatus,
    ) -> tuple[
        EvidencePlanNodeStatus,
        str,
        dict[str, Any] | None,
        str | None,
        str | None,
    ]:
        if request.direction_workflow_id is not None:
            return self._screening_stage(
                request=request,
                stage=EvidencePlanStage.CLAIM_DIRECTION,
                upstream_status=upstream_status,
                workflow_id=request.direction_workflow_id,
                result_id=request.direction_screening_id,
            )
        if upstream_status is not EvidencePlanNodeStatus.COMPLETED:
            return (
                EvidencePlanNodeStatus.WAITING_FOR_UPSTREAM,
                "WAIT_FOR_RELEVANCE_SCREENING",
                None,
                None,
                None,
            )
        workflow_id = request.claim_binding_workflow_id
        if workflow_id is None:
            return (
                EvidencePlanNodeStatus.WAITING_FOR_EXPLICIT_CLAIM,
                "PROPOSE_AND_REVIEW_EXPLICIT_CLAIM",
                None,
                None,
                None,
            )
        if request.claim_binding_id is None:
            state = self._events.state(
                task_id=request.task_id,
                workflow_id=workflow_id,
            )
            events = self._events.events(
                task_id=request.task_id,
                workflow_id=workflow_id,
            )
            if state.event_count == 0:
                raise EvidencePlanProjectionError(
                    "Explicit-claim workflow identity has no persisted events"
                )
            status, action = _claim_binding_in_flight_status(state.current_stage)
            last = events[-1] if events else None
            return (
                status,
                action,
                {
                    "workflow_id": workflow_id,
                    "current_stage": (
                        state.current_stage.value if state.current_stage is not None else None
                    ),
                    "event_count": state.event_count,
                    "event_log_relative_path": state.event_log_relative_path,
                },
                state.last_event_id,
                last.error_code if last is not None else None,
            )
        manifest = self._claim_binding.load_manifest(
            task_id=request.task_id,
            workflow_id=workflow_id,
            claim_binding_id=request.claim_binding_id,
        )
        manifest_path = (
            self._root
            / request.task_id
            / "workflows"
            / workflow_id
            / "final"
            / request.claim_binding_id
            / "explicit_claim_binding_manifest.json"
        )
        terminal = self._verify_terminal_event(
            task_id=request.task_id,
            workflow_id=workflow_id,
            manifest_path=manifest_path,
            approved=manifest["status"] == "APPROVED",
        )
        source = {
            "workflow_id": workflow_id,
            "claim_binding_id": request.claim_binding_id,
            "status": manifest["status"],
            "approved_claim_count": manifest["approved_claim_count"],
            "manifest_relative_path": manifest_path.relative_to(self._root).as_posix(),
        }
        if manifest["status"] != "APPROVED":
            return (
                EvidencePlanNodeStatus.BLOCKED,
                "RESOLVE_EXPLICIT_CLAIM_FORMULATION",
                source,
                terminal.event_id,
                None,
            )
        if request.claim_id is None:
            return (
                EvidencePlanNodeStatus.WAITING_FOR_EXPLICIT_CLAIM,
                "SELECT_APPROVED_EXPLICIT_CLAIM",
                source,
                terminal.event_id,
                None,
            )
        binding_manifest, claim, reference = load_approved_explicit_claim(
            self._root,
            task_id=request.task_id,
            claim_binding_workflow_id=workflow_id,
            claim_binding_id=request.claim_binding_id,
            claim_id=request.claim_id,
        )
        expected_binding_lineage = (
            request.relevance_workflow_id,
            request.relevance_screening_id,
            request.research_question_graph_id,
            request.research_question_node_id,
        )
        observed_binding_lineage = (
            binding_manifest["source_relevance_workflow_id"],
            binding_manifest["source_screening_id"],
            binding_manifest["research_question_graph_id"],
            binding_manifest["research_question_node_id"],
        )
        if observed_binding_lineage != expected_binding_lineage:
            raise EvidencePlanProjectionError(
                "Approved explicit claim does not belong to the requested evidence lane"
            )
        if (
            _normalized_claim(str(claim["target_claim"])) != _normalized_claim(request.target_claim)
            or reference.sha256
            != hashlib.sha256(self._verified_manifest_bytes(manifest_path)).hexdigest()
        ):
            raise EvidencePlanProjectionError(
                "Requested claim differs from its approved explicit-claim binding"
            )
        source.update(
            {
                "claim_id": claim["claim_id"],
                "target_claim": claim["target_claim"],
                "truth_status": claim["truth_status"],
            }
        )
        return (
            EvidencePlanNodeStatus.READY,
            "PREPARE_CLAIM_DIRECTION_SCREENING",
            source,
            terminal.event_id,
            None,
        )

    def _citation(
        self,
        request: EvidenceLaneProjectionRequest,
        *,
        upstream_status: EvidencePlanNodeStatus,
    ) -> tuple[EvidencePlanNodeStatus, str, dict[str, Any] | None]:
        if request.citation_verification_id is None:
            if upstream_status is EvidencePlanNodeStatus.COMPLETED:
                return EvidencePlanNodeStatus.READY, "RUN_CITATION_VERIFICATION", None
            return EvidencePlanNodeStatus.WAITING_FOR_UPSTREAM, "WAIT_FOR_EVIDENCE_SEARCH", None
        if request.evidence_manifest_id is None:
            raise EvidencePlanProjectionError(
                "Citation verification lacks an exact evidence manifest"
            )
        manifest = self._evidence.load_citation_manifest(
            task_id=request.task_id,
            evidence_manifest_id=request.evidence_manifest_id,
            verification_id=request.citation_verification_id,
        )
        source = {
            "verification_id": manifest.verification_id,
            "evidence_manifest_id": manifest.evidence_manifest_id,
            "status": manifest.status.value,
            "verified_count": manifest.verified_count,
            "artifact_index_relative_path": manifest.artifact_index_relative_path,
        }
        if upstream_status is not EvidencePlanNodeStatus.COMPLETED:
            return EvidencePlanNodeStatus.BLOCKED, "RESOLVE_EVIDENCE_SEARCH", source
        evidence = self._evidence.load_evidence_manifest(
            task_id=request.task_id,
            manifest_id=request.evidence_manifest_id,
        )
        if evidence.schema_version == "3.0.0":
            try:
                proof = require_prospective_query_semantic_pass(
                    runs_root=self._root,
                    search=evidence,
                )
            except QuerySemanticValidationError as error:
                source["query_semantic_status"] = "UNAVAILABLE"
                source["query_semantic_reason_code"] = (
                    query_semantic_failure_code(error)
                )
                return (
                    EvidencePlanNodeStatus.BLOCKED,
                    "RESOLVE_QUERY_SEMANTIC_VALIDATION",
                    source,
                )
            source.update(
                {
                    "query_semantic_status": proof.report.status.value,
                    "query_semantic_validation_id": proof.report.validation_id,
                    "query_semantic_report_artifact": {
                        "relative_path": proof.report_artifact["relative_path"],
                        "sha256": proof.report_artifact["sha256"],
                    },
                }
            )
        if (
            manifest.status is CitationVerificationStatus.VERIFIED
            and manifest.can_proceed_to_relevance_screening
            and manifest.verified_count > 0
        ):
            return EvidencePlanNodeStatus.COMPLETED, "NONE", source
        return EvidencePlanNodeStatus.BLOCKED, "RESOLVE_CITATION_VERIFICATION", source

    def _screening_stage(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        upstream_status: EvidencePlanNodeStatus,
        workflow_id: str | None,
        result_id: str | None,
    ) -> tuple[
        EvidencePlanNodeStatus,
        str,
        dict[str, Any] | None,
        str | None,
        str | None,
    ]:
        if workflow_id is None:
            if upstream_status is not EvidencePlanNodeStatus.COMPLETED:
                return (
                    EvidencePlanNodeStatus.WAITING_FOR_UPSTREAM,
                    f"WAIT_FOR_{_previous_stage(stage).value}",
                    None,
                    None,
                    None,
                )
            if stage is EvidencePlanStage.CLAIM_DIRECTION and request.claim_id is None:
                return (
                    EvidencePlanNodeStatus.WAITING_FOR_EXPLICIT_CLAIM,
                    "PROPOSE_AND_REVIEW_EXPLICIT_CLAIM",
                    None,
                    None,
                    None,
                )
            return EvidencePlanNodeStatus.READY, _prepare_action(stage), None, None, None

        if upstream_status is not EvidencePlanNodeStatus.COMPLETED:
            raise EvidencePlanProjectionError(
                f"{stage.value} workflow has a non-completed upstream stage"
            )

        if result_id is None:
            state = self._events.state(task_id=request.task_id, workflow_id=workflow_id)
            events = self._events.events(task_id=request.task_id, workflow_id=workflow_id)
            if state.event_count == 0:
                raise EvidencePlanProjectionError(
                    f"{stage.value} workflow identity has no persisted events"
                )
            if stage is EvidencePlanStage.CLAIM_DIRECTION:
                self._verify_inflight_direction_context(request, workflow_id, events)
            status, action = _in_flight_status(stage, state.current_stage)
            last = events[-1] if events else None
            return (
                status,
                action,
                {
                    "workflow_id": workflow_id,
                    "current_stage": (
                        state.current_stage.value if state.current_stage is not None else None
                    ),
                    "event_count": state.event_count,
                    "event_log_relative_path": state.event_log_relative_path,
                },
                state.last_event_id,
                last.error_code if last is not None else None,
            )

        manifest, manifest_path = self._load_terminal_manifest(
            request=request,
            stage=stage,
            workflow_id=workflow_id,
            result_id=result_id,
        )
        terminal_event = self._verify_terminal_event(
            task_id=request.task_id,
            workflow_id=workflow_id,
            manifest_path=manifest_path,
            approved=_manifest_is_approved(manifest),
        )
        if stage is EvidencePlanStage.CLAIM_DIRECTION:
            assert isinstance(manifest, ClaimDirectionManifest)
            self._verify_bound_direction_terminal(request, manifest)
        _verify_manifest_lineage(request, stage, manifest)
        source = _manifest_source(stage, manifest)
        source["manifest_relative_path"] = manifest_path.relative_to(self._root).as_posix()
        if not _manifest_is_approved(manifest):
            return (
                EvidencePlanNodeStatus.BLOCKED,
                _blocked_action(stage),
                source,
                terminal_event.event_id,
                None,
            )
        if not _manifest_has_eligible_output(stage, manifest):
            return (
                EvidencePlanNodeStatus.COMPLETED_NO_ELIGIBLE_OUTPUT,
                _empty_action(stage),
                source,
                terminal_event.event_id,
                None,
            )
        return (
            EvidencePlanNodeStatus.COMPLETED,
            "NONE",
            source,
            terminal_event.event_id,
            None,
        )

    def _verify_inflight_direction_context(
        self,
        request: EvidenceLaneProjectionRequest,
        workflow_id: str,
        events: tuple[RunEvent, ...],
    ) -> None:
        context = ClaimDirectionContext.from_dict(
            self._direction.load_stage(
                task_id=request.task_id,
                workflow_id=workflow_id,
                artifact_type="claim_direction_context",
            )
        )
        expected = (
            request.relevance_workflow_id,
            request.relevance_screening_id,
            request.claim_id,
            _normalized_claim(request.target_claim),
        )
        observed = (
            context.source_relevance_workflow_id,
            context.source_screening_id,
            context.claim_id,
            _normalized_claim(context.target_claim),
        )
        if observed != expected:
            raise EvidencePlanProjectionError(
                "In-flight claim-direction context differs from requested lineage"
            )
        expected_stage = RunStage.RELEVANCE_APPROVED
        if context.schema_version == "1.1.0":
            expected_stage = RunStage.EXPLICIT_CLAIM_APPROVED
            if (
                context.source_claim_binding_workflow_id != request.claim_binding_workflow_id
                or context.source_claim_binding_id != request.claim_binding_id
                or context.source_claim_binding_manifest is None
            ):
                raise EvidencePlanProjectionError(
                    "In-flight direction lacks its exact explicit-claim binding"
                )
            _, claim, binding_reference = load_approved_explicit_claim(
                self._root,
                task_id=request.task_id,
                claim_binding_workflow_id=str(request.claim_binding_workflow_id),
                claim_binding_id=str(request.claim_binding_id),
                claim_id=context.claim_id,
            )
            if binding_reference != context.source_claim_binding_manifest or _normalized_claim(
                str(claim["target_claim"])
            ) != _normalized_claim(context.target_claim):
                raise EvidencePlanProjectionError(
                    "In-flight direction claim differs from its approved binding"
                )
        elif request.claim_binding_workflow_id is not None or request.claim_binding_id is not None:
            raise EvidencePlanProjectionError(
                "Legacy in-flight direction cannot claim a reviewed binding"
            )
        context_path = (
            self._root
            / request.task_id
            / "workflows"
            / workflow_id
            / "claim_direction_context.json"
        )
        context_reference = self._direction.reference(
            context_path,
            artifact_type="claim_direction_context",
        )
        matches = tuple(
            event
            for event in events
            if event.stage is expected_stage
            and event.outcome is RunEventOutcome.PASS
            and event.payload_sha256 == context_reference.sha256
        )
        if len(matches) != 1:
            raise EvidencePlanProjectionError(
                "In-flight direction context differs from its source event"
            )

    def _verify_bound_direction_terminal(
        self,
        request: EvidenceLaneProjectionRequest,
        manifest: ClaimDirectionManifest,
    ) -> None:
        if manifest.schema_version == "1.0.0":
            if (
                request.claim_binding_workflow_id is not None
                or request.claim_binding_id is not None
            ):
                raise EvidencePlanProjectionError(
                    "Legacy direction terminal cannot accept explicit-claim binding identity"
                )
            return
        if (
            request.claim_binding_workflow_id is None
            or request.claim_binding_id is None
            or request.claim_id is None
            or manifest.source_claim_binding_manifest is None
        ):
            raise EvidencePlanProjectionError(
                "Bound direction terminal lacks exact explicit-claim identity"
            )
        binding_manifest, claim, binding_reference = load_approved_explicit_claim(
            self._root,
            task_id=request.task_id,
            claim_binding_workflow_id=request.claim_binding_workflow_id,
            claim_binding_id=request.claim_binding_id,
            claim_id=request.claim_id,
        )
        expected_lineage = (
            request.relevance_workflow_id,
            request.relevance_screening_id,
            request.research_question_graph_id,
            request.research_question_node_id,
        )
        observed_lineage = (
            binding_manifest["source_relevance_workflow_id"],
            binding_manifest["source_screening_id"],
            binding_manifest["research_question_graph_id"],
            binding_manifest["research_question_node_id"],
        )
        if (
            binding_reference != manifest.source_claim_binding_manifest
            or observed_lineage != expected_lineage
            or _normalized_claim(str(claim["target_claim"]))
            != _normalized_claim(manifest.target_claim)
        ):
            raise EvidencePlanProjectionError(
                "Bound direction terminal differs from its verified explicit claim"
            )

    def _load_terminal_manifest(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        workflow_id: str,
        result_id: str,
    ) -> tuple[
        RelevanceScreeningManifest | ClaimDirectionManifest | EvidenceAppraisalManifest,
        Path,
    ]:
        base = self._root / request.task_id / "workflows" / workflow_id / "final" / result_id
        if stage is EvidencePlanStage.RELEVANCE:
            manifest = self._relevance.load_manifest(
                task_id=request.task_id,
                workflow_id=workflow_id,
                screening_id=result_id,
            )
            self._verify_terminal_capability(stage, manifest)
            return manifest, base / "relevance_screening_manifest.json"
        if stage is EvidencePlanStage.CLAIM_DIRECTION:
            manifest = self._direction.load_manifest(
                task_id=request.task_id,
                workflow_id=workflow_id,
                direction_screening_id=result_id,
            )
            self._verify_terminal_capability(stage, manifest)
            return manifest, base / "claim_direction_manifest.json"
        if stage is EvidencePlanStage.APPRAISAL_READINESS:
            manifest = self._appraisal.load_manifest(
                task_id=request.task_id,
                workflow_id=workflow_id,
                appraisal_id=result_id,
            )
            self._verify_terminal_capability(stage, manifest)
            return manifest, base / "evidence_appraisal_manifest.json"
        raise EvidencePlanProjectionError("Only screening stages have workflow terminals")

    def _verify_terminal_event(
        self,
        *,
        task_id: str,
        workflow_id: str,
        manifest_path: Path,
        approved: bool,
        verified_manifest_bytes: bytes | None = None,
    ) -> RunEvent:
        events = self._events.events(task_id=task_id, workflow_id=workflow_id)
        terminal_events = tuple(
            event for event in events if event.stage in {RunStage.APPROVED, RunStage.BLOCKED}
        )
        expected_stage = RunStage.APPROVED if approved else RunStage.BLOCKED
        content = (
            verified_manifest_bytes
            if verified_manifest_bytes is not None
            else self._verified_manifest_bytes(manifest_path)
        )
        expected_sha256 = hashlib.sha256(content).hexdigest()
        if (
            len(terminal_events) != 1
            or events[-1] != terminal_events[0]
            or terminal_events[0].stage is not expected_stage
            or terminal_events[0].outcome is not RunEventOutcome.PASS
            or terminal_events[0].payload_sha256 != expected_sha256
        ):
            raise EvidencePlanProjectionError(
                "Evidence terminal event does not uniquely bind the verified manifest"
            )
        return terminal_events[0]

    def _verified_manifest_bytes(self, manifest_path: Path) -> bytes:
        if not manifest_path.is_relative_to(self._root):
            raise EvidencePlanProjectionError(
                "Evidence terminal manifest path is outside the run root"
            )
        resolved = manifest_path.resolve()
        if not resolved.is_relative_to(self._root) or not resolved.is_file():
            raise EvidencePlanProjectionError(
                "Evidence terminal manifest is outside the run root or missing"
            )
        current = manifest_path
        while current != self._root:
            if current.is_symlink():
                raise EvidencePlanProjectionError(
                    "Evidence terminal manifest path contains a symlink"
                )
            current = current.parent
        return resolved.read_bytes()

    def _exact_descriptor(self, capability_id: str, version: str) -> Any:
        matches = tuple(
            descriptor
            for descriptor in self._capability_registry.capabilities()
            if descriptor.capability_id == capability_id and descriptor.version == version
        )
        if len(matches) != 1:
            raise EvidencePlanProjectionError(
                "Evidence projection Capability is absent or duplicated in the Registry: "
                f"{capability_id}@{version}"
            )
        return matches[0]

    def _verify_terminal_capability(
        self,
        stage: EvidencePlanStage,
        manifest: RelevanceScreeningManifest | ClaimDirectionManifest | EvidenceAppraisalManifest,
    ) -> None:
        descriptor = self._descriptors[stage]
        if (
            manifest.capability_id != descriptor.capability_id
            or manifest.capability_version != descriptor.version
        ):
            raise EvidencePlanProjectionError(
                f"{stage.value} terminal Capability differs from the current Registry binding"
            )

    def _build_completion_import_candidate(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
        status: EvidencePlanNodeStatus,
        binding: EvidenceWorkUnitBinding,
        capability_id: str,
        capability_version: str,
    ) -> EvidenceCompletionImportCandidate:
        source: EvidenceTerminalSource | None = None
        if _stage_has_terminal_identity(request, stage):
            source = self._verify_completion_import_terminal(
                request=request,
                stage=stage,
            )
            expected_status = {
                EvidenceTerminalDisposition.IMPORTABLE_SUCCESS: (
                    EvidencePlanNodeStatus.COMPLETED
                ),
                EvidenceTerminalDisposition.COMPLETED_NO_ELIGIBLE_OUTPUT: (
                    EvidencePlanNodeStatus.COMPLETED_NO_ELIGIBLE_OUTPUT
                ),
                EvidenceTerminalDisposition.BLOCKED: EvidencePlanNodeStatus.BLOCKED,
            }[source.disposition]
            if expected_status is not status:
                raise EvidencePlanProjectionError(
                    "Completion-import terminal disagrees with projected Evidence status"
                )

        return derive_evidence_completion_import_candidate(
            request=request,
            stage=stage,
            capability_id=capability_id,
            capability_version=capability_version,
            binding=binding,
            evidence_node_status=status,
            source_terminal=source,
        )

    def _verify_completion_import_terminal(
        self,
        *,
        request: EvidenceLaneProjectionRequest,
        stage: EvidencePlanStage,
    ) -> EvidenceTerminalSource:
        """Reload terminal state without trusting the projection node or its source summary."""

        if stage is EvidencePlanStage.SEARCH:
            if request.evidence_manifest_id is None:
                raise EvidencePlanProjectionError(
                    "Evidence search completion candidate lacks terminal identity"
                )
            manifest = self._evidence.load_evidence_manifest(
                task_id=request.task_id,
                manifest_id=request.evidence_manifest_id,
            )
            path = (
                self._root
                / request.task_id
                / "evidence"
                / request.evidence_manifest_id
                / "evidence_manifest.json"
            )
            content = self._verified_manifest_bytes(path)
            self._assert_manifest_bytes(content, manifest.to_dict())
            disposition = (
                EvidenceTerminalDisposition.IMPORTABLE_SUCCESS
                if manifest.status is EvidenceManifestStatus.COMPLETE and manifest.records
                else (
                    EvidenceTerminalDisposition.COMPLETED_NO_ELIGIBLE_OUTPUT
                    if manifest.status is EvidenceManifestStatus.COMPLETE
                    else EvidenceTerminalDisposition.BLOCKED
                )
            )
            question_verified, capability_verified = _manifest_provenance_status(
                manifest.execution_provenance,
                request=request,
                capability_id="pca.evidence.pubmed_search",
                capability_version="0.2.0",
                capability_registry=self._capability_registry,
            )
            return EvidenceTerminalSource(
                source_kind=EvidenceTerminalSourceKind.IMMUTABLE_ARTIFACT_BUNDLE,
                stage=stage,
                source_workflow_id=None,
                source_result_id=manifest.manifest_id,
                terminal_manifest=self._completion_import_manifest_reference(
                    path,
                    artifact_type="evidence_search_manifest",
                    content=content,
                ),
                terminal_event_id=None,
                terminal_event_payload_sha256=None,
                terminal_status=manifest.status.value,
                eligible_output_count=len(manifest.records),
                disposition=disposition,
                question_binding_verified=question_verified,
                capability_provenance_verified=capability_verified,
            )

        if stage is EvidencePlanStage.CITATION:
            if request.evidence_manifest_id is None or request.citation_verification_id is None:
                raise EvidencePlanProjectionError(
                    "Citation completion candidate lacks terminal identity"
                )
            evidence = self._evidence.load_evidence_manifest(
                task_id=request.task_id,
                manifest_id=request.evidence_manifest_id,
            )
            manifest = self._evidence.load_citation_manifest(
                task_id=request.task_id,
                evidence_manifest_id=request.evidence_manifest_id,
                verification_id=request.citation_verification_id,
            )
            path = (
                self._root
                / request.task_id
                / "evidence"
                / request.evidence_manifest_id
                / "citation_verification"
                / request.citation_verification_id
                / "citation_verification_manifest.json"
            )
            content = self._verified_manifest_bytes(path)
            self._assert_manifest_bytes(content, manifest.to_dict())
            own_terminal_importable = (
                manifest.status is CitationVerificationStatus.VERIFIED
                and manifest.can_proceed_to_relevance_screening
                and manifest.verified_count > 0
            )
            if evidence.schema_version == "3.0.0":
                try:
                    require_prospective_query_semantic_pass(
                        runs_root=self._root,
                        search=evidence,
                    )
                except QuerySemanticValidationError:
                    own_terminal_importable = False
            upstream_importable = (
                evidence.status is EvidenceManifestStatus.COMPLETE and bool(evidence.records)
            )
            question_verified, capability_verified = _manifest_provenance_status(
                manifest.execution_provenance,
                request=request,
                capability_id="pca.evidence.pubmed_citation_verification",
                capability_version="0.1.0",
                capability_registry=self._capability_registry,
            )
            return EvidenceTerminalSource(
                source_kind=EvidenceTerminalSourceKind.IMMUTABLE_ARTIFACT_BUNDLE,
                stage=stage,
                source_workflow_id=None,
                source_result_id=manifest.verification_id,
                terminal_manifest=self._completion_import_manifest_reference(
                    path,
                    artifact_type="citation_verification_manifest",
                    content=content,
                ),
                terminal_event_id=None,
                terminal_event_payload_sha256=None,
                terminal_status=manifest.status.value,
                eligible_output_count=manifest.verified_count,
                disposition=(
                    EvidenceTerminalDisposition.IMPORTABLE_SUCCESS
                    if own_terminal_importable and upstream_importable
                    else EvidenceTerminalDisposition.BLOCKED
                ),
                question_binding_verified=question_verified,
                capability_provenance_verified=capability_verified,
            )

        workflow_id, result_id = _screening_terminal_identity(request, stage)
        manifest, path = self._load_terminal_manifest(
            request=request,
            stage=stage,
            workflow_id=workflow_id,
            result_id=result_id,
        )
        content = self._verified_manifest_bytes(path)
        self._assert_manifest_bytes(content, manifest.to_dict())
        terminal_event = self._verify_terminal_event(
            task_id=request.task_id,
            workflow_id=workflow_id,
            manifest_path=path,
            approved=_manifest_is_approved(manifest),
            verified_manifest_bytes=content,
        )
        if stage is EvidencePlanStage.CLAIM_DIRECTION:
            assert isinstance(manifest, ClaimDirectionManifest)
            self._verify_bound_direction_terminal(request, manifest)
        if stage is EvidencePlanStage.APPRAISAL_READINESS:
            self._verify_appraisal_import_lineage(request)
        _verify_manifest_lineage(request, stage, manifest)
        eligible_output_count = _manifest_source(stage, manifest)["eligible_output_count"]
        if not _manifest_is_approved(manifest):
            disposition = EvidenceTerminalDisposition.BLOCKED
        elif not _manifest_has_eligible_output(stage, manifest):
            disposition = EvidenceTerminalDisposition.COMPLETED_NO_ELIGIBLE_OUTPUT
        else:
            disposition = EvidenceTerminalDisposition.IMPORTABLE_SUCCESS
        return EvidenceTerminalSource(
            source_kind=EvidenceTerminalSourceKind.HASH_CHAINED_WORKFLOW_TERMINAL,
            stage=stage,
            source_workflow_id=workflow_id,
            source_result_id=result_id,
            terminal_manifest=self._completion_import_manifest_reference(
                path,
                artifact_type={
                    EvidencePlanStage.RELEVANCE: "relevance_screening_manifest",
                    EvidencePlanStage.CLAIM_DIRECTION: "claim_direction_manifest",
                    EvidencePlanStage.APPRAISAL_READINESS: "evidence_appraisal_manifest",
                }[stage],
                content=content,
            ),
            terminal_event_id=terminal_event.event_id,
            terminal_event_payload_sha256=terminal_event.payload_sha256,
            terminal_status=manifest.status.value,
            eligible_output_count=int(eligible_output_count),
            disposition=disposition,
            question_binding_verified=True,
            capability_provenance_verified=True,
        )

    def _verify_appraisal_import_lineage(
        self,
        request: EvidenceLaneProjectionRequest,
    ) -> None:
        if request.direction_workflow_id is None or request.direction_screening_id is None:
            raise EvidencePlanProjectionError(
                "Appraisal completion candidate lacks direction terminal identity"
            )
        manifest, path = self._load_terminal_manifest(
            request=request,
            stage=EvidencePlanStage.CLAIM_DIRECTION,
            workflow_id=request.direction_workflow_id,
            result_id=request.direction_screening_id,
        )
        assert isinstance(manifest, ClaimDirectionManifest)
        content = self._verified_manifest_bytes(path)
        self._assert_manifest_bytes(content, manifest.to_dict())
        terminal = self._verify_terminal_event(
            task_id=request.task_id,
            workflow_id=request.direction_workflow_id,
            manifest_path=path,
            approved=_manifest_is_approved(manifest),
            verified_manifest_bytes=content,
        )
        self._verify_bound_direction_terminal(request, manifest)
        _verify_manifest_lineage(request, EvidencePlanStage.CLAIM_DIRECTION, manifest)
        if (
            terminal.stage is not RunStage.APPROVED
            or not _manifest_has_eligible_output(EvidencePlanStage.CLAIM_DIRECTION, manifest)
        ):
            raise EvidencePlanProjectionError(
                "Appraisal completion candidate has a non-importable direction source"
            )

    def _completion_import_manifest_reference(
        self,
        path: Path,
        *,
        artifact_type: str,
        content: bytes,
    ) -> dict[str, Any]:
        return {
            "artifact_type": artifact_type,
            "relative_path": path.relative_to(self._root).as_posix(),
            "sha256": hashlib.sha256(content).hexdigest(),
            "byte_size": len(content),
            "media_type": "application/json",
        }

    @staticmethod
    def _assert_manifest_bytes(content: bytes, manifest: dict[str, Any]) -> None:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as error:
            raise EvidencePlanProjectionError(
                "Evidence terminal manifest changed after Store verification"
            ) from error
        if payload != manifest:
            raise EvidencePlanProjectionError(
                "Evidence terminal manifest changed after Store verification"
            )

    def _node(
        self,
        request: EvidenceLaneProjectionRequest,
        node_ids: dict[EvidencePlanStage, str],
        stage: EvidencePlanStage,
        status: EvidencePlanNodeStatus,
        next_action: str,
        source: dict[str, Any] | None,
        last_event_id: str | None = None,
        last_error_code: str | None = None,
    ) -> EvidencePlanProjectedNode:
        definition = next(item for item in self._STAGES if item[0] is stage)
        descriptor = self._descriptors[stage]
        previous = _previous_stage(stage)
        binding = derive_evidence_work_unit_binding(
            request=request,
            stage=stage,
            capability_id=definition[1],
            capability_version=definition[2],
        )
        completion_import_candidate = self._build_completion_import_candidate(
            request=request,
            stage=stage,
            status=status,
            binding=binding,
            capability_id=definition[1],
            capability_version=definition[2],
        )
        return EvidencePlanProjectedNode(
            projection_node_id=node_ids[stage],
            stage=stage,
            capability_id=definition[1],
            capability_version=definition[2],
            maturity=descriptor.maturity.value,
            adapter=descriptor.adapter,
            approval_status="NOT_EVALUATED_READ_ONLY_PROJECTION",
            validator_ids=descriptor.validator_ids,
            guardrail_ids=descriptor.guardrail_ids,
            dependencies=(node_ids[previous],) if previous is not None else (),
            status=status,
            next_action=next_action,
            authoritative_source=source,
            work_unit_binding=binding,
            completion_import_candidate=completion_import_candidate,
            last_event_id=last_event_id,
            last_error_code=last_error_code,
        )


def _projection_node_id(
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
) -> str:
    claim_scope = (
        request.claim_id or ""
        if stage
        in {
            EvidencePlanStage.CLAIM_DIRECTION,
            EvidencePlanStage.APPRAISAL_READINESS,
        }
        else ""
    )
    identity = (
        f"{request.task_id}|{request.research_question_graph_id}|"
        f"{request.research_question_node_id}|{stage.value}|{claim_scope}"
    )
    return f"evidence_node_{hashlib.sha256(identity.encode()).hexdigest()[:16]}"


def derive_evidence_work_unit_binding(
    *,
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
    capability_id: str,
    capability_version: str,
) -> EvidenceWorkUnitBinding:
    """Derive a stable future-WorkNode identity without creating a WorkNode."""

    claim_scoped = stage in {
        EvidencePlanStage.CLAIM_DIRECTION,
        EvidencePlanStage.APPRAISAL_READINESS,
    }
    scope_kind = (
        EvidenceWorkUnitScope.EXPLICIT_CLAIM
        if claim_scoped
        else EvidenceWorkUnitScope.QUESTION_SHARED
    )
    binding_status = EvidenceWorkUnitBindingStatus.READY
    claim_binding_workflow_id: str | None = None
    claim_binding_id: str | None = None
    claim_id: str | None = None
    if claim_scoped:
        claim_binding_workflow_id = request.claim_binding_workflow_id
        claim_binding_id = request.claim_binding_id
        claim_id = request.claim_id
        if claim_id is not None and claim_binding_workflow_id is None and claim_binding_id is None:
            binding_status = EvidenceWorkUnitBindingStatus.LEGACY_UNBOUND
        elif not all((claim_binding_workflow_id, claim_binding_id, claim_id)):
            binding_status = EvidenceWorkUnitBindingStatus.WAITING_FOR_EXPLICIT_CLAIM

    identity_ready = binding_status is EvidenceWorkUnitBindingStatus.READY
    work_unit_binding_id: str | None = None
    identity_sha256: str | None = None
    if identity_ready:
        identity_payload = {
            "schema_version": "0.1.0",
            "task_id": request.task_id,
            "research_question_graph_id": request.research_question_graph_id,
            "research_question_node_id": request.research_question_node_id,
            "stage": stage.value,
            "capability_id": capability_id,
            "capability_version": capability_version,
            "scope_kind": scope_kind.value,
            "claim_binding_workflow_id": claim_binding_workflow_id,
            "claim_binding_id": claim_binding_id,
            "claim_id": claim_id,
        }
        content = json.dumps(
            identity_payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        identity_sha256 = hashlib.sha256(content).hexdigest()
        work_unit_binding_id = f"work_unit_binding_{identity_sha256[:16]}"

    return EvidenceWorkUnitBinding(
        schema_version="0.1.0",
        work_unit_binding_id=work_unit_binding_id,
        identity_sha256=identity_sha256,
        binding_status=binding_status,
        scope_kind=scope_kind,
        task_id=request.task_id,
        research_question_graph_id=request.research_question_graph_id,
        research_question_node_id=request.research_question_node_id,
        stage=stage,
        capability_id=capability_id,
        capability_version=capability_version,
        claim_binding_workflow_id=claim_binding_workflow_id,
        claim_binding_id=claim_binding_id,
        claim_id=claim_id,
        identity_ready=identity_ready,
    )


def derive_evidence_completion_import_candidate(
    *,
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
    capability_id: str,
    capability_version: str,
    binding: EvidenceWorkUnitBinding,
    evidence_node_status: EvidencePlanNodeStatus,
    source_terminal: EvidenceTerminalSource | None,
) -> EvidenceCompletionImportCandidate:
    """Derive read-only import candidacy without creating a WorkNode completion."""

    expected_binding = derive_evidence_work_unit_binding(
        request=request,
        stage=stage,
        capability_id=capability_id,
        capability_version=capability_version,
    )
    if binding != expected_binding:
        raise EvidencePlanProjectionError(
            "Completion-import candidate received a foreign work-unit binding"
        )

    terminal_statuses = {
        EvidencePlanNodeStatus.COMPLETED,
        EvidencePlanNodeStatus.COMPLETED_NO_ELIGIBLE_OUTPUT,
        EvidencePlanNodeStatus.BLOCKED,
    }
    if source_terminal is None:
        if evidence_node_status in terminal_statuses and _stage_has_terminal_identity(
            request, stage
        ):
            raise EvidencePlanProjectionError(
                "Terminal Evidence identity lacks its completion-import source"
            )
        candidate_status = EvidenceCompletionImportCandidateStatus.NOT_TERMINAL
        reason_code = "STAGE_HAS_NO_VERIFIED_TERMINAL"
    else:
        if evidence_node_status not in terminal_statuses:
            raise EvidencePlanProjectionError(
                "Non-terminal Evidence stage cannot carry a completion-import source"
            )
        if source_terminal.stage is not stage:
            raise EvidencePlanProjectionError(
                "Terminal Evidence stage lacks its exact completion-import source"
            )
        if (
            source_terminal.disposition is EvidenceTerminalDisposition.IMPORTABLE_SUCCESS
            and source_terminal.eligible_output_count < 1
        ):
            raise EvidencePlanProjectionError(
                "Importable Evidence terminal lacks eligible output"
            )
        if not binding.identity_ready:
            candidate_status = EvidenceCompletionImportCandidateStatus.IDENTITY_NOT_READY
            reason_code = "WORK_UNIT_IDENTITY_NOT_READY"
        elif not (
            source_terminal.question_binding_verified
            and source_terminal.capability_provenance_verified
        ):
            candidate_status = (
                EvidenceCompletionImportCandidateStatus.SOURCE_PROVENANCE_NOT_READY
            )
            reason_code = "SOURCE_QUESTION_OR_CAPABILITY_PROVENANCE_NOT_VERIFIED"
        elif source_terminal.disposition is not EvidenceTerminalDisposition.IMPORTABLE_SUCCESS:
            candidate_status = EvidenceCompletionImportCandidateStatus.TERMINAL_NOT_IMPORTABLE
            reason_code = f"TERMINAL_{source_terminal.disposition.value}"
        else:
            candidate_status = (
                EvidenceCompletionImportCandidateStatus.READY_FOR_DETERMINISTIC_CHECK
            )
            reason_code = "VERIFIED_TERMINAL_AND_IDENTITY_READY"

    candidate_ready = (
        candidate_status
        is EvidenceCompletionImportCandidateStatus.READY_FOR_DETERMINISTIC_CHECK
    )
    candidate_id: str | None = None
    candidate_sha256: str | None = None
    if candidate_ready:
        assert binding.work_unit_binding_id is not None
        assert binding.identity_sha256 is not None
        assert source_terminal is not None
        identity_payload = {
            "schema_version": "0.1.0",
            "task_id": request.task_id,
            "research_question_graph_id": request.research_question_graph_id,
            "research_question_node_id": request.research_question_node_id,
            "stage": stage.value,
            "capability_id": capability_id,
            "capability_version": capability_version,
            "work_unit_binding_id": binding.work_unit_binding_id,
            "work_unit_identity_sha256": binding.identity_sha256,
            "source_terminal": source_terminal.to_dict(),
        }
        content = json.dumps(
            identity_payload,
            allow_nan=False,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
        candidate_sha256 = hashlib.sha256(content).hexdigest()
        candidate_id = f"completion_import_candidate_{candidate_sha256[:16]}"

    return EvidenceCompletionImportCandidate(
        schema_version="0.1.0",
        completion_import_candidate_id=candidate_id,
        candidate_sha256=candidate_sha256,
        candidate_status=candidate_status,
        reason_code=reason_code,
        task_id=request.task_id,
        research_question_graph_id=request.research_question_graph_id,
        research_question_node_id=request.research_question_node_id,
        stage=stage,
        capability_id=capability_id,
        capability_version=capability_version,
        work_unit_binding_id=binding.work_unit_binding_id,
        work_unit_identity_sha256=binding.identity_sha256,
        identity_ready=binding.identity_ready,
        evidence_node_status=evidence_node_status,
        source_terminal=source_terminal,
        candidate_ready=candidate_ready,
        can_run_deterministic_check=candidate_ready,
    )


def _validate_work_unit_binding_collisions(
    nodes: list[EvidencePlanProjectedNode],
) -> None:
    """Projection-local backstop; the future Plan compiler must repeat this plan-wide."""

    observed: dict[str, str] = {}
    for node in nodes:
        binding = node.work_unit_binding
        if binding.work_unit_binding_id is None:
            continue
        if binding.identity_sha256 is None:
            raise EvidencePlanProjectionError(
                "Ready Evidence work-unit binding lacks its full identity hash"
            )
        previous = observed.get(binding.work_unit_binding_id)
        if previous is not None and previous != binding.identity_sha256:
            raise EvidencePlanProjectionError(
                "Evidence work-unit binding short-ID collision detected"
            )
        if previous == binding.identity_sha256:
            raise EvidencePlanProjectionError(
                "Evidence projection contains a duplicate work-unit binding"
            )
        observed[binding.work_unit_binding_id] = binding.identity_sha256


def _validate_completion_import_candidate_collisions(
    nodes: list[EvidencePlanProjectedNode],
) -> None:
    """Reject ambiguous read-only candidate identities before returning a projection."""

    observed: dict[str, str] = {}
    for node in nodes:
        candidate = node.completion_import_candidate
        if candidate.completion_import_candidate_id is None:
            continue
        if candidate.candidate_sha256 is None:
            raise EvidencePlanProjectionError(
                "Ready completion-import candidate lacks its full identity hash"
            )
        previous = observed.get(candidate.completion_import_candidate_id)
        if previous is not None and previous != candidate.candidate_sha256:
            raise EvidencePlanProjectionError(
                "Completion-import candidate short-ID collision detected"
            )
        if previous == candidate.candidate_sha256:
            raise EvidencePlanProjectionError(
                "Evidence projection contains a duplicate completion-import candidate"
            )
        observed[candidate.completion_import_candidate_id] = candidate.candidate_sha256


def _screening_terminal_identity(
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
) -> tuple[str, str]:
    values = {
        EvidencePlanStage.RELEVANCE: (
            request.relevance_workflow_id,
            request.relevance_screening_id,
        ),
        EvidencePlanStage.CLAIM_DIRECTION: (
            request.direction_workflow_id,
            request.direction_screening_id,
        ),
        EvidencePlanStage.APPRAISAL_READINESS: (
            request.appraisal_workflow_id,
            request.appraisal_id,
        ),
    }
    if stage not in values:
        raise EvidencePlanProjectionError("Stage does not use a workflow terminal")
    workflow_id, result_id = values[stage]
    if workflow_id is None or result_id is None:
        raise EvidencePlanProjectionError(
            f"{stage.value} completion candidate lacks terminal identity"
        )
    return workflow_id, result_id


def _stage_has_terminal_identity(
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
) -> bool:
    if stage is EvidencePlanStage.SEARCH:
        return request.evidence_manifest_id is not None
    if stage is EvidencePlanStage.CITATION:
        return request.citation_verification_id is not None
    values = {
        EvidencePlanStage.RELEVANCE: (
            request.relevance_workflow_id,
            request.relevance_screening_id,
        ),
        EvidencePlanStage.CLAIM_DIRECTION: (
            request.direction_workflow_id,
            request.direction_screening_id,
        ),
        EvidencePlanStage.APPRAISAL_READINESS: (
            request.appraisal_workflow_id,
            request.appraisal_id,
        ),
    }
    workflow_id, result_id = values[stage]
    return workflow_id is not None and result_id is not None


def _previous_stage(stage: EvidencePlanStage) -> EvidencePlanStage | None:
    order = tuple(item[0] for item in EvidenceLaneProjector._STAGES)
    index = order.index(stage)
    return order[index - 1] if index else None


def _normalized_claim(value: str | None) -> str:
    return " ".join((value or "").split())


def _in_flight_status(
    stage: EvidencePlanStage,
    current_stage: RunStage | None,
) -> tuple[EvidencePlanNodeStatus, str]:
    proposal_wait = {
        EvidencePlanStage.RELEVANCE: RunStage.ABSTRACT_FETCHED,
        EvidencePlanStage.CLAIM_DIRECTION: RunStage.RELEVANCE_APPROVED,
        EvidencePlanStage.APPRAISAL_READINESS: RunStage.CLAIM_DIRECTION_APPROVED,
    }
    review_wait = {
        EvidencePlanStage.RELEVANCE: RunStage.DETERMINISTIC_CHECKED,
        EvidencePlanStage.CLAIM_DIRECTION: RunStage.CLAIM_DIRECTION_CHECKED,
        EvidencePlanStage.APPRAISAL_READINESS: RunStage.EVIDENCE_APPRAISAL_CHECKED,
    }
    reviewed = {
        EvidencePlanStage.RELEVANCE: RunStage.SCIENTIFIC_REVIEWED,
        EvidencePlanStage.CLAIM_DIRECTION: RunStage.CLAIM_DIRECTION_REVIEWED,
        EvidencePlanStage.APPRAISAL_READINESS: RunStage.EVIDENCE_APPRAISAL_REVIEWED,
    }
    if current_stage is proposal_wait.get(stage) or (
        stage is EvidencePlanStage.CLAIM_DIRECTION
        and current_stage is RunStage.EXPLICIT_CLAIM_APPROVED
    ):
        return EvidencePlanNodeStatus.WAITING_FOR_MODEL_PROPOSAL, _proposal_action(stage)
    if current_stage is review_wait.get(stage):
        return EvidencePlanNodeStatus.WAITING_FOR_INDEPENDENT_REVIEW, _review_action(stage)
    if current_stage is reviewed.get(stage) or current_stage in {
        RunStage.APPROVED,
        RunStage.BLOCKED,
    }:
        return EvidencePlanNodeStatus.RECOVERY_REQUIRED, _recovery_action(stage)
    return EvidencePlanNodeStatus.RECOVERY_REQUIRED, _inspect_action(stage)


def _claim_binding_in_flight_status(
    current_stage: RunStage | None,
) -> tuple[EvidencePlanNodeStatus, str]:
    if current_stage is RunStage.RELEVANCE_APPROVED:
        return (
            EvidencePlanNodeStatus.WAITING_FOR_MODEL_PROPOSAL,
            "SUBMIT_EXPLICIT_CLAIM_PROPOSAL",
        )
    if current_stage is RunStage.EXPLICIT_CLAIM_CHECKED:
        return (
            EvidencePlanNodeStatus.WAITING_FOR_INDEPENDENT_REVIEW,
            "SUBMIT_EXPLICIT_CLAIM_INDEPENDENT_REVIEW",
        )
    if current_stage in {
        RunStage.EXPLICIT_CLAIM_REVIEWED,
        RunStage.APPROVED,
        RunStage.BLOCKED,
    }:
        return (
            EvidencePlanNodeStatus.RECOVERY_REQUIRED,
            "RECOVER_EXPLICIT_CLAIM_BINDING_TERMINAL",
        )
    return (
        EvidencePlanNodeStatus.RECOVERY_REQUIRED,
        "INSPECT_EXPLICIT_CLAIM_BINDING_WORKFLOW",
    )


def _manifest_is_approved(
    manifest: RelevanceScreeningManifest | ClaimDirectionManifest | EvidenceAppraisalManifest,
) -> bool:
    return manifest.status in {
        RelevanceWorkflowStatus.APPROVED,
        ClaimDirectionStatus.APPROVED,
        EvidenceAppraisalStatus.APPROVED,
    }


def _manifest_has_eligible_output(
    stage: EvidencePlanStage,
    manifest: RelevanceScreeningManifest | ClaimDirectionManifest | EvidenceAppraisalManifest,
) -> bool:
    if stage is EvidencePlanStage.RELEVANCE:
        assert isinstance(manifest, RelevanceScreeningManifest)
        return manifest.can_proceed_to_claim_direction_screening
    if stage is EvidencePlanStage.CLAIM_DIRECTION:
        assert isinstance(manifest, ClaimDirectionManifest)
        return manifest.can_proceed_to_evidence_strength_assessment
    if stage is EvidencePlanStage.APPRAISAL_READINESS:
        assert isinstance(manifest, EvidenceAppraisalManifest)
        return manifest.can_proceed_to_full_text_appraisal
    raise EvidencePlanProjectionError("Unsupported screening stage")


def _verify_manifest_lineage(
    request: EvidenceLaneProjectionRequest,
    stage: EvidencePlanStage,
    manifest: RelevanceScreeningManifest | ClaimDirectionManifest | EvidenceAppraisalManifest,
) -> None:
    if stage is EvidencePlanStage.RELEVANCE:
        assert isinstance(manifest, RelevanceScreeningManifest)
        expected = (
            request.evidence_manifest_id,
            request.citation_verification_id,
            request.research_question_graph_id,
            request.research_question_node_id,
        )
        observed = (
            manifest.evidence_manifest_id,
            manifest.citation_verification_id,
            manifest.research_question_graph_id,
            manifest.research_question_node_id,
        )
    elif stage is EvidencePlanStage.CLAIM_DIRECTION:
        assert isinstance(manifest, ClaimDirectionManifest)
        if manifest.schema_version in {"1.1.0", "1.2.0"}:
            expected = (
                request.relevance_workflow_id,
                request.relevance_screening_id,
                request.claim_binding_workflow_id,
                request.claim_binding_id,
                request.claim_id,
                _normalized_claim(request.target_claim),
            )
            observed = (
                manifest.source_relevance_workflow_id,
                manifest.source_screening_id,
                manifest.source_claim_binding_workflow_id,
                manifest.source_claim_binding_id,
                manifest.claim_id,
                _normalized_claim(manifest.target_claim),
            )
        else:
            expected = (
                request.relevance_workflow_id,
                request.relevance_screening_id,
                request.claim_id,
                _normalized_claim(request.target_claim),
            )
            observed = (
                manifest.source_relevance_workflow_id,
                manifest.source_screening_id,
                manifest.claim_id,
                _normalized_claim(manifest.target_claim),
            )
    elif stage is EvidencePlanStage.APPRAISAL_READINESS:
        assert isinstance(manifest, EvidenceAppraisalManifest)
        expected = (
            request.direction_workflow_id,
            request.direction_screening_id,
            request.claim_id,
            _normalized_claim(request.target_claim),
        )
        observed = (
            manifest.source_direction_workflow_id,
            manifest.source_direction_screening_id,
            manifest.claim_id,
            _normalized_claim(manifest.target_claim),
        )
    else:
        raise EvidencePlanProjectionError("Unsupported lineage stage")
    if observed != expected:
        raise EvidencePlanProjectionError(
            f"{stage.value} terminal does not bind the requested evidence lane"
        )


def _manifest_source(
    stage: EvidencePlanStage,
    manifest: RelevanceScreeningManifest | ClaimDirectionManifest | EvidenceAppraisalManifest,
) -> dict[str, Any]:
    if stage is EvidencePlanStage.RELEVANCE:
        assert isinstance(manifest, RelevanceScreeningManifest)
        return {
            "workflow_id": manifest.workflow_id,
            "result_id": manifest.screening_id,
            "status": manifest.status.value,
            "eligible_output_count": manifest.relevant_count,
        }
    if stage is EvidencePlanStage.CLAIM_DIRECTION:
        assert isinstance(manifest, ClaimDirectionManifest)
        source = {
            "workflow_id": manifest.workflow_id,
            "result_id": manifest.direction_screening_id,
            "claim_id": manifest.claim_id,
            "explicit_claim_bound": manifest.schema_version in {"1.1.0", "1.2.0"},
            "status": manifest.status.value,
            "eligible_output_count": (
                manifest.supports_count + manifest.refutes_count + manifest.mixed_count
            ),
        }
        if manifest.schema_version in {"1.1.0", "1.2.0"}:
            source.update(
                {
                    "claim_binding_workflow_id": (manifest.source_claim_binding_workflow_id),
                    "claim_binding_id": manifest.source_claim_binding_id,
                }
            )
        return source
    assert isinstance(manifest, EvidenceAppraisalManifest)
    return {
        "workflow_id": manifest.workflow_id,
        "result_id": manifest.appraisal_id,
        "claim_id": manifest.claim_id,
        "status": manifest.status.value,
        "eligible_output_count": manifest.ready_for_full_text_count,
    }


def _manifest_provenance_status(
    provenance: EvidenceExecutionProvenance | None,
    *,
    request: EvidenceLaneProjectionRequest,
    capability_id: str,
    capability_version: str,
    capability_registry: CapabilityRegistry,
) -> tuple[bool, bool]:
    if provenance is None:
        return False, False
    question_verified = (
        provenance.research_question_graph_id
        == request.research_question_graph_id
        and provenance.research_question_node_id
        == request.research_question_node_id
    )
    capability_verified = current_capability_matches_provenance(
        provenance,
        capability_id=capability_id,
        capability_version=capability_version,
        capability_registry=capability_registry,
    )
    return question_verified, capability_verified


def _overall_status(
    nodes: list[EvidencePlanProjectedNode],
) -> tuple[str, str]:
    for node in nodes:
        if node.status is EvidencePlanNodeStatus.BLOCKED:
            return "BLOCKED", node.next_action
        if node.status is EvidencePlanNodeStatus.RECOVERY_REQUIRED:
            return "RECOVERY_REQUIRED", node.next_action
        if node.status is EvidencePlanNodeStatus.COMPLETED_NO_ELIGIBLE_OUTPUT:
            return "STOPPED_NO_ELIGIBLE_OUTPUT", node.next_action
        if node.status is not EvidencePlanNodeStatus.COMPLETED:
            return "ACTIVE", node.next_action
    return "COMPLETED", "PREPARE_FULL_TEXT_APPRAISAL"


def _prepare_action(stage: EvidencePlanStage) -> str:
    return {
        EvidencePlanStage.RELEVANCE: "PREPARE_RELEVANCE_SCREENING",
        EvidencePlanStage.CLAIM_DIRECTION: "PREPARE_CLAIM_DIRECTION_SCREENING",
        EvidencePlanStage.APPRAISAL_READINESS: "PREPARE_APPRAISAL_READINESS",
    }[stage]


def _proposal_action(stage: EvidencePlanStage) -> str:
    return f"SUBMIT_{stage.value}_PROPOSAL"


def _review_action(stage: EvidencePlanStage) -> str:
    return f"SUBMIT_{stage.value}_INDEPENDENT_REVIEW"


def _recovery_action(stage: EvidencePlanStage) -> str:
    return f"RECOVER_{stage.value}_TERMINAL"


def _inspect_action(stage: EvidencePlanStage) -> str:
    return f"INSPECT_{stage.value}_WORKFLOW"


def _blocked_action(stage: EvidencePlanStage) -> str:
    return f"RESOLVE_{stage.value}_BLOCK"


def _empty_action(stage: EvidencePlanStage) -> str:
    return f"REVIEW_{stage.value}_NO_ELIGIBLE_OUTPUT"
